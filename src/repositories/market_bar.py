"""多周期 K 线与分时行情的 SQLite 批量去重存储与查询仓储。"""

import hashlib
import operator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar

from sqlalchemy import desc, func, inspect, or_, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import KLineBar, TimeSharingPoint
from src.repositories.database import KLineBarRecord, KLineBarRevisionRecord, SQLiteDatabase, TimeSharingRecord

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class MarketBarRepository:
    """将多周期 K 线与分时点位批量幂等写入 SQLite 并提供时间序列查询。"""

    _BATCH_SIZE: ClassVar[int] = 50
    _INTERVAL_DELTAS: ClassVar[dict[str, timedelta]] = {
        "m1": timedelta(minutes=1),
        "m5": timedelta(minutes=5),
        "m15": timedelta(minutes=15),
        "m30": timedelta(minutes=30),
        "m60": timedelta(hours=1),
        "day": timedelta(days=1),
        "week": timedelta(days=7),
        "month": timedelta(days=31),
        "year": timedelta(days=366),
    }

    def __init__(self, database_path: str | Path, *, read_only: bool = False) -> None:
        self._database_path = Path(database_path).resolve()
        self._engine = (
            SQLiteDatabase.create_readonly_engine_for_path(self._database_path)
            if read_only
            else SQLiteDatabase.create_engine_for_path(self._database_path)
        )
        self._write_lock = Lock()

    @staticmethod
    def _format_utc(dt: datetime) -> str:
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @classmethod
    def _bar_end_utc(cls, bar_time_utc: str, interval: str) -> str:
        """按周期长度计算 K 线收盘结束时刻（UTC ISO 字符串）。"""
        dt = datetime.fromisoformat(bar_time_utc)
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        delta = cls._INTERVAL_DELTAS.get(interval, timedelta(days=1))
        return cls._format_utc(utc_dt + delta)

    @classmethod
    def _resolve_effective_available_at(
        cls,
        *,
        bar_time_utc: str,
        interval: str,
        available_at_utc: str | None,
        collected_at_utc: str,
        is_revision: bool,
    ) -> str:
        """计算单条 K 线版本在 PIT 视角下的生效可见时刻。

        首次写入时优先采用显式 available_at_utc，缺失时回退为收盘时刻；
        覆盖修订已有 K 线时取 available_at_utc（或收盘时刻）与 collected_at_utc 的较大值，
        确保晚到修订不会回写污染历史截止时点可见数据。
        """
        base_avail = available_at_utc if available_at_utc is not None else cls._bar_end_utc(bar_time_utc, interval)
        if is_revision:
            return max(base_avail, collected_at_utc)
        return base_avail

    def _has_revision_table(self) -> bool:
        """检测底层 SQLite 是否已创建 K 线修订历史表（兼容只读旧快照库）。"""
        with self._engine.connect() as conn:
            return bool(inspect(conn).has_table(KLineBarRevisionRecord.__tablename__))

    @property
    def database_path(self) -> Path:
        """返回底层 SQLite 数据库文件绝对路径。"""
        return self._database_path

    def save_klines_with_counts(self, series: dict[str, list[KLineBar]]) -> dict[str, int]:
        """在同一事务批量增量写入，返回各周期更新条数。"""
        counts = dict.fromkeys(series, 0)
        bars = [bar for group in series.values() for bar in group]
        if not bars:
            return counts
        deduped: dict[tuple[str, str, str, str], dict[str, object]] = {}
        for bar in bars:
            bar_time_utc = self._format_utc(bar.bar_time)
            key = (bar.product_code, bar.interval, bar.source, bar_time_utc)
            deduped[key] = {
                "product_code": bar.product_code,
                "interval": bar.interval,
                "source": bar.source,
                "bar_time_utc": bar_time_utc,
                "trade_date": bar.trade_date,
                "open_price": bar.open_price,
                "high_price": bar.high_price,
                "low_price": bar.low_price,
                "close_price": bar.close_price,
                "pre_close": bar.pre_close,
                "volume": bar.volume,
                "turnover": bar.turnover,
                "collected_at_utc": self._format_utc(bar.collected_at),
                "available_at_utc": self._format_utc(bar.available_at) if bar.available_at is not None else None,
                "origin_source": bar.origin_source,
                "raw_json": bar.model_dump_json(),
            }
        groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
        for key, row in deduped.items():
            product_code, interval, source, _bar_time = key
            groups.setdefault((product_code, interval, source), []).append(row)

        to_write: list[dict[str, object]] = []
        revisions_to_append: list[dict[str, object]] = []
        with self._write_lock:
            with Session(self._engine) as read_session:
                for (product_code, interval, source), group_rows in groups.items():
                    times = [str(r["bar_time_utc"]) for r in group_rows]
                    base_stmt = select(
                        KLineBarRecord.bar_time_utc,
                        KLineBarRecord.trade_date,
                        KLineBarRecord.open_price,
                        KLineBarRecord.high_price,
                        KLineBarRecord.low_price,
                        KLineBarRecord.close_price,
                        KLineBarRecord.pre_close,
                        KLineBarRecord.volume,
                        KLineBarRecord.turnover,
                        KLineBarRecord.available_at_utc,
                        KLineBarRecord.origin_source,
                        KLineBarRecord.collected_at_utc,
                        KLineBarRecord.raw_json,
                    ).where(
                        KLineBarRecord.product_code == product_code,
                        KLineBarRecord.interval == interval,
                        KLineBarRecord.source == source,
                    )
                    if len(times) <= 500:
                        existing_rows = read_session.execute(
                            base_stmt.where(KLineBarRecord.bar_time_utc.in_(times))
                        ).all()
                    else:
                        existing_rows = read_session.execute(
                            base_stmt.where(
                                KLineBarRecord.bar_time_utc >= min(times),
                                KLineBarRecord.bar_time_utc <= max(times),
                            )
                        ).all()
                    existing = {
                        str(row[0]): (row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9], row[10])
                        for row in existing_rows
                    }
                    existing_meta = {
                        str(row[0]): (float(row[5]), row[9], str(row[11]), str(row[12])) for row in existing_rows
                    }
                    # 找出已有主表行中尚未在修订表落档的 bar_time，确保修订前先保留旧版本
                    changed_existing_times: list[str] = []
                    for row in group_rows:
                        bar_time_str = str(row["bar_time_utc"])
                        fingerprint = (
                            row["trade_date"],
                            row["open_price"],
                            row["high_price"],
                            row["low_price"],
                            row["close_price"],
                            row["pre_close"],
                            row["volume"],
                            row["turnover"],
                            row["available_at_utc"],
                            row["origin_source"],
                        )
                        if existing.get(bar_time_str) != fingerprint:
                            to_write.append(row)
                            if bar_time_str in existing:
                                changed_existing_times.append(bar_time_str)

                    existing_rev_times: set[str] = set()
                    if changed_existing_times:
                        rev_stmt = (
                            select(KLineBarRevisionRecord.bar_time_utc)
                            .where(
                                KLineBarRevisionRecord.product_code == product_code,
                                KLineBarRevisionRecord.interval == interval,
                                KLineBarRevisionRecord.source == source,
                            )
                            .distinct()
                        )
                        if len(changed_existing_times) <= 500:
                            rev_rows = read_session.execute(
                                rev_stmt.where(KLineBarRevisionRecord.bar_time_utc.in_(changed_existing_times))
                            ).scalars()
                        else:
                            rev_rows = read_session.execute(
                                rev_stmt.where(
                                    KLineBarRevisionRecord.bar_time_utc >= min(changed_existing_times),
                                    KLineBarRevisionRecord.bar_time_utc <= max(changed_existing_times),
                                )
                            ).scalars()
                        existing_rev_times = {str(ts) for ts in rev_rows}

                    for row in group_rows:
                        bar_time_str = str(row["bar_time_utc"])
                        if row not in to_write:
                            continue
                        is_revision = bar_time_str in existing
                        if is_revision and bar_time_str not in existing_rev_times:
                            old_close, old_avail, old_collected, old_raw = existing_meta[bar_time_str]
                            revisions_to_append.append(
                                {
                                    "product_code": product_code,
                                    "interval": interval,
                                    "source": source,
                                    "bar_time_utc": bar_time_str,
                                    "effective_available_at_utc": self._resolve_effective_available_at(
                                        bar_time_utc=bar_time_str,
                                        interval=interval,
                                        available_at_utc=str(old_avail) if old_avail is not None else None,
                                        collected_at_utc=old_collected,
                                        is_revision=False,
                                    ),
                                    "collected_at_utc": old_collected,
                                    "available_at_utc": str(old_avail) if old_avail is not None else None,
                                    "close_price": old_close,
                                    "raw_json": old_raw,
                                }
                            )
                        avail_raw = row["available_at_utc"]
                        avail_str = str(avail_raw) if avail_raw is not None else None
                        revisions_to_append.append(
                            {
                                "product_code": product_code,
                                "interval": interval,
                                "source": source,
                                "bar_time_utc": bar_time_str,
                                "effective_available_at_utc": self._resolve_effective_available_at(
                                    bar_time_utc=bar_time_str,
                                    interval=interval,
                                    available_at_utc=avail_str,
                                    collected_at_utc=str(row["collected_at_utc"]),
                                    is_revision=is_revision,
                                ),
                                "collected_at_utc": str(row["collected_at_utc"]),
                                "available_at_utc": avail_str,
                                "close_price": float(row["close_price"]),  # type: ignore[arg-type]
                                "raw_json": str(row["raw_json"]),
                            }
                        )

            if not to_write:
                return counts

            with SQLiteDatabase.write_session(self._engine) as session:
                for idx in range(0, len(to_write), self._BATCH_SIZE):
                    chunk = to_write[idx : idx + self._BATCH_SIZE]
                    stmt = insert(KLineBarRecord).values(chunk)
                    stmt = stmt.on_conflict_do_update(
                        index_elements=["product_code", "interval", "source", "bar_time_utc"],
                        set_={
                            "trade_date": stmt.excluded.trade_date,
                            "open_price": stmt.excluded.open_price,
                            "high_price": stmt.excluded.high_price,
                            "low_price": stmt.excluded.low_price,
                            "close_price": stmt.excluded.close_price,
                            "pre_close": stmt.excluded.pre_close,
                            "volume": stmt.excluded.volume,
                            "turnover": stmt.excluded.turnover,
                            "collected_at_utc": stmt.excluded.collected_at_utc,
                            "available_at_utc": stmt.excluded.available_at_utc,
                            "origin_source": stmt.excluded.origin_source,
                            "raw_json": stmt.excluded.raw_json,
                        },
                    )
                    session.execute(stmt)
                for idx in range(0, len(revisions_to_append), self._BATCH_SIZE):
                    rev_chunk = revisions_to_append[idx : idx + self._BATCH_SIZE]
                    session.execute(insert(KLineBarRevisionRecord).values(rev_chunk))
        for row in to_write:
            counts[str(row["interval"])] = counts.get(str(row["interval"]), 0) + 1
        return counts

    def save_klines(self, bars: list[KLineBar]) -> int:
        """批量按品种、周期、来源及时间增量写入。"""
        series: dict[str, list[KLineBar]] = {}
        for bar in bars:
            series.setdefault(bar.interval, []).append(bar)
        return sum(self.save_klines_with_counts(series).values())

    def save_time_sharing(self, points: list[TimeSharingPoint]) -> int:
        """批量按 (品种, 分时颗粒度, 来源, 交易时间) 增量写入：仅插入新点或更新价格/量额变化的点。"""
        if not points:
            return 0
        deduped: dict[tuple[str, str, str, str], dict[str, object]] = {}
        for point in points:
            trade_time_utc = self._format_utc(point.trade_time)
            key = (point.product_code, point.granularity, point.source, trade_time_utc)
            deduped[key] = {
                "product_code": point.product_code,
                "granularity": point.granularity,
                "source": point.source,
                "trade_time_utc": trade_time_utc,
                "show_time": point.show_time,
                "last_price": point.last_price,
                "pre_close": point.pre_close,
                "change_percent": point.change_percent,
                "trade_volume": point.trade_volume,
                "total_volume": point.total_volume,
                "turnover": point.turnover,
                "collected_at_utc": self._format_utc(point.collected_at),
                "raw_json": point.model_dump_json(),
            }
        groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
        for (product_code, granularity, source, _trade_time), row in deduped.items():
            groups.setdefault((product_code, granularity, source), []).append(row)

        to_write: list[dict[str, object]] = []
        with self._write_lock:
            with Session(self._engine) as read_session:
                for (product_code, granularity, source), group_rows in groups.items():
                    times = [str(r["trade_time_utc"]) for r in group_rows]
                    existing_rows = read_session.execute(
                        select(
                            TimeSharingRecord.trade_time_utc,
                            TimeSharingRecord.show_time,
                            TimeSharingRecord.last_price,
                            TimeSharingRecord.pre_close,
                            TimeSharingRecord.change_percent,
                            TimeSharingRecord.trade_volume,
                            TimeSharingRecord.total_volume,
                            TimeSharingRecord.turnover,
                        ).where(
                            TimeSharingRecord.product_code == product_code,
                            TimeSharingRecord.granularity == granularity,
                            TimeSharingRecord.source == source,
                            TimeSharingRecord.trade_time_utc >= min(times),
                            TimeSharingRecord.trade_time_utc <= max(times),
                        )
                    ).all()
                    existing = {
                        row[0]: (row[1], row[2], row[3], row[4], row[5], row[6], row[7]) for row in existing_rows
                    }
                    for row in group_rows:
                        fp = (
                            row["show_time"],
                            row["last_price"],
                            row["pre_close"],
                            row["change_percent"],
                            row["trade_volume"],
                            row["total_volume"],
                            row["turnover"],
                        )
                        if existing.get(str(row["trade_time_utc"])) != fp:
                            to_write.append(row)

            if not to_write:
                return 0

            with SQLiteDatabase.write_session(self._engine) as session:
                for idx in range(0, len(to_write), self._BATCH_SIZE):
                    chunk = to_write[idx : idx + self._BATCH_SIZE]
                    stmt = insert(TimeSharingRecord).values(chunk)
                    stmt = stmt.on_conflict_do_update(
                        index_elements=["product_code", "granularity", "source", "trade_time_utc"],
                        set_={
                            "show_time": stmt.excluded.show_time,
                            "last_price": stmt.excluded.last_price,
                            "pre_close": stmt.excluded.pre_close,
                            "change_percent": stmt.excluded.change_percent,
                            "trade_volume": stmt.excluded.trade_volume,
                            "total_volume": stmt.excluded.total_volume,
                            "turnover": stmt.excluded.turnover,
                            "collected_at_utc": stmt.excluded.collected_at_utc,
                            "raw_json": stmt.excluded.raw_json,
                        },
                    )
                    session.execute(stmt)
        return len(to_write)

    def query_klines(
        self,
        product_code: str,
        interval: str,
        *,
        source: str | tuple[str, ...] | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int | None = 500,
    ) -> list[KLineBar]:
        """按品种与周期查询已持久化的 K 线序列（按时间升序返回）。"""
        if limit is not None and limit < 0:
            raise ValueError("limit 不能为负数")
        if limit == 0:
            return []
        stmt = select(KLineBarRecord.raw_json).where(
            KLineBarRecord.product_code == product_code,
            KLineBarRecord.interval == interval,
        )
        if isinstance(source, tuple):
            stmt = stmt.where(KLineBarRecord.source.in_(source))
        elif source is not None:
            stmt = stmt.where(KLineBarRecord.source == source)
        if start_time is not None:
            stmt = stmt.where(KLineBarRecord.bar_time_utc >= self._format_utc(start_time))
        if end_time is not None:
            stmt = stmt.where(KLineBarRecord.bar_time_utc <= self._format_utc(end_time))
        stmt = stmt.order_by(desc(KLineBarRecord.bar_time_utc), desc(KLineBarRecord.id)).limit(limit)
        with Session(self._engine) as session:
            rows = session.execute(stmt).scalars().all()
        items = [KLineBar.model_validate_json(raw) for raw in rows]
        items.reverse()
        return items

    def query_kline_signature(
        self,
        product_code: str,
        interval: str,
        *,
        source: str | tuple[str, ...] | None = None,
        start_time: datetime | None = None,
    ) -> tuple[int, str | None, str | None, str | None]:
        """轻量查询指定 K 线序列的 (条数, 最新 bar_time, 最新 available_at, 最新 collected_at) 签名。"""
        stmt = select(
            func.count(KLineBarRecord.id),
            func.max(KLineBarRecord.bar_time_utc),
            func.max(KLineBarRecord.available_at_utc),
            func.max(KLineBarRecord.collected_at_utc),
        ).where(
            KLineBarRecord.product_code == product_code,
            KLineBarRecord.interval == interval,
        )
        if isinstance(source, tuple):
            stmt = stmt.where(KLineBarRecord.source.in_(source))
        elif source is not None:
            stmt = stmt.where(KLineBarRecord.source == source)
        if start_time is not None:
            stmt = stmt.where(KLineBarRecord.bar_time_utc >= self._format_utc(start_time))
        with Session(self._engine) as session:
            row = session.execute(stmt).one()
        return (
            int(row[0] or 0),
            str(row[1]) if row[1] is not None else None,
            str(row[2]) if row[2] is not None else None,
            str(row[3]) if row[3] is not None else None,
        )

    def query_klines_as_of_with_version(
        self,
        product_code: str,
        interval: str,
        *,
        as_of_cutoff: datetime,
        source: str | tuple[str, ...] | None = None,
        start_time: datetime | None = None,
        limit: int | None = 5000,
        include_delayed_within_window: bool = False,
        strict_pit: bool = False,
        derived_clocks: dict[tuple[str, str], str] | None = None,
    ) -> tuple[list[KLineBar], dict[str, str | int | None]]:
        """按截止时点精确返回当时可见的 K 线版本序列及其可追溯输入版本摘要。

        支持按单一来源与起始时间过滤；当 SQL 列与 raw_json 的 available_at 不一致时，
        取两者较晚时刻作为保守可见时间；strict_pit=True 时排除缺乏原生/派生可见时间证据的行。
        """
        if limit is not None and limit < 0:
            raise ValueError("limit 不能为负数")
        cutoff_utc = (
            as_of_cutoff.astimezone(UTC) if as_of_cutoff.tzinfo is not None else as_of_cutoff.replace(tzinfo=UTC)
        )
        cutoff_iso = self._format_utc(cutoff_utc)
        start_iso = self._format_utc(start_time) if start_time is not None else None
        if limit == 0:
            return [], {
                "product_code": product_code,
                "interval": interval,
                "source": source if isinstance(source, str) else None,
                "as_of_cutoff": cutoff_iso,
                "bar_count": 0,
                "max_revision_id": None,
                "missing_clock_skipped": 0,
                "clock_mismatch_count": 0,
                "derived_clock_used_count": 0,
                "content_sha256": hashlib.sha256(b"").hexdigest(),
            }
        delta = self._INTERVAL_DELTAS.get(interval, timedelta(days=1))
        max_closed_bar_iso = self._format_utc(cutoff_utc - delta)
        has_revisions = self._has_revision_table()

        def _apply_source_filter(stmt: Any, col: Any) -> Any:
            if isinstance(source, tuple):
                return stmt.where(col.in_(source))
            if source is not None:
                return stmt.where(col == source)
            return stmt

        with Session(self._engine) as session:
            # 1. 汇总截至 cutoff 可见的不同 bar_time（合并修订表与旧库主表回退行）
            distinct_times: set[str] = set()
            if has_revisions:
                rev_times_stmt = select(KLineBarRevisionRecord.bar_time_utc).where(
                    KLineBarRevisionRecord.product_code == product_code,
                    KLineBarRevisionRecord.interval == interval,
                    KLineBarRevisionRecord.bar_time_utc <= max_closed_bar_iso,
                    KLineBarRevisionRecord.effective_available_at_utc <= cutoff_iso,
                )
                rev_times_stmt = _apply_source_filter(rev_times_stmt, KLineBarRevisionRecord.source)  # type: ignore[assignment]
                if start_iso is not None:
                    rev_times_stmt = rev_times_stmt.where(KLineBarRevisionRecord.bar_time_utc >= start_iso)
                rev_times_stmt = rev_times_stmt.distinct().order_by(desc(KLineBarRevisionRecord.bar_time_utc))
                if limit is not None:
                    rev_times_stmt = rev_times_stmt.limit(limit)
                distinct_times.update(str(ts) for ts in session.execute(rev_times_stmt).scalars().all())

            legacy_times_stmt = select(KLineBarRecord.bar_time_utc).where(
                KLineBarRecord.product_code == product_code,
                KLineBarRecord.interval == interval,
                KLineBarRecord.bar_time_utc <= max_closed_bar_iso,
                or_(
                    KLineBarRecord.available_at_utc.is_(None),
                    KLineBarRecord.available_at_utc <= cutoff_iso,
                ),
            )
            legacy_times_stmt = _apply_source_filter(legacy_times_stmt, KLineBarRecord.source)  # type: ignore[assignment]
            if start_iso is not None:
                legacy_times_stmt = legacy_times_stmt.where(KLineBarRecord.bar_time_utc >= start_iso)
            legacy_times_stmt = legacy_times_stmt.distinct().order_by(desc(KLineBarRecord.bar_time_utc))
            if limit is not None:
                legacy_times_stmt = legacy_times_stmt.limit(limit)
            distinct_times.update(str(ts) for ts in session.execute(legacy_times_stmt).scalars().all())

            if not distinct_times:
                return [], {
                    "product_code": product_code,
                    "interval": interval,
                    "source": source if isinstance(source, str) else None,
                    "as_of_cutoff": cutoff_iso,
                    "bar_count": 0,
                    "max_revision_id": None,
                    "missing_clock_skipped": 0,
                    "clock_mismatch_count": 0,
                    "derived_clock_used_count": 0,
                    "content_sha256": hashlib.sha256(b"").hexdigest(),
                }

            selected_times = (
                sorted(distinct_times, reverse=True)[:limit] if limit is not None else sorted(distinct_times)
            )
            earliest_bar_time = min(selected_times)
            upper_bar_time = cutoff_iso if include_delayed_within_window else max_closed_bar_iso

            # 2. 对每个 (source, bar_time_utc) 优先从修订历史表选出 cutoff 时刻可见的最新版本
            chosen: dict[tuple[str, str], tuple[str, int, str, int | None, bool]] = {}
            seen_rev_keys: set[tuple[str, str]] = set()
            if has_revisions:
                rev_window_stmt = select(
                    KLineBarRevisionRecord.id,
                    KLineBarRevisionRecord.source,
                    KLineBarRevisionRecord.bar_time_utc,
                    KLineBarRevisionRecord.effective_available_at_utc,
                    KLineBarRevisionRecord.raw_json,
                ).where(
                    KLineBarRevisionRecord.product_code == product_code,
                    KLineBarRevisionRecord.interval == interval,
                    KLineBarRevisionRecord.bar_time_utc >= earliest_bar_time,
                    KLineBarRevisionRecord.bar_time_utc <= upper_bar_time,
                )
                rev_window_stmt = _apply_source_filter(rev_window_stmt, KLineBarRevisionRecord.source)  # type: ignore[assignment]
                rev_all_rows = session.execute(rev_window_stmt).all()
                for row in rev_all_rows:
                    rev_id = int(row[0])
                    src = str(row[1])
                    bt = str(row[2])
                    eff_avail = str(row[3])
                    raw_json = str(row[4])
                    key = (src, bt)
                    seen_rev_keys.add(key)
                    if not include_delayed_within_window and eff_avail > cutoff_iso:
                        continue
                    prev = chosen.get(key)
                    if prev is None or (eff_avail, rev_id) > (prev[0], prev[1]):
                        chosen[key] = (eff_avail, rev_id, raw_json, rev_id, False)

            # 3. 仅对从未进入修订表的旧库行回退读取主表，避免已存在修订历史的 key 泄漏新值
            legacy_window_stmt = select(
                KLineBarRecord.id,
                KLineBarRecord.source,
                KLineBarRecord.bar_time_utc,
                KLineBarRecord.available_at_utc,
                KLineBarRecord.raw_json,
            ).where(
                KLineBarRecord.product_code == product_code,
                KLineBarRecord.interval == interval,
                KLineBarRecord.bar_time_utc >= earliest_bar_time,
                KLineBarRecord.bar_time_utc <= upper_bar_time,
            )
            legacy_window_stmt = _apply_source_filter(legacy_window_stmt, KLineBarRecord.source)  # type: ignore[assignment]
            if not include_delayed_within_window:
                legacy_window_stmt = legacy_window_stmt.where(
                    or_(
                        KLineBarRecord.available_at_utc.is_(None),
                        KLineBarRecord.available_at_utc <= cutoff_iso,
                    )
                )
            missing_clock_skipped = 0
            derived_clock_used_count = 0
            for row in session.execute(legacy_window_stmt).all():
                src = str(row[1])
                bt = str(row[2])
                key = (src, bt)
                if key in seen_rev_keys or key in chosen:
                    continue
                sql_avail = str(row[3]) if row[3] is not None else None
                used_derived = False
                if sql_avail is None:
                    if derived_clocks is not None and key in derived_clocks:
                        eff_avail = derived_clocks[key]
                        used_derived = True
                        derived_clock_used_count += 1
                    elif strict_pit:
                        missing_clock_skipped += 1
                        continue
                    else:
                        eff_avail = self._bar_end_utc(bt, interval)
                else:
                    eff_avail = sql_avail
                if not include_delayed_within_window and eff_avail > cutoff_iso:
                    continue
                chosen[key] = (eff_avail, int(row[0]), str(row[4]), None, used_derived)

        ordered = sorted(
            ((bt, src, item[1], item[2], item[3], item[0]) for (src, bt), item in chosen.items()),
            key=operator.itemgetter(0, 1, 2),
        )
        bars: list[KLineBar] = []
        clock_mismatch_count = 0
        hasher = hashlib.sha256()
        max_rev_id: int | None = None
        for bt, src, _row_id, raw, rev_id, eff_avail_iso in ordered:
            bar = KLineBar.model_validate_json(raw)
            eff_avail_dt = datetime.fromisoformat(eff_avail_iso)
            raw_avail_dt = (
                bar.available_at.astimezone(UTC)
                if bar.available_at is not None and bar.available_at.tzinfo is not None
                else (bar.available_at.replace(tzinfo=UTC) if bar.available_at is not None else None)
            )
            if raw_avail_dt is not None and abs((raw_avail_dt - eff_avail_dt).total_seconds()) > 1e-3:
                clock_mismatch_count += 1
                conservative_dt = max(raw_avail_dt, eff_avail_dt)
                if not include_delayed_within_window and conservative_dt > cutoff_utc:
                    continue
                bar = bar.model_copy(update={"available_at": conservative_dt})
            elif raw_avail_dt is None:
                bar = bar.model_copy(update={"available_at": eff_avail_dt})
            bars.append(bar)
            hasher.update(f"{bt}|{src}|{rev_id or 0}|{eff_avail_iso}|{raw}\n".encode())
            if rev_id is not None and (max_rev_id is None or rev_id > max_rev_id):
                max_rev_id = rev_id
        version_meta: dict[str, str | int | None] = {
            "product_code": product_code,
            "interval": interval,
            "source": source if isinstance(source, str) else None,
            "as_of_cutoff": cutoff_iso,
            "bar_count": len(bars),
            "max_revision_id": max_rev_id,
            "missing_clock_skipped": missing_clock_skipped,
            "clock_mismatch_count": clock_mismatch_count,
            "derived_clock_used_count": derived_clock_used_count,
            "content_sha256": hasher.hexdigest(),
        }
        return bars, version_meta

    def query_klines_as_of(
        self,
        product_code: str,
        interval: str,
        *,
        as_of_cutoff: datetime,
        source: str | tuple[str, ...] | None = None,
        start_time: datetime | None = None,
        limit: int | None = 5000,
        include_delayed_within_window: bool = False,
        strict_pit: bool = False,
        derived_clocks: dict[tuple[str, str], str] | None = None,
    ) -> list[KLineBar]:
        """按 max(柱结束时间, available_at) <= 截止时刻选出当时可见版本序列。"""
        bars, _ = self.query_klines_as_of_with_version(
            product_code,
            interval,
            as_of_cutoff=as_of_cutoff,
            source=source,
            start_time=start_time,
            limit=limit,
            include_delayed_within_window=include_delayed_within_window,
            strict_pit=strict_pit,
            derived_clocks=derived_clocks,
        )
        return bars

    def list_distinct_series_keys(
        self,
        *,
        products: list[str] | tuple[str, ...] | None = None,
        intervals: list[str] | tuple[str, ...] | None = None,
        source: str | None = None,
    ) -> list[tuple[str, str, str]]:
        """按 (product_code, source, interval) 列出所有去重的 K 线序列键，防止多来源混并。"""
        stmt = select(
            KLineBarRecord.product_code,
            KLineBarRecord.source,
            KLineBarRecord.interval,
        ).distinct()
        if products:
            stmt = stmt.where(KLineBarRecord.product_code.in_(list(products)))
        if intervals:
            stmt = stmt.where(KLineBarRecord.interval.in_(list(intervals)))
        if source is not None:
            stmt = stmt.where(KLineBarRecord.source == source)
        stmt = stmt.order_by(KLineBarRecord.product_code, KLineBarRecord.source, KLineBarRecord.interval)
        with Session(self._engine) as session:
            rows = session.execute(stmt).all()
        return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]

    def query_time_sharing(
        self,
        product_code: str,
        granularity: str = "m1",
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 1500,
    ) -> list[TimeSharingPoint]:
        """按品种与颗粒度查询已持久化的分时走势序列（按时间升序返回）。"""
        stmt = select(TimeSharingRecord.raw_json).where(
            TimeSharingRecord.product_code == product_code,
            TimeSharingRecord.granularity == granularity,
        )
        if start_time is not None:
            stmt = stmt.where(TimeSharingRecord.trade_time_utc >= self._format_utc(start_time))
        if end_time is not None:
            stmt = stmt.where(TimeSharingRecord.trade_time_utc <= self._format_utc(end_time))
        stmt = stmt.order_by(desc(TimeSharingRecord.trade_time_utc), desc(TimeSharingRecord.id)).limit(limit)
        with Session(self._engine) as session:
            rows = session.execute(stmt).scalars().all()
        items = [TimeSharingPoint.model_validate_json(raw) for raw in rows]
        items.reverse()
        return items
