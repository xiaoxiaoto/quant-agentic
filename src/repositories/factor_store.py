"""纯 SQLite PIT 因子快照仓储与进程内 LRU 缓存。

统一承接离线滚动 OOF 因子与线上实时因子写入，严格按 available_at <= as_of 执行 PIT 过滤。
"""

import json
from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import ClassVar

from sqlalchemy import desc, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from src.commons.logging import LogManager
from src.contracts.domains.feature import FactorSnapshot
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.database import FactorSnapshotRecord, SQLiteDatabase

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FactorStoreRepository:
    """基于 SQLite 宽行表与进程内 LRU 的 PIT 因子存储。"""

    _DEFAULT_CACHE_SIZE: ClassVar[int] = 512
    _BATCH_SIZE: ClassVar[int] = 400

    def __init__(self, database_path: str | Path, *, cache_size: int = _DEFAULT_CACHE_SIZE) -> None:
        self._path = Path(database_path)
        self._engine = SQLiteDatabase.create_engine_for_path(self._path)
        self._lock = RLock()
        self._cache_size = max(16, cache_size)
        self._cache: OrderedDict[tuple[str, str, str, str, bool], FactorSnapshot] = OrderedDict()

    @staticmethod
    def _to_utc_iso(dt: datetime) -> str:
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        return utc_dt.isoformat()

    @staticmethod
    def _parse_utc(raw: str) -> datetime:
        parsed = datetime.fromisoformat(raw)
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    @classmethod
    def _row_to_snapshot(cls, row: FactorSnapshotRecord, *, cutoff_utc: str | None = None) -> FactorSnapshot:
        raw_factors = json.loads(row.factors_json)
        factors: dict[str, float | None] = {str(k): (None if v is None else float(v)) for k, v in raw_factors.items()}
        label_available = cls._parse_utc(row.label_available_at_utc) if row.label_available_at_utc else None
        label_value = None if row.label_net_return is None else float(row.label_net_return)
        # 若指定 PIT 截止时刻，仅在标签已成熟（label_available_at <= cutoff）时暴露收益标签
        if cutoff_utc is not None:
            if row.label_available_at_utc is None or row.label_available_at_utc > cutoff_utc:
                label_value = None
                label_available = None
                factors.pop("label_net_return", None)
        return FactorSnapshot(
            instrument_id=row.instrument_id,
            bar_freq=row.bar_freq,
            as_of=cls._parse_utc(row.as_of_utc),
            available_at=cls._parse_utc(row.available_at_utc),
            horizon=HoldingPeriod(row.horizon),
            model_version=row.model_version,
            is_oof=row.is_oof,
            quality_flag=row.quality_flag,
            factors=factors,
            label_net_return=label_value,
            label_available_at=label_available,
        )

    def _put_cache(self, snapshot: FactorSnapshot) -> None:
        key = (
            snapshot.instrument_id,
            snapshot.bar_freq,
            snapshot.horizon.value,
            snapshot.model_version,
            snapshot.is_oof,
        )
        with self._lock:
            existing = self._cache.get(key)
            if existing is None or snapshot.available_at >= existing.available_at:
                self._cache[key] = snapshot
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)

    def upsert_snapshot(self, snapshot: FactorSnapshot) -> None:
        """写入单条 PIT 因子快照并刷新进程内 LRU 缓存。"""
        self.upsert_batch([snapshot])

    def upsert_batch(self, snapshots: Sequence[FactorSnapshot]) -> int:
        """按短事务分批写入 PIT 因子快照，避免大批量 OOF 回填长时间占用 SQLite 写锁。"""
        if not snapshots:
            return 0
        written = 0
        for start in range(0, len(snapshots), self._BATCH_SIZE):
            chunk = snapshots[start : start + self._BATCH_SIZE]
            rows = [
                {
                    "instrument_id": item.instrument_id,
                    "bar_freq": item.bar_freq,
                    "as_of_utc": self._to_utc_iso(item.as_of),
                    "available_at_utc": self._to_utc_iso(item.available_at),
                    "horizon": item.horizon.value,
                    "model_version": item.model_version,
                    "is_oof": item.is_oof,
                    "quality_flag": item.quality_flag,
                    "factors_json": json.dumps(
                        {k: v for k, v in item.factors.items() if k != "label_net_return"},
                        ensure_ascii=False,
                    ),
                    "label_net_return": (
                        item.label_net_return
                        if item.label_net_return is not None
                        else item.factors.get("label_net_return")
                    ),
                    "label_available_at_utc": (
                        self._to_utc_iso(item.label_available_at) if item.label_available_at is not None else None
                    ),
                }
                for item in chunk
            ]
            stmt = insert(FactorSnapshotRecord).values(rows)
            upsert_stmt = stmt.on_conflict_do_update(
                index_elements=[
                    FactorSnapshotRecord.instrument_id,
                    FactorSnapshotRecord.bar_freq,
                    FactorSnapshotRecord.as_of_utc,
                    FactorSnapshotRecord.horizon,
                    FactorSnapshotRecord.model_version,
                    FactorSnapshotRecord.is_oof,
                ],
                set_={
                    "available_at_utc": stmt.excluded.available_at_utc,
                    "quality_flag": stmt.excluded.quality_flag,
                    "factors_json": stmt.excluded.factors_json,
                    "label_net_return": stmt.excluded.label_net_return,
                    "label_available_at_utc": stmt.excluded.label_available_at_utc,
                },
            )
            with SQLiteDatabase.write_session(self._engine) as session:
                session.execute(upsert_stmt)
            for item in chunk:
                self._put_cache(item)
            written += len(chunk)
        return written

    def get_latest_as_of(
        self,
        *,
        instrument_id: str,
        as_of: datetime,
        bar_freq: str = "60m",
        horizon: HoldingPeriod = HoldingPeriod.W1,
        model_version: str | None = None,
        is_oof: bool = False,
    ) -> FactorSnapshot | None:
        """严格按 available_at <= as_of 查询最新可用 PIT 因子快照，并按标签成熟时间过滤未来收益。"""
        cutoff = self._to_utc_iso(as_of)
        # 每次以 SQLite 索引确认最新合格行，避免其他仓储实例写入后进程内缓存返回旧值
        query = (
            select(FactorSnapshotRecord)
            .where(
                FactorSnapshotRecord.instrument_id == instrument_id,
                FactorSnapshotRecord.bar_freq == bar_freq,
                FactorSnapshotRecord.horizon == horizon.value,
                FactorSnapshotRecord.is_oof == is_oof,
                FactorSnapshotRecord.available_at_utc <= cutoff,
                FactorSnapshotRecord.as_of_utc <= cutoff,
            )
            .order_by(desc(FactorSnapshotRecord.available_at_utc), desc(FactorSnapshotRecord.as_of_utc))
            .limit(1)
        )
        if model_version is not None:
            query = query.where(FactorSnapshotRecord.model_version == model_version)
        with Session(self._engine) as session:
            row = session.execute(query).scalar_one_or_none()
        if row is None:
            return None
        snapshot = self._row_to_snapshot(row, cutoff_utc=cutoff)
        self._put_cache(snapshot)
        return snapshot

    def load_series(
        self,
        *,
        instrument_id: str,
        bar_freq: str = "60m",
        horizon: HoldingPeriod = HoldingPeriod.W1,
        start_at: datetime | None = None,
        end_at: datetime | None = None,
        is_oof: bool = True,
        model_version: str | None = None,
    ) -> list[FactorSnapshot]:
        """按观测时间升序读取离线训练或回测使用的 PIT 因子序列。"""
        query = select(FactorSnapshotRecord).where(
            FactorSnapshotRecord.instrument_id == instrument_id,
            FactorSnapshotRecord.bar_freq == bar_freq,
            FactorSnapshotRecord.horizon == horizon.value,
            FactorSnapshotRecord.is_oof == is_oof,
        )
        if model_version is not None:
            query = query.where(FactorSnapshotRecord.model_version == model_version)
        if start_at is not None:
            query = query.where(FactorSnapshotRecord.as_of_utc >= self._to_utc_iso(start_at))
        end_iso: str | None = None
        if end_at is not None:
            end_iso = self._to_utc_iso(end_at)
            query = query.where(
                FactorSnapshotRecord.as_of_utc <= end_iso,
                FactorSnapshotRecord.available_at_utc <= end_iso,
            )
        query = query.order_by(FactorSnapshotRecord.as_of_utc.asc())
        with Session(self._engine) as session:
            rows = session.execute(query).scalars().all()
        return [self._row_to_snapshot(row, cutoff_utc=end_iso) for row in rows]
