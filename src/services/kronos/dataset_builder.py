"""Kronos 多周期 K 线 PIT 数据集构造器：支持 SGE-Au99.99、WG-XAUUSD 及多周期 K 线加载与对齐。"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np

from src.commons.logging import LogManager
from src.contracts.domains.kronos import KronosDatasetManifest, KronosFreq
from src.contracts.domains.market_bar import (
    SGE_AU9999_PRODUCT,
    XAUUSD_MERGED_SOURCE,
    XAUUSD_PRODUCT,
    KLineBar,
    KLineSource,
)
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import KronosDatasetError
from src.contracts.schemas.kronos import KronosPrepareReport, KronosPrepareRequest
from src.repositories.market_bar import MarketBarRepository
from src.services.decision.cost_calculator import CostCalculator
from src.services.market.session_calendar import SessionCalendar

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class KronosDatasetBuilder:
    """从本地 SQLite 多周期 K 线仓储按 PIT 构造 Kronos 训练、回测与推理窗口。"""

    _FREQ_MINUTES: ClassVar[dict[KronosFreq, int]] = {
        "m5": 5,
        "m15": 15,
        "m30": 30,
        "m60": 60,
        "4h": 240,
        "day": 1440,
        "week": 10080,
    }
    _DAY_HORIZON_STEPS: ClassVar[dict[HoldingPeriod, int]] = {
        HoldingPeriod.H1: 1,
        HoldingPeriod.H4: 1,
        HoldingPeriod.D1: 1,
        HoldingPeriod.D3: 3,
        HoldingPeriod.W1: 5,
        HoldingPeriod.W2: 10,
        HoldingPeriod.M1: 22,
    }
    _HORIZON_MINUTES: ClassVar[dict[HoldingPeriod, int]] = {
        HoldingPeriod.H1: 60,
        HoldingPeriod.H4: 240,
        HoldingPeriod.D1: 1440,
        HoldingPeriod.D3: 4320,
        HoldingPeriod.W1: 10080,
        HoldingPeriod.W2: 20160,
        HoldingPeriod.M1: 43200,
    }
    _SOURCE_PRIORITY: ClassVar[dict[str, int]] = {
        "sge_daily": 10,
        XAUUSD_MERGED_SOURCE: 10,
        "dukascopy_bid": 8,
        "histdata_bid": 6,
        "jd_public_kline": 5,
        "jd_sim_kline": 4,
    }

    MANIFEST_NAME: ClassVar[str] = "manifest.json"
    ARRAYS_NAME: ClassVar[str] = "arrays.npz"

    def __init__(
        self,
        market_bars: MarketBarRepository,
        calendar: SessionCalendar,
        *,
        fee_rule: FeeRule | None = None,
    ) -> None:
        self._market_bars = market_bars
        self._calendar = calendar
        self._fee_rule = fee_rule or FeeRule()
        self._cost = CostCalculator(self._fee_rule)

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @classmethod
    def _floor_4h_utc(cls, dt: datetime) -> datetime:
        """将时间向下对齐至 4 小时 UTC 边界。"""
        ts = cls._to_utc(dt)
        return ts.replace(hour=(ts.hour // 4) * 4, minute=0, second=0, microsecond=0)

    @staticmethod
    def _default_source(product_code: str, freq: KronosFreq) -> KLineSource | None:
        if product_code == SGE_AU9999_PRODUCT and freq == "day":
            return "sge_daily"
        if product_code == XAUUSD_PRODUCT:
            return XAUUSD_MERGED_SOURCE
        return None

    @staticmethod
    def _is_valid_bar(bar: KLineBar) -> bool:
        values = (bar.open_price, bar.high_price, bar.low_price, bar.close_price)
        if not all(math.isfinite(v) and v > 0 for v in values):
            return False
        low_ok = bar.low_price <= min(bar.open_price, bar.close_price)
        high_ok = max(bar.open_price, bar.close_price) <= bar.high_price
        if not (low_ok and high_ok):
            return False
        return not any(v is not None and (not math.isfinite(v) or v < 0) for v in (bar.volume, bar.turnover))

    @classmethod
    def _dedupe_bars(cls, bars: list[KLineBar]) -> list[KLineBar]:
        by_time: dict[int, KLineBar] = {}
        for bar in bars:
            if not cls._is_valid_bar(bar):
                continue
            key = round(cls._to_utc(bar.bar_time).timestamp())
            current = by_time.get(key)
            if current is None:
                by_time[key] = bar
                continue
            cur_rank = (cls._SOURCE_PRIORITY.get(current.source, 0), cls._to_utc(current.collected_at))
            new_rank = (cls._SOURCE_PRIORITY.get(bar.source, 0), cls._to_utc(bar.collected_at))
            if new_rank >= cur_rank:
                by_time[key] = bar
        return [by_time[key] for key in sorted(by_time)]

    @classmethod
    def _resample_4h(cls, hourly_bars: list[KLineBar]) -> list[KLineBar]:
        """当本地库未直接存储 4h 周期时，由 m60 小时线无前视聚合生成 4h K 线。"""
        buckets: dict[datetime, list[KLineBar]] = {}
        for bar in hourly_bars:
            bucket_time = cls._floor_4h_utc(bar.bar_time)
            buckets.setdefault(bucket_time, []).append(bar)
        result: list[KLineBar] = []
        for bucket_time in sorted(buckets):
            group = sorted(buckets[bucket_time], key=lambda item: cls._to_utc(item.bar_time))
            volumes = [float(item.volume) for item in group if item.volume is not None]
            turnovers = [float(item.turnover) for item in group if item.turnover is not None]
            available = [cls._to_utc(item.available_at) for item in group if item.available_at is not None]
            bucket_close = bucket_time + timedelta(hours=4)
            collected = max(cls._to_utc(item.collected_at) for item in group)
            result.append(
                KLineBar(
                    product_code=group[0].product_code,
                    interval="4h",
                    source=group[-1].source,
                    bar_time=bucket_time,
                    trade_date=bucket_time.date().isoformat(),
                    open_price=group[0].open_price,
                    high_price=max(item.high_price for item in group),
                    low_price=min(item.low_price for item in group),
                    close_price=group[-1].close_price,
                    pre_close=group[0].pre_close,
                    volume=sum(volumes) if volumes else None,
                    turnover=sum(turnovers) if turnovers else None,
                    collected_at=collected,
                    available_at=max([bucket_close, *available]),
                    origin_source=group[-1].origin_source,
                )
            )
        return result

    @classmethod
    def _compute_query_limit(
        cls,
        limit: int | None,
        *,
        multi_source: bool = False,
        resample_ratio: int = 1,
    ) -> int | None:
        """根据多源去重与周期聚合倍率计算底层仓储查询行数上限。"""
        if limit is None:
            return None
        # 预留少量尾部余量，覆盖 PIT 可用时间过滤、异常脏柱剔除及 4h 首尾桶对齐
        padded = limit + 4
        source_factor = len(cls._SOURCE_PRIORITY) if multi_source else 1
        return padded * resample_ratio * source_factor

    @property
    def calendar(self) -> SessionCalendar:
        """返回交易时段日历实例。"""
        return self._calendar

    @classmethod
    def horizon_steps(cls, horizon: HoldingPeriod, freq: KronosFreq) -> int:
        """计算目标持有期在给定 K 线周期下对应的前瞻 K 线根数。"""
        if freq == "day":
            return cls._DAY_HORIZON_STEPS[horizon]
        if freq == "week":
            return max(1, round(cls._DAY_HORIZON_STEPS[horizon] / 5.0))
        return max(1, round(cls._HORIZON_MINUTES[horizon] / cls._FREQ_MINUTES[freq]))

    def load_klines(
        self,
        product_code: str,
        freq: KronosFreq,
        *,
        source: KLineSource | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        as_of: datetime | None = None,
        limit: int | None = None,
    ) -> list[KLineBar]:
        """按标的、周期与 PIT 截止时间加载并去重多周期 K 线。"""
        if limit is not None:
            if limit < 0:
                raise ValueError("limit 不能为负数")
            if limit == 0:
                return []
        resolved_source = source if source is not None else self._default_source(product_code, freq)
        query_end = end_time
        if as_of is not None:
            as_of_utc = self._to_utc(as_of)
            query_end = as_of_utc if query_end is None else min(self._to_utc(query_end), as_of_utc)
        primary_limit = self._compute_query_limit(limit, multi_source=resolved_source is None)
        bars = self._market_bars.query_klines(
            product_code,
            freq,
            source=resolved_source,
            start_time=start_time,
            end_time=query_end,
            limit=primary_limit,
        )
        if not bars and resolved_source is not None and source is None:
            fallback_limit = self._compute_query_limit(limit, multi_source=True)
            bars = self._market_bars.query_klines(
                product_code,
                freq,
                source=None,
                start_time=start_time,
                end_time=query_end,
                limit=fallback_limit,
            )
        if not bars and freq == "4h":
            aligned_start = self._floor_4h_utc(start_time) if start_time is not None else None
            hourly_primary_limit = self._compute_query_limit(
                limit,
                multi_source=resolved_source is None,
                resample_ratio=4,
            )
            hourly = self._market_bars.query_klines(
                product_code,
                "m60",
                source=resolved_source,
                start_time=aligned_start,
                end_time=query_end,
                limit=hourly_primary_limit,
            )
            if not hourly and resolved_source is not None and source is None:
                hourly_fallback_limit = self._compute_query_limit(
                    limit,
                    multi_source=True,
                    resample_ratio=4,
                )
                hourly = self._market_bars.query_klines(
                    product_code,
                    "m60",
                    source=None,
                    start_time=aligned_start,
                    end_time=query_end,
                    limit=hourly_fallback_limit,
                )
            bars = self._resample_4h(self._dedupe_bars(hourly))
            if start_time is not None:
                start_utc = self._to_utc(start_time)
                bars = [bar for bar in bars if self._to_utc(bar.bar_time) >= start_utc]
        deduped = self._dedupe_bars(bars)
        if as_of is not None:
            cutoff = self._to_utc(as_of)
            bar_duration = timedelta(minutes=self._FREQ_MINUTES[freq])
            filtered: list[KLineBar] = []
            for bar in deduped:
                bar_dt = self._to_utc(bar.bar_time)
                if bar_dt > cutoff:
                    continue
                if bar.available_at is not None:
                    avail = self._to_utc(bar.available_at)
                    effective_avail = (
                        max(avail, bar_dt + bar_duration)
                        if bar_duration < timedelta(days=1)
                        else (avail if avail > bar_dt else bar_dt + bar_duration)
                    )
                else:
                    effective_avail = bar_dt + bar_duration
                if effective_avail <= cutoff:
                    filtered.append(bar)
            deduped = filtered
        if limit is not None:
            return deduped[-limit:]
        return deduped

    def load_pit_window(
        self,
        product_code: str,
        freq: KronosFreq,
        as_of: datetime,
        context_length: int,
        *,
        source: KLineSource | None = None,
    ) -> list[KLineBar]:
        """按 PIT 截止时点拉取最近 context_length 根 K 线，供线上推理与直接预测复用。"""
        if context_length <= 0:
            return []
        lookback_minutes = self._FREQ_MINUTES[freq] * max(context_length * 3, context_length + 30)
        start_time = self._to_utc(as_of) - timedelta(minutes=lookback_minutes)
        bars = self.load_klines(product_code, freq, source=source, start_time=start_time, as_of=as_of)
        if len(bars) < context_length:
            bars = self.load_klines(
                product_code,
                freq,
                source=source,
                as_of=as_of,
                limit=context_length,
            )
        return bars[-context_length:]

    def prepare_dataset(self, request: KronosPrepareRequest, *, target_dir: Path) -> KronosPrepareReport:
        """从本地多周期 K 线按 PIT 构造并持久化 Kronos 数据集。"""
        bars = self.load_klines(
            request.product_code,
            request.freq,
            source=request.kline_source,
            start_time=request.start_time,
            end_time=request.end_time,
        )
        min_required = request.context_length + max(self.horizon_steps(h, request.freq) for h in request.horizons) + 2
        if len(bars) < min_required:
            raise KronosDatasetError(
                f"标的 {request.product_code} 周期 {request.freq} 有效 K 线不足"
                f"（当前 {len(bars)} 根，至少需要 {min_required} 根）"
            )
        times = np.array([self._to_utc(bar.bar_time).timestamp() for bar in bars], dtype=np.float64)
        opens = np.array([float(bar.open_price) for bar in bars], dtype=np.float64)
        highs = np.array([float(bar.high_price) for bar in bars], dtype=np.float64)
        lows = np.array([float(bar.low_price) for bar in bars], dtype=np.float64)
        closes = np.array([float(bar.close_price) for bar in bars], dtype=np.float64)
        volumes = np.array([float(bar.volume or 0.0) for bar in bars], dtype=np.float64)
        turnovers = np.array([float(bar.turnover or 0.0) for bar in bars], dtype=np.float64)
        half_spread = request.spread_pct / 2.0
        bids = closes * (1.0 - half_spread)
        asks = closes * (1.0 + half_spread)

        arrays: dict[str, np.ndarray] = {
            "times": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "turnover": turnovers,
            "bid": bids,
            "ask": asks,
        }
        horizon_steps_map: dict[str, int] = {}
        sample_counts: dict[str, int] = {}
        for horizon in request.horizons:
            steps = self.horizon_steps(horizon, request.freq)
            horizon_steps_map[horizon.value] = steps
            indices: list[int] = []
            labels: list[float] = []
            label_ends: list[float] = []
            for idx in range(request.context_length - 1, len(bars) - steps, request.stride):
                net_ret = self._cost.net_return(entry_ask=float(asks[idx]), exit_bid=float(bids[idx + steps]))
                if not math.isfinite(net_ret):
                    continue
                indices.append(idx)
                labels.append(float(net_ret))
                label_ends.append(float(times[idx + steps]))
            if not indices:
                raise KronosDatasetError(f"持有期 {horizon.value} 无法构造有效样本")
            key = horizon.value
            arrays[f"idx_{key}"] = np.asarray(indices, dtype=np.int64)
            arrays[f"label_{key}"] = np.asarray(labels, dtype=np.float64)
            arrays[f"label_end_{key}"] = np.asarray(label_ends, dtype=np.float64)
            sample_counts[key] = len(indices)

        digest_source = json.dumps(
            {
                "product_code": request.product_code,
                "freq": request.freq,
                "context_length": request.context_length,
                "stride": request.stride,
                "horizons": [h.value for h in request.horizons],
                "total_bars": len(bars),
                "first_time": float(times[0]),
                "last_time": float(times[-1]),
                "last_close": float(closes[-1]),
            },
            sort_keys=True,
        )
        dataset_id = hashlib.sha256(digest_source.encode()).hexdigest()[:16]
        target_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target_dir / self.ARRAYS_NAME, **arrays)  # type: ignore[arg-type]
        manifest = KronosDatasetManifest(
            dataset_id=dataset_id,
            dataset_dir=str(target_dir.resolve()),
            product_code=request.product_code,
            freq=request.freq,
            kline_source=request.kline_source,
            context_length=request.context_length,
            stride=request.stride,
            horizons=list(request.horizons),
            horizon_steps=horizon_steps_map,
            total_bars=len(bars),
            sample_counts=sample_counts,
            start_time=datetime.fromtimestamp(float(times[0]), UTC).isoformat(),
            end_time=datetime.fromtimestamp(float(times[-1]), UTC).isoformat(),
            spread_pct=request.spread_pct,
            buy_fee_rate=self._fee_rule.buy_fee_rate,
            sell_fee_rate=self._fee_rule.sell_fee_rate,
            created_at=datetime.now(UTC),
        )
        (target_dir / self.MANIFEST_NAME).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return KronosPrepareReport(manifest=manifest, written_files=2)

    def load_dataset(self, dataset_dir: Path) -> tuple[KronosDatasetManifest, dict[str, np.ndarray]]:
        """加载并校验已准备的 Kronos 数据集清单与数组。"""
        manifest_path = dataset_dir / self.MANIFEST_NAME
        arrays_path = dataset_dir / self.ARRAYS_NAME
        if not manifest_path.is_file() or not arrays_path.is_file():
            raise KronosDatasetError(f"Kronos 数据集目录不完整：{dataset_dir}")
        manifest = KronosDatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        manifest = manifest.model_copy(update={"dataset_dir": str(dataset_dir.resolve())})
        with np.load(arrays_path) as data:
            arrays = {key: data[key] for key in data.files}
        return manifest, arrays

    def inspect_dataset(self, dataset_dir: Path) -> KronosDatasetManifest | None:
        """安全读取数据集目录清单，目录无效时返回 None。"""
        manifest_path = dataset_dir / self.MANIFEST_NAME
        if not manifest_path.is_file():
            return None
        try:
            manifest = KronosDatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            return manifest.model_copy(update={"dataset_dir": str(dataset_dir.resolve())})
        except ValueError:
            return None
