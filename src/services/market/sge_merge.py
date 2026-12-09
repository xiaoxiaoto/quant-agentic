"""按整根 OHLC 合并上金所 Au99.99 多路行情并支持增量落库。"""

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import ClassVar

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import (
    SGE_AU9999_PRODUCT,
    SGE_MERGED_SOURCE,
    KLineBar,
    SgeOrigin,
)
from src.repositories.market_bar import MarketBarRepository

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class SgeAu9999BarMerge:
    """按来源优先级合并去重上金所 Au99.99 分钟线与日线。"""

    _MINUTE_SOURCES: ClassVar[tuple[SgeOrigin, ...]] = ("sge_eastmoney", "sge_fx678")
    _DAY_SOURCES: ClassVar[tuple[SgeOrigin, ...]] = ("sge_daily", "jd_public_kline")
    _SOURCE_PRIORITY: ClassVar[dict[SgeOrigin, int]] = {
        "sge_eastmoney": 2,
        "sge_fx678": 1,
        "sge_daily": 2,
        "jd_public_kline": 1,
    }
    MINUTE_INTERVALS: ClassVar[tuple[str, ...]] = ("m1", "m5", "m15", "m30", "m60")

    def __init__(self, repository: MarketBarRepository) -> None:
        self._repository = repository

    @staticmethod
    def _valid(bar: KLineBar) -> bool:
        body_low = min(bar.open_price, bar.close_price)
        body_high = max(bar.open_price, bar.close_price)
        return bar.low_price <= body_low <= body_high <= bar.high_price

    @staticmethod
    def _tag(bar: KLineBar, source: SgeOrigin) -> KLineBar:
        return bar.model_copy(update={"source": SGE_MERGED_SOURCE, "origin_source": source})

    def _can_replace(self, existing: KLineBar | None, source: SgeOrigin) -> bool:
        if existing is None or existing.origin_source is None:
            return True
        if existing.origin_source not in self._SOURCE_PRIORITY:
            return True
        return self._SOURCE_PRIORITY[source] > self._SOURCE_PRIORITY[existing.origin_source]  # type: ignore[index]

    def query(
        self,
        interval: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int | None = 500,
    ) -> list[KLineBar]:
        """按周期返回去重合并后的上金所 Au99.99 序列（按时间倒序）。"""
        if interval == "day":
            by_date: dict[str, KLineBar] = {}
            for source in self._DAY_SOURCES:
                rows = self._repository.query_klines(
                    SGE_AU9999_PRODUCT,
                    "day",
                    source=source,
                    start_time=start_time,
                    end_time=end_time,
                    limit=None,
                )
                for bar in rows:
                    if not self._valid(bar):
                        continue
                    if self._can_replace(by_date.get(bar.trade_date), source):
                        by_date[bar.trade_date] = self._tag(bar, source)
            merged = sorted(by_date.values(), key=lambda bar: bar.bar_time, reverse=True)
            return merged if limit is None else merged[:limit]

        if interval not in self.MINUTE_INTERVALS:
            raise ValueError(f"上金所合并行情不支持周期：{interval}")

        by_time: dict[datetime, KLineBar] = {}
        for source in self._MINUTE_SOURCES:
            rows = self._repository.query_klines(
                SGE_AU9999_PRODUCT,
                interval,
                source=source,
                start_time=start_time,
                end_time=end_time,
                limit=None,
            )
            for bar in rows:
                if not self._valid(bar):
                    continue
                stamp = bar.bar_time.astimezone(UTC)
                if self._can_replace(by_time.get(stamp), source):
                    by_time[stamp] = self._tag(bar, source)
        merged = sorted(by_time.values(), key=lambda bar: bar.bar_time, reverse=True)
        return merged if limit is None else merged[:limit]

    def materialize(
        self,
        intervals: Iterable[str] | None = None,
        *,
        start_time: datetime | None = None,
    ) -> dict[str, int]:
        """将指定分钟周期的多源行情按优先级合并并幂等写入 sge_merged 序列。"""
        selected = tuple(dict.fromkeys(intervals)) if intervals is not None else self.MINUTE_INTERVALS
        counts: dict[str, int] = {}
        for interval in selected:
            if interval not in self.MINUTE_INTERVALS:
                raise ValueError(f"上金所合并落库不支持周期：{interval}")
            merged_desc = self.query(interval, start_time=start_time, limit=None)
            merged_asc = list(reversed(merged_desc))
            saved = self._repository.save_klines_with_counts({interval: merged_asc})
            counts[interval] = saved.get(interval, 0)
        return counts
