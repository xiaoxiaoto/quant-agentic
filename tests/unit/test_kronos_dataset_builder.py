"""KronosDatasetBuilder 4h 周期聚合 PIT 封口与起始时间对齐单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.contracts.domains.market_bar import XAUUSD_MERGED_SOURCE, XAUUSD_PRODUCT, KLineBar
from src.repositories.market_bar import MarketBarRepository
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.market.session_calendar import SessionCalendar


def _make_hourly_bars(start: datetime, count: int) -> list[KLineBar]:
    bars: list[KLineBar] = []
    for idx in range(count):
        ts = start + timedelta(hours=idx)
        base = 2600.0 + idx * 10.0
        bars.append(
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="m60",
                source=XAUUSD_MERGED_SOURCE,
                bar_time=ts,
                trade_date=ts.date().isoformat(),
                open_price=base,
                high_price=base + 5.0,
                low_price=base - 2.0,
                close_price=base + 3.0,
                volume=100.0 + idx,
                turnover=(100.0 + idx) * (base + 3.0),
                collected_at=ts + timedelta(hours=1),
                available_at=ts + timedelta(hours=1),
            )
        )
    return bars


def test_resample_4h_sets_bucket_close_floor_for_available_at(tmp_path: Path) -> None:
    """未收盘的 4h 聚合桶应以桶收盘时刻作为 available_at 下界，在 PIT 截止时被过滤。"""
    repo = MarketBarRepository(tmp_path / "bars.db")
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    repo.save_klines_with_counts({"m60": _make_hourly_bars(start, count=8)})
    builder = KronosDatasetBuilder(repo, SessionCalendar())

    # as_of 落在第一个 4h 桶中间（02:30Z）：仅 00:00/01:00 可见，未封口 00:00Z 桶不应返回
    mid_first = builder.load_klines(
        XAUUSD_PRODUCT,
        "4h",
        as_of=datetime(2025, 1, 1, 2, 30, tzinfo=UTC),
    )
    assert mid_first == []

    # as_of 落在第二个 4h 桶中间（06:30Z）：仅已收盘的 00:00Z 桶返回，04:00Z 残柱被过滤
    mid_second = builder.load_klines(
        XAUUSD_PRODUCT,
        "4h",
        as_of=datetime(2025, 1, 1, 6, 30, tzinfo=UTC),
    )
    assert len(mid_second) == 1
    assert mid_second[0].bar_time == datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    assert mid_second[0].available_at == datetime(2025, 1, 1, 4, 0, tzinfo=UTC)
    assert mid_second[0].open_price == 2600.0
    assert mid_second[0].close_price == 2633.0
    assert mid_second[0].volume == 406.0

    # as_of 恰好等于第二个桶收盘时刻（08:00Z）：两根完整 4h 柱均可返回
    at_close = builder.load_klines(
        XAUUSD_PRODUCT,
        "4h",
        as_of=datetime(2025, 1, 1, 8, 0, tzinfo=UTC),
    )
    assert [bar.bar_time for bar in at_close] == [
        datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
        datetime(2025, 1, 1, 4, 0, tzinfo=UTC),
    ]


def test_resample_4h_preserves_later_available_at() -> None:
    """若小时线延迟可用（晚于桶收盘时刻），聚合 4h 桶应保留更晚的 available_at。"""
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    hourly = _make_hourly_bars(start, count=4)
    delayed = datetime(2025, 1, 1, 4, 15, tzinfo=UTC)
    hourly[-1] = hourly[-1].model_copy(update={"available_at": delayed})

    resampled = KronosDatasetBuilder._resample_4h(hourly)
    assert len(resampled) == 1
    assert resampled[0].available_at == delayed


def test_load_klines_4h_fallback_aligns_start_time_and_truncates(tmp_path: Path) -> None:
    """回退 m60 聚合时应先向下对齐 start_time 再按原 start_time 截断，避免产生首柱残柱。"""
    repo = MarketBarRepository(tmp_path / "bars.db")
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    repo.save_klines_with_counts({"m60": _make_hourly_bars(start, count=12)})
    builder = KronosDatasetBuilder(repo, SessionCalendar())

    # 非对齐 start_time=02:30Z：不应返回被截断的 00:00Z 桶，应从完整的 04:00Z 桶开始
    bars = builder.load_klines(
        XAUUSD_PRODUCT,
        "4h",
        start_time=datetime(2025, 1, 1, 2, 30, tzinfo=UTC),
        as_of=datetime(2025, 1, 1, 12, 0, tzinfo=UTC),
    )
    assert [bar.bar_time for bar in bars] == [
        datetime(2025, 1, 1, 4, 0, tzinfo=UTC),
        datetime(2025, 1, 1, 8, 0, tzinfo=UTC),
    ]
    assert bars[0].open_price == 2640.0
    assert bars[0].high_price == 2675.0
    assert bars[0].low_price == 2638.0
    assert bars[0].close_price == 2673.0
    assert bars[0].volume == 422.0


def test_load_pit_window_fallback_passes_bounded_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """初始时间窗不足 context_length 时，回退查询应传入有界 limit 避免全表扫描。"""
    repo = MarketBarRepository(tmp_path / "bars.db")
    # 制造较早的历史小时线与较晚的 as_of（模拟长假休市窗口，初始回看窗口内无数据）
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    repo.save_klines_with_counts({"m60": _make_hourly_bars(start, count=20)})
    builder = KronosDatasetBuilder(repo, SessionCalendar())

    observed_calls: list[dict[str, Any]] = []
    original_query = repo.query_klines

    def _spy_query(*args: Any, **kwargs: Any) -> list[KLineBar]:
        observed_calls.append({"args": args, "kwargs": dict(kwargs)})
        return original_query(*args, **kwargs)

    monkeypatch.setattr(repo, "query_klines", _spy_query)

    as_of = datetime(2025, 2, 1, 0, 0, tzinfo=UTC)
    window = builder.load_pit_window(XAUUSD_PRODUCT, "m60", as_of=as_of, context_length=5)

    assert len(window) == 5
    assert [bar.bar_time for bar in window] == [start + timedelta(hours=idx) for idx in range(15, 20)]
    fallback_calls = [call for call in observed_calls if call["kwargs"].get("start_time") is None]
    assert fallback_calls, "应触发 start_time=None 的回退查询"
    assert all(isinstance(call["kwargs"].get("limit"), int) and call["kwargs"]["limit"] > 0 for call in fallback_calls)


def test_load_klines_limit_handles_multi_source_and_4h_resample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """带 limit 加载时应对多源去重与 4h 聚合预留余量，并准确返回最新 limit 根 K 线。"""
    repo = MarketBarRepository(tmp_path / "bars.db")
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    # 同一时间段写入两个非默认来源（模拟回退多源查询去重场景）
    bars_src_a = [bar.model_copy(update={"source": "dukascopy_bid"}) for bar in _make_hourly_bars(start, count=24)]
    bars_src_b = [
        bar.model_copy(update={"source": "histdata_bid", "close_price": bar.close_price - 1.0})
        for bar in _make_hourly_bars(start, count=24)
    ]
    repo.save_klines_with_counts({"m60": bars_src_a + bars_src_b})
    builder = KronosDatasetBuilder(repo, SessionCalendar())

    observed_limits: list[int | None] = []
    original_query = repo.query_klines

    def _spy_query(*args: Any, **kwargs: Any) -> list[KLineBar]:
        observed_limits.append(kwargs.get("limit"))
        return original_query(*args, **kwargs)

    monkeypatch.setattr(repo, "query_klines", _spy_query)

    # 多源 m60 限制 4 根：应取回全部去重后的最新 4 根且优先保留高优先级来源
    latest_m60 = builder.load_klines(XAUUSD_PRODUCT, "m60", as_of=start + timedelta(hours=25), limit=4)
    assert len(latest_m60) == 4
    assert [bar.bar_time for bar in latest_m60] == [start + timedelta(hours=idx) for idx in range(20, 24)]
    assert all(bar.source == "dukascopy_bid" for bar in latest_m60)
    assert all(limit is not None and limit > 0 for limit in observed_limits)

    observed_limits.clear()
    # 4h 回退多源 m60 聚合限制 3 根，且 as_of 落在最后一个 4h 桶中间（22:30Z 过滤 20:00Z 未封口桶）
    latest_4h = builder.load_klines(XAUUSD_PRODUCT, "4h", as_of=start + timedelta(hours=22, minutes=30), limit=3)
    assert [bar.bar_time for bar in latest_4h] == [
        start + timedelta(hours=8),
        start + timedelta(hours=12),
        start + timedelta(hours=16),
    ]
    assert all(limit is not None and limit > 0 for limit in observed_limits)

    assert builder.load_klines(XAUUSD_PRODUCT, "m60", limit=0) == []
    with pytest.raises(ValueError, match="limit 不能为负数"):
        builder.load_klines(XAUUSD_PRODUCT, "m60", limit=-1)
