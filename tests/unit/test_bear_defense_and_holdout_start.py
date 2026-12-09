"""验证熊市日均线趋势门控、宏观跨品种 PIT 因子注入与显式留出起点切分。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.contracts.domains.market_bar import KLineBar
from src.contracts.enums.trading import HoldingPeriod
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.swing_research_workflow import SwingResearchWorkflowService


def _make_bar(ts: datetime, close_price: float, *, interval: str = "day") -> KLineBar:
    avail = ts + (timedelta(hours=22) if interval == "day" else timedelta(minutes=15))
    return KLineBar(
        product_code="WG-XAUUSD",
        interval=interval,
        source="dukascopy_bid",
        bar_time=ts,
        trade_date=ts.date().isoformat(),
        open_price=close_price,
        high_price=close_price,
        low_price=close_price,
        close_price=close_price,
        collected_at=avail,
        available_at=avail,
    )


def test_causal_daily_sma_series_excludes_current_day_close() -> None:
    """验证因果日均线仅使用已完结历史交易日收盘价，不泄漏当日收盘。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    # 构造 10 个已完结交易日（收盘 100），第 11 日盘中暴跌至 50
    for day_idx in range(10):
        bars.append(_make_bar(base + timedelta(days=day_idx), 100.0))
    bars.append(_make_bar(base + timedelta(days=10), 50.0))

    sma = FullPipelineEvaluator._compute_causal_daily_sma_series(bars, lookback_days=10)
    assert sma[0] is None
    assert sma[10] == pytest.approx(100.0)


def test_attach_causal_macro_cross_factors_enforces_pit() -> None:
    """验证宏观与白银跨品种因子严格按 available_at <= bar_available_at 匹配，不泄漏未来数据。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    bars = [_make_bar(base + timedelta(days=i), 3000.0 + i * 10.0) for i in range(25)]
    feats: list[dict[str, float | None]] = [{} for _ in bars]
    dxy_pts = [(base + timedelta(days=i, hours=22), 100.0 + i * 0.2) for i in range(25)]
    us10y_pts = [(base + timedelta(days=i, hours=22), 4.0 + i * 0.01) for i in range(25)]
    xag_pts = [(base + timedelta(days=i, hours=22), 30.0 + i * 0.1) for i in range(25)]
    # 注入一条未来异常值，验证第 24 根柱不会读取到未来点
    dxy_pts.append((base + timedelta(days=30, hours=22), 999.0))

    FullPipelineEvaluator._attach_causal_macro_cross_factors(
        bars,
        feats,
        {"MACRO-DXY": dxy_pts, "MACRO-US10Y": us10y_pts, "WG-XAGUSD": xag_pts},
    )
    assert feats[0]["dxy_ret_5d"] is None
    assert feats[24]["dxy_ret_5d"] is not None
    assert abs(float(feats[24]["dxy_ret_5d"])) < 0.05
    assert feats[24]["dxy_trend_20d"] is not None
    assert feats[24]["us10y_chg_5d"] == pytest.approx(0.05, abs=1e-6)
    assert feats[24]["gold_silver_ratio_ret_5d"] is not None


def test_explicit_holdout_start_preserves_purge_and_isolated_boundary() -> None:
    """验证显式指定 holdout_start_utc 时留出起点准确落位且严格保持隔离步数。"""
    base = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    bars = [_make_bar(base + timedelta(days=i), 3000.0 + i) for i in range(400)]
    calendar = SessionCalendar()
    explicit_start = base + timedelta(days=340)

    splits = SwingResearchWorkflowService._compute_split_metadata(
        bars,
        kline_interval="day",
        horizons=(HoldingPeriod("1d"), HoldingPeriod("1w"), HoldingPeriod("1m")),
        calendar=calendar,
        holdout_start_utc=explicit_start,
    )
    holdout = splits["holdout"]
    assert holdout["test_start"] == 340
    assert holdout["test_end"] == 400
    assert holdout["fit_end"] == 340 - splits["global_purge_steps"]
    assert all(f["test_end"] <= holdout["fit_end"] for f in splits["folds"])
