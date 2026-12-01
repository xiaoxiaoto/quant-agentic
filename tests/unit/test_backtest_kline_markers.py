"""回测 K 线序列与买卖点成交记录输出单元测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.schemas.qlib import QlibBacktestRequest
from src.services.execution.backtest_service import BacktestService
from src.services.qlib.backtest_engine import QlibBacktestEngine


def _make_quote(ts: datetime, mid: float, idx: int) -> QuoteRaw:
    return QuoteRaw(
        quote_id=f"q_{idx}",
        source_id="TEST",
        product_code="GOLD_ACCUMULATION",
        bid_price=mid - 0.1,
        ask_price=mid + 0.1,
        quote_at=ts,
        received_at=ts,
        available_at=ts,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )


def test_backtest_service_aggregates_quotes_to_matching_kline_interval() -> None:
    """日频报价应自动推断为 day 周期并聚合出准确的 OHLC K 线。"""
    base = datetime(2026, 1, 1, 2, 0, tzinfo=UTC)
    quotes = [
        _make_quote(base, 600.0, 0),
        _make_quote(base + timedelta(hours=2), 610.0, 1),
        _make_quote(base + timedelta(hours=4), 595.0, 2),
        _make_quote(base + timedelta(days=1), 605.0, 3),
        _make_quote(base + timedelta(days=2), 620.0, 4),
        _make_quote(base + timedelta(days=3), 615.0, 5),
        _make_quote(base + timedelta(days=4), 630.0, 6),
    ]
    interval, bars = BacktestService._aggregate_quotes_to_klines(quotes)
    assert interval == "day"
    assert len(bars) == 5
    assert bars[0].open_price == 600.0
    assert bars[0].high_price == 610.0
    assert bars[0].low_price == 595.0
    assert bars[0].close_price == 595.0


def test_qlib_backtest_report_includes_ohlc_kline_bars_and_trades() -> None:
    """Qlib 择时回测报告应同时返回完整 OHLC K 线与买卖点成交记录。"""
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    t1 = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 3, 0, 0, tzinfo=UTC)
    oos_preds = [
        (t0, 0.01, 0.7, 0.005, 0.01),
        (t1, -0.01, 0.3, -0.005, -0.01),
        (t2, 0.01, 0.7, 0.005, 0.01),
    ]
    closes = {t0: 600.0, t1: 610.0, t2: 605.0}
    ohlc = {
        t0: (595.0, 603.0, 594.0, 600.0),
        t1: (600.0, 615.0, 599.0, 610.0),
        t2: (610.0, 612.0, 601.0, 605.0),
    }

    research = MagicMock()
    research.run_rolling_predictions.return_value = (
        Path("data/qlib_test"),
        [],
        oos_preds,
        closes,
        ohlc,
    )
    service = QlibBacktestEngine(research)
    report = service.run_backtest(
        QlibBacktestRequest(
            instrument="SGE-Au99.99",
            freq="day",
            horizon=HoldingPeriod.D1,
            buy_thresh=0.001,
            sell_thresh=-0.001,
            initial_cash=100000.0,
            trade_unit_grams=10.0,
        )
    )

    assert report.freq == "day"
    assert len(report.trades) == 2
    assert report.trades[0].action == "BUY"
    assert report.trades[1].action == "SELL"
    assert [trade.timestamp for trade in report.trades] == [t1, t2]
    assert len(report.kline_bars) == 3
    assert report.kline_bars[0].open_price == 595.0
    assert report.kline_bars[0].high_price == 603.0
    assert report.kline_bars[0].low_price == 594.0
    assert report.kline_bars[0].close_price == 600.0
    assert FeeRule().buy_fee_rate >= 0
