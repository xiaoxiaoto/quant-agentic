"""日内同日平仓执行回放引擎单元测试（V0 代理价与 V1 银行双边报价）。"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from zoneinfo import ZoneInfo

from src.contracts.domains.market_bar import KLineBar, KLineSource
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod, TradeDirection
from src.services.decision.cost_calculator import CostCalculator
from src.services.execution.intraday_replay import (
    IntradayIntent,
    IntradayReplayConfig,
    IntradayReplayEngine,
)
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator

_SH = ZoneInfo("Asia/Shanghai")


def _make_m15_bars(
    start_local: datetime,
    prices: list[float],
    *,
    source: KLineSource = "jd_sim_kline",
    product_code: str = "WG-JDAU",
) -> list[KLineBar]:
    """构造连续 m15 分钟 K 线夹具（每柱 15 分钟，收盘后可用）。"""
    bars: list[KLineBar] = []
    for idx, price in enumerate(prices):
        bar_open_utc = (start_local + timedelta(minutes=15 * idx)).astimezone(UTC)
        bar_avail_utc = bar_open_utc + timedelta(minutes=15)
        bars.append(
            KLineBar(
                product_code=product_code,
                interval="m15",
                bar_time=bar_open_utc,
                trade_date=bar_open_utc.astimezone(_SH).date().isoformat(),
                open_price=price,
                high_price=price + 0.5,
                low_price=price - 0.5,
                close_price=price,
                volume=100.0,
                source=source,
                collected_at=bar_avail_utc,
                available_at=bar_avail_utc,
            )
        )
    return bars


def _make_quote(
    quote_id: str,
    *,
    bid: float,
    ask: float,
    quote_at: datetime,
    received_at: datetime | None = None,
    available_at: datetime | None = None,
    product_code: str = "CZBANK_GOLD",
    source_id: str = "czbank_rfq",
    is_tradable: bool = True,
    is_synthetic: bool = False,
    quality_state: DataQualityState = DataQualityState.NORMAL,
) -> QuoteRaw:
    """构造银行双边报价夹具。"""
    rec = received_at or quote_at
    return QuoteRaw(
        quote_id=quote_id,
        source_id=source_id,
        product_code=product_code,
        bid_price=bid,
        ask_price=ask,
        quote_at=quote_at,
        received_at=rec,
        available_at=available_at or rec,
        is_tradable=is_tradable,
        is_synthetic=is_synthetic,
        quality_state=quality_state,
    )


def test_v0_exact_fill_fee_slippage_and_cent_rounding() -> None:
    """逐笔核对 V0 代理价买入 ask、卖出 bid、手续费与滑点单次计入及分币舍入。"""
    # 周二 10:00 北京时间开始 8 根 m15 柱
    start_local = datetime(2026, 10, 13, 10, 0, tzinfo=_SH)
    bars = _make_m15_bars(start_local, [600.0, 600.0, 605.0, 610.0, 610.0, 612.0, 612.0, 612.0])
    fee_rule = FeeRule(buy_fee_rate=0.001, sell_fee_rate=0.004)
    cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        execution_mode="proxy_v0",
        fee_rule=fee_rule,
        trade_rule=TradeRule(buy_min_grams=1.0, sell_min_grams=1.0, gram_precision=4),
        session_config=SessionConfig(),
        initial_cash_cny=100000.0,
        spread_pct=0.002,
        execution_delay_seconds=0.0,
        use_state_machine=True,
        use_portfolio_gate=True,
    )
    # 柱 0 收盘产生买入（10:15 可用 -> 柱 1 10:15 开盘成交）；柱 2 收盘产生卖出（10:45 可用 -> 柱 3 10:45 开盘成交）
    # 注意：Find next executable bar 要求严格晚于 signal_available_at，因此柱 0 可用 10:15 -> 柱 2 开盘 10:30 成交
    intents = [
        IntradayIntent(
            signal_idx=0,
            signal_time=bars[0].bar_time,
            signal_available_at=bars[0].available_at or bars[0].bar_time,
            direction=TradeDirection.BUY,
            proposed_position_pct=0.20,
        ),
        IntradayIntent(
            signal_idx=2,
            signal_time=bars[2].bar_time,
            signal_available_at=bars[2].available_at or bars[2].bar_time,
            direction=TradeDirection.SELL,
            proposed_position_pct=0.20,
        ),
    ]
    res = IntradayReplayEngine(cfg).replay(bars=bars, intents=intents)
    assert res.execution_accepted is True
    assert res.open_positions_at_boundary == 0
    assert res.trade_count == 1
    assert res.active_trade_days == 1

    buy_fill = next(f for f in res.fills if f.action == "BUY")
    sell_fill = next(f for f in res.fills if f.action == "SELL")
    # 买入按柱 2 开盘价 605.0 * (1 + 0.001) = 605.605 成交，卖出按柱 4 开盘价 610.0 * (1 - 0.001) = 609.39 成交
    assert buy_fill.filled_price == CostCalculator.round_price(605.0 * 1.001)
    assert sell_fill.filled_price == CostCalculator.round_price(610.0 * 0.999)
    assert buy_fill.exec_time is not None
    assert buy_fill.exec_time > (bars[0].available_at or bars[0].bar_time)
    assert sell_fill.exec_time is not None
    assert sell_fill.exec_time > (bars[2].available_at or bars[2].bar_time)

    # 逐笔核对分币舍入（ROUND_HALF_UP 到 0.01 元）
    g = Decimal(str(buy_fill.filled_grams))
    buy_gross = (g * Decimal(str(buy_fill.filled_price))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    buy_fee = (g * Decimal(str(buy_fill.filled_price)) * Decimal("0.001")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    sell_gross = (g * Decimal(str(sell_fill.filled_price))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    sell_fee = (g * Decimal(str(sell_fill.filled_price)) * Decimal("0.004")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    expected_pnl = float((sell_gross - sell_fee) - (buy_gross + buy_fee))
    assert buy_fill.fee_cny == float(buy_fee)
    assert sell_fill.fee_cny == float(sell_fee)
    assert abs(res.realized_net_pnl_cny - expected_pnl) < 1e-6
    assert abs(res.fee_cost_cny - float(buy_fee + sell_fee)) < 1e-6


def test_intraday_boundary_cross_midnight_saturday_and_holiday() -> None:
    """校验产品时区自然日末、周六 02:30 闭市与法定节假日的日内边界计算。"""
    holiday = date(2026, 10, 14)  # 周三法定节假日
    cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        session_config=SessionConfig(),
        holidays=(holiday,),
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
    )
    engine = IntradayReplayEngine(cfg)

    # 周二 22:00 北京时间 -> 自然日末为周三 00:00（同时遇周三节假日 00:00 闭市）
    tue_22 = datetime(2026, 10, 13, 22, 0, tzinfo=_SH)
    assert engine.intraday_boundary_utc(tue_22) == datetime(2026, 10, 14, 0, 0, tzinfo=_SH).astimezone(UTC)

    # 周三节假日不可交易 -> 返回 None
    wed_10 = datetime(2026, 10, 14, 10, 0, tzinfo=_SH)
    assert engine.intraday_boundary_utc(wed_10) is None

    # 周六 01:00 北京时间 -> 交易日历闭市 02:30 早于自然日末 24:00，边界应为周六 02:30
    sat_01 = datetime(2026, 10, 17, 1, 0, tzinfo=_SH)
    assert engine.intraday_boundary_utc(sat_01) == datetime(2026, 10, 17, 2, 30, tzinfo=_SH).astimezone(UTC)
    cutoffs = engine.day_cutoffs_utc(sat_01)
    assert cutoffs is not None
    assert cutoffs[0] == datetime(2026, 10, 17, 2, 0, tzinfo=_SH).astimezone(UTC)
    assert cutoffs[1] == datetime(2026, 10, 17, 2, 15, tzinfo=_SH).astimezone(UTC)


def test_boundary_unclosed_position_halts_new_entries_and_fails_acceptance() -> None:
    """数据缺口或无报价导致日内边界仍有持仓时，记录未平仓、阻止后续新增仓并判执行验收失败。"""
    # 周二 22:00 买入，但 23:45 强平窗口缺柱，直到周三 10:00 才恢复
    tue_22 = datetime(2026, 10, 13, 22, 0, tzinfo=_SH)
    bars_day1 = _make_m15_bars(tue_22, [600.0, 601.0, 602.0])  # 最后一根 22:30，缺失 23:45-24:00 强平柱
    wed_10 = datetime(2026, 10, 14, 10, 0, tzinfo=_SH)
    bars_day2 = _make_m15_bars(wed_10, [603.0, 604.0, 605.0, 606.0])
    bars = bars_day1 + bars_day2

    cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        execution_mode="proxy_v0",
        execution_delay_seconds=0.0,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
    )
    intents = [
        IntradayIntent(
            signal_idx=0,
            signal_time=bars[0].bar_time,
            signal_available_at=bars[0].available_at or bars[0].bar_time,
            direction=TradeDirection.BUY,
            proposed_position_pct=0.20,
        ),
        # 次日尝试再次开仓，应被边界未平仓状态阻断
        IntradayIntent(
            signal_idx=3,
            signal_time=bars[3].bar_time,
            signal_available_at=bars[3].available_at or bars[3].bar_time,
            direction=TradeDirection.BUY,
            proposed_position_pct=0.20,
        ),
    ]
    res = IntradayReplayEngine(cfg).replay(bars=bars, intents=intents)
    assert res.execution_accepted is False
    assert res.open_positions_at_boundary >= 1
    assert res.exit_failures >= 1
    assert any(f.action == "BOUNDARY_OPEN" for f in res.fills)
    assert any(f.reason == "HALTED_AFTER_BOUNDARY_UNCLOSED_POSITION" for f in res.fills)


def test_v1_rfq_quote_filtering_same_timestamp_late_stale_and_stress() -> None:
    """校验 V1 双边报价过滤（同刻/迟到/陈旧/合成报价）、RFQ 拒单及 5bp+1柱延迟压力场景。"""
    start_local = datetime(2026, 10, 13, 10, 0, tzinfo=_SH)
    bars = _make_m15_bars(start_local, [600.0, 601.0, 602.0, 605.0, 606.0, 607.0])
    sig_avail_buy = bars[0].available_at or bars[0].bar_time  # 10:15
    sig_avail_sell = bars[2].available_at or bars[2].bar_time  # 10:45

    quotes = [
        # 合成报价：必须剔除
        _make_quote("q_syn", bid=599.0, ask=600.0, quote_at=sig_avail_buy + timedelta(seconds=60), is_synthetic=True),
        # 陈旧报价（quote_at 远早于 received_at）：RFQ 必须拒绝/跳过
        _make_quote(
            "q_stale",
            bid=600.0,
            ask=600.5,
            quote_at=sig_avail_buy - timedelta(seconds=120),
            received_at=sig_avail_buy + timedelta(seconds=60),
        ),
        # 同刻两条合法报价：按 quote_id 确定性选第一条
        _make_quote("q_buy_b", bid=600.8, ask=601.2, quote_at=sig_avail_buy + timedelta(seconds=65)),
        _make_quote("q_buy_a", bid=600.5, ask=601.0, quote_at=sig_avail_buy + timedelta(seconds=65)),
        # 压力延迟（+15min）后的买入报价
        _make_quote("q_buy_late", bid=601.5, ask=602.0, quote_at=sig_avail_buy + timedelta(minutes=16, seconds=5)),
        # 卖出报价
        _make_quote("q_sell_1", bid=608.0, ask=608.5, quote_at=sig_avail_sell + timedelta(seconds=65)),
        # 压力延迟（+15min）后的卖出报价
        _make_quote("q_sell_late", bid=607.0, ask=607.5, quote_at=sig_avail_sell + timedelta(minutes=16, seconds=5)),
    ]
    intents = [
        IntradayIntent(
            signal_idx=0,
            signal_time=bars[0].bar_time,
            signal_available_at=sig_avail_buy,
            direction=TradeDirection.BUY,
            proposed_position_pct=0.20,
        ),
        IntradayIntent(
            signal_idx=2,
            signal_time=bars[2].bar_time,
            signal_available_at=sig_avail_sell,
            direction=TradeDirection.SELL,
            proposed_position_pct=0.20,
        ),
    ]

    base_cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        execution_mode="bank_quote_v1",
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
        execution_delay_seconds=60.0,
        max_quote_age_seconds=60.0,
        is_programmatic=True,
    )
    res_base = IntradayReplayEngine(base_cfg).replay(bars=bars, intents=intents, quotes=quotes)
    assert res_base.execution_accepted is True
    assert res_base.trade_count == 1
    buy_fill = next(f for f in res_base.fills if f.action == "BUY")
    assert buy_fill.quote_id == "q_buy_a"  # 同刻按 quote_id 确定性选择

    # 压力场景：每边增加 5bp 滑点 + 1 根 m15 柱（900s）额外延迟
    stress_cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        execution_mode="bank_quote_v1",
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
        execution_delay_seconds=60.0,
        max_quote_age_seconds=60.0,
        is_programmatic=True,
        extra_slippage_bps=5.0,
        extra_delay_seconds=900.0,
    )
    res_stress = IntradayReplayEngine(stress_cfg).replay(bars=bars, intents=intents, quotes=quotes)
    assert res_stress.execution_accepted is True
    assert res_stress.trade_count == 1
    assert res_stress.realized_net_pnl_cny < res_base.realized_net_pnl_cny
    assert res_stress.slippage_cost_cny > res_base.slippage_cost_cny


def test_intraday_pit_invariance_and_cross_day_label_dropping() -> None:
    """修改测试窗之后的数据不影响回放结果，且跨日标签在构建时被严格剔除并计数。"""
    tue_22 = datetime(2026, 10, 13, 22, 0, tzinfo=_SH)
    # 跨周二 22:00 -> 周三 02:00 共 16 根柱
    bars = _make_m15_bars(tue_22, [600.0 + i * 0.5 for i in range(16)])
    base_feats: list[dict[str, float | None]] = [{"f1": float(i)} for i in range(len(bars))]
    samples, _, rejections, _ = FullPipelineEvaluator.build_open_aligned_horizon_samples(
        bars=bars,
        base_feats=base_feats,
        feature_names=["f1"],
        horizons=[HoldingPeriod.H1],
        kline_interval="m15",
        spread_pct=0.002,
        cost_calc=CostCalculator(FeeRule()),
        train_start_idx=0,
        fit_end=len(bars),
        fit_cutoff_avail=bars[-1].available_at or bars[-1].bar_time,
        min_samples=1,
        strict_min_samples=False,
        intraday_mode=True,
    )
    assert rejections.get("CROSS_DAY_LABEL", 0) > 0
    assert HoldingPeriod.H1 in samples

    # PIT 不变性：修改窗口后的未来报价不影响当前窗口回放
    day_bars = _make_m15_bars(datetime(2026, 10, 13, 10, 0, tzinfo=_SH), [600.0, 601.0, 602.0, 606.0, 607.0])
    sig_avail = day_bars[0].available_at or day_bars[0].bar_time
    q1 = _make_quote("q1", bid=600.5, ask=601.0, quote_at=sig_avail + timedelta(seconds=65))
    q2 = _make_quote(
        "q2", bid=606.0, ask=606.5, quote_at=(day_bars[2].available_at or day_bars[2].bar_time) + timedelta(seconds=65)
    )
    q_future_a = _make_quote("qf", bid=999.0, ask=1000.0, quote_at=day_bars[-1].bar_time + timedelta(hours=5))
    q_future_b = _make_quote("qf", bid=100.0, ask=101.0, quote_at=day_bars[-1].bar_time + timedelta(hours=5))

    intents = [
        IntradayIntent(
            signal_idx=0,
            signal_time=day_bars[0].bar_time,
            signal_available_at=sig_avail,
            direction=TradeDirection.BUY,
            proposed_position_pct=0.20,
        ),
        IntradayIntent(
            signal_idx=2,
            signal_time=day_bars[2].bar_time,
            signal_available_at=day_bars[2].available_at or day_bars[2].bar_time,
            direction=TradeDirection.SELL,
            proposed_position_pct=0.20,
        ),
    ]
    cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        execution_mode="bank_quote_v1",
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
        execution_delay_seconds=60.0,
    )
    r_a = IntradayReplayEngine(cfg).replay(bars=day_bars, intents=intents, quotes=[q1, q2, q_future_a])
    r_b = IntradayReplayEngine(cfg).replay(bars=day_bars, intents=intents, quotes=[q1, q2, q_future_b])
    assert r_a.realized_net_pnl_cny == r_b.realized_net_pnl_cny
    assert r_a.fills == r_b.fills
