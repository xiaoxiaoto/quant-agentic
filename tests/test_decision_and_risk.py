"""决策引擎与独立风控状态机单元测试。"""

from datetime import UTC, datetime

from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.decision import Decision, RiskBudget
from src.contracts.domains.event import MacroCalendarEvent
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.product import FeeRule, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, DecisionAction, HoldingPeriod, RiskState
from src.services.decision.decision_engine import DecisionEngine
from src.services.risk.news_risk import NewsRiskEngine
from src.services.risk.risk_engine import RiskEngine


def test_decision_data_quality_invalid_abstains() -> None:
    engine = DecisionEngine()
    bad_quote = QuoteRaw(
        quote_id="q_bad",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=datetime.now(UTC),
        received_at=datetime.now(UTC),
        is_tradable=True,
        quality_state=DataQualityState.STALE,  # 陈旧数据
    )
    snap = AccountSnapshot()
    dec = engine.evaluate_decision(bad_quote, {}, snap)
    assert dec.action == DecisionAction.ABSTAIN
    assert "DATA_QUALITY_FAIL_STALE" in dec.reason_codes


def test_decision_event_lock_abstains() -> None:
    news_eng = NewsRiskEngine()
    now_dt = datetime(2026, 3, 3, 10, 0, tzinfo=UTC)
    news_eng.register_macro_event(
        MacroCalendarEvent(
            event_id="fomc_1",
            event_name="FOMC",
            scheduled_at=now_dt,
            lock_window_hours_before=1.0,
            lock_window_hours_after=1.0,
        )
    )
    engine = DecisionEngine(news_engine=news_eng)

    good_quote = QuoteRaw(
        quote_id="q1",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=now_dt,
        received_at=now_dt,
        is_tradable=True,
    )
    snap = AccountSnapshot()
    dec = engine.evaluate_decision(good_quote, {}, snap)
    assert dec.action == DecisionAction.ABSTAIN
    assert "EVENT_LOCK" in dec.risk_flags


def test_net_return_policy_uses_long_horizon_and_risk_adjusted_entry() -> None:
    trade_time = datetime(2026, 3, 3, 10, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="q_multi_window",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=trade_time,
        received_at=trade_time,
        is_tradable=True,
    )
    predictions = {
        horizon: ModelPrediction(
            horizon=horizon,
            expected_net_return=expected,
            net_return_lcb=lcb,
            uncertainty=uncertainty,
            win_probability=0.6,
        )
        for horizon, expected, lcb, uncertainty in (
            (HoldingPeriod.W1, 0.004, 0.003, 0.003),
            (HoldingPeriod.W2, 0.012, 0.002, 0.008),
            (HoldingPeriod.M1, 0.020, -0.015, 0.020),
        )
    }
    account = AccountSnapshot(cash_available=50_000.0)
    engine = DecisionEngine(
        edge_threshold=0.0035, use_lcb_gate=False, fusion_risk_weights=(0.5, 0.5), allow_position_additions=False
    )
    decision = engine.evaluate_decision(quote, predictions, account)
    assert decision.horizon_primary == HoldingPeriod.W2
    assert decision.action == DecisionAction.HOLD

    derived = engine.for_backtest(edge_threshold=0.0025)
    decision = derived.evaluate_decision(quote, predictions, account)
    assert decision.horizon_primary == HoldingPeriod.W2
    assert decision.action == DecisionAction.BUY
    assert "EDGE_EXCEEDS_THRESHOLD_RISK_ADJUSTED_0.0030" in decision.reason_codes

    invested = AccountSnapshot(cash_available=50_000.0, gold_total_g=2.0, gold_available_g=2.0)
    decision = derived.evaluate_decision(quote, predictions, invested)
    assert decision.action == DecisionAction.HOLD
    assert "POSITION_ADDITIONS_DISABLED" in decision.reason_codes


def test_decision_buy_and_sell_signals() -> None:
    engine = DecisionEngine(edge_threshold=0.002)
    # 周二上午 10:00（非周末休市风险期）
    trade_time = datetime(2026, 3, 3, 10, 0, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="q_tue",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=trade_time,
        received_at=trade_time,
        is_tradable=True,
    )
    snap = AccountSnapshot(cash_available=50000.0, gold_total_g=0.0)

    # 1. 产生超门槛 LCB 预测，触发 BUY
    bull_preds = {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=0.015,
            net_return_lcb=0.008,  # > 0.002
            win_probability=0.7,
        )
    }
    dec_buy = engine.evaluate_decision(quote, bull_preds, snap, target_buy_grams=2.0)
    assert dec_buy.action == DecisionAction.BUY
    assert dec_buy.delta_g == 2.0

    # 2. 持仓时预期显著负收益，触发平仓 SELL
    bear_preds = {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=-0.015,
            net_return_lcb=-0.025,
            win_probability=0.3,
        )
    }
    snap_holding = AccountSnapshot(cash_available=10000.0, gold_total_g=2.0, gold_available_g=2.0)
    dec_sell = engine.evaluate_decision(quote, bear_preds, snap_holding)
    assert dec_sell.action == DecisionAction.SELL
    assert dec_sell.delta_g == -2.0


def test_risk_gate_veto_rules() -> None:
    risk_eng = RiskEngine(
        risk_budget=RiskBudget(single_trade_net_exit_loss_pct=0.0025),
        trade_rule=TradeRule(buy_min_grams=1.0, liquidate_all_if_le_1g=True),
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
    )
    now_dt = datetime.now(UTC)

    # 1. 资金不足被风控一票否决
    dec = Decision(
        decision_id="d1",
        decision_at=now_dt,
        action=DecisionAction.BUY,
        delta_g=10.0,
        target_inventory_g=10.0,
        horizon_primary=HoldingPeriod.W1,
    )
    snap_low_cash = AccountSnapshot(cash_available=500.0)  # 买 10g 需要约 6000 元
    v_dec, _, violations = risk_eng.check_decision(
        dec,
        snap_low_cash,
        current_ask_price=600.0,
        current_bid_price=599.5,
    )
    assert v_dec.action == DecisionAction.ABSTAIN
    assert "INSUFFICIENT_CASH" in violations

    # 2. 碎片库存卖出规则：持仓 <= 1g 必须一次性全卖，若仅卖部分则被一票否决
    dec_sell_part = Decision(
        decision_id="d2",
        decision_at=now_dt,
        action=DecisionAction.SELL,
        delta_g=-0.5,  # 仅卖 0.5g
        target_inventory_g=0.3,
        horizon_primary=HoldingPeriod.W1,
    )
    snap_fragment = AccountSnapshot(gold_total_g=0.8, gold_available_g=0.8)
    v_dec_frag, _, violations_frag = risk_eng.check_decision(
        dec_sell_part,
        snap_fragment,
        current_ask_price=600.0,
        current_bid_price=599.5,
    )
    assert v_dec_frag.action == DecisionAction.ABSTAIN
    assert "FRACTIONAL_INVENTORY_MUST_LIQUIDATE_ALL_LE_1G" in violations_frag

    # 3. 熔断状态阻断任何交易
    v_dec_halt, _, violations_halt = risk_eng.check_decision(
        dec,
        AccountSnapshot(cash_available=100000.0),
        current_ask_price=600.0,
        current_bid_price=599.5,
        risk_state=RiskState.HALT_RECONCILE,
    )
    assert v_dec_halt.action == DecisionAction.ABSTAIN
    assert "HALT_RECONCILE_ACTIVE" in violations_halt


def test_risk_no_new_risk_blocks_buy_and_resets_target() -> None:
    snap = AccountSnapshot(cash_available=100000.0, gold_total_g=2.0, gold_available_g=2.0)
    decision = Decision(
        decision_id="blocked",
        decision_at=datetime.now(UTC),
        action=DecisionAction.BUY,
        delta_g=1.0,
        target_inventory_g=3.0,
        horizon_primary=HoldingPeriod.W1,
    )
    approved, _, violations = RiskEngine().check_decision(
        decision,
        snap,
        600.0,
        599.5,
        RiskState.NO_NEW_RISK,
    )
    assert approved.action == DecisionAction.ABSTAIN
    assert approved.target_inventory_g == snap.gold_total_g
    assert violations
    assert decision.action == DecisionAction.BUY


def test_risk_rejects_invalid_trade_direction_and_prices() -> None:
    snap = AccountSnapshot(cash_available=100000.0, gold_total_g=2.0, gold_available_g=2.0)
    for delta, ask, bid in [(1.0, 600.0, 599.5), (-1.0, 0.0, 0.0), (-1.0, float("nan"), 600.0)]:
        decision = Decision(
            decision_id="invalid",
            decision_at=datetime.now(UTC),
            action=DecisionAction.SELL,
            delta_g=delta,
            target_inventory_g=1.0,
            horizon_primary=HoldingPeriod.W1,
        )
        approved, _, violations = RiskEngine().check_decision(decision, snap, ask, bid)
        assert approved.action == DecisionAction.ABSTAIN
        assert approved.delta_g == 0.0
        assert approved.target_inventory_g == snap.gold_total_g
        assert violations


def test_risk_enforces_configured_exposure_limit() -> None:
    snap = AccountSnapshot(cash_available=10000.0)
    decision = Decision(
        decision_id="exposure",
        decision_at=datetime.now(UTC),
        action=DecisionAction.BUY,
        delta_g=2.0,
        target_inventory_g=2.0,
        horizon_primary=HoldingPeriod.W1,
    )
    risk = RiskEngine(risk_budget=RiskBudget(max_gold_exposure_pct=0.1))
    approved, _, violations = risk.check_decision(decision, snap, 600.0, 599.5)
    assert approved.action == DecisionAction.ABSTAIN
    assert "MAX_GOLD_EXPOSURE_EXCEEDED" in violations


def test_decision_partial_exit_preserves_frozen_inventory() -> None:
    trade_time = datetime(2026, 3, 3, 10, 0, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="partial",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=trade_time,
        received_at=trade_time,
        is_tradable=True,
    )
    predictions = {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1, expected_net_return=-0.02, net_return_lcb=-0.03, win_probability=0.1
        )
    }
    snap = AccountSnapshot(gold_total_g=3.0, gold_available_g=2.0, gold_frozen_g=1.0)
    decision = DecisionEngine().evaluate_decision(quote, predictions, snap)
    assert decision.delta_g == -2.0
    assert decision.target_inventory_g == 1.0
    assert decision.expected_cost is not None
    assert decision.expected_cost < 0.01


def test_decision_missing_predictions_abstains() -> None:
    now = datetime(2026, 3, 3, 10, 0, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="empty",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=now,
        received_at=now,
        is_tradable=True,
    )
    decision = DecisionEngine().evaluate_decision(quote, {}, AccountSnapshot(gold_total_g=2.0))
    assert decision.action == DecisionAction.ABSTAIN
    assert decision.target_inventory_g == 2.0
    assert decision.reason_codes == ["NO_VALID_PREDICTIONS"]


def test_decision_naive_as_of_normalized_as_utc() -> None:
    """无时区 as_of 在交易时段、周末风控窗口与冷却期判断中均按 UTC 统一解释。"""
    engine = DecisionEngine(edge_threshold=0.002, cooldown_seconds=3600.0)
    # 无时区 2024-01-01 01:00 按 UTC 解释 = 北京时间周一 09:00（开市）
    naive_open_utc = datetime(2024, 1, 1, 1, 0)
    quote = QuoteRaw(
        quote_id="q_naive",
        source_id="src",
        bid_price=600.0,
        ask_price=600.5,
        quote_at=naive_open_utc,
        received_at=naive_open_utc,
        is_tradable=True,
    )
    preds = {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=0.015,
            net_return_lcb=0.008,
            win_probability=0.7,
        )
    }
    snap = AccountSnapshot(cash_available=50000.0, gold_total_g=0.0)
    dec_open = engine.evaluate_decision(quote, preds, snap, as_of=naive_open_utc)
    assert dec_open.action == DecisionAction.BUY
    assert dec_open.decision_at == datetime(2024, 1, 1, 1, 0, tzinfo=UTC)

    # 无时区 2024-01-05 15:00 按 UTC 解释 = 北京时间周五 23:00（周末风控窗口内）
    naive_weekend_utc = datetime(2024, 1, 5, 15, 0)
    dec_weekend = engine.evaluate_decision(quote, preds, snap, as_of=naive_weekend_utc)
    assert dec_weekend.action == DecisionAction.ABSTAIN
    assert "WEEKEND_RISK_WINDOW" in dec_weekend.risk_flags
    assert "BLOCKED_BY_WEEKEND_RISK_WINDOW" in dec_weekend.reason_codes
