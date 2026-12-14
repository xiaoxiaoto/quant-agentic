"""成本感知无交易区与最小持仓保护期单元测试。"""

from datetime import UTC, datetime, timedelta

from src.configs.trading import DecisionNetReturnPolicy
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, DecisionAction, HoldingPeriod
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.services.decision.decision_engine import DecisionEngine
from src.services.research.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.research.full_pipeline_search import FullPipelineSearchService


def _make_quote(ts: datetime, bid: float = 599.4, ask: float = 600.6) -> QuoteRaw:
    return QuoteRaw(
        quote_id="q_deadband_test",
        source_id="test_bank",
        product_code="GOLD_ACCUMULATION",
        bid_price=bid,
        ask_price=ask,
        quote_at=ts,
        received_at=ts,
        available_at=ts,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )


def _make_prediction(expected_net_return: float, lcb: float | None = None) -> dict[HoldingPeriod, ModelPrediction]:
    return {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=expected_net_return,
            net_return_lcb=expected_net_return if lcb is None else lcb,
            win_probability=0.65 if expected_net_return > 0 else 0.35,
            uncertainty=0.002,
            model_version="test",
        )
    }


def _make_account(gold_g: float = 0.0) -> AccountSnapshot:
    return AccountSnapshot(
        as_of=datetime(2026, 6, 3, 6, 0, tzinfo=UTC),
        cash_available=100000.0,
        cash_frozen=0.0,
        gold_available_g=gold_g,
        gold_frozen_g=0.0,
        gold_total_g=gold_g,
        cost_basis_per_g=600.0 if gold_g > 0 else None,
    )


def test_cost_deadband_blocks_marginal_entry_and_exit() -> None:
    """成本感知无交易区倍率生效时，微弱边际收益不得触发开仓或平仓。"""
    ts = datetime(2026, 6, 3, 6, 0, tzinfo=UTC)  # 周三盘中
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)
    # 实测往返成本 ≈ 0.4% + 0.2% = 0.6%，1.5x 动态无交易区门槛 ≈ 0.9%
    engine = DecisionEngine(
        edge_threshold=0.001,
        exit_threshold=-0.005,
        fee_rule=fee_rule,
        use_lcb_gate=True,
        cost_deadband_multiplier=1.5,
    )
    quote = _make_quote(ts, bid=599.4, ask=600.6)

    # 预期净收益 0.5% > 静态 0.1%，但 < 动态成本无交易区 0.9% -> HOLD
    dec_buy_blocked = engine.evaluate_decision(quote, _make_prediction(0.005), _make_account(0.0), as_of=ts)
    assert dec_buy_blocked.action == DecisionAction.HOLD

    # 预期净收益 1.2% > 动态成本无交易区 0.9% -> BUY
    dec_buy_ok = engine.evaluate_decision(quote, _make_prediction(0.012), _make_account(0.0), as_of=ts)
    assert dec_buy_ok.action == DecisionAction.BUY

    # 持仓状态下预期继续持有净收益 -0.6% < 静态 -0.5%，但未突破动态卖出无交易区 -0.9% -> HOLD
    dec_sell_blocked = engine.evaluate_decision(quote, _make_prediction(-0.012), _make_account(10.0), as_of=ts)
    assert dec_sell_blocked.action == DecisionAction.HOLD

    # 深度转弱突破动态无交易区 -> SELL
    dec_sell_ok = engine.evaluate_decision(quote, _make_prediction(-0.020), _make_account(10.0), as_of=ts)
    assert dec_sell_ok.action == DecisionAction.SELL


def test_min_hold_period_blocks_normal_sell_but_allows_emergency_drawdown_exit() -> None:
    """最小持仓保护期抑制短期震荡卖出，但不得阻断强制回撤止损。"""
    opened_at = datetime(2026, 6, 1, 6, 0, tzinfo=UTC)
    early_ts = opened_at + timedelta(days=3)  # 周四，未满 10 天
    mature_ts = opened_at + timedelta(days=11)  # 周五盘中，已满 10 天

    engine = DecisionEngine(
        edge_threshold=0.001,
        exit_threshold=-0.005,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        min_hold_seconds=10 * 86400.0,
        regime_drawdown_gate_pct=0.07,
        regime_drawdown_force_exit=True,
    )

    # 未满最小持有期时，普通转弱信号被拦截为 HOLD
    dec_early = engine.evaluate_decision(
        _make_quote(early_ts),
        _make_prediction(-0.03),
        _make_account(10.0),
        as_of=early_ts,
        position_opened_at=opened_at,
    )
    assert dec_early.action == DecisionAction.HOLD
    assert "MIN_HOLD_PERIOD_ACTIVE" in dec_early.risk_flags
    assert "SELL_BLOCKED_BY_MIN_HOLD_PERIOD" in dec_early.reason_codes

    # 未满最小持有期但触发强制回撤保护时，必须允许立即平仓
    dec_emergency = engine.evaluate_decision(
        _make_quote(early_ts),
        _make_prediction(-0.03),
        _make_account(10.0),
        as_of=early_ts,
        rolling_drawdown_pct=0.08,
        position_opened_at=opened_at,
    )
    assert dec_emergency.action == DecisionAction.SELL
    assert any(r.startswith("FORCE_EXIT_REGIME_DRAWDOWN_") for r in dec_emergency.reason_codes)

    # 满 10 天后，普通卖出信号正常放行
    dec_mature = engine.evaluate_decision(
        _make_quote(mature_ts),
        _make_prediction(-0.03),
        _make_account(10.0),
        as_of=mature_ts,
        position_opened_at=opened_at,
    )
    assert dec_mature.action == DecisionAction.SELL


def test_for_backtest_and_policy_preserve_cost_deadband_fields() -> None:
    """回测派生与策略配置模型完整保留成本无交易区与最小持仓参数。"""
    policy = DecisionNetReturnPolicy(
        entry_threshold=0.006,
        exit_threshold=-0.006,
        min_hold_seconds=864000.0,
        cost_deadband_multiplier=1.6,
    )
    engine = DecisionEngine(
        edge_threshold=policy.entry_threshold,
        exit_threshold=policy.exit_threshold,
        min_hold_seconds=policy.min_hold_seconds,
        cost_deadband_multiplier=policy.cost_deadband_multiplier,
    )
    cloned = engine.for_backtest()
    assert cloned.min_hold_seconds == 864000.0
    assert cloned.cost_deadband_multiplier == 1.6


def test_research_evaluator_applies_cost_deadband_multiplier() -> None:
    """研究回测评估器在启用动态成本无交易区倍率时，拦截微弱边际开仓并放行强信号。"""
    base_ts = datetime(2026, 6, 1, 6, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    for day_offset in range(6):
        ts = base_ts + timedelta(days=day_offset)
        price = 600.0 + day_offset * 1.5
        bars.append(
            KLineBar(
                product_code="CMBC-JCJ",
                interval="1d",
                source="jd_public_kline",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=price,
                high_price=price + 1.0,
                low_price=price - 1.0,
                close_price=price,
                collected_at=ts,
                available_at=ts,
            )
        )
    base_feats: list[dict[str, float | None]] = [{"return_3d": 0.0, "return_1d": 0.0} for _ in bars]
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)

    # 往返成本 = 0.004 + 0.002 = 0.006；1.5x 无交易区门槛 = 0.009
    marginal_preds = [
        _make_prediction(0.005),
        _make_prediction(0.005),
        _make_prediction(-0.020),
        _make_prediction(0.0),
        _make_prediction(0.0),
        _make_prediction(0.0),
    ]
    base_req = FullPipelineExperimentRequest(
        horizons=[HoldingPeriod.W1],
        entry_threshold=0.001,
        exit_threshold=-0.004,
        spread_pct=0.002,
        cooldown_seconds=0.0,
        cost_deadband_multiplier=0.0,
    )
    rows_off = FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=marginal_preds,
        request=base_req,
        fee_rule=fee_rule,
        test_start=0,
        test_end=len(bars),
        strict_open_time=False,
        ablation_codes=["E11"],
    )
    assert rows_off[0].trade_count >= 1

    deadband_req = base_req.model_copy(update={"cost_deadband_multiplier": 1.5})
    rows_blocked = FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=marginal_preds,
        request=deadband_req,
        fee_rule=fee_rule,
        test_start=0,
        test_end=len(bars),
        strict_open_time=False,
        ablation_codes=["E11"],
    )
    assert rows_blocked[0].trade_count == 0

    strong_preds = [
        _make_prediction(0.012),
        _make_prediction(0.012),
        _make_prediction(-0.025),
        _make_prediction(0.0),
        _make_prediction(0.0),
        _make_prediction(0.0),
    ]
    rows_strong = FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=strong_preds,
        request=deadband_req,
        fee_rule=fee_rule,
        test_start=0,
        test_end=len(bars),
        strict_open_time=False,
        ablation_codes=["E11"],
    )
    assert rows_strong[0].trade_count >= 1


def test_search_fingerprint_and_ablation_grid_include_cost_deadband_multiplier() -> None:
    """策略搜索默认保持无交易区倍率为 0，且指纹能区分不同动态成本无交易区档位。"""
    req_default = FullPipelineExperimentRequest()
    req_deadband = req_default.model_copy(update={"cost_deadband_multiplier": 1.25})
    assert req_default.cost_deadband_multiplier == 0.0
    assert FullPipelineSearchService._param_fingerprint(req_default) != FullPipelineSearchService._param_fingerprint(
        req_deadband
    )
    assert FullPipelineSearchService._COST_DEADBAND_MULTIPLIER_VALUES == (0.0, 1.0, 1.25, 1.5)
