"""在线决策引擎与京东模拟盘牛熊滚动回撤门控单元测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from src.configs.trading import DecisionNetReturnPolicy
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, DecisionAction, HoldingPeriod
from src.repositories.market_bar import MarketBarRepository
from src.services.decision.decision_engine import DecisionEngine
from src.services.execution.paper_trading import PaperTradingService
from src.services.risk.news_risk import NewsRiskEngine


def _make_quote(price: float = 900.0, as_of: datetime | None = None) -> QuoteRaw:
    ts = as_of or datetime(2026, 12, 9, 6, 0, tzinfo=UTC)
    return QuoteRaw(
        quote_id="q_test_dd",
        source_id="test_src",
        product_code="GOLD_ACCUMULATION",
        quote_at=ts,
        received_at=ts,
        available_at=ts,
        bid_price=price * 0.999,
        ask_price=price * 1.001,
        quality_state=DataQualityState.NORMAL,
        is_tradable=True,
    )


def _make_bullish_predictions() -> dict[HoldingPeriod, ModelPrediction]:
    return {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=0.02,
            net_return_lcb=0.01,
            win_probability=0.65,
            uncertainty=0.01,
        )
    }


def test_decision_engine_drawdown_force_exit_and_hysteresis() -> None:
    """触发回撤门控破位退出时应主动平仓、锁定期间屏蔽加仓，回落至回滞线以下恢复买入。"""
    policy = DecisionNetReturnPolicy(
        entry_threshold=0.0,
        exit_threshold=-0.004,
        lambda_downside=0.0,
        lambda_uncertainty=0.5,
        use_lcb_gate=True,
        allow_position_additions=True,
        regime_drawdown_gate_pct=0.03,
        regime_drawdown_force_exit=True,
        regime_drawdown_reentry_ratio=0.33,
        regime_drawdown_lookback_days=28,
    )
    engine = DecisionEngine(
        edge_threshold=policy.entry_threshold,
        exit_threshold=policy.exit_threshold,
        use_lcb_gate=policy.use_lcb_gate,
        fusion_risk_weights=(policy.lambda_downside, policy.lambda_uncertainty),
        allow_position_additions=policy.allow_position_additions,
        regime_drawdown_gate_pct=policy.regime_drawdown_gate_pct,
        regime_drawdown_force_exit=policy.regime_drawdown_force_exit,
        regime_drawdown_reentry_ratio=policy.regime_drawdown_reentry_ratio,
        regime_drawdown_lookback_days=policy.regime_drawdown_lookback_days,
    )
    now = datetime(2026, 12, 9, 6, 0, tzinfo=UTC)
    quote = _make_quote(900.0, now)
    preds = _make_bullish_predictions()

    # 1. 有持仓且回撤 >= 3%，即使模型看多也触发破位主动平仓
    holding_acc = AccountSnapshot(as_of=now, cash_available=50000.0, gold_total_g=5.0, gold_available_g=5.0)
    dec_exit = engine.evaluate_decision(
        quote=quote,
        predictions=preds,
        account=holding_acc,
        target_buy_grams=2.0,
        as_of=now,
        rolling_drawdown_pct=0.035,
        drawdown_locked=True,
    )
    assert dec_exit.action == DecisionAction.SELL
    assert dec_exit.delta_g == -5.0
    assert "REGIME_DRAWDOWN_GATE_ACTIVE" in dec_exit.risk_flags
    assert any(code.startswith("FORCE_EXIT_REGIME_DRAWDOWN_") for code in dec_exit.reason_codes)

    # 2. 空仓且处于回滞锁定区间（0.99% < 2.0% < 3.0%），屏蔽新开多仓
    flat_acc = AccountSnapshot(as_of=now, cash_available=100000.0, gold_total_g=0.0, gold_available_g=0.0)
    dec_blocked = engine.evaluate_decision(
        quote=quote,
        predictions=preds,
        account=flat_acc,
        target_buy_grams=2.0,
        as_of=now,
        rolling_drawdown_pct=0.02,
        drawdown_locked=True,
    )
    assert dec_blocked.action == DecisionAction.HOLD
    assert "REGIME_DRAWDOWN_GATE_ACTIVE" in dec_blocked.risk_flags
    assert any(code.startswith("BLOCKED_BY_REGIME_DRAWDOWN_") for code in dec_blocked.reason_codes)

    # 3. 回撤回落至 0.03 * 0.33 = 0.0099 以下，解除锁定并允许买入
    dec_reentry = engine.evaluate_decision(
        quote=quote,
        predictions=preds,
        account=flat_acc,
        target_buy_grams=2.0,
        as_of=now,
        rolling_drawdown_pct=0.005,
        drawdown_locked=True,
    )
    assert dec_reentry.action == DecisionAction.BUY
    assert dec_reentry.delta_g == 2.0
    assert "REGIME_DRAWDOWN_GATE_ACTIVE" not in dec_reentry.risk_flags


def test_news_risk_describes_regime_drawdown_gate_flag() -> None:
    """风控标签明细解析应为回撤门控输出中文标题与说明。"""
    engine = NewsRiskEngine()
    details = engine.describe_risk_flags(["REGIME_DRAWDOWN_GATE_ACTIVE"])
    assert len(details) == 1
    assert details[0]["flag"] == "REGIME_DRAWDOWN_GATE_ACTIVE"
    assert details[0]["title"] == "牛熊回撤门控已触发"


def test_paper_trading_resolves_causal_rolling_drawdown_and_hysteresis(tmp_path: Path) -> None:
    """模拟盘应基于日 K 线与当前实时报价严格因果计算滚动回撤与回滞锁定状态。"""
    db_path = tmp_path / "dd_test.sqlite3"
    bar_repo = MarketBarRepository(db_path)
    base_dt = datetime(2026, 11, 20, 16, 0, tzinfo=UTC)
    closes = [1000.0, 965.0, 980.0]  # 峰值 1000 -> 回撤 3.5% 触发锁定 -> 反弹至 980（回撤 2% 仍锁定）
    bars = [
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=base_dt + timedelta(days=i),
            trade_date=(base_dt + timedelta(days=i)).date().isoformat(),
            collected_at=base_dt + timedelta(days=i, hours=1),
            available_at=base_dt + timedelta(days=i, hours=1),
            open_price=c,
            high_price=c,
            low_price=c,
            close_price=c,
            volume=1.0,
        )
        for i, c in enumerate(closes)
    ]
    bar_repo.save_klines(bars)

    decision = DecisionEngine(
        regime_drawdown_gate_pct=0.03,
        regime_drawdown_force_exit=True,
        regime_drawdown_reentry_ratio=0.33,
        regime_drawdown_lookback_days=28,
    )
    dummy: Any = SimpleNamespace()
    service = PaperTradingService(
        quotes=cast(Any, dummy),
        ledger=cast(Any, dummy),
        feature_engine=cast(Any, dummy),
        predictor=cast(Any, dummy),
        decision_engine=decision,
        risk_engine=cast(Any, dummy),
        rfq_engine=cast(Any, dummy),
        execution_adapter=cast(Any, dummy),
        jd_gold=cast(Any, dummy),
        synthetic_reference_product="CMBC-JCJ",
        market_bars=bar_repo,
    )

    now = base_dt + timedelta(days=3)
    # 当前价 980（回撤 2%），因前日已触及 3.5% 且未回落至 0.99% 以下，仍处于锁定态
    dd_locked_val, is_locked = service._resolve_regime_drawdown_state(_make_quote(980.0, now), as_of=now)
    assert dd_locked_val == 0.02
    assert is_locked is True

    # 当前价反弹至 995（回撤 0.5% <= 0.99%），解除锁定
    dd_unlocked_val, is_still_locked = service._resolve_regime_drawdown_state(_make_quote(995.0, now), as_of=now)
    assert dd_unlocked_val == 0.005
    assert is_still_locked is False
