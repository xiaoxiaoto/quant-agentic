"""影子运行全链路仿真单元测试。"""

from datetime import UTC, datetime, timedelta

from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.services.execution.shadow_runner import ShadowRunner


def test_shadow_runner_full_pipeline() -> None:
    runner = ShadowRunner(initial_cash=50000.0, fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004))
    base_t = datetime(2026, 3, 2, 9, 30, tzinfo=UTC)

    # 构造模拟连续行情序列
    quotes = [
        QuoteRaw(
            quote_id=f"q_{i}",
            source_id="src",
            bid_price=600.0 + (i % 5) * 2.0,
            ask_price=600.5 + (i % 5) * 2.0,
            quote_at=base_t + timedelta(hours=i * 4),
            received_at=base_t + timedelta(hours=i * 4),
            is_tradable=True,
        )
        for i in range(25)
    ]

    report = runner.run_shadow_simulation(quotes, trade_grams_per_order=1.0)
    assert report.run_id.startswith("shadow_")
    assert report.initial_cash == 50000.0
    assert report.final_equity > 0.0
    assert report.max_drawdown_pct >= 0.0
    assert report.summary != ""


def test_shadow_runner_counts_closed_trade_pnl_and_initial_drawdown() -> None:
    from unittest.mock import MagicMock

    from src.contracts.domains.decision import Decision
    from src.contracts.enums.trading import DecisionAction, HoldingPeriod
    from src.services.decision.decision_engine import DecisionEngine
    from src.services.execution.rfq_execution import RFQExecutionEngine

    base = datetime(2026, 3, 2, 10, tzinfo=UTC)
    prices = [100, 110, 100, 95]
    quotes = [
        QuoteRaw(
            quote_id=str(i),
            source_id="s",
            bid_price=price,
            ask_price=price,
            quote_at=base + timedelta(hours=i),
            received_at=base + timedelta(hours=i),
            is_tradable=True,
        )
        for i, price in enumerate(prices)
    ]
    decision = MagicMock(spec=DecisionEngine)
    decision.evaluate_decision.side_effect = [
        Decision(
            decision_id=str(i),
            decision_at=q.quote_at,
            action=action,
            delta_g=grams,
            target_inventory_g=max(grams, 0),
            horizon_primary=HoldingPeriod.W1,
        )
        for i, (q, action, grams) in enumerate(
            zip(
                quotes,
                [DecisionAction.BUY, DecisionAction.SELL, DecisionAction.BUY, DecisionAction.SELL],
                [1, -1, 1, -1],
                strict=True,
            )
        )
    ]
    rfq = MagicMock(wraps=RFQExecutionEngine(fee_rule=FeeRule(sell_fee_rate=0)))
    report = ShadowRunner(
        initial_cash=1000, decision_engine=decision, rfq_engine=rfq, fee_rule=FeeRule(sell_fee_rate=0)
    ).run_shadow_simulation(quotes)
    assert report.winning_trades == 1
    assert report.win_rate == 0.5
    assert report.max_drawdown_pct > 0
    assert all(len(call.kwargs["candidate_quotes"]) == 1 for call in rfq.simulate_execution.call_args_list)


def test_shadow_runner_uses_visibility_time_and_omits_uncomputed_dsr() -> None:
    from unittest.mock import MagicMock

    from src.contracts.domains.decision import Decision
    from src.contracts.enums.trading import DecisionAction, HoldingPeriod
    from src.services.decision.decision_engine import DecisionEngine

    base = datetime(2026, 3, 2, 10, tzinfo=UTC)
    delayed = QuoteRaw(
        quote_id="delayed",
        source_id="s",
        bid_price=100,
        ask_price=100,
        quote_at=base,
        received_at=base + timedelta(hours=2),
        is_tradable=True,
    )
    earlier = QuoteRaw(
        quote_id="visible-first",
        source_id="s",
        bid_price=100,
        ask_price=100,
        quote_at=base + timedelta(hours=1),
        received_at=base + timedelta(hours=1),
        is_tradable=True,
    )
    engine = MagicMock(spec=DecisionEngine)
    engine.evaluate_decision.return_value = Decision(
        decision_id="hold",
        decision_at=base,
        action=DecisionAction.HOLD,
        delta_g=0,
        target_inventory_g=0,
        horizon_primary=HoldingPeriod.W1,
    )
    report = ShadowRunner(decision_engine=engine).run_shadow_simulation([delayed, earlier])
    calls = engine.evaluate_decision.call_args_list
    assert [call.kwargs["quote"].quote_id for call in calls] == ["visible-first", "delayed"]
    assert calls[-1].kwargs["account"].as_of == delayed.received_at
    assert report.start_time == earlier.received_at
    assert report.end_time == delayed.received_at
    assert report.deflated_sharpe is None


def test_shadow_equity_includes_remaining_position_exit_fee() -> None:
    from unittest.mock import MagicMock

    from src.contracts.domains.decision import Decision
    from src.contracts.enums.trading import DecisionAction, HoldingPeriod
    from src.services.decision.decision_engine import DecisionEngine
    from src.services.execution.rfq_execution import RFQExecutionEngine

    now = datetime(2026, 3, 2, 10, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="buy-only",
        source_id="s",
        bid_price=100,
        ask_price=100,
        quote_at=now,
        received_at=now,
        is_tradable=True,
    )
    decision = MagicMock(spec=DecisionEngine)
    decision.evaluate_decision.return_value = Decision(
        decision_id="buy",
        decision_at=now,
        action=DecisionAction.BUY,
        delta_g=1,
        target_inventory_g=1,
        horizon_primary=HoldingPeriod.W1,
    )
    fee = FeeRule(sell_fee_rate=0.01)
    rfq = RFQExecutionEngine(fee_rule=fee, prog_delay_drift_rate=0)
    report = ShadowRunner(
        initial_cash=1000, fee_rule=fee, decision_engine=decision, rfq_engine=rfq
    ).run_shadow_simulation([quote])
    assert report.final_equity == 999.0
    assert report.total_return_pct == -0.001
    assert report.max_drawdown_pct == 0.001


def test_shadow_runner_delayed_execution_defers_settlement_and_freezes_resources() -> None:
    """验证延迟执行在到达可成交时点前不提前入账，且冻结资金防止重复下单。"""
    from unittest.mock import MagicMock

    from src.contracts.domains.account import AccountSnapshot
    from src.contracts.domains.decision import Decision
    from src.contracts.enums.trading import DecisionAction, HoldingPeriod
    from src.services.decision.decision_engine import DecisionEngine
    from src.services.execution.rfq_execution import RFQExecutionEngine

    base = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    quotes = [
        QuoteRaw(
            quote_id="q0",
            source_id="s",
            bid_price=500.0,
            ask_price=500.0,
            quote_at=base,
            received_at=base,
            is_tradable=True,
        ),
        QuoteRaw(
            quote_id="q1_mid",
            source_id="s",
            bid_price=400.0,
            ask_price=400.0,
            quote_at=base + timedelta(seconds=2),
            received_at=base + timedelta(seconds=2),
            is_tradable=True,
        ),
        QuoteRaw(
            quote_id="q2_fill",
            source_id="s",
            bid_price=600.0,
            ask_price=600.0,
            quote_at=base + timedelta(seconds=5),
            received_at=base + timedelta(seconds=5),
            is_tradable=True,
        ),
    ]

    observed_snapshots: list[AccountSnapshot] = []
    decision = MagicMock(spec=DecisionEngine)

    def _eval(**kwargs: object) -> Decision:
        snap = kwargs["account"]
        assert isinstance(snap, AccountSnapshot)
        observed_snapshots.append(snap)
        quote = kwargs["quote"]
        assert isinstance(quote, QuoteRaw)
        if quote.quote_id == "q0":
            return Decision(
                decision_id="buy_0",
                decision_at=quote.received_at,
                action=DecisionAction.BUY,
                delta_g=2.0,
                target_inventory_g=2.0,
                horizon_primary=HoldingPeriod.W1,
            )
        return Decision(
            decision_id=f"hold_{quote.quote_id}",
            decision_at=quote.received_at,
            action=DecisionAction.HOLD,
            delta_g=0.0,
            target_inventory_g=snap.gold_total_g,
            horizon_primary=HoldingPeriod.W1,
        )

    decision.evaluate_decision.side_effect = _eval
    fee = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.0)
    rfq = RFQExecutionEngine(fee_rule=fee, prog_delay_drift_rate=0.0)
    report = ShadowRunner(
        initial_cash=10000.0,
        decision_engine=decision,
        rfq_engine=rfq,
        fee_rule=fee,
        execution_delay_seconds=3.0,
    ).run_shadow_simulation(quotes)

    assert len(observed_snapshots) == 3
    # q1_mid 时点尚未到期：不可看到未来持仓，且待成交买单资金已冻结
    assert observed_snapshots[1].gold_total_g == 0.0
    assert observed_snapshots[1].cash_frozen == 1000.0
    assert observed_snapshots[1].cash_available == 9000.0
    # q2_fill 时点已到期：先按 q2_fill 成交入账并释放冻结，再评估该步决策
    assert observed_snapshots[2].gold_total_g == 2.0
    assert observed_snapshots[2].cash_frozen == 0.0
    assert observed_snapshots[2].cash_available == 8800.0
    # q0/q1_mid 期间未提前持有未来仓位，因此不会因 q1_mid=400 产生虚假回撤
    assert report.total_trades == 1
    assert report.trades[0].price == 600.0
    assert report.trades[0].timestamp == quotes[2].received_at
    assert report.max_drawdown_pct == 0.0
    assert report.final_equity == 10000.0


def test_shadow_runner_skips_mapped_horizons_and_rechecks_execution() -> None:
    """验证回放排除期限回退映射并仅在独立期限上评估，同时按净变现权益记账。"""
    from unittest.mock import MagicMock

    from src.contracts.domains.feature import FeatureSet, ModelPrediction
    from src.contracts.enums.trading import HoldingPeriod
    from src.services.decision.decision_engine import DecisionEngine
    from src.services.execution.rfq_execution import RFQExecutionEngine

    predictor = MagicMock()
    predictor.get_model_info.return_value = {
        "horizons": ["1d", "1w"],
        "mapped_horizons": {"1d": "1w"},
    }
    captured_pred_keys: list[tuple[HoldingPeriod, ...]] = []

    def _predict(feats: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        del feats
        return ModelPrediction(
            model_version="stub_lgbm",
            horizon=horizon,
            expected_net_return=0.015,
            net_return_lcb=0.008,
            win_probability=0.75,
            uncertainty=0.002,
            is_calibrated=True,
        )

    predictor.predict.side_effect = _predict
    decision = DecisionEngine(fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004))
    orig_eval = decision.evaluate_decision

    def _spy_eval(**kwargs: object) -> object:
        preds = kwargs["predictions"]
        assert isinstance(preds, dict)
        captured_pred_keys.append(tuple(sorted(preds.keys(), key=lambda h: h.value)))
        return orig_eval(**kwargs)  # type: ignore[arg-type]

    decision.evaluate_decision = _spy_eval  # type: ignore[method-assign]
    base_t = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    quotes = [
        QuoteRaw(
            quote_id=f"qs_{i}",
            source_id="src",
            bid_price=600.0 + i,
            ask_price=600.2 + i,
            quote_at=base_t + timedelta(hours=i),
            received_at=base_t + timedelta(hours=i),
            is_tradable=True,
        )
        for i in range(10)
    ]
    fee = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)
    report = ShadowRunner(
        initial_cash=20000.0,
        predictor=predictor,
        decision_engine=decision,
        rfq_engine=RFQExecutionEngine(fee_rule=fee, prog_delay_drift_rate=0.0),
        fee_rule=fee,
    ).run_shadow_simulation(quotes, trade_grams_per_order=2.0)

    assert captured_pred_keys
    assert all(keys == (HoldingPeriod.W1,) for keys in captured_pred_keys)
    assert report.total_trades >= 1
