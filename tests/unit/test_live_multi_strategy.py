"""实盘多策略并行评估与合规风控边界单元测试。"""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import (
    AlertCategory,
    DataQualityState,
    DecisionAction,
    HoldingPeriod,
    SessionMode,
)
from src.repositories.quote import QuoteRepository
from src.services.decision.decision_engine import DecisionEngine
from src.services.decision.strategy_evaluation import StrategyEvaluationService
from src.services.execution.execution_adapter import ExecutionAdapter
from src.services.execution.live_trading import LiveAuxiliaryStrategy, LiveTradingService
from src.services.execution.reconciliation import ReconciliationService
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.alert_service import AlertService
from src.services.risk.risk_engine import RiskEngine


class _FixedPredictionModel:
    """返回固定预测值的轻量测试模型。"""

    def __init__(
        self,
        *,
        model_id: str,
        horizons: list[str],
        expected_net_return: float,
        net_return_lcb: float,
        fail: bool = False,
    ) -> None:
        self._model_id = model_id
        self._horizons = horizons
        self._expected_net_return = expected_net_return
        self._net_return_lcb = net_return_lcb
        self._fail = fail

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        _ = features
        if self._fail:
            raise RuntimeError("模拟辅助策略推理异常")
        return ModelPrediction(
            horizon=horizon,
            expected_net_return=self._expected_net_return,
            net_return_lcb=self._net_return_lcb,
            win_probability=0.65,
            uncertainty=0.005,
        )

    def get_model_info(self) -> dict[str, object]:
        return {
            "backend": "fusion",
            "model_id": self._model_id,
            "horizons": list(self._horizons),
        }


def _make_quote(now: datetime) -> QuoteRaw:
    return QuoteRaw(
        quote_id="q_live_multi_001",
        source_id="BANK_TEST",
        product_code="GOLD_ACCUMULATION",
        bid_price=600.0,
        ask_price=601.0,
        quote_at=now,
        received_at=now,
        available_at=now,
        is_tradable=True,
        is_synthetic=False,
        payload_hash="hash_live_multi_001",
        quality_state=DataQualityState.NORMAL,
    )


def _build_service(
    tmp_path: Path,
    *,
    primary_model: _FixedPredictionModel,
    aux_specs: list[tuple[str, str, SessionMode, _FixedPredictionModel, bool]],
) -> LiveTradingService:
    calendar = SessionCalendar()
    quotes = QuoteRepository(storage_dir=tmp_path / "quotes", database_path=tmp_path / "test.sqlite3")
    ledger = ShadowLedger(initial_cash=100000.0)
    features = FeatureEngine(calendar=calendar)
    primary_predictor = ModelPredictor(model=primary_model)
    primary_decision = DecisionEngine(calendar=calendar, edge_threshold=0.001, use_lcb_gate=True)
    risk = RiskEngine()
    alerts = AlertService()
    recon = ReconciliationService()
    execution = ExecutionAdapter(ledger=ledger, is_live_enabled=False)
    jd_gold = MagicMock()
    live_quotes = MagicMock()
    live_quotes.latest.return_value = None

    primary_eval = StrategyEvaluationService(
        feature_engine=features,
        predictor=primary_predictor,
        decision_engine=primary_decision,
        risk_engine=risk,
    )
    aux_strategies: list[LiveAuxiliaryStrategy] = []
    for sid, label, smode, model, verified in aux_specs:
        aux_pred = ModelPredictor(model=model)
        aux_dec = DecisionEngine(calendar=calendar, edge_threshold=0.0, use_lcb_gate=True)
        aux_eval = StrategyEvaluationService(
            feature_engine=features,
            predictor=aux_pred,
            decision_engine=aux_dec,
            risk_engine=risk,
        )
        raw_mid = model.get_model_info().get("model_id")
        aux_strategies.append(
            LiveAuxiliaryStrategy(
                strategy_id=sid,
                strategy_label=label,
                strategy_eval=aux_eval,
                model_id=raw_mid if isinstance(raw_mid, str) else None,
                session_mode=smode,
                holdout_verified=verified,
                verification_note="未通过留出验收，仅观察",
            )
        )

    return LiveTradingService(
        quotes=quotes,
        ledger=ledger,
        feature_engine=features,
        predictor=primary_predictor,
        decision_engine=primary_decision,
        risk_engine=risk,
        alert_service=alerts,
        reconciliation_service=recon,
        execution_adapter=execution,
        jd_gold=jd_gold,
        live_quotes=live_quotes,
        session_calendar=calendar,
        strategy_eval=primary_eval,
        auxiliary_strategies=aux_strategies,
    )


def test_live_evaluate_once_returns_primary_and_auxiliary_results_with_research_only_gate(tmp_path: Path) -> None:
    """实盘评估并行输出主融合与多盘型结果，未通过留出验收的辅助策略强制 RESEARCH_ONLY 且不污染主冷却。"""
    # 2026-12-09 02:00 UTC = 北京时间 10:00（工作日正常交易时段）
    now = datetime(2026, 12, 9, 2, 0, 0, tzinfo=UTC)
    quote = _make_quote(now)

    service = _build_service(
        tmp_path,
        primary_model=_FixedPredictionModel(
            model_id="fusion_primary_001",
            horizons=["1w"],
            expected_net_return=0.0002,
            net_return_lcb=-0.002,
        ),
        aux_specs=[
            (
                "swing_1208_asia",
                "12-08 亚盘波段 (asia)",
                SessionMode.ASIA,
                _FixedPredictionModel(
                    model_id="fusion_asia_001",
                    horizons=["1w", "2w"],
                    expected_net_return=0.012,
                    net_return_lcb=0.006,
                ),
                False,
            ),
            (
                "swing_1208_broken",
                "12-08 异常隔离测试 (us)",
                SessionMode.US,
                _FixedPredictionModel(
                    model_id="fusion_us_broken",
                    horizons=["1w"],
                    expected_net_return=0.01,
                    net_return_lcb=0.005,
                    fail=True,
                ),
                False,
            ),
        ],
    )

    res = service.evaluate_once(quote=quote, as_of=now)

    # 顶层主字段保持向后兼容（主策略为 HOLD，未生成主提醒）
    assert res.approved_decision is not None
    assert res.approved_decision.action == DecisionAction.HOLD
    assert res.alert is None
    assert len(res.strategy_results) == 3

    primary_item = res.strategy_results[0]
    assert primary_item.is_primary is True
    assert primary_item.strategy_id == "primary_fusion"
    assert primary_item.model_id == "fusion_primary_001"
    assert primary_item.approved_decision is not None
    assert primary_item.approved_decision.action == DecisionAction.HOLD

    # 辅助未验收策略触发 BUY 时强制打标并仅生成 RESEARCH_ONLY 提醒
    asia_item = res.strategy_results[1]
    assert asia_item.is_primary is False
    assert asia_item.session_mode == SessionMode.ASIA
    assert asia_item.holdout_verified is False
    assert asia_item.approved_decision is not None
    assert asia_item.approved_decision.action == DecisionAction.BUY
    assert "UNVERIFIED_HOLDOUT_STRATEGY" in asia_item.approved_decision.risk_flags
    assert asia_item.alert is not None
    assert asia_item.alert.category == AlertCategory.RESEARCH_ONLY
    assert asia_item.alert.is_reference_estimated is True

    # 单辅助策略异常被隔离，不影响主策略与其余辅助策略
    broken_item = res.strategy_results[2]
    assert broken_item.approved_decision is None
    assert "AUXILIARY_STRATEGY_ERROR" in broken_item.risk_violations


def test_jd_sim_auto_trader_status_exposes_quant_summary_and_conclusion() -> None:
    """京东模拟盘自动守护状态包含详细量化指标与最终交易结论。"""
    import asyncio
    from unittest.mock import AsyncMock

    from src.contracts.domains.account import AccountSnapshot
    from src.contracts.domains.decision import Decision
    from src.contracts.domains.execution import PaperStepResult
    from src.services.execution.jd_sim_runner import JDSimAutoTrader

    now = datetime(2026, 12, 9, 7, 0, 0, tzinfo=UTC)
    pred = ModelPrediction(
        horizon=HoldingPeriod.W1,
        expected_net_return=0.0085,
        net_return_lcb=0.0021,
        win_probability=0.62,
        uncertainty=0.0049,
    )
    dec = Decision(
        decision_id="dec_sim_001",
        decision_at=now,
        action=DecisionAction.HOLD,
        delta_g=0.0,
        target_inventory_g=0.0,
        horizon_primary=HoldingPeriod.W1,
        expected_net_return=0.0085,
        net_return_lcb=0.0021,
        win_probability=0.62,
        expected_cost=0.006,
        uncertainty=0.0049,
        reason_codes=["NO_SIGNIFICANT_EDGE"],
    )
    step_result = PaperStepResult(
        as_of=now,
        product_code="GOLD_ACCUMULATION",
        quote_id="q_sim_001",
        prediction=pred,
        raw_decision=dec,
        approved_decision=dec,
        risk_violations=[],
        snapshot=AccountSnapshot(
            as_of=now,
            cash_available=100000.0,
            cash_frozen=0.0,
            gold_total_g=0.0,
            gold_available_g=0.0,
            gold_frozen_g=0.0,
        ),
        message="当前评估为观望",
    )
    paper_mock = MagicMock()
    paper_mock.step_jd = AsyncMock(return_value=step_result)
    trader = JDSimAutoTrader(
        paper_mock,
        enabled=True,
        interval_seconds=60.0,
        product_code="GOLD_ACCUMULATION",
        trade_grams=2.0,
    )

    asyncio.run(trader.run_once())
    st = trader.status()
    summary = st["last_quant_summary"]
    assert isinstance(summary, dict)
    assert "观望持有" in str(summary["conclusion"])
    assert summary["approved_action"] == "HOLD"
    assert summary["horizon"] == "1w"
    assert summary["expected_net_return"] == 0.0085
    assert summary["net_return_lcb"] == 0.0021
    assert summary["win_probability"] == 0.62
    assert summary["expected_cost"] == 0.006
    assert summary["uncertainty"] == 0.0049
    assert summary["reason_codes"] == ["NO_SIGNIFICANT_EDGE"]


def test_jd_sim_auto_trader_exposes_news_risk_flag_details() -> None:
    """京东模拟盘自动守护摘要应将新闻风控标签解析为标题与摘要明细。"""
    import asyncio
    from unittest.mock import AsyncMock

    from src.contracts.domains.account import AccountSnapshot
    from src.contracts.domains.decision import Decision
    from src.contracts.domains.event import NewsEvent
    from src.contracts.domains.execution import PaperStepResult
    from src.services.execution.jd_sim_runner import JDSimAutoTrader
    from src.services.risk.news_risk import NewsRiskEngine

    now = datetime.now(UTC)
    news_risk = NewsRiskEngine()
    flags = news_risk.ingest_news(
        NewsEvent(
            event_id="jd_news_739673391",
            title="美联储释放鹰派信号，市场下调年内降息预期",
            content="美联储会议纪要显示通胀黏性仍存。",
            summary="通胀黏性导致降息预期降温，短线压制金价。",
            source="jd_news",
            published_at=now,
            event_type="MONETARY",
            severity=0.85,
            confidence=0.9,
        )
    )
    assert flags == ["NEWS_RISK_MONETARY_jd_news_739673391"]

    dec = Decision(
        decision_id="dec_sim_news_001",
        decision_at=now,
        action=DecisionAction.ABSTAIN,
        delta_g=0.0,
        target_inventory_g=0.0,
        horizon_primary=HoldingPeriod.W1,
        reason_codes=["NEWS_RISK_ACTIVE"],
        risk_flags=flags,
    )
    step_result = PaperStepResult(
        as_of=now,
        product_code="GOLD_ACCUMULATION",
        quote_id="q_sim_002",
        prediction=None,
        raw_decision=dec,
        approved_decision=dec,
        risk_violations=[],
        snapshot=AccountSnapshot(
            as_of=now,
            cash_available=100000.0,
            cash_frozen=0.0,
            gold_total_g=0.0,
            gold_available_g=0.0,
            gold_frozen_g=0.0,
        ),
        message="京东模拟盘评估完成，决策动作：ABSTAIN",
    )
    paper_mock = MagicMock()
    paper_mock.step_jd = AsyncMock(return_value=step_result)
    trader = JDSimAutoTrader(
        paper_mock,
        enabled=True,
        interval_seconds=60.0,
        product_code="GOLD_ACCUMULATION",
        trade_grams=2.0,
        news_risk=news_risk,
    )

    asyncio.run(trader.run_once())
    summary = trader.status()["last_quant_summary"]
    assert isinstance(summary, dict)
    assert summary["risk_flags"] == ["NEWS_RISK_MONETARY_jd_news_739673391"]
    details = summary["risk_flag_details"]
    assert isinstance(details, list)
    assert len(details) == 1
    assert details[0]["kind"] == "news"
    assert details[0]["event_type"] == "MONETARY"
    assert details[0]["title"] == "美联储释放鹰派信号，市场下调年内降息预期"
    assert details[0]["summary"] == "通胀黏性导致降息预期降温，短线压制金价。"
