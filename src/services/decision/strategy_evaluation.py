"""多入口共享的策略评估薄服务。

统一回测、决策接口与本地纸面交易的特征提取、有效持有期解析、多模型融合预测、元决策、独立风控与组合敞口门禁。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from src.commons.logging import LogManager
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.decision import Decision
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DecisionAction, HoldingPeriod, RiskState
from src.services.decision.decision_engine import DecisionEngine
from src.services.prediction.feature_engine import FeatureEngine, IncrementalFeatureStream
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class StrategyEvaluationResult:
    """单步统一策略评估输出。"""

    effective_horizons: tuple[HoldingPeriod, ...]
    features_by_horizon: dict[HoldingPeriod, FeatureSet]
    predictions: dict[HoldingPeriod, ModelPrediction]
    primary_prediction: ModelPrediction | None
    raw_decision: Decision
    approved_decision: Decision
    next_risk_state: RiskState
    risk_violations: list[str]


@LogManager.trace_class
class StrategyEvaluationService:
    """收敛特征、多期限预测、元决策与独立风控的共享评估服务。"""

    _DEFAULT_HORIZONS: tuple[HoldingPeriod, ...] = (HoldingPeriod.W1, HoldingPeriod.D1)
    _PREFERRED_HORIZONS: tuple[HoldingPeriod, ...] = (
        HoldingPeriod.W1,
        HoldingPeriod.D1,
        HoldingPeriod.D3,
        HoldingPeriod.W2,
        HoldingPeriod.M1,
    )

    def __init__(
        self,
        *,
        feature_engine: FeatureEngine,
        predictor: ModelPredictor,
        decision_engine: DecisionEngine,
        risk_engine: RiskEngine,
        portfolio_max_gold_exposure_pct: float = 0.60,
    ) -> None:
        self._features = feature_engine
        self._predictor = predictor
        self._decision = decision_engine
        self._risk = risk_engine
        self._portfolio_max_gold_exposure_pct = portfolio_max_gold_exposure_pct

    def _resolve_feature_horizons(
        self,
        predictor: ModelPredictor,
    ) -> tuple[HoldingPeriod, ...]:
        """解析实际已训练的独立持有期列表，避免期限回退映射被重复计作独立预测。"""
        info = predictor.get_model_info()
        if not isinstance(info, dict):
            return self._DEFAULT_HORIZONS
        raw_horizons = info.get("horizons")
        if not isinstance(raw_horizons, list | dict):
            return self._DEFAULT_HORIZONS
        raw_mapped = info.get("mapped_horizons")
        mapped_keys = set(raw_mapped.keys()) if isinstance(raw_mapped, dict) else set()

        trained: list[HoldingPeriod] = []
        for item in raw_horizons:
            item_str = item.value if isinstance(item, HoldingPeriod) else str(item)
            if item_str in mapped_keys:
                continue
            try:
                hp = item if isinstance(item, HoldingPeriod) else HoldingPeriod(item_str)
            except ValueError:
                continue
            if hp not in trained:
                trained.append(hp)
        if not trained:
            return self._DEFAULT_HORIZONS
        preferred = [hp for hp in self._PREFERRED_HORIZONS if hp in trained]
        return tuple(preferred) if preferred else tuple(trained)

    def resolve_effective_horizons(self, predictor: ModelPredictor | None = None) -> tuple[HoldingPeriod, ...]:
        """返回给定预测器实际具备独立产物的有效持有期列表。"""
        return self._resolve_feature_horizons(predictor or self._predictor)

    def extract_features_for_horizons(
        self,
        *,
        quote: QuoteRaw,
        history: Sequence[QuoteRaw] | None = None,
        feature_stream: IncrementalFeatureStream | None = None,
        as_of: datetime,
        basis_ref_cny: float | None = None,
        horizons: Sequence[HoldingPeriod] | None = None,
        skip_timesfm: bool = False,
    ) -> dict[HoldingPeriod, FeatureSet]:
        """按有效持有期提取对齐的特征集合（优先复用增量流）。"""
        target_horizons = tuple(horizons) if horizons else self._resolve_feature_horizons(self._predictor)
        if feature_stream is not None:
            return feature_stream.push_and_extract(
                quote,
                as_of=as_of,
                horizons=target_horizons,
                intl_ref_cny=basis_ref_cny,
            )
        seq = list(history) if history is not None else [quote]
        return {
            hp: self._features.extract_features(
                seq,
                intl_ref_cny=basis_ref_cny,
                as_of=as_of,
                horizon=hp,
                skip_timesfm=skip_timesfm,
            )
            for hp in target_horizons
        }

    def evaluate_from_features(
        self,
        *,
        quote: QuoteRaw,
        features_by_horizon: dict[HoldingPeriod, FeatureSet],
        account: AccountSnapshot,
        target_buy_grams: float,
        as_of: datetime,
        last_signal_at: datetime | None = None,
        risk_state: RiskState = RiskState.NORMAL,
        daily_pnl: float | None = None,
        weekly_pnl: float | None = None,
        predictor: ModelPredictor | None = None,
        decision_engine: DecisionEngine | None = None,
        risk_engine: RiskEngine | None = None,
        apply_portfolio_exposure_gate: bool = True,
        other_instruments_exposure_cny: float = 0.0,
        allow_research_quote: bool = False,
        rolling_drawdown_pct: float | None = None,
        drawdown_locked: bool = False,
    ) -> StrategyEvaluationResult:
        """在已提取特征上执行统一预测、元决策、独立风控与组合敞口门禁。"""
        eff_predictor = predictor or self._predictor
        eff_decision = decision_engine or self._decision
        eff_risk = risk_engine or self._risk

        predictions: dict[HoldingPeriod, ModelPrediction] = {
            hp: eff_predictor.predict(feats, horizon=hp) for hp, feats in features_by_horizon.items()
        }

        raw_dec = eff_decision.evaluate_decision(
            quote=quote,
            predictions=predictions,
            account=account,
            target_buy_grams=target_buy_grams,
            as_of=as_of,
            last_signal_at=last_signal_at,
            allow_research_quote=allow_research_quote,
            rolling_drawdown_pct=rolling_drawdown_pct,
            drawdown_locked=drawdown_locked,
        )
        approved_dec, next_risk_state, violations = eff_risk.check_decision(
            decision=raw_dec,
            account=account,
            current_ask_price=quote.ask_price,
            current_bid_price=quote.bid_price,
            risk_state=risk_state,
            daily_pnl=daily_pnl,
            weekly_pnl=weekly_pnl,
        )

        if apply_portfolio_exposure_gate and approved_dec.action == DecisionAction.BUY:
            current_gold_val = account.gold_total_g * quote.bid_price
            total_equity = account.cash_available + account.cash_frozen + current_gold_val
            proposed_delta_cny = abs(approved_dec.delta_g) * quote.ask_price
            exposures: dict[str, float] = {quote.product_code: current_gold_val}
            if other_instruments_exposure_cny > 0.0:
                exposures["__OTHER_GOLD__"] = other_instruments_exposure_cny
            ok_exp, _ratio, exp_violation = eff_risk.check_portfolio_exposure(
                instrument_exposures_cny=exposures,
                proposed_delta_cny=proposed_delta_cny,
                total_equity_cny=total_equity,
                max_gold_exposure_pct=self._portfolio_max_gold_exposure_pct,
            )
            if not ok_exp and exp_violation is not None:
                violations.append(exp_violation)
                approved_dec = approved_dec.model_copy(
                    update={
                        "action": DecisionAction.ABSTAIN,
                        "delta_g": 0.0,
                        "target_inventory_g": account.gold_total_g,
                        "risk_flags": [*approved_dec.risk_flags, exp_violation],
                        "reason_codes": [*approved_dec.reason_codes, "VETOED_BY_PORTFOLIO_EXPOSURE_GATE"],
                    }
                )

        primary_pred = predictions.get(approved_dec.horizon_primary)
        if primary_pred is None and predictions:
            primary_pred = next(iter(predictions.values()))

        return StrategyEvaluationResult(
            effective_horizons=tuple(features_by_horizon.keys()),
            features_by_horizon=features_by_horizon,
            predictions=predictions,
            primary_prediction=primary_pred,
            raw_decision=raw_dec,
            approved_decision=approved_dec,
            next_risk_state=next_risk_state,
            risk_violations=violations,
        )

    def evaluate_single_quote(
        self,
        *,
        quote: QuoteRaw,
        history: Sequence[QuoteRaw],
        account: AccountSnapshot,
        target_buy_grams: float,
        as_of: datetime,
        basis_ref_cny: float | None = None,
        last_signal_at: datetime | None = None,
        risk_state: RiskState = RiskState.NORMAL,
        daily_pnl: float | None = None,
        weekly_pnl: float | None = None,
        apply_portfolio_exposure_gate: bool = True,
        allow_research_quote: bool = False,
    ) -> StrategyEvaluationResult:
        """在单步决策或本地模拟场景下完成特征提取至风控放行的全流程评估。"""
        features_by_horizon = self.extract_features_for_horizons(
            quote=quote,
            history=history,
            as_of=as_of,
            basis_ref_cny=basis_ref_cny,
        )
        return self.evaluate_from_features(
            quote=quote,
            features_by_horizon=features_by_horizon,
            account=account,
            target_buy_grams=target_buy_grams,
            as_of=as_of,
            last_signal_at=last_signal_at,
            risk_state=risk_state,
            daily_pnl=daily_pnl,
            weekly_pnl=weekly_pnl,
            apply_portfolio_exposure_gate=apply_portfolio_exposure_gate,
            allow_research_quote=allow_research_quote,
        )
