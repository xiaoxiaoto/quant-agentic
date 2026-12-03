"""多窗口动态融合分析服务。

在日到周的主周期候选集中评估各持有窗口的期望净收益与置信下界。
在考虑交易摩擦与延迟成本的前提下，动态选择最优持有期或融合决策共识。
"""

from src.commons.logging import LogManager
from src.contracts.domains.feature import ModelPrediction
from src.contracts.enums.trading import HoldingPeriod

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class MultiWindowFusion:
    """多时间窗口动态评估与融合决策引擎。"""

    def __init__(
        self,
        is_enabled: bool = False,
        default_primary: HoldingPeriod = HoldingPeriod.W1,
        allowed_horizons: list[HoldingPeriod] | None = None,
    ) -> None:
        self._enabled: bool = is_enabled
        self._default_primary: HoldingPeriod = default_primary
        self._allowed_horizons: list[HoldingPeriod] = (
            allowed_horizons
            if allowed_horizons is not None
            else [
                HoldingPeriod.D1,
                HoldingPeriod.D3,
                HoldingPeriod.W1,
                HoldingPeriod.W2,
                HoldingPeriod.M1,
            ]
        )

    def is_enabled(self) -> bool:
        """检查动态多窗口融合是否处于激活状态。"""
        return self._enabled

    def select_primary_horizon(
        self,
        predictions: dict[HoldingPeriod, ModelPrediction],
    ) -> tuple[HoldingPeriod, ModelPrediction]:
        """从各持有周期的预测输出中选择置信下界最优的主评估窗口。

        未启用时直接返回默认固定主窗口（如 1w）。
        """
        valid_candidates = {h: p for h, p in predictions.items() if h in self._allowed_horizons}
        if not valid_candidates:
            raise ValueError("没有允许持有周期的有效预测")

        if not self._enabled:
            if self._default_primary in valid_candidates:
                return self._default_primary, valid_candidates[self._default_primary]
            first_key = next(iter(valid_candidates))
            return first_key, valid_candidates[first_key]

        # 选择置信下界 (net_return_lcb) 最高的窗口
        best_horizon = max(
            valid_candidates.keys(),
            key=lambda h: valid_candidates[h].net_return_lcb,
        )
        return best_horizon, valid_candidates[best_horizon]

    def compute_fused_score(
        self,
        predictions: dict[HoldingPeriod, ModelPrediction],
    ) -> float:
        """计算跨周期的多窗口加权融合打分（仅纳入允许周期）。"""
        if not predictions:
            return 0.0

        weights: dict[HoldingPeriod, float] = {
            HoldingPeriod.D1: 0.15,
            HoldingPeriod.D3: 0.25,
            HoldingPeriod.W1: 0.35,
            HoldingPeriod.W2: 0.15,
            HoldingPeriod.M1: 0.10,
        }

        total_weight = 0.0
        weighted_lcb_sum = 0.0

        for h, pred in predictions.items():
            if h not in self._allowed_horizons:
                continue
            w = weights.get(h, 0.0)
            weighted_lcb_sum += pred.net_return_lcb * w
            total_weight += w

        if total_weight > 0:
            return round(weighted_lcb_sum / total_weight, 6)
        return 0.0

    def arbitrate_candidates(
        self,
        predictions: dict[HoldingPeriod, ModelPrediction],
        *,
        lambda_downside: float = 0.5,
        lambda_uncertainty: float = 0.5,
        incremental_switch_cost: float = 0.0,
    ) -> tuple[HoldingPeriod, ModelPrediction, float]:
        """按风险调整后机会价值 S = E[r] - λ1*downside - λ2*uncertainty - cost 仲裁最优周期。"""
        valid_candidates = {h: p for h, p in predictions.items() if h in self._allowed_horizons}
        if not valid_candidates:
            raise ValueError("没有允许持有周期的有效预测")

        def _score(pred: ModelPrediction) -> float:
            downside = max(0.0, pred.expected_net_return - pred.net_return_lcb)
            return (
                pred.expected_net_return
                - lambda_downside * downside
                - lambda_uncertainty * pred.uncertainty
                - max(0.0, incremental_switch_cost)
            )

        best_horizon = max(valid_candidates.keys(), key=lambda h: _score(valid_candidates[h]))
        best_pred = valid_candidates[best_horizon]
        return best_horizon, best_pred, round(_score(best_pred), 6)
