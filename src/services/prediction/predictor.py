"""核心模型预测服务。

配置真实模型时使用 LightGBM；未配置时保留明确标识的启发式代理。
严格以扣除交易与退出成本后的期望净收益下界作为交易决策依据。
"""

import math
from collections import deque
from contextlib import suppress
from statistics import NormalDist
from threading import RLock
from typing import ClassVar

from src.commons.logging import LogManager
from src.contracts.domains.feature import FeatureSet, ModelPrediction, NetReturnModelProtocol
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
from src.services.decision.cost_calculator import CostCalculator

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class HorizonMappedModel:
    """将缺失的目标持有期映射至已训练持有期的模型适配器，供多周期回测与决策复用。"""

    _FALLBACK_PRIORITY: ClassVar[tuple[HoldingPeriod, ...]] = (
        HoldingPeriod.W1,
        HoldingPeriod.D1,
        HoldingPeriod.D3,
        HoldingPeriod.W2,
        HoldingPeriod.M1,
        HoldingPeriod.H4,
        HoldingPeriod.H1,
    )

    def __init__(self, model: NetReturnModelProtocol, mapping: dict[HoldingPeriod, HoldingPeriod]) -> None:
        self._model = model
        self._mapping = mapping

    @classmethod
    def wrap_if_needed(
        cls,
        model: NetReturnModelProtocol,
        required: tuple[HoldingPeriod, ...] = (HoldingPeriod.W1, HoldingPeriod.D1),
    ) -> NetReturnModelProtocol:
        """若模型缺少目标持有期，按回退优先级自动包装持有期映射适配器。"""
        raw_horizons = model.get_model_info().get("horizons")
        trained: list[HoldingPeriod] = []
        if isinstance(raw_horizons, list | dict):
            for h in raw_horizons:
                try:
                    trained.append(HoldingPeriod(str(h)))
                except ValueError:
                    continue
        if not trained or all(h in trained for h in required):
            return model
        primary = next((h for h in cls._FALLBACK_PRIORITY if h in trained), trained[0])
        mapping = {h: (h if h in trained else primary) for h in required}
        return cls(model, mapping)

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        """按持有期映射调用底层模型并保留请求方指定的持有期标签。"""
        mapped = self._mapping.get(horizon, horizon)
        result = self._model.predict(features, mapped)
        return result if mapped == horizon else result.model_copy(update={"horizon": horizon})

    def get_model_info(self) -> dict[str, object]:
        """透传底层模型元信息并附带持有期映射说明。"""
        info = dict(self._model.get_model_info())
        mapped = {k.value: v.value for k, v in self._mapping.items() if k != v}
        if mapped:
            info["mapped_horizons"] = mapped
        return info


@LogManager.trace_class
class ModelPredictor:
    """优先使用按持有期训练的模型（LightGBM 或 Qlib），兼容未配置模型的研究原型。"""

    def __init__(
        self,
        confidence_level: float = 0.90,
        base_uncertainty: float = 0.008,
        fee_rule: FeeRule | None = None,
        model: NetReturnModelProtocol | None = None,
    ) -> None:
        self._model = model
        self._shadow_challenger: NetReturnModelProtocol | None = None
        self._shadow_records: deque[dict[str, object]] = deque(maxlen=500)
        self._model_lock = RLock()
        self._cost = CostCalculator(fee_rule)
        self._base_uncertainty = base_uncertainty
        if not 0.5 < confidence_level < 1.0 or not math.isfinite(base_uncertainty) or base_uncertainty <= 0:
            raise ValueError("单侧置信水平须介于0.5与1之间，不确定性须为有限正数")
        self._z_score = NormalDist().inv_cdf(confidence_level)

    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))

    def _record_shadow_comparison(
        self,
        *,
        challenger: NetReturnModelProtocol,
        features: FeatureSet,
        horizon: HoldingPeriod,
        primary: ModelPrediction,
        primary_info: dict[str, object] | None,
    ) -> None:
        """只读并行执行影子盘候选模型并记录对照日志，任何异常均隔离不阻塞主路径。"""
        with suppress(Exception):
            challenger_pred = challenger.predict(features, horizon)
            challenger_info = challenger.get_model_info()
            self._shadow_records.append(
                {
                    "as_of": features.as_of.isoformat(),
                    "horizon": horizon.value,
                    "primary_expected_net_return": primary.expected_net_return,
                    "challenger_expected_net_return": challenger_pred.expected_net_return,
                    "expected_return_diff": round(challenger_pred.expected_net_return - primary.expected_net_return, 6),
                    "primary_model_version": (primary_info or {}).get("version_id")
                    or (primary_info or {}).get("model_version")
                    or "heuristic",
                    "challenger_model_version": challenger_info.get("version_id")
                    or challenger_info.get("model_version")
                    or "unknown",
                }
            )

    def get_model_info(self) -> dict[str, object] | None:
        """返回底层已挂载模型的元信息，启发式代理模式返回空。"""
        with self._model_lock:
            return dict(self._model.get_model_info()) if self._model is not None else None

    def swap_model(self, model: NetReturnModelProtocol | None) -> None:
        """在互斥锁保护下原子替换底层推理模型，支持运行期无重启热切换与回滚。"""
        with self._model_lock:
            self._model = model

    def set_shadow_challenger(self, model: NetReturnModelProtocol | None) -> None:
        """挂载或卸载只读影子盘候选模型，与主模型在同一输入上并行对照。"""
        with self._model_lock:
            self._shadow_challenger = model

    def get_shadow_challenger_info(self) -> dict[str, object] | None:
        """返回当前挂载的影子盘候选模型元信息。"""
        with self._model_lock:
            return dict(self._shadow_challenger.get_model_info()) if self._shadow_challenger is not None else None

    def get_shadow_records(self, *, limit: int = 100) -> list[dict[str, object]]:
        """返回近期主模型与影子盘候选模型的并行推理对照记录。"""
        with self._model_lock:
            return list(self._shadow_records)[-limit:]

    def predict(
        self,
        features: FeatureSet,
        horizon: HoldingPeriod = HoldingPeriod.W1,
    ) -> ModelPrediction:
        """根据输入特征综合估计目标持有周期的净收益期望与置信下界。"""
        with self._model_lock:
            active_model = self._model
            challenger = self._shadow_challenger
        if active_model is not None:
            primary_pred = active_model.predict(features, horizon)
            if challenger is not None:
                self._record_shadow_comparison(
                    challenger=challenger,
                    features=features,
                    horizon=horizon,
                    primary=primary_pred,
                    primary_info=active_model.get_model_info(),
                )
            return primary_pred
        # 1. 提取各特征因子打分
        mom_score = 0.0
        if features.return_1w is not None:
            mom_score += features.return_1w * 0.4
        if features.return_3d is not None:
            mom_score += features.return_3d * 0.3
        if features.return_1d is not None:
            mom_score += features.return_1d * 0.3

        # 时序模型增量特征注入
        timesfm_contrib = 0.0
        if features.timesfm_forecast_return is not None:
            timesfm_contrib = features.timesfm_forecast_return * 0.25

        # 基差均值回归因子（基差过高倾向于下跌回调，基差过低倾向于上涨修复）
        basis_contrib = 0.0
        if features.bank_basis is not None:
            basis_contrib = -features.bank_basis * 0.15

        # 波动率对不确定性与预期下界的影响
        vol_factor = 1.0 + min(features.realized_volatility, 0.5)

        # 粗预测净收益
        raw_net_return = mom_score * 0.6 + timesfm_contrib + basis_contrib

        # 将中间价收益转换为含双边点差与手续费的实际往返收益。
        half_spread = features.spread_pct / 2.0
        raw_net_return = self._cost.net_return(
            entry_ask=1.0 + half_spread,
            exit_bid=(1.0 - half_spread) * (1.0 + raw_net_return),
        )

        # 动态估计不确定性
        uncertainty = self._base_uncertainty * vol_factor
        if features.event_risk_flag_count > 0:
            uncertainty *= 1.5

        # 计算置信区间下界 LCB = E[r] - z * sigma
        lcb = raw_net_return - self._z_score * uncertainty

        # 基于标准化打分的胜率代理，未经样本外校准
        z_win = raw_net_return / uncertainty if uncertainty > 0 else 0.0
        win_prob = self._sigmoid(z_win * 1.5)

        feature_imp = {
            "momentum_trend": 0.45,
            "timesfm": 0.25 if features.timesfm_forecast_return is not None else 0.0,
            "bank_basis": 0.15 if features.bank_basis is not None else 0.0,
            "spread_cost": 0.15,
        }

        return ModelPrediction(
            horizon=horizon,
            expected_net_return=round(raw_net_return, 6),
            net_return_lcb=round(lcb, 6),
            win_probability=round(win_prob, 4),
            uncertainty=round(uncertainty, 6),
            feature_importance=feature_imp,
        )
