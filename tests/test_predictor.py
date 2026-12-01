"""核心模型预测器单元测试。"""

from datetime import UTC, datetime

import pytest

from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.enums.trading import HoldingPeriod
from src.services.prediction.predictor import HorizonMappedModel, ModelPredictor


def test_predictor_confidence_bound() -> None:
    predictor = ModelPredictor(confidence_level=0.90, base_uncertainty=0.005)
    now_dt = datetime.now(UTC)

    # 强上涨特征输入
    feat_bull = FeatureSet(
        quote_id="q_bull",
        as_of=now_dt,
        return_1d=0.015,
        return_3d=0.025,
        return_1w=0.035,
        realized_volatility=0.12,
        spread=0.5,
        spread_pct=0.0008,
        timesfm_forecast_return=0.02,
    )

    pred = predictor.predict(feat_bull, horizon=HoldingPeriod.W1)
    assert pred.expected_net_return > 0.0
    # 核心约束：LCB 必须严格等于 expected_net_return - z * uncertainty
    expected_lcb = pred.expected_net_return - 1.282 * pred.uncertainty
    assert abs(pred.net_return_lcb - expected_lcb) < 1e-5
    assert pred.win_probability > 0.5


def test_predictor_risk_widens_uncertainty() -> None:
    predictor = ModelPredictor(base_uncertainty=0.005)
    now_dt = datetime.now(UTC)

    feat_normal = FeatureSet(
        quote_id="q1",
        as_of=now_dt,
        return_1w=0.02,
        event_risk_flag_count=0,
    )
    feat_high_risk = FeatureSet(
        quote_id="q2",
        as_of=now_dt,
        return_1w=0.02,
        event_risk_flag_count=2,  # 存在高危事件标志
    )

    pred_norm = predictor.predict(feat_normal)
    pred_risk = predictor.predict(feat_high_risk)

    assert pred_risk.uncertainty > pred_norm.uncertainty
    # 高不确定性压低了置信下界
    assert pred_risk.net_return_lcb < pred_norm.net_return_lcb


def test_zero_momentum_includes_both_transaction_fees_and_spread() -> None:
    import pytest

    from src.contracts.domains.product import FeeRule
    from src.services.decision.cost_calculator import CostCalculator

    fee = FeeRule(buy_fee_rate=0.001, sell_fee_rate=0.004)
    feat = FeatureSet(quote_id="flat", as_of=datetime.now(UTC), spread_pct=0.01)
    prediction = ModelPredictor(fee_rule=fee).predict(feat)
    expected = CostCalculator(fee).net_return(1.005, 0.995)
    assert prediction.expected_net_return == pytest.approx(expected, abs=1e-6)


def test_confidence_level_controls_normal_quantile() -> None:
    from statistics import NormalDist

    from src.contracts.domains.feature import FeatureSet

    features = FeatureSet(quote_id="confidence", as_of=datetime.now(UTC))
    for confidence in (0.8, 0.99):
        prediction = ModelPredictor(confidence_level=confidence, base_uncertainty=0.01).predict(features)
        assert prediction.net_return_lcb == pytest.approx(
            prediction.expected_net_return - NormalDist().inv_cdf(confidence) * 0.01,
            abs=1e-6,
        )


def test_horizon_mapped_model_ignores_unknown_horizon_keys() -> None:
    class _StubModel:
        def __init__(self, horizons: list[str] | dict[str, object]) -> None:
            self._horizons = horizons

        def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
            del features
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.01,
                net_return_lcb=0.005,
                win_probability=0.6,
                uncertainty=0.004,
            )

        def get_model_info(self) -> dict[str, object]:
            return {"horizons": self._horizons}

    # 混合合法与非法持有期键名时，应忽略非法键并按合法持有期完成映射包装
    mixed_model = _StubModel(["unknown_horizon", HoldingPeriod.D1.value, "deprecated_2d"])
    wrapped = HorizonMappedModel.wrap_if_needed(mixed_model)
    assert isinstance(wrapped, HorizonMappedModel)
    assert wrapped.get_model_info()["mapped_horizons"] == {HoldingPeriod.W1.value: HoldingPeriod.D1.value}

    # 全部为非法持有期键名时，应安全回退返回原模型而非抛出 ValueError
    invalid_only_model = _StubModel({"bad_1": {}, "bad_2": {}})
    unwrapped = HorizonMappedModel.wrap_if_needed(invalid_only_model)
    assert unwrapped is invalid_only_model
