"""验证 TimesFM、Qlib、LightGBM 与 Kronos 四个模型的训练超参数契约与透传。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from src.agents.lightgbm import LightGBMAgent, TrainingSample
from src.contracts.domains.feature import FeatureSet
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.schemas.kronos import KronosBacktestRequest, KronosTrainRequest
from src.contracts.schemas.model import (
    LightGBMHyperparams,
    LightGBMTrainRequest,
    LightGBMValidateRequest,
    TrainingPipelineRequest,
)
from src.contracts.schemas.qlib import QlibBacktestRequest, QlibTrainRequest
from src.contracts.schemas.timesfm_multifactor import TimesFMTrainRequest
from src.services.qlib.trainer import QlibTrainer
from src.services.timesfm.trainer import TimesFMTrainer


def _make_lgb_samples(count: int = 120) -> list[TrainingSample]:
    """构造满足时间递增与盈亏分布要求的 LightGBM 最小训练样本。"""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    samples: list[TrainingSample] = []
    for idx in range(count):
        as_of = base + timedelta(hours=idx * 2)
        net_ret = 0.005 if idx % 2 == 0 else -0.004
        features = FeatureSet(
            quote_id=f"q_{idx}",
            as_of=as_of,
            return_1d=0.001 * (1 if idx % 2 == 0 else -1),
            return_3d=0.002 * (1 if idx % 3 == 0 else -1),
            return_1w=0.003 * (1 if idx % 4 == 0 else -1),
            realized_volatility=0.01 + (idx % 5) * 0.001,
            spread_pct=0.002,
            bank_basis=0.0005,
        )
        samples.append(
            TrainingSample(
                features=features,
                horizon=HoldingPeriod.H1,
                net_return=net_ret,
                label_end_at=as_of + timedelta(hours=1),
            )
        )
    return samples


def test_training_request_schemas_accept_and_validate_hyperparams() -> None:
    """四个模型的训练请求契约应支持全部必要超参数并拦截非法边界值。"""
    tfm = TimesFMTrainRequest(
        num_boost_round=120,
        lgb_learning_rate=0.03,
        lgb_max_depth=6,
        lgb_num_leaves=15,
        lgb_min_data_in_leaf=10,
        lgb_reg_alpha=0.2,
        lgb_reg_lambda=1.5,
        lgb_feature_fraction=0.8,
        lgb_bagging_fraction=0.9,
        ridge_alpha=2.5,
        confidence_level=0.95,
        max_samples=500,
        finetune_weight_decay=0.02,
    )
    assert tfm.lgb_learning_rate == 0.03
    assert tfm.lgb_feature_fraction == 0.8
    assert tfm.lgb_bagging_fraction == 0.9
    assert tfm.ridge_alpha == 2.5
    assert tfm.finetune_weight_decay == 0.02

    qlib_train = QlibTrainRequest(
        lgb_learning_rate=0.02,
        lgb_min_data_in_leaf=12,
        lgb_feature_fraction=0.7,
        lgb_bagging_fraction=0.85,
        ridge_alpha=3.0,
    )
    assert qlib_train.lgb_feature_fraction == 0.7
    assert qlib_train.ridge_alpha == 3.0

    qlib_bt = QlibBacktestRequest(
        lgb_learning_rate=0.04,
        lgb_min_data_in_leaf=8,
        lgb_feature_fraction=0.9,
        lgb_bagging_fraction=0.9,
        ridge_alpha=0.5,
    )
    assert qlib_bt.lgb_bagging_fraction == 0.9

    for cls in (TrainingPipelineRequest, LightGBMValidateRequest, LightGBMTrainRequest):
        req = cls(
            learning_rate=0.03,
            max_depth=5,
            num_leaves=15,
            min_data_in_leaf=8,
            reg_alpha=0.1,
            reg_lambda=0.5,
            feature_fraction=0.8,
            bagging_fraction=0.85,
        )
        assert req.learning_rate == 0.03
        assert req.feature_fraction == 0.8

    kronos = KronosTrainRequest(
        confidence_level=0.92,
        sample_count=12,
        seed=99,
        max_samples=200,
        finetune_epochs=3,
        finetune_lr=5e-5,
        finetune_batch_size=8,
        finetune_weight_decay=0.05,
        finetune_grad_clip=5.0,
    )
    assert kronos.finetune_batch_size == 8
    assert kronos.finetune_weight_decay == 0.05
    assert kronos.finetune_grad_clip == 5.0

    with pytest.raises(ValidationError):
        TimesFMTrainRequest(lgb_learning_rate=0.0)
    with pytest.raises(ValidationError):
        TimesFMTrainRequest(lgb_feature_fraction=0.0)
    with pytest.raises(ValidationError):
        TimesFMTrainRequest(lgb_bagging_fraction=1.2)
    with pytest.raises(ValidationError):
        QlibTrainRequest(ridge_alpha=0.0)
    with pytest.raises(ValidationError):
        LightGBMTrainRequest(feature_fraction=1.5)
    with pytest.raises(ValidationError):
        KronosTrainRequest(finetune_grad_clip=0.0)


def test_kronos_thresholds_and_lora_target_modules_validation() -> None:
    """Kronos 回测阈值顺序与 LoRA 目标模块非空元素均应在契约层校验。"""
    with pytest.raises(ValidationError):
        KronosBacktestRequest(edge_threshold=-0.02, exit_threshold=-0.005)

    equal_req = KronosBacktestRequest(edge_threshold=-0.005, exit_threshold=-0.005)
    assert equal_req.edge_threshold == -0.005
    assert equal_req.exit_threshold == -0.005

    for train_cls in (KronosTrainRequest, TimesFMTrainRequest):
        req = train_cls(lora_target_modules=[" q_proj ", " v_proj "])
        assert req.lora_target_modules == ["q_proj", "v_proj"]

        for invalid_targets in ([], [""], ["   "], ["q_proj", "   "]):
            with pytest.raises(ValidationError):
                train_cls(lora_target_modules=invalid_targets)


def test_lightgbm_agent_train_passes_custom_hyperparams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """LightGBMAgent.train 应将自定义超参数透传至 lightgbm.train。"""
    import lightgbm as lgb

    captured: list[dict[str, Any]] = []
    real_train = lgb.train

    def _spy_train(params: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        captured.append(dict(params))
        return real_train(params, *args, **kwargs)

    monkeypatch.setattr(lgb, "train", _spy_train)
    samples = _make_lgb_samples()
    LightGBMAgent.train(
        samples,
        tmp_path / "lgb_custom",
        hyperparams=LightGBMHyperparams(
            confidence_level=0.85,
            num_boost_round=15,
            learning_rate=0.08,
            max_depth=4,
            num_leaves=11,
            min_data_in_leaf=6,
            reg_alpha=0.2,
            reg_lambda=0.4,
            feature_fraction=0.8,
            bagging_fraction=0.9,
        ),
    )
    assert len(captured) == 2
    for params in captured:
        assert params["learning_rate"] == 0.08
        assert params["max_depth"] == 4
        assert params["num_leaves"] == 11
        assert params["min_data_in_leaf"] == 6
        assert params["lambda_l1"] == 0.2
        assert params["lambda_l2"] == 0.4
        assert params["feature_fraction"] == 0.8
        assert params["bagging_fraction"] == 0.9
        assert params["bagging_freq"] == 1


def test_timesfm_and_qlib_trainers_pass_custom_lgb_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """TimesFMTrainer 与 QlibTrainer 应正确透传 LightGBM 自定义超参数。"""
    import lightgbm as lgb

    captured: list[dict[str, Any]] = []
    real_train = lgb.train

    def _spy_train(params: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        captured.append(dict(params))
        return real_train(params, *args, **kwargs)

    monkeypatch.setattr(lgb, "train", _spy_train)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, 4))
    y = np.where(np.arange(60) % 2 == 0, 0.01, -0.01)

    TimesFMTrainer._train_lgb_pair(
        x,
        y,
        ["f0", "f1", "f2", "f3"],
        12,
        learning_rate=0.07,
        max_depth=3,
        num_leaves=9,
        min_data_in_leaf=4,
        reg_alpha=0.1,
        reg_lambda=0.3,
        feature_fraction=0.8,
        bagging_fraction=0.9,
    )
    assert captured[-1]["learning_rate"] == 0.07
    assert captured[-1]["max_depth"] == 3
    assert captured[-1]["num_leaves"] == 9
    assert captured[-1]["min_data_in_leaf"] == 4
    assert captured[-1]["lambda_l1"] == 0.1
    assert captured[-1]["lambda_l2"] == 0.3
    assert captured[-1]["feature_fraction"] == 0.8
    assert captured[-1]["bagging_fraction"] == 0.9
    assert captured[-1]["bagging_freq"] == 1

    QlibTrainer._train_lgb_pair(
        x,
        y,
        ["f0", "f1", "f2", "f3"],
        12,
        learning_rate=0.06,
        max_depth=5,
        num_leaves=10,
        min_data_in_leaf=7,
        reg_alpha=0.15,
        reg_lambda=0.8,
        feature_fraction=0.75,
        bagging_fraction=0.85,
    )
    assert captured[-1]["learning_rate"] == 0.06
    assert captured[-1]["max_depth"] == 5
    assert captured[-1]["num_leaves"] == 10
    assert captured[-1]["min_data_in_leaf"] == 7
    assert captured[-1]["lambda_l1"] == 0.15
    assert captured[-1]["lambda_l2"] == 0.8
    assert captured[-1]["feature_fraction"] == 0.75
    assert captured[-1]["bagging_fraction"] == 0.85
