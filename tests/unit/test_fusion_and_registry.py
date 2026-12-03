"""融合模型训练、Feature Group Dropout 降级、Kronos 路径统计与 SQLite 注册热切换测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.agents.fusion import FusionModelAgent
from src.agents.kronos import KronosAgent
from src.contracts.domains.feature import NetReturnModelProtocol
from src.contracts.domains.kronos import KronosPredictedBar
from src.contracts.enums.trading import HoldingPeriod, ModelStage
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService


def _make_fusion_dataset(seed: int = 42, n: int = 60) -> tuple[list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    names = ["timesfm_ret", "timesfm_iqr", "kronos_ret", "kronos_mfe", "bank_basis", "spread_pct"]
    x = rng.normal(0.0, 0.01, size=(n, len(names)))
    y = 0.6 * x[:, 0] + 0.4 * x[:, 2] - 0.2 * x[:, 4] + rng.normal(0.0, 0.001, size=n)
    return names, x, y


def test_kronos_path_stats_conservative_double_barrier() -> None:
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    bar_tp_first = KronosPredictedBar(
        bar_time=t0 + timedelta(hours=1),
        open_price=100.0,
        high_price=101.0,
        low_price=99.9,
        close_price=100.8,
        volume=10.0,
    )
    # 同一根 K 线同时触及 +1% 和 -1%，保守规则视作先触及止损
    bar_both = KronosPredictedBar(
        bar_time=t0 + timedelta(hours=1),
        open_price=100.0,
        high_price=101.2,
        low_price=98.8,
        close_price=100.2,
        volume=10.0,
    )
    stats = KronosAgent.compute_path_stats_from_bars(
        100.0,
        [[bar_tp_first], [bar_both]],
        tp_pct=0.005,
        sl_pct=0.005,
    )
    assert stats.sample_count == 2
    assert stats.up_barrier_prob == 0.5
    assert stats.mfe > 0.01
    assert stats.mae < -0.005


def test_fusion_train_dropout_degradation_and_registry_hotswap(tmp_path: Path) -> None:
    db_path = tmp_path / "quant.sqlite3"
    factor_store = FactorStoreRepository(db_path)
    registry_repo = ModelRegistryRepository(db_path)
    trainer = FusionTrainingService(
        factor_store=factor_store,
        registry=registry_repo,
        models_root=tmp_path / "models",
    )

    hmm_obs = np.random.default_rng(1).normal(0.0, 0.01, size=(40, 2)).tolist()
    _, hmm_entry = trainer.train_and_register_hmm(instrument_id="CZBANK_GOLD", observations=hmm_obs, n_states=3)

    names, x, y = _make_fusion_dataset(seed=7)
    _, v1 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        parent_model_ids=[hmm_entry.model_id],
        group_dropout_rate=0.2,
        num_boost_round=30,
        experiment_code="E06",
    )
    _, v2 = trainer.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        parent_model_ids=[hmm_entry.model_id],
        group_dropout_rate=0.2,
        num_boost_round=35,
        experiment_code="E06",
    )

    # 验证单底座置空（TimesFM 缺失）天然降级且输出显式降级标签
    loaded_v1 = FusionModelAgent(v1.artifact_dir, verify_checksum=True)
    degraded_pred = loaded_v1.predict_from_factors(
        {
            "timesfm_ret": None,
            "timesfm_iqr": None,
            "kronos_ret": 0.005,
            "kronos_mfe": 0.01,
            "bank_basis": 0.001,
            "spread_pct": 0.002,
        },
        HoldingPeriod.D1,
    )
    assert "DEGRADED_TIMESFM" in degraded_pred.feature_importance
    assert 0.0 <= degraded_pred.win_probability <= 1.0

    # 验证热切换 promote v1 -> promote v2 -> rollback 恢复 v1
    active_models: list[NetReturnModelProtocol] = []
    service = ModelRegistryService(registry_repo, on_swap_predictor=active_models.append)
    res1 = service.promote(v1.model_id)
    assert res1["stage"] == ModelStage.CHAMPION.value
    assert len(active_models) == 1

    res2 = service.promote(v2.model_id)
    assert res2["stage"] == ModelStage.CHAMPION.value
    assert registry_repo.get(v1.model_id).stage == ModelStage.ROLLBACK  # type: ignore[union-attr]

    rb = service.rollback("fusion_lgb", "CZBANK_GOLD")
    assert rb["model_id"] == v1.model_id
    assert rb["stage"] == ModelStage.CHAMPION.value
    assert len(active_models) == 3

    # 篡改权重校验和必须被加载器拒绝
    manifest_file = Path(v2.artifact_dir) / FusionModelAgent.MANIFEST_NAME
    manifest_file.write_text(manifest_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="完整性校验失败"):
        service.promote(v2.model_id)
