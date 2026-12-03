"""Stage 5 影子盘旁路对照、gold_unified 晋升/重启恢复/回滚演练与离在线一致性测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.agents.gold_unified import GoldUnifiedAgent
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.gold_unified import (
    DataCoverageMatrix,
    IndependentLabelRecord,
    SeriesCoverageItem,
    UnifiedFeatureSnapshot,
)
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.enums.trading import HoldingPeriod, ModelStage
from src.repositories.model_registry import ModelRegistryRepository
from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer, GoldUnifiedTrainRequest
from src.services.prediction.model_registry_service import ModelRegistryService
from src.services.prediction.predictor import ModelPredictor


class _BrokenChallenger:
    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        _ = (features, horizon)
        raise RuntimeError("模拟影子盘候选模型异常")

    def get_model_info(self) -> dict[str, object]:
        return {"version_id": "broken_v0"}


def _train_bundle(tmp_path: Path, *, seed: int) -> tuple[str, Path, str]:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    features: list[UnifiedFeatureSnapshot] = []
    labels: list[IndependentLabelRecord] = []
    for i in range(50):
        dec = base + timedelta(days=i)
        sig = 0.008 if i % 2 == 0 else -0.006
        features.append(
            UnifiedFeatureSnapshot(
                snapshot_key=f"XAUUSD|{dec.isoformat()}|v1",
                instrument_id="XAUUSD",
                decision_at=dec,
                feature_version="gold_feat_v1",
                available_at=dec,
                features={"target_ret_1": sig, "target_ret_5": sig * 0.5, "target_vol_20": 0.006},
                missing_mask={"target": False, "bilateral_ask": False},
            )
        )
        labels.append(
            IndependentLabelRecord(
                instrument_id="XAUUSD",
                decision_at=dec,
                horizon=HoldingPeriod.D1,
                label_version="gold_label_v1",
                net_return=sig,
                downside_risk=-0.01,
                label_mature_at=dec + timedelta(days=1),
                valid=True,
            )
        )
    coverage = DataCoverageMatrix(
        snapshot_id=f"snap_{seed}",
        created_at=base + timedelta(days=60),
        as_of_cutoff=base + timedelta(days=60),
        items=[
            SeriesCoverageItem(
                instrument_id="XAUUSD",
                product_code="WG-XAUUSD",
                interval="day",
                source="dukascopy_bid",
                raw_count=50,
                clean_count=50,
                included=True,
                sampling_weight=1.0,
                stride=1,
            )
        ],
    )
    req = GoldUnifiedTrainRequest(
        snapshot_id=f"snap_{seed}",
        horizons=[HoldingPeriod.D1],
        num_boost_round=15,
        min_cal_samples=5,
        seed=seed,
    )
    manifest, version_dir = GoldUnifiedJointTrainer.train_and_publish(
        request=req,
        features=features,
        labels=labels,
        coverage=coverage,
        version_root_dir=tmp_path / "versions",
    )
    return manifest.version_id, version_dir, manifest.fusion_head_sha256


def test_stage5_shadow_challenger_promote_restart_and_rollback_drill(tmp_path: Path) -> None:
    """验证 Shadow Challenger 并行隔离、晋升核对、重启恢复与完整版本回滚演练。"""
    v1_id, v1_dir, v1_sha = _train_bundle(tmp_path, seed=11)
    v2_id, v2_dir, v2_sha = _train_bundle(tmp_path, seed=22)

    repo = ModelRegistryRepository(tmp_path / "registry.sqlite3")
    now = datetime.now(UTC)
    for mid, mdir, sha in ((v1_id, v1_dir, v1_sha), (v2_id, v2_dir, v2_sha)):
        repo.register(
            ModelRegistryEntry(
                model_id=mid,
                family="gold_unified",
                instrument_id="ALL",
                artifact_dir=str(mdir),
                checksum_sha256=sha,
                stage=ModelStage.CANDIDATE,
                created_at=now,
                updated_at=now,
            )
        )

    predictor = ModelPredictor()
    registry_svc = ModelRegistryService(repo, on_swap_gold_unified=predictor.swap_model)

    # 1. 晋升 v1 并核对目标版本 == 实际生效版本
    registry_svc.promote(v1_id)
    verify_v1 = registry_svc.verify_active_version(family="gold_unified", instrument_id="ALL")
    assert verify_v1["matched"] is True
    assert verify_v1["active_model_id"] == v1_id

    # 2. 挂载 v2 为 Shadow Challenger 并行记录，且离在线输出在容差内一致
    v1_offline = GoldUnifiedAgent(v1_dir, verify_checksum=True)
    v2_challenger = GoldUnifiedAgent(v2_dir, verify_checksum=True)
    predictor.set_shadow_challenger(v2_challenger)

    feat_set = FeatureSet(
        quote_id="q_shadow",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        return_1d=0.008,
        return_3d=0.004,
        realized_volatility=0.006,
        spread_pct=0.001,
    )
    runtime_pred = predictor.predict(feat_set, HoldingPeriod.D1)
    offline_pred = v1_offline.predict(feat_set, HoldingPeriod.D1)
    assert abs(runtime_pred.expected_net_return - offline_pred.expected_net_return) < 1e-6

    records = predictor.get_shadow_records()
    assert len(records) == 1
    assert records[0]["primary_model_version"] == v1_id
    assert records[0]["challenger_model_version"] == v2_id

    # 3. 异常 Challenger 绝不阻塞或破坏主路径推理
    predictor.set_shadow_challenger(_BrokenChallenger())
    safe_pred = predictor.predict(feat_set, HoldingPeriod.D1)
    assert safe_pred.expected_net_return == runtime_pred.expected_net_return

    # 4. 晋升 v2，并模拟进程重启从 SQLite 持久化指针恢复
    registry_svc.promote(v2_id)
    assert registry_svc.verify_active_version(family="gold_unified", instrument_id="ALL")["active_model_id"] == v2_id

    restarted_predictor = ModelPredictor()

    def _primary_serving() -> tuple[str | None, str | None]:
        info = restarted_predictor.get_model_info()
        if not info:
            return None, None
        return "gold_unified", str(info.get("version_id"))

    restarted_svc = ModelRegistryService(
        repo,
        on_swap_gold_unified=restarted_predictor.swap_model,
        get_primary_serving=_primary_serving,  # type: ignore[arg-type]
    )
    restored = restarted_svc.load_champion_gold_unified("ALL")
    assert restored is not None
    assert restored[0].model_id == v2_id
    # 仅加载校验尚未挂载前不报告已激活
    assert restarted_svc.verify_active_version(family="gold_unified", instrument_id="ALL")["matched"] is False
    restarted_predictor.swap_model(restored[1])
    assert restarted_svc.verify_active_version(family="gold_unified", instrument_id="ALL")["matched"] is True

    # 5. 回滚演练：恢复完整 v1 版本并核对指针一致
    rollback_res = restarted_svc.rollback(family="gold_unified", instrument_id="ALL")
    assert rollback_res["model_id"] == v1_id
    verify_rb = restarted_svc.verify_active_version(family="gold_unified", instrument_id="ALL")
    assert verify_rb["matched"] is True
    assert verify_rb["active_model_id"] == v1_id
