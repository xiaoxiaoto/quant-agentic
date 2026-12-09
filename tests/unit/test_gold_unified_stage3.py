"""Stage 3 路径 A 黄金联合模型训练、多标的多期限推理、SHA256 校验与单并发任务测试。"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.agents.gold_unified import GoldUnifiedAgent
from src.contracts.domains.feature import FeatureSet
from src.contracts.domains.gold_unified import (
    DataCoverageMatrix,
    IndependentLabelRecord,
    SeriesCoverageItem,
    UnifiedFeatureSnapshot,
)
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.gold_unified import GoldUnifiedRepository
from src.services.gold_unified.joint_trainer import GoldUnifiedTrainRequest
from src.services.gold_unified.pipeline_service import GoldUnifiedPipelineService


def _build_synthetic_multi_market_data() -> tuple[
    list[UnifiedFeatureSnapshot], list[IndependentLabelRecord], DataCoverageMatrix
]:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    features: list[UnifiedFeatureSnapshot] = []
    labels: list[IndependentLabelRecord] = []
    for inst_idx, inst in enumerate(("XAUUSD", "SGE_AU9999")):
        for i in range(60):
            dec = base + timedelta(days=i)
            sig = 0.008 * (1.0 if (i + inst_idx) % 2 == 0 else -1.0)
            features.append(
                UnifiedFeatureSnapshot(
                    snapshot_key=f"{inst}|{dec.isoformat()}|v1",
                    instrument_id=inst,
                    decision_at=dec,
                    feature_version="gold_feat_v1",
                    available_at=dec,
                    features={
                        "target_ret_1": sig,
                        "target_ret_5": sig * 0.7,
                        "target_ret_20": sig * 0.4,
                        "target_vol_20": 0.005,
                        "aux_xauusd_ret_1": sig * 0.9,
                    },
                    missing_mask={"target": False, "bilateral_ask": inst != "XAUUSD"},
                )
            )
            for h, delta_days in ((HoldingPeriod.H1, 0.1), (HoldingPeriod.D1, 1.0), (HoldingPeriod.W1, 7.0)):
                labels.append(
                    IndependentLabelRecord(
                        instrument_id=inst,
                        decision_at=dec,
                        horizon=h,
                        label_version="gold_label_v1",
                        net_return=round(sig * (1.2 if h == HoldingPeriod.D1 else 0.8), 6),
                        downside_risk=-0.012,
                        label_mature_at=dec + timedelta(days=delta_days),
                        valid=True,
                    )
                )

    coverage = DataCoverageMatrix(
        snapshot_id="snap_stage3",
        created_at=base + timedelta(days=70),
        as_of_cutoff=base + timedelta(days=70),
        items=[
            SeriesCoverageItem(
                instrument_id="XAUUSD",
                product_code="WG-XAUUSD",
                interval="m1",
                source="dukascopy_bid",
                raw_count=10000,
                clean_count=10000,
                included=True,
                sampling_weight=0.35,
                stride=30,
            ),
            SeriesCoverageItem(
                instrument_id="SGE_AU9999",
                product_code="SGE-Au99.99",
                interval="day",
                source="sge_daily",
                raw_count=2000,
                clean_count=2000,
                included=True,
                sampling_weight=0.65,
                stride=1,
            ),
        ],
    )
    return features, labels, coverage


def test_stage3_joint_train_publish_infer_checksum_and_single_concurrency(tmp_path: Path) -> None:
    """验证一份 gold_unified 版本可推理多标的多期限、绑定独立 LoRA、拦截篡改与限制单并发任务。"""
    features, labels, coverage = _build_synthetic_multi_market_data()

    # 生成独立 LoRA 适配器目录用于版本绑定校验
    lora_dir = tmp_path / "lora_src"
    lora_dir.mkdir(parents=True, exist_ok=True)
    weights_bytes = b"mock-lora-weights-payload"
    (lora_dir / "lora_adapter.safetensors").write_bytes(weights_bytes)
    weights_sha = hashlib.sha256(weights_bytes).hexdigest()
    (lora_dir / "lora_config.json").write_text(
        json.dumps(
            {
                "format": "quant_agentic_lora_v1",
                "rank": 4,
                "alpha": 8.0,
                "base_checkpoint_sha256": "backbone_sha_123",
                "weights_file": "lora_adapter.safetensors",
                "weights_sha256": weights_sha,
            }
        ),
        encoding="utf-8",
    )

    repo = GoldUnifiedRepository(tmp_path / "stage3.sqlite3")
    pipeline = GoldUnifiedPipelineService(repo, version_root_dir=tmp_path / "versions")
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_stage3",
        backbone_family="timesfm",
        backbone_checkpoint_sha256="backbone_sha_123",
        num_boost_round=15,
        min_cal_samples=5,
    )
    job = pipeline.submit_training_job(req)
    assert job.status == "queued"

    finished_job, manifest, version_dir = pipeline.run_training_job(
        job.job_id,
        request=req,
        features=features,
        labels=labels,
        coverage=coverage,
        lora_adapter_src_dir=lora_dir,
    )
    assert finished_job.status == "succeeded"
    assert finished_job.artifact_dir == str(version_dir)
    assert manifest.lora_adapter_sha256 is not None
    assert len(manifest.sampling_manifest) == 2

    # 单版本在样本外留出时刻推理多个标的与多个期限
    agent = GoldUnifiedAgent(version_dir, verify_checksum=True)
    for inst in ("XAUUSD", "SGE_AU9999"):
        snap = next(f for f in reversed(features) if f.instrument_id == inst)
        resp = agent.predict_unified(snap)
        assert resp.model_version == manifest.version_id
        assert len(resp.forecasts) == 3
        for fc in resp.forecasts:
            assert fc.q10_return <= fc.q50_return <= fc.q90_return

    # 兼容 NetReturnModelProtocol
    feat_set = FeatureSet(
        quote_id="q_test",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        return_1d=0.005,
        realized_volatility=0.01,
        spread_pct=0.001,
    )
    pred = agent.predict(feat_set, HoldingPeriod.D1)
    assert -1.0 < pred.expected_net_return < 1.0

    # 单并发锁检查
    repo.update_job(job.job_id, status="running")
    with pytest.raises(RuntimeError, match="单并发限制"):
        pipeline.submit_training_job(req)

    # 篡改融合头应触发 SHA256 失败
    fusion_file = version_dir / manifest.fusion_head_relpath
    fusion_file.write_text(fusion_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 校验失败"):
        GoldUnifiedAgent(version_dir, verify_checksum=True)


def test_stage3_existing_version_dir_conflict_and_atomic_registration_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证正式版本目录冲突保留原目录，以及事务登记失败时回滚任务状态并仅清理本任务未登记目录。"""
    from src.repositories.model_registry import ModelRegistryRepository

    features, labels, coverage = _build_synthetic_multi_market_data()
    db_path = tmp_path / "stage3_atomic.sqlite3"
    repo = GoldUnifiedRepository(db_path)
    reg_repo = ModelRegistryRepository(db_path)
    versions_root = tmp_path / "versions"
    pipeline = GoldUnifiedPipelineService(repo, version_root_dir=versions_root)
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_atomic",
        num_boost_round=10,
        min_cal_samples=5,
    )

    # 1. 若任务派生版本目录已存在，Agent 拒绝覆盖并保留原目录内容
    job_conflict = pipeline.submit_training_job(req)
    existing_dir = versions_root / pipeline.derive_version_id(job_conflict.job_id)
    existing_dir.mkdir(parents=True, exist_ok=True)
    sentinel = existing_dir / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    with pytest.raises(FileExistsError, match="正式版本目录已存在"):
        pipeline.run_training_job(
            job_conflict.job_id,
            request=req,
            features=features,
            labels=labels,
            coverage=coverage,
        )
    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    conflict_state = repo.get_job(job_conflict.job_id)
    assert conflict_state is not None
    assert conflict_state.status == "failed"

    # 2. SQLite 事务内 Candidate 登记失败时，任务不得标为 succeeded，且本任务未登记目录被清理
    job_fail = pipeline.submit_training_job(req)

    def _fail_upsert(*args: object, **kwargs: object) -> None:
        raise RuntimeError("sqlite candidate constraint boom")

    monkeypatch.setattr(ModelRegistryRepository, "upsert_in_session", classmethod(_fail_upsert))
    with pytest.raises(RuntimeError, match="sqlite candidate constraint boom"):
        pipeline.run_training_job(
            job_fail.job_id,
            request=req,
            features=features,
            labels=labels,
            coverage=coverage,
        )
    failed_state = repo.get_job(job_fail.job_id)
    assert failed_state is not None
    assert failed_state.status == "failed"
    assert reg_repo.get(pipeline.derive_version_id(job_fail.job_id)) is None
    assert not (versions_root / pipeline.derive_version_id(job_fail.job_id)).exists()


def test_stage3_claimed_conflict_preserves_dir_and_terminal_ownership_guard(tmp_path: Path) -> None:
    """验证经领取入口遇目录冲突不删除原目录，以及重复执行成功任务和失效所有权不得覆盖终态。"""
    features, labels, coverage = _build_synthetic_multi_market_data()
    db_path = tmp_path / "stage3_ownership.sqlite3"
    repo = GoldUnifiedRepository(db_path)
    versions_root = tmp_path / "versions"
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_owner",
        num_boost_round=10,
        min_cal_samples=5,
    )

    pipeline = GoldUnifiedPipelineService(repo, version_root_dir=versions_root)
    pipeline.set_job_runner(
        lambda job, r: pipeline.run_training_job(
            job.job_id,
            request=r,
            features=features,
            labels=labels,
            coverage=coverage,
            claimed_updated_at=job.updated_at,
        )
    )

    # 1. 经 consume_one_queued_job 领取入口遇到已存在目录冲突时，原目录与哨兵文件必须保留
    job_conflict = pipeline.submit_training_job(req)
    existing_dir = versions_root / pipeline.derive_version_id(job_conflict.job_id)
    existing_dir.mkdir(parents=True, exist_ok=True)
    sentinel = existing_dir / "sentinel.txt"
    sentinel.write_text("must-survive", encoding="utf-8")

    finished_conflict = pipeline.consume_one_queued_job(job_id=job_conflict.job_id)
    assert finished_conflict is not None
    assert finished_conflict.status == "failed"
    assert sentinel.read_text(encoding="utf-8") == "must-survive"

    # 2. 成功任务被重复执行时必须被所有权门禁拒绝且保持 succeeded 终态
    job_ok = pipeline.submit_training_job(req)
    finished_ok = pipeline.consume_one_queued_job(job_id=job_ok.job_id)
    assert finished_ok is not None
    assert finished_ok.status == "succeeded"

    with pytest.raises(RuntimeError, match="已处于终态"):
        pipeline.run_training_job(
            job_ok.job_id,
            request=req,
            features=features,
            labels=labels,
            coverage=coverage,
        )
    still_ok = repo.get_job(job_ok.job_id)
    assert still_ok is not None
    assert still_ok.status == "succeeded"

    # 3. 已被回收的旧执行者尝试写入失败或完成终态时不得覆盖已回收状态
    job_stale = pipeline.submit_training_job(req)
    claimed = repo.claim_next_queued_job(pid=12345, job_id=job_stale.job_id)
    assert claimed is not None
    assert repo.recover_stale_running_jobs(current_pid=None) == 1
    assert (
        repo.fail_training_job(
            job_stale.job_id,
            error="late_worker_error",
            expected_pid=12345,
            expected_updated_at=claimed.updated_at,
        )
        is None
    )
    after_recover = repo.get_job(job_stale.job_id)
    assert after_recover is not None
    assert after_recover.status == "failed"
    assert "自动回收" in (after_recover.error or "")


def test_stage3_same_pid_concurrent_claim_blocked_and_failure_finalize_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证同进程并发运行同一任务仅一方进入训练器，且终态写入遇到暂时性存储故障后可重试收尾。"""
    import threading

    from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer

    features, labels, coverage = _build_synthetic_multi_market_data()
    db_path = tmp_path / "stage3_concurrency.sqlite3"
    repo = GoldUnifiedRepository(db_path)
    pipeline = GoldUnifiedPipelineService(repo, version_root_dir=tmp_path / "versions")
    req = GoldUnifiedTrainRequest(snapshot_id="snap_conc", num_boost_round=10, min_cal_samples=5)

    # 1. 同进程两个线程并发调用 run_training_job，仅允许一个进入训练器
    job = pipeline.submit_training_job(req)
    entered = threading.Event()
    release = threading.Event()
    train_calls = {"count": 0}
    orig_train = GoldUnifiedJointTrainer.train_and_publish

    @classmethod  # type: ignore[misc]
    def _blocked_train(cls: type[GoldUnifiedJointTrainer], **kwargs: object) -> object:
        train_calls["count"] += 1
        entered.set()
        release.wait(timeout=5.0)
        return orig_train(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(GoldUnifiedJointTrainer, "train_and_publish", _blocked_train)
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            pipeline.run_training_job(job.job_id, request=req, features=features, labels=labels, coverage=coverage)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t1.start()
    assert entered.wait(timeout=5.0)
    t2 = threading.Thread(target=_worker)
    t2.start()
    t2.join(timeout=5.0)
    release.set()
    t1.join(timeout=5.0)

    assert train_calls["count"] == 1
    assert len(errors) == 1
    assert "一次性领取令牌" in str(errors[0])
    done = repo.get_job(job.job_id)
    assert done is not None
    assert done.status == "succeeded"

    # 2. 登记失败后首次 fail_training_job 写入异常，使用最新令牌重试成功后任务正常进入 failed
    monkeypatch.setattr(GoldUnifiedJointTrainer, "train_and_publish", orig_train)
    job2 = pipeline.submit_training_job(req)

    def _fail_complete(*args: object, **kwargs: object) -> object:
        raise RuntimeError("register_tx_boom")

    orig_fail = repo.fail_training_job
    fail_attempts = {"n": 0}

    def _flaky_fail(*args: object, **kwargs: object) -> object:
        fail_attempts["n"] += 1
        if fail_attempts["n"] == 1:
            raise RuntimeError("transient sqlite busy")
        return orig_fail(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(repo, "complete_training_job", _fail_complete)
    monkeypatch.setattr(repo, "fail_training_job", _flaky_fail)

    with pytest.raises(RuntimeError, match="register_tx_boom"):
        pipeline.run_training_job(job2.job_id, request=req, features=features, labels=labels, coverage=coverage)
    assert fail_attempts["n"] == 2
    state2 = repo.get_job(job2.job_id)
    assert state2 is not None
    assert state2.status == "failed"
    assert not pipeline.needs_recovery
    # 队列未卡死，可继续提交新任务
    next_job = pipeline.submit_training_job(req)
    assert next_job.status == "queued"
