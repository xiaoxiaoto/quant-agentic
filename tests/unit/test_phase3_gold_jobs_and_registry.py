"""阶段 3（P1）Gold Unified 可恢复任务消费者与 Model Registry 单一 serving 真值单元测试。"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.configs.settings import Settings
from src.contracts.domains.gold_unified import (
    DataCoverageMatrix,
    IndependentLabelRecord,
    SeriesCoverageItem,
    UnifiedFeatureSnapshot,
)
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.enums.trading import HoldingPeriod, ModelStage
from src.repositories.gold_unified import GoldUnifiedRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.runtime.dependencies import RuntimeDependencies
from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer, GoldUnifiedTrainRequest
from src.services.gold_unified.pipeline_service import GoldUnifiedPipelineService
from src.services.prediction.model_registry_service import ModelRegistryService


def _train_gold_unified_w1(tmp_path: Path, *, seed: int) -> tuple[str, Path, str]:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    features: list[UnifiedFeatureSnapshot] = []
    labels: list[IndependentLabelRecord] = []
    for i in range(60):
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
                horizon=HoldingPeriod.W1,
                label_version="gold_label_v1",
                net_return=sig,
                downside_risk=-0.01,
                label_mature_at=dec + timedelta(days=7),
                valid=True,
            )
        )
    coverage = DataCoverageMatrix(
        snapshot_id=f"snap_{seed}",
        created_at=base + timedelta(days=70),
        as_of_cutoff=base + timedelta(days=70),
        items=[
            SeriesCoverageItem(
                instrument_id="XAUUSD",
                product_code="WG-XAUUSD",
                interval="day",
                source="dukascopy_bid",
                raw_count=60,
                clean_count=60,
                included=True,
                sampling_weight=1.0,
                stride=1,
            )
        ],
    )
    req = GoldUnifiedTrainRequest(
        snapshot_id=f"snap_{seed}",
        horizons=[HoldingPeriod.W1],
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


def test_gold_unified_job_atomic_concurrency_recovery_and_async_terminal_state(tmp_path: Path) -> None:
    """验证单并发防 queued 堆积、僵尸 running 任务回收及后台消费者落盘终态。"""
    repo = GoldUnifiedRepository(tmp_path / "gold.sqlite3")
    svc = GoldUnifiedPipelineService(repo, version_root_dir=tmp_path / "versions")
    req = GoldUnifiedTrainRequest(snapshot_id="snap_job_1")

    # 1. 提交后若处于 queued，二次提交必须被原子拒绝
    job1 = svc.submit_training_job(req)
    assert job1.status == "queued"
    with pytest.raises(RuntimeError, match="单并发"):
        svc.submit_training_job(req)

    # 2. 派发后台消费（未配置 runner 时必须明确落盘 failed，不得永久停留 queued）
    dispatched = svc.dispatch_queued_job_async(job1.job_id)
    assert dispatched is True
    deadline = time.monotonic() + 3.0
    final_job = repo.get_job(job1.job_id)
    while time.monotonic() < deadline and final_job is not None and final_job.status not in ("succeeded", "failed"):
        time.sleep(0.05)
        final_job = repo.get_job(job1.job_id)
    assert final_job is not None
    assert final_job.status == "failed"
    assert final_job.error is not None

    # 3. 模拟其他进程遗留的僵尸 running 任务，recover_stale_jobs 应自动回收并释放槽位
    stale = repo.create_job(job_id="job_stale_999", job_type="gold_unified_train")
    repo.update_job(stale.job_id, status="running", pid=999999)
    recovered = svc.recover_stale_jobs()
    assert recovered == 1
    stale_after = repo.get_job(stale.job_id)
    assert stale_after is not None
    assert stale_after.status == "failed"
    # 槽位释放后可重新提交
    job2 = svc.submit_training_job(req)
    assert job2.status == "queued"


def test_registry_unconfigured_status_and_restart_skips_legacy_gold_unified(tmp_path: Path) -> None:
    """未晋升时状态为 unconfigured；gold_unified 禁止晋升为主预测器，旧库 Champion 启动跳过并可核对差异。"""
    repo = ModelRegistryRepository(tmp_path / "registry.sqlite3")
    svc = ModelRegistryService(repo)
    unconf = svc.verify_active_version(family="gold_unified", instrument_id="ALL")
    assert unconf["status"] == "unconfigured"
    assert unconf["matched"] is False

    # 1. 注册带 W1 持有期的 gold_unified 候选，在线运行时禁止晋升且不修改 SQLite 阶段
    mid, mdir, sha = _train_gold_unified_w1(tmp_path, seed=7)
    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt1 = RuntimeDependencies(settings)
    now = datetime.now(UTC)
    rt1.model_registry_repo.register(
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
    with pytest.raises(ValueError, match="仅用于研究训练与离线验证"):
        rt1.model_registry.promote(mid)
    persisted = rt1.model_registry_repo.get(mid)
    assert persisted is not None
    assert persisted.stage == ModelStage.CANDIDATE

    # 2. 模拟旧库中已存在的 gold_unified Champion，重启后应跳过挂载并保留历史版本供核对
    rt1.model_registry_repo.register(
        ModelRegistryEntry(
            model_id=mid,
            family="gold_unified",
            instrument_id="ALL",
            artifact_dir=str(mdir),
            checksum_sha256=sha,
            stage=ModelStage.CHAMPION,
            created_at=now,
            updated_at=now,
        )
    )
    rt2 = RuntimeDependencies(settings)
    assert rt2.predictor.get_model_info() is None
    v2 = rt2.model_registry.verify_active_version(family="gold_unified", instrument_id="ALL")
    assert v2["status"] == "mismatch"
    assert v2["matched"] is False
    assert v2["target_model_id"] == mid
    assert v2["active_model_id"] is None
    assert v2["serving_family"] is None
    assert v2["serving_model_id"] is None


def test_secondary_fusion_hot_swap_restart_and_explicit_backend_guard(tmp_path: Path) -> None:
    """验证次标的热切换与重启不污染主 serving 字段，显式后端/目录固定主预测器时拒绝覆盖。"""
    import numpy as np

    rng = np.random.default_rng(17)
    names = ["f1", "f2", "f3"]
    x = rng.normal(0.0, 1.0, size=(48, 3)).astype(np.float64)
    y = (0.01 * x[:, 0] - 0.005 * x[:, 1]).astype(np.float64)

    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt1 = RuntimeDependencies(settings)
    _, primary_v1 = rt1.fusion_training.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, secondary_v1 = rt1.fusion_training.train_and_register_fusion(
        instrument_id="SGE_AU9999",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=10,
    )

    # 先晋升次标的，不应污染主预测器与全局 serving 字段
    rt1.model_registry.promote(secondary_v1.model_id)
    assert rt1.predictor.get_model_info() is None
    sec_status = rt1.model_registry.verify_active_version(family="fusion_lgb", instrument_id="SGE_AU9999")
    assert sec_status["status"] == "active"
    assert sec_status["matched"] is True
    assert sec_status["active_model_id"] == secondary_v1.model_id
    assert sec_status["serving_model_id"] is None

    # 晋升主标的，重启后主次标的均各自恢复且互不覆盖
    rt1.model_registry.promote(primary_v1.model_id)
    rt2 = RuntimeDependencies(settings)
    pri_status = rt2.model_registry.verify_active_version(family="fusion_lgb", instrument_id="CZBANK_GOLD")
    sec_status2 = rt2.model_registry.verify_active_version(family="fusion_lgb", instrument_id="SGE_AU9999")
    assert pri_status["matched"] is True
    assert pri_status["serving_model_id"] == primary_v1.model_id
    assert sec_status2["matched"] is True
    assert sec_status2["active_model_id"] == secondary_v1.model_id
    assert sec_status2["serving_model_id"] == primary_v1.model_id

    # 显式后端固定主预测器时，拒绝覆盖主标的注册表热切换
    fixed_settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="heuristic",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt_fixed = RuntimeDependencies(fixed_settings)
    _, primary_v2 = rt_fixed.fusion_training.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    with pytest.raises(ValueError, match="已固定主预测器"):
        rt_fixed.model_registry.promote(primary_v2.model_id)
    assert rt_fixed.model_registry_repo.get(primary_v2.model_id).stage == ModelStage.CANDIDATE  # type: ignore[union-attr]


def test_gold_unified_consumer_lock_takeover_and_graceful_shutdown(tmp_path: Path) -> None:
    """验证消费者独占锁、普通容器构造无恢复副作用、重启接管清理与关闭等待在途任务。"""
    import asyncio
    import threading

    from src.contracts.domains.market_bar import KLineBar
    from src.repositories.market_bar import MarketBarRepository

    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
    )
    bar_repo = MarketBarRepository(settings.database_path)
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="WG-XAUUSD",
            interval="day",
            source="dukascopy_bid",
            bar_time=base + timedelta(days=i),
            trade_date=(base + timedelta(days=i)).strftime("%Y-%m-%d"),
            open_price=2400.0 + i,
            high_price=2405.0 + i,
            low_price=2395.0 + i,
            close_price=2402.0 + i * (1.0 if i % 2 == 0 else -0.5),
            collected_at=base + timedelta(days=i + 1),
            available_at=base + timedelta(days=i + 1),
        )
        for i in range(60)
    ]
    bar_repo.save_klines(bars)

    # 1. 普通容器构造不得回收其他进程的 running 任务
    rt_cli = RuntimeDependencies(settings)
    stale_job = rt_cli.gold_unified_repo.create_job(job_id="job_orphan_1", job_type="gold_unified_train")
    orphan_dir = (
        settings.resolved_data_dir
        / "models"
        / "gold_unified"
        / rt_cli.gold_unified_pipeline.derive_version_id(stale_job.job_id)
    )
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "partial.tmp").write_text("orphan", encoding="utf-8")
    rt_cli.gold_unified_repo.update_job(
        stale_job.job_id,
        status="running",
        pid=888888,
        artifact_dir=str(orphan_dir),
    )

    rt_other_cli = RuntimeDependencies(settings)
    still_running = rt_other_cli.gold_unified_repo.get_job(stale_job.job_id)
    assert still_running is not None
    assert still_running.status == "running"
    assert orphan_dir.exists()

    # 2. 启动消费者拿到锁后先回收遗留 running 并清理未登记目录，再领取并完成新入队任务
    async def _exercise_consumers() -> None:
        rt1 = RuntimeDependencies(settings)
        rt2 = RuntimeDependencies(settings)
        async with rt1.gold_unified_consumer(poll_interval_seconds=0.05):
            # 遗留任务已被锁持有者回收，孤立目录被清理
            recovered = rt1.gold_unified_repo.get_job(stale_job.job_id)
            assert recovered is not None
            assert recovered.status == "failed"
            assert not orphan_dir.exists()

            # 第二个容器锁竞争失败时不报错，仍可提交与查询
            async with rt2.gold_unified_consumer(poll_interval_seconds=0.05):
                req = GoldUnifiedTrainRequest(
                    snapshot_id="snap_e2e_consumer",
                    horizons=[HoldingPeriod.D1],
                    num_boost_round=10,
                    min_cal_samples=5,
                )
                submitted = rt2.gold_unified_pipeline.submit_training_job(req)
                assert submitted.status == "queued"

                deadline = time.monotonic() + 10.0
                final_job = rt2.gold_unified_pipeline.get_job(submitted.job_id)
                while (
                    time.monotonic() < deadline
                    and final_job is not None
                    and final_job.status
                    not in (
                        "succeeded",
                        "failed",
                    )
                ):
                    await asyncio.sleep(0.05)
                    final_job = rt2.gold_unified_pipeline.get_job(submitted.job_id)
                assert final_job is not None
                assert final_job.status == "succeeded"
                expected_vid = rt1.gold_unified_pipeline.derive_version_id(submitted.job_id)
                cand = rt1.model_registry_repo.get(expected_vid)
                assert cand is not None
                assert cand.stage == ModelStage.CANDIDATE
                assert cand.data_cutoff_at == submitted.created_at

        # 3. 正常关闭顺序：停止领取并等待在途训练结束
        started = threading.Event()
        allow_finish = threading.Event()
        completed = threading.Event()

        rt3 = RuntimeDependencies(settings)

        def _controlled_runner(job: object, request: object) -> tuple[object, object, object]:
            _ = request
            started.set()
            allow_finish.wait(timeout=5.0)
            updated = rt3.gold_unified_repo.update_job(job.job_id, status="succeeded", progress=1.0)  # type: ignore[attr-defined]
            completed.set()
            return updated, None, tmp_path  # type: ignore[return-value]

        rt3.gold_unified_pipeline.set_job_runner(_controlled_runner)  # type: ignore[arg-type]
        cm = rt3.gold_unified_consumer(poll_interval_seconds=0.05)
        await cm.__aenter__()
        queued = rt3.gold_unified_pipeline.submit_training_job(GoldUnifiedTrainRequest(snapshot_id="snap_shutdown"))
        assert await asyncio.to_thread(started.wait, 3.0)

        exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
        await asyncio.sleep(0.1)
        assert not exit_task.done()
        allow_finish.set()
        await exit_task
        assert completed.is_set()
        done_job = rt3.gold_unified_pipeline.get_job(queued.job_id)
        assert done_job is not None
        assert done_job.status == "succeeded"

        # 4. 存活副本接管：rt_primary 与 rt_standby 同时存活，rt_primary 退出后 rt_standby 自动抢锁并处理新任务
        rt_primary = RuntimeDependencies(settings)
        rt_standby = RuntimeDependencies(settings)
        cm_p = rt_primary.gold_unified_consumer(poll_interval_seconds=0.05, lock_retry_interval_seconds=0.05)
        cm_s = rt_standby.gold_unified_consumer(poll_interval_seconds=0.05, lock_retry_interval_seconds=0.05)
        await cm_p.__aenter__()
        await cm_s.__aenter__()
        try:
            await cm_p.__aexit__(None, None, None)
            takeover_job = rt_standby.gold_unified_pipeline.submit_training_job(
                GoldUnifiedTrainRequest(
                    snapshot_id="snap_standby_takeover",
                    horizons=[HoldingPeriod.D1],
                    num_boost_round=10,
                    min_cal_samples=5,
                )
            )
            deadline = time.monotonic() + 10.0
            cur = rt_standby.gold_unified_pipeline.get_job(takeover_job.job_id)
            while time.monotonic() < deadline and cur is not None and cur.status not in ("succeeded", "failed"):
                await asyncio.sleep(0.05)
                cur = rt_standby.gold_unified_pipeline.get_job(takeover_job.job_id)
            assert cur is not None
            assert cur.status == "succeeded"
        finally:
            await cm_s.__aexit__(None, None, None)

        # 5. 取消关闭协程时，在途训练线程退出前绝不释放排他锁
        from fcntl import LOCK_EX, LOCK_NB, flock

        cancel_started = threading.Event()
        cancel_release = threading.Event()
        rt4 = RuntimeDependencies(settings)

        def _blocking_runner(job: object, request: object) -> tuple[object, object, object]:
            _ = request
            cancel_started.set()
            cancel_release.wait(timeout=5.0)
            updated = rt4.gold_unified_repo.update_job(job.job_id, status="succeeded", progress=1.0)  # type: ignore[attr-defined]
            return updated, None, tmp_path  # type: ignore[return-value]

        rt4.gold_unified_pipeline.set_job_runner(_blocking_runner)  # type: ignore[arg-type]
        cm4 = rt4.gold_unified_consumer(poll_interval_seconds=0.05)
        await cm4.__aenter__()
        rt4.gold_unified_pipeline.submit_training_job(GoldUnifiedTrainRequest(snapshot_id="snap_cancel_lock"))
        assert await asyncio.to_thread(cancel_started.wait, 3.0)

        exit_task4 = asyncio.create_task(cm4.__aexit__(None, None, None))
        await asyncio.sleep(0.08)
        exit_task4.cancel()
        await asyncio.sleep(0.05)

        lock_path = settings.resolved_data_dir / ".gold-unified-consumer.lock"
        probe_fd = lock_path.open("ab")
        try:
            with pytest.raises(BlockingIOError):
                flock(probe_fd, LOCK_EX | LOCK_NB)
            cancel_release.set()
            with pytest.raises(asyncio.CancelledError):
                await exit_task4
            # 训练线程彻底退出后锁才释放
            flock(probe_fd, LOCK_EX | LOCK_NB)
        finally:
            probe_fd.close()

    asyncio.run(_exercise_consumers())


def test_heuristic_secondary_recovery_alias_normalization_and_hmm_verification(tmp_path: Path) -> None:
    """验证 heuristic 下次标的重启恢复、存量别名归一化晋升恢复、以及主/次标的 HMM 活动版本核对。"""
    import numpy as np

    rng = np.random.default_rng(41)
    names = ["f1", "f2", "f3"]
    x = rng.normal(0.0, 1.0, size=(48, 3)).astype(np.float64)
    y = (0.01 * x[:, 0] - 0.005 * x[:, 1]).astype(np.float64)
    obs = rng.normal(0.0, 0.01, size=(60, 2)).astype(np.float64).tolist()

    # 1. heuristic 主后端下晋升次标的，重启后次标的路由仍保留为 active
    heur_settings = Settings(
        data_dir=str(tmp_path / "heur"),
        predictor_backend="heuristic",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt_h1 = RuntimeDependencies(heur_settings)
    _, sec_entry = rt_h1.fusion_training.train_and_register_fusion(
        instrument_id="SGE_AU9999",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        num_boost_round=10,
    )
    rt_h1.model_registry.promote(sec_entry.model_id)
    assert rt_h1.model_registry.verify_active_version(family="fusion_lgb", instrument_id="SGE_AU9999")["matched"]

    rt_h2 = RuntimeDependencies(heur_settings)
    assert rt_h2.predictor.get_model_info() is None
    sec_after = rt_h2.model_registry.verify_active_version(family="fusion_lgb", instrument_id="SGE_AU9999")
    assert sec_after["status"] == "active"
    assert sec_after["matched"] is True
    assert sec_after["active_model_id"] == sec_entry.model_id

    # 2. 用存量别名 GOLD_ACCUMULATION 晋升主 Fusion，重启后按规范标的恢复并可双向核对
    alias_settings = Settings(
        data_dir=str(tmp_path / "alias"),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt_a1 = RuntimeDependencies(alias_settings)
    _, alias_entry = rt_a1.fusion_training.train_and_register_fusion(
        instrument_id="GOLD_ACCUMULATION",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    rt_a1.model_registry.promote(alias_entry.model_id)
    rt_a2 = RuntimeDependencies(alias_settings)
    v_canon = rt_a2.model_registry.verify_active_version(family="fusion_lgb", instrument_id="CZBANK_GOLD")
    v_alias = rt_a2.model_registry.verify_active_version(family="fusion_lgb", instrument_id="GOLD_ACCUMULATION")
    assert v_canon["matched"] is True
    assert v_canon["active_model_id"] == alias_entry.model_id
    assert v_alias["matched"] is True
    assert v_alias["active_model_id"] == alias_entry.model_id

    # 3. 主、次标的 HMM 晋升后及重启后均可核对为 active
    _, hmm_pri = rt_a2.fusion_training.train_and_register_hmm(
        instrument_id="CZBANK_GOLD",
        observations=obs,
        n_states=2,
    )
    _, hmm_sec = rt_a2.fusion_training.train_and_register_hmm(
        instrument_id="SGE_AU9999",
        observations=obs,
        n_states=2,
    )
    rt_a2.model_registry.promote(hmm_pri.model_id)
    rt_a2.model_registry.promote(hmm_sec.model_id)
    assert rt_a2.model_registry.verify_active_version(family="hmm", instrument_id="CZBANK_GOLD")["matched"] is True
    assert rt_a2.model_registry.verify_active_version(family="hmm", instrument_id="SGE_AU9999")["matched"] is True

    rt_a3 = RuntimeDependencies(alias_settings)
    hmm_pri_v = rt_a3.model_registry.verify_active_version(family="hmm", instrument_id="CZBANK_GOLD")
    hmm_sec_v = rt_a3.model_registry.verify_active_version(family="hmm", instrument_id="SGE_AU9999")
    assert hmm_pri_v["matched"] is True
    assert hmm_pri_v["active_model_id"] == hmm_pri.model_id
    assert hmm_sec_v["matched"] is True
    assert hmm_sec_v["active_model_id"] == hmm_sec.model_id


def test_cutoff_anchored_full_window_and_multi_source_coverage(tmp_path: Path) -> None:
    """验证满窗口排队期间追加行情不挤掉截止前输入，且覆盖矩阵按实际来源分别统计。"""
    import json

    from src.contracts.domains.market_bar import KLineBar
    from src.repositories.market_bar import MarketBarRepository

    db_path = tmp_path / "window.sqlite3"
    bar_repo = MarketBarRepository(db_path)
    gold_repo = GoldUnifiedRepository(db_path)
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    # 写入 40 根截止前混合来源行情（20 根 dukascopy_bid，20 根 histdata_bid 且其中 5 根缺少 available_at）
    initial_bars: list[KLineBar] = []
    for i in range(40):
        bt = base + timedelta(days=i)
        src = "dukascopy_bid" if i % 2 == 0 else "histdata_bid"
        avail = None if (src == "histdata_bid" and i < 10) else bt + timedelta(days=1)
        initial_bars.append(
            KLineBar(
                product_code="WG-XAUUSD",
                interval="day",
                source=src,  # type: ignore[arg-type]
                bar_time=bt,
                trade_date=bt.strftime("%Y-%m-%d"),
                open_price=2400.0 + i,
                high_price=2405.0 + i,
                low_price=2395.0 + i,
                close_price=2402.0 + i * (1.0 if i % 2 == 0 else -0.5),
                collected_at=bt + timedelta(days=1),
                available_at=avail,
            )
        )
    bar_repo.save_klines(initial_bars)

    cutoff = base + timedelta(days=41)
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_full_window",
        horizons=[HoldingPeriod.D1],
        num_boost_round=10,
        min_cal_samples=5,
    )
    # 模拟在 cutoff 时刻入队的任务（窗口上限设为 40，恰好满窗口）
    job = gold_repo.create_job_if_idle(
        job_id="job_full_win_1",
        job_type="gold_unified_train",
        request_json=req.model_dump_json(),
        now=cutoff,
    )

    # 入队后追加 25 根新行情（bar_time > cutoff），不应挤掉截止前任何一根历史柱
    later_bars = [
        KLineBar(
            product_code="WG-XAUUSD",
            interval="day",
            source="dukascopy_bid",
            bar_time=base + timedelta(days=45 + i),
            trade_date=(base + timedelta(days=45 + i)).strftime("%Y-%m-%d"),
            open_price=2500.0 + i,
            high_price=2505.0 + i,
            low_price=2495.0 + i,
            close_price=2502.0 + i,
            collected_at=base + timedelta(days=46 + i),
            available_at=base + timedelta(days=46 + i),
        )
        for i in range(25)
    ]
    bar_repo.save_klines(later_bars)

    pipeline = GoldUnifiedPipelineService(
        gold_repo,
        version_root_dir=tmp_path / "versions",
        market_bars=bar_repo,
        max_bars=40,
    )
    done = pipeline.consume_one_queued_job(job_id=job.job_id)
    assert done is not None
    assert done.status == "succeeded"
    assert done.result_json is not None
    manifest_data = json.loads(done.result_json)
    sampling = manifest_data["sampling_manifest"]
    assert "XAUUSD|day|dukascopy_bid" in sampling
    assert "XAUUSD|day|histdata_bid" in sampling
    assert sampling["XAUUSD|day|dukascopy_bid"]["clean_count"] == 20
    assert sampling["XAUUSD|day|histdata_bid"]["clean_count"] == 20


def test_consumer_retries_failed_recovery_before_polling_and_unified_hmm_sync_and_inspect(tmp_path: Path) -> None:
    """验证接管恢复失败后持续重试再领取、Fusion/HMM 热切换与重启一致、以及非路由次标的不误归主模型。"""
    import asyncio

    import numpy as np

    # 1. 恢复首次抛异常时不得进入轮询，后续恢复成功后自动回收遗留任务并继续处理新任务
    rec_settings = Settings(
        data_dir=str(tmp_path / "rec_retry"),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt_rec = RuntimeDependencies(rec_settings)
    stale = rt_rec.gold_unified_repo.create_job(job_id="job_rec_retry_1", job_type="gold_unified_train")
    rt_rec.gold_unified_repo.update_job(stale.job_id, status="running", pid=777777)

    orig_recover = rt_rec.gold_unified_pipeline.recover_stale_jobs
    rec_attempts = {"n": 0}

    def _flaky_recover(*, current_pid: int | None = None) -> int:
        rec_attempts["n"] += 1
        if rec_attempts["n"] == 1:
            raise RuntimeError("transient db error during recovery")
        return orig_recover(current_pid=current_pid)

    rt_rec.gold_unified_pipeline.recover_stale_jobs = _flaky_recover  # type: ignore[method-assign]

    async def _run_recovery_retry() -> None:
        async with rt_rec.gold_unified_consumer(poll_interval_seconds=0.03, lock_retry_interval_seconds=0.05):
            deadline = time.monotonic() + 3.0
            cur = rt_rec.gold_unified_repo.get_job(stale.job_id)
            while time.monotonic() < deadline and cur is not None and cur.status == "running":
                await asyncio.sleep(0.03)
                cur = rt_rec.gold_unified_repo.get_job(stale.job_id)
            assert rec_attempts["n"] >= 2
            assert cur is not None
            assert cur.status == "failed"

    asyncio.run(_run_recovery_retry())

    # 2. Fusion 与独立 HMM 的统一选择顺序（独立晋升与无父版本回滚在热切换与重启后完全一致）
    rng = np.random.default_rng(53)
    names = ["f1", "f2", "f3"]
    x = rng.normal(0.0, 1.0, size=(48, 3)).astype(np.float64)
    y = (0.01 * x[:, 0] - 0.005 * x[:, 1]).astype(np.float64)
    obs = rng.normal(0.0, 0.01, size=(60, 2)).astype(np.float64).tolist()

    hmm_settings = Settings(
        data_dir=str(tmp_path / "hmm_sync"),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt1 = RuntimeDependencies(hmm_settings)
    _, hmm_a = rt1.fusion_training.train_and_register_hmm(instrument_id="CZBANK_GOLD", observations=obs, n_states=2)
    _, hmm_b = rt1.fusion_training.train_and_register_hmm(instrument_id="CZBANK_GOLD", observations=obs, n_states=2)
    _, f_no_hmm = rt1.fusion_training.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        num_boost_round=10,
    )
    _, f_with_hmm_a = rt1.fusion_training.train_and_register_fusion(
        instrument_id="CZBANK_GOLD",
        feature_names=names,
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        parent_model_ids=[hmm_a.model_id],
        num_boost_round=10,
    )

    # 先晋升无父 HMM 的 Fusion，再晋升绑定 HMM A 的 Fusion，再回滚回无父 HMM 的 Fusion -> 应重置 HMM 而非残留 HMM A
    rt1.model_registry.promote(f_no_hmm.model_id)
    rt1.model_registry.promote(f_with_hmm_a.model_id)
    assert rt1.instrument_hmm_ids.get("CZBANK_GOLD") == hmm_a.model_id
    rt1.model_registry.rollback("fusion_lgb", "CZBANK_GOLD")
    assert rt1.instrument_hmm_ids.get("CZBANK_GOLD") is None

    rt1_restart = RuntimeDependencies(hmm_settings)
    assert rt1_restart.instrument_hmm_ids.get("CZBANK_GOLD") is None

    # 晋升绑定 HMM A 的 Fusion 后，再独立晋升 HMM B -> 重启后仍应挂载 HMM B 而非被 HMM A 覆盖
    rt1_restart.model_registry.promote(f_with_hmm_a.model_id)
    rt1_restart.model_registry.promote(hmm_b.model_id)
    assert rt1_restart.instrument_hmm_ids.get("CZBANK_GOLD") == hmm_b.model_id
    rt2_restart = RuntimeDependencies(hmm_settings)
    assert rt2_restart.instrument_hmm_ids.get("CZBANK_GOLD") == hmm_b.model_id

    # 3. 核对非主标的且无路由的家族时，不得将主预测器模型误归给次标的
    unrouted_xau = rt2_restart.model_registry.verify_active_version(family="fusion_lgb", instrument_id="XAUUSD")
    assert unrouted_xau["active_model_id"] is None
    unrouted_lgb = rt2_restart.model_registry.verify_active_version(family="lightgbm", instrument_id="XAUUSD")
    assert unrouted_lgb["active_model_id"] is None
