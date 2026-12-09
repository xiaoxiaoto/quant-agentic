"""黄金联合预测模型 Stage 3 门面服务：单并发任务管理与版本编排。"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from src.agents.gold_unified import GoldUnifiedAgent
from src.commons.logging import LogManager
from src.contracts.domains.gold_unified import (
    DataCoverageMatrix,
    GoldUnifiedManifest,
    GoldUnifiedTrainRequest,
    IndependentLabelRecord,
    TrainingJobEntry,
    UnifiedFeatureSnapshot,
)
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.enums.trading import ModelStage
from src.repositories.gold_unified import GoldUnifiedRepository
from src.repositories.market_bar import MarketBarRepository
from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer
from src.services.gold_unified.snapshot_builder import GoldUnifiedSnapshotBuilder

logger = LogManager.get_logger(__name__)

GoldUnifiedJobRunner = Callable[
    [TrainingJobEntry, GoldUnifiedTrainRequest],
    tuple[TrainingJobEntry, GoldUnifiedManifest, Path],
]


@LogManager.trace_class
class GoldUnifiedPipelineService:
    """编排黄金联合预测模型的单并发研究任务与训练发布闭环。"""

    def __init__(
        self,
        repo: GoldUnifiedRepository,
        *,
        version_root_dir: Path,
        market_bars: MarketBarRepository | None = None,
        job_runner: GoldUnifiedJobRunner | None = None,
        max_bars: int = 5000,
    ) -> None:
        self._repo = repo
        self._version_root_dir = version_root_dir
        self._market_bars = market_bars
        self._job_runner = job_runner
        self._max_bars = max_bars
        self._needs_recovery = False

    def _finalize_job_failure(
        self,
        job_id: str,
        *,
        error: str,
        expected_pid: int | None,
        expected_updated_at: datetime | None,
        max_attempts: int = 3,
    ) -> bool:
        """使用最新领取令牌重试落盘失败终态；全部失败时标记需要消费者重新进入恢复流程。"""
        for attempt in range(max_attempts):
            try:
                self._repo.fail_training_job(
                    job_id,
                    error=error,
                    expected_pid=expected_pid,
                    expected_updated_at=expected_updated_at,
                )
                return True
            except Exception:
                logger.exception(
                    "落盘黄金联合训练失败终态异常 job_id=%s attempt=%d/%d",
                    job_id,
                    attempt + 1,
                    max_attempts,
                )
                if attempt + 1 < max_attempts:
                    time.sleep(0.02)
        self._needs_recovery = True
        return False

    def _cleanup_unregistered_version_dir(self, job_id: str) -> None:
        """仅清理本任务确认创建且尚未在模型注册表留存引用的产物目录，保留已有历史产物。"""
        version_id = self.derive_version_id(job_id)
        if self._repo.has_registered_model(version_id):
            return
        version_dir = self._version_root_dir / version_id
        if version_dir.exists() and version_dir.is_dir():
            shutil.rmtree(version_dir, ignore_errors=True)

    def _has_persisted_dir_ownership(self, entry: TrainingJobEntry, version_dir: Path) -> bool:
        """核对孤立目录是否具有本任务的持久化归属证据（任务记录或清单版本 ID）。"""
        version_id = self.derive_version_id(entry.job_id)
        if entry.artifact_dir is not None and Path(entry.artifact_dir) == version_dir:
            return True
        manifest_path = version_dir / GoldUnifiedAgent.MANIFEST_NAME
        if manifest_path.is_file():
            try:
                manifest = GoldUnifiedManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
                return manifest.version_id == version_id
            except Exception:
                return False
        return False

    def _execute_from_market_bars(
        self,
        job: TrainingJobEntry,
        request: GoldUnifiedTrainRequest,
    ) -> tuple[TrainingJobEntry, GoldUnifiedManifest, Path]:
        """从行情仓储按任务截止锚定历史窗口构建严格 PIT 输入并执行训练与单事务发布。"""
        if self._market_bars is None:
            raise RuntimeError("未配置行情仓储或自定义训练执行器，无法消费队列任务")
        cutoff = job.created_at
        bars, input_version = self._market_bars.query_klines_as_of_with_version(
            "WG-XAUUSD",
            "day",
            as_of_cutoff=cutoff,
            limit=self._max_bars,
        )
        if not bars:
            raise ValueError("行情库中缺少 WG-XAUUSD 日频 K 线数据，无法执行黄金联合模型训练")
        snaps, labels = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
            instrument_id="XAUUSD",
            target_bars=bars,
            horizons=request.horizons,
            feature_version=request.feature_version,
            label_version=request.label_version,
            as_of_cutoff=cutoff,
        )
        series_by_key: dict[tuple[str, str, str, str], list[KLineBar]] = {}
        for bar in bars:
            key = ("XAUUSD", bar.product_code, bar.interval, bar.source)
            series_by_key.setdefault(key, []).append(bar)
        coverage = GoldUnifiedSnapshotBuilder.build_coverage_matrix(
            dict(series_by_key),
            as_of_cutoff=cutoff,
            snapshot_id=request.snapshot_id,
            min_clean_bars=20,
        ).model_copy(update={"input_data_version": input_version})
        return self.run_training_job(
            job.job_id,
            request=request,
            features=snaps,
            labels=labels,
            coverage=coverage,
            claimed_updated_at=job.updated_at,
        )

    def _run_claimed_job(self, job: TrainingJobEntry) -> None:
        """消费已领取任务；外层只负责条件落盘失败终态，不无条件清理冲突目录。"""
        try:
            req = GoldUnifiedTrainRequest.model_validate_json(job.request_json)
            if self._job_runner is not None:
                self._job_runner(job, req)
            else:
                self._execute_from_market_bars(job, req)
        except Exception as exc:
            self._finalize_job_failure(
                job.job_id,
                error=str(exc),
                expected_pid=job.pid,
                expected_updated_at=job.updated_at,
            )

    @property
    def needs_recovery(self) -> bool:
        """指示是否因终态落盘持续失败而需要消费者重新进入恢复流程。"""
        return self._needs_recovery

    @staticmethod
    def derive_version_id(job_id: str) -> str:
        """由任务 ID 派生确定性版本标识，便于故障清理与重复领取冲突校验。"""
        return f"gold_unified_{job_id}"

    def set_job_runner(self, runner: GoldUnifiedJobRunner) -> None:
        """注册后台任务消费者回调。"""
        self._job_runner = runner

    def recover_stale_jobs(self, *, current_pid: int | None = None) -> int:
        """由消费者锁持有者调用，回收遗留 running 任务并仅清理具备归属证据且未登记的孤立目录。"""
        recovered = self._repo.recover_stale_running_job_entries(current_pid=current_pid)
        for entry in recovered:
            if entry.job_type != "gold_unified_train":
                continue
            version_id = self.derive_version_id(entry.job_id)
            version_dir = self._version_root_dir / version_id
            if version_dir.exists() and self._has_persisted_dir_ownership(entry, version_dir):
                self._cleanup_unregistered_version_dir(entry.job_id)
        self._needs_recovery = False
        return len(recovered)

    def execute_tracked_job[T](
        self,
        *,
        job_type: str,
        request_json: str,
        action: Callable[[], T],
        result_serializer: Callable[[T], str] | None = None,
    ) -> T:
        """在统一持久化训练任务表与单并发配额下执行长任务，记录运行态与终态并支持崩溃恢复。"""
        job_id = f"job_{datetime.now(UTC):%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
        self._repo.create_job_if_idle(
            job_id=job_id,
            job_type=job_type,
            request_json=request_json,
        )
        claimed = self._repo.claim_job_for_execution(job_id, pid=os.getpid())
        try:
            result = action()
        except Exception as exc:
            self._finalize_job_failure(
                job_id,
                error=str(exc),
                expected_pid=claimed.pid,
                expected_updated_at=claimed.updated_at,
            )
            raise
        serialized: str | None = None
        if result_serializer is not None:
            serialized = result_serializer(result)
        elif hasattr(result, "model_dump_json"):
            serialized = str(result.model_dump_json())  # type: ignore[attr-defined]
        self._repo.update_job(
            job_id,
            status="succeeded",
            progress=1.0,
            result_json=serialized,
        )
        return result

    def submit_training_job(self, request: GoldUnifiedTrainRequest) -> TrainingJobEntry:
        """提交单并发研究训练任务；原子检查 queued/running 状态防止并行堆积与 OOM。"""
        job_id = f"job_{datetime.now(UTC):%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
        return self._repo.create_job_if_idle(
            job_id=job_id,
            job_type="gold_unified_train",
            request_json=request.model_dump_json(),
        )

    def consume_one_queued_job(self, *, job_id: str | None = None) -> TrainingJobEntry | None:
        """原子领取一条排队任务并在当前消费者上下文中同步执行完毕。"""
        claimed = self._repo.claim_next_queued_job(pid=os.getpid(), job_id=job_id)
        if claimed is None:
            return None
        self._run_claimed_job(claimed)
        return self._repo.get_job(claimed.job_id)

    def dispatch_queued_job_async(self, job_id: str | None = None) -> bool:
        """原子领取排队任务并在后台守护线程中执行；若无任务可领取返回 False。"""
        claimed = self._repo.claim_next_queued_job(pid=os.getpid(), job_id=job_id)
        if claimed is None:
            return False
        worker = threading.Thread(
            target=self._run_claimed_job,
            args=(claimed,),
            name=f"gold-unified-{claimed.job_id}",
            daemon=True,
        )
        worker.start()
        return True

    def run_training_job(
        self,
        job_id: str,
        *,
        request: GoldUnifiedTrainRequest,
        features: Sequence[UnifiedFeatureSnapshot],
        labels: Sequence[IndependentLabelRecord],
        coverage: DataCoverageMatrix,
        lora_adapter_src_dir: Path | None = None,
        claimed_updated_at: datetime | None = None,
    ) -> tuple[TrainingJobEntry, GoldUnifiedManifest, Path]:
        """原子取得任务所有权后执行训练、校验产物，并在同一 SQLite 事务中登记 Candidate 并标记 succeeded。"""
        version_id = self.derive_version_id(job_id)
        claimed = self._repo.claim_job_for_execution(
            job_id,
            pid=os.getpid(),
            expected_updated_at=claimed_updated_at,
        )
        claim_pid = claimed.pid
        claim_ts = claimed.updated_at
        created_dir = False
        try:
            manifest, version_dir = GoldUnifiedJointTrainer.train_and_publish(
                request=request,
                features=features,
                labels=labels,
                coverage=coverage,
                version_root_dir=self._version_root_dir,
                lora_adapter_src_dir=lora_adapter_src_dir,
                version_id=version_id,
            )
            created_dir = True
            # 成功前严格回读校验产物目录与清单完整性
            verified_agent = GoldUnifiedAgent(version_dir, verify_checksum=True)
            if verified_agent.manifest.version_id != manifest.version_id:
                raise ValueError(f"产物清单版本不一致：{verified_agent.manifest.version_id} != {manifest.version_id}")
            now_utc = datetime.now(UTC)
            candidate = ModelRegistryEntry(
                model_id=manifest.version_id,
                family="gold_unified",
                instrument_id="ALL",
                artifact_dir=str(version_dir),
                checksum_sha256=manifest.fusion_head_sha256,
                data_cutoff_at=coverage.as_of_cutoff,
                stage=ModelStage.CANDIDATE,
                created_at=now_utc,
                updated_at=now_utc,
            )
            entry = self._repo.complete_training_job(
                job_id,
                candidate=candidate,
                manifest=manifest,
                expected_pid=claim_pid,
                expected_updated_at=claim_ts,
                now=now_utc,
            )
            logger.info("GoldUnified 训练任务完成并登记 Candidate job_id=%s version_dir=%s", job_id, version_dir)
            return entry, manifest, version_dir
        except Exception as exc:
            logger.exception("GoldUnified 训练任务失败 job_id=%s", job_id)
            if created_dir:
                self._cleanup_unregistered_version_dir(job_id)
            self._finalize_job_failure(
                job_id,
                error=str(exc),
                expected_pid=claim_pid,
                expected_updated_at=claim_ts,
            )
            raise

    def get_job(self, job_id: str) -> TrainingJobEntry | None:
        """按任务 ID 查询研究任务状态、进度与产物路径。"""
        return self._repo.get_job(job_id)

    def list_jobs(self, *, limit: int = 50) -> list[TrainingJobEntry]:
        """列出近期研究训练任务记录。"""
        return self._repo.list_jobs(limit=limit)
