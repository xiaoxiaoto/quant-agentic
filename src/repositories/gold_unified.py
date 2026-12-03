"""黄金联合预测模型独立标签、训练任务与快照元信息 SQLite 仓储。"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

from sqlalchemy import desc, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from src.commons.logging import LogManager
from src.contracts.domains.gold_unified import (
    GoldUnifiedManifest,
    IndependentLabelRecord,
    TrainingJobEntry,
    TrainingJobStatus,
)
from src.contracts.domains.model_registry import ModelRegistryEntry
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.exceptions import ActiveTrainingJobConflictError
from src.repositories.database import (
    ModelRegistryRecord,
    SQLiteDatabase,
    TrainingJobRecordORM,
    UnifiedLabelRecordORM,
)
from src.repositories.model_registry import ModelRegistryRepository

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class GoldUnifiedRepository:
    """管理物理分离的多期限标签表与单并发研究训练任务表。"""

    _BATCH_SIZE: ClassVar[int] = 200

    def __init__(self, database_path: str | Path) -> None:
        self._path = Path(database_path)
        self._engine = SQLiteDatabase.create_engine_for_path(self._path)

    @staticmethod
    def _to_utc_iso(dt: datetime) -> str:
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _parse_utc(raw: str) -> datetime:
        parsed = datetime.fromisoformat(raw)
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    @classmethod
    def _row_to_label(cls, row: UnifiedLabelRecordORM) -> IndependentLabelRecord:
        return IndependentLabelRecord(
            instrument_id=row.instrument_id,
            decision_at=cls._parse_utc(row.decision_at_utc),
            horizon=HoldingPeriod(row.horizon),
            label_version=row.label_version,
            label_kind=row.label_kind,  # type: ignore[arg-type]
            is_synthetic=bool(row.is_synthetic),
            net_return=row.net_return,
            downside_risk=row.downside_risk,
            entry_price_kind=row.entry_price_kind,
            exit_price_kind=row.exit_price_kind,
            label_mature_at=cls._parse_utc(row.label_mature_at_utc),
            valid=bool(row.valid),
            invalid_reason=row.invalid_reason,
        )

    @classmethod
    def _row_to_job(cls, row: TrainingJobRecordORM) -> TrainingJobEntry:
        return TrainingJobEntry(
            job_id=row.job_id,
            job_type=row.job_type,
            status=row.status,  # type: ignore[arg-type]
            progress=float(row.progress),
            pid=row.pid,
            request_json=row.request_json,
            artifact_dir=row.artifact_dir,
            result_json=row.result_json,
            error=row.error,
            created_at=cls._parse_utc(row.created_at_utc),
            updated_at=cls._parse_utc(row.updated_at_utc),
        )

    def save_labels(self, labels: list[IndependentLabelRecord]) -> int:
        """幂等批量保存与特征快照物理分离的独立标签记录。"""
        if not labels:
            return 0
        rows = [
            {
                "instrument_id": item.instrument_id,
                "decision_at_utc": self._to_utc_iso(item.decision_at),
                "horizon": item.horizon.value,
                "label_version": item.label_version,
                "label_kind": item.label_kind,
                "is_synthetic": item.is_synthetic,
                "net_return": item.net_return,
                "downside_risk": item.downside_risk,
                "entry_price_kind": item.entry_price_kind,
                "exit_price_kind": item.exit_price_kind,
                "label_mature_at_utc": self._to_utc_iso(item.label_mature_at),
                "valid": item.valid,
                "invalid_reason": item.invalid_reason,
            }
            for item in labels
        ]
        with SQLiteDatabase.write_session(self._engine) as session:
            for offset in range(0, len(rows), self._BATCH_SIZE):
                chunk = rows[offset : offset + self._BATCH_SIZE]
                stmt = insert(UnifiedLabelRecordORM).values(chunk)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["instrument_id", "decision_at_utc", "horizon", "label_version"],
                    set_={
                        "label_kind": stmt.excluded.label_kind,
                        "is_synthetic": stmt.excluded.is_synthetic,
                        "net_return": stmt.excluded.net_return,
                        "downside_risk": stmt.excluded.downside_risk,
                        "entry_price_kind": stmt.excluded.entry_price_kind,
                        "exit_price_kind": stmt.excluded.exit_price_kind,
                        "label_mature_at_utc": stmt.excluded.label_mature_at_utc,
                        "valid": stmt.excluded.valid,
                        "invalid_reason": stmt.excluded.invalid_reason,
                    },
                )
                session.execute(stmt)
        return len(rows)

    def query_matured_labels(
        self,
        *,
        instrument_id: str,
        horizon: HoldingPeriod,
        label_version: str,
        cutoff_at: datetime,
        only_valid: bool = True,
    ) -> list[IndependentLabelRecord]:
        """严格按标签成熟时刻 label_mature_at <= cutoff_at 过滤已到期标签，杜绝跨边界泄漏。"""
        cutoff_iso = self._to_utc_iso(cutoff_at)
        stmt = select(UnifiedLabelRecordORM).where(
            UnifiedLabelRecordORM.instrument_id == instrument_id,
            UnifiedLabelRecordORM.horizon == horizon.value,
            UnifiedLabelRecordORM.label_version == label_version,
            UnifiedLabelRecordORM.label_mature_at_utc <= cutoff_iso,
        )
        if only_valid:
            stmt = stmt.where(UnifiedLabelRecordORM.valid.is_(True))
        stmt = stmt.order_by(UnifiedLabelRecordORM.decision_at_utc.asc())
        with Session(self._engine) as session:
            rows = session.execute(stmt).scalars().all()
        return [self._row_to_label(row) for row in rows]

    def create_job(
        self,
        *,
        job_id: str,
        job_type: str,
        request_json: str = "{}",
        now: datetime | None = None,
    ) -> TrainingJobEntry:
        """登记新研究训练任务，默认状态为 queued。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        record = TrainingJobRecordORM(
            job_id=job_id,
            job_type=job_type,
            status="queued",
            progress=0.0,
            pid=None,
            request_json=request_json,
            artifact_dir=None,
            result_json=None,
            error=None,
            created_at_utc=ts,
            updated_at_utc=ts,
        )
        with SQLiteDatabase.write_session(self._engine) as session:
            session.add(record)
        return self._row_to_job(record)

    def update_job(
        self,
        job_id: str,
        *,
        status: TrainingJobStatus | None = None,
        progress: float | None = None,
        pid: int | None = None,
        artifact_dir: str | None = None,
        result_json: str | None = None,
        error: str | None = None,
        now: datetime | None = None,
    ) -> TrainingJobEntry:
        """更新研究训练任务的执行状态、进度、进程号与产物路径。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        with SQLiteDatabase.write_session(self._engine) as session:
            row = session.get(TrainingJobRecordORM, job_id)
            if row is None:
                raise ValueError(f"训练任务不存在：job_id={job_id}")
            if status is not None:
                row.status = status
            if progress is not None:
                row.progress = float(max(0.0, min(1.0, progress)))
            if pid is not None:
                row.pid = pid
            if artifact_dir is not None:
                row.artifact_dir = artifact_dir
            if result_json is not None:
                row.result_json = result_json
            if error is not None:
                row.error = error
            row.updated_at_utc = ts
            session.flush()
            return self._row_to_job(row)

    def get_job(self, job_id: str) -> TrainingJobEntry | None:
        """按任务 ID 查询研究训练任务状态。"""
        with Session(self._engine) as session:
            row = session.get(TrainingJobRecordORM, job_id)
            return self._row_to_job(row) if row is not None else None

    def list_jobs(self, *, limit: int = 50) -> list[TrainingJobEntry]:
        """按创建时间倒序列出研究训练任务。"""
        stmt = select(TrainingJobRecordORM).order_by(desc(TrainingJobRecordORM.created_at_utc)).limit(limit)
        with Session(self._engine) as session:
            rows = session.execute(stmt).scalars().all()
        return [self._row_to_job(row) for row in rows]

    def has_running_job(self) -> bool:
        """检查当前是否存在正在运行的单并发研究任务。"""
        stmt = select(TrainingJobRecordORM.job_id).where(TrainingJobRecordORM.status == "running").limit(1)
        with Session(self._engine) as session:
            return session.execute(stmt).scalar_one_or_none() is not None

    def has_active_job(self) -> bool:
        """检查当前是否存在排队中或运行中的单并发研究任务。"""
        stmt = (
            select(TrainingJobRecordORM.job_id).where(TrainingJobRecordORM.status.in_(("queued", "running"))).limit(1)
        )
        with Session(self._engine) as session:
            return session.execute(stmt).scalar_one_or_none() is not None

    def create_job_if_idle(
        self,
        *,
        job_id: str,
        job_type: str,
        request_json: str = "{}",
        now: datetime | None = None,
    ) -> TrainingJobEntry:
        """在单写事务内原子检查是否存在活跃任务，空闲时写入 queued 任务。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        with SQLiteDatabase.write_session(self._engine) as session:
            active = session.execute(
                select(TrainingJobRecordORM.job_id)
                .where(TrainingJobRecordORM.status.in_(("queued", "running")))
                .limit(1)
            ).scalar_one_or_none()
            if active is not None:
                raise ActiveTrainingJobConflictError(
                    f"当前已有活跃的黄金联合研究任务（{active}），单并发限制拒绝并行提交"
                )
            record = TrainingJobRecordORM(
                job_id=job_id,
                job_type=job_type,
                status="queued",
                progress=0.0,
                pid=None,
                request_json=request_json,
                artifact_dir=None,
                result_json=None,
                error=None,
                created_at_utc=ts,
                updated_at_utc=ts,
            )
            session.add(record)
            session.flush()
            return self._row_to_job(record)

    def claim_next_queued_job(
        self,
        *,
        pid: int,
        job_id: str | None = None,
        now: datetime | None = None,
    ) -> TrainingJobEntry | None:
        """原子领取一条 queued 任务并切换为 running；若已有 running 任务则返回 None。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        with SQLiteDatabase.write_session(self._engine) as session:
            running = session.execute(
                select(TrainingJobRecordORM.job_id).where(TrainingJobRecordORM.status == "running").limit(1)
            ).scalar_one_or_none()
            if running is not None:
                return None
            stmt = select(TrainingJobRecordORM).where(TrainingJobRecordORM.status == "queued")
            if job_id is not None:
                stmt = stmt.where(TrainingJobRecordORM.job_id == job_id)
            else:
                stmt = stmt.order_by(TrainingJobRecordORM.created_at_utc.asc())
            row = session.execute(stmt.limit(1)).scalar_one_or_none()
            if row is None:
                return None
            row.status = "running"
            row.progress = max(row.progress, 0.05)
            row.pid = pid
            row.updated_at_utc = ts
            session.flush()
            return self._row_to_job(row)

    def claim_job_for_execution(
        self,
        job_id: str,
        *,
        pid: int,
        expected_updated_at: datetime | None = None,
        now: datetime | None = None,
    ) -> TrainingJobEntry:
        """原子获取或校验指定任务的运行所有权：无令牌仅允许领取 queued，running 必须凭一次性令牌继续。"""
        now_dt = now or datetime.now(UTC)
        now_utc = now_dt.astimezone(UTC) if now_dt.tzinfo is not None else now_dt.replace(tzinfo=UTC)
        ts = self._to_utc_iso(now_utc)
        with SQLiteDatabase.write_session(self._engine) as session:
            row = session.get(TrainingJobRecordORM, job_id)
            if row is None:
                raise ValueError(f"训练任务不存在：job_id={job_id}")
            if row.status in ("succeeded", "failed"):
                raise RuntimeError(f"训练任务已处于终态（{row.status}），禁止重复执行：job_id={job_id}")
            if row.status == "running":
                if expected_updated_at is None:
                    raise RuntimeError(f"训练任务已在运行中，缺少一次性领取令牌，禁止重复领取：job_id={job_id}")
                if row.pid != pid:
                    raise RuntimeError(f"训练任务正由其他进程持有（pid={row.pid}），拒绝覆盖：job_id={job_id}")
                if row.updated_at_utc != self._to_utc_iso(expected_updated_at):
                    raise RuntimeError(f"训练任务领取令牌已消费或失效，拒绝继续执行：job_id={job_id}")
                # 严格单调推进令牌时间，确保同一令牌只能被消费一次
                prev_dt = self._parse_utc(row.updated_at_utc)
                next_dt = now_utc if now_utc > prev_dt else prev_dt + timedelta(microseconds=1)
                row.progress = max(row.progress, 0.1)
                row.updated_at_utc = self._to_utc_iso(next_dt)
                session.flush()
                return self._row_to_job(row)
            other_running = session.execute(
                select(TrainingJobRecordORM.job_id)
                .where(TrainingJobRecordORM.status == "running", TrainingJobRecordORM.job_id != job_id)
                .limit(1)
            ).scalar_one_or_none()
            if other_running is not None:
                raise ActiveTrainingJobConflictError(
                    f"当前已有运行中的黄金联合研究任务（{other_running}），单并发限制拒绝执行"
                )
            row.status = "running"
            row.progress = max(row.progress, 0.1)
            row.pid = pid
            row.updated_at_utc = ts
            session.flush()
            return self._row_to_job(row)

    def complete_training_job(
        self,
        job_id: str,
        *,
        candidate: ModelRegistryEntry,
        manifest: GoldUnifiedManifest,
        expected_pid: int | None = None,
        expected_updated_at: datetime | None = None,
        now: datetime | None = None,
    ) -> TrainingJobEntry:
        """在同一个 SQLite 写事务中核验任务所有权、登记 Candidate、写入结果并变更为 succeeded。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        result_json = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False)
        with SQLiteDatabase.write_session(self._engine) as session:
            row = session.get(TrainingJobRecordORM, job_id)
            if row is None:
                raise ValueError(f"训练任务不存在：job_id={job_id}")
            if row.status != "running":
                raise RuntimeError(f"训练任务状态已变为 {row.status}，所有权失效，拒绝写入完成结果：job_id={job_id}")
            if expected_pid is not None and row.pid != expected_pid:
                raise RuntimeError(f"训练任务执行进程已变更（{row.pid} != {expected_pid}），拒绝写入完成结果")
            if expected_updated_at is not None and row.updated_at_utc != self._to_utc_iso(expected_updated_at):
                raise RuntimeError(f"训练任务领取令牌已失效，拒绝覆盖终态：job_id={job_id}")
            ModelRegistryRepository.upsert_in_session(session, candidate)
            row.status = "succeeded"
            row.progress = 1.0
            row.artifact_dir = candidate.artifact_dir
            row.result_json = result_json
            row.error = None
            row.updated_at_utc = ts
            session.flush()
            return self._row_to_job(row)

    def fail_training_job(
        self,
        job_id: str,
        *,
        error: str,
        expected_pid: int | None = None,
        expected_updated_at: datetime | None = None,
        now: datetime | None = None,
    ) -> TrainingJobEntry | None:
        """仅在任务仍由本次领取处于 running 状态时变更为 failed，避免旧执行者覆盖终态。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        with SQLiteDatabase.write_session(self._engine) as session:
            row = session.get(TrainingJobRecordORM, job_id)
            if row is None or row.status != "running":
                return None
            if expected_pid is not None and row.pid != expected_pid:
                return None
            if expected_updated_at is not None and row.updated_at_utc != self._to_utc_iso(expected_updated_at):
                return None
            row.status = "failed"
            row.error = error
            row.updated_at_utc = ts
            session.flush()
            return self._row_to_job(row)

    def has_registered_model(self, model_id: str) -> bool:
        """判断指定版本 ID 是否已在模型注册表中存在记录。"""
        with Session(self._engine) as session:
            return session.get(ModelRegistryRecord, model_id) is not None

    def recover_stale_running_job_entries(
        self,
        *,
        current_pid: int | None = None,
        reason: str = "进程重启或异常退出导致运行中任务中断，已自动回收为失败态",
        now: datetime | None = None,
    ) -> list[TrainingJobEntry]:
        """回收历史遗留的 running 僵尸任务并返回被回收条目列表。"""
        ts = self._to_utc_iso(now or datetime.now(UTC))
        with SQLiteDatabase.write_session(self._engine) as session:
            rows = (
                session.execute(select(TrainingJobRecordORM).where(TrainingJobRecordORM.status == "running"))
                .scalars()
                .all()
            )
            recovered: list[TrainingJobEntry] = []
            for row in rows:
                if current_pid is not None and row.pid == current_pid:
                    continue
                row.status = "failed"
                row.error = reason
                row.updated_at_utc = ts
                recovered.append(self._row_to_job(row))
            session.flush()
            return recovered

    def recover_stale_running_jobs(
        self,
        *,
        current_pid: int | None = None,
        reason: str = "进程重启或异常退出导致运行中任务中断，已自动回收为失败态",
        now: datetime | None = None,
    ) -> int:
        """回收历史遗留的 running 僵尸任务，防止单并发槽位永久卡死。"""
        return len(self.recover_stale_running_job_entries(current_pid=current_pid, reason=reason, now=now))
