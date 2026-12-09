"""纯 SQLite 模型注册表与消融实验记录仓储。

统一管理模型版本、底座血缘、产物校验和、Champion/Challenger 原子切换与回滚。
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from sqlalchemy import desc, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from src.commons.logging import LogManager
from src.contracts.domains.model_registry import ExperimentRunEntry, ModelRegistryEntry
from src.contracts.enums.trading import ModelStage
from src.repositories.database import ExperimentRunRecord, ModelRegistryRecord, SQLiteDatabase

logger = LogManager.get_logger(__name__)

ModelFamily = Literal["timesfm", "kronos", "hmm", "fusion_lgb", "qlib", "lightgbm", "gold_unified"]


@dataclass(frozen=True)
class ModelStageState:
    """模型版本阶段与更新时间快照，用于发布失败时的精确补偿恢复。"""

    model_id: str
    stage: ModelStage
    updated_at: datetime


@dataclass(frozen=True)
class StageTransitionRecord:
    """单次 SQLite 阶段切换事务的精确前后状态记录。"""

    entry: ModelRegistryEntry
    changed: bool
    previous_states: list[ModelStageState]
    committed_states: list[ModelStageState]


@LogManager.trace_class
class ModelRegistryRepository:
    """基于 SQLite 的模型注册表与消融实验仓储。"""

    def __init__(self, database_path: str | Path, *, read_only: bool = False) -> None:
        self._path = Path(database_path)
        self._engine = (
            SQLiteDatabase.create_readonly_engine_for_path(self._path)
            if read_only
            else SQLiteDatabase.create_engine_for_path(self._path)
        )

    @staticmethod
    def _to_utc_iso(dt: datetime) -> str:
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        return utc_dt.isoformat()

    @staticmethod
    def _parse_utc(raw: str) -> datetime:
        parsed = datetime.fromisoformat(raw)
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    @classmethod
    def _row_to_entry(cls, row: ModelRegistryRecord) -> ModelRegistryEntry:
        return ModelRegistryEntry(
            model_id=row.model_id,
            family=row.family,  # type: ignore[arg-type]
            instrument_id=row.instrument_id,
            artifact_dir=row.artifact_dir,
            checksum_sha256=row.checksum_sha256,
            parent_model_ids=list(json.loads(row.parent_model_ids_json)),
            data_cutoff_at=cls._parse_utc(row.data_cutoff_utc) if row.data_cutoff_utc else None,
            calibrated_until=cls._parse_utc(row.calibrated_until_utc) if row.calibrated_until_utc else None,
            metrics=dict(json.loads(row.metrics_json)),
            stage=ModelStage(row.stage),
            created_at=cls._parse_utc(row.created_at_utc),
            updated_at=cls._parse_utc(row.updated_at_utc),
        )

    @classmethod
    def _row_to_experiment(cls, row: ExperimentRunRecord) -> ExperimentRunEntry:
        return ExperimentRunEntry(
            run_id=row.run_id,
            experiment_code=row.experiment_code,
            backend=row.backend,
            instrument_id=row.instrument_id,
            metrics=dict(json.loads(row.metrics_json)),
            notes=row.notes,
            created_at=cls._parse_utc(row.created_at_utc),
        )

    @staticmethod
    def _scope_instrument_ids(instrument_id: str, instrument_ids: Sequence[str] | None) -> tuple[str, ...]:
        if not instrument_ids:
            return (instrument_id,)
        return tuple(dict.fromkeys([instrument_id, *instrument_ids]))

    @classmethod
    def _row_to_stage_state(cls, row: ModelRegistryRecord) -> ModelStageState:
        return ModelStageState(
            model_id=row.model_id,
            stage=ModelStage(row.stage),
            updated_at=cls._parse_utc(row.updated_at_utc),
        )

    @classmethod
    def upsert_in_session(cls, session: Session, entry: ModelRegistryEntry) -> None:
        """在既有 SQLite 写事务中复用统一字段映射登记或更新模型版本元数据。"""
        stmt = insert(ModelRegistryRecord).values(
            model_id=entry.model_id,
            family=entry.family,
            instrument_id=entry.instrument_id,
            artifact_dir=entry.artifact_dir,
            checksum_sha256=entry.checksum_sha256,
            parent_model_ids_json=json.dumps(entry.parent_model_ids, ensure_ascii=False),
            data_cutoff_utc=cls._to_utc_iso(entry.data_cutoff_at) if entry.data_cutoff_at else None,
            calibrated_until_utc=cls._to_utc_iso(entry.calibrated_until) if entry.calibrated_until else None,
            metrics_json=json.dumps(entry.metrics, ensure_ascii=False),
            stage=entry.stage.value,
            created_at_utc=cls._to_utc_iso(entry.created_at),
            updated_at_utc=cls._to_utc_iso(entry.updated_at),
        )
        session.execute(
            stmt.on_conflict_do_update(
                index_elements=[ModelRegistryRecord.model_id],
                set_={
                    "artifact_dir": stmt.excluded.artifact_dir,
                    "checksum_sha256": stmt.excluded.checksum_sha256,
                    "parent_model_ids_json": stmt.excluded.parent_model_ids_json,
                    "data_cutoff_utc": stmt.excluded.data_cutoff_utc,
                    "calibrated_until_utc": stmt.excluded.calibrated_until_utc,
                    "metrics_json": stmt.excluded.metrics_json,
                    "stage": stmt.excluded.stage,
                    "updated_at_utc": stmt.excluded.updated_at_utc,
                },
            )
        )

    def register(self, entry: ModelRegistryEntry) -> ModelRegistryEntry:
        """注册或更新模型版本元数据。"""
        with SQLiteDatabase.write_session(self._engine) as session:
            self.upsert_in_session(session, entry)
        return entry

    def get(self, model_id: str) -> ModelRegistryEntry | None:
        """按唯一模型标识查询注册条目。"""
        with Session(self._engine) as session:
            row = session.get(ModelRegistryRecord, model_id)
        return self._row_to_entry(row) if row is not None else None

    def get_champion(
        self,
        family: ModelFamily,
        instrument_id: str = "ALL",
        *,
        instrument_ids: Sequence[str] | None = None,
    ) -> ModelRegistryEntry | None:
        """查询指定模型家族与标的（含历史别名组）当前生效的最新 Champion 模型。"""
        scope_ids = self._scope_instrument_ids(instrument_id, instrument_ids)
        with Session(self._engine) as session:
            row = session.execute(
                select(ModelRegistryRecord)
                .where(
                    ModelRegistryRecord.family == family,
                    ModelRegistryRecord.instrument_id.in_(scope_ids),
                    ModelRegistryRecord.stage == ModelStage.CHAMPION.value,
                )
                .order_by(desc(ModelRegistryRecord.updated_at_utc), desc(ModelRegistryRecord.model_id))
                .limit(1)
            ).scalar_one_or_none()
        return self._row_to_entry(row) if row is not None else None

    def get_latest_rollback(
        self,
        family: ModelFamily,
        instrument_id: str = "ALL",
        *,
        instrument_ids: Sequence[str] | None = None,
    ) -> ModelRegistryEntry | None:
        """先按阶段过滤再查询指定家族与别名组最新的 Rollback 版本，避免被大量 Candidate 挤出。"""
        scope_ids = self._scope_instrument_ids(instrument_id, instrument_ids)
        with Session(self._engine) as session:
            row = session.execute(
                select(ModelRegistryRecord)
                .where(
                    ModelRegistryRecord.family == family,
                    ModelRegistryRecord.instrument_id.in_(scope_ids),
                    ModelRegistryRecord.stage == ModelStage.ROLLBACK.value,
                )
                .order_by(desc(ModelRegistryRecord.updated_at_utc), desc(ModelRegistryRecord.model_id))
                .limit(1)
            ).scalar_one_or_none()
        return self._row_to_entry(row) if row is not None else None

    def list_champions(self, family: ModelFamily) -> list[ModelRegistryEntry]:
        """按阶段过滤枚举指定家族全部 Champion 记录（按更新时间倒序），不受 Candidate 数量影响。"""
        with Session(self._engine) as session:
            rows = (
                session.execute(
                    select(ModelRegistryRecord)
                    .where(
                        ModelRegistryRecord.family == family,
                        ModelRegistryRecord.stage == ModelStage.CHAMPION.value,
                    )
                    .order_by(desc(ModelRegistryRecord.updated_at_utc), desc(ModelRegistryRecord.model_id))
                )
                .scalars()
                .all()
            )
        return [self._row_to_entry(row) for row in rows]

    def promote(
        self,
        model_id: str,
        *,
        now: datetime | None = None,
        instrument_ids: Sequence[str] | None = None,
        transition_out: list[StageTransitionRecord] | None = None,
    ) -> ModelRegistryEntry:
        """单事务捕获受影响行并将指定模型晋升为 Champion，原 Champion 标记为 Rollback。"""
        now_iso = self._to_utc_iso(now or datetime.now(UTC))
        with SQLiteDatabase.write_session(self._engine) as session:
            target = session.get(ModelRegistryRecord, model_id)
            if target is None:
                raise ValueError(f"模型注册表中不存在 model_id={model_id}")
            scope_ids = self._scope_instrument_ids(target.instrument_id, instrument_ids)
            active_rows = (
                session.execute(
                    select(ModelRegistryRecord).where(
                        ModelRegistryRecord.family == target.family,
                        ModelRegistryRecord.instrument_id.in_(scope_ids),
                        ModelRegistryRecord.stage.in_([ModelStage.CHAMPION.value, ModelStage.ROLLBACK.value]),
                    )
                )
                .scalars()
                .all()
            )
            other_champions = [
                row for row in active_rows if row.model_id != model_id and row.stage == ModelStage.CHAMPION.value
            ]
            # 目标已是唯一 Champion 时幂等返回，避免重复晋升误归档唯一可回滚版本
            if target.stage == ModelStage.CHAMPION.value and not other_champions:
                entry = self._row_to_entry(target)
                if transition_out is not None:
                    transition_out.append(
                        StageTransitionRecord(entry=entry, changed=False, previous_states=[], committed_states=[])
                    )
                return entry

            affected_map: dict[str, ModelRegistryRecord] = {row.model_id: row for row in active_rows}
            affected_map[target.model_id] = target
            previous_states = [self._row_to_stage_state(row) for row in affected_map.values()]

            for row in affected_map.values():
                if row.model_id == model_id:
                    continue
                if row.stage == ModelStage.ROLLBACK.value:
                    row.stage = ModelStage.ARCHIVED.value
                    row.updated_at_utc = now_iso
                elif row.stage == ModelStage.CHAMPION.value:
                    row.stage = ModelStage.ROLLBACK.value
                    row.updated_at_utc = now_iso
            target.stage = ModelStage.CHAMPION.value
            target.updated_at_utc = now_iso
            session.flush()

            committed_states = [self._row_to_stage_state(row) for row in affected_map.values()]
            entry = self._row_to_entry(target)
            if transition_out is not None:
                transition_out.append(
                    StageTransitionRecord(
                        entry=entry,
                        changed=True,
                        previous_states=previous_states,
                        committed_states=committed_states,
                    )
                )
            return entry

    def rollback(
        self,
        family: ModelFamily,
        instrument_id: str = "ALL",
        *,
        expected_model_id: str | None = None,
        instrument_ids: Sequence[str] | None = None,
        now: datetime | None = None,
        transition_out: list[StageTransitionRecord] | None = None,
    ) -> ModelRegistryEntry:
        """单事务捕获受影响行并将前任 Rollback 版本恢复为 Champion，当前 Champion 降级为 Archived。"""
        now_iso = self._to_utc_iso(now or datetime.now(UTC))
        scope_ids = self._scope_instrument_ids(instrument_id, instrument_ids)
        with SQLiteDatabase.write_session(self._engine) as session:
            query = select(ModelRegistryRecord).where(
                ModelRegistryRecord.family == family,
                ModelRegistryRecord.instrument_id.in_(scope_ids),
                ModelRegistryRecord.stage == ModelStage.ROLLBACK.value,
            )
            if expected_model_id is not None:
                query = query.where(ModelRegistryRecord.model_id == expected_model_id)
            prev = session.execute(
                query.order_by(desc(ModelRegistryRecord.updated_at_utc), desc(ModelRegistryRecord.model_id)).limit(1)
            ).scalar_one_or_none()
            if prev is None:
                if expected_model_id is not None:
                    raise ValueError(
                        f"回滚目标已变更或不再处于 rollback 阶段：model_id={expected_model_id}, "
                        f"family={family}, instrument_id={instrument_id}"
                    )
                raise ValueError(f"未找到可回滚版本：family={family}, instrument_id={instrument_id}")

            active_rows = (
                session.execute(
                    select(ModelRegistryRecord).where(
                        ModelRegistryRecord.family == family,
                        ModelRegistryRecord.instrument_id.in_(scope_ids),
                        ModelRegistryRecord.stage.in_([ModelStage.CHAMPION.value, ModelStage.ROLLBACK.value]),
                    )
                )
                .scalars()
                .all()
            )
            champion_rows = [row for row in active_rows if row.stage == ModelStage.CHAMPION.value]
            mutated_map: dict[str, ModelRegistryRecord] = {row.model_id: row for row in champion_rows}
            mutated_map[prev.model_id] = prev
            previous_states = [self._row_to_stage_state(row) for row in mutated_map.values()]

            for row in champion_rows:
                row.stage = ModelStage.ARCHIVED.value
                row.updated_at_utc = now_iso
            prev.stage = ModelStage.CHAMPION.value
            prev.updated_at_utc = now_iso
            session.flush()

            # committed_states 包含别名组内全部活动版本（含未改动的存量别名 Rollback），用于精确识别真正并发变更
            committed_map: dict[str, ModelRegistryRecord] = {row.model_id: row for row in active_rows}
            committed_map.update(mutated_map)
            committed_states = [self._row_to_stage_state(row) for row in committed_map.values()]
            entry = self._row_to_entry(prev)
            if transition_out is not None:
                transition_out.append(
                    StageTransitionRecord(
                        entry=entry,
                        changed=True,
                        previous_states=previous_states,
                        committed_states=committed_states,
                    )
                )
            return entry

    def restore_stage_states(
        self,
        previous_states: Sequence[ModelStageState],
        *,
        expected_committed: Sequence[ModelStageState] | None = None,
        family: ModelFamily | None = None,
        instrument_ids: Sequence[str] | None = None,
    ) -> None:
        """在单写事务内核对完整受影响版本集合、阶段与更新时间后，精确恢复原状态。"""
        if not previous_states:
            return
        expected_map = {state.model_id: state for state in (expected_committed or ())}
        with SQLiteDatabase.write_session(self._engine) as session:
            if family is not None and instrument_ids:
                current_active = (
                    session.execute(
                        select(ModelRegistryRecord).where(
                            ModelRegistryRecord.family == family,
                            ModelRegistryRecord.instrument_id.in_(tuple(instrument_ids)),
                            ModelRegistryRecord.stage.in_([ModelStage.CHAMPION.value, ModelStage.ROLLBACK.value]),
                        )
                    )
                    .scalars()
                    .all()
                )
                allowed_ids = set(expected_map) if expected_map else {state.model_id for state in previous_states}
                unexpected = [row.model_id for row in current_active if row.model_id not in allowed_ids]
                if unexpected:
                    raise RuntimeError(
                        f"模型状态补偿失败：存在并发新提交的受影响版本 {unexpected}，拒绝覆盖当前注册表状态"
                    )

            # 校验 committed_states 中的所有版本（含未改动的存量别名 Rollback）均未发生并发变更
            for exp in expected_committed or ():
                exp_row = session.get(ModelRegistryRecord, exp.model_id)
                if exp_row is None:
                    raise RuntimeError(f"模型状态补偿失败：未找到版本 {exp.model_id}")
                exp_ts = self._to_utc_iso(exp.updated_at)
                if exp_row.stage != exp.stage.value or exp_row.updated_at_utc != exp_ts:
                    raise RuntimeError(
                        f"模型状态补偿失败：版本 {exp.model_id} 当前状态为 "
                        f"({exp_row.stage}, {exp_row.updated_at_utc})，与预期 ({exp.stage.value}, {exp_ts}) 不一致"
                    )

            rows_to_restore: list[tuple[ModelRegistryRecord, ModelStageState]] = []
            for state in previous_states:
                row = session.get(ModelRegistryRecord, state.model_id)
                if row is None:
                    raise RuntimeError(f"模型状态补偿失败：未找到版本 {state.model_id}")
                rows_to_restore.append((row, state))
            for row, state in rows_to_restore:
                row.stage = state.stage.value
                row.updated_at_utc = self._to_utc_iso(state.updated_at)
            session.flush()

    def list_models(
        self,
        *,
        family: ModelFamily | None = None,
        instrument_id: str | None = None,
        instrument_ids: Sequence[str] | None = None,
        stage: ModelStage | None = None,
        limit: int = 100,
    ) -> list[ModelRegistryEntry]:
        """按更新时间倒序查询模型注册列表。"""
        query = (
            select(ModelRegistryRecord)
            .order_by(desc(ModelRegistryRecord.updated_at_utc), desc(ModelRegistryRecord.model_id))
            .limit(max(1, limit))
        )
        if family is not None:
            query = query.where(ModelRegistryRecord.family == family)
        if instrument_ids:
            query = query.where(ModelRegistryRecord.instrument_id.in_(tuple(instrument_ids)))
        elif instrument_id is not None:
            query = query.where(ModelRegistryRecord.instrument_id == instrument_id)
        if stage is not None:
            query = query.where(ModelRegistryRecord.stage == stage.value)
        with Session(self._engine) as session:
            rows = session.execute(query).scalars().all()
        return [self._row_to_entry(row) for row in rows]

    def record_experiment(self, entry: ExperimentRunEntry) -> ExperimentRunEntry:
        """记录一条消融或滚动验证实验结果到 SQLite。"""
        stmt = insert(ExperimentRunRecord).values(
            run_id=entry.run_id,
            experiment_code=entry.experiment_code,
            backend=entry.backend,
            instrument_id=entry.instrument_id,
            metrics_json=json.dumps(entry.metrics, ensure_ascii=False),
            notes=entry.notes,
            created_at_utc=self._to_utc_iso(entry.created_at),
        )
        with SQLiteDatabase.write_session(self._engine) as session:
            session.execute(
                stmt.on_conflict_do_update(
                    index_elements=[ExperimentRunRecord.run_id],
                    set_={
                        "metrics_json": stmt.excluded.metrics_json,
                        "notes": stmt.excluded.notes,
                    },
                )
            )
        return entry

    def list_experiments(
        self,
        *,
        instrument_id: str | None = None,
        experiment_code: str | None = None,
        limit: int = 100,
    ) -> list[ExperimentRunEntry]:
        """按时间倒序查询已记录的消融实验。"""
        query = select(ExperimentRunRecord).order_by(desc(ExperimentRunRecord.created_at_utc)).limit(max(1, limit))
        if instrument_id is not None:
            query = query.where(ExperimentRunRecord.instrument_id == instrument_id)
        if experiment_code is not None:
            query = query.where(ExperimentRunRecord.experiment_code == experiment_code)
        with Session(self._engine) as session:
            rows = session.execute(query).scalars().all()
        return [self._row_to_experiment(row) for row in rows]
