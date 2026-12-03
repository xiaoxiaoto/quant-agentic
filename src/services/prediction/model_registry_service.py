"""SQLite 模型注册加载、底座血缘强绑定与分级热切换服务。

- 轻量热切换（fusion_lgb / hmm）：预热校验 + 冒烟推理后在互斥锁下原子替换运行期引用；
- 重底座切换（timesfm / kronos 变更）：锁内暂停开仓 → 卸载旧权重并回收内存 → 加载新底座 + 冒烟校验，
  任一步失败自动恢复旧版本，避免双份大模型驻留导致本地 OOM。
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any

from src.agents.fusion import FusionModelAgent
from src.agents.gold_unified import GoldUnifiedAgent
from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import NetReturnModelProtocol
from src.contracts.domains.gold_unified import UnifiedFeatureSnapshot
from src.contracts.domains.model_registry import ExperimentRunEntry, ModelRegistryEntry
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.model_registry import (
    ModelFamily,
    ModelRegistryRepository,
    StageTransitionRecord,
)

logger = LogManager.get_logger(__name__)


@dataclass(frozen=True)
class _PreparedEntry:
    """预加载与校验完成、尚未发布到运行期的模型切换包。"""

    entry: ModelRegistryEntry
    fusion: FusionModelAgent | None
    hmm: HMMRegimeAgent | None
    hmm_model_id: str | None
    gold_unified: GoldUnifiedAgent | None
    heavy_parents: list[ModelRegistryEntry]
    heavy_changed: bool


@LogManager.trace_class
class ModelRegistryService:
    """管理训练后模型的安全加载、底座血缘校验、热切换与一键回滚。"""

    def __init__(
        self,
        registry: ModelRegistryRepository,
        *,
        primary_instrument_id: str | None = None,
        normalize_instrument_id: Callable[[str], str] | None = None,
        resolve_instrument_aliases: Callable[[str], tuple[str, ...]] | None = None,
        on_swap_predictor: Callable[[NetReturnModelProtocol], None] | None = None,
        on_swap_hmm: Callable[[HMMRegimeAgent], None] | None = None,
        on_swap_gold_unified: Callable[[GoldUnifiedAgent], None] | None = None,
        on_swap_instrument_predictor: Callable[[str, NetReturnModelProtocol], None] | None = None,
        on_swap_instrument_hmm: Callable[[str, HMMRegimeAgent], None] | None = None,
        on_swap_instrument_hmm_version: Callable[[str, HMMRegimeAgent, str], None] | None = None,
        on_sync_instrument_hmm: Callable[
            [str, ModelRegistryEntry, HMMRegimeAgent | None, str | None],
            None,
        ]
        | None = None,
        on_validate_entry: Callable[[ModelRegistryEntry, FusionModelAgent | HMMRegimeAgent | GoldUnifiedAgent], None]
        | None = None,
        on_reload_backbone: Callable[[list[ModelRegistryEntry]], None] | None = None,
        on_pause_entries: Callable[[bool], None] | None = None,
        get_primary_serving: Callable[[], tuple[ModelFamily | None, str | None]] | None = None,
        get_active_model: Callable[[ModelFamily, str], str | None] | None = None,
        capture_runtime_state: Callable[[ModelFamily, str], Any] | None = None,
        restore_runtime_state: Callable[[ModelFamily, str, Any], None] | None = None,
    ) -> None:
        self._registry = registry
        self._lock = RLock()
        self._primary_instrument_id = primary_instrument_id
        self._normalize_instrument_id = normalize_instrument_id
        self._resolve_instrument_aliases = resolve_instrument_aliases
        self._on_swap_predictor = on_swap_predictor
        self._on_swap_hmm = on_swap_hmm
        self._on_swap_gold_unified = on_swap_gold_unified
        self._on_swap_instrument_predictor = on_swap_instrument_predictor
        self._on_swap_instrument_hmm = on_swap_instrument_hmm
        self._on_swap_instrument_hmm_version = on_swap_instrument_hmm_version
        self._on_sync_instrument_hmm = on_sync_instrument_hmm
        self._on_validate_entry = on_validate_entry
        self._on_reload_backbone = on_reload_backbone
        self._on_pause_entries = on_pause_entries
        self._get_primary_serving = get_primary_serving
        self._get_active_model = get_active_model
        self._capture_runtime_state = capture_runtime_state
        self._restore_runtime_state = restore_runtime_state
        self._active_fusion_id: str | None = None
        self._active_gold_unified_id: str | None = None
        self._active_serving_family: ModelFamily | None = None
        self._active_serving_model_id: str | None = None
        self._active_parent_ids: list[str] = []
        self._active_fusion_by_instrument: dict[str, str] = {}
        self._active_hmm_by_instrument: dict[str, str] = {}
        self._active_parents_by_instrument: dict[str, list[str]] = {}

    def _canonical_instrument(self, instrument_id: str) -> str:
        if self._normalize_instrument_id is not None:
            return self._normalize_instrument_id(instrument_id)
        return instrument_id

    def _instrument_aliases(self, instrument_id: str) -> tuple[str, ...]:
        if self._resolve_instrument_aliases is not None:
            return self._resolve_instrument_aliases(instrument_id)
        return (instrument_id,)

    @staticmethod
    def _smoke_test_fusion(agent: FusionModelAgent) -> None:
        info = agent.get_model_info()
        horizons = info.get("horizons")
        if not isinstance(horizons, list) or not horizons:
            raise ValueError("融合模型冒烟测试失败：缺少可用持有期")
        first_horizon = horizons[0] if isinstance(horizons[0], HoldingPeriod) else HoldingPeriod(str(horizons[0]))
        pred = agent.predict_from_factors({}, first_horizon)
        if not (-10.0 < pred.expected_net_return < 10.0):
            raise ValueError("融合模型冒烟测试输出超出合理数值范围")

    @staticmethod
    def _smoke_test_gold_unified(agent: GoldUnifiedAgent) -> None:
        manifest = agent.manifest
        if not manifest.horizons:
            raise ValueError("黄金联合模型冒烟测试失败：缺少可用持有期")
        now = datetime.now(UTC)
        snap = UnifiedFeatureSnapshot(
            snapshot_key=f"smoke|{manifest.version_id}",
            instrument_id=manifest.target_instruments[0] if manifest.target_instruments else "XAUUSD",
            decision_at=now,
            feature_version=manifest.feature_version,
            available_at=now,
            features={},
            missing_mask={"target": False},
        )
        resp = agent.predict_unified(snap)
        if not resp.forecasts:
            raise ValueError("黄金联合模型冒烟测试失败：无预测输出")
        for fc in resp.forecasts:
            if not (-10.0 < fc.expected_return < 10.0):
                raise ValueError("黄金联合模型冒烟测试输出超出合理数值范围")

    def _resolve_parents(self, entry: ModelRegistryEntry) -> list[ModelRegistryEntry]:
        parents: list[ModelRegistryEntry] = []
        for parent_id in entry.parent_model_ids:
            parent = self._registry.get(parent_id)
            if parent is None:
                raise ValueError(f"融合模型 {entry.model_id} 依赖的上游底座 {parent_id} 未在注册表中登记")
            parents.append(parent)
        return parents

    def _prepare_entry(self, entry: ModelRegistryEntry) -> _PreparedEntry:
        """预加载产物、校验 SHA256、执行冒烟测试与业务兼容性校验，不修改运行期引用。"""
        artifact_path = Path(entry.artifact_dir)
        if not artifact_path.is_dir():
            raise ValueError(f"模型产物目录不存在：{artifact_path}")

        if entry.family == "hmm":
            hmm_agent = HMMRegimeAgent.load(artifact_path)
            if self._on_validate_entry is not None:
                self._on_validate_entry(entry, hmm_agent)
            return _PreparedEntry(
                entry=entry,
                fusion=None,
                hmm=hmm_agent,
                hmm_model_id=entry.model_id,
                gold_unified=None,
                heavy_parents=[],
                heavy_changed=False,
            )

        if entry.family == "gold_unified":
            unified_agent = GoldUnifiedAgent(artifact_path, verify_checksum=True)
            self._smoke_test_gold_unified(unified_agent)
            if self._on_validate_entry is not None:
                self._on_validate_entry(entry, unified_agent)
            return _PreparedEntry(
                entry=entry,
                fusion=None,
                hmm=None,
                hmm_model_id=None,
                gold_unified=unified_agent,
                heavy_parents=[],
                heavy_changed=False,
            )

        if entry.family != "fusion_lgb":
            raise ValueError(f"当前热切换服务暂不支持直接切换模型家族：{entry.family}")

        parents = self._resolve_parents(entry)
        heavy_parents = [p for p in parents if p.family in {"timesfm", "kronos"}]
        hmm_parents = [p for p in parents if p.family == "hmm"]
        canonical_inst = self._canonical_instrument(entry.instrument_id)
        prev_parents = self._active_parents_by_instrument.get(canonical_inst, self._active_parent_ids)
        heavy_changed = [p.model_id for p in heavy_parents] != [
            pid for pid in prev_parents if pid.startswith(("timesfm_", "kronos_"))
        ]

        new_fusion = FusionModelAgent(artifact_path, verify_checksum=True)
        self._smoke_test_fusion(new_fusion)
        if self._on_validate_entry is not None:
            self._on_validate_entry(entry, new_fusion)
        new_hmm = HMMRegimeAgent.load(hmm_parents[0].artifact_dir) if hmm_parents else None
        hmm_model_id = hmm_parents[0].model_id if hmm_parents else None
        return _PreparedEntry(
            entry=entry,
            fusion=new_fusion,
            hmm=new_hmm,
            hmm_model_id=hmm_model_id,
            gold_unified=None,
            heavy_parents=heavy_parents,
            heavy_changed=heavy_changed,
        )

    def _publish_prepared(self, prepared: _PreparedEntry) -> dict[str, Any]:
        """在 SQLite 状态提交成功后，将预加载产物原子发布至运行期引用。"""
        entry = prepared.entry
        canonical_inst = self._canonical_instrument(entry.instrument_id)
        if entry.family == "hmm":
            assert prepared.hmm is not None
            hmm_id = prepared.hmm_model_id or entry.model_id
            if self._on_swap_instrument_hmm_version is not None:
                self._on_swap_instrument_hmm_version(entry.instrument_id, prepared.hmm, hmm_id)
            elif self._on_swap_instrument_hmm is not None:
                self._on_swap_instrument_hmm(entry.instrument_id, prepared.hmm)
            elif self._on_swap_hmm is not None:
                self._on_swap_hmm(prepared.hmm)
            self._active_hmm_by_instrument[canonical_inst] = hmm_id
            return {
                "model_id": entry.model_id,
                "family": "hmm",
                "instrument_id": entry.instrument_id,
                "swap_mode": "lightweight",
            }

        if entry.family == "gold_unified":
            assert prepared.gold_unified is not None
            if self._on_swap_gold_unified is not None:
                self._on_swap_gold_unified(prepared.gold_unified)
            elif self._on_swap_predictor is not None:
                self._on_swap_predictor(prepared.gold_unified)
            self._active_gold_unified_id = entry.model_id
            self._active_serving_family = "gold_unified"
            self._active_serving_model_id = entry.model_id
            return {
                "model_id": entry.model_id,
                "family": "gold_unified",
                "instrument_id": entry.instrument_id,
                "swap_mode": "lightweight",
            }

        assert prepared.fusion is not None
        swap_mode = "lightweight"
        if prepared.heavy_changed and self._on_reload_backbone is not None:
            swap_mode = "backbone_reload"
            if self._on_pause_entries is not None:
                self._on_pause_entries(True)
            try:
                gc.collect()
                self._on_reload_backbone(prepared.heavy_parents)
            finally:
                if self._on_pause_entries is not None:
                    self._on_pause_entries(False)

        if self._on_sync_instrument_hmm is not None:
            self._on_sync_instrument_hmm(entry.instrument_id, entry, prepared.hmm, prepared.hmm_model_id)
        elif prepared.hmm is not None:
            if self._on_swap_instrument_hmm_version is not None and prepared.hmm_model_id is not None:
                self._on_swap_instrument_hmm_version(entry.instrument_id, prepared.hmm, prepared.hmm_model_id)
            elif self._on_swap_instrument_hmm is not None:
                self._on_swap_instrument_hmm(entry.instrument_id, prepared.hmm)
            elif self._on_swap_hmm is not None:
                self._on_swap_hmm(prepared.hmm)
        if prepared.hmm is not None and prepared.hmm_model_id is not None:
            self._active_hmm_by_instrument[canonical_inst] = prepared.hmm_model_id

        if self._on_swap_instrument_predictor is not None:
            self._on_swap_instrument_predictor(entry.instrument_id, prepared.fusion)
        elif self._on_swap_predictor is not None:
            self._on_swap_predictor(prepared.fusion)

        self._active_fusion_by_instrument[canonical_inst] = entry.model_id
        self._active_parents_by_instrument[canonical_inst] = list(entry.parent_model_ids)
        is_primary = self._primary_instrument_id is None or canonical_inst == self._primary_instrument_id
        if is_primary:
            self._active_fusion_id = entry.model_id
            self._active_parent_ids = list(entry.parent_model_ids)
            self._active_serving_family = "fusion_lgb"
            self._active_serving_model_id = entry.model_id
        return {
            "model_id": entry.model_id,
            "family": entry.family,
            "instrument_id": entry.instrument_id,
            "parent_model_ids": list(entry.parent_model_ids),
            "swap_mode": swap_mode,
        }

    def _capture_local_state(self) -> dict[str, Any]:
        return {
            "active_fusion_id": self._active_fusion_id,
            "active_gold_unified_id": self._active_gold_unified_id,
            "active_serving_family": self._active_serving_family,
            "active_serving_model_id": self._active_serving_model_id,
            "active_parent_ids": list(self._active_parent_ids),
            "active_fusion_by_instrument": dict(self._active_fusion_by_instrument),
            "active_hmm_by_instrument": dict(self._active_hmm_by_instrument),
            "active_parents_by_instrument": {k: list(v) for k, v in self._active_parents_by_instrument.items()},
        }

    def _restore_local_state(self, state: dict[str, Any]) -> None:
        self._active_fusion_id = state["active_fusion_id"]
        self._active_gold_unified_id = state["active_gold_unified_id"]
        self._active_serving_family = state["active_serving_family"]
        self._active_serving_model_id = state["active_serving_model_id"]
        self._active_parent_ids = list(state["active_parent_ids"])
        self._active_fusion_by_instrument = dict(state["active_fusion_by_instrument"])
        self._active_hmm_by_instrument = dict(state["active_hmm_by_instrument"])
        self._active_parents_by_instrument = {k: list(v) for k, v in state["active_parents_by_instrument"].items()}

    def _compensate_publish_failure(
        self,
        *,
        family: ModelFamily,
        instrument_id: str,
        instrument_aliases: tuple[str, ...],
        publish_exc: Exception,
        local_state: dict[str, Any],
        runtime_state: Any,
        transition: StageTransitionRecord | None,
    ) -> None:
        """发布失败时恢复运行期引用与 SQLite 阶段时间戳，补偿异常显式上报。"""
        compensation_errors: list[str] = []
        self._restore_local_state(local_state)
        if self._restore_runtime_state is not None:
            try:
                self._restore_runtime_state(family, instrument_id, runtime_state)
            except Exception as rt_exc:
                compensation_errors.append(f"运行期引用恢复失败: {rt_exc}")
        if transition is not None and transition.changed:
            try:
                self._registry.restore_stage_states(
                    transition.previous_states,
                    expected_committed=transition.committed_states,
                    family=family,
                    instrument_ids=instrument_aliases,
                )
            except Exception as db_exc:
                compensation_errors.append(f"注册表状态恢复失败: {db_exc}")
        if compensation_errors:
            raise RuntimeError(
                f"模型发布失败（{publish_exc}），且补偿恢复失败（{'; '.join(compensation_errors)}）"
            ) from publish_exc

    def list_models(
        self,
        *,
        family: ModelFamily | None = None,
        instrument_id: str | None = None,
        limit: int = 100,
    ) -> list[ModelRegistryEntry]:
        """列出 SQLite 中已注册的模型条目。"""
        return self._registry.list_models(family=family, instrument_id=instrument_id, limit=limit)

    def list_experiments(
        self,
        *,
        instrument_id: str | None = None,
        experiment_code: str | None = None,
        limit: int = 100,
    ) -> list[ExperimentRunEntry]:
        """列出 SQLite 中记录的消融实验。"""
        return self._registry.list_experiments(
            instrument_id=instrument_id,
            experiment_code=experiment_code,
            limit=limit,
        )

    def load_champion_bundle(
        self,
        instrument_id: str,
    ) -> tuple[ModelRegistryEntry, FusionModelAgent, HMMRegimeAgent | None] | None:
        """启动期按标的（含历史别名组）从 SQLite 注册表加载并校验当前 Champion 融合模型及其绑定 HMM，不修改激活状态。"""
        aliases = self._instrument_aliases(instrument_id)
        entry = self._registry.get_champion("fusion_lgb", instrument_id, instrument_ids=aliases)
        if entry is None:
            return None
        with self._lock:
            prepared = self._prepare_entry(entry)
            assert prepared.fusion is not None
            return entry, prepared.fusion, prepared.hmm

    def load_champion_hmm(
        self,
        instrument_id: str,
    ) -> tuple[ModelRegistryEntry, HMMRegimeAgent] | None:
        """启动期按标的（含历史别名组）从 SQLite 注册表加载并校验当前 Champion HMM 模型，不修改激活状态。"""
        aliases = self._instrument_aliases(instrument_id)
        entry = self._registry.get_champion("hmm", instrument_id, instrument_ids=aliases)
        if entry is None:
            return None
        with self._lock:
            prepared = self._prepare_entry(entry)
            assert prepared.hmm is not None
            return entry, prepared.hmm

    def load_champion_fusion(self, instrument_id: str) -> FusionModelAgent | None:
        """启动期按标的从 SQLite 注册表加载当前 Champion 融合模型（校验 SHA256）。"""
        bundle = self.load_champion_bundle(instrument_id)
        return bundle[1] if bundle is not None else None

    def load_champion_gold_unified(
        self,
        instrument_id: str = "ALL",
    ) -> tuple[ModelRegistryEntry, GoldUnifiedAgent] | None:
        """启动期从 SQLite 持久化指针加载并校验当前 gold_unified 版本包，不修改激活状态。"""
        entry = self._registry.get_champion("gold_unified", instrument_id)
        if entry is None:
            return None
        with self._lock:
            prepared = self._prepare_entry(entry)
            assert prepared.gold_unified is not None
            return entry, prepared.gold_unified

    def verify_active_version(
        self,
        *,
        family: ModelFamily = "gold_unified",
        instrument_id: str = "ALL",
    ) -> dict[str, Any]:
        """核对 SQLite 持久化目标版本指针与运行期实际生效模型是否一致。"""
        with self._lock:
            aliases = self._instrument_aliases(instrument_id) if family != "gold_unified" else (instrument_id,)
            canonical_inst = self._canonical_instrument(instrument_id)
            champion = self._registry.get_champion(family, instrument_id, instrument_ids=aliases)
            target_id = champion.model_id if champion is not None else None
            if self._get_primary_serving is not None:
                serving_family, serving_model_id = self._get_primary_serving()
            else:
                serving_family, serving_model_id = self._active_serving_family, self._active_serving_model_id

            if self._get_active_model is not None:
                active_id = self._get_active_model(family, instrument_id)
            elif family == "gold_unified":
                active_id = serving_model_id if serving_family == "gold_unified" else None
            elif family == "hmm":
                active_id = self._active_hmm_by_instrument.get(canonical_inst)
            elif family == "fusion_lgb":
                if self._primary_instrument_id is not None and canonical_inst != self._primary_instrument_id:
                    active_id = self._active_fusion_by_instrument.get(canonical_inst)
                elif canonical_inst in self._active_fusion_by_instrument:
                    if self._primary_instrument_id is None and serving_family not in (None, "fusion_lgb"):
                        active_id = None
                    else:
                        active_id = self._active_fusion_by_instrument[canonical_inst]
                else:
                    active_id = self._active_fusion_id if serving_family in (None, "fusion_lgb") else None
            else:
                active_id = None

            if target_id is None and active_id is None:
                status = "unconfigured"
                matched = False
            elif target_id is not None and target_id == active_id:
                status = "active"
                matched = True
            else:
                status = "mismatch"
                matched = False
            return {
                "family": family,
                "instrument_id": instrument_id,
                "target_model_id": target_id,
                "active_model_id": active_id,
                "serving_family": serving_family,
                "serving_model_id": serving_model_id,
                "status": status,
                "matched": matched,
            }

    def promote(self, model_id: str) -> dict[str, Any]:
        """预加载校验 → 单事务提交 SQLite Champion 状态并捕获前后快照 → 原子发布运行期模型。"""
        with self._lock:
            entry = self._registry.get(model_id)
            if entry is None:
                raise ValueError(f"模型注册表中不存在 model_id={model_id}")
            prepared = self._prepare_entry(entry)
            aliases = (
                self._instrument_aliases(entry.instrument_id)
                if entry.family != "gold_unified"
                else (entry.instrument_id,)
            )
            local_state = self._capture_local_state()
            runtime_state = (
                self._capture_runtime_state(entry.family, entry.instrument_id)
                if self._capture_runtime_state is not None
                else None
            )
            transitions: list[StageTransitionRecord] = []
            promoted = self._registry.promote(
                model_id,
                now=datetime.now(UTC),
                instrument_ids=aliases,
                transition_out=transitions,
            )
            transition = transitions[0] if transitions else None
            try:
                result = self._publish_prepared(prepared)
            except Exception as publish_exc:
                self._compensate_publish_failure(
                    family=entry.family,
                    instrument_id=entry.instrument_id,
                    instrument_aliases=aliases,
                    publish_exc=publish_exc,
                    local_state=local_state,
                    runtime_state=runtime_state,
                    transition=transition,
                )
                raise
            result["stage"] = promoted.stage.value
            logger.info(
                "模型晋升 Champion 成功 model_id=%s family=%s instrument=%s",
                model_id,
                entry.family,
                entry.instrument_id,
            )
            return result

    def rollback(self, family: ModelFamily = "fusion_lgb", instrument_id: str = "CZBANK_GOLD") -> dict[str, Any]:
        """预加载校验前任 Rollback 版本 → 单事务提交 SQLite 状态并捕获前后快照 → 原子发布至运行期。"""
        with self._lock:
            aliases = self._instrument_aliases(instrument_id) if family != "gold_unified" else (instrument_id,)
            prev = self._registry.get_latest_rollback(family, instrument_id, instrument_ids=aliases)
            if prev is None:
                raise ValueError(f"未找到可回滚版本：family={family}, instrument_id={instrument_id}")
            prepared = self._prepare_entry(prev)
            local_state = self._capture_local_state()
            runtime_state = (
                self._capture_runtime_state(family, instrument_id) if self._capture_runtime_state is not None else None
            )
            transitions: list[StageTransitionRecord] = []
            restored = self._registry.rollback(
                family,
                instrument_id,
                expected_model_id=prev.model_id,
                instrument_ids=aliases,
                now=datetime.now(UTC),
                transition_out=transitions,
            )
            transition = transitions[0] if transitions else None
            try:
                result = self._publish_prepared(prepared)
            except Exception as publish_exc:
                self._compensate_publish_failure(
                    family=family,
                    instrument_id=instrument_id,
                    instrument_aliases=aliases,
                    publish_exc=publish_exc,
                    local_state=local_state,
                    runtime_state=runtime_state,
                    transition=transition,
                )
                raise
            result["stage"] = restored.stage.value
            logger.info(
                "模型回滚成功 restored_model_id=%s family=%s instrument=%s",
                restored.model_id,
                family,
                instrument_id,
            )
            return result
