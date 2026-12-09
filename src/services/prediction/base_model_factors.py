"""TimesFM / Kronos LoRA 通用底座的选用、校验与严格因果因子生成服务。

融合离线训练、研究复盘与线上推理共用同一套实现，保证因子命名、上下文窗口、
推理步长与随机种子口径完全一致：
- 底座只允许选用已登记、标记为 LoRA 通用底座、且训练数据截止时间不晚于融合训练首样本的版本；
- 每根 K 线只使用其自身及之前的历史作为上下文，推理位置按绝对索引对齐步长；
- 两个大模型串行加载、用完即释放，避免本地同时驻留造成内存溢出。
"""

from __future__ import annotations

import gc
import hashlib
import math
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal, Protocol

import numpy as np

from src.agents.base_artifact import BaseArtifactError, BaseArtifactStore
from src.agents.kronos import KronosAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import KronosPathStats
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import BaseFactorSpec, ModelRegistryEntry
from src.contracts.domains.timesfm_multifactor import TimesFMForecastDistribution
from src.contracts.enums.trading import ModelStage
from src.contracts.exceptions import BaseModelUnavailableError
from src.contracts.schemas.fusion import BaseFactorGroup, FrozenBaseModelEvidence
from src.repositories.model_registry import ModelRegistryRepository

logger = LogManager.get_logger(__name__)

SHARED_BASE_INSTRUMENT = "ALL"

TIMESFM_FACTOR_KEYS: tuple[str, ...] = (
    "timesfm_ret",
    "timesfm_iqr",
    "timesfm_q10",
    "timesfm_q90",
    "timesfm_skew",
    "timesfm_path_min",
)
KRONOS_FACTOR_KEYS: tuple[str, ...] = (
    "kronos_ret",
    "kronos_std",
    "kronos_mfe",
    "kronos_mae",
    "kronos_range",
    "kronos_up_prob",
)
BASE_FACTOR_KEYS: tuple[str, ...] = TIMESFM_FACTOR_KEYS + KRONOS_FACTOR_KEYS

FactorRow = dict[str, float | None]


class TimesFMForecaster(Protocol):
    """TimesFM 批量分布预测能力的最小协议。"""

    def predict_multifactor_batch(
        self,
        contexts: Sequence[np.ndarray],
        horizon_steps: int,
        *,
        past_only_covariates: Sequence[np.ndarray] | None = None,
        past_future_covariates: Sequence[np.ndarray] | None = None,
        batch_size: int = 16,
    ) -> list[TimesFMForecastDistribution]: ...


class KronosForecaster(Protocol):
    """Kronos 多路径采样统计能力的最小协议。"""

    def extract_path_stats(
        self,
        values: list[list[float]],
        history: list[datetime],
        future: list[datetime],
        *,
        sample_count: int = 12,
        seed: int = 42,
        tp_pct: float = 0.005,
        sl_pct: float = 0.005,
    ) -> KronosPathStats: ...


@dataclass(frozen=True)
class SelectedBaseModels:
    """一次融合训练或推理绑定的 TimesFM 与 Kronos 通用底座版本及已验证清单。"""

    timesfm: ModelRegistryEntry
    kronos: ModelRegistryEntry
    timesfm_manifest: dict[str, Any] | None = None
    kronos_manifest: dict[str, Any] | None = None

    @property
    def parent_ids(self) -> list[str]:
        """返回所选 TimesFM 与 Kronos 底座的模型 ID 列表。"""
        return [self.timesfm.model_id, self.kronos.model_id]


@LogManager.trace_class
class BaseModelSelector:
    """按训练截止时间与 LoRA 通用底座标记，从注册表选用或解析 TimesFM / Kronos 底座。"""

    _FAMILIES: ClassVar[tuple[Literal["timesfm"], Literal["kronos"]]] = ("timesfm", "kronos")

    def __init__(self, registry: ModelRegistryRepository, *, verify_checksum: bool = True) -> None:
        self._registry = registry
        self._verify_checksum = verify_checksum

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @classmethod
    def _parse_manifest_dt(cls, value: Any, *, field_name: str, model_id: str) -> datetime:
        """解析清单中的 ISO8601 时间戳并归一化为 UTC。"""
        if not isinstance(value, str) or not value.strip():
            raise BaseModelUnavailableError(f"底座 {model_id} 清单缺少有效的时间字段 {field_name}")
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise BaseModelUnavailableError(f"底座 {model_id} 清单时间字段 {field_name}={value!r} 格式非法") from exc
        return cls._to_utc(parsed)

    def _validate(
        self,
        entry: ModelRegistryEntry,
        family: str,
        *,
        require_manifest: bool = False,
    ) -> dict[str, Any]:
        """校验家族、共享标的、LoRA 通用底座标记、推理口径与产物完整性，并返回已解析清单。"""
        if entry.family != family:
            raise BaseModelUnavailableError(f"底座 {entry.model_id} 家族为 {entry.family}，期望 {family}")
        if entry.instrument_id != SHARED_BASE_INSTRUMENT:
            raise BaseModelUnavailableError(f"底座 {entry.model_id} 不是跨标的共享的通用底座")
        if entry.metrics.get("universal") is not True or entry.metrics.get("use_lora") is not True:
            raise BaseModelUnavailableError(f"底座 {entry.model_id} 未标记为 LoRA 通用底座，禁止接入融合")
        for key in ("forecast_steps", "context_length"):
            value = entry.metrics.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise BaseModelUnavailableError(f"底座 {entry.model_id} 缺少有效的推理口径 {key}")
        try:
            BaseArtifactStore.verify(
                entry.artifact_dir,
                expected_sha256=entry.checksum_sha256,
                verify_checksum=self._verify_checksum,
                model_id=entry.model_id,
            )
            if require_manifest:
                return BaseArtifactStore.read_manifest(entry.artifact_dir)
            try:
                return BaseArtifactStore.read_manifest(entry.artifact_dir)
            except BaseArtifactError:
                return {}
        except BaseArtifactError as exc:
            raise BaseModelUnavailableError(str(exc)) from exc

    def _validate_intraday_entry(
        self,
        entry: ModelRegistryEntry,
        family: str,
        *,
        cutoff: datetime,
        required_interval: str | None = None,
        require_interval_evidence: bool = True,
    ) -> dict[str, Any]:
        """校验单条底座在日内研究中的非归档状态、截止边界、清单一致性与目标周期训练血缘。"""
        if entry.stage == ModelStage.ARCHIVED:
            raise BaseModelUnavailableError(f"底座 {entry.model_id} 已归档，禁止接入日内研究")
        if entry.data_cutoff_at is None:
            raise BaseModelUnavailableError(f"底座 {entry.model_id} 缺少 data_cutoff_at 训练截止证明")
        resolved_cutoff = self._to_utc(cutoff)
        entry_cutoff = self._to_utc(entry.data_cutoff_at)
        if entry_cutoff > resolved_cutoff:
            raise BaseModelUnavailableError(
                f"底座 {entry.model_id} 训练截止 {entry_cutoff.isoformat()} "
                f"晚于最早因子锚点 {resolved_cutoff.isoformat()}"
            )
        if entry.calibrated_until is not None and self._to_utc(entry.calibrated_until) > resolved_cutoff:
            raise BaseModelUnavailableError(
                f"底座 {entry.model_id} 校准截止 {self._to_utc(entry.calibrated_until).isoformat()} "
                f"晚于最早因子锚点 {resolved_cutoff.isoformat()}"
            )
        manifest = self._validate(entry, family, require_manifest=True)

        # 核验清单身份与注册表一致性
        if manifest.get("model_id") != entry.model_id:
            raise BaseModelUnavailableError(
                f"底座 {entry.model_id} 清单 model_id={manifest.get('model_id')!r} 与注册表不一致"
            )
        if manifest.get("family") != family:
            raise BaseModelUnavailableError(
                f"底座 {entry.model_id} 清单 family={manifest.get('family')!r} 与注册表 {family!r} 不一致"
            )
        if manifest.get("universal") is not True or manifest.get("use_lora") is not True:
            raise BaseModelUnavailableError(f"底座 {entry.model_id} 清单未标记为 LoRA 通用底座")
        if family == "timesfm" and manifest.get("val_eval_passed") is False:
            err_msg = manifest.get("val_eval_error") or "覆盖或指标不合格"
            raise BaseModelUnavailableError(f"TimesFM 底座 {entry.model_id} 真实验证未通过（{err_msg}），禁止准入")
        for key in ("forecast_steps", "context_length"):
            m_val = manifest.get(key)
            r_val = entry.metrics.get(key)
            if not isinstance(m_val, int) or isinstance(m_val, bool) or m_val <= 0 or m_val != r_val:
                raise BaseModelUnavailableError(f"底座 {entry.model_id} 清单 {key}={m_val!r} 与注册表 {r_val!r} 不一致")

        manifest_cutoff = self._parse_manifest_dt(
            manifest.get("data_cutoff_at"),
            field_name="data_cutoff_at",
            model_id=entry.model_id,
        )
        if manifest_cutoff > resolved_cutoff:
            raise BaseModelUnavailableError(
                f"底座 {entry.model_id} 清单截止 {manifest_cutoff.isoformat()} "
                f"晚于最早因子锚点 {resolved_cutoff.isoformat()}"
            )
        if abs((manifest_cutoff - entry_cutoff).total_seconds()) > 1.0:
            raise BaseModelUnavailableError(
                f"底座 {entry.model_id} 清单截止 {manifest_cutoff.isoformat()} "
                f"与注册表截止 {entry_cutoff.isoformat()} 不一致"
            )
        raw_cal = manifest.get("calibrated_until")
        if raw_cal is not None:
            manifest_cal = self._parse_manifest_dt(raw_cal, field_name="calibrated_until", model_id=entry.model_id)
            if manifest_cal > resolved_cutoff:
                raise BaseModelUnavailableError(
                    f"底座 {entry.model_id} 清单校准截止 {manifest_cal.isoformat()} "
                    f"晚于最早因子锚点 {resolved_cutoff.isoformat()}"
                )

        # 核验实际入样训练血缘（严禁空血缘或任何晚于锚点的训练/验证/校准样本）
        lineage = manifest.get("series_lineage")
        if isinstance(lineage, list):
            for idx, item in enumerate(lineage):
                if not isinstance(item, dict):
                    raise BaseModelUnavailableError(f"底座 {entry.model_id} 清单血缘第 {idx} 项格式非法")
                raw_avail = item.get("max_available_at")
                if raw_avail is not None:
                    item_avail = self._parse_manifest_dt(
                        raw_avail,
                        field_name=f"series_lineage[{idx}].max_available_at",
                        model_id=entry.model_id,
                    )
                    if item_avail > resolved_cutoff:
                        raise BaseModelUnavailableError(
                            f"底座 {entry.model_id} 血缘样本最晚可用时间 {item_avail.isoformat()} "
                            f"晚于最早因子锚点 {resolved_cutoff.isoformat()}"
                        )

        if required_interval and require_interval_evidence:
            intervals = manifest.get("intervals")
            if not isinstance(intervals, list) or required_interval not in intervals:
                raise BaseModelUnavailableError(
                    f"底座 {entry.model_id} 清单缺少目标周期 {required_interval} "
                    f"的实际训练证据（intervals={intervals!r}）"
                )
            if not isinstance(lineage, list) or not lineage:
                raise BaseModelUnavailableError(
                    f"底座 {entry.model_id} 清单缺少非空训练血缘（series_lineage 为空），"
                    f"无法证明 {required_interval} 训练"
                )
            has_interval_samples = any(
                isinstance(item, dict)
                and item.get("interval") == required_interval
                and isinstance(item.get("sample_count"), int)
                and not isinstance(item.get("sample_count"), bool)
                and item["sample_count"] > 0
                and (item.get("family") is None or item.get("family") == family)
                for item in lineage
            )
            if not has_interval_samples:
                raise BaseModelUnavailableError(
                    f"底座 {entry.model_id} 训练血缘中无 {required_interval} 周期的有效入样记录（sample_count > 0）"
                )
        try:
            BaseArtifactStore.resolve_and_verify_frozen_assets(
                entry,
                "timesfm" if family == "timesfm" else "kronos",
                manifest=manifest,
                verify_checksum=self._verify_checksum,
                require_complete=True,
            )
        except BaseArtifactError as exc:
            raise BaseModelUnavailableError(str(exc)) from exc
        return manifest

    def _candidates(self, family: str, cutoff: datetime) -> list[ModelRegistryEntry]:
        entries = self._registry.list_models(family=family, instrument_id=SHARED_BASE_INSTRUMENT, limit=500)  # type: ignore[arg-type]
        return [
            entry
            for entry in entries
            if entry.stage != ModelStage.ARCHIVED
            and entry.data_cutoff_at is not None
            and self._to_utc(entry.data_cutoff_at) <= cutoff
            and entry.metrics.get("universal") is True
            and entry.metrics.get("use_lora") is True
        ]

    def select(self, cutoff: datetime) -> SelectedBaseModels:
        """选取训练数据截止时间不晚于 cutoff 的最新 LoRA 通用底座，缺失时直接失败。"""
        resolved_cutoff = self._to_utc(cutoff)
        picked: dict[str, ModelRegistryEntry] = {}
        for family in self._FAMILIES:
            candidates = sorted(
                self._candidates(family, resolved_cutoff),
                key=lambda e: (self._to_utc(e.data_cutoff_at), self._to_utc(e.created_at)),  # type: ignore[arg-type]
                reverse=True,
            )
            if not candidates:
                raise BaseModelUnavailableError(
                    f"没有训练数据截止于 {resolved_cutoff.isoformat()} 之前的 {family} LoRA 通用底座，"
                    "请先执行 make base-train 训练更早截止的底座，或将融合训练窗口后移"
                )
            self._validate(candidates[0], family)
            picked[family] = candidates[0]
        return SelectedBaseModels(timesfm=picked["timesfm"], kronos=picked["kronos"])

    def resolve(self, timesfm_model_id: str, kronos_model_id: str) -> SelectedBaseModels:
        """按融合产物血缘解析并校验指定版本的底座。"""
        resolved: dict[str, ModelRegistryEntry] = {}
        for family, model_id in zip(self._FAMILIES, (timesfm_model_id, kronos_model_id), strict=True):
            entry = self._registry.get(model_id)
            if entry is None:
                raise BaseModelUnavailableError(f"融合模型依赖的底座 {model_id} 未在注册表中登记")
            self._validate(entry, family)
            resolved[family] = entry
        return SelectedBaseModels(timesfm=resolved["timesfm"], kronos=resolved["kronos"])

    def select_for_intraday(
        self,
        cutoff: datetime,
        *,
        required_interval: str | None = None,
        require_interval_evidence: bool = True,
        cutoff_for_context: Callable[[int], datetime] | None = None,
    ) -> SelectedBaseModels:
        """按最早锚点截止、目标周期训练证据、完整性与共同预测步数选取合规日内底座对。"""
        base_cutoff = self._to_utc(cutoff)
        valid_by_family: dict[str, list[tuple[ModelRegistryEntry, dict[str, Any]]]] = {}
        for family in self._FAMILIES:
            all_entries = self._registry.list_models(
                family=family,
                instrument_id=SHARED_BASE_INSTRUMENT,
                limit=500,  # type: ignore[arg-type]
            )
            candidates = sorted(
                [
                    e
                    for e in all_entries
                    if e.stage != ModelStage.ARCHIVED
                    and e.data_cutoff_at is not None
                    and e.metrics.get("universal") is True
                    and e.metrics.get("use_lora") is True
                ],
                key=lambda e: (self._to_utc(e.data_cutoff_at), self._to_utc(e.created_at)),  # type: ignore[arg-type]
                reverse=True,
            )
            valid_list: list[tuple[ModelRegistryEntry, dict[str, Any]]] = []
            reasons: list[str] = []
            for entry in candidates:
                ctx_val = entry.metrics.get("context_length")
                entry_cutoff_limit = (
                    self._to_utc(cutoff_for_context(int(ctx_val)))
                    if (
                        cutoff_for_context is not None
                        and isinstance(ctx_val, int)
                        and not isinstance(ctx_val, bool)
                        and ctx_val > 0
                    )
                    else base_cutoff
                )
                try:
                    manifest = self._validate_intraday_entry(
                        entry,
                        family,
                        cutoff=entry_cutoff_limit,
                        required_interval=required_interval,
                        require_interval_evidence=require_interval_evidence,
                    )
                except BaseModelUnavailableError as exc:
                    reasons.append(str(exc))
                    logger.warning(
                        "跳过不合规的日内底座候选 family=%s model_id=%s reason=%s", family, entry.model_id, exc
                    )
                    continue
                valid_list.append((entry, manifest))
            if not valid_list:
                detail = (
                    "；".join(reasons[:3])
                    if reasons
                    else f"没有训练数据截止于 {base_cutoff.isoformat()} 之前的 {family} LoRA 通用底座"
                )
                raise BaseModelUnavailableError(detail)
            valid_by_family[family] = valid_list

        pair_reasons: list[str] = []
        for tfm, tfm_manifest in valid_by_family["timesfm"]:
            tfm_steps = int(tfm.metrics["forecast_steps"])  # type: ignore[arg-type]
            tfm_ctx = int(tfm.metrics["context_length"])  # type: ignore[arg-type]
            for kr, kr_manifest in valid_by_family["kronos"]:
                kr_steps = int(kr.metrics["forecast_steps"])  # type: ignore[arg-type]
                kr_ctx = int(kr.metrics["context_length"])  # type: ignore[arg-type]
                if tfm_steps != kr_steps:
                    continue
                if cutoff_for_context is not None:
                    shared_cutoff = self._to_utc(cutoff_for_context(min(tfm_ctx, kr_ctx)))
                    try:
                        self._validate_intraday_entry(
                            tfm,
                            "timesfm",
                            cutoff=shared_cutoff,
                            required_interval=required_interval,
                            require_interval_evidence=require_interval_evidence,
                        )
                        self._validate_intraday_entry(
                            kr,
                            "kronos",
                            cutoff=shared_cutoff,
                            required_interval=required_interval,
                            require_interval_evidence=require_interval_evidence,
                        )
                    except BaseModelUnavailableError as exc:
                        pair_reasons.append(str(exc))
                        continue
                return SelectedBaseModels(
                    timesfm=tfm,
                    kronos=kr,
                    timesfm_manifest=tfm_manifest,
                    kronos_manifest=kr_manifest,
                )
        if pair_reasons:
            raise BaseModelUnavailableError("；".join(pair_reasons[:3]))
        raise BaseModelUnavailableError(
            f"在 {base_cutoff.isoformat()} 之前未找到具有相同预测步数（forecast_steps）的 TimesFM 与 Kronos 合规底座对"
        )

    def resolve_for_intraday(
        self,
        timesfm_model_id: str,
        kronos_model_id: str,
        *,
        cutoff: datetime,
        required_interval: str | None = None,
        require_interval_evidence: bool = True,
    ) -> SelectedBaseModels:
        """解析并严格按最早锚点截止与完整性校验已冻结的日内底座版本对。"""
        resolved: dict[str, ModelRegistryEntry] = {}
        manifests: dict[str, dict[str, Any]] = {}
        for family, model_id in zip(self._FAMILIES, (timesfm_model_id, kronos_model_id), strict=True):
            entry = self._registry.get(model_id)
            if entry is None:
                raise BaseModelUnavailableError(f"冻结复盘依赖的底座 {model_id} 未在注册表中登记")
            manifests[family] = self._validate_intraday_entry(
                entry,
                family,
                cutoff=cutoff,
                required_interval=required_interval,
                require_interval_evidence=require_interval_evidence,
            )
            resolved[family] = entry
        models = SelectedBaseModels(
            timesfm=resolved["timesfm"],
            kronos=resolved["kronos"],
            timesfm_manifest=manifests["timesfm"],
            kronos_manifest=manifests["kronos"],
        )
        self.build_spec(models, kronos_sample_count=1, stride=1)
        return models

    @classmethod
    def build_frozen_evidence(
        cls,
        models: SelectedBaseModels,
        spec: BaseFactorSpec,
        *,
        earliest_required_cutoff: datetime | None = None,
        require_interval_training_evidence: bool = True,
    ) -> FrozenBaseModelEvidence:
        """复用已验证清单提取冻结 TimesFM / Kronos 底座的注册信息、资产摘要与回顾性回放标记。"""
        if models.timesfm_manifest is not None:
            tfm_manifest = models.timesfm_manifest
        else:
            BaseArtifactStore.verify(
                models.timesfm.artifact_dir,
                expected_sha256=models.timesfm.checksum_sha256,
                verify_checksum=False,
                model_id=models.timesfm.model_id,
            )
            tfm_manifest = BaseArtifactStore.read_manifest(models.timesfm.artifact_dir)

        if models.kronos_manifest is not None:
            kr_manifest = models.kronos_manifest
        else:
            BaseArtifactStore.verify(
                models.kronos.artifact_dir,
                expected_sha256=models.kronos.checksum_sha256,
                verify_checksum=False,
                model_id=models.kronos.model_id,
            )
            kr_manifest = BaseArtifactStore.read_manifest(models.kronos.artifact_dir)

        tfm_cutoff = cls._to_utc(models.timesfm.data_cutoff_at) if models.timesfm.data_cutoff_at else None
        kr_cutoff = cls._to_utc(models.kronos.data_cutoff_at) if models.kronos.data_cutoff_at else None
        tfm_created = cls._to_utc(models.timesfm.created_at) if models.timesfm.created_at else None
        kr_created = cls._to_utc(models.kronos.created_at) if models.kronos.created_at else None
        earliest_utc = cls._to_utc(earliest_required_cutoff) if earliest_required_cutoff else None
        is_retro = bool(
            (tfm_cutoff is not None and tfm_created is not None and tfm_created > tfm_cutoff)
            or (kr_cutoff is not None and kr_created is not None and kr_created > kr_cutoff)
            or (earliest_utc is not None and tfm_created is not None and tfm_created > earliest_utc)
            or (earliest_utc is not None and kr_created is not None and kr_created > earliest_utc)
        )
        tfm_resolved = BaseArtifactStore.resolve_and_verify_frozen_assets(
            models.timesfm,
            "timesfm",
            manifest=tfm_manifest,
            verify_checksum=False,
            require_complete=False,
        )
        kr_resolved = BaseArtifactStore.resolve_and_verify_frozen_assets(
            models.kronos,
            "kronos",
            manifest=kr_manifest,
            verify_checksum=False,
            require_complete=False,
        )
        return FrozenBaseModelEvidence(
            timesfm_model_id=models.timesfm.model_id,
            timesfm_checksum_sha256=models.timesfm.checksum_sha256,
            timesfm_data_cutoff_at=tfm_cutoff,
            timesfm_created_at=tfm_created,
            timesfm_artifact_dir=models.timesfm.artifact_dir,
            timesfm_load_mode=tfm_resolved.load_mode,
            timesfm_backbone=tfm_resolved.backbone,
            timesfm_backbone_revision=tfm_resolved.backbone_revision,
            timesfm_backbone_digest=tfm_resolved.backbone_digest,
            timesfm_intervals=list(tfm_manifest.get("intervals", [])) if isinstance(tfm_manifest, dict) else [],
            timesfm_products=list(tfm_manifest.get("products", [])) if isinstance(tfm_manifest, dict) else [],
            timesfm_session_coverage=(
                {str(k): float(v) for k, v in tfm_manifest["session_coverage"].items()}
                if isinstance(tfm_manifest, dict) and isinstance(tfm_manifest.get("session_coverage"), dict)
                else {}
            ),
            kronos_model_id=models.kronos.model_id,
            kronos_checksum_sha256=models.kronos.checksum_sha256,
            kronos_data_cutoff_at=kr_cutoff,
            kronos_created_at=kr_created,
            kronos_artifact_dir=models.kronos.artifact_dir,
            kronos_load_mode=kr_resolved.load_mode,
            kronos_backbone=kr_resolved.backbone,
            kronos_source=str(kr_resolved.source_path) if kr_resolved.source_path is not None else None,
            kronos_source_digest=kr_resolved.source_digest,
            kronos_tokenizer=str(kr_resolved.tokenizer_path) if kr_resolved.tokenizer_path is not None else None,
            kronos_tokenizer_digest=kr_resolved.tokenizer_digest,
            kronos_intervals=list(kr_manifest.get("intervals", [])) if isinstance(kr_manifest, dict) else [],
            kronos_products=list(kr_manifest.get("products", [])) if isinstance(kr_manifest, dict) else [],
            kronos_session_coverage=(
                {str(k): float(v) for k, v in kr_manifest["session_coverage"].items()}
                if isinstance(kr_manifest, dict) and isinstance(kr_manifest.get("session_coverage"), dict)
                else {}
            ),
            forecast_steps=spec.forecast_steps,
            timesfm_context_length=spec.timesfm_context_length,
            kronos_context_length=spec.kronos_context_length,
            kronos_sample_count=spec.kronos_sample_count,
            base_factor_stride=spec.stride,
            seed=spec.seed,
            require_interval_training_evidence=require_interval_training_evidence,
            earliest_required_cutoff=earliest_utc,
            is_retrospective_replay=is_retro,
        )

    @staticmethod
    def build_spec(
        models: SelectedBaseModels,
        *,
        kronos_sample_count: int,
        stride: int,
        seed: int = 42,
    ) -> BaseFactorSpec:
        """以底座登记的预测步数与上下文长度构造冻结因子口径。"""
        tfm_steps = int(models.timesfm.metrics["forecast_steps"])  # type: ignore[arg-type]
        kr_steps = int(models.kronos.metrics["forecast_steps"])  # type: ignore[arg-type]
        if tfm_steps != kr_steps:
            raise BaseModelUnavailableError(
                f"TimesFM 底座预测步数 {tfm_steps} 与 Kronos 底座 {kr_steps} 不一致，无法构造统一因子口径"
            )
        return BaseFactorSpec(
            timesfm_model_id=models.timesfm.model_id,
            kronos_model_id=models.kronos.model_id,
            forecast_steps=tfm_steps,
            timesfm_context_length=int(models.timesfm.metrics["context_length"]),  # type: ignore[arg-type]
            kronos_context_length=int(models.kronos.metrics["context_length"]),  # type: ignore[arg-type]
            kronos_sample_count=kronos_sample_count,
            stride=stride,
            seed=seed,
        )


@LogManager.trace_class
class BaseModelFactorService:
    """以严格因果上下文批量生成 TimesFM 分布因子与 Kronos 路径因子。"""

    _FREQ_MAP: ClassVar[dict[str, Literal["day", "m60", "m15"]]] = {"day": "day", "m60": "m60", "m15": "m15"}
    _TIMESFM_BATCH: ClassVar[int] = 16

    def __init__(
        self,
        *,
        timesfm_loader: Callable[[ModelRegistryEntry], TimesFMForecaster],
        kronos_loader: Callable[[ModelRegistryEntry], KronosForecaster],
        model_verifier: Callable[[SelectedBaseModels], None] | None = None,
    ) -> None:
        self._timesfm_loader = timesfm_loader
        self._kronos_loader = kronos_loader
        self._model_verifier = model_verifier

    @staticmethod
    def _round(value: float) -> float | None:
        return round(float(value), 6) if math.isfinite(value) else None

    def _timesfm_rows(
        self,
        agent: TimesFMForecaster,
        bars: Sequence[KLineBar],
        positions: Sequence[int],
        spec: BaseFactorSpec,
    ) -> dict[int, FactorRow]:
        closes = np.asarray([float(b.close_price) for b in bars], dtype=np.float32)
        contexts = [closes[max(0, p - spec.timesfm_context_length + 1) : p + 1] for p in positions]
        dists = agent.predict_multifactor_batch(contexts, spec.forecast_steps, batch_size=self._TIMESFM_BATCH)
        if len(dists) != len(positions):
            raise RuntimeError("TimesFM 返回的分布数量与推理位置数量不一致")
        rows: dict[int, FactorRow] = {}
        for pos, dist in zip(positions, dists, strict=True):
            rows[pos] = {
                "timesfm_ret": self._round(dist.point_return),
                "timesfm_iqr": self._round(dist.iqr_return),
                "timesfm_q10": self._round(dist.q10_return),
                "timesfm_q90": self._round(dist.q90_return),
                "timesfm_skew": self._round(dist.skew),
                "timesfm_path_min": self._round(dist.path_min_return),
            }
        return rows

    def _kronos_rows(
        self,
        agent: KronosForecaster,
        bars: Sequence[KLineBar],
        positions: Sequence[int],
        spec: BaseFactorSpec,
        interval: str,
    ) -> dict[int, FactorRow]:
        freq = self._FREQ_MAP.get(interval)
        if freq is None:
            raise ValueError(f"Kronos 底座因子不支持 K 线周期 {interval}")
        rows: dict[int, FactorRow] = {}
        for pos in positions:
            start = max(0, pos - spec.kronos_context_length + 1)
            window = bars[start : pos + 1]
            values = [
                [
                    float(b.open_price),
                    float(b.high_price),
                    float(b.low_price),
                    float(b.close_price),
                    float(b.volume or 0.0),
                    float(b.turnover or 0.0),
                ]
                for b in window
            ]
            history = [b.bar_time.astimezone(UTC) for b in window]
            future = KronosAgent.build_future_timestamps(history[-1], freq, spec.forecast_steps)
            stats = agent.extract_path_stats(
                values, history, future, sample_count=spec.kronos_sample_count, seed=spec.seed
            )
            rows[pos] = {
                "kronos_ret": self._round(stats.ret_mean),
                "kronos_std": self._round(stats.ret_std),
                "kronos_mfe": self._round(stats.mfe),
                "kronos_mae": self._round(stats.mae),
                "kronos_range": self._round(stats.range_pct),
                "kronos_up_prob": self._round(stats.up_barrier_prob),
            }
        return rows

    @staticmethod
    def _anchor_prefix_key(bars: Sequence[KLineBar], pos: int, max_ctx: int) -> tuple[int, str]:
        """按锚点实际可见的因果上下文窗口计算确定性输入前缀键，确保历史修订使缓存失效、尾部追加可复用。"""
        start = max(0, pos - max_ctx + 1)
        digest = hashlib.sha256()
        for bar in bars[start : pos + 1]:
            bar_ts = (
                bar.bar_time.astimezone(UTC) if bar.bar_time.tzinfo is not None else bar.bar_time.replace(tzinfo=UTC)
            )
            avail = bar.available_at or bar.collected_at
            avail_ts = avail.astimezone(UTC) if avail.tzinfo is not None else avail.replace(tzinfo=UTC)
            line = (
                f"{bar_ts.isoformat()}|{avail_ts.isoformat()}|"
                f"{float(bar.open_price)!r}|{float(bar.high_price)!r}|"
                f"{float(bar.low_price)!r}|{float(bar.close_price)!r}|"
                f"{None if bar.volume is None else repr(float(bar.volume))}|"
                f"{None if bar.turnover is None else repr(float(bar.turnover))}\n"
            )
            digest.update(line.encode("utf-8"))
        return pos, digest.hexdigest()[:24]

    @staticmethod
    def empty_row() -> FactorRow:
        """返回包含全部底座因子键且值均为 None 的空因子行。"""
        return dict.fromkeys(BASE_FACTOR_KEYS)

    @staticmethod
    def anchor_positions(start_idx: int, end_idx: int, spec: BaseFactorSpec) -> dict[int, int]:
        """返回每个目标索引对应的推理锚点（按绝对索引对齐步长，锚点不晚于目标索引）。"""
        return {idx: (idx // spec.stride) * spec.stride for idx in range(max(0, start_idx), end_idx)}

    @classmethod
    def count_valid_anchors(cls, total_bars: int, start_idx: int, end_idx: int | None, spec: BaseFactorSpec) -> int:
        """统计指定区间内满足最小上下文长度的唯一有效推理锚点数。"""
        stop = total_bars if end_idx is None else min(end_idx, total_bars)
        anchors = cls.anchor_positions(start_idx, stop, spec)
        return len({pos for pos in anchors.values() if pos + 1 >= spec.min_context})

    @classmethod
    def count_warmup_bars(cls, total_bars: int, start_idx: int, end_idx: int | None, spec: BaseFactorSpec) -> int:
        """统计指定区间内位于首个有效推理锚点之前的预热 K 线根数。"""
        stop = total_bars if end_idx is None else min(end_idx, total_bars)
        anchors = cls.anchor_positions(start_idx, stop, spec)
        return sum(1 for pos in anchors.values() if pos + 1 < spec.min_context)

    @staticmethod
    def filter_factor_group(rows: Sequence[Mapping[str, float | None]], group: BaseFactorGroup) -> list[FactorRow]:
        """按消融组别裁剪因子列（单组实验在建训练矩阵前彻底移除另一组列）。"""
        if group == "tabular_only":
            return [{} for _ in rows]
        if group == "timesfm_only":
            allowed = set(TIMESFM_FACTOR_KEYS)
        elif group == "kronos_only":
            allowed = set(KRONOS_FACTOR_KEYS)
        else:
            allowed = set(BASE_FACTOR_KEYS)
        return [{k: row.get(k) for k in allowed if k in row} for row in rows]

    def verify_models(self, models: SelectedBaseModels) -> None:
        """显式复核冻结底座与外部资产完整性（供折预测缓存命中前调用）。"""
        if self._model_verifier is not None:
            try:
                self._model_verifier(models)
            except BaseArtifactError as exc:
                raise BaseModelUnavailableError(str(exc)) from exc

    def compute(
        self,
        bars: Sequence[KLineBar],
        *,
        models: SelectedBaseModels,
        spec: BaseFactorSpec,
        interval: str,
        start_idx: int,
        end_idx: int | None = None,
        cache: MutableMapping[Any, FactorRow] | None = None,
        use_prefix_cache_key: bool = False,
        base_factor_group: BaseFactorGroup = "both_bases",
    ) -> list[FactorRow]:
        """为 [start_idx, end_idx) 内每根 K 线生成底座因子，其余位置为全空行。

        当 use_prefix_cache_key=True 时，cache 以 `(锚点索引, 因果上下文输入前缀哈希)` 为键，
        历史行情修订（含成交额、收盘价或可用时间变更）会使受影响的锚点自动失效，
        而仅在窗口尾部追加新柱时可复用未变的前缀锚点；默认以锚点索引为键兼容线上增量缓存。
        """
        if spec.timesfm_model_id != models.timesfm.model_id or spec.kronos_model_id != models.kronos.model_id:
            raise BaseModelUnavailableError("底座因子口径与实际绑定的底座版本不一致")
        if self._model_verifier is not None:
            try:
                self._model_verifier(models)
            except BaseArtifactError as exc:
                raise BaseModelUnavailableError(str(exc)) from exc
        total = len(bars)
        stop = total if end_idx is None else min(end_idx, total)
        anchors = self.anchor_positions(start_idx, stop, spec)
        store: MutableMapping[Any, FactorRow] = cache if cache is not None else {}
        max_ctx = max(spec.timesfm_context_length, spec.kronos_context_length)
        unique_valid_pos = sorted({pos for pos in anchors.values() if pos + 1 >= spec.min_context})
        model_binding_key = (
            models.timesfm.model_id,
            models.timesfm.checksum_sha256,
            models.kronos.model_id,
            models.kronos.checksum_sha256,
            base_factor_group,
        )
        pos_keys: dict[int, Any] = {
            pos: ((model_binding_key, self._anchor_prefix_key(bars, pos, max_ctx)) if use_prefix_cache_key else pos)
            for pos in unique_valid_pos
        }
        pending = [pos for pos in unique_valid_pos if pos_keys[pos] not in store]
        if pending and base_factor_group != "tabular_only":
            logger.info(
                "生成底座因子 positions=%d group=%s timesfm=%s kronos=%s",
                len(pending),
                base_factor_group,
                spec.timesfm_model_id,
                spec.kronos_model_id,
            )
            need_tfm = base_factor_group in ("both_bases", "timesfm_only")
            need_kr = base_factor_group in ("both_bases", "kronos_only")
            tfm_rows: dict[int, FactorRow] = {pos: dict.fromkeys(TIMESFM_FACTOR_KEYS, None) for pos in pending}
            kr_rows: dict[int, FactorRow] = {pos: dict.fromkeys(KRONOS_FACTOR_KEYS, None) for pos in pending}
            if need_tfm:
                tfm_agent: Any = self._timesfm_loader(models.timesfm)
                try:
                    tfm_rows = self._timesfm_rows(tfm_agent, bars, pending, spec)
                finally:
                    del tfm_agent
                    gc.collect()
            if need_kr:
                kr_agent: Any = self._kronos_loader(models.kronos)
                try:
                    kr_rows = self._kronos_rows(kr_agent, bars, pending, spec, interval)
                finally:
                    del kr_agent
                    gc.collect()
            for pos in pending:
                store[pos_keys[pos]] = {**tfm_rows[pos], **kr_rows[pos]}

        result: list[FactorRow] = [self.empty_row() for _ in range(total)]
        for idx, pos in anchors.items():
            key = pos_keys.get(pos)
            if key is None:
                continue
            cached = store.get(key)
            if cached is not None:
                result[idx] = dict(cached)
        return result

    @staticmethod
    def merge_into(
        base_feats: Sequence[MutableMapping[str, float | None]],
        rows: Sequence[Mapping[str, float | None]],
    ) -> None:
        """将底座因子合并进已有因子行，确保所有行拥有一致的特征键集合。"""
        if len(base_feats) != len(rows):
            raise ValueError("底座因子行数与基础因子行数不一致")
        for feats, row in zip(base_feats, rows, strict=True):
            feats.update(row)
