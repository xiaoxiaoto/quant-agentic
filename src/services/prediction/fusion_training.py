"""两阶段滚动 OOF 融合模型训练与实验记录服务。

Stage A：按时间切分滚动拟合上游底座（如因果 HMM）并写入严格样本外 OOF 因子至 SQLite；
Stage B：读取 SQLite OOF 因子与扣费净收益标签，训练带 Feature Group Dropout 的 FusionModelAgent 并注册。
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import FactorSnapshot
from src.contracts.domains.model_registry import ExperimentRunEntry, FusionBarFeatureSource, ModelRegistryEntry
from src.contracts.enums.trading import HoldingPeriod, ModelStage
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.model_registry import ModelRegistryRepository

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FusionTrainingService:
    """统一编排两阶段 OOF 因子落库、融合头训练、校准与 SQLite 模型注册。"""

    _INSTRUMENT_ID_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    _SAFE_SEGMENT_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

    def __init__(
        self,
        *,
        factor_store: FactorStoreRepository,
        registry: ModelRegistryRepository,
        models_root: str | Path,
    ) -> None:
        self._factor_store = factor_store
        self._registry = registry
        self._models_root = Path(models_root).resolve()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    @classmethod
    def _validate_instrument_id(cls, instrument_id: str) -> str:
        """校验业务标的编码，禁止路径分隔符与父目录穿越片段。"""
        cleaned = instrument_id.strip()
        if not cleaned or ".." in cleaned or not cls._INSTRUMENT_ID_PATTERN.fullmatch(cleaned):
            raise ValueError(f"非法标的编码：{instrument_id!r}，仅允许字母、数字、点、下划线和连字符")
        return cleaned

    def _next_model_dir(self, family: str, artifact_key: str) -> Path:
        """使用服务端生成的安全目录名构造产物目录，并校验解析后路径严格位于模型根目录内。"""
        if not self._SAFE_SEGMENT_PATTERN.fullmatch(family) or not self._SAFE_SEGMENT_PATTERN.fullmatch(artifact_key):
            raise ValueError("模型产物目录标识包含非法字符")
        family_root = (self._models_root / family).resolve()
        target = (family_root / artifact_key).resolve()
        if not target.is_relative_to(family_root) or target == family_root:
            raise ValueError("模型产物目录超出允许的模型根目录边界")
        return target

    def train_and_register_hmm(
        self,
        *,
        instrument_id: str,
        observations: list[list[float]],
        n_states: int = 3,
        seed: int = 42,
        data_cutoff_at: datetime | None = None,
    ) -> tuple[HMMRegimeAgent, ModelRegistryEntry]:
        """拟合因果 HMM 体制模型、持久化权重并登记至 SQLite 模型注册表。"""
        clean_instrument = self._validate_instrument_id(instrument_id)
        now = self._now()
        model_id = f"hmm_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        out_dir = self._next_model_dir("hmm", model_id)
        agent = HMMRegimeAgent(n_states=n_states, seed=seed).fit(observations)
        checksum = agent.save(out_dir, metadata={"model_id": model_id, "instrument_id": clean_instrument})
        resolved_cutoff = data_cutoff_at or now
        entry = ModelRegistryEntry(
            model_id=model_id,
            family="hmm",
            instrument_id=clean_instrument,
            artifact_dir=str(out_dir),
            checksum_sha256=checksum,
            parent_model_ids=[],
            data_cutoff_at=resolved_cutoff,
            calibrated_until=resolved_cutoff,
            metrics={"n_states": n_states, "train_samples": len(observations)},
            stage=ModelStage.CANDIDATE,
            created_at=now,
            updated_at=now,
        )
        self._registry.register(entry)
        return agent, entry

    def store_oof_factors(self, snapshots: Sequence[FactorSnapshot]) -> int:
        """将 Stage A 产出的严格样本外 OOF 因子批量写入 SQLite FactorStore。"""
        oof_items = [item.model_copy(update={"is_oof": True}) for item in snapshots]
        return self._factor_store.upsert_batch(oof_items)

    def train_and_register_fusion(
        self,
        *,
        instrument_id: str,
        feature_names: Sequence[str],
        samples_by_horizon: Mapping[HoldingPeriod, tuple[list[list[float]] | Any, list[float] | Any]],
        sample_timestamps_by_horizon: (
            Mapping[HoldingPeriod, tuple[Sequence[datetime], Sequence[datetime]]] | None
        ) = None,
        parent_model_ids: Sequence[str] = (),
        confidence_level: float = 0.90,
        group_dropout_rate: float = 0.15,
        num_boost_round: int = 120,
        learning_rate: float = 0.03,
        seed: int = 42,
        data_cutoff_at: datetime | None = None,
        experiment_code: str = "E06",
        notes: str = "",
        calibration_recent_samples: int | None = None,
        training_half_life_samples: int | None = None,
        bar_feature_source: FusionBarFeatureSource | None = None,
    ) -> tuple[FusionModelAgent, ModelRegistryEntry]:
        """执行 Stage B 融合头训练、校准、SHA256 签名并写入 SQLite 模型注册表与消融记录。"""
        clean_instrument = self._validate_instrument_id(instrument_id)
        now = self._now()
        model_id = f"fusion_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        out_dir = self._next_model_dir("fusion_lgb", model_id)
        np_samples = {
            h: (np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
            for h, (x, y) in samples_by_horizon.items()
        }
        resolved_cutoff = data_cutoff_at or now
        metadata: dict[str, Any] = {"run_id": model_id}
        if bar_feature_source is not None:
            metadata["bar_feature_source"] = bar_feature_source.model_dump(mode="json")
        artifact_dir, checksum = FusionModelAgent.train_and_export(
            output_dir=out_dir,
            instrument_id=clean_instrument,
            feature_names=feature_names,
            samples_by_horizon=np_samples,
            sample_timestamps_by_horizon=sample_timestamps_by_horizon,
            parent_model_ids=parent_model_ids,
            confidence_level=confidence_level,
            group_dropout_rate=group_dropout_rate,
            num_boost_round=num_boost_round,
            learning_rate=learning_rate,
            seed=seed,
            data_cutoff_at=resolved_cutoff,
            calibrated_until=None if sample_timestamps_by_horizon is not None else now,
            calibration_recent_samples=calibration_recent_samples,
            training_half_life_samples=training_half_life_samples,
            extra_metadata=metadata,
        )
        agent = FusionModelAgent(artifact_dir, verify_checksum=True)
        raw_cal_until = agent.get_model_info().get("calibrated_until")
        effective_cal_until = datetime.fromisoformat(str(raw_cal_until)) if raw_cal_until else now
        metrics: dict[str, float | int | str | bool | None] = {
            "horizons": ",".join(h.value for h in np_samples),
            "feature_count": len(feature_names),
            "group_dropout_rate": group_dropout_rate,
        }
        entry = ModelRegistryEntry(
            model_id=model_id,
            family="fusion_lgb",
            instrument_id=clean_instrument,
            artifact_dir=str(artifact_dir),
            checksum_sha256=checksum,
            parent_model_ids=list(parent_model_ids),
            data_cutoff_at=resolved_cutoff,
            calibrated_until=effective_cal_until,
            metrics=metrics,
            stage=ModelStage.CANDIDATE,
            created_at=now,
            updated_at=now,
        )
        self._registry.register(entry)
        self._registry.record_experiment(
            ExperimentRunEntry(
                run_id=model_id,
                experiment_code=experiment_code,
                backend="fusion",
                instrument_id=clean_instrument,
                metrics=metrics,
                notes=notes,
                created_at=now,
            )
        )
        return agent, entry
