"""黄金联合预测模型（gold_unified）领域契约与快照、标签、任务定义。"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, Field, FiniteFloat, model_validator

from src.contracts.enums.trading import HoldingPeriod

GOLD_UNIFIED_FREQS: tuple[str, ...] = ("m1", "m5", "m15", "m60", "day")
GOLD_UNIFIED_HORIZONS: tuple[HoldingPeriod, ...] = (HoldingPeriod.H1, HoldingPeriod.D1, HoldingPeriod.W1)
GOLD_UNIFIED_TARGET_INSTRUMENTS: tuple[str, ...] = ("XAUUSD", "SGE_AU9999", "CZBANK_GOLD")

LabelKind = Literal["reference_return", "executable_net_return"]
TrainingJobStatus = Literal["queued", "running", "succeeded", "failed"]
BackboneKind = Literal["timesfm", "kronos"]


class SeriesCoverageItem(BaseModel):
    """单个黄金品种×周期×来源的数据覆盖与采样配额清单条目。"""

    instrument_id: str = Field(min_length=1)
    product_code: str = Field(min_length=1)
    interval: str = Field(min_length=1)
    source: str = Field(min_length=1)
    raw_count: int = Field(ge=0)
    clean_count: int = Field(ge=0)
    start_at: AwareDatetime | None = None
    end_at: AwareDatetime | None = None
    missing_rate: float = Field(ge=0.0, le=1.0, default=0.0)
    available_at_reconstructed_count: int = Field(ge=0, default=0)
    executable_label_coverage: float = Field(ge=0.0, le=1.0, default=0.0)
    included: bool = True
    reason: str = ""
    sampling_weight: float = Field(ge=0.0, default=0.0)
    stride: int = Field(ge=1, default=1)


class DataCoverageMatrix(BaseModel):
    """全量黄金数据源覆盖盘点矩阵与缺口清单。"""

    snapshot_id: str = Field(min_length=1)
    created_at: AwareDatetime
    as_of_cutoff: AwareDatetime
    items: list[SeriesCoverageItem] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class UnifiedFeatureSnapshot(BaseModel):
    """物理独立于标签的 PIT 特征快照（不含任何未来收益标签字段）。"""

    snapshot_key: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    decision_at: AwareDatetime
    feature_version: str = Field(min_length=1)
    available_at: AwareDatetime
    selected_sources: dict[str, str] = Field(default_factory=dict)
    features: dict[str, float | None] = Field(default_factory=dict)
    data_ages_seconds: dict[str, float | None] = Field(default_factory=dict)
    missing_mask: dict[str, bool] = Field(default_factory=dict)
    quality_flag: str = "NORMAL"


class IndependentLabelRecord(BaseModel):
    """与特征快照物理分离的多期限独立标签记录。"""

    instrument_id: str = Field(min_length=1)
    decision_at: AwareDatetime
    horizon: HoldingPeriod
    label_version: str = Field(min_length=1)
    label_kind: LabelKind = "reference_return"
    is_synthetic: bool = False
    net_return: FiniteFloat | None = None
    downside_risk: FiniteFloat | None = None
    entry_price_kind: str = "close"
    exit_price_kind: str = "close"
    label_mature_at: AwareDatetime
    valid: bool = True
    invalid_reason: str | None = None


class UnifiedSnapshotManifest(BaseModel):
    """冻结 PIT 训练快照的版本清单与完整性摘要。"""

    snapshot_id: str = Field(min_length=1)
    feature_version: str = Field(min_length=1)
    label_version: str = Field(min_length=1)
    created_at: AwareDatetime
    cutoff_at: AwareDatetime
    target_instruments: list[str] = Field(default_factory=list)
    freqs: list[str] = Field(default_factory=list)
    horizons: list[HoldingPeriod] = Field(default_factory=list)
    coverage: DataCoverageMatrix
    feature_count: int = Field(ge=0)
    label_count: int = Field(ge=0)
    checksum_sha256: str = Field(min_length=1)


class GoldUnifiedHorizonForecast(BaseModel):
    """单一持有期的黄金联合收益分布与下行风险预测。"""

    horizon: HoldingPeriod
    expected_return: float
    q10_return: float
    q50_return: float
    q90_return: float
    downside_risk: float
    is_executable_net_return: bool = False
    calibrated: bool = False
    calibration_note: str = ""


class GoldUnifiedPredictionRequest(BaseModel):
    """黄金联合模型统一推理请求契约。"""

    instrument_id: str = Field(min_length=1)
    as_of: AwareDatetime
    horizons: list[HoldingPeriod] = Field(default_factory=lambda: list(GOLD_UNIFIED_HORIZONS))


class GoldUnifiedPredictionResponse(BaseModel):
    """黄金联合模型统一推理响应契约。"""

    model_version: str = Field(min_length=1)
    feature_version: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    as_of: AwareDatetime
    quality_flag: str = "NORMAL"
    data_coverage: dict[str, bool] = Field(default_factory=dict)
    forecasts: list[GoldUnifiedHorizonForecast] = Field(default_factory=list)


class GoldUnifiedTrainRequest(BaseModel):
    """黄金联合模型路径 A 训练配置请求。"""

    snapshot_id: str = Field(min_length=1)
    backbone_family: BackboneKind = "timesfm"
    backbone_checkpoint_sha256: str = "base_default_sha256"
    feature_version: str = "gold_feat_v1"
    label_version: str = "gold_label_v1"
    horizons: list[HoldingPeriod] = Field(default_factory=lambda: list(GOLD_UNIFIED_HORIZONS))
    train_ratio: float = Field(default=0.65, gt=0.2, lt=0.9)
    cal_ratio: float = Field(default=0.15, gt=0.05, lt=0.4)
    num_boost_round: int = Field(default=40, ge=5, le=500)
    min_cal_samples: int = Field(default=12, ge=3)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_split_ratios(self) -> Self:
        """校验训练与校准比例之和严格小于 0.95，保证留出评估窗口非空。"""
        if self.train_ratio + self.cal_ratio >= 0.95:
            raise ValueError("train_ratio 与 cal_ratio 之和必须小于 0.95，以为留出评估集保留空间")
        return self


class TrainingJobEntry(BaseModel):
    """单并发后台消费者研究训练任务状态条目。"""

    job_id: str = Field(min_length=1)
    job_type: str = Field(min_length=1)
    status: TrainingJobStatus = "queued"
    progress: float = Field(ge=0.0, le=1.0, default=0.0)
    pid: int | None = None
    request_json: str = "{}"
    artifact_dir: str | None = None
    result_json: str | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class GoldUnifiedManifest(BaseModel):
    """黄金联合模型版本包（gold_unified）完整绑定清单。"""

    version_id: str = Field(min_length=1)
    backbone_family: BackboneKind
    backbone_checkpoint_sha256: str = Field(min_length=1)
    lora_adapter_relpath: str | None = None
    lora_adapter_sha256: str | None = None
    fusion_head_relpath: str = "fusion_head.json"
    fusion_head_sha256: str = Field(min_length=1)
    calibration_relpath: str = "calibration.json"
    calibration_sha256: str = Field(min_length=1)
    feature_version: str = Field(min_length=1)
    label_version: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    target_instruments: list[str] = Field(default_factory=list)
    freqs: list[str] = Field(default_factory=list)
    horizons: list[HoldingPeriod] = Field(default_factory=list)
    split_config: dict[str, str | int | float] = Field(default_factory=dict)
    sampling_manifest: dict[str, dict[str, float | int]] = Field(default_factory=dict)
    validation_summary: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    created_at: AwareDatetime
