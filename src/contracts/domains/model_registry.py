"""SQLite 模型注册表与消融实验记录领域契约。"""

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from src.contracts.enums.trading import ModelStage, SessionFactorAblation, SessionMode


class BaseFactorSpec(BaseModel):
    """TimesFM / Kronos 通用 LoRA 底座生成融合因子的冻结口径（训练与线上必须一致）。"""

    timesfm_model_id: str = Field(min_length=1, description="TimesFM LoRA 通用底座模型标识")
    kronos_model_id: str = Field(min_length=1, description="Kronos LoRA 通用底座模型标识")
    forecast_steps: int = Field(ge=1, le=256, description="底座向前预测的 K 线根数")
    timesfm_context_length: int = Field(ge=32, le=15360, description="TimesFM 推理上下文长度")
    kronos_context_length: int = Field(ge=16, le=512, description="Kronos 推理上下文长度")
    min_context: int = Field(default=32, ge=8, le=512, description="生成因子所需的最少历史 K 线根数")
    kronos_sample_count: int = Field(default=8, ge=1, le=64, description="Kronos 独立路径采样次数")
    stride: int = Field(default=1, ge=1, le=96, description="按绝对索引对齐的推理步长，区间内沿用最近一次因子")
    seed: int = Field(default=42, description="Kronos 采样随机种子")


class FusionBarFeatureSource(BaseModel):
    """融合模型复用训练因子所需的点时行情与底座血缘。"""

    product_code: str = Field(min_length=1)
    interval: Literal["day", "m60", "m15"]
    source: str = Field(min_length=1)
    first_bar_time: AwareDatetime
    spread_pct: float = Field(ge=0.0, lt=0.05, allow_inf_nan=False)
    hmm_model_id: str | None = None
    base_factors: BaseFactorSpec | None = Field(default=None, description="通用 LoRA 底座因子口径，未启用为 None")
    session_mode: SessionMode | None = Field(default=None, description="融合模型绑定的盘型模式，未启用为 None")
    session_ablation: SessionFactorAblation | None = Field(
        default=None,
        description="融合模型绑定的盘段因子消融分组，未启用为 None",
    )


class ModelRegistryEntry(BaseModel):
    """统一模型注册表条目，记录产物路径、完整性校验、底座血缘与准入阶段。"""

    model_id: str = Field(min_length=1, description="全局唯一模型版本标识")
    family: Literal["timesfm", "kronos", "hmm", "fusion_lgb", "qlib", "lightgbm", "gold_unified"] = Field(
        description="模型家族分类",
    )
    instrument_id: str = Field(default="ALL", min_length=1, description="适用标的编码，共享底座为 ALL")
    artifact_dir: str = Field(min_length=1, description="磁盘模型权重与清单目录路径")
    checksum_sha256: str = Field(min_length=1, description="产物目录校验和摘要")
    parent_model_ids: list[str] = Field(
        default_factory=list,
        description="融合头训练 OOF 时强绑定的上游底座模型标识列表",
    )
    data_cutoff_at: datetime | None = Field(default=None, description="训练数据截止时间（UTC）")
    calibrated_until: datetime | None = Field(default=None, description="独立校准窗口截止时间（UTC）")
    metrics: dict[str, float | int | str | bool | None] = Field(
        default_factory=dict,
        description="样本外收益、风险与校准指标快照",
    )
    stage: ModelStage = Field(default=ModelStage.CANDIDATE, description="当前生命周期阶段")
    created_at: datetime = Field(description="注册创建时间（UTC）")
    updated_at: datetime = Field(description="最后状态变更时间（UTC）")


class ExperimentRunEntry(BaseModel):
    """离线消融与滚动验证实验记录。"""

    run_id: str = Field(min_length=1, description="实验唯一标识")
    experiment_code: str = Field(min_length=1, description="消融实验代号（如 E00-E11）")
    backend: str = Field(min_length=1, description="使用的模型或策略后端")
    instrument_id: str = Field(min_length=1, description="实验标的编码")
    metrics: dict[str, float | int | str | bool | None] = Field(
        default_factory=dict,
        description="实验评估指标集合",
    )
    notes: str = Field(default="", description="实验说明与口径备注")
    created_at: datetime = Field(description="实验记录创建时间（UTC）")
