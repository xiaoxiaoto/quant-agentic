"""SQLite 模型注册表与消融实验记录领域契约。"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.contracts.enums.trading import ModelStage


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
