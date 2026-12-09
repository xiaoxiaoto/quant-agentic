"""通用底座（TimesFM / Kronos LoRA）多品种多周期微调请求与报告契约。"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from src.contracts.domains.model_registry import ModelRegistryEntry

BaseFamily = Literal["timesfm", "kronos"]
BaseInterval = Literal["day", "m60", "m15"]


class UniversalBaseTrainRequest(BaseModel):
    """TimesFM / Kronos LoRA 通用底座多品种多周期微调请求。"""

    products: list[str] = Field(
        default_factory=lambda: ["WG-XAUUSD", "SGE-Au99.99", "CMBC-JCJ"],
        min_length=1,
        description="参与混合训练的 K 线品种编码列表",
    )
    intervals: list[BaseInterval] = Field(
        default_factory=lambda: ["day", "m60", "m15"],
        min_length=1,
        description="参与混合训练的 K 线周期列表",
    )
    kline_source: str | None = Field(
        default=None,
        max_length=64,
        description="可选单一 K 线来源锁（指定后仅使用该来源且严格校验 available_at）",
    )
    data_cutoff_at: AwareDatetime = Field(description="训练样本可用时间硬上限（UTC），杜绝后续融合泄漏")
    families: list[BaseFamily] = Field(
        default_factory=lambda: ["timesfm", "kronos"],
        min_length=1,
        description="要微调的通用底座家族",
    )
    forecast_steps: int = Field(default=5, ge=1, le=64, description="通用底座预测步数（TimesFM 与 Kronos 必须一致）")
    timesfm_context_length: int = Field(default=128, ge=32, le=512, description="TimesFM 上下文窗口长度")
    kronos_context_length: int = Field(default=128, ge=16, le=512, description="Kronos 上下文窗口长度")
    max_samples_per_series: int = Field(default=256, ge=8, le=4096, description="单品种单周期最大采样配额")
    high_freq_stride: int = Field(default=4, ge=1, le=64, description="m15/m60 高频窗口去重叠步长")
    epochs: int = Field(default=3, ge=1, le=30, description="LoRA 微调轮数")
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1e-1, allow_inf_nan=False, description="微调学习率")
    batch_size: int = Field(default=4, ge=1, le=64, description="微调批大小")
    lora_rank: int = Field(default=16, ge=1, le=128, description="LoRA 秩（rank）")
    lora_alpha: float = Field(default=32.0, gt=0.0, le=512.0, allow_inf_nan=False, description="LoRA 缩放系数")
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0, allow_inf_nan=False, description="LoRA Dropout 比例")
    seed: int = Field(default=42, description="固定随机种子")
    global_val_boundary_utc: AwareDatetime | None = Field(
        default=None,
        description="可选显式统一的全局 UTC 训练/验证分界时刻（所有序列共享）",
    )
    strict_global_val_split: bool = Field(
        default=True,
        description="是否强制使用全局统一 UTC 验证边界切分（禁止逐序列独立比例回退）",
    )


class SeriesTrainingLineage(BaseModel):
    """单个实际参与底座微调的 K 线序列分家族血缘证明。"""

    family: BaseFamily | None = Field(default=None, description="实际消费该序列样本的底座家族")
    product: str = Field(description="品种编码")
    interval: BaseInterval = Field(description="K 线周期")
    source: str | None = Field(default=None, description="锁定的 K 线来源")
    bar_count: int = Field(ge=0, description="截止前参与加载的 K 线根数")
    sample_count: int = Field(ge=0, description="实际构造的训练与验证/校准样本窗口总数")
    train_sample_count: int = Field(default=0, ge=0, description="实际送入训练器的训练样本数")
    val_sample_count: int = Field(default=0, ge=0, description="实际送入训练器的验证或校准样本数")
    first_bar_time: AwareDatetime | None = Field(default=None, description="序列首柱时间（UTC）")
    last_bar_time: AwareDatetime | None = Field(default=None, description="序列末柱时间（UTC）")
    context_start_time: AwareDatetime | None = Field(default=None, description="入样上下文最早柱时间（UTC）")
    context_end_time: AwareDatetime | None = Field(default=None, description="入样上下文最晚柱时间（UTC）")
    target_start_time: AwareDatetime | None = Field(default=None, description="入样标签最早柱时间（UTC）")
    target_end_time: AwareDatetime | None = Field(default=None, description="入样标签最晚柱时间（UTC）")
    max_available_at: AwareDatetime | None = Field(default=None, description="所有入样柱最晚可用时间（UTC）")
    train_max_target_available_at: AwareDatetime | None = Field(
        default=None, description="训练集标签最晚成熟可用时刻（UTC）"
    )
    val_min_anchor_time: AwareDatetime | None = Field(default=None, description="验证集最早锚点时刻（UTC）")
    global_val_boundary_utc: AwareDatetime | None = Field(
        default=None, description="本次切分使用的统一全局 UTC 验证边界"
    )
    data_hash: str = Field(default="", description="参与序列的 SHA256 哈希")
    sample_hash: str = Field(default="", description="实际入样窗口集合的 SHA256 哈希")
    session_coverage: dict[str, float] = Field(
        default_factory=dict,
        description="各国际盘段（asia/europe/us）及欧盘与美盘重叠区间的样本覆盖率",
    )


class UniversalBaseTrainReport(BaseModel):
    """通用底座 LoRA 训练与登记结果汇总。"""

    entries: list[ModelRegistryEntry]
    series_bars: dict[str, int]
    series_lineage: list[SeriesTrainingLineage] = Field(default_factory=list, description="各参与序列的血缘证明")
    data_cutoff_at: AwareDatetime
