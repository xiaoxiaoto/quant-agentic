"""Kronos 多周期 K 线研究、回测与推理领域模型。"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from src.contracts.domains.market_bar import KLineSource
from src.contracts.enums.trading import HoldingPeriod

KronosFreq = Literal["m5", "m15", "m30", "m60", "4h", "day", "week"]
KronosTrainMode = Literal["calibration_only", "backbone_finetune"]


class KronosPredictedBar(BaseModel):
    """单根 Kronos 预测 K 线。"""

    bar_time: AwareDatetime = Field(description="预测 K 线时间戳")
    open_price: float = Field(gt=0.0, description="预测开盘价")
    high_price: float = Field(gt=0.0, description="预测最高价")
    low_price: float = Field(gt=0.0, description="预测最低价")
    close_price: float = Field(gt=0.0, description="预测收盘价")
    volume: float = Field(default=0.0, ge=0.0, description="预测成交量")


class KronosDatasetManifest(BaseModel):
    """Kronos 多周期 K 线数据集目录元信息清单。"""

    dataset_id: str = Field(description="数据集唯一标识")
    dataset_dir: str = Field(description="数据集目录绝对路径")
    product_code: str = Field(description="标的编码（如 SGE-Au99.99、WG-XAUUSD）")
    freq: KronosFreq = Field(description="K 线周期")
    kline_source: KLineSource | None = Field(default=None, description="K 线采集来源")
    context_length: int = Field(ge=16, le=512, description="历史回看窗口（K 线根数）")
    stride: int = Field(ge=1, description="样本采样步长")
    horizons: list[HoldingPeriod] = Field(description="目标持有期列表")
    horizon_steps: dict[str, int] = Field(default_factory=dict, description="各持有期对应的前瞻 K 线步数")
    total_bars: int = Field(ge=0, description="对齐后的 K 线总条数")
    sample_counts: dict[str, int] = Field(default_factory=dict, description="各持有期有效样本数")
    start_time: str | None = Field(default=None, description="最早 K 线时刻")
    end_time: str | None = Field(default=None, description="最晚 K 线时刻")
    spread_pct: float = Field(default=0.002, gt=0.0, lt=0.05, description="估算买卖点差比例")
    buy_fee_rate: float = Field(default=0.0, ge=0.0, description="买入费率")
    sell_fee_rate: float = Field(default=0.004, ge=0.0, description="卖出费率")
    created_at: datetime = Field(description="数据集生成时间")


class KronosFinetuneSummary(BaseModel):
    """Kronos 主干微调摘要。"""

    enabled: bool = Field(default=False, description="是否执行了微调")
    finetune_horizon: HoldingPeriod | None = Field(default=None, description="主干微调使用的目标持有期")
    use_lora: bool = Field(default=False, description="是否启用 LoRA 低秩微调")
    lora_rank: int | None = Field(default=None, ge=1, description="LoRA 秩（r）")
    lora_alpha: float | None = Field(default=None, gt=0.0, description="LoRA 缩放系数")
    lora_adapted_layers: int = Field(default=0, ge=0, description="注入 LoRA 的线性层数量")
    trainable_params: int = Field(default=0, ge=0, description="可训练参数量")
    total_params: int = Field(default=0, ge=0, description="总参数量")
    epochs: int = Field(default=0, ge=0, description="微调轮数")
    learning_rate: float = Field(default=0.0, ge=0.0, description="学习率")
    sample_count: int = Field(default=0, ge=0, description="微调窗口数")
    best_val_loss: float | None = Field(default=None, description="最佳验证损失")
    checkpoint_saved: bool = Field(default=False, description="是否已保存微调权重")


class KronosHorizonBacktestMetrics(BaseModel):
    """单个持有期的严格样本外预测评估指标。"""

    horizon: HoldingPeriod = Field(description="持有期")
    sample_count: int = Field(ge=0, description="样本外样本数")
    mae: float = Field(ge=0.0, description="净收益平均绝对误差")
    directional_accuracy: float = Field(ge=0.0, le=1.0, description="扣费净收益正负方向准确率")
    gross_directional_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="毛价格涨跌方向准确率（原始预测收益率与实际收盘价涨跌一致的比例）",
    )
    positive_pred_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="预测扣费净收益为正的样本占比",
    )
    positive_actual_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="实际扣费净收益为正的样本占比",
    )
    brier_score: float = Field(ge=0.0, le=1.0, description="校准概率 Brier 分数")
    lcb_coverage: float = Field(ge=0.0, le=1.0, description="实际净收益不低于置信下界的覆盖率")
    ic: float | None = Field(default=None, description="皮尔逊信息系数")
    rank_ic: float | None = Field(default=None, description="斯皮尔曼秩信息系数")
    mean_predicted_return: float = Field(description="平均预测净收益率")
    mean_actual_return: float = Field(description="平均实际净收益率")


class KronosExperimentRecord(BaseModel):
    """单次 Kronos 多周期 K 线训练的实验元数据记录。"""

    experiment_name: str = Field(description="实验名称")
    run_id: str = Field(description="唯一运行标识")
    dataset_id: str = Field(description="使用的数据集标识")
    dataset_dir: str = Field(description="使用的数据集目录")
    product_code: str = Field(description="标的编码")
    freq: KronosFreq = Field(description="K 线周期")
    train_mode: KronosTrainMode = Field(description="训练模式")
    context_length: int = Field(ge=16, le=512, description="历史回看窗口")
    horizons: list[HoldingPeriod] = Field(description="训练的持有期列表")
    holdout_ratio: float = Field(ge=0.0, lt=1.0, description="尾部独立留出比例")
    holdout_start_at: datetime | None = Field(default=None, description="留出区起始时刻")
    holdout_end_at: datetime | None = Field(default=None, description="留出区结束时刻")
    oos_summary: dict[str, dict[str, float]] = Field(default_factory=dict, description="各持有期滚动样本外摘要")
    finetune_summary: KronosFinetuneSummary = Field(default_factory=KronosFinetuneSummary, description="微调摘要")
    staging_dir: str = Field(description="暂存产物目录")
    exported_model_dir: str | None = Field(default=None, description="已导出的不可变模型目录")
    created_at: datetime = Field(description="实验记录创建时间")


class KronosActiveAssets(BaseModel):
    """已登记的 Kronos 上游源码、预训练权重与分词器本地路径。"""

    source: str | None = Field(default=None, description="本地缓存的 Kronos 上游源码目录")
    model: str = Field(description="预训练权重目录")
    model_name: str | None = Field(default=None, description="Hugging Face 预训练模型仓库名")
    tokenizer: str = Field(description="分词器目录")
    model_revision: str | None = Field(default=None, description="预训练模型提交 SHA")
    tokenizer_revision: str | None = Field(default=None, description="分词器提交 SHA")
