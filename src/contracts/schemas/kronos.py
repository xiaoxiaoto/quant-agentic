"""Kronos 多周期 K 线数据准备、训练、回测、导出与预测接口契约。"""

from __future__ import annotations

from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.contracts.domains.benchmark import BacktestSummary
from src.contracts.domains.kronos import (
    KronosDatasetManifest,
    KronosExperimentRecord,
    KronosFreq,
    KronosHorizonBacktestMetrics,
    KronosPredictedBar,
    KronosTrainMode,
)
from src.contracts.domains.market_bar import SGE_AU9999_PRODUCT, KLineSource
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.schemas.model import WalkForwardFoldReport


class KronosRequest(BaseModel):
    """禁止未声明的 Kronos 请求参数。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class KronosStatusResponse(BaseModel):
    """Kronos 多周期 K 线研究运行时状态总览。"""

    kronos_enabled: bool = Field(description="配置中是否启用 Kronos 推理")
    predictor_backend: str = Field(description="当前配置的预测后端")
    active_model_dir: str | None = Field(default=None, description="当前配置的线上模型目录")
    assets_ready: bool = Field(description="上游预训练权重与分词器是否就绪")
    dataset_dir: str = Field(description="数据集根目录")
    experiment_dir: str = Field(description="实验记录根目录")
    experiment_count: int = Field(ge=0, description="已登记实验总数")
    latest_dataset: KronosDatasetManifest | None = Field(default=None, description="最近一份数据集清单")


class KronosPrepareRequest(KronosRequest):
    """数据准备请求：从本地 SQLite 多周期 K 线按 PIT 构造数据集。"""

    product_code: str = Field(
        default=SGE_AU9999_PRODUCT,
        min_length=1,
        description="标的编码（如 SGE-Au99.99、WG-XAUUSD）",
    )
    freq: KronosFreq = Field(default="day", description="K 线周期（m5/m15/m30/m60/4h/day/week）")
    kline_source: KLineSource | None = Field(default=None, description="可选 K 线采集来源，缺省按标的自动选择")
    context_length: int = Field(default=64, ge=16, le=512, description="历史回看窗口（K 线根数）")
    stride: int = Field(default=1, ge=1, le=1000, description="样本采样步长")
    horizons: list[HoldingPeriod] = Field(
        default_factory=lambda: [HoldingPeriod.D1, HoldingPeriod.W1],
        min_length=1,
        description="持仓周期列表",
    )
    spread_pct: float = Field(default=0.002, gt=0.0, lt=0.05, allow_inf_nan=False, description="估算买卖点差比例")
    start_time: AwareDatetime | None = Field(default=None, description="可选起始时刻")
    end_time: AwareDatetime | None = Field(default=None, description="可选结束时刻")
    output_dir: str | None = Field(default=None, min_length=1, description="数据集输出目录（可选）")

    @model_validator(mode="after")
    def _validate_time_range(self) -> KronosPrepareRequest:
        """校验起始时间不得晚于结束时间。"""
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("数据起始时间不得晚于结束时间")
        return self


class KronosPrepareReport(BaseModel):
    """Kronos 多周期数据集准备结果。"""

    manifest: KronosDatasetManifest = Field(description="数据集清单")
    written_files: int = Field(ge=0, description="写入文件数")


class KronosTrainRequest(KronosRequest):
    """Kronos 训练、滚动评估与收益校准请求。"""

    dataset_dir: str | None = Field(default=None, min_length=1, description="数据集目录（留空继承上游）")
    experiment_name: str = Field(default="gold_kronos_kline", min_length=1, max_length=120, description="实验名称")
    train_mode: KronosTrainMode = Field(default="calibration_only", description="训练模式")
    horizons: list[HoldingPeriod] | None = Field(
        default=None, min_length=1, description="持仓周期列表（缺省继承数据集）"
    )
    n_splits: int = Field(default=3, ge=1, le=10, description="滚动验证折数")
    holdout_ratio: float = Field(default=0.2, ge=0.0, lt=0.5, allow_inf_nan=False, description="样本外留出比例")
    confidence_level: float = Field(default=0.9, gt=0.5, lt=1.0, allow_inf_nan=False, description="收益下界置信度")
    max_samples: int | None = Field(default=None, ge=30, description="每持仓周期最大训练样本数（均匀抽样）")
    seed: int = Field(default=42, ge=0, le=2**32 - 1, description="随机种子")
    sample_count: int = Field(default=8, ge=1, le=32, description="推理采样条数")
    finetune_epochs: int = Field(default=5, ge=1, le=20, description="主干微调轮数")
    finetune_horizon: HoldingPeriod | None = Field(
        default=None,
        description="主干微调目标持有期（留空优先对齐 1w，否则取首个持有期）",
    )
    finetune_lr: float = Field(default=3e-4, gt=0.0, allow_inf_nan=False, description="微调学习率")
    finetune_batch_size: int = Field(default=4, ge=1, le=32, description="微调批大小")
    finetune_weight_decay: float = Field(default=0.01, ge=0.0, le=1.0, allow_inf_nan=False, description="微调权重衰减")
    finetune_grad_clip: float = Field(
        default=3.0, gt=0.0, le=100.0, allow_inf_nan=False, description="微调梯度裁剪阈值"
    )
    use_lora: bool = Field(default=False, description="是否启用 LoRA 低秩微调")
    lora_rank: int = Field(default=16, ge=1, le=128, description="LoRA 秩（r）")
    lora_alpha: float = Field(default=32.0, gt=0.0, le=512.0, allow_inf_nan=False, description="LoRA 缩放系数（alpha）")
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0, allow_inf_nan=False, description="LoRA Dropout 比例")
    lora_target_modules: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None, min_length=1, description="可选 LoRA 目标线性层名称，留空默认匹配注意力投影层"
    )
    output_model_dir: str | None = Field(default=None, min_length=1, description="模型导出目录（可选）")


class KronosTrainReport(BaseModel):
    """Kronos 滚动训练与校准报告。"""

    experiment: KronosExperimentRecord = Field(description="实验记录")
    sample_counts: dict[str, int] = Field(default_factory=dict, description="各持仓周期训练池样本数")
    walk_forward_folds: dict[str, list[WalkForwardFoldReport]] = Field(default_factory=dict)
    trained_model_info: dict[str, object] | None = Field(default=None, description="暂存产物模型元信息")


class KronosBacktestRequest(KronosRequest):
    """严格样本外 PIT 回测请求。"""

    run_id: str | None = Field(default=None, min_length=1, description="实验批次号（留空继承上游）")
    model_dir: str | None = Field(default=None, min_length=1, description="模型产物目录（优先于实验批次号）")
    dataset_dir: str | None = Field(default=None, min_length=1, description="数据集目录（缺省继承实验数据集）")
    initial_cash: float = Field(default=100000.0, gt=0.0, allow_inf_nan=False, description="初始资金（元）")
    trade_grams_per_order: float = Field(default=2.0, gt=0.0, allow_inf_nan=False, description="单笔交易量（克）")
    dca_step_interval: int = Field(default=5, ge=1, description="定投基准间隔")
    edge_threshold: float = Field(default=0.001, allow_inf_nan=False, description="开仓净收益门槛")
    exit_threshold: float = Field(
        default=-0.005,
        le=0.0,
        allow_inf_nan=False,
        description="平仓净收益恶化阈值（低于此值触发全仓卖出）",
    )
    use_lcb_gate: bool = Field(default=False, description="开仓是否要求收益置信下界（LCB）超过门槛")
    apply_news_risk: bool = Field(default=False, description="历史回测是否启用实时新闻风控拦截")
    start_time: AwareDatetime | None = Field(default=None, description="可选回测起始（不得早于校准结束）")
    end_time: AwareDatetime | None = Field(default=None, description="可选回测结束")

    @model_validator(mode="after")
    def _validate_time_range(self) -> KronosBacktestRequest:
        """校验回测起始时间不得晚于结束时间。"""
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("回测起始时间不得晚于结束时间")
        return self

    @model_validator(mode="after")
    def _validate_thresholds(self) -> KronosBacktestRequest:
        """校验开仓阈值不低于平仓阈值。"""
        if self.edge_threshold < self.exit_threshold:
            raise ValueError("开仓阈值 edge_threshold 不得小于平仓阈值 exit_threshold")
        return self


class KronosBacktestReport(BaseModel):
    """严格样本外预测评估与交易层影子回测报告。"""

    run_id: str | None = Field(default=None, description="关联实验批次号")
    model_info: dict[str, object] = Field(default_factory=dict, description="模型元信息")
    holdout_start_at: AwareDatetime = Field(description="样本外回测起始（晚于校准结束）")
    holdout_end_at: AwareDatetime = Field(description="样本外回测结束")
    horizon_metrics: dict[str, KronosHorizonBacktestMetrics] = Field(default_factory=dict)
    mapped_horizons: dict[str, str] = Field(default_factory=dict, description="缺失持仓周期到已训练持仓周期的映射")
    backtest_summary: BacktestSummary | None = Field(default=None, description="交易层影子回测汇总")


class KronosExportRequest(KronosRequest):
    """不可变 Kronos 模型包导出请求。"""

    run_id: str | None = Field(default=None, min_length=1, description="实验批次号（留空继承上游）")
    output_model_dir: str | None = Field(
        default=None, min_length=1, description="模型导出目录（留空自动生成带版本号目录）"
    )


class KronosExportReport(BaseModel):
    """不可变 Kronos 模型包导出与校验报告。"""

    run_id: str = Field(description="导出的实验运行标识")
    output_model_dir: str = Field(description="导出目录")
    checksum_path: str = Field(description="SHA-256 校验文件路径")
    files: dict[str, str] = Field(default_factory=dict, description="相对路径到 SHA-256 的映射")
    model_info: dict[str, object] = Field(default_factory=dict, description="回读自检得到的模型元信息")
    verified: bool = Field(description="回读自检是否通过")


class KronosFullPipelineRequest(KronosRequest):
    """串联数据准备、训练、回测与导出的一键流水线请求。"""

    prepare: KronosPrepareRequest = Field(default_factory=KronosPrepareRequest)
    train: KronosTrainRequest = Field(default_factory=KronosTrainRequest)
    backtest: KronosBacktestRequest = Field(default_factory=KronosBacktestRequest)
    output_model_dir: str | None = Field(default=None, min_length=1, description="可选模型导出目录")


class KronosFullPipelineReport(BaseModel):
    """一键全链路流水线执行报告。"""

    prepare: KronosPrepareReport
    train: KronosTrainReport
    backtest: KronosBacktestReport
    export: KronosExportReport | None = None


class KronosExperimentListResponse(BaseModel):
    """历史 Kronos 实验列表响应。"""

    total: int = Field(ge=0)
    experiments: list[KronosExperimentRecord] = Field(default_factory=list)


class KronosForecastRequest(KronosRequest):
    """多周期 K 线直接预测请求。"""

    product_code: str = Field(
        default=SGE_AU9999_PRODUCT,
        min_length=1,
        description="标的编码（如 SGE-Au99.99、WG-XAUUSD）",
    )
    freq: KronosFreq = Field(default="day", description="K 线周期")
    kline_source: KLineSource | None = Field(default=None, description="可选 K 线采集来源")
    lookback: int = Field(default=64, ge=16, le=512, description="历史输入 K 线根数")
    pred_len: int = Field(default=5, ge=1, le=64, description="预测未来 K 线根数")
    as_of: AwareDatetime | None = Field(default=None, description="可选 PIT 截止时刻")
    model_dir: str | None = Field(default=None, min_length=1, description="可选指定模型目录")
    seed: int = Field(default=42, ge=0, le=2**32 - 1, description="随机种子")
    sample_count: int = Field(default=8, ge=1, le=32, description="推理采样条数")


class KronosForecastResponse(BaseModel):
    """多周期 K 线预测结果。"""

    product_code: str = Field(description="标的编码")
    freq: KronosFreq = Field(description="K 线周期")
    as_of: AwareDatetime = Field(description="推理截止时刻")
    history_bar_count: int = Field(ge=1, description="实际使用的历史 K 线根数")
    last_close: float = Field(gt=0.0, description="最新历史收盘价")
    predicted_bars: list[KronosPredictedBar] = Field(default_factory=list, description="未来预测 K 线序列")
    predicted_return: float = Field(description="终点预测收盘相对最新收盘的收益率")
    model_info: dict[str, object] = Field(default_factory=dict, description="模型元信息")
