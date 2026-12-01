"""Kronos 日频研究、回测、导出与执行 API 请求/响应模型。"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from src.contracts.domains.account import BankStatementItem
from src.contracts.domains.kronos import (
    KronosDatasetManifest,
    KronosExperimentRecord,
    KronosFoldMetrics,
    KronosPredictionMetrics,
    KronosTradingMetrics,
)


class KronosRequest(BaseModel):
    """禁止未声明的研究参数。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class KronosStatusResponse(BaseModel):
    """Kronos 日频研究运行时状态响应。"""

    freq: Literal["day"] = "day"
    model_product: str
    execution_product: str
    assets_ready: bool
    latest_dataset: KronosDatasetManifest | None = None
    experiment_count: int = 0


class KronosPrepareRequest(KronosRequest):
    """积存金日线快照参数。"""

    freq: Literal["day"] = Field(default="day", description="K 线周期（仅支持日线）")
    start_date: date | None = Field(default=None, description="可选起始日期")
    end_date: date | None = Field(default=None, description="可选结束日期")
    output_dir: str | None = Field(default=None, min_length=1, description="数据集输出目录（可选）")


class KronosPrepareReport(BaseModel):
    """Kronos 日频数据集冻结报告。"""

    manifest: KronosDatasetManifest


class KronosTrainRequest(KronosRequest):
    """主干及收益校准训练参数。"""

    dataset_dir: str | None = Field(default=None, min_length=1, description="数据集目录（留空继承上游）")
    experiment_name: str = Field(default="kronos_gold_daily", min_length=1, max_length=120, description="实验名称")
    train_mode: Literal["calibration_only", "backbone_finetune"] = Field(
        default="calibration_only", description="训练模式"
    )
    lookback: int = Field(default=128, ge=16, le=510, description="历史回看窗口（交易日数）")
    holdout_days: int = Field(default=126, ge=10, description="样本外留出交易日数")
    seed: int = Field(default=42, ge=0, le=2**32 - 1, description="随机种子")
    finetune_epochs: int = Field(default=1, ge=1, le=20, description="主干微调轮数")


class KronosTrainReport(BaseModel):
    """Kronos 滚动训练与校准报告。"""

    experiment: KronosExperimentRecord
    walk_forward_folds: list[KronosFoldMetrics] = Field(default_factory=list)
    holdout: KronosFoldMetrics
    sample_count: int


class KronosBacktestRequest(KronosRequest):
    """积存金样本外回放参数。"""

    run_id: str | None = Field(default=None, min_length=1, description="实验批次号（留空继承上游）")
    dataset_dir: str | None = Field(default=None, min_length=1, description="数据集目录（留空继承实验数据集）")
    model_dir: str | None = Field(default=None, min_length=1, description="模型产物目录（优先于实验批次号）")
    start_date: date | None = Field(default=None, description="可选回测起始日期")
    end_date: date | None = Field(default=None, description="可选回测结束日期")
    execution: Literal["proxy", "bank"] = Field(default="proxy", description="回测执行价格口径")


class KronosBacktestReport(BaseModel):
    """Kronos 严格样本外 PIT 回测报告。"""

    run_id: str
    dataset_id: str
    validation_level: Literal["V0", "V1"]
    prediction: KronosPredictionMetrics
    trading: KronosTradingMetrics
    double_cost_net_return: float
    passed: bool


class KronosExportRequest(KronosRequest):
    """导出并核验版本化模型。"""

    run_id: str | None = Field(default=None, min_length=1, description="实验批次号（留空继承上游）")
    output_model_dir: str | None = Field(default=None, min_length=1, description="模型导出目录（可选）")


class KronosExportReport(BaseModel):
    """不可变 Kronos 模型包导出与校验报告。"""

    run_id: str
    output_model_dir: str
    files: dict[str, str] = Field(default_factory=dict)
    verified: bool = True


class KronosFullPipelineRequest(KronosRequest):
    """串联数据准备、训练、回放和导出。"""

    prepare: KronosPrepareRequest = Field(default_factory=KronosPrepareRequest, description="数据准备参数")
    train: KronosTrainRequest = Field(default_factory=KronosTrainRequest, description="训练与校准参数")
    backtest: KronosBacktestRequest = Field(default_factory=KronosBacktestRequest, description="样本外回测参数")
    output_model_dir: str | None = Field(default=None, min_length=1, description="可选模型导出目录")


class KronosFullPipelineReport(BaseModel):
    """一键全链路流水线执行报告。"""

    prepare: KronosPrepareReport
    train: KronosTrainReport
    backtest: KronosBacktestReport
    export: KronosExportReport


class KronosExperimentListResponse(BaseModel):
    """历史 Kronos 实验列表响应。"""

    total: int = Field(ge=0)
    experiments: list[KronosExperimentRecord] = Field(default_factory=list)


class KronosLiveFillRequest(KronosRequest):
    """录入已由用户在官方渠道完成的真实成交。"""

    alert_id: str = Field(min_length=1, description="关联提醒单标识")
    bank_order_id: str = Field(min_length=1, description="官方渠道成交单号")
    grams: float = Field(gt=0, allow_inf_nan=False, description="成交克重")
    price: float = Field(gt=0, allow_inf_nan=False, description="成交单价（元/克）")
    fee: float = Field(ge=0, allow_inf_nan=False, description="手续费（元）")
    executed_at: AwareDatetime = Field(description="实际成交时间（含时区）")


class KronosLiveReconcileRequest(KronosRequest):
    """提交同一账户的官方流水和账户快照字段。"""

    account_id: str = Field(min_length=1, description="实盘账户标识")
    as_of: AwareDatetime = Field(description="对账截止时间（含时区）")
    cash: float | None = Field(default=None, ge=0, allow_inf_nan=False, description="账户现金余额（元）")
    gold_g: float | None = Field(default=None, ge=0, allow_inf_nan=False, description="账户黄金持仓（克）")
    cost_basis: float | None = Field(default=None, ge=0, allow_inf_nan=False, description="持仓成本价（元/克）")
    statements: list[BankStatementItem] = Field(default_factory=list, description="官方银行流水明细")
