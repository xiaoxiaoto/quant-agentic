"""Kronos 日频研究与回测领域模型。"""

from __future__ import annotations

from datetime import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.contracts.domains.feature import ModelPrediction


class KronosDatasetManifest(BaseModel):
    """Kronos 日频数据集快照清单。"""

    dataset_dir: str
    freq: Literal["day"] = "day"
    days: list[str] = Field(default_factory=list)
    start_date: str
    end_date: str
    dataset_id: str
    model_product: str
    execution_product: str
    coverage: dict[str, int] = Field(default_factory=dict)
    missing_volume: int = 0
    missing_amount: int = 0


class KronosCalibrationFit(BaseModel):
    """Kronos 两步预测收益校准拟合参数。"""

    sample_count: int = 0
    eligible: bool = False
    proxy: bool | None = None
    intercept: float | None = None
    coefficient: float | None = None
    residuals: list[float] = Field(default_factory=list)
    residual_std: float | None = None
    q10: float | None = None


class KronosCalibratedForecast(BaseModel):
    """Kronos 两步收盘预测经收益校准后的强类型预测结果。"""

    prediction: ModelPrediction
    close_forecast: list[float]
    is_proxy: bool

    def to_signal_payload(self) -> dict[str, Any]:
        """序列化为持久化日频信号所需的扁平字典结构。"""
        return {
            **self.prediction.model_dump(mode="json"),
            "close_forecast": list(self.close_forecast),
            "is_proxy": self.is_proxy,
        }


class KronosFoldMetrics(BaseModel):
    """Kronos 单个 Walk-Forward 滚动折或留出集评估指标。"""

    eval_start: str
    eval_end: str
    samples: int
    train_samples: int
    validation_samples: int
    training_until: str | None = None
    validation_until: str | None = None
    calibration_until: str
    mae: float
    zero_shot_mae: float


class KronosExperimentRecord(BaseModel):
    """单次 Kronos 日频研究实验记录。"""

    model_config = ConfigDict(extra="allow")

    run_id: str
    experiment_name: str
    dataset_id: str
    dataset_dir: str
    staging_dir: str
    upstream: str
    assets: dict[str, Any] = Field(default_factory=dict)
    checkpoint: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    holdout_start: str
    calibrated_until: str
    proxy_calibration: KronosCalibrationFit
    bank_calibration: KronosCalibrationFit
    eligible_candidate: bool
    folds: list[KronosFoldMetrics] = Field(default_factory=list)
    execution_product: str
    horizon: str = "1d"
    exported_model_dir: str | None = None
    exported_model_dirs: list[str] = Field(default_factory=list)


class KronosPredictionMetrics(BaseModel):
    """Kronos 样本外预测层指标。"""

    samples: int
    mae: float | None = None
    zero_shot_mae: float | None = None
    direction_accuracy: float | None = None
    calibration_samples: int = 0
    calibration_eval_samples: int = 0
    win_probability_brier: float | None = None
    lcb_coverage: float | None = None
    labeled_samples: int = 0
    timesfm_mae: float | None = None
    timesfm_status: str = "DISABLED"


class KronosBacktestBaselines(BaseModel):
    """Kronos 回测交易层基准收益率。"""

    cash: float = 0.0
    buy_hold: float = 0.0
    dca: float = 0.0


class KronosTradingMetrics(BaseModel):
    """Kronos 样本外交易层影子仿真指标。"""

    trading_days: int
    covered_windows: int
    coverage: float
    round_trips: int
    net_return: float
    max_drawdown: float
    turnover_cny: float
    fees_cny: float
    risk_state: str
    fills: list[dict[str, Any]] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    reasons: dict[str, int] = Field(default_factory=dict)
    baselines: KronosBacktestBaselines


class KronosClock(BaseModel):
    """北京时间日频交易时钟。"""

    model_config = ConfigDict(extra="forbid")

    freeze: time = time(16, 30)
    execution_start: time = time(10)
    execution_end: time = time(10, 15)

    @model_validator(mode="after")
    def _validate_clock(self) -> KronosClock:
        """校验当日执行窗口和日棒收盘后的冻结时点。"""
        if not time(15, 30) <= self.freeze or not self.execution_start < self.execution_end < self.freeze:
            raise ValueError("Kronos 执行窗口必须早于日线冻结时间，冻结时间不得早于 15:30")
        return self
