"""交易、费率与行情门禁配置。"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings


class DecisionNetReturnPolicy(BaseModel):
    """多期限净收益仲裁与交易门槛配置。"""

    entry_threshold: float = Field(ge=-0.1, le=0.2, allow_inf_nan=False)
    exit_threshold: float = Field(ge=-0.2, le=0.05, allow_inf_nan=False)
    lambda_downside: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)
    lambda_uncertainty: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)
    use_lcb_gate: bool = True
    allow_position_additions: bool = True
    regime_drawdown_gate_pct: float = Field(default=0.0, ge=0.0, le=0.5, allow_inf_nan=False)
    regime_drawdown_force_exit: bool = False
    regime_drawdown_reentry_ratio: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    regime_drawdown_lookback_days: int = Field(default=28, ge=1, le=365)
    min_hold_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cost_deadband_multiplier: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_threshold_order(self) -> "DecisionNetReturnPolicy":
        if self.exit_threshold > self.entry_threshold:
            raise ValueError("平仓阈值不得高于开仓阈值")
        return self


class LiveAuxiliaryStrategyConfig(BaseModel):
    """实盘并行评估的辅助策略配置（如 12-08 四盘型波段模型）。"""

    strategy_id: str = Field(min_length=1, description="策略唯一标识")
    strategy_label: str = Field(min_length=1, description="策略中文展示名称")
    model_id: str = Field(min_length=1, description="SQLite 模型注册表中的融合模型标识")
    session_mode: Literal["asia", "europe", "us", "fused"] | None = Field(
        default=None,
        description="关联盘型模式",
    )
    holdout_verified: bool = Field(
        default=False,
        description="是否已通过留出集正式验收；未通过时强制仅生成 RESEARCH_ONLY 提醒",
    )
    verification_note: str = Field(
        default="未通过留出集验收，仅作研究观察参考，严禁直接执行",
        description="验收与风控风险提示说明",
    )
    entry_threshold: float = Field(default=0.0, ge=-0.1, le=0.2, allow_inf_nan=False)
    exit_threshold: float = Field(default=-0.004, ge=-0.2, le=0.05, allow_inf_nan=False)
    lambda_downside: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)
    lambda_uncertainty: float = Field(default=0.0, ge=0.0, le=10.0, allow_inf_nan=False)
    use_lcb_gate: bool = True
    allow_position_additions: bool = True
    cooldown_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_threshold_order(self) -> "LiveAuxiliaryStrategyConfig":
        """校验辅助策略平仓阈值不得高于开仓阈值。"""
        if self.exit_threshold > self.entry_threshold:
            raise ValueError("辅助策略平仓阈值不得高于开仓阈值")
        return self


class TradingSettings(BaseSettings):
    """交易费率、默认参数、存储路径与行情异常监控阈值配置。"""

    data_dir: str = "data"
    buy_fee_rate: float = Field(default=0.0, ge=0.0, lt=1.0, allow_inf_nan=False)
    sell_fee_rate: float = Field(default=0.004, ge=0.0, lt=1.0, allow_inf_nan=False)
    default_product_code: str = Field(default="GOLD_ACCUMULATION", min_length=1)
    default_trade_grams: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    default_initial_cash: float = Field(default=100000.0, gt=0.0, allow_inf_nan=False)
    stale_quote_threshold_seconds: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    spread_anomaly_threshold: float = Field(default=0.01, gt=0.0, lt=1.0, allow_inf_nan=False)
    synthetic_paper_quote_enabled: bool = False
    synthetic_paper_reference_product: str = Field(default="CMBC-JCJ", min_length=1)
    synthetic_paper_spread_pct: float = Field(default=0.002, gt=0.0, lt=0.05, allow_inf_nan=False)
    live_reference_assist_enabled: bool = False
    live_reference_spread_pct: float = Field(default=0.002, gt=0.0, lt=0.05, allow_inf_nan=False)
    basis_reference_product: str = Field(default="SGE-Au99.99", min_length=1)
    daily_loss_trigger_pct: float = Field(default=0.01, gt=0.0, lt=1.0, allow_inf_nan=False)
    weekly_loss_trigger_pct: float = Field(default=0.03, gt=0.0, lt=1.0, allow_inf_nan=False)
    portfolio_max_gold_exposure_pct: float = Field(default=0.60, gt=0.0, le=1.0, allow_inf_nan=False)
    signal_cooldown_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    decision_net_return_policy: DecisionNetReturnPolicy | None = None
    live_auxiliary_strategies: tuple[LiveAuxiliaryStrategyConfig, ...] = Field(default=())
    trading_holidays: tuple[date, ...] = Field(default=())
    backtest_rfq_delay_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    decision_quote_max_age_seconds: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    paper_execution_delay_seconds: float = Field(default=3.0, ge=0.0, le=60.0, allow_inf_nan=False)
    rfq_max_fill_grams: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @field_validator("live_auxiliary_strategies", mode="before")
    @classmethod
    def _normalize_auxiliary_strategies(cls, value: object) -> object:
        """将空白环境变量归一化为空元组。"""
        if value is None:
            return ()
        if isinstance(value, str) and not value.strip():
            return ()
        return value

    @field_validator("rfq_max_fill_grams", mode="before")
    @classmethod
    def _normalize_optional_rfq_max_fill_grams(cls, value: object) -> object:
        """将空白环境变量归一化为 None（表示全额成交）。"""
        if isinstance(value, str) and not value.strip():
            return None
        return value
