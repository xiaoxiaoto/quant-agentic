"""基准策略与评估指标领域模型。

用于基准策略评测、消融对比及影子运行绩效归因分析。
"""

from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from src.contracts.domains.quote import QuoteRaw


class BacktestTradeRecord(BaseModel):
    """影子回测中的单笔成交明细记录。"""

    timestamp: datetime = Field(
        description="成交时间戳",
    )
    action: Literal["BUY", "SELL"] = Field(
        description="交易方向（BUY 买入 / SELL 卖出）",
    )
    price: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="实际成交单价（元/克）",
    )
    grams: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="实际成交克重",
    )
    fee: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="本笔成交手续费（元）",
    )
    realized_pnl: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="平仓卖出产生的已实现盈亏（元）",
    )


class BacktestKLineBar(BaseModel):
    """回测区间对应时间周期的单根 OHLC K 线。"""

    bar_time: datetime = Field(
        description="K 线起始时间戳",
    )
    open_price: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="开盘价",
    )
    high_price: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="最高价",
    )
    low_price: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="最低价",
    )
    close_price: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="收盘价",
    )

    @model_validator(mode="after")
    def _validate_ohlc(self) -> "BacktestKLineBar":
        """校验 K 线最高价与最低价满足 OHLC 关系约束。"""
        if self.low_price > min(self.open_price, self.close_price):
            raise ValueError("最低价（low_price）不得高于开盘价或收盘价")
        if self.high_price < max(self.open_price, self.close_price):
            raise ValueError("最高价（high_price）不得低于开盘价或收盘价")
        return self


class BaselineMetrics(BaseModel):
    """基准策略评估指标。

    衡量买入持有、定投及现金策略在历史回测中的绩效表现。
    """

    strategy_name: str = Field(
        description="基准策略名称（如 BUY_AND_HOLD, DCA, CASH_ONLY）",
    )
    total_return_pct: float = Field(
        description="回测区间累计总收益率",
    )
    annualized_return_pct: float = Field(
        description="换算年化收益率",
    )
    max_drawdown_pct: float = Field(
        description="回测区间最大动态回撤幅度",
    )
    sharpe_ratio: float | None = Field(
        default=None,
        description="年化夏普比率",
    )
    total_trades: int = Field(
        default=0,
        description="回测期间发生的交易总笔数",
    )
    total_fee_cny: float = Field(
        default=0.0,
        description="回测期间累计扣除的交易手续费总额（元）",
    )
    final_equity: float = Field(
        default=0.0,
        description="回测期末账户总权益金额（元）",
    )


class BaselineComparisonReport(BaseModel):
    """多基准横向对比报告。"""

    report_id: str = Field(
        description="对比报告唯一标识",
    )
    as_of: datetime = Field(
        description="报告评估生成时间戳",
    )
    metrics: list[BaselineMetrics] = Field(
        default_factory=list,
        description="各基准策略绩效指标列表",
    )
    best_strategy: str = Field(
        default="",
        description="横向评测表现最优的策略名称",
    )
    summary: str = Field(
        default="",
        description="基准评测综合结论描述",
    )


class ShadowRunReport(BaseModel):
    """影子运行与回测验证综合绩效报告。"""

    run_id: str = Field(
        description="影子运行唯一标识",
    )
    start_time: datetime = Field(
        description="运行评估区间起始时间戳",
    )
    end_time: datetime = Field(
        description="运行评估区间截止时间戳",
    )
    initial_cash: float = Field(
        description="初始本金规模（元）",
    )
    final_equity: float = Field(
        description="期末账户总资产净值（元）",
    )
    total_return_pct: float = Field(
        description="区间扣费累计净收益率",
    )
    annualized_return_pct: float = Field(
        description="区间换算年化收益率",
    )
    max_drawdown_pct: float = Field(
        description="历史最大动态净值回撤",
    )
    sharpe_ratio: float | None = Field(
        default=None,
        description="未调整标准夏普比率",
    )
    deflated_sharpe: float | None = Field(
        default=None,
        description="多重检验修正指标；当前未实现，返回空值",
    )
    total_trades: int = Field(
        default=0,
        description="累计成交交易笔数",
    )
    winning_trades: int = Field(
        default=0,
        description="盈利交易笔数",
    )
    win_rate: float = Field(
        default=0.0,
        description="平仓交易胜率比例（盈利卖出笔数 / 已完成卖出笔数）",
    )
    total_fees_cny: float = Field(
        default=0.0,
        description="累计发生的实际手续费总额（元），滑点已计入成交价格",
    )
    summary: str = Field(
        default="",
        description="影子运行绩效评价总结",
    )
    trades: list[BacktestTradeRecord] = Field(
        default_factory=list,
        description="回测期间逐笔成交明细（用于 K 线买卖点标注）",
    )


class BacktestSummary(BaseModel):
    """历史回测与被动基准横向对比汇总报告。"""

    product_code: str = Field(
        description="回测标的产品编码",
    )
    quote_count: int = Field(
        default=0,
        description="纳入回测的有效行情条数",
    )
    kline_interval: str | None = Field(
        default=None,
        description="回测对应的 K 线时间周期（如 m1/m5/m15/m30/m60/day）",
    )
    kline_bars: list[BacktestKLineBar] = Field(
        default_factory=list,
        description="回测区间对应时间周期的 OHLC K 线序列",
    )
    shadow_report: ShadowRunReport = Field(
        description="全链路策略影子仿真绩效报告",
    )
    baseline_report: BaselineComparisonReport = Field(
        description="现金、买入持有与定投基准对比报告",
    )
    excess_return_vs_buy_and_hold: float | None = Field(
        default=None,
        description="相对买入持有基准的累计超额收益率",
    )
    excess_return_vs_dca: float | None = Field(
        default=None,
        description="相对定投基准的累计超额收益率",
    )
    is_proxy_cost_backtest: bool = Field(
        default=False,
        description="回测输入是否包含合成双边报价（代理成本回测）",
    )
    synthetic_quote_count: int = Field(
        default=0,
        ge=0,
        description="回测输入中合成双边报价条数",
    )


class BacktestReferenceSourceProtocol(Protocol):
    """回测编排读取参考行情与基准价序列的只读协议。"""

    def load_reference_quotes(
        self,
        product_code: str,
        *,
        spread_pct: float,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[QuoteRaw]: ...

    def get_basis_series(self) -> tuple[list[datetime], list[float]]: ...
