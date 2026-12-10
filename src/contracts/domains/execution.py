"""成交模型与执行适配领域模型。

定义 RFQ（报价接受）成交请求、执行结果及非交易时段挂单契约。
"""

from datetime import datetime

from pydantic import AwareDatetime, BaseModel, Field, FiniteFloat

from src.contracts.domains.account import AccountSnapshot, OrderEvent
from src.contracts.domains.alert import AlertPayload
from src.contracts.domains.decision import Decision
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.reference_quote import ReferenceQuote
from src.contracts.enums.trading import RiskState, SessionMode, TradeDirection


class RFQRequest(BaseModel):
    """RFQ（报价接受）执行请求载荷。"""

    request_id: str = Field(
        description="请求全局唯一幂等标识",
    )
    direction: TradeDirection = Field(
        description="交易方向（买入或卖出）",
    )
    grams: float = Field(
        description="请求交易克重（克）",
    )
    decision_time: datetime = Field(
        description="产生决策的基准时间戳",
    )
    eligible_at: datetime = Field(
        description="经过系统处理延迟后最早可开始成交的时间戳",
    )
    is_programmatic: bool = Field(
        default=False,
        description="是否为程序化自动执行（False 为人工确认路径）",
    )
    limit_price: float | None = Field(
        default=None,
        description="可选委托限价（买单上限或卖单下限，元/克）",
    )
    latency_drift_pct: float = Field(
        default=0.0,
        ge=0.0,
        description="执行延迟窗口内按已实现波动率折算的额外不利价格漂移比例",
    )


class RFQFillResult(BaseModel):
    """RFQ（报价接受）模拟或真实成交回报结果。"""

    fill_id: str = Field(
        description="成交记录唯一标识",
    )
    request_id: str = Field(
        description="关联的执行请求标识",
    )
    is_filled: bool = Field(
        description="是否成功成交（若因超时、拒单或滑点超限则为 False）",
    )
    filled_price: float | None = Field(
        default=None,
        description="最终实际成交价格（元/克）",
    )
    filled_grams: float = Field(
        default=0.0,
        description="实际成交克数（克）",
    )
    fee_cny: float = Field(
        default=0.0,
        description="本次交易发生的手续费金额（元）",
    )
    slippage_cny: float = Field(
        default=0.0,
        description="相对可得报价的实际滑点偏差（元/克）",
    )
    filled_at: datetime | None = Field(
        default=None,
        description="实际撮合成交时间戳",
    )
    rejection_reason: str | None = Field(
        default=None,
        description="未成交或被拒单的具体原因说明",
    )


class BatchOrderInstruction(BaseModel):
    """非交易时段挂单指令（次开盘批量成交价机制）。"""

    instruction_id: str = Field(
        description="挂单指令唯一幂等标识",
    )
    direction: TradeDirection = Field(
        description="挂单交易方向",
    )
    requested_grams: float = Field(
        description="期望委托克数（克）",
    )
    limit_price: float = Field(
        description="期望委托限价（买单上限或卖单下限，元/克）",
    )
    placed_at: datetime = Field(
        description="提交挂单的时间戳（非交易时段内）",
    )
    target_session_open: datetime = Field(
        description="次开盘生效时间戳",
    )
    batch_price: float | None = Field(
        default=None,
        description="次开盘银行公布的批量撮合价格（元/克）",
    )
    is_executed: bool = Field(
        default=False,
        description="次开盘批量比价后是否满足条件撮合成交",
    )


class PaperStepResult(BaseModel):
    """单步本地模拟交易评估与执行结果。"""

    as_of: datetime = Field(
        description="本次评估基准时间戳",
    )
    product_code: str = Field(
        description="交易标的产品编码",
    )
    quote_id: str | None = Field(
        default=None,
        description="本次使用的行情标识",
    )
    prediction: ModelPrediction | None = Field(
        default=None,
        description="本次模型预测输出",
    )
    raw_decision: Decision | None = Field(
        default=None,
        description="元决策引擎原始建议",
    )
    approved_decision: Decision | None = Field(
        default=None,
        description="独立风控核验后的最终决策",
    )
    risk_violations: list[str] = Field(
        default_factory=list,
        description="触发的风控违规或阻断项列表",
    )
    order: OrderEvent | None = Field(
        default=None,
        description="已提交或已成交的模拟订单事件",
    )
    fill: RFQFillResult | None = Field(
        default=None,
        description="RFQ 成交仿真回报结果",
    )
    snapshot: AccountSnapshot = Field(
        description="本次步骤完成后的影子账本快照",
    )
    message: str = Field(
        default="",
        description="本次执行摘要说明",
    )


class LiveStrategyResult(BaseModel):
    """实盘并行评估中单个策略/盘型的独立评估与提醒结果。"""

    strategy_id: str = Field(
        min_length=1,
        description="策略唯一标识（例如 primary_fusion、swing_1208_asia）",
    )
    strategy_label: str = Field(
        min_length=1,
        description="策略中文展示名称",
    )
    session_mode: SessionMode | None = Field(
        default=None,
        description="关联盘型模式（主融合模型或非分盘策略为空）",
    )
    model_id: str | None = Field(
        default=None,
        description="本次评估实际使用的模型版本标识",
    )
    is_primary: bool = Field(
        default=False,
        description="是否为主融合策略结果",
    )
    holdout_verified: bool = Field(
        default=True,
        description="该策略是否已通过留出集正式验收（未通过时强制仅作研究参考提醒）",
    )
    verification_note: str = Field(
        default="",
        description="验收与风控风险提示说明",
    )
    prediction: ModelPrediction | None = Field(
        default=None,
        description="该策略本次主周期模型预测输出",
    )
    raw_decision: Decision | None = Field(
        default=None,
        description="该策略元决策引擎原始建议",
    )
    approved_decision: Decision | None = Field(
        default=None,
        description="该策略经独立风控核验后的最终决策",
    )
    risk_violations: list[str] = Field(
        default_factory=list,
        description="该策略触发的风控违规或阻断项列表",
    )
    alert: AlertPayload | None = Field(
        default=None,
        description="该策略生成的合规交易提醒（未通过留出验收或参考价估算时强制为 RESEARCH_ONLY）",
    )
    message: str = Field(
        default="",
        description="该策略本次评估摘要说明",
    )


class LiveStepResult(BaseModel):
    """单步实盘辅助评估与合规提醒结果。"""

    as_of: datetime = Field(
        description="本次评估基准时间戳",
    )
    product_code: str = Field(
        description="评估标的产品编码",
    )
    quote_id: str | None = Field(
        default=None,
        description="本次使用的可成交报价标识",
    )
    risk_state: RiskState = Field(
        default=RiskState.NORMAL,
        description="当前实盘风控状态",
    )
    kill_switch_active: bool = Field(
        default=False,
        description="人工急停开关是否处于激活状态",
    )
    prediction: ModelPrediction | None = Field(
        default=None,
        description="本次主策略模型预测输出（向后兼容字段）",
    )
    raw_decision: Decision | None = Field(
        default=None,
        description="主策略元决策引擎原始建议（向后兼容字段）",
    )
    approved_decision: Decision | None = Field(
        default=None,
        description="主策略经独立风控核验后的最终决策（向后兼容字段）",
    )
    risk_violations: list[str] = Field(
        default_factory=list,
        description="主策略触发的风控违规或阻断项列表（向后兼容字段）",
    )
    alert: AlertPayload | None = Field(
        default=None,
        description="主策略生成的对外合规交易提醒（观望或弃权时为空，向后兼容字段）",
    )
    strategy_results: list[LiveStrategyResult] = Field(
        default_factory=list,
        description="并行评估的全部策略结果列表（含主融合与已接入的辅助盘型策略）",
    )
    reference_quote: ReferenceQuote | None = Field(
        default=None,
        description="可选最新参考行情展示信息（不参与交易决策）",
    )
    is_reference_estimated: bool = Field(
        default=False,
        description="本次评估是否基于参考价按估算点差生成（仅限人工复核提醒，严禁自动下单）",
    )
    snapshot: AccountSnapshot = Field(
        description="当前本地影子账本快照",
    )
    message: str = Field(
        default="",
        description="本次实盘评估摘要说明",
    )


class JDSimTradeRecord(BaseModel):
    """京东远程模拟盘已确认逐笔成交展示模型。"""

    trade_id: str = Field(
        min_length=1,
        description="京东模拟盘稳定流水号",
    )
    direction: TradeDirection = Field(
        description="交易方向（BUY 或 SELL）",
    )
    bank_code: str | None = Field(
        default=None,
        description="成交所属银行简短代码（例如 CZB）",
    )
    bank_name: str = Field(
        min_length=1,
        description="成交所属银行展示名称",
    )
    executed_at: AwareDatetime = Field(
        description="实际成交时间戳（带时区）",
    )
    grams: FiniteFloat = Field(
        gt=0,
        description="实际成交克重（克）",
    )
    price: FiniteFloat | None = Field(
        default=None,
        gt=0,
        description="实际成交金价（元/克），上游未提供时为空",
    )
    source_label: str = Field(
        default="京东模拟成交",
        description="成交来源标注",
    )


class JDSimDailyTradesResponse(BaseModel):
    """京东远程模拟盘按北京时间自然日聚合的只读成交响应。"""

    trade_date: str = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="查询的北京时间自然日（YYYY-MM-DD）",
    )
    trades: list[JDSimTradeRecord] = Field(
        default_factory=list,
        description="当日已确认模拟成交逐笔列表（按成交时间与流水号升序）",
    )
    is_complete: bool = Field(
        default=True,
        description="当日流水数据是否完整（无游标异常、超预算或未识别记录）",
    )
    incomplete_reasons: list[str] = Field(
        default_factory=list,
        description="数据不完整原因代码列表",
    )
    pages_fetched: int = Field(
        default=0,
        ge=0,
        description="本次查询拉取的上游分页数",
    )
    skipped_unrecognized: int = Field(
        default=0,
        ge=0,
        description="因字段缺失或格式异常跳过的记录条数",
    )
