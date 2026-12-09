"""行情报价领域类型。

字段命名采用客户视角：
    bid_price —— 客户卖出价（银行买入价）
    ask_price —— 客户买入价（银行卖出价）
与各数据源对接时必须首先核验买卖价格方向定义。
"""

from datetime import datetime

from pydantic import BaseModel, Field

from src.contracts.enums.trading import DataQualityState


class QuoteRaw(BaseModel):
    """银行/平台原始双边报价记录。

    写入后不可篡改。包含原始载荷哈希用于审计追踪。
    """

    quote_id: str = Field(
        description="报价记录唯一标识",
    )
    source_id: str = Field(
        description="报价数据源标识",
    )
    bid_price: float = Field(
        description="客户卖出价（银行买入价）",
    )
    ask_price: float = Field(
        description="客户买入价（银行卖出价）",
    )
    quote_at: datetime = Field(
        description="数据源提供的时间戳（含时区）",
    )
    received_at: datetime = Field(
        description="本地系统接收时间戳",
    )
    available_at: datetime | None = Field(
        default=None,
        description="通过数据质量门禁后可用于策略决策的时间戳（PIT 时间链）",
    )
    is_tradable: bool = Field(
        description="当前是否处于可交易状态（休市、暂停交易等为 False）",
    )
    response_code: str | None = Field(
        default=None,
        description="采集源接口响应状态码",
    )
    payload_hash: str | None = Field(
        default=None,
        description="原始载荷 SHA-256 哈希值用于审计",
    )
    record_hash: str | None = Field(
        default=None,
        description="完整记录的规范化 SHA-256 哈希值",
    )
    quality_state: DataQualityState = Field(
        default=DataQualityState.NORMAL,
        description="数据质量分类状态",
    )
    product_code: str = Field(
        default="GOLD_ACCUMULATION",
        description="产品代码标识",
    )
    is_synthetic: bool = Field(
        default=False,
        description="是否为由参考价按配置点差合成的模拟报价（严禁进入实盘决策）",
    )
