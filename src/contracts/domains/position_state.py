"""按标的持久化的统一持仓状态机契约。"""

from datetime import datetime

from pydantic import BaseModel, Field

from src.contracts.enums.trading import HoldingPeriod, PositionState


class PositionStateRecord(BaseModel):
    """单个标的的唯一持仓状态机快照，防止多周期并发重复下单。"""

    instrument_id: str = Field(min_length=1, description="标的编码")
    state: PositionState = Field(default=PositionState.FLAT, description="当前持仓状态机状态")
    source_freq: str | None = Field(default=None, description="触发当前持仓的决策周期")
    entry_horizon: HoldingPeriod | None = Field(default=None, description="入场时选定的主预测持有期")
    entry_reason: str = Field(default="", description="入场或状态切换原因说明")
    cooldown_until: datetime | None = Field(default=None, description="平仓后冷却期截止时间（UTC）")
    updated_at: datetime = Field(description="最后状态更新时间（UTC）")
