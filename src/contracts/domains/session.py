"""黄金多盘段窗口与境内外基差领域模型。

定义冻结的亚盘/欧盘/美盘研究窗口规范、UTC 对齐实例、上金所日夜盘归属、
K 线盘段分类结果以及严格因果（PIT）基差参考行情记录。
"""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat

from src.contracts.enums.trading import TradingSession


class SessionWindowSpec(BaseModel):
    """冻结的本地时区盘段窗口定义。"""

    model_config = ConfigDict(frozen=True)

    session: TradingSession = Field(description="原子盘段标识")
    timezone: str = Field(description="本地 IANA 时区名称")
    start_hour: int = Field(ge=0, le=23, description="窗口开始小时（本地时间）")
    start_minute: int = Field(default=0, ge=0, le=59, description="窗口开始分钟（本地时间）")
    end_hour: int = Field(ge=0, le=23, description="窗口结束小时（本地时间）")
    end_minute: int = Field(default=0, ge=0, le=59, description="窗口结束分钟（本地时间）")
    version: str = Field(default="v1_20261206", description="冻结窗口规范版本号")


class SessionWindowInstance(BaseModel):
    """具体交易日转换至 UTC 后的半开盘段区间 [start_utc, end_utc)。"""

    model_config = ConfigDict(frozen=True)

    session: TradingSession = Field(description="原子盘段标识")
    session_date: date = Field(description="本地时区对应的盘段归属日期")
    start_utc: AwareDatetime = Field(description="盘段起始 UTC 时间（含）")
    end_utc: AwareDatetime = Field(description="盘段结束 UTC 时间（不含）")
    timezone: str = Field(description="源本地 IANA 时区名称")


class SgeSessionWindow(BaseModel):
    """上海黄金交易所 Au99.99 交易日及日夜盘归属。"""

    model_config = ConfigDict(frozen=True)

    trade_date: date = Field(description="交易所归属交易日（夜盘归属下一交易日）")
    session_type: Literal["night", "day_morning", "day_afternoon", "closed"] = Field(
        description="上金所时段类型：夜盘、日盘早盘、日盘午盘或休市",
    )
    is_tradable: bool = Field(description="该时刻是否处于上金所连续竞价可交易时段")
    window_start_utc: AwareDatetime | None = Field(default=None, description="当前上金所时段起始 UTC 时间")
    window_end_utc: AwareDatetime | None = Field(default=None, description="当前上金所时段结束 UTC 时间")


class SessionBarClassification(BaseModel):
    """单根行情或决策时点在全盘、上金所与银行积存金日历下的综合分类。"""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: AwareDatetime = Field(description="对齐后的 UTC 时间戳")
    active_sessions: tuple[TradingSession, ...] = Field(
        default=(),
        description="当前时刻激活的原子盘段集合（欧盘与美盘重叠时同时包含两者）",
    )
    primary_session: TradingSession | None = Field(
        default=None,
        description="主归属盘段（仅用于展示与诊断，重叠时段仍保留完整 active_sessions）",
    )
    is_asia: bool = Field(default=False, description="是否处于亚盘窗口内")
    is_europe: bool = Field(default=False, description="是否处于欧盘窗口内")
    is_us: bool = Field(default=False, description="是否处于美盘窗口内")
    is_eu_us_overlap: bool = Field(default=False, description="是否显式处于欧盘与美盘重叠时段")
    is_maintenance_or_closed: bool = Field(default=False, description="是否处于国际盘休市或每日维护切日时段")
    is_bank_tradable: bool = Field(default=False, description="是否处于银行积存金产品可交易时段内")
    sge_session: SgeSessionWindow | None = Field(default=None, description="上金所 Au99.99 日夜盘对齐结果")
    session_windows: dict[TradingSession, SessionWindowInstance] = Field(
        default_factory=dict,
        description="当前激活盘段对应的 UTC 窗口实例映射",
    )


class BasisReferenceBar(BaseModel):
    """用于严格因果境内外黄金基差计算的参考行情点。

    支持直接提供人民币每克价格（如 SGE Au99.99 或银行积存金），
    或提供美元每盎司价格配合同期 USDCNY 汇率自动换算为人民币每克。
    """

    _GRAMS_PER_TROY_OUNCE: ClassVar[float] = 31.1034768

    model_config = ConfigDict(frozen=True)

    bar_time: AwareDatetime = Field(description="行情时间戳")
    available_at: AwareDatetime = Field(description="严格因果可见时间戳（PIT）")
    price_cny_per_g: FiniteFloat | None = Field(default=None, gt=0, description="人民币每克价格（CNY/g）")
    price_usd_per_oz: FiniteFloat | None = Field(default=None, gt=0, description="美元每金衡盎司价格（USD/oz）")
    fx_usdcny: FiniteFloat | None = Field(default=None, gt=0, description="同期美元兑人民币汇率（USDCNY）")
    source: str = Field(default="unknown", description="参考行情数据源标识")

    def resolved_cny_per_g(self) -> float | None:
        """返回统一口径的人民币每克价格；若缺少有效价格或汇率则返回 None。"""
        if self.price_cny_per_g is not None and self.price_cny_per_g > 0.0:
            return float(self.price_cny_per_g)
        if (
            self.price_usd_per_oz is not None
            and self.price_usd_per_oz > 0.0
            and self.fx_usdcny is not None
            and self.fx_usdcny > 0.0
        ):
            return float(self.price_usd_per_oz) * float(self.fx_usdcny) / self._GRAMS_PER_TROY_OUNCE
        return None
