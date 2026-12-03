"""特征工程与模型预测领域模型。

定义多维度特征向量与分层模型预测输出契约。
"""

from datetime import datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field

from src.contracts.enums.trading import HoldingPeriod


class LightGBMTrainingSource(BaseModel):
    """训练样本与模型产物共用的行情来源。"""

    product_code: str = Field(min_length=1)
    reference_spread_pct: float | None = Field(default=None, gt=0.0, lt=0.05)
    exclude_synthetic: bool = True


class FeatureSet(BaseModel):
    """用于模型训练与实盘决策的复合特征集合。"""

    quote_id: str = Field(
        description="关联的行情报价唯一标识",
    )
    as_of: datetime = Field(
        description="特征提取基准时间戳",
    )
    return_1d: float | None = Field(
        default=None,
        description="近 1 日历史收益率",
    )
    return_3d: float | None = Field(
        default=None,
        description="近 3 日历史收益率",
    )
    return_1w: float | None = Field(
        default=None,
        description="近 1 周历史收益率",
    )
    realized_volatility: float = Field(
        default=0.0,
        description="近期历史已实现年化波动率",
    )
    atr: float = Field(
        default=0.0,
        description="真实波幅均值（ATR，元/克）",
    )
    spread: float = Field(
        default=0.0,
        description="当前银行买卖点差（元/克）",
    )
    spread_pct: float = Field(
        default=0.0,
        description="点差占中间价比例",
    )
    bank_basis: float | None = Field(
        default=None,
        description="银行相对国际参考价的基差率",
    )
    hours_to_weekend_close: float = Field(
        default=0.0,
        description="距离本周六凌晨闭市的剩余小时数",
    )
    hours_since_open: float = Field(
        default=0.0,
        description="距离本周一开盘已过去的小时数",
    )
    is_weekend_risk_window: bool = Field(
        default=False,
        description="是否处于周末闭市前的风控限制窗口期",
    )
    timesfm_forecast_return: float | None = Field(
        default=None,
        description="来自基础时序模型的零样本或校准预期收益率特征",
    )
    event_risk_flag_count: int = Field(
        default=0,
        description="来自新闻事件处理的活跃高风险标签数量",
    )
    fusion_factors: dict[str, float | None] = Field(
        default_factory=dict,
        description="与融合实验共享定义和口径的因果因子键值映射",
    )


class ModelPrediction(BaseModel):
    """单个持有周期的模型预测结果。"""

    model_version: str = Field(default="heuristic_v1", description="实际参与推理的模型版本")
    is_calibrated: bool = Field(default=False, description="是否已使用独立时间区间校准，不表示生产准入")
    horizon: HoldingPeriod = Field(
        description="对应的目标评估持有周期",
    )
    expected_net_return: float = Field(
        description="扣除交易与退出成本后的期望净收益率",
    )
    net_return_lcb: float = Field(
        description="预期净收益率的置信区间下界（LCB）",
    )
    win_probability: float = Field(
        description="校准后的盈利概率（胜率）",
    )
    uncertainty: float = Field(
        default=0.0,
        description="模型预测方差或不确定性度量",
    )
    feature_importance: dict[str, float] = Field(
        default_factory=dict,
        description="主要输入特征贡献度字典",
    )


class KronosPathStats(BaseModel):
    """Kronos 多路径独立采样聚合统计特征。"""

    ret_mean: float = Field(description="多路径终点平均收益率")
    ret_std: float = Field(ge=0.0, description="多路径终点收益率标准差")
    mfe: float = Field(description="路径内最大有利偏移均值")
    mae: float = Field(description="路径内最大不利偏移均值")
    range_pct: float = Field(ge=0.0, description="路径内高低价平均波幅比例")
    up_barrier_prob: float = Field(ge=0.0, le=1.0, description="先触及止盈上障碍的采样路径占比")
    sample_count: int = Field(ge=1, description="有效参与统计的合法路径数量")


class HMMRegimeState(BaseModel):
    """严格因果前向过滤输出的隐状态体制特征。"""

    state_probs: list[float] = Field(description="按隐状态波动率升序对齐后的后验概率向量")
    dominant_state: int = Field(ge=0, description="当前概率最高的隐状态编号")
    expected_vol: float = Field(ge=0.0, description="状态加权条件期望波动率")
    entropy: float = Field(ge=0.0, description="隐状态分布香农熵")
    switch_prob: float = Field(ge=0.0, le=1.0, description="下一周期发生状态切换的概率")
    duration_bars: int = Field(ge=1, description="当前主导状态已连续维持的周期数")


class FactorSnapshot(BaseModel):
    """统一 PIT 因子存储与融合推理快照。"""

    instrument_id: str = Field(min_length=1, description="标的编码")
    bar_freq: str = Field(default="60m", min_length=1, description="因子聚合频率")
    as_of: datetime = Field(description="因子业务观测时间戳（UTC）")
    available_at: datetime = Field(description="因子实际可用时间戳（严格 PIT 过滤依据）")
    horizon: HoldingPeriod = Field(default=HoldingPeriod.W1, description="对应目标预测持有期")
    model_version: str = Field(default="fusion_v1", min_length=1, description="生成该批因子的版本标识")
    is_oof: bool = Field(default=False, description="是否为滚动样本外离线训练因子")
    quality_flag: str = Field(default="NORMAL", description="因子质量状态")
    factors: dict[str, float | None] = Field(default_factory=dict, description="统一命名因子键值映射")
    label_net_return: float | None = Field(default=None, description="持有期到期后的扣费净收益标签")
    label_available_at: datetime | None = Field(
        default=None,
        description="收益标签实际成熟可用时间戳（退出行情可用时刻）",
    )


class NetReturnModelProtocol(Protocol):
    """按持有期输出扣费净收益预测与元信息的模型协议。"""

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        """根据输入特征向量输出目标持有期的扣费净收益预测。"""
        ...

    def get_model_info(self) -> dict[str, Any]:
        """返回模型版本、训练校准边界与运行元信息。"""
        ...
