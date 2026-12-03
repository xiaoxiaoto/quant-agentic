"""全流程端到端融合实验、参数搜索与默认配置契约。"""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.contracts.enums.trading import HoldingPeriod

_INTERVAL_ALLOWED_HORIZONS: dict[str, frozenset[HoldingPeriod]] = {
    "day": frozenset({HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2, HoldingPeriod.M1}),
    "m60": frozenset(
        {
            HoldingPeriod.H1,
            HoldingPeriod.H4,
            HoldingPeriod.D1,
            HoldingPeriod.D3,
            HoldingPeriod.W1,
            HoldingPeriod.W2,
            HoldingPeriod.M1,
        }
    ),
    "m15": frozenset(
        {
            HoldingPeriod.H1,
            HoldingPeriod.H4,
            HoldingPeriod.D1,
            HoldingPeriod.D3,
            HoldingPeriod.W1,
            HoldingPeriod.W2,
            HoldingPeriod.M1,
        }
    ),
}


class FullPipelineExperimentRequest(BaseModel):
    """触发一次覆盖完整交易主流程的端到端实验与消融对比请求。"""

    evaluation_mode: Literal["registered", "research"] = Field(
        default="registered",
        description="评估模式：registered 训练并登记产物，research 无副作用严格研究复盘",
    )
    instrument_id: str = Field(
        default="CZBANK_GOLD",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        description="目标交易标的编码",
    )
    kline_product: str | None = Field(
        default=None,
        description="本地 SQLite K 线品种编码（留空按标的自动映射，如 CMBC-JCJ / SGE-Au99.99 / WG-XAUUSD）",
    )
    kline_interval: Literal["day", "m60", "m15"] = Field(default="day", description="实验使用的 K 线周期")
    kline_source: str | None = Field(
        default=None,
        max_length=64,
        description="单一 K 线来源标识（research 模式必填，用于锁定固定行情快照）",
    )
    as_of: datetime | None = Field(
        default=None,
        description="固定行情快照截止时刻（须带时区，research 模式必填）",
    )
    horizons: list[HoldingPeriod] = Field(
        default_factory=lambda: [HoldingPeriod.D1, HoldingPeriod.W1],
        min_length=1,
        description="训练与多周期仲裁的持有期列表",
    )
    spread_pct: float = Field(default=0.002, ge=0.0, lt=0.05, allow_inf_nan=False, description="模拟双边点差比例")
    enable_hmm: bool = Field(default=True, description="是否启用纯 numpy/scipy 因果 HMM 体制模型")
    hmm_n_states: int = Field(default=3, ge=2, le=5, description="HMM 隐状态数量")
    group_dropout_rate: float = Field(
        default=0.15, ge=0.0, le=0.5, allow_inf_nan=False, description="底座因子组随机置空比例"
    )
    num_boost_round: int = Field(default=80, ge=10, le=500, description="融合 LightGBM 迭代轮数")
    learning_rate: float = Field(default=0.03, gt=0.0, le=0.5, allow_inf_nan=False, description="融合 LightGBM 学习率")
    lambda_downside: float = Field(
        default=0.5, ge=0.0, le=10.0, allow_inf_nan=False, description="多周期仲裁下行风险惩罚系数"
    )
    lambda_uncertainty: float = Field(
        default=0.5, ge=0.0, le=10.0, allow_inf_nan=False, description="多周期仲裁不确定性惩罚系数"
    )
    entry_threshold: float = Field(
        default=0.0, ge=-0.1, le=0.2, allow_inf_nan=False, description="E09/E11 开仓期望净收益与打分基础阈值"
    )
    exit_threshold: float = Field(
        default=-0.0025, ge=-0.2, le=0.05, allow_inf_nan=False, description="E09/E11 平仓期望净收益阈值"
    )
    hmm_switch_prob_threshold: float = Field(
        default=0.35, ge=0.0, le=1.0, allow_inf_nan=False, description="HMM 高切换概率过滤阈值"
    )
    hmm_entry_penalty: float = Field(
        default=0.002, ge=0.0, le=0.1, allow_inf_nan=False, description="HMM 高波/高切换体制下的额外开仓惩罚"
    )
    max_gold_exposure_pct: float = Field(
        default=0.60, gt=0.0, le=1.0, allow_inf_nan=False, description="组合总黄金敞口上限"
    )
    proposed_position_pct: float = Field(
        default=0.50, gt=0.0, le=1.0, allow_inf_nan=False, description="单笔原始开仓意图占净值比例"
    )
    other_instruments_exposure_cny: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="组合内其他黄金标的已占用敞口（元）",
    )
    cooldown_seconds: float = Field(
        default=86400.0,
        ge=0.0,
        le=31_536_000.0,
        allow_inf_nan=False,
        description="E11 状态机平仓冷却时长（秒，上限 365 天）",
    )
    seed: Literal[42] = Field(default=42, description="固定随机种子")
    preset_run_id: str | None = Field(
        default=None,
        max_length=128,
        description="关联的已验收推荐报告 ID（用于严格复盘时核对行情哈希与费率口径）",
    )
    auto_promote: bool = Field(default=False, description="样本外达标后是否自动晋升为线上 Champion")

    @field_validator("instrument_id")
    @classmethod
    def _reject_parent_traversal(cls, value: str) -> str:
        """拒绝包含父目录穿越片段的标的编码。"""
        if ".." in value:
            raise ValueError("标的编码不得包含 '..' 路径片段")
        return value

    @field_validator("kline_product", "kline_source", "preset_run_id", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: object) -> object:
        """将空白可选字符串归一化为 None。"""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("as_of")
    @classmethod
    def _validate_as_of_tz(cls, value: datetime | None) -> datetime | None:
        """确保快照截止时刻显式携带时区信息。"""
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("as_of 必须包含显式时区信息")
        return value

    @field_validator("horizons")
    @classmethod
    def _dedupe_horizons(cls, value: list[HoldingPeriod]) -> list[HoldingPeriod]:
        """对持有期列表按原始顺序去重。"""
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise ValueError("horizons 至少需要包含一个有效持有期")
        return deduped

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> FullPipelineExperimentRequest:
        """校验持有期与周期兼容性、阈值顺序以及严格研究模式约束。"""
        allowed = _INTERVAL_ALLOWED_HORIZONS[self.kline_interval]
        incompatible = [h.value for h in self.horizons if h not in allowed]
        if incompatible:
            raise ValueError(f"K 线周期 {self.kline_interval} 不兼容以下持有期：{', '.join(incompatible)}")
        if self.exit_threshold > self.entry_threshold:
            raise ValueError("exit_threshold 不得高于 entry_threshold")
        if self.evaluation_mode == "research":
            if self.auto_promote:
                raise ValueError("严格研究模式（research）禁止启用 auto_promote")
            if not self.kline_source:
                raise ValueError("严格研究模式（research）必须指定单一 kline_source")
            if self.as_of is None:
                raise ValueError("严格研究模式（research）必须指定带时区的 as_of")
        return self


class PipelineStageSummary(BaseModel):
    """全流程单阶段执行摘要。"""

    stage: str = Field(description="阶段标识")
    title: str = Field(description="阶段名称")
    status: Literal["ok", "skipped"] = Field(default="ok", description="执行状态")
    detail: str = Field(description="阶段关键结果摘要")


class AblationMetricRow(BaseModel):
    """单组消融实验（E00-E11）样本外扣费绩效对比指标。"""

    experiment_code: str = Field(description="消融代号，如 E00/E01/E06/E09/E11")
    name: str = Field(description="实验方案说明")
    backend: str = Field(description="所用模型或组合标识")
    total_net_return_pct: float = Field(description="样本外累计扣费净收益率（%）")
    sharpe_ratio: float = Field(description="样本外年化夏普比率")
    max_drawdown_pct: float = Field(description="样本外最大回撤（%）")
    win_rate: float = Field(description="已完成交易胜率（0-1）")
    trade_count: int = Field(description="样本外开平仓往返交易次数")
    fee_drag_pct: float = Field(description="双边点差与手续费累计侵蚀（%）")
    blocked_by_state_or_risk: int = Field(default=0, description="被状态机或组合风控拦截的信号次数")


class FullPipelineExperimentReport(BaseModel):
    """全流程端到端实验与 E00-E11 消融对比完整报告。"""

    run_id: str = Field(description="本次全流程实验唯一标识")
    evaluation_mode: Literal["registered", "research"] = Field(default="registered", description="本次运行的评估模式")
    instrument_id: str = Field(description="实验标的编码")
    kline_product: str = Field(description="实际使用的 K 线品种")
    kline_interval: str = Field(description="实际使用的 K 线周期")
    kline_source: str | None = Field(default=None, description="实际使用的 K 线数据来源")
    as_of: datetime | None = Field(default=None, description="固定行情快照截止时刻（UTC）")
    data_hash: str | None = Field(default=None, description="排序后行情快照 SHA256 哈希")
    product_config_version: str | None = Field(default=None, description="产品与费率配置版本指纹")
    buy_fee_rate: float | None = Field(default=None, description="实际生效的买入费率")
    sell_fee_rate: float | None = Field(default=None, description="实际生效的卖出费率")
    preset_run_id: str | None = Field(default=None, description="本次复盘核对的推荐报告 ID")
    preset_verification_status: Literal["matched", "invalidated", "not_applicable"] = Field(
        default="not_applicable",
        description="与已验收推荐报告的数据哈希及费用口径核对结论",
    )
    preset_invalidation_reasons: list[str] = Field(
        default_factory=list,
        description="原推荐验收失效的具体原因列表",
    )
    total_bars: int = Field(description="加载的总 K 线根数")
    train_bars: int = Field(description="训练与校准期 K 线根数")
    test_bars: int = Field(description="严格样本外回测期 K 线根数")
    oof_factors_written: int = Field(description="写入 SQLite factor_snapshots 的 OOF 因子条数")
    registered_model_ids: list[str] = Field(default_factory=list, description="本次注册至 SQLite 的模型 ID 列表")
    degradation_check_passed: bool = Field(description="单底座置空（TimesFM/Kronos 缺失）降级校验是否通过")
    e11_beats_baseline: bool = Field(description="E11 完整主流程样本外扣费收益是否优于 E00 与 E01 基线")
    promoted: bool = Field(default=False, description="本次融合模型是否已晋升为 Champion")
    factor_coverage: dict[str, float] = Field(default_factory=dict, description="各底座因子组实际非空覆盖率")
    effective_request: FullPipelineExperimentRequest | None = Field(default=None, description="实际生效的完整实验参数")
    stages: list[PipelineStageSummary] = Field(default_factory=list, description="全流程各阶段执行摘要")
    ablations: list[AblationMetricRow] = Field(default_factory=list, description="E00-E11 横向消融对比结果")
    executed_at: datetime = Field(description="实验完成时间（UTC）")


class FullPipelineSnapshotEvidence(BaseModel):
    """固定行情快照的数据可追溯证据。"""

    instrument_id: str = Field(description="交易标的编码")
    kline_product: str = Field(description="K 线品种编码")
    kline_interval: Literal["day", "m60", "m15"] = Field(description="K 线周期")
    kline_source: str = Field(description="单一 K 线数据来源")
    as_of: datetime = Field(description="固定快照截止时刻（UTC）")
    total_bars: int = Field(ge=0, description="校验后的 K 线根数")
    first_bar_time: datetime | None = Field(default=None, description="首根 K 线时间（UTC）")
    last_bar_time: datetime | None = Field(default=None, description="末根 K 线时间（UTC）")
    data_hash: str = Field(description="排序后行情快照 SHA256 哈希")
    product_config_version: str = Field(description="产品与费率配置版本指纹")
    buy_fee_rate: float = Field(description="买入费率")
    sell_fee_rate: float = Field(description="卖出费率")
    spread_pct: float = Field(description="模拟双边点差比例")
    other_instruments_exposure_cny: float = Field(default=0.0, description="组合内其他黄金标的已占用敞口（元）")
    initial_cash_cny: float = Field(default=100000.0, description="单折回放初始资金（元）")
    execution_time_policy: str = Field(
        default="bar_open_time_v2",
        description="可执行开盘时刻映射规则标识（含夜盘/休市日历语义）",
    )
    factor_coverage: dict[str, float] = Field(default_factory=dict, description="各底座因子组实际非空覆盖率")


class FullPipelineFoldMetrics(BaseModel):
    """单折滚动验证的区间与消融指标。"""

    fold_index: int = Field(ge=0, description="折序号（0-based）")
    fit_end: int = Field(ge=0, description="训练截止索引（左闭右开）")
    test_start: int = Field(ge=0, description="验证起始索引（含隔离期）")
    test_end: int = Field(ge=0, description="验证结束索引（左闭右开）")
    fit_end_time: datetime | None = Field(default=None, description="训练末柱时间（UTC）")
    test_start_time: datetime | None = Field(default=None, description="验证首柱时间（UTC）")
    test_end_time: datetime | None = Field(default=None, description="验证末柱时间（UTC）")
    e11: AblationMetricRow | None = Field(default=None, description="该折 E11 指标")
    ablations: list[AblationMetricRow] = Field(default_factory=list, description="该折全部消融指标")
    valid: bool = Field(default=True, description="该折是否有效")
    invalid_reason: str | None = Field(default=None, description="该折无效原因")


class FullPipelineCandidateResult(BaseModel):
    """单个候选参数组合在三折滚动验证中的汇总结果。"""

    candidate_id: str = Field(description="候选唯一标识")
    stage: str = Field(description="所属分阶段搜索环节")
    generation_order: int = Field(ge=0, description="候选生成顺序（用于并列打破）")
    params: FullPipelineExperimentRequest = Field(description="候选完整参数配置")
    folds: list[FullPipelineFoldMetrics] = Field(default_factory=list, description="三折逐折评估指标")
    qualified: bool = Field(default=False, description="是否满足三折参与排序条件")
    disqualification_reason: str | None = Field(default=None, description="淘汰原因")
    median_e11_return_pct: float | None = Field(default=None, description="三折 E11 扣费净收益中位数（%）")
    worst_fold_max_drawdown_pct: float | None = Field(default=None, description="三折最差最大回撤（%）")
    min_fold_trade_count: int = Field(default=0, description="三折中最少往返交易笔数")


class FullPipelineHoldoutResult(BaseModel):
    """冻结首选参数在独立 30% 留出集上的单次验收结果。"""

    fit_end: int = Field(ge=0, description="重训截止索引（左闭右开）")
    test_start: int = Field(ge=0, description="留出验证起始索引（含隔离期）")
    test_end: int = Field(ge=0, description="留出验证结束索引（左闭右开）")
    fit_end_time: datetime | None = Field(default=None, description="重训末柱时间（UTC）")
    test_start_time: datetime | None = Field(default=None, description="留出首柱时间（UTC）")
    test_end_time: datetime | None = Field(default=None, description="留出末柱时间（UTC）")
    candidate_id: str = Field(description="冻结首选候选标识")
    candidate_ablations: list[AblationMetricRow] = Field(
        default_factory=list,
        description="首选候选在留出集上的消融指标",
    )
    baseline_e11: AblationMetricRow | None = Field(
        default=None,
        description="内置默认参数 E11 在同一留出集上的对照指标",
    )
    passed: bool = Field(default=False, description="是否通过全部留出集准入门槛")
    failure_reasons: list[str] = Field(default_factory=list, description="未通过的验收原因列表")


class FullPipelineSearchRequest(BaseModel):
    """离线主流程参数搜索请求。"""

    instrument_id: str = Field(
        default="SGE_AU9999",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        description="目标交易标的编码",
    )
    kline_product: str | None = Field(
        default=None,
        description="K 线品种编码（留空按标的自动映射）",
    )
    kline_interval: Literal["day", "m60", "m15"] = Field(default="day", description="K 线周期")
    kline_source: str = Field(min_length=1, max_length=64, description="单一 K 线数据来源标识")
    as_of: datetime = Field(description="固定行情快照截止时刻（须带时区）")
    spread_pct: float = Field(default=0.002, ge=0.0, lt=0.05, allow_inf_nan=False, description="固定模拟双边点差比例")
    group_dropout_rate: float = Field(
        default=0.15, ge=0.0, le=0.5, allow_inf_nan=False, description="固定的底座因子组置空比例"
    )
    other_instruments_exposure_cny: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False, description="固定的其他标的已占用敞口（元）"
    )
    seed: Literal[42] = Field(default=42, description="固定随机种子（按研究验收规则固定为 42）")
    max_candidates: int = Field(default=24, ge=1, le=24, description="去重后最多评估的候选组数")

    @field_validator("instrument_id")
    @classmethod
    def _reject_parent_traversal(cls, value: str) -> str:
        """拒绝包含父目录穿越片段的标的编码。"""
        if ".." in value:
            raise ValueError("标的编码不得包含 '..' 路径片段")
        return value

    @field_validator("kline_product", mode="before")
    @classmethod
    def _normalize_product(cls, value: object) -> object:
        """将空白品种字符串归一化为 None。"""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("kline_source")
    @classmethod
    def _normalize_source(cls, value: str) -> str:
        """校验非空单一来源标识。"""
        stripped = value.strip()
        if not stripped:
            raise ValueError("kline_source 不能为空")
        return stripped

    @field_validator("as_of")
    @classmethod
    def _validate_as_of_tz(cls, value: datetime) -> datetime:
        """确保快照截止时刻携带时区信息。"""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("as_of 必须包含显式时区信息")
        return value


class FullPipelineSearchReport(BaseModel):
    """主流程参数搜索完整可追溯报告。"""

    SCHEMA_VERSION: ClassVar[str] = "fusion_pipeline_search_v2"

    schema_version: str = Field(default=SCHEMA_VERSION, description="报告契约版本号")
    run_id: str = Field(description="搜索报告唯一标识")
    status: Literal["recommended", "rejected", "insufficient_data"] = Field(description="验收状态")
    instrument_id: str = Field(description="交易标的编码")
    kline_product: str = Field(description="K 线品种编码")
    kline_interval: Literal["day", "m60", "m15"] = Field(description="K 线周期")
    kline_source: str = Field(description="单一 K 线数据来源")
    as_of: datetime = Field(description="固定行情快照截止时刻（UTC）")
    seed: int = Field(default=42, description="随机种子")
    data_evidence: FullPipelineSnapshotEvidence | None = Field(default=None, description="固定快照数据证据")
    baseline_params: FullPipelineExperimentRequest = Field(description="内置基线默认参数")
    candidates: list[FullPipelineCandidateResult] = Field(default_factory=list, description="所有评估候选的逐折结果")
    selected_candidate_id: str | None = Field(default=None, description="三折验证选出的冻结首选候选 ID")
    recommended_params: FullPipelineExperimentRequest | None = Field(
        default=None, description="通过留出集验收的推荐参数（未通过为 None）"
    )
    holdout: FullPipelineHoldoutResult | None = Field(default=None, description="独立 30% 留出集单次验收结果")
    failure_reasons: list[str] = Field(default_factory=list, description="未通过验收或数据不足原因")
    executed_at: datetime = Field(description="搜索完成时间（UTC）")


class FullPipelinePresetSummary(BaseModel):
    """已配置推荐报告的前端展示摘要。"""

    run_id: str = Field(description="推荐报告 ID")
    schema_version: str = Field(description="报告契约版本号")
    kline_source: str = Field(description="固定行情数据来源")
    as_of: datetime = Field(description="固定快照截止时刻（UTC）")
    data_hash: str = Field(description="行情快照 SHA256 哈希")
    total_bars: int = Field(description="总 K 线根数")
    validation_start_time: datetime | None = Field(default=None, description="三折验证起始时间（UTC）")
    validation_end_time: datetime | None = Field(default=None, description="三折验证结束时间（UTC）")
    holdout_start_time: datetime | None = Field(default=None, description="独立留出集起始时间（UTC）")
    holdout_end_time: datetime | None = Field(default=None, description="独立留出集结束时间（UTC）")
    holdout_e11_return_pct: float | None = Field(default=None, description="留出集 E11 扣费净收益率（%）")
    holdout_e11_max_drawdown_pct: float | None = Field(default=None, description="留出集 E11 最大回撤（%）")
    holdout_e11_sharpe_ratio: float | None = Field(default=None, description="留出集 E11 年化夏普比率")
    holdout_e11_trade_count: int | None = Field(default=None, description="留出集 E11 往返交易笔数")
    holdout_baseline_e11_return_pct: float | None = Field(default=None, description="留出集内置 E11 扣费净收益率（%）")
    holdout_e00_return_pct: float | None = Field(default=None, description="留出集 E00 扣费净收益率（%）")
    holdout_e01_return_pct: float | None = Field(default=None, description="留出集 E01 扣费净收益率（%）")
    factor_coverage: dict[str, float] = Field(default_factory=dict, description="各底座因子组实际非空覆盖率")
    executed_at: datetime = Field(description="报告生成时间（UTC）")


class FullPipelineDefaultsResponse(BaseModel):
    """按标的与行情口径返回的全流程实验默认参数与推荐报告摘要。"""

    instrument_id: str = Field(description="交易标的编码")
    kline_product: str = Field(description="解析后的 K 线品种编码")
    kline_interval: Literal["day", "m60", "m15"] = Field(description="K 线周期")
    source: Literal["preset_report", "builtin_default"] = Field(description="默认参数来源")
    reason: str | None = Field(default=None, description="未命中推荐配置或回退内置默认的原因说明")
    defaults: FullPipelineExperimentRequest = Field(description="预填到表单的完整默认参数")
    preset_report: FullPipelinePresetSummary | None = Field(default=None, description="命中的推荐报告摘要")
