"""全流程端到端融合实验、参数搜索与默认配置契约。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator

from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation, SessionMode

BaseFactorGroup = Literal["tabular_only", "timesfm_only", "kronos_only", "both_bases"]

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


_INTRADAY_ONLY_HORIZONS: frozenset[HoldingPeriod] = frozenset({HoldingPeriod.H1, HoldingPeriod.H4})


class AuthorizedSnapshotDeclaration(BaseModel):
    """隔离研究快照目录内的授权标、规则、K 线与 V1 银行双边报价映射声明。"""

    snapshot_id: str = Field(min_length=1, description="授权研究快照唯一标识")
    instrument_id: str = Field(min_length=1, description="授权交易标的编码")
    currency: str = Field(default="CNY", min_length=1, description="授权计价币种（积存金固定为 CNY）")
    unit: str = Field(default="g", min_length=1, description="授权交易计量单位（积存金固定为 g）")
    allow_short: bool = Field(default=False, description="是否允许做空（积存金固定为 False）")
    kline_product: str = Field(min_length=1, description="授权 K 线代理品种编码")
    kline_source: str = Field(min_length=1, description="授权 K 线代理来源标识")
    kline_interval: Literal["day", "m60", "m15"] = Field(default="m15", description="授权 K 线周期")
    quote_product_code: str | None = Field(default=None, description="授权 V1 银行双边报价产品编码")
    quote_source_id: str | None = Field(default=None, description="授权 V1 银行双边报价来源标识")

    def mapping_digest(self) -> str:
        """计算授权快照声明的确定性 SHA256 映射摘要。"""
        payload = self.model_dump(mode="json")
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class IntradayExecutionEvidence(BaseModel):
    """日内研究回放与银行双边报价的可追溯执行证据。"""

    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = Field(description="执行模式：proxy_v0 或 bank_quote_v1")
    evidence_level: Literal["proxy_research_only", "bank_quote_verified"] = Field(
        description="证据等级：代理研究证据或银行双边报价复验证据"
    )
    snapshot_id: str | None = Field(default=None, description="授权研究快照唯一标识")
    authorized_mapping_digest: str | None = Field(default=None, description="授权快照映射声明 SHA256 摘要")
    quote_product_code: str | None = Field(default=None, description="银行双边报价产品编码")
    quote_source_id: str | None = Field(default=None, description="授权银行双边报价源标识")
    quote_count: int = Field(default=0, ge=0, description="进入回放的合格双边报价条数")
    quote_hash: str | None = Field(default=None, description="冻结双边报价序列 SHA256 哈希")
    calendar_version: str = Field(default="", description="交易日历与时段规则版本标识")
    session_timezone: str = Field(default="Asia/Shanghai", description="产品交易日历时区")
    trading_days_count: int = Field(default=0, ge=0, description="快照内完整合格交易日数量")
    dropped_label_counts: dict[str, int] = Field(default_factory=dict, description="跨日/跨休市/跨折剔除标签计数")
    proxy_degraded_reason: str | None = Field(default=None, description="历史可见时间降级为代理证据的原因")


class HoldoutWindowRegistration(BaseModel):
    """用于连续复评的留出区间与输入指纹登记记录。"""

    run_id: str = Field(description="关联的搜索报告唯一标识")
    instrument_id: str = Field(description="交易标的编码")
    kline_product: str = Field(description="K 线品种编码")
    kline_interval: Literal["day", "m60", "m15"] = Field(description="K 线周期")
    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = Field(default="proxy_v0", description="执行模式")
    request_fingerprint: str = Field(description="冻结输入、基线、候选与规则口径的幂等指纹")
    input_fingerprint: str | None = Field(
        default=None, description="不含顺延后留出边界的稳定输入身份指纹（用于顺延运行幂等查找）"
    )
    holdout_start_date: str = Field(description="留出区间起始交易日（ISO 日期）")
    holdout_end_date: str = Field(description="留出区间结束交易日（ISO 日期）")
    status: Literal["recommended", "rejected", "insufficient_data", "reserved", "aborted"] = Field(
        description="该轮验收或预占审计状态"
    )
    reservation_state: Literal["reserved", "completed", "aborted"] = Field(
        default="completed", description="留出区间预占生命周期状态"
    )
    report_path: str | None = Field(default=None, description="关联搜索报告文件绝对路径")
    selected_candidate_id: str | None = Field(default=None, description="冻结首选候选标识")
    data_hash: str | None = Field(default=None, description="行情快照 SHA256 哈希")
    quote_hash: str | None = Field(default=None, description="报价快照 SHA256 哈希")
    snapshot_id: str | None = Field(default=None, description="授权研究快照唯一标识")
    authorized_mapping_digest: str | None = Field(default=None, description="授权快照映射声明 SHA256 摘要")
    product_config_version: str | None = Field(default=None, description="产品与费率配置版本指纹")
    calendar_version: str | None = Field(default=None, description="交易日历版本指纹")
    registered_at: datetime = Field(description="登记时间（UTC）")
    enable_base_models: bool = Field(default=False, description="该轮是否启用通用底座因子")
    timesfm_model_id: str | None = Field(default=None, description="冻结的 TimesFM 底座模型 ID")
    timesfm_checksum_sha256: str | None = Field(default=None, description="冻结的 TimesFM 底座校验和")
    kronos_model_id: str | None = Field(default=None, description="冻结的 Kronos 底座模型 ID")
    kronos_checksum_sha256: str | None = Field(default=None, description="冻结的 Kronos 底座校验和")
    session_mode: SessionMode | None = Field(default=None, description="主流程盘型选择模式")
    session_ablation: SessionFactorAblation | None = Field(default=None, description="盘段因子消融分组")


class FrozenBaseModelEvidence(BaseModel):
    """单次日内研究冻结的 TimesFM / Kronos 通用底座版本与 PIT 血缘证据。"""

    timesfm_model_id: str = Field(description="冻结的 TimesFM LoRA 底座模型 ID")
    timesfm_checksum_sha256: str | None = Field(default=None, description="TimesFM 产物 SHA256 校验和")
    timesfm_data_cutoff_at: datetime | None = Field(default=None, description="TimesFM 训练数据最晚可见截止时间（UTC）")
    timesfm_created_at: datetime | None = Field(default=None, description="TimesFM 产物构建时间（UTC）")
    timesfm_artifact_dir: str = Field(default="", description="TimesFM 产物目录")
    timesfm_load_mode: str = Field(
        default="self_contained_checkpoint",
        description="TimesFM 实际加载方式（自包含合并检查点或外部主干依赖）",
    )
    timesfm_backbone: str | None = Field(default=None, description="TimesFM 预训练主干标识")
    timesfm_backbone_revision: str | None = Field(default=None, description="TimesFM 训练主干固定修订版本/提交哈希")
    timesfm_backbone_digest: str | None = Field(default=None, description="TimesFM 主干版本摘要")
    timesfm_intervals: list[str] = Field(default_factory=list, description="TimesFM 实际参与训练的周期列表")
    timesfm_products: list[str] = Field(default_factory=list, description="TimesFM 实际参与训练的品种列表")
    timesfm_session_coverage: dict[str, float] = Field(
        default_factory=dict, description="TimesFM 训练数据的分盘覆盖率（asia/europe/us/eu_us_overlap）"
    )
    kronos_model_id: str = Field(description="冻结的 Kronos LoRA 底座模型 ID")
    kronos_checksum_sha256: str | None = Field(default=None, description="Kronos 产物 SHA256 校验和")
    kronos_data_cutoff_at: datetime | None = Field(default=None, description="Kronos 训练数据最晚可见截止时间（UTC）")
    kronos_created_at: datetime | None = Field(default=None, description="Kronos 产物构建时间（UTC）")
    kronos_artifact_dir: str = Field(default="", description="Kronos 产物目录")
    kronos_load_mode: str = Field(
        default="lora_checkpoint_with_external_source_and_tokenizer",
        description="Kronos 实际加载方式（LoRA 检查点绑定冻结源码与分词器）",
    )
    kronos_backbone: str | None = Field(default=None, description="Kronos 预训练主干标识")
    kronos_source: str | None = Field(default=None, description="Kronos 上游源码路径或版本标识")
    kronos_source_digest: str | None = Field(default=None, description="Kronos 上游源码版本摘要")
    kronos_tokenizer: str | None = Field(default=None, description="Kronos 分词器路径或标识")
    kronos_tokenizer_digest: str | None = Field(default=None, description="Kronos 分词器版本摘要")
    kronos_intervals: list[str] = Field(default_factory=list, description="Kronos 实际参与训练的周期列表")
    kronos_products: list[str] = Field(default_factory=list, description="Kronos 实际参与训练的品种列表")
    kronos_session_coverage: dict[str, float] = Field(
        default_factory=dict, description="Kronos 训练数据的分盘覆盖率（asia/europe/us/eu_us_overlap）"
    )
    forecast_steps: int = Field(ge=1, description="两个底座共同预测步数")
    timesfm_context_length: int = Field(ge=1, description="TimesFM 上下文窗口长度")
    kronos_context_length: int = Field(ge=1, description="Kronos 上下文窗口长度")
    kronos_sample_count: int = Field(ge=1, description="Kronos 多路径采样次数")
    base_factor_stride: int = Field(ge=1, description="底座因子推理步长")
    seed: int = Field(default=42, description="固定随机种子")
    require_interval_training_evidence: bool = Field(
        default=True, description="选型时是否启用了目标周期训练证据严格校验"
    )
    earliest_required_cutoff: datetime | None = Field(
        default=None, description="所有候选最早因子锚点允许的底座训练截止上限（UTC）"
    )
    is_retrospective_replay: bool = Field(default=False, description="是否为历史截断之后构建权重的回顾性回放")


class BaseFactorGroupComparisonRow(BaseModel):
    """三折配对消融中单个因子组合的汇总结果及相对纯表格基线的差值。"""

    factor_group: BaseFactorGroup = Field(description="因子组合标识")
    candidate_id: str = Field(description="对应候选标识")
    median_e11_return_pct: float | None = Field(default=None, description="三折 E11 扣费净收益率中位数（%）")
    delta_vs_tabular_return_pct: float | None = Field(default=None, description="相对纯表格 E11 的净收益率差值（%）")
    median_realized_net_pnl_cny: float | None = Field(default=None, description="三折 E11 已实现净利润中位数（元）")
    delta_vs_tabular_pnl_cny: float | None = Field(default=None, description="相对纯表格 E11 的净利润差值（元）")
    worst_fold_max_drawdown_pct: float | None = Field(default=None, description="三折最差最大回撤（%）")
    median_turnover_ratio: float | None = Field(default=None, description="三折换手率中位数")
    min_timesfm_coverage: float = Field(default=0.0, description="三折最低 TimesFM 有限值覆盖率")
    min_kronos_coverage: float = Field(default=0.0, description="三折最低 Kronos 有限值覆盖率")
    valid_anchor_count: int = Field(default=0, ge=0, description="三折累计有效推理锚点数")
    coverage_status: Literal["ok", "ablated", "insufficient_coverage", "model_error"] = Field(
        default="ok", description="底座覆盖状态（区分主动消融、覆盖不足与模型失败）"
    )


class SessionDiagnosticsRow(BaseModel):
    """单个盘段或欧盘/美盘重叠区间的样本量、可成交覆盖率与执行成本诊断指标。"""

    bucket: str = Field(description="统计分桶标识：asia / europe / us / eu_us_overlap / off_session")
    sample_count: int = Field(default=0, ge=0, description="落入该分桶的行情 K 线样本数")
    decision_count: int = Field(default=0, ge=0, description="去重后的独立决策时点数")
    tradable_bar_count: int = Field(default=0, ge=0, description="处于银行积存金可交易时段内的 K 线数")
    tradable_coverage: float = Field(default=0.0, ge=0.0, le=1.0, description="银行积存金可交易时段覆盖率")
    bank_quote_bar_count: int = Field(default=0, ge=0, description="具备真实非合成银行双边报价的 K 线数")
    bank_quote_coverage: float = Field(default=0.0, ge=0.0, le=1.0, description="真实银行双边报价覆盖率")
    execution_verified: bool = Field(
        default=False,
        description="该分桶是否已通过真实银行双边报价覆盖验证（覆盖不足或代理价模式固定为 False）",
    )
    avg_spread_pct: float = Field(default=0.0, ge=0.0, description="分桶内平均买卖点差比例")
    avg_slippage_bps: float = Field(default=0.0, ge=0.0, description="分桶内平均附加滑点（bp）")
    overnight_gap_count: int = Field(default=0, ge=0, description="分桶内观测到的隔夜或跨休市跳空次数")
    avg_abs_overnight_gap_pct: float = Field(default=0.0, ge=0.0, description="隔夜/跨休市绝对跳空均值（%）")
    max_abs_overnight_gap_pct: float = Field(default=0.0, ge=0.0, description="隔夜/跨休市绝对跳空最大值（%）")
    observed_bid_ask_bar_count: int = Field(default=0, ge=0, description="具备同期历史买卖 K 线配对的柱数")
    observed_bid_ask_coverage: float = Field(default=0.0, ge=0.0, le=1.0, description="历史买卖 K 线点差覆盖率")
    observed_bid_ask_spread_pct: float | None = Field(
        default=None,
        ge=0.0,
        description="由历史买卖 K 线配对观测到的平均买卖点差比例（仅作诊断，不替代真实银行双边报价）",
    )


class SessionModeDiagnostics(BaseModel):
    """主流程盘型模式下的重叠去重统计、入场覆盖与分盘执行诊断汇总。"""

    session_mode: SessionMode = Field(description="生效的主流程盘型模式")
    session_ablation: SessionFactorAblation = Field(description="生效的盘段因子消融分组")
    total_bars: int = Field(default=0, ge=0, description="统计窗口总 K 线数")
    unique_decision_timestamps: int = Field(default=0, ge=0, description="去重后的唯一决策时点数")
    duplicate_overlap_timestamps_removed: int = Field(
        default=0, ge=0, description="重叠盘段中被去重剔除的重复决策时点数"
    )
    allowed_entry_timestamps: int = Field(default=0, ge=0, description="当前盘型允许产生入场信号的决策时点数")
    execution_verified: bool = Field(
        default=False,
        description="当前盘型覆盖的活跃盘段是否全部通过真实银行双边报价执行验证",
    )
    unverified_sessions: list[str] = Field(
        default_factory=list,
        description="真实银行双边报价覆盖不足、标记为执行未验证的盘段列表",
    )
    by_session: list[SessionDiagnosticsRow] = Field(
        default_factory=list,
        description="按亚盘、欧盘、美盘、欧盘/美盘重叠及休市外分桶统计的明细",
    )
    observed_bid_ask_spread_pct: float | None = Field(
        default=None,
        ge=0.0,
        description="全窗口历史买卖 K 线配对观测到的平均点差比例（无配对来源时为 None）",
    )
    observed_bid_ask_coverage: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="全窗口历史买卖 K 线点差覆盖率",
    )


class IntradayPreflightReport(BaseModel):
    """日内搜索 --preflight-only 预检报告（只读，不读取留出结果或不消耗窗口）。"""

    instrument_id: str = Field(description="交易标的编码")
    kline_product: str = Field(description="K 线品种编码")
    kline_interval: Literal["day", "m60", "m15"] = Field(description="K 线周期")
    kline_source: str = Field(description="单一 K 线来源")
    as_of: datetime = Field(description="固定行情快照截止时刻（UTC）")
    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = Field(description="执行模式")
    enable_base_models: bool = Field(description="是否启用通用底座")
    total_bars: int = Field(default=0, ge=0, description="有效 K 线根数")
    trading_days_count: int = Field(default=0, ge=0, description="完整交易日数")
    min_trading_days_required: int = Field(default=60, ge=1, description="要求的最低完整交易日数")
    fold_boundaries: list[dict[str, Any]] = Field(default_factory=list, description="三折拟用切分边界")
    holdout_boundary: dict[str, Any] | None = Field(default=None, description="拟用留出区间边界（仅边界，不回放）")
    earliest_allowed_base_cutoff: datetime | None = Field(
        default=None, description="所有候选最早因子锚点允许的底座训练截止上限（UTC）"
    )
    estimated_anchor_count: int = Field(default=0, ge=0, description="估算总底座推理锚点数")
    warmup_bar_count: int = Field(default=0, ge=0, description="首个有效推理锚点前的预热 K 线根数")
    quote_product_code: str | None = Field(default=None, description="V1 授权银行双边报价产品编码")
    quote_source_id: str | None = Field(default=None, description="V1 授权银行双边报价源标识")
    snapshot_id: str | None = Field(default=None, description="授权研究快照唯一标识")
    authorized_mapping_digest: str | None = Field(default=None, description="授权快照映射声明 SHA256 摘要")
    quote_count: int = Field(default=0, ge=0, description="V1 合格银行双边报价条数")
    quote_hash: str | None = Field(default=None, description="V1 冻结双边报价池 SHA256 哈希")
    quote_coverage_gaps: list[str] = Field(default_factory=list, description="V1 银行双边报价窗口覆盖缺口")
    product_config_version: str | None = Field(default=None, description="冻结产品规则与费率版本指纹")
    calendar_version: str | None = Field(default=None, description="冻结交易日历版本指纹")
    input_fingerprint: str | None = Field(default=None, description="稳定输入身份指纹")
    request_fingerprint: str | None = Field(default=None, description="含最终切分边界的请求指纹")
    evaluation_status: Literal["planned", "reusable_consumed", "blocked"] = Field(
        default="blocked",
        description="预检评估状态：拟评估（planned）、已消费可复用（reusable_consumed）或被阻塞（blocked）",
    )
    matched_run_id: str | None = Field(default=None, description="命中已有留出登记时的原运行 ID（仅登记元数据）")
    excluded_trading_days: dict[str, int] = Field(default_factory=dict, description="按原因分类的被剔除交易日统计")
    frozen_base_models: FrozenBaseModelEvidence | None = Field(
        default=None, description="若存在合规底座则列出候选冻结版本证据"
    )
    ready: bool = Field(default=False, description="数据、报价与底座是否满足运行条件")
    missing_items: list[str] = Field(default_factory=list, description="缺失的数据、报价或底座条件清单")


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
        default_factory=lambda: [HoldingPeriod.D3],
        min_length=1,
        description="训练与多周期仲裁的持有期列表",
    )
    spread_pct: float = Field(default=0.002, ge=0.0, lt=0.05, allow_inf_nan=False, description="模拟双边点差比例")
    enable_hmm: bool = Field(default=True, description="是否启用纯 numpy/scipy 因果 HMM 体制模型")
    hmm_n_states: int = Field(default=3, ge=2, le=5, description="HMM 隐状态数量")
    enable_base_models: bool = Field(
        default=True,
        description="是否接入 TimesFM / Kronos LoRA 通用底座因子（缺少合规底座时直接失败，不做零样本兜底）",
    )
    base_factor_group: BaseFactorGroup = Field(
        default="both_bases",
        description="底座因子消融组：tabular_only / timesfm_only / kronos_only / both_bases",
    )
    frozen_timesfm_model_id: str | None = Field(
        default=None, max_length=128, description="显式冻结复盘的 TimesFM 底座模型 ID"
    )
    frozen_kronos_model_id: str | None = Field(
        default=None, max_length=128, description="显式冻结复盘的 Kronos 底座模型 ID"
    )
    require_interval_training_evidence: bool = Field(
        default=True, description="冻结复盘底座解析时是否严格校验目标周期训练证据"
    )
    replay_fold_index: int | None = Field(
        default=None, ge=0, description="复盘原研究报告指定的验证折索引（留空默认复盘留出集）"
    )
    frozen_fit_end: int | None = Field(default=None, ge=1, description="显式冻结复盘的训练截止索引")
    frozen_test_start: int | None = Field(default=None, ge=1, description="显式冻结复盘的验证起始索引")
    frozen_test_end: int | None = Field(default=None, ge=2, description="显式冻结复盘的验证结束索引")
    kronos_sample_count: int = Field(default=8, ge=1, le=64, description="Kronos 独立路径采样次数")
    base_factor_stride: int = Field(default=1, ge=1, le=96, description="底座因子推理步长（K 线根数）")
    group_dropout_rate: float = Field(
        default=0.15, ge=0.0, le=0.5, allow_inf_nan=False, description="底座因子组随机置空比例"
    )
    num_boost_round: int = Field(default=80, ge=10, le=500, description="融合 LightGBM 迭代轮数")
    learning_rate: float = Field(default=0.03, gt=0.0, le=0.5, allow_inf_nan=False, description="融合 LightGBM 学习率")
    training_lookback_bars: int | None = Field(default=None, ge=60, description="训练与校准最多使用的最近 K 线根数")
    training_half_life_samples: int | None = Field(default=None, ge=16, description="训练样本指数权重的半衰期")
    calibration_recent_samples: int | None = Field(default=None, ge=16, description="用于近期偏差修正的成熟校准样本数")
    training_cutoff_at: AwareDatetime | None = Field(default=None, description="滚动复训使用的训练数据可用时间上限")
    lambda_downside: float = Field(
        default=0.0, ge=0.0, le=10.0, allow_inf_nan=False, description="多周期仲裁下行风险惩罚系数"
    )
    lambda_uncertainty: float = Field(
        default=0.0, ge=0.0, le=10.0, allow_inf_nan=False, description="多周期仲裁不确定性惩罚系数"
    )
    entry_threshold: float = Field(
        default=0.0, ge=-0.1, le=0.2, allow_inf_nan=False, description="E09/E11 开仓期望净收益与打分基础阈值"
    )
    exit_threshold: float = Field(
        default=-0.004, ge=-0.2, le=0.05, allow_inf_nan=False, description="E09/E11 平仓期望净收益阈值"
    )
    cost_deadband_multiplier: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        allow_inf_nan=False,
        description="基于实时往返成本动态放大的无交易区倍率（0 表示仅用静态开平仓阈值）",
    )
    hmm_switch_prob_threshold: float = Field(
        default=0.35, ge=0.0, le=1.0, allow_inf_nan=False, description="HMM 高切换概率过滤阈值"
    )
    hmm_entry_penalty: float = Field(
        default=0.0, ge=0.0, le=0.1, allow_inf_nan=False, description="HMM 高波/高切换体制下的额外开仓惩罚"
    )
    vol_adaptive_threshold_scale: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        allow_inf_nan=False,
        description="波动率状态自适应阈值放大系数（按因果滚动中位波动率缩放开平仓门槛，0 为禁用）",
    )
    trailing_stop_vol_mult: float = Field(
        default=0.0,
        ge=0.0,
        le=20.0,
        allow_inf_nan=False,
        description="基于因果已实现波动率/ATR 的动态追踪止损倍数（0 为禁用）",
    )
    take_profit_vol_mult: float = Field(
        default=0.0,
        ge=0.0,
        le=30.0,
        allow_inf_nan=False,
        description="基于因果已实现波动率/ATR 的动态止盈倍数（0 为禁用）",
    )
    trailing_stop_vol_scale: Literal["bar", "daily_atr"] = Field(
        default="bar",
        description="动态追踪止损与止盈的波动率尺度：bar（柱级波幅）或 daily_atr（因果日级 ATR）",
    )
    regime_drawdown_gate_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        allow_inf_nan=False,
        description="牛熊拐点因果滚动回撤门控阈值（标的相对近 28 个自然日高点回撤达到该比例时屏蔽新开多仓，0 为禁用）",
    )
    regime_drawdown_force_exit: bool = Field(
        default=False,
        description="触发回撤门控时是否同步对已持仓发出主动平仓信号，并启用回滞解除锁以减少阈值附近来回换手",
    )
    regime_drawdown_reentry_ratio: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="回撤门控回滞解除比例：当滚动回撤回落至 regime_drawdown_gate_pct * 该比例以下时解除锁定",
    )
    trend_ma_gate_days: int = Field(
        default=0,
        ge=0,
        le=120,
        description="熊市/震荡市因果日均线趋势门控窗口（已完结交易日数，收盘低于该均线时屏蔽新开多仓，0 为禁用）",
    )
    include_macro_cross_factors: bool = Field(
        default=False,
        description="是否启用宏观与跨品种联动防御因子（MACRO-DXY、MACRO-US10Y、WG-XAGUSD 金银比，严格 PIT 匹配）",
    )
    include_cross_market_factors: bool = Field(
        default=False,
        description="是否启用 8 维跨市场基差与分数阶差分中短线因子（含基差/价格发现与 4 项 FFD 宏观期现锚）",
    )
    extra_factor_names: list[str] = Field(
        default_factory=list,
        description="按盘型显式启用的 RSI 扩展因果因子名称列表（留空则不注入扩展因子）",
    )
    excluded_factor_names: list[str] = Field(
        default_factory=list,
        description="留一法或消融阶段显式剔除的因子名称列表（留空则不剔除）",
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
    max_holding_days: int | None = Field(default=None, ge=1, le=365, description="E11 最长持仓自然日")
    allow_horizon_rollover: bool = Field(
        default=False,
        description="E11 持仓到达计划持有期时，若未触发卖出信号与亏损熔断则顺延持有期，避免无效换手费损",
    )
    intraday_mode: bool = Field(default=False, description="是否启用同日平仓日内研究模式（默认关闭）")
    session_mode: SessionMode | None = Field(
        default=None,
        description="主流程盘型选择模式（asia/europe/us/fused；留空保持历史兼容口径）",
    )
    session_ablation: SessionFactorAblation | None = Field(
        default=None,
        description="盘段因子消融分组控制（留空时按 session_mode 自动匹配）",
    )
    include_basis_factors: bool = Field(
        default=True,
        description="启用盘段因子时是否包含境内外基差因子与缺失掩码",
    )
    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = Field(
        default="proxy_v0", description="日内执行回放模式：proxy_v0 代理价或 bank_quote_v1 银行双边报价"
    )
    execution_delay_seconds: float = Field(
        default=60.0, ge=0.0, le=3600.0, allow_inf_nan=False, description="信号可用至最早可成交的执行延迟（秒）"
    )
    no_new_entry_before_close_minutes: int = Field(
        default=30, ge=1, le=240, description="日内边界前禁止新开仓的提前分钟数"
    )
    force_exit_before_close_minutes: int = Field(
        default=15, ge=0, le=180, description="日内边界前触发强制平仓窗口的提前分钟数"
    )
    max_holding_minutes: int | None = Field(default=None, ge=15, le=1440, description="日内单笔最长持仓分钟数")
    quote_product_code: str | None = Field(default=None, max_length=64, description="V1 银行双边报价产品编码")
    quote_source_id: str | None = Field(default=None, max_length=64, description="V1 授权银行双边报价源标识")
    max_quote_age_seconds: float = Field(
        default=60.0, gt=0.0, le=600.0, allow_inf_nan=False, description="V1 双边报价最大允许陈旧时长（秒）"
    )
    is_programmatic_execution: bool = Field(default=True, description="V1 RFQ 回放是否按程序化执行路径计算")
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

    @field_validator(
        "kline_product",
        "kline_source",
        "preset_run_id",
        "quote_product_code",
        "quote_source_id",
        "frozen_timesfm_model_id",
        "frozen_kronos_model_id",
        mode="before",
    )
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
        if self.training_cutoff_at is not None and (
            not self.kline_source or self.as_of is None or self.training_cutoff_at >= self.as_of
        ):
            raise ValueError("training_cutoff_at 需要指定单一 kline_source 且必须早于 as_of")
        if self.evaluation_mode == "research":
            if self.auto_promote:
                raise ValueError("严格研究模式（research）禁止启用 auto_promote")
            if not self.kline_source:
                raise ValueError("严格研究模式（research）必须指定单一 kline_source")
            if self.as_of is None:
                raise ValueError("严格研究模式（research）必须指定带时区的 as_of")
        if self.intraday_mode:
            if self.evaluation_mode != "research":
                raise ValueError("日内研究模式仅支持 evaluation_mode='research'，禁止登记或修改线上模型")
            if self.auto_promote:
                raise ValueError("日内研究模式禁止启用 auto_promote")
            if self.kline_interval == "day":
                raise ValueError("日内研究模式仅支持分钟级周期（m15 或 m60）")
            non_intraday = [h.value for h in self.horizons if h not in _INTRADAY_ONLY_HORIZONS]
            if non_intraday:
                raise ValueError(f"日内研究模式仅允许 H1/H4 持有期，不支持：{', '.join(non_intraday)}")
            if self.force_exit_before_close_minutes > self.no_new_entry_before_close_minutes:
                raise ValueError("force_exit_before_close_minutes 不得大于 no_new_entry_before_close_minutes")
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
    realized_net_pnl_cny: float | None = Field(default=None, description="样本外已实现扣费净利润（元）")
    fee_cost_cny: float | None = Field(default=None, description="累计手续费支出（元）")
    slippage_cost_cny: float | None = Field(default=None, description="累计滑点与点差成本（元）")
    turnover_ratio: float | None = Field(default=None, description="区间换手率（总成交额 / 初始资金）")
    rejected_orders: int = Field(default=0, description="报价不足或 RFQ 拒单次数")
    exit_failures: int = Field(default=0, description="退出失败次数")
    open_positions_at_boundary: int = Field(default=0, description="日内边界仍未平仓的违规次数")
    active_trade_days: int = Field(default=0, description="发生已完成往返交易的交易日数")
    daily_sharpe_ratio: float | None = Field(default=None, description="按交易日净值收益率计算的年化夏普比率")
    execution_accepted: bool = Field(default=True, description="执行验收是否通过（边界未平仓为 0）")
    unrealized_pnl_cny: float | None = Field(default=None, description="期末未平仓按估值计提的未实现损益（元）")
    ending_grams: float = Field(default=0.0, ge=0.0, description="期末剩余持仓克数")
    valuation_source: str | None = Field(default=None, description="期末未实现损益估值来源标识")
    initial_equity_cny: float | None = Field(default=None, description="窗口初始净值（元）")
    daily_equity_series: dict[str, float] = Field(default_factory=dict, description="逐交易日净值序列（ISO日期 -> 元）")
    stability_score: float | None = Field(default=None, description="按交易日净值序列计算的稳定性指标")


class StressTestResult(BaseModel):
    """成本与延迟恶化压力场景验收结果。"""

    scenario_name: str = Field(description="压力场景标识")
    spread_multiplier: float = Field(default=1.0, ge=1.0, description="点差放大倍数（V0）")
    extra_slippage_bps: float = Field(default=0.0, ge=0.0, description="每边额外不利滑点（bp，V1）")
    extra_delay_seconds: float = Field(default=0.0, ge=0.0, description="额外执行延迟（秒）")
    e11: AblationMetricRow | None = Field(default=None, description="压力场景下 E11 留出指标")
    baseline_e11: AblationMetricRow | None = Field(default=None, description="同一压力场景下固定默认 E11 对照指标")
    e00_baseline: AblationMetricRow | None = Field(default=None, description="同一压力场景下买入持有（E00）对照指标")
    e01_baseline: AblationMetricRow | None = Field(default=None, description="同一压力场景下简单动量（E01）对照指标")
    cash_baseline: AblationMetricRow | None = Field(default=None, description="同一压力场景下现金基准指标")
    passed: bool = Field(default=False, description="压力场景验收是否通过")
    failure_reasons: list[str] = Field(default_factory=list, description="压力场景未通过原因")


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
    session_mode: SessionMode | None = Field(default=None, description="本次实验生效的盘型模式")
    session_ablation: SessionFactorAblation | None = Field(default=None, description="本次实验生效的盘段因子消融分组")
    session_diagnostics: SessionModeDiagnostics | None = Field(
        default=None, description="按盘型、盘段与欧盘/美盘重叠汇总的执行与覆盖诊断"
    )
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
    trading_days: int | None = Field(default=None, description="该折验证区间包含的完整交易日数")
    turnover_ratio: float | None = Field(default=None, description="该折 E11 换手率")
    open_positions_at_boundary: int = Field(default=0, description="该折边界未平仓次数")
    timesfm_coverage: float | None = Field(default=None, description="该折 TimesFM 因子有限值覆盖率")
    kronos_coverage: float | None = Field(default=None, description="该折 Kronos 因子有限值覆盖率")
    valid_anchor_count: int = Field(default=0, ge=0, description="该折有效底座推理锚点数")
    timesfm_valid_anchor_count: int = Field(default=0, ge=0, description="该折 TimesFM 有效推理锚点数")
    kronos_valid_anchor_count: int = Field(default=0, ge=0, description="该折 Kronos 有效推理锚点数")
    candidate_sample_count: int = Field(default=0, ge=0, description="该折候选训练样本数")
    warmup_bar_count: int = Field(default=0, ge=0, description="该折首个有效锚点前的预热 K 线根数")
    delta_vs_tabular_return_pct: float | None = Field(
        default=None, description="该折相对固定纯表格 E11 的净收益率差值（%）"
    )
    delta_vs_tabular_pnl_cny: float | None = Field(
        default=None, description="该折相对固定纯表格 E11 的净利润差值（元）"
    )
    factor_group: BaseFactorGroup | None = Field(default=None, description="该折所属底座因子消融组")
    factor_group_status: Literal["ok", "ablated", "natural_missing", "model_error"] | None = Field(
        default=None, description="该折因子覆盖与状态分类"
    )
    bars_hash: str | None = Field(default=None, description="该折冻结行情窗口 SHA256 摘要")
    realized_net_pnl_cny: float | None = Field(default=None, description="该折 E11 已实现扣费净利润（元）")


class FullPipelineCandidateResult(BaseModel):
    """单个候选参数组合在三折滚动验证中的汇总结果。"""

    candidate_id: str = Field(description="候选唯一标识")
    stage: str = Field(description="所属分阶段搜索环节")
    generation_order: int = Field(ge=0, description="候选生成顺序（用于并列打破）")
    params: FullPipelineExperimentRequest = Field(description="候选完整参数配置")
    folds: list[FullPipelineFoldMetrics] = Field(default_factory=list, description="三折逐折评估指标")
    qualified: bool = Field(default=False, description="是否满足三折参与排序条件")
    disqualification_reason: str | None = Field(default=None, description="淘汰原因")
    cumulative_realized_net_pnl_cny: float | None = Field(
        default=None, description="三折累计已实现扣费净利润（元，波段排序主目标）"
    )
    median_e11_return_pct: float | None = Field(default=None, description="三折 E11 扣费净收益中位数（%）")
    worst_fold_max_drawdown_pct: float | None = Field(default=None, description="三折最差最大回撤（%）")
    min_fold_trade_count: int = Field(default=0, description="三折中最少往返交易笔数")
    median_turnover_ratio: float | None = Field(default=None, description="三折 E11 换手率中位数")
    min_fold_trade_days: int = Field(default=0, description="三折中最少活跃交易日数")
    factor_group: BaseFactorGroup | None = Field(default=None, description="该候选使用的底座因子组合")
    min_timesfm_coverage: float | None = Field(default=None, description="三折中最低 TimesFM 覆盖率")
    min_kronos_coverage: float | None = Field(default=None, description="三折中最低 Kronos 覆盖率")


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
    momentum_baseline: AblationMetricRow | None = Field(
        default=None,
        description="同口径简单动量基线（E01）在留出集上的对照指标",
    )
    cash_baseline: AblationMetricRow | None = Field(
        default=None,
        description="现金基准（零仓位零交易）在留出集上的对照指标",
    )
    stress_results: list[StressTestResult] = Field(
        default_factory=list,
        description="事前冻结成本与延迟恶化压力场景验收结果",
    )
    holdout_start_date: str | None = Field(default=None, description="留出区间起始交易日（ISO 日期）")
    holdout_end_date: str | None = Field(default=None, description="留出区间结束交易日（ISO 日期）")
    passed: bool = Field(default=False, description="是否通过全部留出集准入门槛")
    failure_reasons: list[str] = Field(default_factory=list, description="未通过的验收原因列表")


class HoldoutRegimeWindowResult(BaseModel):
    """单个非重叠留出子窗口的体制分类与冻结策略回放结果。"""

    window_index: int = Field(ge=0, description="非重叠留出子窗口序号（按时间顺序从 0 开始）")
    label: str = Field(description="子窗口标识名称")
    regime: Literal["bull", "sideways", "bear"] = Field(description="按窗口买入并持有收益划分的市场体制")
    test_start: int = Field(ge=0, description="子窗口起始索引（含）")
    test_end: int = Field(ge=1, description="子窗口结束索引（不含）")
    start_time: datetime | None = Field(default=None, description="子窗口首柱时间（UTC）")
    end_time: datetime | None = Field(default=None, description="子窗口末柱时间（UTC）")
    bar_count: int = Field(ge=0, description="子窗口包含的 K 线根数")
    buy_and_hold_return_pct: float = Field(description="子窗口买入并持有净收益率（%）")
    e11: AblationMetricRow = Field(description="冻结策略 E11 在该子窗口的扣费回放指标")
    baseline_e11: AblationMetricRow | None = Field(default=None, description="内置默认参数 E11 在该子窗口的对照指标")
    cash_baseline: AblationMetricRow | None = Field(default=None, description="现金基准在该子窗口的对照指标")
    excess_vs_baseline_pct: float = Field(default=0.0, description="冻结 E11 相对内置基线 E11 的超额收益（%）")
    excess_vs_buy_hold_pct: float = Field(default=0.0, description="冻结 E11 相对买入并持有的超额收益（%）")


class MultiWindowHoldoutReport(BaseModel):
    """冻结参数在多个非重叠按时间顺序留出子窗口上的分体制单次验收报告。"""

    fit_end: int = Field(ge=0, description="冻结模型训练截止索引（左闭右开）")
    holdout_start: int = Field(ge=0, description="总留出区间起始索引（含隔离期）")
    holdout_end: int = Field(ge=1, description="总留出区间结束索引（不含）")
    candidate_id: str = Field(description="冻结参数候选标识")
    windows: list[HoldoutRegimeWindowResult] = Field(default_factory=list, description="各非重叠子窗口分体制明细")
    regime_summary: dict[str, dict[str, float | int]] = Field(
        default_factory=dict,
        description="按牛市/震荡/熊市体制汇总的窗口数、平均净收益与平均超额收益",
    )
    overall_mean_return_pct: float = Field(default=0.0, description="全部非重叠子窗口平均扣费净收益（%）")
    overall_worst_drawdown_pct: float = Field(default=0.0, description="全部非重叠子窗口最差最大回撤（%）")
    total_trades: int = Field(default=0, ge=0, description="全部非重叠子窗口累计已完成往返交易笔数")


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
    max_candidates: int = Field(default=24, ge=1, le=128, description="去重后最多评估的候选组数")
    candidate_horizons: list[HoldingPeriod] | None = Field(
        default=None,
        description="待搜索的候选持有期列表（如 1d/3d/1w/2w/1m）；设置后逐一评估单周期与多周期组合并自动匹配隔离步长",
    )
    intraday_mode: bool = Field(default=False, description="是否启用同日平仓日内搜索模式（默认关闭）")
    session_mode: SessionMode | None = Field(
        default=None,
        description="主流程盘型选择模式（asia/europe/us/fused；留空保持历史兼容口径）",
    )
    session_ablation: SessionFactorAblation | None = Field(
        default=None,
        description="盘段因子消融分组控制（留空时按 session_mode 自动匹配）",
    )
    include_basis_factors: bool = Field(
        default=True,
        description="启用盘段因子时是否包含境内外基差因子及缺失状态记录",
    )
    include_macro_cross_factors: bool = Field(
        default=False,
        description="是否启用宏观与跨品种联动防御因子（MACRO-DXY、MACRO-US10Y、WG-XAGUSD 金银比）",
    )
    include_cross_market_factors: bool = Field(
        default=False,
        description="是否启用 8 维跨市场基差与分数阶差分中短线因子（严格 PIT 匹配与陈旧度缺失容错）",
    )
    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = Field(
        default="proxy_v0", description="日内执行回放模式：proxy_v0 代理价或 bank_quote_v1 银行双边报价"
    )
    enable_base_models: bool | None = Field(
        default=None, description="是否启用底座因子（日内研究模式默认显式关闭 False）"
    )
    base_factor_group: BaseFactorGroup = Field(
        default="both_bases",
        description="启用通用底座时使用的底座因子组（tabular_only / timesfm_only / kronos_only / both_bases）",
    )
    trailing_stop_vol_scale: Literal["bar", "daily_atr"] = Field(
        default="bar",
        description="动态追踪止损与止盈的波动率尺度（bar 或 daily_atr）",
    )
    base_factor_stride: int = Field(default=1, ge=1, le=96, description="底座因子推理步长（K 线根数）")
    kronos_sample_count: int = Field(default=8, ge=1, le=64, description="Kronos 独立路径采样次数")
    min_base_factor_coverage: float = Field(
        default=0.90, ge=0.0, le=1.0, allow_inf_nan=False, description="启用底座组每折与留出最低有限值覆盖率门槛"
    )
    require_interval_training_evidence: bool = Field(
        default=True, description="日内选型是否要求底座清单包含目标周期的实际训练证据"
    )
    execution_delay_seconds: float = Field(
        default=60.0, ge=0.0, le=3600.0, allow_inf_nan=False, description="信号可用至最早可成交的执行延迟（秒）"
    )
    no_new_entry_before_close_minutes: int = Field(
        default=30, ge=1, le=240, description="日内边界前禁止新开仓的提前分钟数"
    )
    force_exit_before_close_minutes: int = Field(
        default=15, ge=0, le=180, description="日内边界前触发强制平仓窗口的提前分钟数"
    )
    quote_product_code: str | None = Field(default=None, max_length=64, description="V1 银行双边报价产品编码")
    quote_source_id: str | None = Field(default=None, max_length=64, description="V1 授权银行双边报价源标识")
    max_quote_age_seconds: float = Field(
        default=60.0, gt=0.0, le=600.0, allow_inf_nan=False, description="V1 双边报价最大允许陈旧时长（秒）"
    )
    is_programmatic_execution: bool = Field(default=True, description="V1 RFQ 回放是否按程序化执行路径计算")
    min_trading_days: int = Field(default=60, ge=10, le=1000, description="日内研究最低完整交易日数门槛")
    min_fold_trades: int = Field(default=5, ge=1, le=200, description="日内单验证折最低已完成往返交易笔数")
    min_fold_trade_days: int = Field(default=3, ge=1, le=100, description="日内单验证折最低活跃交易日数")
    min_holdout_trades: int = Field(default=15, ge=1, le=500, description="日内留出集最低已完成往返交易笔数")
    min_holdout_trade_days: int = Field(default=10, ge=1, le=200, description="日内留出集最低活跃交易日数")
    min_new_trading_days_for_reeval: int = Field(
        default=20, ge=1, le=200, description="连续复评触发所需的新增未验收交易日数"
    )
    max_drawdown_budget_pct: float = Field(
        default=5.0, gt=0.0, le=50.0, allow_inf_nan=False, description="日内研究最大回撤风险预算（%）"
    )
    v0_stress_spread_multiplier: float = Field(
        default=1.5, ge=1.0, le=5.0, allow_inf_nan=False, description="V0 压力测试点差放大倍数"
    )
    v1_stress_extra_slippage_bps: float = Field(
        default=5.0, ge=0.0, le=100.0, allow_inf_nan=False, description="V1 压力测试每边额外滑点（bp）"
    )
    stress_extra_delay_bars: int = Field(default=1, ge=0, le=16, description="压力测试额外执行延迟柱数")

    @field_validator("quote_product_code", "quote_source_id", mode="before")
    @classmethod
    def _normalize_quote_fields(cls, value: object) -> object:
        """将空白报价标识归一化为 None。"""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("candidate_horizons")
    @classmethod
    def _dedupe_candidate_horizons(cls, value: list[HoldingPeriod] | None) -> list[HoldingPeriod] | None:
        """去重并校验候选持有期列表非空。"""
        if value is None:
            return None
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise ValueError("candidate_horizons 不能为空列表")
        return deduped

    @model_validator(mode="after")
    def _validate_intraday_search_fields(self) -> FullPipelineSearchRequest:
        """校验日内搜索模式与候选持有期边界参数。"""
        if self.candidate_horizons is not None:
            if self.intraday_mode:
                allowed_intraday = {HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1}
                invalid_intraday = [h.value for h in self.candidate_horizons if h not in allowed_intraday]
                if invalid_intraday:
                    raise ValueError(f"日内搜索模式不支持跨日波段持有期：{invalid_intraday}")
            elif self.kline_interval == "day":
                invalid_day = [h.value for h in self.candidate_horizons if h in {HoldingPeriod.H1, HoldingPeriod.H4}]
                if invalid_day:
                    raise ValueError(f"日线波段搜索不支持小时级持有期：{invalid_day}")
        if self.intraday_mode:
            if self.kline_interval == "day":
                raise ValueError("日内搜索模式仅支持分钟级周期（m15 或 m60）")
            if self.force_exit_before_close_minutes > self.no_new_entry_before_close_minutes:
                raise ValueError("force_exit_before_close_minutes 不得大于 no_new_entry_before_close_minutes")
            if self.enable_base_models and self.max_candidates < 4:
                raise ValueError("启用双底座日内评估时 max_candidates 至少为 4，以容纳四组配对消融")
        return self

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
    candidate_horizons: list[HoldingPeriod] | None = Field(
        default=None, description="本次参数搜索使用的候选持有期空间（旧版报告为 None，沿用默认空间）"
    )
    data_evidence: FullPipelineSnapshotEvidence | None = Field(default=None, description="固定快照数据证据")
    baseline_params: FullPipelineExperimentRequest = Field(description="内置基线默认参数")
    candidates: list[FullPipelineCandidateResult] = Field(default_factory=list, description="所有评估候选的逐折结果")
    selected_candidate_id: str | None = Field(default=None, description="三折验证选出的冻结首选候选 ID")
    recommended_params: FullPipelineExperimentRequest | None = Field(
        default=None, description="通过留出集验收的推荐参数（未通过为 None）"
    )
    holdout: FullPipelineHoldoutResult | None = Field(default=None, description="独立 30% 留出集单次验收结果")
    intraday_mode: bool = Field(default=False, description="是否为日内同日平仓研究报告")
    session_mode: SessionMode | None = Field(default=None, description="本次搜索生效的盘型模式")
    session_ablation: SessionFactorAblation | None = Field(default=None, description="本次搜索生效的盘段因子消融分组")
    session_diagnostics: SessionModeDiagnostics | None = Field(
        default=None, description="按盘型、盘段与欧盘/美盘重叠统计的执行与覆盖诊断"
    )
    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = Field(
        default="proxy_v0", description="执行回放模式（proxy_v0 代理价或 bank_quote_v1 银行双边报价）"
    )
    intraday_evidence: IntradayExecutionEvidence | None = Field(
        default=None, description="日内研究与报价复验的可追溯证据"
    )
    frozen_base_models: FrozenBaseModelEvidence | None = Field(
        default=None, description="本次研究冻结的 TimesFM / Kronos 通用底座版本与血缘证据"
    )
    paired_ablation_summary: list[BaseFactorGroupComparisonRow] = Field(
        default_factory=list, description="三折配对消融（纯表格/仅TimesFM/仅Kronos/双底座）对比摘要"
    )
    model_integration_signed_off: bool = Field(
        default=False, description="TimesFM 与 Kronos 底座接入及覆盖验收是否签收（独立于收益推荐）"
    )
    retrospective_replay: bool = Field(default=False, description="是否使用了历史截断后构建的权重执行回顾性回放")
    request_fingerprint: str | None = Field(default=None, description="输入快照、基线与规则口径的幂等指纹")
    input_fingerprint: str | None = Field(default=None, description="不含顺延留出边界的稳定输入身份指纹")
    reused_from_run_id: str | None = Field(default=None, description="幂等复评时直接复用的历史报告 ID")
    previous_baseline_run_id: str | None = Field(default=None, description="上一轮已通过 V1 验收的研究基线报告 ID")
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


class SwingHoldoutConsumptionRecord(BaseModel):
    """跨研究批次共享的波段留出窗口消费与预占原子登记记录。"""

    record_id: str = Field(description="消费登记唯一标识")
    snapshot_id: str = Field(description="关联研究批次标识")
    owner_run_dir: str = Field(description="拥有该预占的运行目录规范化绝对路径")
    kline_product: str = Field(description="规范化 K 线品种编码")
    kline_source: str = Field(description="规范化 K 线数据来源")
    kline_interval: str = Field(default="m15", description="K 线周期（仅记录审计，重叠校验不按周期豁免）")
    holdout_start_utc: AwareDatetime = Field(description="留出区间起始时刻（UTC）")
    holdout_end_utc: AwareDatetime = Field(description="留出区间结束时刻（UTC）")
    protocol_fingerprint: str = Field(description="按实际运行参数与资产摘要重算的协议指纹")
    status: Literal["in_progress", "completed", "aborted", "historical_imported"] = Field(
        description="消费登记生命周期状态"
    )
    source_origin: str = Field(default="swing_accept", description="登记来源说明或原始文件绝对路径")
    created_at_utc: AwareDatetime = Field(description="登记创建时间（UTC）")
    updated_at_utc: AwareDatetime = Field(description="登记更新时间（UTC）")
    evaluation_path: str | None = Field(default=None, description="关联正式验收结果文件绝对路径")
    completed_modes: list[str] = Field(default_factory=list, description="中断恢复检查点：已完成盘型列表")


class MultiSessionSearchReport(BaseModel):
    """四种盘型（asia/europe/us/fused）独立参数搜索与留出验收汇总报告。"""

    run_id: str = Field(description="四盘型联合运行唯一标识")
    instrument_id: str = Field(description="交易标的编码")
    kline_product: str = Field(description="K 线品种编码")
    kline_interval: Literal["day", "m60", "m15"] = Field(description="K 线周期")
    kline_source: str = Field(description="单一 K 线数据来源")
    as_of: datetime = Field(description="固定行情快照截止时刻（UTC）")
    enable_base_models: bool = Field(default=False, description="本次四盘搜索是否启用通用底座")
    frozen_base_models: FrozenBaseModelEvidence | None = Field(
        default=None, description="四盘型在同一折内共同复用的冻结通用底座证据"
    )
    modes: dict[str, FullPipelineSearchReport] = Field(
        default_factory=dict,
        description="按盘型（asia/europe/us/fused）索引的独立搜索与留出验收报告",
    )
    rolling_best_mode: SessionMode | None = Field(
        default=None,
        description="仅依据滚动验证集累计已实现净利润确定的跨盘最优盘型（冻结于打开留出前）",
    )
    best_mode: SessionMode | None = Field(
        default=None,
        description="按滚动验证顺序通过留出验收的最优盘型模式（全部未通过时为 None）",
    )
    executed_at: datetime = Field(description="联合搜索完成时间（UTC）")
