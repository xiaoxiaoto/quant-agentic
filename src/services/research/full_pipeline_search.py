"""主流程分阶段参数搜索、三折滚动验证排序与独立留出集单次验收服务。"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import statistics
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, Literal

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.session import BasisReferenceBar
from src.contracts.enums.trading import HoldingPeriod, SessionMode, TradeDirection
from src.contracts.exceptions import BaseModelUnavailableError
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    BaseFactorGroup,
    BaseFactorGroupComparisonRow,
    FrozenBaseModelEvidence,
    FullPipelineCandidateResult,
    FullPipelineExperimentRequest,
    FullPipelineFoldMetrics,
    FullPipelineHoldoutResult,
    FullPipelineSearchReport,
    FullPipelineSearchRequest,
    FullPipelineSnapshotEvidence,
    HoldoutRegimeWindowResult,
    HoldoutWindowRegistration,
    IntradayExecutionEvidence,
    IntradayPreflightReport,
    MultiSessionSearchReport,
    MultiWindowHoldoutReport,
    SessionModeDiagnostics,
    StressTestResult,
)
from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
from src.repositories.quote import QuoteRepository
from src.services.execution.intraday_replay import IntradayReplayConfig, IntradayReplayEngine
from src.services.prediction.base_model_factors import (
    BaseModelFactorService,
    BaseModelSelector,
    SelectedBaseModels,
)
from src.services.research.full_pipeline_evaluator import (
    FoldPredictionCacheEntry,
    FullPipelineEvaluator,
    StrictSnapshotBundle,
)

logger = LogManager.get_logger(__name__)


@dataclass
class _PreparedIntradayInputs:
    """预检与日内搜索共用的冻结输入、切分边界、底座选择与 V1 报价校验结果。"""

    snapshot: StrictSnapshotBundle
    day_groups: list[tuple[str, int, int]]
    excluded_trading_days: dict[str, int]
    fold_ranges: list[tuple[int, int, int, int]]
    holdout_split: tuple[int, int, int, str, str]
    earliest_cutoff: datetime | None
    warmup_bar_count: int
    estimated_anchor_count: int
    frozen_models: SelectedBaseModels | None
    frozen_evidence: FrozenBaseModelEvidence | None
    v1_quotes: list[QuoteRaw] | None
    quote_hash: str | None
    quote_coverage_gaps: list[str]
    previous_baseline_run_id: str | None
    input_fingerprint: str
    request_fingerprint: str
    reused_report: FullPipelineSearchReport | None = None
    precheck_errors: list[str] = field(default_factory=list)
    evaluation_status: Literal["planned", "reusable_consumed", "blocked"] = "blocked"
    matched_run_id: str | None = None
    snapshot_id: str | None = None
    authorized_mapping_digest: str | None = None


@LogManager.trace_class
class FullPipelineSearchService:
    """针对 E11 融合主流程执行固定切分三折滚动参数搜索与独立留出集单次验收。"""

    _DAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.D1, HoldingPeriod.W1),
        (HoldingPeriod.D1,),
        (HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1),
    )
    _INTRADAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.H4, HoldingPeriod.D1),
        (HoldingPeriod.H4,),
        (HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1),
    )
    _HMM_CANDIDATES: ClassVar[tuple[tuple[bool, int], ...]] = (
        (True, 3),
        (False, 3),
        (True, 2),
        (True, 4),
    )
    _LGB_CANDIDATES: ClassVar[tuple[tuple[int, float], ...]] = (
        (80, 0.03),
        (40, 0.03),
        (120, 0.03),
        (80, 0.06),
    )
    _LAMBDA_DOWNSIDE_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.1, 0.25, 0.5, 1.0)
    _LAMBDA_UNCERTAINTY_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.1, 0.25, 0.5)
    _ENTRY_THRESHOLD_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.0005, 0.001)
    _EXIT_THRESHOLD_VALUES: ClassVar[tuple[float, ...]] = (-0.001, -0.0025, -0.004, -0.006, -0.008)
    _COST_DEADBAND_MULTIPLIER_VALUES: ClassVar[tuple[float, ...]] = (0.0, 1.0, 1.25, 1.5)
    _HMM_SWITCH_VALUES: ClassVar[tuple[float, ...]] = (0.35, 0.50)
    _HMM_PENALTY_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.0005, 0.001, 0.002)
    _VOL_ADAPTIVE_SCALE_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.5, 1.0, 1.5)
    _REGIME_DRAWDOWN_GATE_VALUES: ClassVar[tuple[float, ...]] = (0.0, 0.03, 0.04, 0.05)
    _TREND_MA_GATE_DAYS_VALUES: ClassVar[tuple[int, ...]] = (0, 15, 25, 40)
    _TRAILING_STOP_VOL_MULT_VALUES: ClassVar[tuple[float, ...]] = (0.0, 2.5, 4.0)
    _TAKE_PROFIT_VOL_MULT_VALUES: ClassVar[tuple[float, ...]] = (0.0, 4.0, 6.0)
    _DAILY_ATR_TRAILING_STOP_VALUES: ClassVar[tuple[float, ...]] = (0.0, 1.5, 2.5, 3.5)
    _DAILY_ATR_TAKE_PROFIT_VALUES: ClassVar[tuple[float, ...]] = (0.0, 3.0, 5.0)
    _COOLDOWN_VALUES: ClassVar[tuple[float, ...]] = (0.0, 86400.0, 259200.0)
    _POSITION_VALUES: ClassVar[tuple[float, ...]] = (0.25, 0.40, 0.50)
    _EXPOSURE_VALUES: ClassVar[tuple[float, ...]] = (0.45, 0.60)
    _FOLD_SPLIT_RATIOS: ClassVar[tuple[tuple[float, float], ...]] = (
        (0.40, 0.50),
        (0.50, 0.60),
        (0.60, 0.70),
    )
    _MIN_FIT_BARS: ClassVar[int] = 30
    _MIN_HOLDOUT_TRADES: ClassVar[int] = 3
    _INTRADAY_ENTRY_THRESHOLDS: ClassVar[tuple[float, ...]] = (0.0, 0.0004, 0.0008, 0.0012)
    _INTRADAY_EXIT_THRESHOLDS: ClassVar[tuple[float, ...]] = (-0.001, -0.002, -0.0035)
    _INTRADAY_MAX_HOLD_MINUTES: ClassVar[tuple[int | None, ...]] = (120, 240, None)
    _INTRADAY_COOLDOWN_SECONDS: ClassVar[tuple[float, ...]] = (0.0, 900.0, 1800.0)
    _INTRADAY_LOOKBACK_CANDIDATES: ClassVar[tuple[tuple[int | None, int | None, int | None], ...]] = (
        (None, None, None),
        (1000, None, None),
        (1000, 120, 64),
        (600, 64, 48),
        (1500, 180, 96),
    )
    _DAY_LOOKBACK_CANDIDATES: ClassVar[tuple[tuple[int, int], ...]] = (
        (180, 90),
        (120, 60),
    )
    _H1_LOOKBACK_CANDIDATES: ClassVar[tuple[tuple[int, int], ...]] = (
        (3000, 1000),
        (2000, 600),
    )
    _SUBHOUR_LOOKBACK_CANDIDATES: ClassVar[tuple[tuple[int, int], ...]] = (
        (12000, 4000),
        (8000, 2500),
    )
    _RANK_MDD_PENALTY_WEIGHT: ClassVar[float] = 2.5
    _RANK_RETURN_MDD_PENALTY_WEIGHT: ClassVar[float] = 0.8
    _MAX_QUALIFIED_WORST_FOLD_MDD_PCT: ClassVar[float] = 10.0

    def __init__(
        self,
        *,
        evaluator: FullPipelineEvaluator,
        quote_repo: QuoteRepository | None = None,
        search_repo: FusionPipelineSearchRepository | None = None,
    ) -> None:
        self._evaluator = evaluator
        self._quote_repo = quote_repo
        self._search_repo = search_repo

    @classmethod
    def _horizon_candidates_for_interval(
        cls,
        interval: str,
        candidate_horizons: Sequence[HoldingPeriod] | None = None,
    ) -> tuple[tuple[HoldingPeriod, ...], ...]:
        """返回与 K 线周期及候选持有期池匹配的持有期候选集合。"""
        return FullPipelineEvaluator.build_horizon_candidates(interval, candidate_horizons)

    @classmethod
    def _build_baseline_params(
        cls,
        request: FullPipelineSearchRequest,
        *,
        kline_product: str,
        as_of_utc: datetime,
        frozen_models: SelectedBaseModels | None = None,
    ) -> FullPipelineExperimentRequest:
        """构造用于对照与搜索起点的内置默认参数配置。"""
        default_horizons = list(
            cls._horizon_candidates_for_interval(request.kline_interval, request.candidate_horizons)[0]
        )
        enable_bases = bool(request.enable_base_models) and request.base_factor_group != "tabular_only"
        effective_base_group: BaseFactorGroup = request.base_factor_group if enable_bases else "tabular_only"
        base_kwargs: dict[str, Any] = {
            "evaluation_mode": "research",
            "instrument_id": request.instrument_id,
            "kline_product": kline_product,
            "kline_interval": request.kline_interval,
            "kline_source": request.kline_source,
            "as_of": as_of_utc,
            "horizons": default_horizons,
            "spread_pct": request.spread_pct,
            "enable_hmm": True,
            "hmm_n_states": 3,
            "enable_base_models": enable_bases,
            "base_factor_group": effective_base_group,
            "frozen_timesfm_model_id": frozen_models.timesfm.model_id if (enable_bases and frozen_models) else None,
            "frozen_kronos_model_id": frozen_models.kronos.model_id if (enable_bases and frozen_models) else None,
            "base_factor_stride": request.base_factor_stride,
            "kronos_sample_count": request.kronos_sample_count,
            "group_dropout_rate": request.group_dropout_rate,
            "num_boost_round": 80,
            "learning_rate": 0.03,
            "lambda_downside": 0.0,
            "lambda_uncertainty": 0.0,
            "entry_threshold": 0.0,
            "exit_threshold": -0.004,
            "hmm_switch_prob_threshold": 0.35,
            "hmm_entry_penalty": 0.0,
            "regime_drawdown_gate_pct": 0.0 if request.intraday_mode else 0.03,
            "regime_drawdown_force_exit": not request.intraday_mode,
            "regime_drawdown_reentry_ratio": 0.33,
            "allow_horizon_rollover": not request.intraday_mode,
            "trailing_stop_vol_scale": request.trailing_stop_vol_scale,
            "max_gold_exposure_pct": 0.60,
            "proposed_position_pct": 0.50,
            "other_instruments_exposure_cny": request.other_instruments_exposure_cny,
            "cooldown_seconds": 86400.0,
            "session_mode": request.session_mode,
            "session_ablation": request.session_ablation,
            "include_basis_factors": request.include_basis_factors,
            "include_cross_market_factors": request.include_cross_market_factors,
            "auto_promote": False,
        }
        mode_overrides = FullPipelineEvaluator.default_params_for_session_mode(
            request.session_mode,
            intraday_mode=request.intraday_mode,
        )
        if mode_overrides:
            # 尊重调用方显式指定的 candidate_horizons 与 session_ablation；日线沿用日线默认持有期
            allowed_h = set(request.candidate_horizons) if request.candidate_horizons else None
            mode_h = mode_overrides.get("horizons")
            if request.kline_interval == "day" or (
                allowed_h is not None and mode_h and not all(h in allowed_h for h in mode_h)
            ):
                mode_overrides.pop("horizons", None)
            if request.session_ablation is not None:
                mode_overrides.pop("session_ablation", None)
            base_kwargs.update(mode_overrides)
        return FullPipelineExperimentRequest(**base_kwargs)

    @classmethod
    def _swing_lookback_candidates_for_interval(cls, interval: str) -> tuple[tuple[int, int], ...]:
        """按 K 线周期返回波段训练滚动窗口与样本半衰期候选。"""
        if interval == "day":
            return cls._DAY_LOOKBACK_CANDIDATES
        if interval in {"m60", "h1"}:
            return cls._H1_LOOKBACK_CANDIDATES
        return cls._SUBHOUR_LOOKBACK_CANDIDATES

    @staticmethod
    def _param_fingerprint(params: FullPipelineExperimentRequest) -> tuple[Any, ...]:
        """生成用于候选去重的规范化参数指纹。"""
        return (
            tuple(h.value for h in params.horizons),
            params.enable_hmm,
            params.hmm_n_states if params.enable_hmm else 0,
            params.num_boost_round,
            params.training_lookback_bars,
            params.calibration_recent_samples,
            params.training_half_life_samples,
            round(params.learning_rate, 6),
            round(params.lambda_downside, 6),
            round(params.lambda_uncertainty, 6),
            round(params.entry_threshold, 6),
            round(params.exit_threshold, 6),
            round(params.cost_deadband_multiplier, 6),
            round(params.hmm_switch_prob_threshold, 6) if params.enable_hmm else 0.0,
            round(params.hmm_entry_penalty, 6) if params.enable_hmm else 0.0,
            round(params.vol_adaptive_threshold_scale, 6),
            round(params.regime_drawdown_gate_pct, 6),
            params.regime_drawdown_force_exit,
            round(params.regime_drawdown_reentry_ratio, 4) if params.regime_drawdown_force_exit else 0.0,
            params.trend_ma_gate_days,
            params.include_macro_cross_factors,
            params.include_cross_market_factors,
            round(params.trailing_stop_vol_mult, 6),
            round(params.take_profit_vol_mult, 6),
            (
                params.trailing_stop_vol_scale
                if (params.trailing_stop_vol_mult > 0.0 or params.take_profit_vol_mult > 0.0)
                else "bar"
            ),
            round(params.cooldown_seconds, 2),
            params.max_holding_days,
            params.allow_horizon_rollover,
            params.max_holding_minutes,
            round(params.proposed_position_pct, 6),
            round(params.max_gold_exposure_pct, 6),
            params.enable_base_models,
            params.base_factor_group if params.enable_base_models else "tabular_only",
            params.base_factor_stride if params.enable_base_models else 0,
            params.kronos_sample_count if params.enable_base_models else 0,
            params.session_mode.value if params.session_mode is not None else None,
            params.session_ablation.value if params.session_ablation is not None else None,
            (
                params.include_basis_factors
                if (params.session_mode is not None or params.session_ablation is not None)
                else False
            ),
        )

    @classmethod
    def _build_intraday_baseline_params(
        cls,
        request: FullPipelineSearchRequest,
        *,
        kline_product: str,
        as_of_utc: datetime,
        frozen_models: SelectedBaseModels | None = None,
    ) -> FullPipelineExperimentRequest:
        """构造日内同日平仓研究基线参数（纯表格基线默认关闭底座，仅使用 H1/H4）。"""
        return FullPipelineExperimentRequest(
            evaluation_mode="research",
            instrument_id=request.instrument_id,
            kline_product=kline_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            horizons=[HoldingPeriod.H1, HoldingPeriod.H4],
            spread_pct=request.spread_pct,
            enable_hmm=True,
            hmm_n_states=3,
            enable_base_models=False,
            base_factor_group="tabular_only",
            frozen_timesfm_model_id=frozen_models.timesfm.model_id if frozen_models else None,
            frozen_kronos_model_id=frozen_models.kronos.model_id if frozen_models else None,
            kronos_sample_count=request.kronos_sample_count,
            base_factor_stride=request.base_factor_stride,
            group_dropout_rate=request.group_dropout_rate,
            num_boost_round=80,
            learning_rate=0.03,
            lambda_downside=0.5,
            lambda_uncertainty=0.5,
            entry_threshold=0.0,
            exit_threshold=-0.0025,
            hmm_switch_prob_threshold=0.35,
            hmm_entry_penalty=0.002,
            max_gold_exposure_pct=0.60,
            proposed_position_pct=0.50,
            other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            cooldown_seconds=900.0,
            max_holding_minutes=240,
            intraday_mode=True,
            session_mode=request.session_mode,
            session_ablation=request.session_ablation,
            include_basis_factors=request.include_basis_factors,
            include_cross_market_factors=request.include_cross_market_factors,
            execution_mode=request.execution_mode,
            execution_delay_seconds=request.execution_delay_seconds,
            no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
            force_exit_before_close_minutes=request.force_exit_before_close_minutes,
            quote_product_code=request.quote_product_code,
            quote_source_id=request.quote_source_id,
            max_quote_age_seconds=request.max_quote_age_seconds,
            is_programmatic_execution=request.is_programmatic_execution,
            auto_promote=False,
        )

    @staticmethod
    def _intraday_rank_key(candidate: FullPipelineCandidateResult) -> tuple[float, float, float, int]:
        """日内候选确定性排序键：净收益中位数降序、最差折回撤升序、换手率中位数升序、生成顺序升序。"""
        median_ret = candidate.median_e11_return_pct if candidate.median_e11_return_pct is not None else -1e18
        worst_mdd = candidate.worst_fold_max_drawdown_pct if candidate.worst_fold_max_drawdown_pct is not None else 1e18
        median_turn = candidate.median_turnover_ratio if candidate.median_turnover_ratio is not None else 1e18
        return (-median_ret, worst_mdd, median_turn, candidate.generation_order)

    @classmethod
    def _pick_best_intraday_qualified(
        cls,
        candidates: Sequence[FullPipelineCandidateResult],
    ) -> FullPipelineCandidateResult | None:
        """从所有日内合格候选中返回排名第一的候选。"""
        qualified = [c for c in candidates if c.qualified]
        if not qualified:
            return None
        return min(qualified, key=cls._intraday_rank_key)

    @staticmethod
    def _build_fingerprint_base_payload(
        *,
        request: FullPipelineSearchRequest,
        kline_product: str,
        as_of_utc: datetime,
        data_hash: str,
        product_config_version: str,
        calendar_version: str,
        execution_time_policy: str,
        buy_fee_rate: float,
        sell_fee_rate: float,
        quote_hash: str | None,
        frozen_evidence: FrozenBaseModelEvidence | None = None,
        snapshot_id: str | None = None,
        authorized_mapping_digest: str | None = None,
    ) -> dict[str, Any]:
        """构造不含顺延留出边界的完整冻结输入与规则口径指纹载荷。"""
        return {
            "schema_version": FullPipelineSearchReport.SCHEMA_VERSION,
            "ablation_scheme_version": "paired_4arm_v1" if request.enable_base_models else "tabular_only_v1",
            "instrument_id": request.instrument_id,
            "kline_product": kline_product,
            "kline_interval": request.kline_interval,
            "kline_source": request.kline_source,
            "as_of": as_of_utc.isoformat(),
            "data_hash": data_hash,
            "execution_mode": request.execution_mode,
            "session_mode": request.session_mode.value if request.session_mode is not None else None,
            "session_ablation": request.session_ablation.value if request.session_ablation is not None else None,
            "include_basis_factors": bool(request.include_basis_factors),
            "include_cross_market_factors": bool(request.include_cross_market_factors),
            "execution_time_policy": execution_time_policy,
            "enable_base_models": bool(request.enable_base_models),
            "require_interval_training_evidence": bool(request.require_interval_training_evidence),
            "base_factor_stride": request.base_factor_stride if request.enable_base_models else 0,
            "kronos_sample_count": request.kronos_sample_count if request.enable_base_models else 0,
            "min_base_factor_coverage": round(request.min_base_factor_coverage, 4)
            if request.enable_base_models
            else 0.0,
            "timesfm_model_id": frozen_evidence.timesfm_model_id if frozen_evidence else None,
            "timesfm_checksum_sha256": frozen_evidence.timesfm_checksum_sha256 if frozen_evidence else None,
            "timesfm_backbone_digest": frozen_evidence.timesfm_backbone_digest if frozen_evidence else None,
            "kronos_model_id": frozen_evidence.kronos_model_id if frozen_evidence else None,
            "kronos_checksum_sha256": frozen_evidence.kronos_checksum_sha256 if frozen_evidence else None,
            "kronos_source_digest": frozen_evidence.kronos_source_digest if frozen_evidence else None,
            "kronos_tokenizer_digest": frozen_evidence.kronos_tokenizer_digest if frozen_evidence else None,
            "forecast_steps": frozen_evidence.forecast_steps if frozen_evidence else None,
            "timesfm_context_length": frozen_evidence.timesfm_context_length if frozen_evidence else None,
            "kronos_context_length": frozen_evidence.kronos_context_length if frozen_evidence else None,
            "quote_product_code": request.quote_product_code,
            "quote_source_id": request.quote_source_id,
            "quote_hash": quote_hash,
            "snapshot_id": snapshot_id,
            "authorized_mapping_digest": authorized_mapping_digest,
            "max_quote_age_seconds": round(request.max_quote_age_seconds, 4),
            "is_programmatic_execution": bool(request.is_programmatic_execution),
            "product_config_version": product_config_version,
            "calendar_version": calendar_version,
            "buy_fee_rate": round(buy_fee_rate, 8),
            "sell_fee_rate": round(sell_fee_rate, 8),
            "spread_pct": round(request.spread_pct, 8),
            "group_dropout_rate": round(request.group_dropout_rate, 8),
            "other_instruments_exposure_cny": round(request.other_instruments_exposure_cny, 4),
            "execution_delay_seconds": round(request.execution_delay_seconds, 4),
            "no_new_entry_before_close_minutes": request.no_new_entry_before_close_minutes,
            "force_exit_before_close_minutes": request.force_exit_before_close_minutes,
            "min_trading_days": request.min_trading_days,
            "min_fold_trades": request.min_fold_trades,
            "min_fold_trade_days": request.min_fold_trade_days,
            "min_holdout_trades": request.min_holdout_trades,
            "min_holdout_trade_days": request.min_holdout_trade_days,
            "min_new_trading_days_for_reeval": request.min_new_trading_days_for_reeval,
            "seed": request.seed,
            "max_candidates": request.max_candidates,
            "v0_stress_spread_multiplier": round(request.v0_stress_spread_multiplier, 4),
            "v1_stress_extra_slippage_bps": round(request.v1_stress_extra_slippage_bps, 4),
            "stress_extra_delay_bars": request.stress_extra_delay_bars,
            "max_drawdown_budget_pct": round(request.max_drawdown_budget_pct, 4),
        }

    @classmethod
    def _compute_input_fingerprint(
        cls,
        *,
        request: FullPipelineSearchRequest,
        kline_product: str,
        as_of_utc: datetime,
        data_hash: str,
        product_config_version: str,
        calendar_version: str,
        execution_time_policy: str,
        buy_fee_rate: float,
        sell_fee_rate: float,
        quote_hash: str | None,
        frozen_evidence: FrozenBaseModelEvidence | None = None,
        snapshot_id: str | None = None,
        authorized_mapping_digest: str | None = None,
    ) -> str:
        """计算不含顺延留出边界的稳定输入身份指纹（使因重叠而顺延的重复运行也能原样复用）。"""
        payload = cls._build_fingerprint_base_payload(
            request=request,
            kline_product=kline_product,
            as_of_utc=as_of_utc,
            data_hash=data_hash,
            product_config_version=product_config_version,
            calendar_version=calendar_version,
            execution_time_policy=execution_time_policy,
            buy_fee_rate=buy_fee_rate,
            sell_fee_rate=sell_fee_rate,
            quote_hash=quote_hash,
            frozen_evidence=frozen_evidence,
            snapshot_id=snapshot_id,
            authorized_mapping_digest=authorized_mapping_digest,
        )
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    @classmethod
    def _compute_request_fingerprint(
        cls,
        *,
        request: FullPipelineSearchRequest,
        kline_product: str,
        as_of_utc: datetime,
        data_hash: str,
        product_config_version: str,
        calendar_version: str,
        execution_time_policy: str = "bar_open_time_v2",
        buy_fee_rate: float,
        sell_fee_rate: float,
        quote_hash: str | None,
        holdout_start_date: str,
        holdout_end_date: str,
        fold_ranges: Sequence[tuple[int, int, int, int]] = (),
        frozen_evidence: FrozenBaseModelEvidence | None = None,
        snapshot_id: str | None = None,
        authorized_mapping_digest: str | None = None,
    ) -> str:
        """计算覆盖快照、报价、冻结底座、折边界、留出边界、成本口径与规则版本的完整报告指纹。"""
        payload = cls._build_fingerprint_base_payload(
            request=request,
            kline_product=kline_product,
            as_of_utc=as_of_utc,
            data_hash=data_hash,
            product_config_version=product_config_version,
            calendar_version=calendar_version,
            execution_time_policy=execution_time_policy,
            buy_fee_rate=buy_fee_rate,
            sell_fee_rate=sell_fee_rate,
            quote_hash=quote_hash,
            frozen_evidence=frozen_evidence,
            snapshot_id=snapshot_id,
            authorized_mapping_digest=authorized_mapping_digest,
        )
        payload["holdout_start_date"] = holdout_start_date
        payload["holdout_end_date"] = holdout_end_date
        payload["fold_ranges"] = [[fe, ts, te, vd] for fe, ts, te, vd in fold_ranges]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _prepare_intraday_frozen_inputs(
        self,
        request: FullPipelineSearchRequest,
        *,
        resolved_product: str,
        as_of_utc: datetime,
        read_only: bool,
    ) -> _PreparedIntradayInputs:
        """预检与日内搜索共用的冻结输入准备：快照、合格交易日、历史登记切分、最早锚点、底座选型与 V1 报价核验。"""
        snapshot = self._evaluator.load_strict_snapshot(
            instrument_id=request.instrument_id,
            kline_product=resolved_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            spread_pct=request.spread_pct,
            other_instruments_exposure_cny=request.other_instruments_exposure_cny,
        )
        bars = snapshot.bars
        precheck_errors: list[str] = []

        if not self._evaluator.has_persisted_product_config(request.instrument_id):
            precheck_errors.append(
                f"冻结产品规则缺失：SQLite instruments 表中未持久化标的 {request.instrument_id} "
                "的费率与交易日历配置，禁止以内置默认值通过严格日内预检"
            )

        snapshot_id: str | None = None
        authorized_mapping_digest: str | None = None
        try:
            snapshot_id, authorized_mapping_digest = self._evaluator.load_and_verify_authorized_snapshot(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                execution_mode=request.execution_mode,
                quote_product_code=request.quote_product_code,
                quote_source_id=request.quote_source_id,
            )
        except ValueError as exc:
            precheck_errors.append(str(exc))

        day_groups, excluded_days = FullPipelineEvaluator.analyze_qualified_trading_days(
            bars,
            session_config=snapshot.session_config,
            as_of=as_of_utc,
        )
        total_days = len(day_groups)
        if total_days < request.min_trading_days:
            precheck_errors.append(
                f"完整交易日不足：当前仅 {total_days} 个合格交易日，低于最低门槛 {request.min_trading_days} 日"
            )

        # 读取历史登记元数据（只读预检严禁打开历史留出报告文件或读取留出绩效）
        previous_baseline_run_id: str | None = None
        prior_regs = (
            self._search_repo.list_holdout_registrations(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                execution_mode=None,
            )
            if self._search_repo is not None
            else []
        )
        if read_only:
            for rec in reversed(prior_regs):
                if (
                    rec.execution_mode == "bank_quote_v1"
                    and rec.status == "recommended"
                    and rec.reservation_state == "completed"
                ):
                    previous_baseline_run_id = rec.run_id
                    break
        elif self._search_repo is not None:
            prev_v1 = self._search_repo.latest_v1_baseline(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
            )
            if prev_v1 is not None:
                previous_baseline_run_id = prev_v1.run_id

        # 默认三折与留出边界
        default_folds, default_holdout, _ = FullPipelineEvaluator.compute_intraday_splits(
            bars=bars,
            session_config=snapshot.session_config,
            kline_interval=request.kline_interval,
            horizons=request.candidate_horizons,
            execution_delay_seconds=request.execution_delay_seconds,
            no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
            as_of=as_of_utc,
        )
        fold_ranges = default_folds
        h_fit_end, h_test_start, h_test_end, h_start_date, h_end_date = default_holdout

        # 基线候选含 training_lookback_bars=None，故最早可回溯至 fit_start=0 -> idx=10
        earliest_train_start_idx = 10
        max_end_idx = h_test_end if h_test_end > 0 else len(bars)

        # V1 银行双边报价查询与授权映射检查（只读预检不触发 JSONL 同步写入）
        v1_quotes: list[QuoteRaw] | None = None
        quote_hash: str | None = None
        quote_coverage_gaps: list[str] = []
        if request.execution_mode == "bank_quote_v1":
            if snapshot.proxy_degraded_reason is not None:
                precheck_errors.append(f"V1 银行报价复验被拒：{snapshot.proxy_degraded_reason}")
            if not request.quote_product_code or not request.quote_source_id:
                precheck_errors.append("V1 银行报价模式必须显式指定 quote_product_code 与 quote_source_id")
            elif self._quote_repo is None:
                precheck_errors.append("V1 银行报价模式缺少 QuoteRepository 注入")
            elif bars:
                raw_quotes = self._quote_repo.query_frozen_pit_series(
                    start_time=FullPipelineEvaluator.bar_time_utc(bars[0]),
                    end_time=as_of_utc,
                    as_of=as_of_utc,
                    product_code=request.quote_product_code,
                    valid_only=True,
                    exclude_synthetic=True,
                )
                v1_quotes = IntradayReplayEngine.filter_v1_quotes(
                    raw_quotes,
                    product_code=request.quote_product_code,
                    source_id=request.quote_source_id,
                    as_of=as_of_utc,
                )
                if not v1_quotes:
                    gap_msg = (
                        f"V1 银行双边报价不足：未检索到 {request.quote_product_code}/{request.quote_source_id} "
                        "的真实非合成可交易双边报价（严禁用合成报价替代 V1）"
                    )
                    quote_coverage_gaps.append(gap_msg)
                    precheck_errors.append(gap_msg)
                else:
                    quote_hash = IntradayReplayEngine.compute_quotes_hash(v1_quotes)

        # 若启用通用底座，按最终切分、步长与候选上下文推导实际最早锚点并冻结单一合规版本对（不加载权重）
        frozen_models: SelectedBaseModels | None = None
        frozen_evidence: FrozenBaseModelEvidence | None = None
        earliest_cutoff = FullPipelineEvaluator.earliest_factor_anchor_cutoff(
            bars,
            stride=request.base_factor_stride,
            earliest_train_start_idx=earliest_train_start_idx,
            min_context=1,
            end_idx=max_end_idx,
        )
        warmup_bar_count = 0
        estimated_anchor_count = (
            len(
                {
                    (idx // max(1, request.base_factor_stride)) * max(1, request.base_factor_stride)
                    for idx in range(earliest_train_start_idx, max_end_idx)
                }
            )
            if max_end_idx > earliest_train_start_idx
            else 0
        )
        if request.enable_base_models and bars:
            if earliest_cutoff is None:
                precheck_errors.append("快照为空，无法确定底座最早因子锚点截止时间")
            else:
                base_anchor_cutoff = earliest_cutoff

                def _cutoff_for_ctx(ctx_len: int) -> datetime:
                    dt = FullPipelineEvaluator.earliest_factor_anchor_cutoff(
                        bars,
                        stride=request.base_factor_stride,
                        earliest_train_start_idx=earliest_train_start_idx,
                        min_context=ctx_len,
                        end_idx=max_end_idx,
                    )
                    return dt if dt is not None else base_anchor_cutoff

                try:
                    frozen_models = self._evaluator.select_frozen_base_models(
                        cutoff=earliest_cutoff,
                        kline_interval=request.kline_interval,
                        require_interval_evidence=request.require_interval_training_evidence,
                        cutoff_for_context=_cutoff_for_ctx,
                    )
                    spec = BaseModelSelector.build_spec(
                        frozen_models,
                        kronos_sample_count=request.kronos_sample_count,
                        stride=request.base_factor_stride,
                        seed=request.seed,
                    )
                    earliest_cutoff = _cutoff_for_ctx(spec.min_context)
                    warmup_bar_count = BaseModelFactorService.count_warmup_bars(
                        max_end_idx, earliest_train_start_idx, max_end_idx, spec
                    )
                    estimated_anchor_count = BaseModelFactorService.count_valid_anchors(
                        max_end_idx, earliest_train_start_idx, max_end_idx, spec
                    )
                    frozen_evidence = BaseModelSelector.build_frozen_evidence(
                        frozen_models,
                        spec,
                        earliest_required_cutoff=earliest_cutoff,
                        require_interval_training_evidence=request.require_interval_training_evidence,
                    )
                except BaseModelUnavailableError as exc:
                    precheck_errors.append(f"日内通用底座不可用（最早锚点截止 {earliest_cutoff.isoformat()}）：{exc}")

        input_fp = self._compute_input_fingerprint(
            request=request,
            kline_product=resolved_product,
            as_of_utc=as_of_utc,
            data_hash=snapshot.evidence.data_hash,
            product_config_version=snapshot.evidence.product_config_version,
            calendar_version=snapshot.calendar_version,
            execution_time_policy=snapshot.evidence.execution_time_policy,
            buy_fee_rate=snapshot.fee_rule.buy_fee_rate,
            sell_fee_rate=snapshot.fee_rule.sell_fee_rate,
            quote_hash=quote_hash,
            frozen_evidence=frozen_evidence,
            snapshot_id=snapshot_id,
            authorized_mapping_digest=authorized_mapping_digest,
        )

        # 幂等复评检查与历史留出区间非重叠顺延（预检仅查登记元数据，正式搜索先尝试跨目录恢复/复用）
        reused_report: FullPipelineSearchReport | None = None
        matched_run_id: str | None = None
        matched_reusable = False
        if prior_regs and not precheck_errors:
            latest_reg = prior_regs[-1]
            default_fp = self._compute_request_fingerprint(
                request=request,
                kline_product=resolved_product,
                as_of_utc=as_of_utc,
                data_hash=snapshot.evidence.data_hash,
                product_config_version=snapshot.evidence.product_config_version,
                calendar_version=snapshot.calendar_version,
                execution_time_policy=snapshot.evidence.execution_time_policy,
                buy_fee_rate=snapshot.fee_rule.buy_fee_rate,
                sell_fee_rate=snapshot.fee_rule.sell_fee_rate,
                quote_hash=quote_hash,
                holdout_start_date=h_start_date,
                holdout_end_date=h_end_date,
                fold_ranges=fold_ranges,
                frozen_evidence=frozen_evidence,
                snapshot_id=snapshot_id,
                authorized_mapping_digest=authorized_mapping_digest,
            )
            if self._search_repo is not None:
                if read_only:
                    matched_reg = self._search_repo.find_registration_by_fingerprint(
                        default_fp,
                        input_fingerprint=input_fp,
                    )
                    if matched_reg is not None:
                        matched_run_id = matched_reg.run_id
                        if matched_reg.reservation_state == "completed":
                            matched_reusable = True
                        else:
                            precheck_errors.append(
                                f"留出窗口已被未完成运行 {matched_reg.run_id}"
                                f"（状态 {matched_reg.reservation_state}）占用，需核验报告恢复或等待解锁"
                            )
                else:
                    try:
                        reused_report = self._search_repo.try_reuse_or_recover_by_fingerprint(
                            default_fp,
                            input_fingerprint=input_fp,
                        )
                    except ValueError as exc:
                        precheck_errors.append(str(exc))
                    if reused_report is not None:
                        matched_run_id = reused_report.run_id
                        matched_reusable = True
            if (
                not matched_reusable
                and not precheck_errors
                and h_start_date
                and h_start_date <= latest_reg.holdout_end_date
            ):
                new_days_after = sum(1 for d_str, _, _ in day_groups if d_str > latest_reg.holdout_end_date)
                if new_days_after >= request.min_new_trading_days_for_reeval:
                    fold_ranges, (h_fit_end, h_test_start, h_test_end, h_start_date, h_end_date), _ = (
                        FullPipelineEvaluator.compute_intraday_splits(
                            bars=bars,
                            session_config=snapshot.session_config,
                            kline_interval=request.kline_interval,
                            horizons=request.candidate_horizons,
                            execution_delay_seconds=request.execution_delay_seconds,
                            no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
                            holdout_start_date_after=latest_reg.holdout_end_date,
                            as_of=as_of_utc,
                        )
                    )
                else:
                    precheck_errors.append(
                        f"留出区间 [{h_start_date}, {h_end_date}] 与历史已登记区间"
                        f"（截至 {latest_reg.holdout_end_date}，模式 {latest_reg.execution_mode}）重叠，"
                        f"且新增未验收交易日仅 {new_days_after} 日"
                        f"（需至少 {request.min_new_trading_days_for_reeval} 日），"
                        "变更模型、参数、费率或执行模式均禁止复用已消耗留出区间"
                    )

        request_fp = self._compute_request_fingerprint(
            request=request,
            kline_product=resolved_product,
            as_of_utc=as_of_utc,
            data_hash=snapshot.evidence.data_hash,
            product_config_version=snapshot.evidence.product_config_version,
            calendar_version=snapshot.calendar_version,
            execution_time_policy=snapshot.evidence.execution_time_policy,
            buy_fee_rate=snapshot.fee_rule.buy_fee_rate,
            sell_fee_rate=snapshot.fee_rule.sell_fee_rate,
            quote_hash=quote_hash,
            holdout_start_date=h_start_date,
            holdout_end_date=h_end_date,
            fold_ranges=fold_ranges,
            frozen_evidence=frozen_evidence,
        )
        if not matched_reusable and self._search_repo is not None and not precheck_errors:
            if read_only:
                matched_reg = self._search_repo.find_registration_by_fingerprint(
                    request_fp,
                    input_fingerprint=input_fp,
                )
                if matched_reg is not None:
                    matched_run_id = matched_reg.run_id
                    if matched_reg.reservation_state == "completed":
                        matched_reusable = True
                    else:
                        precheck_errors.append(
                            f"留出窗口已被未完成运行 {matched_reg.run_id}"
                            f"（状态 {matched_reg.reservation_state}）占用，需核验报告恢复或等待解锁"
                        )
            else:
                try:
                    reused_report = self._search_repo.try_reuse_or_recover_by_fingerprint(
                        request_fp,
                        input_fingerprint=input_fp,
                    )
                except ValueError as exc:
                    precheck_errors.append(str(exc))
                if reused_report is not None:
                    matched_run_id = reused_report.run_id
                    matched_reusable = True

        for idx, (fit_end, test_start, test_end, val_days) in enumerate(fold_ranges):
            if fit_end < self._MIN_FIT_BARS or test_start >= test_end - 1 or val_days < request.min_fold_trade_days:
                precheck_errors.append(
                    f"第 {idx + 1} 折日内切分不足（fit_end={fit_end}, test_start={test_start}, "
                    f"test_end={test_end}, val_days={val_days}）"
                )
        if h_fit_end < self._MIN_FIT_BARS or h_test_start >= h_test_end - 1:
            precheck_errors.append(
                f"留出集切分不足（fit_end={h_fit_end}, test_start={h_test_start}, test_end={h_test_end}）"
            )

        if request.execution_mode == "bank_quote_v1" and v1_quotes and not precheck_errors:
            windows_to_check = [(f"第 {i + 1} 折", ts, te) for i, (_, ts, te, _) in enumerate(fold_ranges)] + [
                ("留出集", h_test_start, h_test_end)
            ]
            quote_coverage_gaps = self.validate_v1_quote_window_coverage(
                bars=bars,
                v1_quotes=v1_quotes,
                windows=windows_to_check,
                session_config=snapshot.session_config,
                no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
                force_exit_before_close_minutes=request.force_exit_before_close_minutes,
                max_quote_age_seconds=request.max_quote_age_seconds,
                execution_delay_seconds=request.execution_delay_seconds,
                is_programmatic=request.is_programmatic_execution,
            )
            precheck_errors.extend(quote_coverage_gaps)

        evaluation_status: Literal["planned", "reusable_consumed", "blocked"] = (
            "blocked" if precheck_errors else ("reusable_consumed" if matched_reusable else "planned")
        )
        return _PreparedIntradayInputs(
            snapshot=snapshot,
            day_groups=day_groups,
            excluded_trading_days=excluded_days,
            fold_ranges=fold_ranges,
            holdout_split=(h_fit_end, h_test_start, h_test_end, h_start_date, h_end_date),
            earliest_cutoff=earliest_cutoff,
            warmup_bar_count=warmup_bar_count,
            estimated_anchor_count=estimated_anchor_count,
            frozen_models=frozen_models,
            frozen_evidence=frozen_evidence,
            v1_quotes=v1_quotes,
            quote_hash=quote_hash,
            quote_coverage_gaps=quote_coverage_gaps,
            previous_baseline_run_id=previous_baseline_run_id,
            input_fingerprint=input_fp,
            request_fingerprint=request_fp,
            reused_report=reused_report,
            precheck_errors=precheck_errors,
            evaluation_status=evaluation_status,
            matched_run_id=matched_run_id,
            snapshot_id=snapshot_id,
            authorized_mapping_digest=authorized_mapping_digest,
        )

    @staticmethod
    def _row_metrics_finite(row: AblationMetricRow) -> bool:
        """检查单条消融指标的全部数值字段是否均为有限浮点数。"""
        values = (
            row.total_net_return_pct,
            row.sharpe_ratio,
            row.max_drawdown_pct,
            row.win_rate,
            row.fee_drag_pct,
        )
        return all(math.isfinite(v) for v in values)

    @classmethod
    def _rank_key(cls, candidate: FullPipelineCandidateResult) -> tuple[float, float, int]:
        """按风险调整后的滚动验证主得分降序、最差折最大回撤升序、生成顺序升序排序。"""
        primary_score = cls.compute_risk_adjusted_rank_score(
            cumulative_realized_net_pnl_cny=candidate.cumulative_realized_net_pnl_cny,
            median_e11_return_pct=candidate.median_e11_return_pct,
            worst_fold_max_drawdown_pct=candidate.worst_fold_max_drawdown_pct,
        )
        worst_mdd = candidate.worst_fold_max_drawdown_pct if candidate.worst_fold_max_drawdown_pct is not None else 1e18
        return (-primary_score, worst_mdd, candidate.generation_order)

    @classmethod
    def _pick_best_qualified(
        cls,
        candidates: Sequence[FullPipelineCandidateResult],
    ) -> FullPipelineCandidateResult | None:
        """从所有合格候选中返回排名第一的候选。"""
        qualified = [c for c in candidates if c.qualified]
        if not qualified:
            return None
        return min(qualified, key=cls._rank_key)

    def _evaluate_candidate_on_folds(
        self,
        *,
        candidate_id: str,
        stage: str,
        generation_order: int,
        params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        fold_ranges: Sequence[tuple[int, int, int]],
        seed: int,
        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry],
        frozen_base_models: SelectedBaseModels | None = None,
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
        fold_base_models: Sequence[SelectedBaseModels | None] | None = None,
        session_calendar: Any | None = None,
        news_engine: Any | None = None,
        daily_loss_trigger_pct: float | None = None,
        weekly_loss_trigger_pct: float | None = None,
    ) -> FullPipelineCandidateResult:
        """在三折固定滚动验证集上评估单个候选并计算汇总准入指标。"""
        fold_results: list[FullPipelineFoldMetrics] = []
        e11_returns: list[float] = []
        e11_pnls: list[float] = []
        e11_mdds: list[float] = []
        trade_counts: list[int] = []
        invalid_reasons: list[str] = []

        for fold_idx, (fit_end, test_start, test_end) in enumerate(fold_ranges):
            fit_end_time = FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1])
            test_start_time = FullPipelineEvaluator.bar_time_utc(bars[test_start])
            test_end_time = FullPipelineEvaluator.bar_time_utc(bars[test_end - 1])
            fold_bars_hash = FullPipelineEvaluator.compute_bars_hash(
                bars[test_start:test_end], include_exec_open_time=False
            )
            extra_kwargs: dict[str, Any] = {}
            resolved_fold_models = (
                fold_base_models[fold_idx]
                if fold_base_models is not None and fold_idx < len(fold_base_models)
                else frozen_base_models
            )
            if resolved_fold_models is not None:
                extra_kwargs["frozen_base_models"] = resolved_fold_models
            if base_factor_cache is not None:
                extra_kwargs["base_factor_cache"] = base_factor_cache
            if session_calendar is not None:
                extra_kwargs["session_calendar"] = session_calendar
            if news_engine is not None:
                extra_kwargs["news_engine"] = news_engine
            if daily_loss_trigger_pct is not None:
                extra_kwargs["daily_loss_trigger_pct"] = daily_loss_trigger_pct
            if weekly_loss_trigger_pct is not None:
                extra_kwargs["weekly_loss_trigger_pct"] = weekly_loss_trigger_pct
            try:
                rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
                    bars,
                    params,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    seed=seed,
                    fee_rule=fee_rule,
                    prediction_cache=prediction_cache,
                    ablation_codes=("E11",),
                    **extra_kwargs,
                )
            except (ValueError, BaseModelUnavailableError) as exc:
                reason = f"第 {fold_idx + 1} 折评估无效：{exc}"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        bars_hash=fold_bars_hash,
                        valid=False,
                        invalid_reason=str(exc),
                    )
                )
                continue

            e11 = next((r for r in rows if r.experiment_code == "E11"), None)
            if e11 is None or not self._row_metrics_finite(e11):
                reason = f"第 {fold_idx + 1} 折 E11 指标缺失或非有限"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        bars_hash=fold_bars_hash,
                        e11=e11,
                        ablations=rows,
                        valid=False,
                        invalid_reason=reason,
                    )
                )
                continue

            e11_returns.append(e11.total_net_return_pct)
            if e11.realized_net_pnl_cny is not None and math.isfinite(e11.realized_net_pnl_cny):
                e11_pnls.append(e11.realized_net_pnl_cny)
            e11_mdds.append(e11.max_drawdown_pct)
            trade_counts.append(e11.trade_count)
            fold_results.append(
                FullPipelineFoldMetrics(
                    fold_index=fold_idx,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    fit_end_time=fit_end_time,
                    test_start_time=test_start_time,
                    test_end_time=test_end_time,
                    bars_hash=fold_bars_hash,
                    realized_net_pnl_cny=e11.realized_net_pnl_cny,
                    turnover_ratio=e11.turnover_ratio,
                    open_positions_at_boundary=e11.open_positions_at_boundary,
                    e11=e11,
                    ablations=rows,
                    valid=True,
                )
            )

        min_trades = min(trade_counts) if trade_counts and len(trade_counts) == len(fold_ranges) else 0
        median_ret = round(float(statistics.median(e11_returns)), 4) if len(e11_returns) == len(fold_ranges) else None
        cumulative_pnl = round(float(sum(e11_pnls)), 2) if len(e11_pnls) == len(fold_ranges) else None
        worst_mdd = round(max(e11_mdds), 4) if len(e11_mdds) == len(fold_ranges) else None

        qualified = False
        disqualification_reason: str | None = None
        if invalid_reasons:
            disqualification_reason = "；".join(invalid_reasons)
        elif min_trades < 1:
            disqualification_reason = "存在验证折往返交易次数不足 1 笔"
        elif worst_mdd is not None and worst_mdd > self._MAX_QUALIFIED_WORST_FOLD_MDD_PCT:
            disqualification_reason = (
                f"最差验证折最大回撤 {worst_mdd:.2f}% 超过准入上限 {self._MAX_QUALIFIED_WORST_FOLD_MDD_PCT:.2f}%"
            )
        else:
            qualified = True

        return FullPipelineCandidateResult(
            candidate_id=candidate_id,
            stage=stage,
            generation_order=generation_order,
            params=params,
            folds=fold_results,
            qualified=qualified,
            disqualification_reason=disqualification_reason,
            cumulative_realized_net_pnl_cny=cumulative_pnl,
            median_e11_return_pct=median_ret,
            worst_fold_max_drawdown_pct=worst_mdd,
            min_fold_trade_count=min_trades,
        )

    def _evaluate_holdout_once(
        self,
        *,
        selected: FullPipelineCandidateResult,
        baseline_params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        fit_end: int,
        test_start: int,
        test_end: int,
        seed: int,
        frozen_base_models: SelectedBaseModels | None = None,
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
        session_calendar: Any | None = None,
        news_engine: Any | None = None,
        daily_loss_trigger_pct: float | None = None,
        weekly_loss_trigger_pct: float | None = None,
        execution_logs: dict[str, list[dict[str, Any]]] | None = None,
    ) -> tuple[FullPipelineHoldoutResult, dict[str, float]]:
        """在独立 30% 留出集上仅执行一次冻结首选与全部预声明对照评估（常态及全部压力档）。"""
        holdout_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        fit_end_time = FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1])
        test_start_time = FullPipelineEvaluator.bar_time_utc(bars[test_start])
        test_end_time = FullPipelineEvaluator.bar_time_utc(bars[test_end - 1])
        extra_kwargs: dict[str, Any] = {}
        if frozen_base_models is not None:
            extra_kwargs["frozen_base_models"] = frozen_base_models
        if base_factor_cache is not None:
            extra_kwargs["base_factor_cache"] = base_factor_cache
        if session_calendar is not None:
            extra_kwargs["session_calendar"] = session_calendar
        if news_engine is not None:
            extra_kwargs["news_engine"] = news_engine
        if daily_loss_trigger_pct is not None:
            extra_kwargs["daily_loss_trigger_pct"] = daily_loss_trigger_pct
        if weekly_loss_trigger_pct is not None:
            extra_kwargs["weekly_loss_trigger_pct"] = weekly_loss_trigger_pct

        cand_extra = dict(extra_kwargs)
        if execution_logs is not None:
            cand_extra["execution_logs"] = execution_logs
        cand_rows, _, coverage = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            selected.params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
            **cand_extra,
        )
        # 基线对照仅回放内置 E11，不重复回放 E00/E01/E06/E09
        base_rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            baseline_params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
            ablation_codes=("E11",),
            **extra_kwargs,
        )
        by_code = {r.experiment_code: r for r in cand_rows}
        e11 = by_code["E11"]
        e00 = by_code["E00"]
        e01 = by_code["E01"]
        baseline_e11 = next(r for r in base_rows if r.experiment_code == "E11")
        cash_baseline = AblationMetricRow(
            experiment_code="CASH",
            name="现金基准",
            backend="cash_benchmark",
            total_net_return_pct=0.0,
            sharpe_ratio=0.0,
            max_drawdown_pct=0.0,
            win_rate=0.0,
            trade_count=0,
            fee_drag_pct=0.0,
            blocked_by_state_or_risk=0,
            realized_net_pnl_cny=0.0,
            fee_cost_cny=0.0,
            slippage_cost_cny=0.0,
            turnover_ratio=0.0,
            daily_sharpe_ratio=0.0,
            stability_score=0.0,
        )
        stress_specs = (
            ("spread_1.5x_slip_5bp_delay_120s", 1.5, 5.0, 120.0),
            ("spread_2.0x_slip_10bp_delay_300s", 2.0, 10.0, 300.0),
        )
        stress_results: list[StressTestResult] = []
        eval_sig = inspect.signature(self._evaluator.evaluate_fold_with_diagnostics)
        supports_stress = "stress_spread_multiplier" in eval_sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in eval_sig.parameters.values()
        )
        if supports_stress:
            for s_name, s_mult, s_slip, s_delay in stress_specs:
                s_rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
                    bars,
                    selected.params,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    seed=seed,
                    fee_rule=fee_rule,
                    prediction_cache=holdout_cache,
                    ablation_codes=("E00", "E01", "E11"),
                    stress_spread_multiplier=s_mult,
                    stress_extra_slippage_bps=s_slip,
                    stress_extra_delay_seconds=s_delay,
                    **extra_kwargs,
                )
                s_base_rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
                    bars,
                    baseline_params,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    seed=seed,
                    fee_rule=fee_rule,
                    prediction_cache=holdout_cache,
                    ablation_codes=("E11",),
                    stress_spread_multiplier=s_mult,
                    stress_extra_slippage_bps=s_slip,
                    stress_extra_delay_seconds=s_delay,
                    **extra_kwargs,
                )
                s_by_code = {r.experiment_code: r for r in s_rows}
                s_e11 = s_by_code["E11"]
                s_e00 = s_by_code.get("E00")
                s_e01 = s_by_code.get("E01")
                s_base_e11 = next(r for r in s_base_rows if r.experiment_code == "E11")
                s_reasons: list[str] = []
                if not (self._row_metrics_finite(s_e11) and self._row_metrics_finite(s_base_e11)):
                    s_reasons.append("压力场景指标包含非有限数值")
                # 严格要求双边同币种已实现人民币利润，禁止用收益率百分比混代
                if (
                    s_e11.realized_net_pnl_cny is None
                    or s_base_e11.realized_net_pnl_cny is None
                    or not (
                        math.isfinite(s_e11.realized_net_pnl_cny) and math.isfinite(s_base_e11.realized_net_pnl_cny)
                    )
                ):
                    s_reasons.append("压力场景缺少同币种已实现人民币净利润证据（证据不足）")
                else:
                    s_pnl = float(s_e11.realized_net_pnl_cny)
                    s_base_pnl = float(s_base_e11.realized_net_pnl_cny)
                    if s_pnl <= 0.0 or s_e11.total_net_return_pct <= 0.0:
                        s_reasons.append(
                            f"压力场景已实现扣费净利润为 {s_pnl:+.2f} 元"
                            f"（{s_e11.total_net_return_pct:+.2f}%），未跑赢现金基准"
                        )
                    if s_pnl <= s_base_pnl:
                        s_reasons.append(
                            f"压力场景已实现扣费净利润 {s_pnl:+.2f} 元未严格超过同场景固定基线 {s_base_pnl:+.2f} 元"
                        )
                if s_e00 is None or s_e01 is None:
                    s_reasons.append("压力场景缺失 E00/E01 预声明对照重放结果")
                else:
                    if s_e11.total_net_return_pct < s_e00.total_net_return_pct:
                        s_reasons.append(
                            f"压力场景 E11 净收益 {s_e11.total_net_return_pct:+.2f}% "
                            f"低于同场景买入持有 E00 ({s_e00.total_net_return_pct:+.2f}%)"
                        )
                    if s_e11.total_net_return_pct < s_e01.total_net_return_pct:
                        s_reasons.append(
                            f"压力场景 E11 净收益 {s_e11.total_net_return_pct:+.2f}% "
                            f"低于同场景简单动量 E01 ({s_e01.total_net_return_pct:+.2f}%)"
                        )
                # 无条件比较最大回撤，不再以基线 trade_count > 0 为豁免前提
                if s_e11.max_drawdown_pct > s_base_e11.max_drawdown_pct:
                    s_reasons.append(
                        f"压力场景最大回撤 {s_e11.max_drawdown_pct:.2f}% "
                        f"高于同场景固定基线 {s_base_e11.max_drawdown_pct:.2f}%"
                    )
                # 只要基线存在实际成交或敞口，无条件比较换手率
                base_has_exposure = (
                    s_base_e11.trade_count > 0
                    or (s_base_e11.turnover_ratio is not None and s_base_e11.turnover_ratio > 0.0)
                    or s_base_e11.open_positions_at_boundary > 0
                )
                if (
                    base_has_exposure
                    and s_e11.turnover_ratio is not None
                    and s_base_e11.turnover_ratio is not None
                    and s_e11.turnover_ratio > s_base_e11.turnover_ratio
                ):
                    s_reasons.append(
                        f"压力场景换手率 {s_e11.turnover_ratio:.4f} 高于同场景固定基线 {s_base_e11.turnover_ratio:.4f}"
                    )
                # 交易日净值稳定性（日夏普）比较
                if (
                    s_e11.daily_sharpe_ratio is not None
                    and s_base_e11.daily_sharpe_ratio is not None
                    and s_e11.daily_sharpe_ratio < s_base_e11.daily_sharpe_ratio
                ):
                    s_reasons.append(
                        f"压力场景交易日夏普 {s_e11.daily_sharpe_ratio:.4f} "
                        f"低于同场景固定基线 {s_base_e11.daily_sharpe_ratio:.4f}"
                    )
                stress_results.append(
                    StressTestResult(
                        scenario_name=s_name,
                        spread_multiplier=s_mult,
                        extra_slippage_bps=s_slip,
                        extra_delay_seconds=s_delay,
                        e11=s_e11,
                        baseline_e11=s_base_e11,
                        e00_baseline=s_e00,
                        e01_baseline=s_e01,
                        cash_baseline=cash_baseline,
                        passed=not s_reasons,
                        failure_reasons=s_reasons,
                    )
                )

        failure_reasons = self.evaluate_holdout_gates(
            e11=e11,
            e00=e00,
            e01=e01,
            baseline_e11=baseline_e11,
            stress_results=stress_results,
        )

        return (
            FullPipelineHoldoutResult(
                fit_end=fit_end,
                test_start=test_start,
                test_end=test_end,
                fit_end_time=fit_end_time,
                test_start_time=test_start_time,
                test_end_time=test_end_time,
                candidate_id=selected.candidate_id,
                candidate_ablations=cand_rows,
                baseline_e11=baseline_e11,
                momentum_baseline=e01,
                cash_baseline=cash_baseline,
                stress_results=stress_results,
                passed=not failure_reasons,
                failure_reasons=failure_reasons,
            ),
            coverage,
        )

    def _evaluate_intraday_candidate_on_folds(
        self,
        *,
        candidate_id: str,
        stage: str,
        generation_order: int,
        params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        trade_rule: TradeRule,
        session_config: SessionConfig,
        quotes: Sequence[QuoteRaw] | None,
        fold_ranges: Sequence[tuple[int, int, int, int]],
        request: FullPipelineSearchRequest,
        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry],
        frozen_base_models: SelectedBaseModels | None = None,
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
    ) -> FullPipelineCandidateResult:
        """在按完整交易日划分的三折上评估单个日内候选并汇总准入与底座覆盖指标。"""
        fold_results: list[FullPipelineFoldMetrics] = []
        e11_returns: list[float] = []
        e11_mdds: list[float] = []
        e11_turnovers: list[float] = []
        trade_counts: list[int] = []
        trade_days_list: list[int] = []
        tfm_covs: list[float] = []
        kr_covs: list[float] = []
        invalid_reasons: list[str] = []
        effective_group: BaseFactorGroup = params.base_factor_group if params.enable_base_models else "tabular_only"
        need_tfm = effective_group in ("timesfm_only", "both_bases")
        need_kr = effective_group in ("kronos_only", "both_bases")

        for fold_idx, (fit_end, test_start, test_end, val_days) in enumerate(fold_ranges):
            fit_end_time = FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1])
            test_start_time = FullPipelineEvaluator.bar_time_utc(bars[test_start])
            test_end_time = FullPipelineEvaluator.bar_time_utc(bars[test_end - 1])
            fold_entry_sink: list[FoldPredictionCacheEntry] = []
            try:
                rows, _, cov = self._evaluator.evaluate_fold_with_diagnostics(
                    bars,
                    params,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    seed=request.seed,
                    fee_rule=fee_rule,
                    prediction_cache=prediction_cache,
                    ablation_codes=("E11",),
                    quotes=quotes,
                    trade_rule=trade_rule,
                    session_config=session_config,
                    frozen_base_models=frozen_base_models,
                    base_factor_cache=base_factor_cache,
                    cache_entry_sink=fold_entry_sink,
                )
            except (ValueError, BaseModelUnavailableError) as exc:
                reason = f"第 {fold_idx + 1} 折评估无效：{exc}"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        valid=False,
                        invalid_reason=str(exc),
                        trading_days=val_days,
                        factor_group=effective_group,
                        factor_group_status="model_error"
                        if isinstance(exc, BaseModelUnavailableError)
                        else "natural_missing",
                    )
                )
                continue

            tfm_cov = float(cov.get("timesfm", 0.0))
            kr_cov = float(cov.get("kronos", 0.0))
            tfm_covs.append(tfm_cov)
            kr_covs.append(kr_cov)
            # 逐折从当前折对应的预测缓存条目提取实际有限推理锚点数、预热根数与训练样本数
            fold_cache_entry = fold_entry_sink[-1] if fold_entry_sink else None
            valid_anchors = fold_cache_entry.valid_anchor_count if fold_cache_entry is not None else 0
            tfm_valid_anchors = (
                fold_cache_entry.timesfm_valid_anchor_count if (fold_cache_entry is not None and need_tfm) else 0
            )
            kr_valid_anchors = (
                fold_cache_entry.kronos_valid_anchor_count if (fold_cache_entry is not None and need_kr) else 0
            )
            warmup_bars = fold_cache_entry.warmup_bar_count if fold_cache_entry is not None else 0
            cand_samples = fold_cache_entry.candidate_sample_count if fold_cache_entry is not None else 0

            cov_failed_parts: list[str] = []
            if need_tfm and tfm_cov < request.min_base_factor_coverage:
                cov_failed_parts.append(f"timesfm 覆盖率 {tfm_cov:.1%} < {request.min_base_factor_coverage:.1%}")
            if need_kr and kr_cov < request.min_base_factor_coverage:
                cov_failed_parts.append(f"kronos 覆盖率 {kr_cov:.1%} < {request.min_base_factor_coverage:.1%}")
            group_status = (
                "ablated" if effective_group == "tabular_only" else ("natural_missing" if cov_failed_parts else "ok")
            )

            e11 = next((r for r in rows if r.experiment_code == "E11"), None)
            if e11 is None or not self._row_metrics_finite(e11):
                reason = f"第 {fold_idx + 1} 折 E11 指标缺失或非有限"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        e11=e11,
                        ablations=rows,
                        valid=False,
                        invalid_reason=reason,
                        trading_days=val_days,
                        timesfm_coverage=tfm_cov,
                        kronos_coverage=kr_cov,
                        valid_anchor_count=valid_anchors,
                        factor_group=effective_group,
                        factor_group_status=group_status,
                    )
                )
                continue

            if cov_failed_parts:
                reason = f"第 {fold_idx + 1} 折底座因子覆盖不足：{'；'.join(cov_failed_parts)}"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        e11=e11,
                        ablations=rows,
                        valid=False,
                        invalid_reason=reason,
                        trading_days=val_days,
                        turnover_ratio=e11.turnover_ratio,
                        open_positions_at_boundary=e11.open_positions_at_boundary,
                        timesfm_coverage=tfm_cov,
                        kronos_coverage=kr_cov,
                        valid_anchor_count=valid_anchors,
                        factor_group=effective_group,
                        factor_group_status="natural_missing",
                    )
                )
                continue

            if not e11.execution_accepted or e11.open_positions_at_boundary > 0:
                reason = f"第 {fold_idx + 1} 折存在日内边界未平仓（{e11.open_positions_at_boundary} 次），执行验收失败"
                invalid_reasons.append(reason)
                fold_results.append(
                    FullPipelineFoldMetrics(
                        fold_index=fold_idx,
                        fit_end=fit_end,
                        test_start=test_start,
                        test_end=test_end,
                        fit_end_time=fit_end_time,
                        test_start_time=test_start_time,
                        test_end_time=test_end_time,
                        e11=e11,
                        ablations=rows,
                        valid=False,
                        invalid_reason=reason,
                        trading_days=val_days,
                        turnover_ratio=e11.turnover_ratio,
                        open_positions_at_boundary=e11.open_positions_at_boundary,
                        timesfm_coverage=tfm_cov,
                        kronos_coverage=kr_cov,
                        valid_anchor_count=valid_anchors,
                        factor_group=effective_group,
                        factor_group_status=group_status,
                    )
                )
                continue

            e11_returns.append(e11.total_net_return_pct)
            e11_mdds.append(e11.max_drawdown_pct)
            e11_turnovers.append(e11.turnover_ratio if e11.turnover_ratio is not None else 0.0)
            trade_counts.append(e11.trade_count)
            trade_days_list.append(e11.active_trade_days)
            fold_results.append(
                FullPipelineFoldMetrics(
                    fold_index=fold_idx,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    fit_end_time=fit_end_time,
                    test_start_time=test_start_time,
                    test_end_time=test_end_time,
                    e11=e11,
                    ablations=rows,
                    valid=True,
                    trading_days=val_days,
                    turnover_ratio=e11.turnover_ratio,
                    open_positions_at_boundary=e11.open_positions_at_boundary,
                    timesfm_coverage=tfm_cov,
                    kronos_coverage=kr_cov,
                    valid_anchor_count=valid_anchors,
                    timesfm_valid_anchor_count=tfm_valid_anchors,
                    kronos_valid_anchor_count=kr_valid_anchors,
                    candidate_sample_count=cand_samples,
                    warmup_bar_count=warmup_bars,
                    factor_group=effective_group,
                    factor_group_status=group_status,
                )
            )

        all_valid = len(e11_returns) == len(fold_ranges)
        min_trades = min(trade_counts) if all_valid and trade_counts else 0
        min_days = min(trade_days_list) if all_valid and trade_days_list else 0
        median_ret = round(float(statistics.median(e11_returns)), 4) if all_valid else None
        worst_mdd = round(max(e11_mdds), 4) if all_valid else None
        median_turn = round(float(statistics.median(e11_turnovers)), 4) if all_valid else None
        min_tfm_cov = round(min(tfm_covs), 4) if tfm_covs else 0.0
        min_kr_cov = round(min(kr_covs), 4) if kr_covs else 0.0

        qualified = False
        disqualification_reason: str | None = None
        if invalid_reasons:
            disqualification_reason = "；".join(invalid_reasons)
        elif min_trades < request.min_fold_trades:
            disqualification_reason = (
                f"存在验证折往返交易笔数仅 {min_trades} 笔，低于最低门槛 {request.min_fold_trades} 笔"
            )
        elif min_days < request.min_fold_trade_days:
            disqualification_reason = (
                f"存在验证折活跃交易日仅 {min_days} 日，低于最低门槛 {request.min_fold_trade_days} 日"
            )
        elif worst_mdd is not None and worst_mdd > request.max_drawdown_budget_pct:
            disqualification_reason = (
                f"验证折最差最大回撤 {worst_mdd:.2f}% 超过风险预算 {request.max_drawdown_budget_pct:.2f}%"
            )
        else:
            qualified = True

        return FullPipelineCandidateResult(
            candidate_id=candidate_id,
            stage=stage,
            generation_order=generation_order,
            params=params,
            folds=fold_results,
            qualified=qualified,
            disqualification_reason=disqualification_reason,
            median_e11_return_pct=median_ret,
            worst_fold_max_drawdown_pct=worst_mdd,
            min_fold_trade_count=min_trades,
            median_turnover_ratio=median_turn,
            min_fold_trade_days=min_days,
            factor_group=effective_group,
            min_timesfm_coverage=min_tfm_cov,
            min_kronos_coverage=min_kr_cov,
        )

    def _evaluate_intraday_holdout_and_stress(
        self,
        *,
        selected: FullPipelineCandidateResult,
        baseline_params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        trade_rule: TradeRule,
        session_config: SessionConfig,
        quotes: Sequence[QuoteRaw] | None,
        fit_end: int,
        test_start: int,
        test_end: int,
        holdout_start_date: str,
        holdout_end_date: str,
        request: FullPipelineSearchRequest,
        frozen_base_models: SelectedBaseModels | None = None,
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
    ) -> tuple[FullPipelineHoldoutResult, dict[str, float]]:
        """在冻结留出集上单次评估首选候选、同口径基线以及事前冻结的成本与延迟压力场景。"""
        holdout_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        fit_end_time = FullPipelineEvaluator.bar_time_utc(bars[fit_end - 1])
        test_start_time = FullPipelineEvaluator.bar_time_utc(bars[test_start])
        test_end_time = FullPipelineEvaluator.bar_time_utc(bars[test_end - 1])

        cand_rows, _, coverage = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            selected.params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=request.seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
            quotes=quotes,
            trade_rule=trade_rule,
            session_config=session_config,
            frozen_base_models=frozen_base_models,
            base_factor_cache=base_factor_cache,
        )
        base_rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            baseline_params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=request.seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
            ablation_codes=("E11",),
            quotes=quotes,
            trade_rule=trade_rule,
            session_config=session_config,
            frozen_base_models=None,
            base_factor_cache=base_factor_cache,
        )

        by_code = {r.experiment_code: r for r in cand_rows}
        e11 = by_code["E11"]
        e01 = by_code["E01"]
        cash_row = by_code["CASH"]
        baseline_e11 = next(r for r in base_rows if r.experiment_code == "E11")

        # 事前冻结的成本与延迟恶化压力场景（复用 holdout_cache 折内预测）
        bar_sec = FullPipelineEvaluator.interval_seconds(request.kline_interval)
        extra_delay_sec = float(request.stress_extra_delay_bars * bar_sec)
        if request.execution_mode == "proxy_v0":
            stress_name = (
                f"v0_spread_{request.v0_stress_spread_multiplier:.2f}x_delay_{request.stress_extra_delay_bars}bar"
            )
            spread_mult = request.v0_stress_spread_multiplier
            extra_bps = 0.0
        else:
            stress_name = (
                f"v1_slip_{request.v1_stress_extra_slippage_bps:.1f}bp_delay_{request.stress_extra_delay_bars}bar"
            )
            spread_mult = 1.0
            extra_bps = request.v1_stress_extra_slippage_bps

        stress_rows, _, _ = self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            selected.params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=request.seed,
            fee_rule=fee_rule,
            prediction_cache=holdout_cache,
            ablation_codes=("E11",),
            quotes=quotes,
            trade_rule=trade_rule,
            session_config=session_config,
            stress_spread_multiplier=spread_mult,
            stress_extra_slippage_bps=extra_bps,
            stress_extra_delay_seconds=extra_delay_sec,
            frozen_base_models=frozen_base_models,
            base_factor_cache=base_factor_cache,
        )
        stress_e11 = next(r for r in stress_rows if r.experiment_code == "E11")
        stress_failures: list[str] = []
        if not self._row_metrics_finite(stress_e11):
            stress_failures.append("压力场景绩效指标包含非有限数值")
        if not stress_e11.execution_accepted or stress_e11.open_positions_at_boundary > 0:
            stress_failures.append(f"压力场景存在边界未平仓（{stress_e11.open_positions_at_boundary} 次）")
        stress_pnl = (
            stress_e11.realized_net_pnl_cny
            if stress_e11.realized_net_pnl_cny is not None
            else stress_e11.total_net_return_pct
        )
        if stress_pnl < 0.0 or stress_e11.total_net_return_pct < 0.0:
            stress_failures.append(
                f"压力场景扣费净利润为 {stress_pnl:+.2f} 元（{stress_e11.total_net_return_pct:+.2f}%），低于非负要求"
            )
        if stress_e11.max_drawdown_pct > request.max_drawdown_budget_pct:
            stress_failures.append(
                f"压力场景最大回撤 {stress_e11.max_drawdown_pct:.2f}% "
                f"超过风险预算 {request.max_drawdown_budget_pct:.2f}%"
            )
        stress_result = StressTestResult(
            scenario_name=stress_name,
            spread_multiplier=spread_mult,
            extra_slippage_bps=extra_bps,
            extra_delay_seconds=extra_delay_sec,
            e11=stress_e11,
            passed=not stress_failures,
            failure_reasons=stress_failures,
        )

        failure_reasons = self.evaluate_intraday_holdout_gates(
            e11=e11,
            e01=e01,
            baseline_e11=baseline_e11,
            cash_baseline=cash_row,
            stress_results=[stress_result],
            min_holdout_trades=request.min_holdout_trades,
            min_holdout_trade_days=request.min_holdout_trade_days,
            max_drawdown_budget_pct=request.max_drawdown_budget_pct,
        )
        # 校验留出集启用底座组的最低有限值覆盖率
        sel_group = selected.params.base_factor_group if selected.params.enable_base_models else "tabular_only"
        if sel_group in ("timesfm_only", "both_bases"):
            tfm_cov = float(coverage.get("timesfm", 0.0))
            if tfm_cov < request.min_base_factor_coverage:
                failure_reasons.append(
                    f"留出集 timesfm 因子覆盖率 {tfm_cov:.1%} 低于最低门槛 {request.min_base_factor_coverage:.1%}"
                )
        if sel_group in ("kronos_only", "both_bases"):
            kr_cov = float(coverage.get("kronos", 0.0))
            if kr_cov < request.min_base_factor_coverage:
                failure_reasons.append(
                    f"留出集 kronos 因子覆盖率 {kr_cov:.1%} 低于最低门槛 {request.min_base_factor_coverage:.1%}"
                )
        return (
            FullPipelineHoldoutResult(
                fit_end=fit_end,
                test_start=test_start,
                test_end=test_end,
                fit_end_time=fit_end_time,
                test_start_time=test_start_time,
                test_end_time=test_end_time,
                candidate_id=selected.candidate_id,
                candidate_ablations=cand_rows,
                baseline_e11=baseline_e11,
                momentum_baseline=e01,
                cash_baseline=cash_row,
                stress_results=[stress_result],
                holdout_start_date=holdout_start_date,
                holdout_end_date=holdout_end_date,
                passed=not failure_reasons,
                failure_reasons=failure_reasons,
            ),
            coverage,
        )

    def _search_intraday(
        self,
        request: FullPipelineSearchRequest,
        *,
        run_id: str,
        now: datetime,
        resolved_product: str,
        as_of_utc: datetime,
        shared_base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
    ) -> FullPipelineSearchReport:
        """执行同日平仓日内研究的参数搜索、冻结留出验收、压力测试与连续复评检查。"""
        baseline_params = self._build_intraday_baseline_params(
            request,
            kline_product=resolved_product,
            as_of_utc=as_of_utc,
        )
        try:
            prepared = self._prepare_intraday_frozen_inputs(
                request,
                resolved_product=resolved_product,
                as_of_utc=as_of_utc,
                read_only=False,
            )
        except ValueError as exc:
            return FullPipelineSearchReport(
                run_id=run_id,
                status="insufficient_data",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                data_evidence=None,
                baseline_params=baseline_params,
                intraday_mode=True,
                execution_mode=request.execution_mode,
                failure_reasons=[str(exc)],
                executed_at=now,
            )

        if prepared.reused_report is not None:
            return prepared.reused_report.model_copy(update={"reused_from_run_id": prepared.reused_report.run_id})

        snapshot = prepared.snapshot
        bars = snapshot.bars
        v1_quotes = prepared.v1_quotes
        quote_hash = prepared.quote_hash
        precheck_errors = list(prepared.precheck_errors)
        total_days = len(prepared.day_groups)
        previous_baseline_run_id = prepared.previous_baseline_run_id
        frozen_models = prepared.frozen_models
        frozen_evidence = prepared.frozen_evidence
        if frozen_models is not None:
            baseline_params = self._build_intraday_baseline_params(
                request,
                kline_product=resolved_product,
                as_of_utc=as_of_utc,
                frozen_models=frozen_models,
            )
        fold_ranges = prepared.fold_ranges
        h_fit_end, h_test_start, h_test_end, h_start_date, h_end_date = prepared.holdout_split
        request_fp = prepared.request_fingerprint
        input_fp = prepared.input_fingerprint

        evidence_level: Literal["proxy_research_only", "bank_quote_verified"] = (
            "bank_quote_verified"
            if (
                request.execution_mode == "bank_quote_v1"
                and snapshot.proxy_degraded_reason is None
                and bool(v1_quotes)
                and not prepared.quote_coverage_gaps
                and not precheck_errors
            )
            else "proxy_research_only"
        )
        intraday_evidence = IntradayExecutionEvidence(
            execution_mode=request.execution_mode,
            evidence_level=evidence_level,
            snapshot_id=prepared.snapshot_id,
            authorized_mapping_digest=prepared.authorized_mapping_digest,
            quote_product_code=request.quote_product_code,
            quote_source_id=request.quote_source_id,
            quote_count=len(v1_quotes) if v1_quotes is not None else 0,
            quote_hash=quote_hash,
            calendar_version=snapshot.calendar_version,
            session_timezone=snapshot.session_config.timezone,
            trading_days_count=total_days,
            dropped_label_counts={},
            proxy_degraded_reason=snapshot.proxy_degraded_reason,
        )

        if precheck_errors:
            return FullPipelineSearchReport(
                run_id=run_id,
                status="insufficient_data",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                data_evidence=snapshot.evidence,
                baseline_params=baseline_params,
                intraday_mode=True,
                execution_mode=request.execution_mode,
                intraday_evidence=intraday_evidence,
                frozen_base_models=frozen_evidence,
                retrospective_replay=bool(frozen_evidence and frozen_evidence.is_retrospective_replay),
                request_fingerprint=request_fp,
                input_fingerprint=input_fp,
                previous_baseline_run_id=previous_baseline_run_id,
                failure_reasons=precheck_errors,
                executed_at=now,
            )

        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] = (
            shared_base_factor_cache if shared_base_factor_cache is not None else {}
        )
        evaluated: list[FullPipelineCandidateResult] = []
        seen_fingerprints: set[tuple[Any, ...]] = set()
        generation_counter = 0

        def _eval_intraday_batch(
            stage_name: str,
            proposals: Sequence[FullPipelineExperimentRequest],
            stage_quota: int,
        ) -> None:
            nonlocal generation_counter
            stage_used = 0
            for proposal in proposals:
                if len(evaluated) >= request.max_candidates or stage_used >= stage_quota:
                    break
                fp = self._param_fingerprint(proposal)
                if fp in seen_fingerprints:
                    continue
                seen_fingerprints.add(fp)
                generation_counter += 1
                stage_used += 1
                cand_id = f"cand_{generation_counter:02d}"
                res = self._evaluate_intraday_candidate_on_folds(
                    candidate_id=cand_id,
                    stage=stage_name,
                    generation_order=generation_counter,
                    params=proposal,
                    bars=bars,
                    fee_rule=snapshot.fee_rule,
                    trade_rule=snapshot.trade_rule,
                    session_config=snapshot.session_config,
                    quotes=v1_quotes,
                    fold_ranges=fold_ranges,
                    request=request,
                    prediction_cache=prediction_cache,
                    frozen_base_models=frozen_models,
                    base_factor_cache=base_factor_cache,
                )
                evaluated.append(res)

        def _current_anchor() -> FullPipelineExperimentRequest:
            best = self._pick_best_intraday_qualified(evaluated)
            return best.params if best is not None else baseline_params

        # 阶段 0（启用底座时）：使用同一固定 E11 参数完成四组配对消融作为首批预算
        paired_ablation_summary: list[BaseFactorGroupComparisonRow] = []
        model_integration_signed_off = False
        if request.enable_base_models and frozen_models is not None:
            paired_proposals: list[FullPipelineExperimentRequest] = [
                baseline_params.model_copy(update={"enable_base_models": False, "base_factor_group": "tabular_only"}),
                baseline_params.model_copy(update={"enable_base_models": True, "base_factor_group": "timesfm_only"}),
                baseline_params.model_copy(update={"enable_base_models": True, "base_factor_group": "kronos_only"}),
                baseline_params.model_copy(update={"enable_base_models": True, "base_factor_group": "both_bases"}),
            ]
            _eval_intraday_batch("intraday_stage0_paired_ablation", paired_proposals, min(4, request.max_candidates))
            paired_cands = [c for c in evaluated if c.stage == "intraday_stage0_paired_ablation"]
            tab_cand = next((c for c in paired_cands if c.factor_group == "tabular_only"), None)
            tab_ret = tab_cand.median_e11_return_pct if tab_cand is not None else None
            tab_pnls = [
                f.e11.realized_net_pnl_cny
                for f in (tab_cand.folds if tab_cand else [])
                if f.e11 is not None and f.e11.realized_net_pnl_cny is not None
            ]
            tab_med_pnl = round(float(statistics.median(tab_pnls)), 2) if tab_pnls else None

            tab_fold_map = {f.fold_index: f for f in (tab_cand.folds if tab_cand else [])}
            group_ok_map: dict[str, bool] = {}
            paired_failure_details: list[str] = []
            for cand in paired_cands:
                grp = cand.factor_group or "tabular_only"
                # 逐折写入相对固定纯表格 E11 的收益与净利润差值
                for f_idx, fold_m in enumerate(cand.folds):
                    tab_f = tab_fold_map.get(fold_m.fold_index)
                    if fold_m.e11 is not None and tab_f is not None and tab_f.e11 is not None:
                        d_ret = round(fold_m.e11.total_net_return_pct - tab_f.e11.total_net_return_pct, 4)
                        d_pnl = (
                            round(fold_m.e11.realized_net_pnl_cny - tab_f.e11.realized_net_pnl_cny, 2)
                            if (
                                fold_m.e11.realized_net_pnl_cny is not None
                                and tab_f.e11.realized_net_pnl_cny is not None
                            )
                            else None
                        )
                        cand.folds[f_idx] = fold_m.model_copy(
                            update={
                                "delta_vs_tabular_return_pct": d_ret,
                                "delta_vs_tabular_pnl_cny": d_pnl,
                            }
                        )
                pnls = [
                    f.e11.realized_net_pnl_cny
                    for f in cand.folds
                    if f.e11 is not None and f.e11.realized_net_pnl_cny is not None
                ]
                med_pnl = round(float(statistics.median(pnls)), 2) if pnls else None
                valid_anchors = sum(f.valid_anchor_count for f in cand.folds)
                if grp == "tabular_only":
                    cov_status: Literal["ok", "ablated", "insufficient_coverage", "model_error"] = "ablated"
                elif any(f.factor_group_status == "model_error" for f in cand.folds):
                    cov_status = "model_error"
                elif any(f.factor_group_status == "natural_missing" for f in cand.folds):
                    cov_status = "insufficient_coverage"
                else:
                    cov_status = "ok"
                group_ok_map[grp] = cov_status == "ok" and all(f.valid for f in cand.folds)
                if grp != "tabular_only" and not group_ok_map[grp]:
                    paired_failure_details.append(
                        f"配对消融组 {grp} 未通过覆盖或有效性校验（status={cov_status}，"
                        f"min_timesfm={cand.min_timesfm_coverage or 0.0:.1%}，"
                        f"min_kronos={cand.min_kronos_coverage or 0.0:.1%}）"
                    )
                paired_ablation_summary.append(
                    BaseFactorGroupComparisonRow(
                        factor_group=grp,
                        candidate_id=cand.candidate_id,
                        median_e11_return_pct=cand.median_e11_return_pct,
                        delta_vs_tabular_return_pct=(
                            round(cand.median_e11_return_pct - tab_ret, 4)
                            if (cand.median_e11_return_pct is not None and tab_ret is not None)
                            else None
                        ),
                        median_realized_net_pnl_cny=med_pnl,
                        delta_vs_tabular_pnl_cny=(
                            round(med_pnl - tab_med_pnl, 2)
                            if (med_pnl is not None and tab_med_pnl is not None)
                            else None
                        ),
                        worst_fold_max_drawdown_pct=cand.worst_fold_max_drawdown_pct,
                        median_turnover_ratio=cand.median_turnover_ratio,
                        min_timesfm_coverage=cand.min_timesfm_coverage or 0.0,
                        min_kronos_coverage=cand.min_kronos_coverage or 0.0,
                        valid_anchor_count=valid_anchors,
                        coverage_status=cov_status,
                    )
                )
            base_groups_ok = all(group_ok_map.get(g, False) for g in ("timesfm_only", "kronos_only", "both_bases"))
            # 使用 --no-require-interval-training-evidence 仅用于兼容诊断，禁止签收模型接入
            model_integration_signed_off = base_groups_ok and bool(request.require_interval_training_evidence)
            if not base_groups_ok:
                observed_coverage = next(
                    (entry.factor_coverage for entry in prediction_cache.values() if entry.factor_coverage),
                    {},
                )
                updated_evidence = snapshot.evidence.model_copy(update={"factor_coverage": observed_coverage})
                return FullPipelineSearchReport(
                    run_id=run_id,
                    status="rejected",
                    instrument_id=request.instrument_id,
                    kline_product=resolved_product,
                    kline_interval=request.kline_interval,
                    kline_source=request.kline_source,
                    as_of=as_of_utc,
                    seed=request.seed,
                    data_evidence=updated_evidence,
                    baseline_params=baseline_params,
                    candidates=evaluated,
                    selected_candidate_id=None,
                    recommended_params=None,
                    holdout=None,
                    intraday_mode=True,
                    execution_mode=request.execution_mode,
                    intraday_evidence=intraday_evidence,
                    frozen_base_models=frozen_evidence,
                    paired_ablation_summary=paired_ablation_summary,
                    model_integration_signed_off=False,
                    retrospective_replay=bool(frozen_evidence and frozen_evidence.is_retrospective_replay),
                    request_fingerprint=request_fp,
                    input_fingerprint=input_fp,
                    previous_baseline_run_id=previous_baseline_run_id,
                    failure_reasons=(
                        paired_failure_details
                        or ["启用底座时四组配对消融未能形成有效对照，已终止留出验收并保留已获得的纯表格对照"]
                    ),
                    executed_at=now,
                )

        # 预算分配：保留各阶段明确额度，避免前序阶段耗尽总预算（默认总上限 24）
        remaining_budget = max(0, request.max_candidates - len(evaluated))
        q_stage1 = min(10, max(1, remaining_budget // 2)) if remaining_budget > 0 else 0
        q_stage2 = min(3, max(0, remaining_budget - q_stage1))
        q_stage3 = min(4, max(0, remaining_budget - q_stage1 - q_stage2))
        q_stage4 = max(0, remaining_budget - q_stage1 - q_stage2 - q_stage3)

        # 阶段 1：优先覆盖开平仓阈值、风险调整分数、持仓期限与冷却（复用折内预测）
        anchor_1 = _current_anchor()
        stage1_proposals: list[FullPipelineExperimentRequest] = [
            anchor_1,
            anchor_1.model_copy(update={"lambda_downside": 0.1, "lambda_uncertainty": 0.1}),
            anchor_1.model_copy(update={"lambda_downside": 0.25, "lambda_uncertainty": 0.25}),
            *(anchor_1.model_copy(update={"entry_threshold": v}) for v in self._INTRADAY_ENTRY_THRESHOLDS),
            *(anchor_1.model_copy(update={"exit_threshold": v}) for v in self._INTRADAY_EXIT_THRESHOLDS),
            *(
                anchor_1.model_copy(update={"cost_deadband_multiplier": v})
                for v in self._COST_DEADBAND_MULTIPLIER_VALUES
                if v > 0.0
            ),
            *(
                anchor_1.model_copy(update={"vol_adaptive_threshold_scale": v})
                for v in self._VOL_ADAPTIVE_SCALE_VALUES
                if v > 0.0
            ),
            *(
                anchor_1.model_copy(update={"trailing_stop_vol_mult": v})
                for v in self._TRAILING_STOP_VOL_MULT_VALUES
                if v > 0.0
            ),
            *(
                anchor_1.model_copy(update={"take_profit_vol_mult": v})
                for v in self._TAKE_PROFIT_VOL_MULT_VALUES
                if v > 0.0
            ),
            *(anchor_1.model_copy(update={"max_holding_minutes": v}) for v in self._INTRADAY_MAX_HOLD_MINUTES),
            *(anchor_1.model_copy(update={"cooldown_seconds": v}) for v in self._INTRADAY_COOLDOWN_SECONDS),
        ]
        _eval_intraday_batch("intraday_stage1_signal_timing", stage1_proposals, q_stage1)

        # 阶段 2：日内持有期组合（H1/H4）
        anchor_2 = _current_anchor()
        _eval_intraday_batch(
            "intraday_stage2_horizons",
            [
                anchor_2.model_copy(update={"horizons": list(h_tuple)})
                for h_tuple in FullPipelineEvaluator.INTRADAY_ONLY_HORIZON_CANDIDATES
            ],
            q_stage2,
        )

        # 阶段 3：HMM 体制过滤与惩罚
        anchor_3 = _current_anchor()
        _eval_intraday_batch(
            "intraday_stage3_hmm",
            [
                anchor_3.model_copy(update={"enable_hmm": False}),
                anchor_3.model_copy(update={"enable_hmm": True, "hmm_n_states": 2, "hmm_entry_penalty": 0.001}),
                anchor_3.model_copy(update={"enable_hmm": True, "hmm_n_states": 3, "hmm_entry_penalty": 0.0}),
                anchor_3.model_copy(update={"enable_hmm": True, "hmm_n_states": 3, "hmm_switch_prob_threshold": 0.50}),
            ],
            q_stage3,
        )

        # 阶段 4：训练回看、样本半衰期与近期成熟校准
        anchor_4 = _current_anchor()
        _eval_intraday_batch(
            "intraday_stage4_training_calibration",
            [
                anchor_4.model_copy(
                    update={
                        "training_lookback_bars": lb,
                        "training_half_life_samples": hl,
                        "calibration_recent_samples": cal_n,
                    }
                )
                for lb, hl, cal_n in self._INTRADAY_LOOKBACK_CANDIDATES
            ],
            q_stage4,
        )

        # 汇总折内剔除标签计数
        merged_dropped: dict[str, int] = {}
        for entry in prediction_cache.values():
            for reason_k, cnt in entry.dropped_label_counts.items():
                merged_dropped[reason_k] = merged_dropped.get(reason_k, 0) + cnt
        intraday_evidence = intraday_evidence.model_copy(update={"dropped_label_counts": merged_dropped})

        selected = self._pick_best_intraday_qualified(evaluated)
        if selected is None:
            observed_coverage = next(
                (entry.factor_coverage for entry in prediction_cache.values() if entry.factor_coverage),
                {},
            )
            updated_evidence = snapshot.evidence.model_copy(update={"factor_coverage": observed_coverage})
            return FullPipelineSearchReport(
                run_id=run_id,
                status="rejected",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                data_evidence=updated_evidence,
                baseline_params=baseline_params,
                candidates=evaluated,
                selected_candidate_id=None,
                recommended_params=None,
                holdout=None,
                intraday_mode=True,
                execution_mode=request.execution_mode,
                intraday_evidence=intraday_evidence,
                frozen_base_models=frozen_evidence,
                paired_ablation_summary=paired_ablation_summary,
                model_integration_signed_off=model_integration_signed_off,
                retrospective_replay=bool(frozen_evidence and frozen_evidence.is_retrospective_replay),
                request_fingerprint=request_fp,
                input_fingerprint=input_fp,
                previous_baseline_run_id=previous_baseline_run_id,
                failure_reasons=["三折日内滚动验证中无满足交易次数、活跃日数、回撤预算及零未平仓要求的合格候选"],
                executed_at=now,
            )

        # 在首次访问留出绩效前执行跨进程原子预占与重叠校验，异常中断保留预占审计状态
        reserved_holdout = False
        if self._search_repo is not None and h_start_date and h_end_date:
            pending_reg = HoldoutWindowRegistration(
                run_id=run_id,
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                execution_mode=request.execution_mode,
                request_fingerprint=request_fp,
                input_fingerprint=input_fp,
                holdout_start_date=h_start_date,
                holdout_end_date=h_end_date,
                status="reserved",
                reservation_state="reserved",
                selected_candidate_id=selected.candidate_id,
                data_hash=snapshot.evidence.data_hash,
                quote_hash=quote_hash,
                snapshot_id=prepared.snapshot_id,
                authorized_mapping_digest=prepared.authorized_mapping_digest,
                product_config_version=snapshot.evidence.product_config_version,
                calendar_version=snapshot.calendar_version,
                registered_at=now,
                enable_base_models=frozen_evidence is not None,
                timesfm_model_id=frozen_evidence.timesfm_model_id if frozen_evidence else None,
                timesfm_checksum_sha256=frozen_evidence.timesfm_checksum_sha256 if frozen_evidence else None,
                kronos_model_id=frozen_evidence.kronos_model_id if frozen_evidence else None,
                kronos_checksum_sha256=frozen_evidence.kronos_checksum_sha256 if frozen_evidence else None,
            )
            try:
                outcome, payload = self._search_repo.reserve_holdout_window(pending_reg)
            except ValueError as exc:
                return FullPipelineSearchReport(
                    run_id=run_id,
                    status="insufficient_data",
                    instrument_id=request.instrument_id,
                    kline_product=resolved_product,
                    kline_interval=request.kline_interval,
                    kline_source=request.kline_source,
                    as_of=as_of_utc,
                    seed=request.seed,
                    data_evidence=snapshot.evidence,
                    baseline_params=baseline_params,
                    candidates=evaluated,
                    selected_candidate_id=selected.candidate_id,
                    recommended_params=None,
                    holdout=None,
                    intraday_mode=True,
                    execution_mode=request.execution_mode,
                    intraday_evidence=intraday_evidence,
                    frozen_base_models=frozen_evidence,
                    paired_ablation_summary=paired_ablation_summary,
                    model_integration_signed_off=model_integration_signed_off,
                    retrospective_replay=bool(frozen_evidence and frozen_evidence.is_retrospective_replay),
                    request_fingerprint=request_fp,
                    input_fingerprint=input_fp,
                    previous_baseline_run_id=previous_baseline_run_id,
                    failure_reasons=[str(exc)],
                    executed_at=now,
                )
            if outcome == "reused" and isinstance(payload, FullPipelineSearchReport):
                return payload.model_copy(update={"reused_from_run_id": payload.run_id})
            reserved_holdout = True

        # 冻结首选，在独立留出集上单次验收并运行压力场景
        try:
            holdout, coverage = self._evaluate_intraday_holdout_and_stress(
                selected=selected,
                baseline_params=baseline_params,
                bars=bars,
                fee_rule=snapshot.fee_rule,
                trade_rule=snapshot.trade_rule,
                session_config=snapshot.session_config,
                quotes=v1_quotes,
                fit_end=h_fit_end,
                test_start=h_test_start,
                test_end=h_test_end,
                holdout_start_date=h_start_date,
                holdout_end_date=h_end_date,
                request=request,
                frozen_base_models=frozen_models,
                base_factor_cache=base_factor_cache,
            )
        except BaseException:
            if reserved_holdout and self._search_repo is not None:
                self._search_repo.abort_holdout_reservation(run_id)
            raise
        updated_evidence = snapshot.evidence.model_copy(update={"factor_coverage": coverage})
        companion_ask_bars = (
            self._evaluator.load_companion_ask_bars(
                product=resolved_product,
                interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
            )
            if request.session_mode is not None and hasattr(self._evaluator, "load_companion_ask_bars")
            else []
        )
        session_diag: SessionModeDiagnostics | None = (
            FullPipelineEvaluator.compute_session_diagnostics(
                bars=bars[h_test_start:h_test_end],
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                spread_pct=request.spread_pct,
                execution_mode=request.execution_mode,
                quotes=v1_quotes,
                ask_bars=companion_ask_bars,
                max_quote_age_seconds=request.max_quote_age_seconds,
            )
            if request.session_mode is not None
            else None
        )
        status: Literal["recommended", "rejected"] = "recommended" if holdout.passed else "rejected"
        final_report = FullPipelineSearchReport(
            run_id=run_id,
            status=status,
            instrument_id=request.instrument_id,
            kline_product=resolved_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            seed=request.seed,
            data_evidence=updated_evidence,
            baseline_params=baseline_params,
            candidates=evaluated,
            selected_candidate_id=selected.candidate_id,
            recommended_params=selected.params if holdout.passed else None,
            holdout=holdout,
            intraday_mode=True,
            session_mode=request.session_mode,
            session_ablation=request.session_ablation,
            session_diagnostics=session_diag,
            execution_mode=request.execution_mode,
            intraday_evidence=intraday_evidence,
            frozen_base_models=frozen_evidence,
            paired_ablation_summary=paired_ablation_summary,
            model_integration_signed_off=model_integration_signed_off,
            retrospective_replay=bool(frozen_evidence and frozen_evidence.is_retrospective_replay),
            request_fingerprint=request_fp,
            input_fingerprint=input_fp,
            previous_baseline_run_id=previous_baseline_run_id,
            failure_reasons=list(holdout.failure_reasons),
            executed_at=now,
        )
        # 留出预占保持 reserved，直到调用方通过 repo.save(final_report) 完成报告原子落盘与回读校验后再标记 completed
        return final_report

    @classmethod
    def compute_risk_adjusted_rank_score(
        cls,
        *,
        cumulative_realized_net_pnl_cny: float | None,
        median_e11_return_pct: float | None,
        worst_fold_max_drawdown_pct: float | None,
        initial_cash_cny: float = FullPipelineEvaluator.DEFAULT_INITIAL_CASH_CNY,
    ) -> float:
        """计算风险调整后的滚动验证排序主得分：在扣费净利润中扣除最差折回撤风险惩罚，抑制单边牛市淘汰防御参数。"""
        mdd = max(0.0, float(worst_fold_max_drawdown_pct)) if worst_fold_max_drawdown_pct is not None else 0.0
        if cumulative_realized_net_pnl_cny is not None:
            mdd_penalty_cny = cls._RANK_MDD_PENALTY_WEIGHT * initial_cash_cny * (mdd / 100.0)
            return float(cumulative_realized_net_pnl_cny) - mdd_penalty_cny
        if median_e11_return_pct is not None:
            return float(median_e11_return_pct) - cls._RANK_RETURN_MDD_PENALTY_WEIGHT * mdd
        return -1e18

    @staticmethod
    def compute_regime_balanced_score(
        *,
        per_fold_returns_pct: Sequence[float],
        per_fold_max_drawdowns_pct: Sequence[float],
        per_fold_trading_days: Sequence[int] | None = None,
        drawdown_soft_cap_pct: float = 5.0,
    ) -> float:
        """计算体制平衡滚动综合得分：兼顾中位折、最差折与均值折 Calmar，并惩罚超限回撤。"""
        if not per_fold_returns_pct or len(per_fold_returns_pct) != len(per_fold_max_drawdowns_pct):
            return -1e18
        fold_calmars: list[float] = []
        for idx, (ret_pct, dd_pct) in enumerate(zip(per_fold_returns_pct, per_fold_max_drawdowns_pct, strict=True)):
            days = per_fold_trading_days[idx] if per_fold_trading_days and idx < len(per_fold_trading_days) else 29
            ann_ret = float(ret_pct) * (252.0 / max(int(days), 1))
            calmar = ann_ret / max(float(dd_pct), 1.0)
            fold_calmars.append(max(-30.0, min(30.0, calmar)))
        med_c = float(statistics.median(fold_calmars))
        min_c = min(fold_calmars)
        mean_c = float(statistics.fmean(fold_calmars))
        worst_dd = max(float(d) for d in per_fold_max_drawdowns_pct)
        dd_excess_penalty = 0.50 * max(0.0, worst_dd - drawdown_soft_cap_pct)
        return round(0.40 * med_c + 0.35 * min_c + 0.25 * mean_c - dd_excess_penalty, 4)

    @staticmethod
    def validate_v1_quote_window_coverage(
        *,
        bars: Sequence[KLineBar],
        v1_quotes: Sequence[QuoteRaw],
        windows: Sequence[tuple[str, int, int]],
        session_config: SessionConfig,
        no_new_entry_before_close_minutes: int,
        force_exit_before_close_minutes: int,
        max_quote_age_seconds: float,
        execution_delay_seconds: float = 60.0,
        is_programmatic: bool = True,
    ) -> list[str]:
        """复用回放引擎的交易日、交易时段、执行延迟与 RFQ 资格（allow_prior_quote=False）规则核验 V1 可执行覆盖。"""
        gaps: list[str] = []
        if not v1_quotes:
            return ["V1 合格银行双边报价池为空"]
        engine = IntradayReplayEngine(
            IntradayReplayConfig(
                instrument_id="V1_WINDOW_CHECK",
                execution_mode="bank_quote_v1",
                session_config=session_config,
                execution_delay_seconds=execution_delay_seconds,
                no_new_entry_before_close_minutes=no_new_entry_before_close_minutes,
                force_exit_before_close_minutes=force_exit_before_close_minutes,
                max_quote_age_seconds=max_quote_age_seconds,
                is_programmatic=is_programmatic,
            )
        )
        sorted_quotes = sorted(
            v1_quotes,
            key=lambda q: (
                IntradayReplayEngine.quote_visible_at(q),
                q.quote_at.astimezone(UTC) if q.quote_at.tzinfo is not None else q.quote_at.replace(tzinfo=UTC),
                q.quote_id,
            ),
        )
        delay_delta = timedelta(seconds=execution_delay_seconds)

        for label, w_start, w_end in windows:
            if w_start < 0 or w_end <= w_start or w_end > len(bars):
                gaps.append(f"V1 {label}窗口索引非法 [{w_start}, {w_end})")
                continue
            w_start_ts = FullPipelineEvaluator.bar_time_utc(bars[w_start])
            w_end_ts = FullPipelineEvaluator.bar_available_at_utc(bars[w_end - 1])
            day_slices = FullPipelineEvaluator.group_bars_by_trading_day(
                bars[w_start:w_end],
                session_config=session_config,
            )
            if not day_slices:
                gaps.append(f"V1 {label}窗口 [{w_start_ts.isoformat()}, {w_end_ts.isoformat()}] 无合格交易日")
                continue
            for day_str, d_s, d_e in day_slices:
                day_bars = bars[w_start + d_s : w_start + d_e]
                first_bar_ts = FullPipelineEvaluator.bar_time_utc(day_bars[0])
                last_bar_avail = FullPipelineEvaluator.bar_available_at_utc(day_bars[-1])
                cutoffs = engine.day_cutoffs_utc(first_bar_ts)
                if cutoffs is not None:
                    no_entry_at, force_exit_at, boundary_at = cutoffs
                else:
                    no_entry_at = last_bar_avail
                    force_exit_at = last_bar_avail
                    boundary_at = last_bar_avail

                entry_pairs = [
                    (
                        FullPipelineEvaluator.bar_available_at_utc(b),
                        FullPipelineEvaluator.bar_available_at_utc(b) + delay_delta,
                    )
                    for b in day_bars
                    if engine.is_entry_eligible(
                        FullPipelineEvaluator.bar_available_at_utc(b) + delay_delta,
                        no_entry_at,
                    )
                    and engine.trading_day_key(FullPipelineEvaluator.bar_available_at_utc(b) + delay_delta) == day_str
                ]
                has_entry_quote = any(
                    engine.can_execute_v1_rfq(
                        sorted_quotes,
                        direction=TradeDirection.BUY,
                        signal_time=sig_time,
                        eligible_at=eligible_at,
                        cutoff_at=no_entry_at,
                        trade_day=day_str,
                    )
                    for sig_time, eligible_at in entry_pairs
                )
                if not has_entry_quote:
                    gaps.append(f"V1 {label} {day_str} 缺少可执行入场报价（需严格早于禁开仓且通过 RFQ 成交资格校验）")

                exit_ok = engine.can_execute_v1_rfq(
                    sorted_quotes,
                    direction=TradeDirection.SELL,
                    signal_time=force_exit_at,
                    eligible_at=force_exit_at,
                    cutoff_at=boundary_at,
                    trade_day=day_str,
                )
                if not exit_ok:
                    gaps.append(
                        f"V1 {label} {day_str} 缺少可执行退出报价（需在强平至退出边界内且通过 RFQ 成交资格校验）"
                    )
        return gaps

    @classmethod
    def compute_validation_fold_ranges(
        cls,
        *,
        total_bars: int,
        kline_interval: str,
        horizons: Sequence[HoldingPeriod] | None = None,
    ) -> list[tuple[int, int, int]]:
        """计算三折固定滚动验证的左闭右开边界（40%/50%/60% -> 50%/60%/70%）。"""
        global_max_step = FullPipelineEvaluator.global_purge_steps(kline_interval, horizons=horizons)
        return [
            (int(total_bars * fit_ratio), int(total_bars * fit_ratio) + global_max_step, int(total_bars * end_ratio))
            for fit_ratio, end_ratio in cls._FOLD_SPLIT_RATIOS
        ]

    @classmethod
    def evaluate_holdout_gates(
        cls,
        *,
        e11: AblationMetricRow,
        e00: AblationMetricRow,
        e01: AblationMetricRow,
        baseline_e11: AblationMetricRow,
        stress_results: Sequence[StressTestResult] | None = None,
    ) -> list[str]:
        """校验留出集及压力场景全部准入门槛，返回未通过原因列表（空列表表示通过）。"""
        failure_reasons: list[str] = []
        if not (
            cls._row_metrics_finite(e11)
            and cls._row_metrics_finite(baseline_e11)
            and cls._row_metrics_finite(e00)
            and cls._row_metrics_finite(e01)
        ):
            failure_reasons.append("留出集绩效指标包含非有限数值")
        if e11.trade_count < cls._MIN_HOLDOUT_TRADES:
            failure_reasons.append(
                f"留出集 E11 往返交易笔数仅 {e11.trade_count} 笔，低于最低要求 {cls._MIN_HOLDOUT_TRADES} 笔"
            )
        if e11.total_net_return_pct <= 0.0:
            failure_reasons.append(f"留出集 E11 扣费净收益为 {e11.total_net_return_pct:+.2f}%，未达到正收益要求")
        if e11.realized_net_pnl_cny is not None and e11.realized_net_pnl_cny <= 0.0:
            failure_reasons.append(
                f"留出集 E11 已实现扣费净利润为 {e11.realized_net_pnl_cny:+.2f} 元，未严格跑赢现金基准"
            )
        if e11.total_net_return_pct <= baseline_e11.total_net_return_pct:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"未超过内置默认 E11 ({baseline_e11.total_net_return_pct:+.2f}%)"
            )
        if (
            e11.realized_net_pnl_cny is not None
            and baseline_e11.realized_net_pnl_cny is not None
            and e11.realized_net_pnl_cny <= baseline_e11.realized_net_pnl_cny
        ):
            failure_reasons.append(
                f"留出集 E11 已实现扣费净利润 {e11.realized_net_pnl_cny:+.2f} 元 "
                f"未超过内置默认 E11 ({baseline_e11.realized_net_pnl_cny:+.2f} 元)"
            )
        if e11.total_net_return_pct < e00.total_net_return_pct:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"低于买入持有 E00 ({e00.total_net_return_pct:+.2f}%)"
            )
        if e11.total_net_return_pct < e01.total_net_return_pct:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"低于表格动量基线 E01 ({e01.total_net_return_pct:+.2f}%)"
            )
        if e11.max_drawdown_pct > baseline_e11.max_drawdown_pct:
            failure_reasons.append(
                f"留出集 E11 最大回撤 {e11.max_drawdown_pct:.2f}% "
                f"高于内置默认 E11 ({baseline_e11.max_drawdown_pct:.2f}%)"
            )
        base_has_exposure = (
            baseline_e11.trade_count > 0
            or (baseline_e11.turnover_ratio is not None and baseline_e11.turnover_ratio > 0.0)
            or baseline_e11.open_positions_at_boundary > 0
        )
        if (
            base_has_exposure
            and e11.turnover_ratio is not None
            and baseline_e11.turnover_ratio is not None
            and e11.turnover_ratio > baseline_e11.turnover_ratio
        ):
            failure_reasons.append(
                f"留出集 E11 换手率 {e11.turnover_ratio:.4f} 高于内置默认 E11 ({baseline_e11.turnover_ratio:.4f})"
            )
        if (
            e11.daily_sharpe_ratio is not None
            and baseline_e11.daily_sharpe_ratio is not None
            and e11.daily_sharpe_ratio < baseline_e11.daily_sharpe_ratio
        ):
            failure_reasons.append(
                f"留出集 E11 交易日夏普 {e11.daily_sharpe_ratio:.4f} "
                f"低于内置默认 E11 ({baseline_e11.daily_sharpe_ratio:.4f})"
            )
        if e11.open_positions_at_boundary > 0 or not e11.execution_accepted:
            failure_reasons.append(
                f"留出集 E11 期末存在未平仓持仓（open_positions_at_boundary={e11.open_positions_at_boundary}，"
                f"ending_grams={e11.ending_grams:.4f}g），禁止通过执行验收"
            )
        if stress_results:
            for stress in stress_results:
                if not stress.passed:
                    failure_reasons.extend(f"[{stress.scenario_name}] {r}" for r in stress.failure_reasons)
        return failure_reasons

    @classmethod
    def evaluate_intraday_holdout_gates(
        cls,
        *,
        e11: AblationMetricRow,
        e01: AblationMetricRow,
        baseline_e11: AblationMetricRow,
        cash_baseline: AblationMetricRow,
        stress_results: Sequence[StressTestResult],
        min_holdout_trades: int = 15,
        min_holdout_trade_days: int = 10,
        max_drawdown_budget_pct: float = 5.0,
    ) -> list[str]:
        """校验日内留出集与压力场景的全部准入门槛，返回未通过原因列表。"""
        failure_reasons: list[str] = []
        if not (
            cls._row_metrics_finite(e11)
            and cls._row_metrics_finite(baseline_e11)
            and cls._row_metrics_finite(e01)
            and cls._row_metrics_finite(cash_baseline)
        ):
            failure_reasons.append("留出集绩效指标包含非有限数值")
        if not e11.execution_accepted or e11.open_positions_at_boundary > 0:
            failure_reasons.append(f"留出集存在日内边界未平仓（{e11.open_positions_at_boundary} 次），执行验收失败")
        if e11.trade_count < min_holdout_trades:
            failure_reasons.append(
                f"留出集 E11 往返交易笔数仅 {e11.trade_count} 笔，低于最低门槛 {min_holdout_trades} 笔"
            )
        if e11.active_trade_days < min_holdout_trade_days:
            failure_reasons.append(
                f"留出集 E11 活跃交易日仅 {e11.active_trade_days} 日，低于最低门槛 {min_holdout_trade_days} 日"
            )
        realized_pnl = e11.realized_net_pnl_cny if e11.realized_net_pnl_cny is not None else e11.total_net_return_pct
        if realized_pnl <= 0.0 or e11.total_net_return_pct <= 0.0:
            failure_reasons.append(
                f"留出集 E11 已实现扣费净利润 {realized_pnl:+.2f} 元"
                f"（{e11.total_net_return_pct:+.2f}%），未达到正收益要求"
            )
        best_bench_ret = max(
            baseline_e11.total_net_return_pct, e01.total_net_return_pct, cash_baseline.total_net_return_pct
        )
        if e11.total_net_return_pct <= best_bench_ret:
            failure_reasons.append(
                f"留出集 E11 扣费净收益 {e11.total_net_return_pct:+.2f}% "
                f"未严格超过同口径基线最佳值 ({best_bench_ret:+.2f}%)"
            )
        if e11.max_drawdown_pct > max_drawdown_budget_pct:
            failure_reasons.append(
                f"留出集 E11 最大回撤 {e11.max_drawdown_pct:.2f}% 超过风险预算 {max_drawdown_budget_pct:.2f}%"
            )
        # 若策略基线有实际成交，则回撤不得高于有效策略基线；若无成交则仅按既有风险预算约束
        active_baseline_mdds = [row.max_drawdown_pct for row in (baseline_e11, e01) if row.trade_count > 0]
        if active_baseline_mdds:
            max_active_mdd = max(active_baseline_mdds)
            if e11.max_drawdown_pct > max_active_mdd:
                failure_reasons.append(
                    f"留出集 E11 最大回撤 {e11.max_drawdown_pct:.2f}% 高于有效策略基线最大回撤 ({max_active_mdd:.2f}%)"
                )
        for stress in stress_results:
            if not stress.passed:
                failure_reasons.extend(f"[{stress.scenario_name}] {r}" for r in stress.failure_reasons)
        return failure_reasons

    @classmethod
    def validate_recommended_report(cls, report: FullPipelineSearchReport) -> None:
        """对推荐报告执行完整验收核验（版本、作用域、三折边界与排序、留出边界与绩效门槛）。"""
        run_id = report.run_id
        if report.intraday_mode:
            raise ValueError(f"搜索报告 {run_id} 为日内研究报告，禁止作为线上预设配置加载")
        if report.schema_version != FullPipelineSearchReport.SCHEMA_VERSION:
            raise ValueError(
                f"搜索报告 {run_id} 版本不受支持：{report.schema_version!r}，"
                f"期望 {FullPipelineSearchReport.SCHEMA_VERSION!r}"
            )
        if (
            report.status != "recommended"
            or report.holdout is None
            or not report.holdout.passed
            or report.recommended_params is None
        ):
            raise ValueError(f"搜索报告 {run_id} 未通过留出集验收，禁止配置为研究默认参数")
        if (
            report.data_evidence is None
            or report.data_evidence.total_bars <= 0
            or len(report.data_evidence.data_hash) != 64
        ):
            raise ValueError(f"搜索报告 {run_id} 缺少有效的快照数据证据")
        expected_policy = FullPipelineEvaluator.execution_time_policy_for(report.kline_source, report.kline_interval)
        if report.data_evidence.execution_time_policy != expected_policy:
            raise ValueError(
                f"搜索报告 {run_id} 执行时间口径 {report.data_evidence.execution_time_policy!r} "
                f"与当前要求 {expected_policy!r} 不一致"
            )
        if not report.selected_candidate_id:
            raise ValueError(f"搜索报告 {run_id} 缺少冻结首选候选标识")
        if report.holdout.candidate_id != report.selected_candidate_id:
            raise ValueError(
                f"搜索报告 {run_id} 留出结果候选 {report.holdout.candidate_id!r} "
                f"与冻结首选 {report.selected_candidate_id!r} 不一致"
            )

        matched_candidates = [c for c in report.candidates if c.candidate_id == report.selected_candidate_id]
        if len(matched_candidates) != 1 or not matched_candidates[0].qualified:
            raise ValueError(f"搜索报告 {run_id} 缺少唯一合格冻结候选 {report.selected_candidate_id!r}")
        selected = matched_candidates[0]
        if selected.params.model_dump(mode="json") != report.recommended_params.model_dump(mode="json"):
            raise ValueError(f"搜索报告 {run_id} 推荐参数与冻结候选参数不一致")

        top_scope = (
            report.instrument_id,
            report.kline_product,
            report.kline_interval,
            report.kline_source,
            report.as_of.astimezone(UTC),
        )
        ev = report.data_evidence
        ev_scope = (ev.instrument_id, ev.kline_product, ev.kline_interval, ev.kline_source, ev.as_of.astimezone(UTC))
        rec = report.recommended_params
        rec_as_of = rec.as_of.astimezone(UTC) if rec.as_of is not None else None
        rec_scope = (rec.instrument_id, rec.kline_product, rec.kline_interval, rec.kline_source, rec_as_of)
        if ev_scope != top_scope or rec_scope != top_scope:
            raise ValueError(f"搜索报告 {run_id} 内部作用域、数据证据或推荐参数口径不一致")

        expected_folds = cls.compute_validation_fold_ranges(
            total_bars=ev.total_bars,
            kline_interval=report.kline_interval,
            horizons=report.candidate_horizons,
        )
        if len(selected.folds) != len(expected_folds):
            raise ValueError(f"搜索报告 {run_id} 冻结候选缺少完整的三折验证记录")
        fold_returns: list[float] = []
        fold_mdds: list[float] = []
        for idx, (fold, expected_bounds) in enumerate(zip(selected.folds, expected_folds, strict=True)):
            actual_bounds = (fold.fit_end, fold.test_start, fold.test_end)
            if actual_bounds != expected_bounds:
                raise ValueError(
                    f"搜索报告 {run_id} 第 {idx + 1} 折边界 {actual_bounds} 与预期 {expected_bounds} 不一致"
                )
            if not fold.valid or fold.e11 is None or not cls._row_metrics_finite(fold.e11):
                raise ValueError(f"搜索报告 {run_id} 第 {idx + 1} 折 E11 指标无效或非有限")
            if fold.e11.trade_count < 1:
                raise ValueError(f"搜索报告 {run_id} 第 {idx + 1} 折往返交易次数不足 1 笔")
            fold_returns.append(fold.e11.total_net_return_pct)
            fold_mdds.append(fold.e11.max_drawdown_pct)
        recomputed_median = round(float(statistics.median(fold_returns)), 4)
        recomputed_mdd = round(max(fold_mdds), 4)
        if selected.median_e11_return_pct is None or not math.isclose(
            selected.median_e11_return_pct, recomputed_median, abs_tol=1e-4
        ):
            raise ValueError(f"搜索报告 {run_id} 冻结候选中位数收益与逐折记录不一致")
        if selected.worst_fold_max_drawdown_pct is None or not math.isclose(
            selected.worst_fold_max_drawdown_pct, recomputed_mdd, abs_tol=1e-4
        ):
            raise ValueError(f"搜索报告 {run_id} 冻结候选最差回撤与逐折记录不一致")
        top_ranked = cls._pick_best_qualified(report.candidates)
        if top_ranked is None or top_ranked.candidate_id != selected.candidate_id:
            raise ValueError(f"搜索报告 {run_id} 冻结候选并非验证排序第一名")

        expected_holdout = FullPipelineEvaluator.compute_holdout_split(
            total_bars=ev.total_bars,
            kline_interval=report.kline_interval,
            horizons=report.candidate_horizons,
        )
        actual_holdout = (report.holdout.fit_end, report.holdout.test_start, report.holdout.test_end)
        if actual_holdout != expected_holdout:
            raise ValueError(f"搜索报告 {run_id} 留出集边界 {actual_holdout} 与预期 {expected_holdout} 不一致")
        if report.holdout.baseline_e11 is None:
            raise ValueError(f"搜索报告 {run_id} 留出结果缺少内置默认 E11 对照指标")
        code_map: dict[str, AblationMetricRow] = {}
        for row in report.holdout.candidate_ablations:
            if row.experiment_code in code_map:
                raise ValueError(f"搜索报告 {run_id} 留出消融指标存在重复代号：{row.experiment_code}")
            code_map[row.experiment_code] = row
        for required_code in ("E00", "E01", "E11"):
            if required_code not in code_map:
                raise ValueError(f"搜索报告 {run_id} 留出结果缺少必需消融指标 {required_code}")
        gate_failures = cls.evaluate_holdout_gates(
            e11=code_map["E11"],
            e00=code_map["E00"],
            e01=code_map["E01"],
            baseline_e11=report.holdout.baseline_e11,
            stress_results=report.holdout.stress_results,
        )
        if gate_failures:
            raise ValueError(f"搜索报告 {run_id} 未满足留出集验收门槛：{'；'.join(gate_failures)}")

    def preflight(self, request: FullPipelineSearchRequest) -> IntradayPreflightReport:
        """只读预检数据覆盖、合格交易日、拟用三折及留出边界、最早底座截止与缺项（不加载权重、不读取留出绩效、不消耗窗口）。"""
        resolved_product = FullPipelineEvaluator.resolve_kline_product(request.instrument_id, request.kline_product)
        as_of_utc = request.as_of.astimezone(UTC)
        try:
            prepared = self._prepare_intraday_frozen_inputs(
                request,
                resolved_product=resolved_product,
                as_of_utc=as_of_utc,
                read_only=True,
            )
        except ValueError as exc:
            return IntradayPreflightReport(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                execution_mode=request.execution_mode,
                enable_base_models=bool(request.enable_base_models),
                min_trading_days_required=request.min_trading_days,
                ready=False,
                missing_items=[str(exc)],
            )

        bars = prepared.snapshot.bars
        h_fit_end, h_test_start, h_test_end, h_start_date, h_end_date = prepared.holdout_split
        fold_boundaries: list[dict[str, Any]] = []
        for idx, (fit_end, test_start, test_end, val_days) in enumerate(prepared.fold_ranges):
            fold_boundaries.append(
                {
                    "fold_index": idx,
                    "fit_end": fit_end,
                    "test_start": test_start,
                    "test_end": test_end,
                    "val_days": val_days,
                    "test_start_time": (
                        FullPipelineEvaluator.bar_time_utc(bars[test_start]).isoformat()
                        if 0 <= test_start < len(bars)
                        else None
                    ),
                    "test_end_time": (
                        FullPipelineEvaluator.bar_time_utc(bars[test_end - 1]).isoformat()
                        if 0 < test_end <= len(bars)
                        else None
                    ),
                }
            )
        holdout_boundary: dict[str, Any] | None = {
            "fit_end": h_fit_end,
            "test_start": h_test_start,
            "test_end": h_test_end,
            "start_date": h_start_date or None,
            "end_date": h_end_date or None,
        }
        return IntradayPreflightReport(
            instrument_id=request.instrument_id,
            kline_product=resolved_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            execution_mode=request.execution_mode,
            enable_base_models=bool(request.enable_base_models),
            total_bars=len(bars),
            trading_days_count=len(prepared.day_groups),
            min_trading_days_required=request.min_trading_days,
            fold_boundaries=fold_boundaries,
            holdout_boundary=holdout_boundary,
            earliest_allowed_base_cutoff=prepared.earliest_cutoff,
            estimated_anchor_count=prepared.estimated_anchor_count,
            warmup_bar_count=prepared.warmup_bar_count,
            quote_product_code=request.quote_product_code,
            quote_source_id=request.quote_source_id,
            snapshot_id=prepared.snapshot_id,
            authorized_mapping_digest=prepared.authorized_mapping_digest,
            quote_count=len(prepared.v1_quotes) if prepared.v1_quotes is not None else 0,
            quote_hash=prepared.quote_hash,
            quote_coverage_gaps=list(prepared.quote_coverage_gaps),
            product_config_version=prepared.snapshot.evidence.product_config_version,
            calendar_version=prepared.snapshot.calendar_version,
            input_fingerprint=prepared.input_fingerprint,
            request_fingerprint=prepared.request_fingerprint,
            evaluation_status=prepared.evaluation_status,
            matched_run_id=prepared.matched_run_id,
            excluded_trading_days=dict(prepared.excluded_trading_days),
            frozen_base_models=prepared.frozen_evidence,
            ready=not prepared.precheck_errors,
            missing_items=list(prepared.precheck_errors),
        )

    def search(
        self,
        request: FullPipelineSearchRequest,
        *,
        shared_base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
        frozen_base_models: SelectedBaseModels | None = None,
        frozen_base_evidence: FrozenBaseModelEvidence | None = None,
        fold_base_models: Sequence[SelectedBaseModels | None] | None = None,
        skip_holdout: bool = False,
        frozen_bars: Sequence[KLineBar] | None = None,
        frozen_fee_rule: FeeRule | None = None,
        frozen_fold_ranges: Sequence[tuple[int, int, int]] | None = None,
        frozen_holdout_split: tuple[int, int, int] | None = None,
        frozen_snapshot_evidence: FullPipelineSnapshotEvidence | None = None,
        session_calendar: Any | None = None,
        news_engine: Any | None = None,
        daily_loss_trigger_pct: float | None = None,
        weekly_loss_trigger_pct: float | None = None,
    ) -> FullPipelineSearchReport:
        """执行分阶段滚动验证参数搜索并完成独立留出集单次验收。

        当传入 frozen_bars 与 frozen_fold_ranges 时，严格复用已冻结的行情窗口、
        费率与折边界，禁止重新加载全库或重切折。
        """
        now = datetime.now(UTC)
        run_id = f"fsearch_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        resolved_product = FullPipelineEvaluator.resolve_kline_product(request.instrument_id, request.kline_product)
        as_of_utc = request.as_of.astimezone(UTC)
        if request.intraday_mode:
            return self._search_intraday(
                request,
                run_id=run_id,
                now=now,
                resolved_product=resolved_product,
                as_of_utc=as_of_utc,
                shared_base_factor_cache=shared_base_factor_cache,
            )
        baseline_params = self._build_baseline_params(
            request,
            kline_product=resolved_product,
            as_of_utc=as_of_utc,
            frozen_models=frozen_base_models,
        )

        candidate_horizons_list = list(request.candidate_horizons) if request.candidate_horizons else None
        if frozen_bars is not None:
            bars = list(frozen_bars)
            resolved_fee_rule = frozen_fee_rule or FeeRule()
            resolved_evidence = frozen_snapshot_evidence or FullPipelineSnapshotEvidence(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                total_bars=len(bars),
                first_bar_time=FullPipelineEvaluator.bar_time_utc(bars[0]) if bars else None,
                last_bar_time=FullPipelineEvaluator.bar_time_utc(bars[-1]) if bars else None,
                data_hash=FullPipelineEvaluator.compute_bars_hash(bars, include_exec_open_time=False),
                product_config_version="frozen_swing_input",
                buy_fee_rate=resolved_fee_rule.buy_fee_rate,
                sell_fee_rate=resolved_fee_rule.sell_fee_rate,
                spread_pct=request.spread_pct,
                other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            )
        else:
            try:
                snapshot = self._evaluator.load_strict_snapshot(
                    instrument_id=request.instrument_id,
                    kline_product=resolved_product,
                    kline_interval=request.kline_interval,
                    kline_source=request.kline_source,
                    as_of=as_of_utc,
                    spread_pct=request.spread_pct,
                    other_instruments_exposure_cny=request.other_instruments_exposure_cny,
                )
            except ValueError as exc:
                return FullPipelineSearchReport(
                    run_id=run_id,
                    status="insufficient_data",
                    instrument_id=request.instrument_id,
                    kline_product=resolved_product,
                    kline_interval=request.kline_interval,
                    kline_source=request.kline_source,
                    as_of=as_of_utc,
                    seed=request.seed,
                    candidate_horizons=candidate_horizons_list,
                    data_evidence=None,
                    baseline_params=baseline_params,
                    failure_reasons=[str(exc)],
                    executed_at=now,
                )
            bars = snapshot.bars
            resolved_fee_rule = snapshot.fee_rule
            resolved_evidence = snapshot.evidence

        horizon_sets = self._horizon_candidates_for_interval(request.kline_interval, request.candidate_horizons)
        global_max_step = FullPipelineEvaluator.global_purge_steps(
            request.kline_interval,
            horizons=request.candidate_horizons,
        )

        # 校验三折固定切分（优先严格复用冻结折边界，未提供时按比例切分）与独立留出集边界
        total_bars = len(bars)
        fold_ranges: list[tuple[int, int, int]] = []
        split_errors: list[str] = []
        if frozen_fold_ranges is not None:
            for idx, (fit_end, test_start, val_end) in enumerate(frozen_fold_ranges):
                if fit_end < self._MIN_FIT_BARS:
                    split_errors.append(f"第 {idx + 1} 折训练长度 {fit_end} 不足最低要求 {self._MIN_FIT_BARS}")
                if test_start >= val_end - 1 or val_end > total_bars:
                    split_errors.append(
                        f"第 {idx + 1} 折冻结边界越界（fit_end={fit_end}, test_start={test_start}, "
                        f"val_end={val_end}, total={total_bars}）"
                    )
                fold_ranges.append((int(fit_end), int(test_start), int(val_end)))
        else:
            for idx, (fit_ratio, end_ratio) in enumerate(self._FOLD_SPLIT_RATIOS):
                fit_end = int(total_bars * fit_ratio)
                val_end = int(total_bars * end_ratio)
                test_start = fit_end + global_max_step
                if fit_end < self._MIN_FIT_BARS:
                    split_errors.append(f"第 {idx + 1} 折训练长度 {fit_end} 不足最低要求 {self._MIN_FIT_BARS}")
                if test_start >= val_end - 1:
                    split_errors.append(
                        f"第 {idx + 1} 折隔离后验证窗口不足"
                        f"（fit_end={fit_end}, purge={global_max_step}, val_end={val_end}）"
                    )
                fold_ranges.append((fit_end, test_start, val_end))

        if frozen_holdout_split is not None:
            holdout_fit_end, holdout_test_start, holdout_test_end = (
                int(frozen_holdout_split[0]),
                int(frozen_holdout_split[1]),
                int(frozen_holdout_split[2]),
            )
        else:
            holdout_fit_end, holdout_test_start, holdout_test_end = FullPipelineEvaluator.compute_holdout_split(
                total_bars=total_bars,
                kline_interval=request.kline_interval,
                horizons=request.candidate_horizons,
            )
        if not skip_holdout and (holdout_fit_end < self._MIN_FIT_BARS or holdout_test_start >= holdout_test_end - 1):
            split_errors.append(
                f"留出集样本不足（total={total_bars}, fit_end={holdout_fit_end}, purge={global_max_step}）"
            )

        if split_errors:
            return FullPipelineSearchReport(
                run_id=run_id,
                status="insufficient_data",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                candidate_horizons=candidate_horizons_list,
                data_evidence=resolved_evidence,
                baseline_params=baseline_params,
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                failure_reasons=split_errors,
                executed_at=now,
            )

        # 若启用通用底座，冻结单一合规 TimesFM / Kronos 版本对并按折校验 PIT 截止时间，供全部候选与四盘型复用
        resolved_frozen_models = frozen_base_models
        resolved_frozen_evidence = frozen_base_evidence
        need_bases = bool(request.enable_base_models) and request.base_factor_group != "tabular_only"
        if need_bases and resolved_frozen_models is None and self._evaluator.has_base_model_services:
            earliest_cutoff = FullPipelineEvaluator.earliest_factor_anchor_cutoff(
                bars,
                stride=request.base_factor_stride,
                earliest_train_start_idx=10,
                min_context=1,
                end_idx=holdout_test_end,
            )
            if earliest_cutoff is not None:
                try:
                    resolved_frozen_models = self._evaluator.select_frozen_base_models(
                        cutoff=earliest_cutoff,
                        kline_interval=request.kline_interval,
                        require_interval_evidence=request.require_interval_training_evidence,
                    )
                    spec = BaseModelSelector.build_spec(
                        resolved_frozen_models,
                        kronos_sample_count=request.kronos_sample_count,
                        stride=request.base_factor_stride,
                        seed=request.seed,
                    )
                    resolved_frozen_evidence = BaseModelSelector.build_frozen_evidence(
                        resolved_frozen_models,
                        spec,
                        earliest_required_cutoff=earliest_cutoff,
                        require_interval_training_evidence=request.require_interval_training_evidence,
                    )
                    baseline_params = self._build_baseline_params(
                        request,
                        kline_product=resolved_product,
                        as_of_utc=as_of_utc,
                        frozen_models=resolved_frozen_models,
                    )
                except BaseModelUnavailableError as exc:
                    return FullPipelineSearchReport(
                        run_id=run_id,
                        status="insufficient_data",
                        instrument_id=request.instrument_id,
                        kline_product=resolved_product,
                        kline_interval=request.kline_interval,
                        kline_source=request.kline_source,
                        as_of=as_of_utc,
                        seed=request.seed,
                        candidate_horizons=candidate_horizons_list,
                        data_evidence=resolved_evidence,
                        baseline_params=baseline_params,
                        session_mode=request.session_mode,
                        session_ablation=request.session_ablation,
                        failure_reasons=[f"通用底座不可用（最早锚点截止 {earliest_cutoff.isoformat()}）：{exc}"],
                        executed_at=now,
                    )

        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] = (
            shared_base_factor_cache if shared_base_factor_cache is not None else {}
        )
        evaluated: list[FullPipelineCandidateResult] = []
        seen_fingerprints: set[tuple[Any, ...]] = set()
        generation_counter = 0

        def _eval_batch(
            stage_name: str,
            proposals: Sequence[FullPipelineExperimentRequest],
            *,
            budget_cap: int | None = None,
        ) -> None:
            nonlocal generation_counter
            effective_cap = (
                min(request.max_candidates, budget_cap) if budget_cap is not None else request.max_candidates
            )
            for proposal in proposals:
                if len(evaluated) >= effective_cap:
                    break
                fp = self._param_fingerprint(proposal)
                if fp in seen_fingerprints:
                    continue
                seen_fingerprints.add(fp)
                generation_counter += 1
                cand_id = f"cand_{generation_counter:02d}"
                res = self._evaluate_candidate_on_folds(
                    candidate_id=cand_id,
                    stage=stage_name,
                    generation_order=generation_counter,
                    params=proposal,
                    bars=bars,
                    fee_rule=resolved_fee_rule,
                    fold_ranges=fold_ranges,
                    seed=request.seed,
                    prediction_cache=prediction_cache,
                    frozen_base_models=resolved_frozen_models,
                    base_factor_cache=base_factor_cache
                    if (resolved_frozen_models is not None or fold_base_models)
                    else None,
                    fold_base_models=fold_base_models,
                    session_calendar=session_calendar,
                    news_engine=news_engine,
                    daily_loss_trigger_pct=daily_loss_trigger_pct,
                    weekly_loss_trigger_pct=weekly_loss_trigger_pct,
                )
                evaluated.append(res)

        def _current_anchor() -> FullPipelineExperimentRequest:
            best = self._pick_best_qualified(evaluated)
            return best.params if best is not None else baseline_params

        # 阶段 1a：HMM 开关与状态数（多周期波段先探针关闭与默认 3 态，仅 HMM 胜出时再扩展 2/4 态）
        if len(horizon_sets) >= 5:
            _eval_batch(
                "stage1_hmm",
                [
                    baseline_params.model_copy(update={"enable_hmm": False, "hmm_n_states": 3}),
                    baseline_params.model_copy(update={"enable_hmm": True, "hmm_n_states": 3}),
                ],
            )
            hmm_probe_best = self._pick_best_qualified(evaluated)
            if hmm_probe_best is not None and hmm_probe_best.params.enable_hmm:
                _eval_batch(
                    "stage1_hmm",
                    [
                        baseline_params.model_copy(update={"enable_hmm": True, "hmm_n_states": 2}),
                        baseline_params.model_copy(update={"enable_hmm": True, "hmm_n_states": 4}),
                    ],
                )
        else:
            _eval_batch(
                "stage1_hmm",
                [
                    baseline_params.model_copy(update={"enable_hmm": enable_hmm, "hmm_n_states": n_states})
                    for enable_hmm, n_states in self._HMM_CANDIDATES
                ],
            )
        if self._pick_best_qualified(evaluated) is None:
            _eval_batch(
                "stage1_signal_calibration",
                [
                    baseline_params.model_copy(
                        update={
                            "enable_hmm": False,
                            "lambda_downside": 0.0,
                            "lambda_uncertainty": 0.0,
                            "hmm_entry_penalty": 0.0,
                        }
                    ),
                    baseline_params.model_copy(
                        update={
                            "enable_hmm": True,
                            "hmm_n_states": 3,
                            "lambda_downside": 0.0,
                            "lambda_uncertainty": 0.0,
                            "hmm_entry_penalty": 0.0,
                        }
                    ),
                ],
            )

        # 阶段 1b：持有期组合（若阶段 1a 默认严格惩罚下无合格候选，改用零惩罚校准锚点搜索全部候选周期）
        anchor_1b = _current_anchor()
        if self._pick_best_qualified(evaluated) is None:
            anchor_1b = baseline_params.model_copy(
                update={
                    "enable_hmm": False,
                    "lambda_downside": 0.0,
                    "lambda_uncertainty": 0.0,
                    "hmm_entry_penalty": 0.0,
                }
            )
        _eval_batch(
            "stage1_horizons",
            [anchor_1b.model_copy(update={"horizons": list(h_tuple)}) for h_tuple in horizon_sets],
        )

        # 阶段 2：融合 LightGBM 训练参数与样本滚动窗口/半衰期衰减
        anchor_2 = _current_anchor()
        stage2_proposals: list[FullPipelineExperimentRequest] = [
            *(
                anchor_2.model_copy(update={"num_boost_round": rounds, "learning_rate": lr})
                for rounds, lr in self._LGB_CANDIDATES
            ),
            *(
                anchor_2.model_copy(update={"training_lookback_bars": lb, "training_half_life_samples": hl})
                for lb, hl in self._swing_lookback_candidates_for_interval(request.kline_interval)
            ),
        ]
        _eval_batch("stage2_fusion_lgb", stage2_proposals)

        # 阶段 3：多周期仲裁、防御门控与进出场信号参数（为阶段 4 预留固定预算避免止盈止损与仓位被截断）
        anchor_3 = _current_anchor()
        stage4_reserve = min(14, max(8, request.max_candidates // 4)) if request.max_candidates >= 16 else 0
        stage3_cap = max(len(evaluated), request.max_candidates - stage4_reserve)
        stage3_proposals: list[FullPipelineExperimentRequest] = [
            anchor_3.model_copy(
                update={
                    "regime_drawdown_gate_pct": 0.03,
                    "regime_drawdown_force_exit": True,
                    "regime_drawdown_reentry_ratio": 0.33,
                    "allow_horizon_rollover": True,
                }
            ),
            anchor_3.model_copy(
                update={
                    "regime_drawdown_gate_pct": 0.03,
                    "regime_drawdown_force_exit": True,
                    "regime_drawdown_reentry_ratio": 0.50,
                    "allow_horizon_rollover": True,
                }
            ),
            anchor_3.model_copy(
                update={
                    "regime_drawdown_gate_pct": 0.04,
                    "regime_drawdown_force_exit": True,
                    "regime_drawdown_reentry_ratio": 0.50,
                    "allow_horizon_rollover": True,
                }
            ),
            anchor_3.model_copy(update={"allow_horizon_rollover": True}),
            *(
                anchor_3.model_copy(update={"trend_ma_gate_days": val})
                for val in self._TREND_MA_GATE_DAYS_VALUES
                if val > 0
            ),
            *(
                anchor_3.model_copy(update={"regime_drawdown_gate_pct": val})
                for val in self._REGIME_DRAWDOWN_GATE_VALUES
                if val > 0.0
            ),
            *(
                anchor_3.model_copy(update={"vol_adaptive_threshold_scale": val})
                for val in self._VOL_ADAPTIVE_SCALE_VALUES
                if val > 0.0
            ),
            anchor_3.model_copy(update={"allow_horizon_rollover": True, "trend_ma_gate_days": 25}),
            anchor_3.model_copy(update={"allow_horizon_rollover": True, "regime_drawdown_gate_pct": 0.04}),
            anchor_3.model_copy(update={"vol_adaptive_threshold_scale": 1.0, "regime_drawdown_gate_pct": 0.04}),
            anchor_3.model_copy(update={"trend_ma_gate_days": 25, "include_macro_cross_factors": True}),
            anchor_3.model_copy(update={"include_macro_cross_factors": True}),
            anchor_3.model_copy(update={"lambda_downside": 0.0, "lambda_uncertainty": 0.0, "hmm_entry_penalty": 0.0}),
            anchor_3.model_copy(update={"lambda_downside": 0.1, "lambda_uncertainty": 0.1, "hmm_entry_penalty": 0.0}),
            *(anchor_3.model_copy(update={"lambda_downside": val}) for val in self._LAMBDA_DOWNSIDE_VALUES),
            *(anchor_3.model_copy(update={"lambda_uncertainty": val}) for val in self._LAMBDA_UNCERTAINTY_VALUES),
            *(anchor_3.model_copy(update={"entry_threshold": val}) for val in self._ENTRY_THRESHOLD_VALUES),
            *(anchor_3.model_copy(update={"exit_threshold": val}) for val in self._EXIT_THRESHOLD_VALUES),
            *(
                anchor_3.model_copy(update={"cost_deadband_multiplier": val})
                for val in self._COST_DEADBAND_MULTIPLIER_VALUES
                if val > 0.0
            ),
            anchor_3.model_copy(update={"entry_threshold": 0.001, "exit_threshold": -0.006}),
        ]
        if anchor_3.enable_hmm:
            stage3_proposals.extend(
                anchor_3.model_copy(update={"hmm_entry_penalty": val}) for val in self._HMM_PENALTY_VALUES
            )
            stage3_proposals.extend(
                anchor_3.model_copy(update={"hmm_switch_prob_threshold": val}) for val in self._HMM_SWITCH_VALUES
            )
        _eval_batch("stage3_arbitration_signal", stage3_proposals, budget_cap=stage3_cap)

        # 阶段 4：持仓冷却、动态止盈止损与组合敞口参数
        anchor_4 = _current_anchor()
        ts_values = (
            self._DAILY_ATR_TRAILING_STOP_VALUES
            if anchor_4.trailing_stop_vol_scale == "daily_atr"
            else self._TRAILING_STOP_VOL_MULT_VALUES
        )
        tp_values = (
            self._DAILY_ATR_TAKE_PROFIT_VALUES
            if anchor_4.trailing_stop_vol_scale == "daily_atr"
            else self._TAKE_PROFIT_VOL_MULT_VALUES
        )
        combo_ts, combo_tp = (2.0, 4.0) if anchor_4.trailing_stop_vol_scale == "daily_atr" else (2.5, 4.0)
        stage4_proposals: list[FullPipelineExperimentRequest] = [
            *(anchor_4.model_copy(update={"trailing_stop_vol_mult": val}) for val in ts_values if val > 0.0),
            *(anchor_4.model_copy(update={"take_profit_vol_mult": val}) for val in tp_values if val > 0.0),
            anchor_4.model_copy(update={"trailing_stop_vol_mult": combo_ts, "take_profit_vol_mult": combo_tp}),
            anchor_4.model_copy(update={"allow_horizon_rollover": True, "trailing_stop_vol_mult": combo_ts}),
            anchor_4.model_copy(update={"trailing_stop_vol_mult": 2.5, "cooldown_seconds": 259200.0}),
            *(anchor_4.model_copy(update={"cooldown_seconds": val}) for val in self._COOLDOWN_VALUES),
            *(
                [
                    anchor_4.model_copy(update={"proposed_position_pct": 0.65, "max_gold_exposure_pct": 0.75}),
                    anchor_4.model_copy(update={"proposed_position_pct": 0.80, "max_gold_exposure_pct": 0.85}),
                ]
                if (0.0 < anchor_4.regime_drawdown_gate_pct <= 0.035 and anchor_4.regime_drawdown_force_exit)
                else []
            ),
            *(anchor_4.model_copy(update={"proposed_position_pct": val}) for val in self._POSITION_VALUES),
            *(anchor_4.model_copy(update={"max_gold_exposure_pct": val}) for val in self._EXPOSURE_VALUES),
            anchor_4.model_copy(update={"proposed_position_pct": 0.40, "max_gold_exposure_pct": 0.45}),
        ]
        _eval_batch("stage4_state_portfolio", stage4_proposals)

        selected = self._pick_best_qualified(evaluated)
        companion_ask_bars = (
            self._evaluator.load_companion_ask_bars(
                product=resolved_product,
                interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
            )
            if request.session_mode is not None and hasattr(self._evaluator, "load_companion_ask_bars")
            else []
        )
        session_diag: SessionModeDiagnostics | None = (
            FullPipelineEvaluator.compute_session_diagnostics(
                bars=bars[holdout_test_start:holdout_test_end],
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                spread_pct=request.spread_pct,
                execution_mode=request.execution_mode,
                quotes=None,
                ask_bars=companion_ask_bars,
                max_quote_age_seconds=request.max_quote_age_seconds,
            )
            if request.session_mode is not None
            else None
        )
        if selected is None:
            observed_coverage = next(
                (entry.factor_coverage for entry in prediction_cache.values() if entry.factor_coverage),
                {},
            )
            updated_evidence = resolved_evidence.model_copy(update={"factor_coverage": observed_coverage})
            return FullPipelineSearchReport(
                run_id=run_id,
                status="rejected",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                candidate_horizons=candidate_horizons_list,
                data_evidence=updated_evidence,
                baseline_params=baseline_params,
                candidates=evaluated,
                selected_candidate_id=None,
                recommended_params=None,
                holdout=None,
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                session_diagnostics=session_diag,
                frozen_base_models=resolved_frozen_evidence,
                failure_reasons=["三折滚动验证中无满足最低交易次数与有限指标要求的合格候选"],
                executed_at=now,
            )

        if skip_holdout:
            observed_coverage = next(
                (entry.factor_coverage for entry in prediction_cache.values() if entry.factor_coverage),
                {},
            )
            updated_evidence = resolved_evidence.model_copy(update={"factor_coverage": observed_coverage})
            return FullPipelineSearchReport(
                run_id=run_id,
                status="rejected",
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                seed=request.seed,
                candidate_horizons=candidate_horizons_list,
                data_evidence=updated_evidence,
                baseline_params=baseline_params,
                candidates=evaluated,
                selected_candidate_id=selected.candidate_id,
                recommended_params=selected.params,
                holdout=None,
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                session_diagnostics=session_diag,
                frozen_base_models=resolved_frozen_evidence,
                failure_reasons=["仅完成滚动验证与参数冻结，尚未执行留出集验收"],
                executed_at=now,
            )

        # 冻结首选，在独立 30% 留出集上仅执行一次验收评估
        holdout, coverage = self._evaluate_holdout_once(
            selected=selected,
            baseline_params=baseline_params,
            bars=bars,
            fee_rule=resolved_fee_rule,
            fit_end=holdout_fit_end,
            test_start=holdout_test_start,
            test_end=holdout_test_end,
            seed=request.seed,
            frozen_base_models=resolved_frozen_models,
            base_factor_cache=base_factor_cache if resolved_frozen_models is not None else None,
            session_calendar=session_calendar,
            news_engine=news_engine,
            daily_loss_trigger_pct=daily_loss_trigger_pct,
            weekly_loss_trigger_pct=weekly_loss_trigger_pct,
        )
        updated_evidence = resolved_evidence.model_copy(update={"factor_coverage": coverage})
        status = "recommended" if holdout.passed else "rejected"
        return FullPipelineSearchReport(
            run_id=run_id,
            status=status,
            instrument_id=request.instrument_id,
            kline_product=resolved_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            seed=request.seed,
            candidate_horizons=candidate_horizons_list,
            data_evidence=updated_evidence,
            baseline_params=baseline_params,
            candidates=evaluated,
            selected_candidate_id=selected.candidate_id,
            recommended_params=selected.params if holdout.passed else None,
            holdout=holdout,
            session_mode=request.session_mode,
            session_ablation=request.session_ablation,
            session_diagnostics=session_diag,
            frozen_base_models=resolved_frozen_evidence,
            failure_reasons=list(holdout.failure_reasons),
            executed_at=now,
        )

    def evaluate_frozen_multi_window_holdout(
        self,
        *,
        frozen_params: FullPipelineExperimentRequest,
        bars: Sequence[KLineBar],
        fee_rule: FeeRule,
        fit_end: int,
        test_start: int,
        test_end: int,
        baseline_params: FullPipelineExperimentRequest | None = None,
        candidate_id: str = "frozen",
        num_windows: int = 3,
        custom_windows: Sequence[tuple[str, int, int]] | None = None,
        bull_threshold_pct: float = 2.0,
        bear_threshold_pct: float = -2.0,
        seed: int = 42,
        frozen_base_models: SelectedBaseModels | None = None,
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
    ) -> MultiWindowHoldoutReport:
        """在多个非重叠按时间顺序留出子窗口上单次验收冻结参数并按牛/震荡/熊体制分解绩效。

        严格纪律：仅基于 `bars[:fit_end]` 拟合一次冻结模型并在每个非重叠子窗口执行单次前向回放，
        不在任何留出子窗口上重新搜索或调参。
        """
        if test_end <= test_start or test_end > len(bars):
            raise ValueError(f"无效的留出区间：test_start={test_start}, test_end={test_end}, total={len(bars)}")

        resolved_windows: list[tuple[str, int, int]] = []
        if custom_windows is not None:
            prev_end = test_start
            for label, w_start, w_end in custom_windows:
                if w_start < prev_end or w_end <= w_start or w_end > test_end:
                    raise ValueError(
                        f"非重叠留出子窗口非法：{label}=[{w_start}, {w_end})，"
                        f"须严格递增且位于 [{test_start}, {test_end}) 内"
                    )
                if w_end - w_start < 2:
                    raise ValueError(f"留出子窗口 {label} 长度不足 2 根 K 线")
                resolved_windows.append((label, w_start, w_end))
                prev_end = w_end
        else:
            if num_windows < 1:
                raise ValueError("num_windows 必须 >= 1")
            total_len = test_end - test_start
            if total_len < num_windows * 2:
                raise ValueError(f"留出长度 {total_len} 不足以切分为 {num_windows} 个非重叠子窗口")
            step = total_len // num_windows
            for idx in range(num_windows):
                w_start = test_start + idx * step
                w_end = test_end if idx == num_windows - 1 else test_start + (idx + 1) * step
                resolved_windows.append((f"holdout_w{idx + 1}", w_start, w_end))

        extra_kwargs: dict[str, Any] = {}
        eval_sig = inspect.signature(self._evaluator.evaluate_fold_with_diagnostics)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in eval_sig.parameters.values())
        if frozen_base_models is not None and (has_var_kw or "frozen_base_models" in eval_sig.parameters):
            extra_kwargs["frozen_base_models"] = frozen_base_models
        if base_factor_cache is not None and (has_var_kw or "base_factor_cache" in eval_sig.parameters):
            extra_kwargs["base_factor_cache"] = base_factor_cache
        if basis_bars is not None and (has_var_kw or "basis_bars" in eval_sig.parameters):
            extra_kwargs["basis_bars"] = basis_bars

        # 一次性基于 bars[:fit_end] 训练冻结模型并输出全留出区间预测，再在各非重叠子窗口独立净值重置回放
        full_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
        full_sink: list[FoldPredictionCacheEntry] = []
        if has_var_kw or "cache_entry_sink" in eval_sig.parameters:
            extra_kwargs["cache_entry_sink"] = full_sink
        self._evaluator.evaluate_fold_with_diagnostics(
            bars,
            frozen_params,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            seed=seed,
            fee_rule=fee_rule,
            prediction_cache=full_cache,
            ablation_codes=("E11",),
            **extra_kwargs,
        )
        frozen_entry = full_sink[0] if full_sink else next(iter(full_cache.values()))

        base_entry: FoldPredictionCacheEntry | None = None
        if baseline_params is not None:
            base_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] = {}
            base_sink: list[FoldPredictionCacheEntry] = []
            base_extra = dict(extra_kwargs)
            if has_var_kw or "cache_entry_sink" in eval_sig.parameters:
                base_extra["cache_entry_sink"] = base_sink
            self._evaluator.evaluate_fold_with_diagnostics(
                bars,
                baseline_params,
                fit_end=fit_end,
                test_start=test_start,
                test_end=test_end,
                seed=seed,
                fee_rule=fee_rule,
                prediction_cache=base_cache,
                ablation_codes=("E11",),
                **base_extra,
            )
            base_entry = base_sink[0] if base_sink else next(iter(base_cache.values()))

        window_results: list[HoldoutRegimeWindowResult] = []
        regime_buckets: dict[str, list[HoldoutRegimeWindowResult]] = {
            "bull": [],
            "sideways": [],
            "bear": [],
        }
        cash_row = AblationMetricRow(
            experiment_code="CASH",
            name="现金基准",
            backend="cash_benchmark",
            total_net_return_pct=0.0,
            sharpe_ratio=0.0,
            max_drawdown_pct=0.0,
            win_rate=0.0,
            trade_count=0,
            fee_drag_pct=0.0,
            blocked_by_state_or_risk=0,
            realized_net_pnl_cny=0.0,
            fee_cost_cny=0.0,
            slippage_cost_cny=0.0,
            turnover_ratio=0.0,
        )

        for w_idx, (label, w_start, w_end) in enumerate(resolved_windows):
            rel_start = w_start - test_start
            rel_end = w_end - test_start
            w_rows = FullPipelineEvaluator.evaluate_ablation_signals(
                bars=bars[:w_end],
                base_feats=frozen_entry.base_feats,
                hmm_test_states=frozen_entry.hmm_test_states,
                predictions_by_offset=frozen_entry.predictions_by_offset[rel_start:rel_end],
                request=frozen_params,
                fee_rule=fee_rule,
                test_start=w_start,
                test_end=w_end,
                strict_open_time=True,
                ablation_codes=("E00", "E11"),
            )
            by_code = {r.experiment_code: r for r in w_rows}
            w_e11 = by_code["E11"]
            w_e00 = by_code["E00"]

            w_base_e11: AblationMetricRow | None = None
            if baseline_params is not None and base_entry is not None:
                b_rows = FullPipelineEvaluator.evaluate_ablation_signals(
                    bars=bars[:w_end],
                    base_feats=base_entry.base_feats,
                    hmm_test_states=base_entry.hmm_test_states,
                    predictions_by_offset=base_entry.predictions_by_offset[rel_start:rel_end],
                    request=baseline_params,
                    fee_rule=fee_rule,
                    test_start=w_start,
                    test_end=w_end,
                    strict_open_time=True,
                    ablation_codes=("E11",),
                )
                w_base_e11 = next(r for r in b_rows if r.experiment_code == "E11")

            bh_ret = w_e00.total_net_return_pct
            regime: Literal["bull", "sideways", "bear"]
            if bh_ret >= bull_threshold_pct:
                regime = "bull"
            elif bh_ret <= bear_threshold_pct:
                regime = "bear"
            else:
                regime = "sideways"

            excess_vs_base = (
                round(w_e11.total_net_return_pct - w_base_e11.total_net_return_pct, 4) if w_base_e11 else 0.0
            )
            excess_vs_bh = round(w_e11.total_net_return_pct - bh_ret, 4)
            w_res = HoldoutRegimeWindowResult(
                window_index=w_idx,
                label=label,
                regime=regime,
                test_start=w_start,
                test_end=w_end,
                start_time=FullPipelineEvaluator.bar_time_utc(bars[w_start]),
                end_time=FullPipelineEvaluator.bar_time_utc(bars[w_end - 1]),
                bar_count=w_end - w_start,
                buy_and_hold_return_pct=bh_ret,
                e11=w_e11,
                baseline_e11=w_base_e11,
                cash_baseline=cash_row,
                excess_vs_baseline_pct=excess_vs_base,
                excess_vs_buy_hold_pct=excess_vs_bh,
            )
            window_results.append(w_res)
            regime_buckets[regime].append(w_res)

        regime_summary: dict[str, dict[str, float | int]] = {}
        for r_name, items in regime_buckets.items():
            if not items:
                continue
            regime_summary[r_name] = {
                "window_count": len(items),
                "mean_return_pct": round(statistics.fmean(it.e11.total_net_return_pct for it in items), 4),
                "mean_buy_hold_pct": round(statistics.fmean(it.buy_and_hold_return_pct for it in items), 4),
                "mean_excess_vs_baseline_pct": round(statistics.fmean(it.excess_vs_baseline_pct for it in items), 4),
                "mean_excess_vs_buy_hold_pct": round(statistics.fmean(it.excess_vs_buy_hold_pct for it in items), 4),
                "worst_drawdown_pct": round(max(it.e11.max_drawdown_pct for it in items), 4),
                "total_trades": sum(it.e11.trade_count for it in items),
            }

        overall_mean = (
            round(statistics.fmean(it.e11.total_net_return_pct for it in window_results), 4) if window_results else 0.0
        )
        overall_worst_dd = round(max(it.e11.max_drawdown_pct for it in window_results), 4) if window_results else 0.0
        total_trades = sum(it.e11.trade_count for it in window_results)

        return MultiWindowHoldoutReport(
            fit_end=fit_end,
            holdout_start=test_start,
            holdout_end=test_end,
            candidate_id=candidate_id,
            windows=window_results,
            regime_summary=regime_summary,
            overall_mean_return_pct=overall_mean,
            overall_worst_drawdown_pct=overall_worst_dd,
            total_trades=total_trades,
        )

    def search_four_modes(self, request: FullPipelineSearchRequest) -> MultiSessionSearchReport:
        """在统一快照、切分与执行成本下，独立搜索并冻结四种盘型（asia/europe/us/fused），同折共享通用底座。"""
        now = datetime.now(UTC)
        run_id = f"fsearch4m_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        resolved_product = FullPipelineEvaluator.resolve_kline_product(request.instrument_id, request.kline_product)
        as_of_utc = request.as_of.astimezone(UTC)

        # 四种盘型在同一验证折内共享同一套冻结通用底座版本、权重与锚点因子缓存
        shared_base_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] = {}
        frozen_models: SelectedBaseModels | None = None
        frozen_evidence: FrozenBaseModelEvidence | None = None
        need_bases = bool(request.enable_base_models) and request.base_factor_group != "tabular_only"
        if need_bases and not request.intraday_mode and self._evaluator.has_base_model_services:
            snapshot = self._evaluator.load_strict_snapshot(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                spread_pct=request.spread_pct,
                other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            )
            earliest_cutoff = FullPipelineEvaluator.earliest_factor_anchor_cutoff(
                snapshot.bars,
                stride=request.base_factor_stride,
                earliest_train_start_idx=10,
                min_context=1,
                end_idx=len(snapshot.bars),
            )
            if earliest_cutoff is not None:
                frozen_models = self._evaluator.select_frozen_base_models(
                    cutoff=earliest_cutoff,
                    kline_interval=request.kline_interval,
                    require_interval_evidence=request.require_interval_training_evidence,
                )
                spec = BaseModelSelector.build_spec(
                    frozen_models,
                    kronos_sample_count=request.kronos_sample_count,
                    stride=request.base_factor_stride,
                    seed=request.seed,
                )
                frozen_evidence = BaseModelSelector.build_frozen_evidence(
                    frozen_models,
                    spec,
                    earliest_required_cutoff=earliest_cutoff,
                    require_interval_training_evidence=request.require_interval_training_evidence,
                )

        # 第一步：在滚动验证集独立完成四盘型选参并全部冻结（此阶段绝不打开留出集）
        rolling_reports: dict[str, FullPipelineSearchReport] = {}
        rolling_selected: dict[SessionMode, FullPipelineCandidateResult] = {}
        for mode in (SessionMode.ASIA, SessionMode.EUROPE, SessionMode.US, SessionMode.FUSED):
            mode_req = request.model_copy(update={"session_mode": mode})
            if request.intraday_mode:
                report = self.search(
                    mode_req,
                    shared_base_factor_cache=shared_base_cache,
                    frozen_base_models=frozen_models,
                    frozen_base_evidence=frozen_evidence,
                )
                rolling_reports[mode.value] = report
            else:
                report = self.search(
                    mode_req,
                    shared_base_factor_cache=shared_base_cache,
                    frozen_base_models=frozen_models,
                    frozen_base_evidence=frozen_evidence,
                    skip_holdout=True,
                )
                rolling_reports[mode.value] = report
                if report.selected_candidate_id is not None:
                    matched = next(
                        (c for c in report.candidates if c.candidate_id == report.selected_candidate_id), None
                    )
                    if matched is not None and matched.qualified:
                        rolling_selected[mode] = matched
            if frozen_evidence is None and report.frozen_base_models is not None:
                frozen_evidence = report.frozen_base_models

        # 第二步：仅依据滚动验证集排序确定跨盘推荐顺序与 rolling_best_mode（禁止使用留出收益选盘）
        rolling_ranked_modes = sorted(
            rolling_selected.keys(),
            key=lambda m: self._rank_key(rolling_selected[m]),
        )
        rolling_best_mode: SessionMode | None = rolling_ranked_modes[0] if rolling_ranked_modes else None

        # 第三步：对已冻结的四盘型候选在同一留出集上执行单次验收
        mode_reports: dict[str, FullPipelineSearchReport] = {}
        if request.intraday_mode:
            mode_reports = rolling_reports
            intraday_ranked = sorted(
                (
                    (mode, next((c for c in rep.candidates if c.candidate_id == rep.selected_candidate_id), None))
                    for mode in (SessionMode.ASIA, SessionMode.EUROPE, SessionMode.US, SessionMode.FUSED)
                    for rep in (mode_reports[mode.value],)
                    if rep.selected_candidate_id is not None
                ),
                key=lambda item: self._intraday_rank_key(item[1]) if item[1] is not None else (1e18, 1e18, 10**9),
            )
            rolling_best_mode = intraday_ranked[0][0] if intraday_ranked else None
        else:
            snapshot_for_accept = self._evaluator.load_strict_snapshot(
                instrument_id=request.instrument_id,
                kline_product=resolved_product,
                kline_interval=request.kline_interval,
                kline_source=request.kline_source,
                as_of=as_of_utc,
                spread_pct=request.spread_pct,
                other_instruments_exposure_cny=request.other_instruments_exposure_cny,
            )
            holdout_fit_end, holdout_test_start, holdout_test_end = FullPipelineEvaluator.compute_holdout_split(
                total_bars=len(snapshot_for_accept.bars),
                kline_interval=request.kline_interval,
                horizons=request.candidate_horizons,
            )
            for mode in (SessionMode.ASIA, SessionMode.EUROPE, SessionMode.US, SessionMode.FUSED):
                r_rep = rolling_reports[mode.value]
                sel = rolling_selected.get(mode)
                if sel is None or r_rep.data_evidence is None:
                    mode_reports[mode.value] = r_rep
                    continue
                holdout, coverage = self._evaluate_holdout_once(
                    selected=sel,
                    baseline_params=r_rep.baseline_params,
                    bars=snapshot_for_accept.bars,
                    fee_rule=snapshot_for_accept.fee_rule,
                    fit_end=holdout_fit_end,
                    test_start=holdout_test_start,
                    test_end=holdout_test_end,
                    seed=request.seed,
                    frozen_base_models=frozen_models,
                    base_factor_cache=shared_base_cache if frozen_models is not None else None,
                )
                updated_ev = r_rep.data_evidence.model_copy(update={"factor_coverage": coverage})
                mode_reports[mode.value] = r_rep.model_copy(
                    update={
                        "status": "recommended" if holdout.passed else "rejected",
                        "data_evidence": updated_ev,
                        "recommended_params": sel.params if holdout.passed else None,
                        "holdout": holdout,
                        "failure_reasons": list(holdout.failure_reasons),
                    }
                )

        best_mode: SessionMode | None = (
            rolling_best_mode
            if rolling_best_mode is not None and mode_reports[rolling_best_mode.value].status == "recommended"
            else None
        )

        return MultiSessionSearchReport(
            run_id=run_id,
            instrument_id=request.instrument_id,
            kline_product=resolved_product,
            kline_interval=request.kline_interval,
            kline_source=request.kline_source,
            as_of=as_of_utc,
            enable_base_models=bool(request.enable_base_models),
            frozen_base_models=frozen_evidence,
            modes=mode_reports,
            rolling_best_mode=rolling_best_mode,
            best_mode=best_mode,
            executed_at=datetime.now(UTC),
        )
