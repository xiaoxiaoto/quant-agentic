"""全流程融合实验的固定快照校验、单折严格训练与扣费回放评估器。"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import tempfile
from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, ClassVar, Literal
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from src.agents.base_artifact import BaseArtifactError, BaseArtifactStore
from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import HMMRegimeState, ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import BaseFactorSpec
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.session import BasisReferenceBar
from src.contracts.enums.trading import (
    DataQualityState,
    HoldingPeriod,
    PositionState,
    SessionFactorAblation,
    SessionMode,
    TradeDirection,
    TradingSession,
)
from src.contracts.exceptions import BaseModelUnavailableError
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    AuthorizedSnapshotDeclaration,
    FullPipelineExperimentRequest,
    FullPipelineSnapshotEvidence,
    SessionDiagnosticsRow,
    SessionModeDiagnostics,
)
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.decision.position_state_machine import PositionStateMachine
from src.services.execution.intraday_replay import (
    IntradayIntent,
    IntradayReplayConfig,
    IntradayReplayEngine,
)
from src.services.market.cost_calculator import CostCalculator
from src.services.market.session_calendar import SessionCalendar
from src.services.market.session_windows import MarketSessionEngine
from src.services.prediction.base_model_factors import (
    BaseModelFactorService,
    BaseModelSelector,
    SelectedBaseModels,
)
from src.services.prediction.cross_market_factors import CrossMarketSwingFactorEngine
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.prediction.multi_window import MultiWindowFusion
from src.services.prediction.session_factors import SessionFactorEngine
from src.services.risk.news_risk import NewsRiskEngine
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)

BaseFactorHook = Callable[[Sequence[KLineBar], list[dict[str, float | None]], int, int], SelectedBaseModels | None]


@dataclass(frozen=True)
class FoldPredictionCacheEntry:
    """同快照、同折、同训练参数下的缓存预测产物，供下游信号与风控候选复用。"""

    base_feats: list[dict[str, float | None]]
    hmm_test_states: list[HMMRegimeState] | None
    predictions_by_offset: list[dict[HoldingPeriod, ModelPrediction]]
    degradation_ok: bool
    factor_coverage: dict[str, float]
    dropped_label_counts: dict[str, int] = field(default_factory=dict)
    valid_anchor_count: int = 0
    timesfm_valid_anchor_count: int = 0
    kronos_valid_anchor_count: int = 0
    warmup_bar_count: int = 0
    candidate_sample_count: int = 0


@dataclass(frozen=True)
class StrictSnapshotBundle:
    """经过可用时间校验的固定行情快照及其可追溯证据。"""

    bars: list[KLineBar]
    fee_rule: FeeRule
    evidence: FullPipelineSnapshotEvidence
    trade_rule: TradeRule = field(default_factory=TradeRule)
    session_config: SessionConfig = field(default_factory=SessionConfig)
    proxy_degraded_reason: str | None = None
    calendar_version: str = ""


@LogManager.trace_class
class FullPipelineEvaluator:
    """封装固定行情预检、折内无泄露训练和扣费回放的共享评估器。"""

    _DEFAULT_KLINE_MAP: ClassVar[dict[str, str]] = {
        "CZBANK_GOLD": "CMBC-JCJ",
        "GOLD_ACCUMULATION": "CMBC-JCJ",
        "SGE_AU9999": "SGE-Au99.99",
        "XAUUSD": "WG-XAUUSD",
    }
    _INTERVAL_BARS_PER_DAY: ClassVar[dict[str, int]] = {
        "day": 1,
        "m60": 24,
        "m15": 96,
    }
    _INTERVAL_SECONDS: ClassVar[dict[str, int]] = {
        "day": 86400,
        "m60": 3600,
        "m15": 900,
    }
    _SHANGHAI: ClassVar[ZoneInfo] = ZoneInfo("Asia/Shanghai")
    _VERIFIED_OPEN_TIME_SOURCES: ClassVar[frozenset[str]] = frozenset(
        {
            "sge_daily",
            "jd_public_kline",
            "jd_sim_kline",
            "dukascopy_bid",
            "dukascopy_ask",
            "histdata_bid",
            "xauusd_merged",
        }
    )
    _HORIZON_DAYS: ClassVar[dict[HoldingPeriod, float]] = {
        HoldingPeriod.H1: 1.0 / 24.0,
        HoldingPeriod.H4: 4.0 / 24.0,
        HoldingPeriod.D1: 1.0,
        HoldingPeriod.D3: 3.0,
        HoldingPeriod.W1: 5.0,
        HoldingPeriod.W2: 10.0,
        HoldingPeriod.M1: 21.0,
    }
    _INTRADAY_EXCLUDED_MACRO_FACTORS: ClassVar[frozenset[str]] = frozenset(
        {"return_1d", "return_3d", "realized_volatility"}
    )

    DEFAULT_INITIAL_CASH_CNY: ClassVar[float] = 100000.0
    REFERENCE_POSITION_PCT: ClassVar[float] = 0.50
    DAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.D3,),
        (HoldingPeriod.D1, HoldingPeriod.W1),
        (HoldingPeriod.D1,),
        (HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1),
    )
    SWING_HORIZON_POOL: ClassVar[tuple[HoldingPeriod, ...]] = (
        HoldingPeriod.D1,
        HoldingPeriod.D3,
        HoldingPeriod.W1,
        HoldingPeriod.W2,
        HoldingPeriod.M1,
    )
    INTRADAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.H4, HoldingPeriod.D1),
        (HoldingPeriod.H4,),
        (HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1),
    )
    INTRADAY_ONLY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.H1, HoldingPeriod.H4),
        (HoldingPeriod.H1,),
        (HoldingPeriod.H4,),
    )
    SESSION_MODE_DEFAULT_PARAMS: ClassVar[dict[SessionMode, dict[str, Any]]] = {
        SessionMode.ASIA: {
            "horizons": [HoldingPeriod.W1, HoldingPeriod.W2],
            "enable_hmm": True,
            "hmm_n_states": 3,
            "regime_drawdown_gate_pct": 0.03,
            "regime_drawdown_force_exit": True,
            "regime_drawdown_reentry_ratio": 0.33,
            "allow_horizon_rollover": True,
            "trend_ma_gate_days": 0,
            "cooldown_seconds": 259200.0,
            "proposed_position_pct": 0.80,
            "max_gold_exposure_pct": 0.85,
            "session_ablation": SessionFactorAblation.ASIA_FACTORS,
        },
        SessionMode.EUROPE: {
            "horizons": [HoldingPeriod.W1],
            "enable_hmm": True,
            "hmm_n_states": 2,
            "regime_drawdown_gate_pct": 0.03,
            "regime_drawdown_force_exit": True,
            "regime_drawdown_reentry_ratio": 0.33,
            "allow_horizon_rollover": True,
            "trend_ma_gate_days": 25,
            "cooldown_seconds": 86400.0,
            "proposed_position_pct": 0.80,
            "max_gold_exposure_pct": 0.85,
            "session_ablation": SessionFactorAblation.SESSION_TAGS,
        },
        SessionMode.US: {
            "horizons": [HoldingPeriod.W1],
            "enable_hmm": True,
            "hmm_n_states": 3,
            "regime_drawdown_gate_pct": 0.03,
            "regime_drawdown_force_exit": True,
            "regime_drawdown_reentry_ratio": 0.33,
            "allow_horizon_rollover": True,
            "trend_ma_gate_days": 0,
            "cooldown_seconds": 259200.0,
            "proposed_position_pct": 0.80,
            "max_gold_exposure_pct": 0.85,
            "session_ablation": SessionFactorAblation.US_FACTORS,
        },
        SessionMode.FUSED: {
            "horizons": [HoldingPeriod.W1],
            "enable_hmm": True,
            "hmm_n_states": 3,
            "regime_drawdown_gate_pct": 0.03,
            "regime_drawdown_force_exit": True,
            "regime_drawdown_reentry_ratio": 0.33,
            "allow_horizon_rollover": True,
            "trend_ma_gate_days": 0,
            "cooldown_seconds": 259200.0,
            "proposed_position_pct": 0.80,
            "max_gold_exposure_pct": 0.85,
            "session_ablation": SessionFactorAblation.US_FACTORS,
        },
    }

    def __init__(
        self,
        *,
        market_bars: MarketBarRepository,
        products: ProductRepository,
        base_selector: BaseModelSelector | None = None,
        base_factor_service: BaseModelFactorService | None = None,
    ) -> None:
        self._market_bars = market_bars
        self._products = products
        self._base_selector = base_selector
        self._base_factor_service = base_factor_service
        self._series_factor_cache: dict[tuple[Any, ...], tuple[list[dict[str, float | None]], Any]] = {}

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将任意 datetime 规范化为 UTC 时区。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _compute_causal_bar_vol(bars: Sequence[KLineBar], idx: int, lookback: int = 20) -> float:
        """严格因果计算截至 idx 柱收盘的滚动归一化波幅（ATR/Close 近似）。"""
        start = max(0, idx - lookback + 1)
        tr_ratios: list[float] = []
        for i in range(start, idx + 1):
            b = bars[i]
            close_p = float(b.close_price)
            if close_p <= 0.0:
                continue
            high_p = float(b.high_price)
            low_p = float(b.low_price)
            if i > 0 and bars[i - 1].close_price > 0.0:
                prev_c = float(bars[i - 1].close_price)
                tr = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            else:
                tr = max(0.0, high_p - low_p)
            tr_ratios.append(tr / close_p)
        if not tr_ratios:
            return 0.0
        return sum(tr_ratios) / len(tr_ratios)

    @classmethod
    def _compute_causal_daily_atr_series(
        cls,
        bars: Sequence[KLineBar],
        lookback_days: int = 14,
    ) -> list[float]:
        """严格因果计算每根 K 线时刻对应的日级归一化 ATR（仅使用已完结历史交易日）。"""
        completed_tr: deque[float] = deque(maxlen=max(1, lookback_days))
        curr_day: str | None = None
        day_high = 0.0
        day_low = 0.0
        day_close = 0.0
        prev_day_close: float | None = None
        out: list[float] = []
        for idx, bar in enumerate(bars):
            day_key = bar.trade_date or cls.bar_time_utc(bar).date().isoformat()
            hi = float(bar.high_price)
            lo = float(bar.low_price)
            cl = float(bar.close_price)
            if curr_day is None:
                curr_day = day_key
                day_high = hi
                day_low = lo
                day_close = cl
            elif day_key != curr_day:
                if day_close > 0.0:
                    if prev_day_close is not None and prev_day_close > 0.0:
                        tr = max(day_high - day_low, abs(day_high - prev_day_close), abs(day_low - prev_day_close))
                    else:
                        tr = max(0.0, day_high - day_low)
                    completed_tr.append(tr / day_close)
                prev_day_close = day_close
                curr_day = day_key
                day_high = hi
                day_low = lo
                day_close = cl
            else:
                if hi > day_high:
                    day_high = hi
                if lo < day_low:
                    day_low = lo
                day_close = cl
            if len(completed_tr) >= 2:
                out.append(sum(completed_tr) / len(completed_tr))
            else:
                out.append(cls._compute_causal_bar_vol(bars, idx))
        return out

    @classmethod
    def _compute_causal_daily_sma_series(
        cls,
        bars: Sequence[KLineBar],
        lookback_days: int,
    ) -> list[float | None]:
        """严格因果计算每根 K 线时刻对应的已完结交易日收盘简单均线，用于熊市/震荡市新开仓过滤。"""
        if lookback_days <= 0:
            return [None] * len(bars)
        completed_closes: deque[float] = deque(maxlen=lookback_days)
        curr_day: str | None = None
        day_close = 0.0
        out: list[float | None] = []
        for bar in bars:
            day_key = bar.trade_date or cls.bar_time_utc(bar).date().isoformat()
            cl = float(bar.close_price)
            if curr_day is None:
                curr_day = day_key
                day_close = cl
            elif day_key != curr_day:
                if day_close > 0.0:
                    completed_closes.append(day_close)
                curr_day = day_key
                day_close = cl
            else:
                day_close = cl
            if len(completed_closes) >= max(5, lookback_days // 2):
                out.append(sum(completed_closes) / len(completed_closes))
            else:
                out.append(None)
        return out

    @classmethod
    def _attach_causal_macro_cross_factors(
        cls,
        bars: Sequence[KLineBar],
        feats: list[dict[str, float | None]],
        macro_cross_series: dict[str, list[tuple[datetime, float]]],
    ) -> None:
        """按 available_at <= bar_available_at 严格 PIT 注入宏观与跨品种防御因子（DXY/US10Y/金银比）。"""
        dxy_pts = macro_cross_series.get("MACRO-DXY", [])
        us10y_pts = macro_cross_series.get("MACRO-US10Y", [])
        xag_pts = macro_cross_series.get("WG-XAGUSD", [])
        dxy_ts = [pt[0] for pt in dxy_pts]
        us10y_ts = [pt[0] for pt in us10y_pts]
        xag_ts = [pt[0] for pt in xag_pts]
        bar_interval = bars[0].interval if bars else "day"
        bars_per_day = cls._INTERVAL_BARS_PER_DAY.get(bar_interval, 1)
        gold_5d_step = 5 * bars_per_day
        for idx, bar in enumerate(bars):
            avail = cls.bar_available_at_utc(bar)
            close_p = float(bar.close_price)
            dxy_ret_5d: float | None = None
            dxy_trend_20d: float | None = None
            if dxy_ts:
                pos = bisect_right(dxy_ts, avail) - 1
                if pos >= 5 and dxy_pts[pos - 5][1] > 0.0:
                    dxy_ret_5d = round((dxy_pts[pos][1] - dxy_pts[pos - 5][1]) / dxy_pts[pos - 5][1], 6)
                if pos >= 19:
                    sma20 = sum(pt[1] for pt in dxy_pts[pos - 19 : pos + 1]) / 20.0
                    if sma20 > 0.0:
                        dxy_trend_20d = round(dxy_pts[pos][1] / sma20 - 1.0, 6)
            us10y_chg_5d: float | None = None
            if us10y_ts:
                pos = bisect_right(us10y_ts, avail) - 1
                if pos >= 5:
                    us10y_chg_5d = round(us10y_pts[pos][1] - us10y_pts[pos - 5][1], 6)
            gs_ratio_ret_5d: float | None = None
            if xag_ts and close_p > 0.0:
                pos = bisect_right(xag_ts, avail) - 1
                if pos >= 5 and xag_pts[pos][1] > 0.0 and xag_pts[pos - 5][1] > 0.0:
                    # 仅使用已完结白银日线与按周期对齐的 5 日前黄金价构造金银比变化
                    curr_ratio = close_p / xag_pts[pos][1]
                    prev_idx = max(0, idx - gold_5d_step)
                    prev_gold = float(bars[prev_idx].close_price)
                    if prev_gold > 0.0:
                        prev_ratio = prev_gold / xag_pts[pos - 5][1]
                        if prev_ratio > 0.0:
                            gs_ratio_ret_5d = round((curr_ratio - prev_ratio) / prev_ratio, 6)
            row = feats[idx]
            row["dxy_ret_5d"] = dxy_ret_5d
            row["dxy_trend_20d"] = dxy_trend_20d
            row["us10y_chg_5d"] = us10y_chg_5d
            row["gold_silver_ratio_ret_5d"] = gs_ratio_ret_5d

    @classmethod
    def _compute_causal_rolling_drawdown_series(
        cls,
        bars: Sequence[KLineBar],
        lookback_calendar_days: int = 28,
    ) -> list[float]:
        """严格因果计算每根 K 线相对近期滚动窗口高点的收盘回撤比例（0.0 表示创高）。"""
        window = timedelta(days=max(1, lookback_calendar_days))
        dq: deque[tuple[datetime, float]] = deque()
        out: list[float] = []
        for bar in bars:
            ts = cls.bar_time_utc(bar)
            close_p = float(bar.close_price)
            cutoff = ts - window
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            if close_p > 0.0:
                while dq and dq[-1][1] <= close_p:
                    dq.pop()
                dq.append((ts, close_p))
                peak_close = dq[0][1]
                out.append(max(0.0, (peak_close - close_p) / peak_close) if peak_close > 0.0 else 0.0)
            else:
                out.append(0.0)
        return out

    @classmethod
    def _sge_daily_min_available_at(cls, bar: KLineBar) -> datetime:
        """返回上金所日线最早合法可见时刻（交易日上海 15:30 收盘后，严格防前视）。"""
        if bar.trade_date:
            try:
                td = date.fromisoformat(bar.trade_date)
                return datetime.combine(td, time(15, 30), tzinfo=cls._SHANGHAI).astimezone(UTC)
            except ValueError:
                pass
        sh_date = cls.bar_time_utc(bar).astimezone(cls._SHANGHAI).date()
        return datetime.combine(sh_date, time(15, 30), tzinfo=cls._SHANGHAI).astimezone(UTC)

    @classmethod
    def _add_trading_days(
        cls,
        start_ts: datetime,
        trading_days: int,
        *,
        calendar: SessionCalendar | None = None,
    ) -> datetime:
        """按冻结交易日历向后推移指定实际交易日数（跳过周末与法定节假日）。"""
        if trading_days <= 0:
            return start_ts
        tz = calendar.timezone if calendar is not None else cls._SHANGHAI
        holidays_set = getattr(calendar, "_holidays", set()) if calendar is not None else set()
        local_dt = start_ts.astimezone(tz)
        cur_date = local_dt.date()
        remaining = int(trading_days)
        while remaining > 0:
            cur_date = cur_date + timedelta(days=1)
            if cur_date.weekday() >= 5 or cur_date in holidays_set:
                continue
            remaining -= 1
        target_local = datetime.combine(cur_date, local_dt.timetz())
        return target_local.astimezone(UTC)

    @classmethod
    def _count_trading_days_between(
        cls,
        start_ts: datetime,
        end_ts: datetime,
        *,
        calendar: SessionCalendar | None = None,
    ) -> int:
        """统计两个时刻之间跨越的实际交易日数（跳过周末与节假日）。"""
        tz = calendar.timezone if calendar is not None else cls._SHANGHAI
        holidays_set = getattr(calendar, "_holidays", set()) if calendar is not None else set()
        start_d = start_ts.astimezone(tz).date()
        end_d = end_ts.astimezone(tz).date()
        if end_d <= start_d:
            return 0
        count = 0
        cur = start_d
        while cur < end_d:
            cur = cur + timedelta(days=1)
            if cur.weekday() < 5 and cur not in holidays_set:
                count += 1
        return count

    @classmethod
    def _build_fold_predictions(
        cls,
        *,
        window_bars: list[KLineBar],
        request: FullPipelineExperimentRequest,
        fee_rule: FeeRule,
        fit_end: int,
        test_start: int,
        test_end: int,
        seed: int,
        base_hook: BaseFactorHook | None = None,
        session_config: SessionConfig | None = None,
        holidays: tuple[date, ...] = (),
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        macro_cross_series: dict[str, list[tuple[datetime, float]]] | None = None,
        cross_market_series: Mapping[str, Sequence[tuple[datetime, float]]] | None = None,
        series_factor_cache: dict[tuple[Any, ...], tuple[list[dict[str, float | None]], Any]] | None = None,
        series_factor_cache_key: tuple[Any, ...] | None = None,
    ) -> FoldPredictionCacheEntry:
        """在临时目录内完成单折 HMM 与融合 LightGBM 训练，并输出测试区间预测。"""
        enable_session_factors = request.session_mode is not None or request.session_ablation is not None
        if (
            series_factor_cache is not None
            and series_factor_cache_key is not None
            and series_factor_cache_key in series_factor_cache
        ):
            cached_feats, hmm_obs = series_factor_cache[series_factor_cache_key]
            base_feats = [dict(row) for row in cached_feats]
        else:
            raw_feats, hmm_obs = FusionFactorBuilder.build_bar_series_factors(
                window_bars,
                spread_pct=request.spread_pct,
                hmm_n_states=request.hmm_n_states if request.enable_hmm else None,
                include_intraday_factors=bool(request.intraday_mode and request.kline_interval != "day"),
                include_swing_factors=not request.intraday_mode,
                include_session_factors=enable_session_factors,
                session_mode=request.session_mode,
                session_ablation=request.session_ablation,
                include_basis_factors=request.include_basis_factors,
                basis_bars=basis_bars,
                extra_factor_names=request.extra_factor_names or None,
                include_cross_market_factors=request.include_cross_market_factors,
                cross_market_series=cross_market_series,
            )
            if request.include_macro_cross_factors and macro_cross_series:
                cls._attach_causal_macro_cross_factors(window_bars, raw_feats, macro_cross_series)
            if series_factor_cache is not None and series_factor_cache_key is not None:
                if len(series_factor_cache) >= 16:
                    series_factor_cache.pop(next(iter(series_factor_cache)))
                series_factor_cache[series_factor_cache_key] = (raw_feats, hmm_obs)
                base_feats = [dict(row) for row in raw_feats]
            else:
                base_feats = raw_feats
        fit_start = max(0, fit_end - (request.training_lookback_bars or fit_end))
        train_start_idx = max(10, fit_start)
        hmm_test_states: list[HMMRegimeState] | None = None
        if request.enable_hmm:
            oof_start, oof_hmm_states = cls.generate_oof_hmm_states(
                hmm_obs,
                split_idx=fit_end,
                n_states=request.hmm_n_states,
                fit_start=fit_start,
                seed=seed,
            )
            train_start_idx = max(train_start_idx, oof_start)
            for idx, state in oof_hmm_states.items():
                base_feats[idx].update(
                    {k: round(float(v), 6) for k, v in HMMRegimeAgent.to_factor_dict(state, prefix="hmm").items()}
                )
            deploy_hmm = HMMRegimeAgent(n_states=request.hmm_n_states, seed=seed).fit(hmm_obs[fit_start:fit_end])
            hmm_test_states = deploy_hmm.filter_causal(hmm_obs[:test_end])
            for idx in range(fit_end, test_end):
                base_feats[idx].update(
                    {
                        k: round(float(v), 6)
                        for k, v in HMMRegimeAgent.to_factor_dict(hmm_test_states[idx], prefix="hmm").items()
                    }
                )

        if train_start_idx >= fit_end:
            raise ValueError(f"训练起始索引 {train_start_idx} 已达到或超过训练截止点 {fit_end}")

        valid_anchor_count = 0
        timesfm_valid_anchor_count = 0
        kronos_valid_anchor_count = 0
        warmup_bar_count = 0
        if base_hook is not None:
            selected_models = base_hook(window_bars, base_feats, train_start_idx, test_end)
            if selected_models is not None:
                spec = BaseModelSelector.build_spec(
                    selected_models,
                    kronos_sample_count=request.kronos_sample_count,
                    stride=request.base_factor_stride,
                    seed=seed,
                )
                warmup_bar_count = BaseModelFactorService.count_warmup_bars(
                    len(window_bars), train_start_idx, test_end, spec
                )
                stride = max(1, spec.stride)
                tfm_anchors: set[int] = set()
                kr_anchors: set[int] = set()
                active_anchors: set[int] = set()
                for idx in range(test_start, test_end):
                    row = base_feats[idx]
                    anchor = (idx // stride) * stride
                    tfm_keys = [k for k in row if k.startswith("timesfm_")]
                    kr_keys = [k for k in row if k.startswith("kronos_")]
                    tfm_ok = bool(tfm_keys) and all(
                        (v := row[k]) is not None and math.isfinite(float(v)) for k in tfm_keys
                    )
                    kr_ok = bool(kr_keys) and all(
                        (v := row[k]) is not None and math.isfinite(float(v)) for k in kr_keys
                    )
                    if tfm_ok:
                        tfm_anchors.add(anchor)
                    if kr_ok:
                        kr_anchors.add(anchor)
                    if (
                        (request.base_factor_group == "both_bases" and tfm_ok and kr_ok)
                        or (request.base_factor_group == "timesfm_only" and tfm_ok)
                        or (request.base_factor_group == "kronos_only" and kr_ok)
                    ):
                        active_anchors.add(anchor)
                timesfm_valid_anchor_count = len(tfm_anchors)
                kronos_valid_anchor_count = len(kr_anchors)
                valid_anchor_count = len(active_anchors)

        if request.extra_factor_names:
            FusionFactorBuilder.attach_derived_rsi_factors(
                base_feats,
                request.extra_factor_names,
                bars_per_day=cls._INTERVAL_BARS_PER_DAY.get(request.kline_interval, 1),
            )

        feature_names = sorted(base_feats[train_start_idx].keys())
        if request.intraday_mode and request.kline_interval != "day":
            # 日内分钟级建模剔除跨周期方向不稳定的宏观噪声特征，保留平稳日内微结构与时段因子
            feature_names = [f for f in feature_names if f not in cls._INTRADAY_EXCLUDED_MACRO_FACTORS]
        if request.excluded_factor_names:
            excluded_set = set(request.excluded_factor_names)
            feature_names = [f for f in feature_names if f not in excluded_set]
        cost_calc = CostCalculator(fee_rule)
        fit_cutoff_avail = cls.bar_available_at_utc(window_bars[fit_end - 1])
        session_cal = (
            SessionCalendar(session_config or SessionConfig(), list(holidays)) if request.intraday_mode else None
        )
        samples_by_horizon, timestamps_by_horizon, dropped_labels, _ = cls.build_open_aligned_horizon_samples(
            bars=window_bars,
            base_feats=base_feats,
            feature_names=feature_names,
            horizons=request.horizons,
            kline_interval=request.kline_interval,
            spread_pct=request.spread_pct,
            cost_calc=cost_calc,
            train_start_idx=train_start_idx,
            fit_end=fit_end,
            fit_cutoff_avail=fit_cutoff_avail,
            min_samples=12,
            intraday_mode=request.intraday_mode,
            session_calendar=session_cal,
            no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
            execution_delay_seconds=request.execution_delay_seconds,
        )

        with tempfile.TemporaryDirectory(prefix="fusion_eval_") as tmp_dir:
            artifact_dir, _ = FusionModelAgent.train_and_export(
                output_dir=tmp_dir,
                instrument_id=request.instrument_id,
                feature_names=feature_names,
                samples_by_horizon=samples_by_horizon,
                sample_timestamps_by_horizon=timestamps_by_horizon,
                group_dropout_rate=request.group_dropout_rate,
                num_boost_round=request.num_boost_round,
                learning_rate=request.learning_rate,
                seed=seed,
                data_cutoff_at=fit_cutoff_avail,
                calibration_recent_samples=request.calibration_recent_samples,
                training_half_life_samples=request.training_half_life_samples,
            )
            fusion_agent = FusionModelAgent(artifact_dir, verify_checksum=True)
            primary_h = request.horizons[0]
            test_start_avail = cls.bar_available_at_utc(window_bars[test_start])
            degradation_ok = cls.check_group_degradation(
                fusion_agent, base_feats[test_start], primary_h, test_start_avail
            )
            predictions_by_offset: list[dict[HoldingPeriod, ModelPrediction]] = []
            for idx in range(test_start, test_end):
                feats = base_feats[idx]
                pred_as_of = cls.bar_available_at_utc(window_bars[idx])
                predictions_by_offset.append(
                    {
                        h: fusion_agent.predict_from_factors(
                            feats,
                            h,
                            as_of=pred_as_of,
                            strict_calibration_gate=True,
                        )
                        for h in request.horizons
                    }
                )

        coverage = cls.compute_factor_coverage(base_feats[test_start:test_end])
        candidate_sample_count = sum(len(v) for v in samples_by_horizon.values())
        return FoldPredictionCacheEntry(
            base_feats=base_feats,
            hmm_test_states=hmm_test_states,
            predictions_by_offset=predictions_by_offset,
            degradation_ok=degradation_ok,
            factor_coverage=coverage,
            dropped_label_counts=dropped_labels,
            valid_anchor_count=valid_anchor_count,
            timesfm_valid_anchor_count=timesfm_valid_anchor_count,
            kronos_valid_anchor_count=kronos_valid_anchor_count,
            warmup_bar_count=warmup_bar_count,
            candidate_sample_count=candidate_sample_count,
        )

    def has_persisted_product_config(self, instrument_id: str) -> bool:
        """检查目标标的是否存在持久化于 SQLite 的冻结产品规则（非内存仓储默认返回 True）。"""
        if not self._products.has_database():
            return True
        return self._products.has_persisted_config(instrument_id)

    def load_and_verify_authorized_snapshot(
        self,
        *,
        instrument_id: str,
        kline_product: str,
        kline_interval: str,
        kline_source: str,
        execution_mode: Literal["proxy_v0", "bank_quote_v1"],
        quote_product_code: str | None = None,
        quote_source_id: str | None = None,
    ) -> tuple[str | None, str | None]:
        """从隔离研究目录读取并校验授权快照声明（snapshot_manifest.json），返回 (snapshot_id, mapping_digest)。"""
        product_cfg = self._products.get_product_config(instrument_id)
        if product_cfg is not None:
            if product_cfg.currency != "CNY" or product_cfg.unit != "g":
                raise ValueError(
                    f"日内积存金研究仅支持 CNY/g 标的，当前 {instrument_id} 配置为 "
                    f"{product_cfg.currency}/{product_cfg.unit}"
                )
            if product_cfg.allow_short:
                raise ValueError(f"日内积存金研究仅支持做多（allow_short=False），当前 {instrument_id} 允许做空")

        db_path = getattr(self._market_bars, "database_path", None)
        manifest_path = Path(db_path).parent / "snapshot_manifest.json" if db_path is not None else None
        if manifest_path is None or not manifest_path.is_file():
            if execution_mode == "bank_quote_v1":
                raise ValueError(
                    f"V1 银行报价模式缺少授权快照映射声明文件：{manifest_path or 'snapshot_manifest.json'}，"
                    "禁止未经授权声明直接绑定银行报价产品与来源"
                )
            return None, None
        try:
            decl = AuthorizedSnapshotDeclaration.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"授权快照映射声明文件损坏（{manifest_path}）：{exc}") from exc

        mismatches: list[str] = []
        if decl.instrument_id != instrument_id:
            mismatches.append(f"instrument_id（声明 {decl.instrument_id} != 请求 {instrument_id}）")
        if decl.currency != "CNY" or decl.unit != "g" or decl.allow_short:
            mismatches.append(f"积存金规则不符（声明 {decl.currency}/{decl.unit}/allow_short={decl.allow_short}）")
        if product_cfg is not None and (
            decl.currency != product_cfg.currency
            or decl.unit != product_cfg.unit
            or decl.allow_short != product_cfg.allow_short
        ):
            mismatches.append("声明与持久化产品规则币种/单位/做空限制冲突")
        if decl.kline_product != kline_product:
            mismatches.append(f"kline_product（声明 {decl.kline_product} != 请求 {kline_product}）")
        if decl.kline_source != kline_source:
            mismatches.append(f"kline_source（声明 {decl.kline_source} != 请求 {kline_source}）")
        if decl.kline_interval != kline_interval:
            mismatches.append(f"kline_interval（声明 {decl.kline_interval} != 请求 {kline_interval}）")
        if execution_mode == "bank_quote_v1":
            if not decl.quote_product_code or not decl.quote_source_id:
                mismatches.append("授权声明缺少 V1 银行双边报价产品或来源映射（quote_product_code / quote_source_id）")
            else:
                if quote_product_code != decl.quote_product_code:
                    mismatches.append(
                        f"quote_product_code（声明 {decl.quote_product_code} != 请求 {quote_product_code}）"
                    )
                if quote_source_id != decl.quote_source_id:
                    mismatches.append(f"quote_source_id（声明 {decl.quote_source_id} != 请求 {quote_source_id}）")
        if mismatches:
            raise ValueError(f"授权快照映射校验失败（snapshot_id={decl.snapshot_id}）：{'；'.join(mismatches)}")
        return decl.snapshot_id, decl.mapping_digest()

    @property
    def has_base_model_services(self) -> bool:
        """返回评估器是否已注入通用底座选择器与因子生成服务。"""
        return self._base_selector is not None and self._base_factor_service is not None

    def select_frozen_base_models(
        self,
        *,
        cutoff: datetime,
        kline_interval: str,
        require_interval_evidence: bool = True,
        cutoff_for_context: Callable[[int], datetime] | None = None,
    ) -> SelectedBaseModels:
        """按最早锚点截止与目标周期训练证据选择并冻结一组通用底座。"""
        if self._base_selector is None:
            raise BaseModelUnavailableError("当前运行时未配置 TimesFM / Kronos 通用底座选择器")
        return self._base_selector.select_for_intraday(
            cutoff,
            required_interval=kline_interval,
            require_interval_evidence=require_interval_evidence,
            cutoff_for_context=cutoff_for_context,
        )

    def resolve_frozen_base_models(
        self,
        *,
        timesfm_model_id: str,
        kronos_model_id: str,
        cutoff: datetime,
        kline_interval: str,
        require_interval_evidence: bool = False,
    ) -> SelectedBaseModels:
        """解析并校验显式冻结的 TimesFM / Kronos 底座版本对。"""
        if self._base_selector is None:
            raise BaseModelUnavailableError("当前运行时未配置 TimesFM / Kronos 通用底座选择器")
        return self._base_selector.resolve_for_intraday(
            timesfm_model_id,
            kronos_model_id,
            cutoff=cutoff,
            required_interval=kline_interval,
            require_interval_evidence=require_interval_evidence,
        )

    @classmethod
    def earliest_factor_anchor_cutoff(
        cls,
        bars: Sequence[KLineBar],
        *,
        stride: int = 1,
        earliest_train_start_idx: int = 10,
        min_context: int = 1,
        end_idx: int | None = None,
    ) -> datetime | None:
        """按最早训练起始行、推理步长与最小上下文推导实际会生成的首个有效因子锚点可用时间。"""
        if not bars:
            return None
        stop = len(bars) if end_idx is None else min(len(bars), end_idx)
        clamped_start = min(max(0, earliest_train_start_idx), max(0, stop - 1))
        step = max(1, stride)
        min_ctx = max(1, min_context)
        first_valid_anchor: int | None = None
        for idx in range(clamped_start, stop):
            pos = (idx // step) * step
            if pos + 1 >= min_ctx:
                first_valid_anchor = pos
                break
        if first_valid_anchor is None:
            aligned_anchor = (clamped_start // step) * step
            return cls.bar_available_at_utc(bars[aligned_anchor])
        return cls.bar_available_at_utc(bars[first_valid_anchor])

    @classmethod
    def verify_base_models_pit_for_fold(
        cls,
        models: SelectedBaseModels,
        fold_val_start: datetime,
    ) -> None:
        """校验通用底座的训练截止时间严格早于当前验证折起点，杜绝任何跨折未来信息泄漏。"""
        val_start_utc = cls._to_utc(fold_val_start)
        for label, entry in (("TimesFM", models.timesfm), ("Kronos", models.kronos)):
            if entry.data_cutoff_at is None:
                raise BaseModelUnavailableError(f"{label} 通用底座 {entry.model_id} 缺少训练截止时间 data_cutoff_at")
            cutoff_utc = cls._to_utc(entry.data_cutoff_at)
            if cutoff_utc >= val_start_utc:
                raise BaseModelUnavailableError(
                    f"{label} 通用底座 {entry.model_id} 训练截止时间 {cutoff_utc.isoformat()} "
                    f"不早于验证折起点 {val_start_utc.isoformat()}，违反 PIT 防泄漏约束"
                )

    def attach_base_factors(
        self,
        bars: Sequence[KLineBar],
        base_feats: list[dict[str, float | None]],
        request: FullPipelineExperimentRequest,
        *,
        train_start_idx: int,
        end_idx: int,
        frozen_models: SelectedBaseModels | None = None,
        factor_cache: MutableMapping[int, dict[str, float | None]] | None = None,
        fold_val_start: datetime | None = None,
    ) -> tuple[SelectedBaseModels, BaseFactorSpec] | None:
        """按融合训练首样本可用时间选用或复用冻结 LoRA 通用底座，生成并按组裁剪底座因子。"""
        if not request.enable_base_models or request.base_factor_group == "tabular_only":
            return None
        if self._base_selector is None or self._base_factor_service is None:
            raise BaseModelUnavailableError("当前运行时未配置 TimesFM / Kronos 通用底座服务，无法生成底座因子")
        aligned_anchor = (max(0, train_start_idx) // max(1, request.base_factor_stride)) * max(
            1, request.base_factor_stride
        )
        cutoff = self.bar_available_at_utc(bars[aligned_anchor])
        if frozen_models is not None:
            models = frozen_models
        elif request.frozen_timesfm_model_id and request.frozen_kronos_model_id:
            models = self._base_selector.resolve_for_intraday(
                request.frozen_timesfm_model_id,
                request.frozen_kronos_model_id,
                cutoff=cutoff,
                required_interval=request.kline_interval,
                require_interval_evidence=False,
            )
        else:
            models = self._base_selector.select(cutoff)
        if fold_val_start is not None:
            self.verify_base_models_pit_for_fold(models, fold_val_start)
        spec = BaseModelSelector.build_spec(
            models,
            kronos_sample_count=request.kronos_sample_count,
            stride=request.base_factor_stride,
            seed=request.seed,
        )
        rows = self._base_factor_service.compute(
            bars,
            models=models,
            spec=spec,
            interval=request.kline_interval,
            start_idx=train_start_idx,
            end_idx=end_idx,
            cache=factor_cache,
            use_prefix_cache_key=True,
            base_factor_group=request.base_factor_group,
        )
        filtered_rows = BaseModelFactorService.filter_factor_group(rows, request.base_factor_group)
        BaseModelFactorService.merge_into(base_feats, filtered_rows)
        return models, spec

    @staticmethod
    def check_group_degradation(
        fusion_agent: FusionModelAgent,
        feats: Mapping[str, float | None],
        horizon: HoldingPeriod,
        as_of: datetime,
    ) -> bool:
        """逐组置空实际存在的 TimesFM / Kronos 因子，校验融合头输出有限且正确标记降级。"""
        groups = (("timesfm_", "DEGRADED_TIMESFM"), ("kronos_", "DEGRADED_KRONOS"))
        present = [(prefix, tag) for prefix, tag in groups if any(k.startswith(prefix) for k in feats)]
        if not present:
            present = [groups[0]]
        for prefix, tag in present:
            degraded = {k: (None if k.startswith(prefix) or v is None else float(v)) for k, v in feats.items()}
            pred = fusion_agent.predict_from_factors(degraded, horizon, as_of=as_of, strict_calibration_gate=True)
            if not (math.isfinite(pred.expected_net_return) and tag in pred.feature_importance):
                return False
        return True

    @classmethod
    def build_open_aligned_horizon_samples(
        cls,
        *,
        bars: Sequence[KLineBar],
        base_feats: Sequence[dict[str, float | None]],
        feature_names: Sequence[str],
        horizons: Sequence[HoldingPeriod],
        kline_interval: str,
        spread_pct: float,
        cost_calc: CostCalculator,
        train_start_idx: int,
        fit_end: int,
        fit_cutoff_avail: datetime,
        min_samples: int = 12,
        strict_min_samples: bool = True,
        strict_open_time: bool = True,
        intraday_mode: bool = False,
        session_calendar: SessionCalendar | None = None,
        no_new_entry_before_close_minutes: int = 30,
        execution_delay_seconds: float = 60.0,
    ) -> tuple[
        dict[HoldingPeriod, tuple[NDArray[np.float64], NDArray[np.float64]]],
        dict[HoldingPeriod, tuple[list[datetime], list[datetime]]],
        dict[str, int],
        dict[HoldingPeriod, list[int]],
    ]:
        """按严格晚于信号可见时刻的下一可执行开盘价构建对齐标签，并记录剔除统计。"""
        half_spread = spread_pct / 2.0
        trade_dates = cls.observed_trade_dates(bars[:fit_end])
        cal = session_calendar or (SessionCalendar() if intraday_mode else None)
        delay_delta = timedelta(seconds=execution_delay_seconds) if intraday_mode else timedelta(0)
        samples_by_horizon: dict[HoldingPeriod, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        timestamps_by_horizon: dict[HoldingPeriod, tuple[list[datetime], list[datetime]]] = {}
        indices_by_horizon: dict[HoldingPeriod, list[int]] = {}
        rejections: dict[str, int] = {}

        for horizon in horizons:
            step = cls.horizon_steps(horizon, kline_interval)
            x_list: list[list[float]] = []
            y_list: list[float] = []
            sample_times: list[datetime] = []
            label_avail_times: list[datetime] = []
            sample_indices: list[int] = []
            for idx in range(train_start_idx, fit_end - step):
                sig_avail = cls.bar_available_at_utc(bars[idx])
                effective_avail = sig_avail + delay_delta if intraday_mode else sig_avail
                entry_idx = cls.find_next_executable_bar(
                    bars,
                    idx,
                    effective_avail,
                    end_idx=fit_end,
                    strict_open_time=strict_open_time,
                    observed_trade_dates=trade_dates,
                )
                if entry_idx is None:
                    rejections["NO_EXECUTABLE_ENTRY_BAR"] = rejections.get("NO_EXECUTABLE_ENTRY_BAR", 0) + 1
                    continue
                exit_idx = entry_idx + step
                if exit_idx >= fit_end:
                    rejections["EXIT_BEYOND_FIT_CUTOFF"] = rejections.get("EXIT_BEYOND_FIT_CUTOFF", 0) + 1
                    continue
                entry_open_ts = (
                    cls.bar_executable_open_time_utc(bars[entry_idx], observed_trade_dates=trade_dates)
                    if strict_open_time
                    else cls.bar_time_utc(bars[entry_idx])
                )
                exit_open_ts = (
                    cls.bar_executable_open_time_utc(bars[exit_idx], observed_trade_dates=trade_dates)
                    if strict_open_time
                    else cls.bar_time_utc(bars[exit_idx])
                )
                if intraday_mode and cal is not None:
                    if not cal.is_trading_time(entry_open_ts) or not cal.is_trading_time(exit_open_ts):
                        rejections["CROSS_SESSION_LABEL"] = rejections.get("CROSS_SESSION_LABEL", 0) + 1
                        continue
                    entry_local = entry_open_ts.astimezone(cal.timezone)
                    exit_local = exit_open_ts.astimezone(cal.timezone)
                    if entry_local.date() != exit_local.date():
                        rejections["CROSS_DAY_LABEL"] = rejections.get("CROSS_DAY_LABEL", 0) + 1
                        continue
                    session_end = cal.current_session_end(entry_open_ts)
                    natural_end = datetime.combine(
                        entry_local.date() + timedelta(days=1), time.min, tzinfo=cal.timezone
                    )
                    boundary = (
                        min(natural_end, session_end).astimezone(UTC)
                        if session_end is not None
                        else natural_end.astimezone(UTC)
                    )
                    no_new_entry_at = boundary - timedelta(minutes=no_new_entry_before_close_minutes)
                    if entry_open_ts >= no_new_entry_at:
                        rejections["AFTER_NO_NEW_ENTRY_CUTOFF"] = rejections.get("AFTER_NO_NEW_ENTRY_CUTOFF", 0) + 1
                        continue
                    if exit_open_ts > boundary:
                        rejections["CROSS_SESSION_LABEL"] = rejections.get("CROSS_SESSION_LABEL", 0) + 1
                        continue
                exit_bar_avail = cls.bar_available_at_utc(bars[exit_idx])
                label_mature_at = max(exit_open_ts, exit_bar_avail)
                if label_mature_at > fit_cutoff_avail:
                    rejections["LABEL_IMMATURE_AT_FIT_CUTOFF"] = rejections.get("LABEL_IMMATURE_AT_FIT_CUTOFF", 0) + 1
                    continue
                entry_ask = bars[entry_idx].open_price * (1.0 + half_spread)
                exit_bid = bars[exit_idx].open_price * (1.0 - half_spread)
                if entry_ask <= 0.0 or exit_bid <= 0.0:
                    rejections["INVALID_PROXY_OPEN_PRICE"] = rejections.get("INVALID_PROXY_OPEN_PRICE", 0) + 1
                    continue
                net_ret = cost_calc.net_return(entry_ask=entry_ask, exit_bid=exit_bid)
                if not math.isfinite(net_ret) or net_ret <= -1.0:
                    rejections["INVALID_NET_RETURN"] = rejections.get("INVALID_NET_RETURN", 0) + 1
                    continue
                row_vals = [
                    float("nan") if base_feats[idx][name] is None else float(base_feats[idx][name] or 0.0)
                    for name in feature_names
                ]
                x_list.append(row_vals)
                y_list.append(net_ret)
                sample_times.append(sig_avail)
                label_avail_times.append(label_mature_at)
                sample_indices.append(idx)
            if len(y_list) < min_samples:
                if strict_min_samples:
                    raise ValueError(
                        f"持有期 {horizon.value} 在训练折 [0, {fit_end}) 内的有效成熟样本"
                        f"仅 {len(y_list)} 条（至少需要 {min_samples} 条）"
                    )
                continue
            samples_by_horizon[horizon] = (
                np.asarray(x_list, dtype=np.float64),
                np.asarray(y_list, dtype=np.float64),
            )
            timestamps_by_horizon[horizon] = (sample_times, label_avail_times)
            indices_by_horizon[horizon] = sample_indices
        return samples_by_horizon, timestamps_by_horizon, rejections, indices_by_horizon

    @classmethod
    def default_params_for_session_mode(
        cls,
        session_mode: SessionMode | None,
        *,
        intraday_mode: bool = False,
    ) -> dict[str, Any]:
        """返回各盘型（asia/europe/us/fused）经离线验证的波段默认参数覆盖表。"""
        if intraday_mode or session_mode is None:
            return {}
        raw = cls.SESSION_MODE_DEFAULT_PARAMS.get(session_mode)
        if raw is None:
            return {}
        resolved = dict(raw)
        if "horizons" in resolved:
            resolved["horizons"] = list(resolved["horizons"])
        return resolved

    @classmethod
    def resolve_kline_product(cls, instrument_id: str, kline_product: str | None) -> str:
        """根据标的与显式参数解析实际 K 线品种编码。"""
        if kline_product and kline_product.strip():
            return kline_product.strip()
        return cls._DEFAULT_KLINE_MAP.get(instrument_id, "CMBC-JCJ")

    @classmethod
    def bar_time_utc(cls, bar: KLineBar) -> datetime:
        """返回 K 线柱标记时间的 UTC 表示。"""
        return cls._to_utc(bar.bar_time)

    @classmethod
    def observed_trade_dates(cls, bars: Sequence[KLineBar]) -> frozenset[date]:
        """从 K 线序列提取有效交易日集合，用于判定上金所夜盘与节假日前后开盘时刻。"""
        dates: set[date] = set()
        for bar in bars:
            if not bar.trade_date:
                continue
            try:
                dates.add(date.fromisoformat(bar.trade_date))
            except ValueError:
                continue
        return frozenset(dates)

    @classmethod
    def is_verified_open_time_source(cls, source: str | None) -> bool:
        """判断给定 K 线来源是否属于已验证可执行开盘时刻的数据源白名单。"""
        return source is not None and source in cls._VERIFIED_OPEN_TIME_SOURCES

    @classmethod
    def execution_time_policy_for(cls, kline_source: str, kline_interval: str) -> str:
        """返回指定来源与周期对应的可执行开盘时刻规则版本标识。"""
        if kline_source == "sge_daily" and kline_interval == "day":
            return "sge_daily_session_open_v2"
        return "bar_open_time_v2"

    @classmethod
    def bar_executable_open_time_utc(
        cls,
        bar: KLineBar,
        *,
        observed_trade_dates: frozenset[date] | None = None,
    ) -> datetime:
        """返回经来源与交易日历验证的 K 线可执行开盘时刻（UTC）。

        对于 sge_daily 日线：若前一自然日为交易日（存在夜盘），开盘价对应前一交易日 20:00 北京时间；
        若前一日非交易日（周一或节假日后首日，无夜盘），开盘价对应当日 09:00 北京时间。
        """
        if not cls.is_verified_open_time_source(bar.source):
            raise ValueError(f"K 线来源 {bar.source!r}（周期 {bar.interval}）无法确定可执行开盘时刻")
        if bar.source == "sge_daily" and bar.interval == "day":
            if not bar.trade_date:
                raise ValueError(
                    f"sge_daily 日线在 {cls.bar_time_utc(bar).isoformat()} 缺失 trade_date，无法确定开盘时刻"
                )
            try:
                trade_day = date.fromisoformat(bar.trade_date)
            except ValueError as exc:
                raise ValueError(f"sge_daily 日线 trade_date={bar.trade_date!r} 格式无效，无法确定开盘时刻") from exc
            prev_day = trade_day - timedelta(days=1)
            if observed_trade_dates is not None:
                has_night_session = prev_day in observed_trade_dates
            else:
                has_night_session = trade_day.weekday() in (1, 2, 3, 4)
            if has_night_session:
                return datetime.combine(prev_day, time(20, 0), tzinfo=cls._SHANGHAI).astimezone(UTC)
            return datetime.combine(trade_day, time(9, 0), tzinfo=cls._SHANGHAI).astimezone(UTC)
        return cls.bar_time_utc(bar)

    @classmethod
    def interval_seconds(cls, interval: str) -> int:
        """返回指定 K 线周期的单柱秒数。"""
        return cls._INTERVAL_SECONDS.get(interval, 900)

    @classmethod
    def analyze_qualified_trading_days(
        cls,
        bars: Sequence[KLineBar],
        *,
        session_config: SessionConfig | None = None,
        holidays: tuple[date, ...] = (),
        as_of: datetime | None = None,
    ) -> tuple[list[tuple[str, int, int]], dict[str, int]]:
        """按产品日历、会话边界与实际行情覆盖筛选合格完整交易日，并统计被剔除日期原因。"""
        cal = SessionCalendar(session_config or SessionConfig(), list(holidays))
        raw_groups: list[tuple[str, int, int, int]] = []
        current_day: str | None = None
        start_idx = 0
        in_session_count = 0
        for idx, bar in enumerate(bars):
            bar_utc = cls.bar_time_utc(bar)
            day_str = bar_utc.astimezone(cal.timezone).date().isoformat()
            is_open = cal.is_trading_time(bar_utc)
            if current_day is None:
                current_day = day_str
                start_idx = idx
                in_session_count = 1 if is_open else 0
            elif day_str != current_day:
                raw_groups.append((current_day, start_idx, idx, in_session_count))
                current_day = day_str
                start_idx = idx
                in_session_count = 1 if is_open else 0
            else:
                if is_open:
                    in_session_count += 1
        if current_day is not None and start_idx < len(bars):
            raw_groups.append((current_day, start_idx, len(bars), in_session_count))

        excluded: dict[str, int] = {}
        active_counts = sorted(cnt for _, _, _, cnt in raw_groups if cnt > 0)
        median_active = active_counts[len(active_counts) // 2] if active_counts else 0
        min_required_bars = max(2, int(median_active * 0.5)) if median_active >= 4 else 1
        as_of_utc = cls._to_utc(as_of) if as_of is not None else None
        as_of_day = as_of_utc.astimezone(cal.timezone).date().isoformat() if as_of_utc is not None else None

        qualified: list[tuple[str, int, int]] = []
        for day_str, s_idx, e_idx, active_cnt in raw_groups:
            if active_cnt == 0:
                excluded["non_trading_day"] = excluded.get("non_trading_day", 0) + 1
                continue
            if as_of_utc is not None and as_of_day == day_str and median_active >= 4 and active_cnt < median_active:
                last_bar_utc = cls.bar_time_utc(bars[e_idx - 1])
                session_end = cal.current_session_end(last_bar_utc)
                local_d = last_bar_utc.astimezone(cal.timezone).date()
                natural_end = datetime.combine(local_d + timedelta(days=1), time.min, tzinfo=cal.timezone)
                boundary_utc = (
                    min(natural_end, session_end).astimezone(UTC)
                    if session_end is not None
                    else natural_end.astimezone(UTC)
                )
                if as_of_utc < boundary_utc:
                    excluded["unfinished_day"] = excluded.get("unfinished_day", 0) + 1
                    continue
            if active_cnt < min_required_bars:
                excluded["insufficient_coverage"] = excluded.get("insufficient_coverage", 0) + 1
                continue
            qualified.append((day_str, s_idx, e_idx))
        return qualified, excluded

    @classmethod
    def group_bars_by_trading_day(
        cls,
        bars: Sequence[KLineBar],
        *,
        session_config: SessionConfig | None = None,
        holidays: tuple[date, ...] = (),
        as_of: datetime | None = None,
    ) -> list[tuple[str, int, int]]:
        """按产品时区自然日、交易日历与行情覆盖将分钟 K 线聚合成有序的合格交易日区间 [start_idx, end_idx)。"""
        qualified, _ = cls.analyze_qualified_trading_days(
            bars,
            session_config=session_config,
            holidays=holidays,
            as_of=as_of,
        )
        return qualified

    @classmethod
    def intraday_purge_steps(
        cls,
        *,
        kline_interval: str,
        horizons: Sequence[HoldingPeriod] | None = None,
        execution_delay_seconds: float = 60.0,
        no_new_entry_before_close_minutes: int = 30,
    ) -> int:
        """计算日内隔离步数，覆盖最长标签持有期、执行延迟与日内退出缓冲。"""
        bar_sec = cls.interval_seconds(kline_interval)
        horizon_set = horizons or (HoldingPeriod.H1, HoldingPeriod.H4)
        max_h_step = max(cls.horizon_steps(h, kline_interval) for h in horizon_set)
        delay_bars = max(1, math.ceil(execution_delay_seconds / bar_sec))
        exit_buffer_bars = max(1, math.ceil((no_new_entry_before_close_minutes * 60.0) / bar_sec))
        return max_h_step + delay_bars + exit_buffer_bars

    @classmethod
    def compute_intraday_splits(
        cls,
        *,
        bars: Sequence[KLineBar],
        session_config: SessionConfig | None = None,
        kline_interval: str,
        horizons: Sequence[HoldingPeriod] | None = None,
        execution_delay_seconds: float = 60.0,
        no_new_entry_before_close_minutes: int = 30,
        holidays: tuple[date, ...] = (),
        fold_ratios: Sequence[tuple[float, float]] = ((0.40, 0.50), (0.50, 0.60), (0.60, 0.70)),
        holdout_start_date_after: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[list[tuple[int, int, int, int]], tuple[int, int, int, str, str], int]:
        """按完整交易日划分三折滚动验证与独立留出集，隔离期覆盖最长标签、延迟与退出缓冲。

        返回:
            三折列表 [(fit_end, test_start, test_end, val_days)],
            留出元组 (h_fit_end, h_test_start, h_test_end, h_start_date, h_end_date),
            总交易日数 total_trading_days
        """
        day_groups = cls.group_bars_by_trading_day(
            bars,
            session_config=session_config,
            holidays=holidays,
            as_of=as_of,
        )
        total_days = len(day_groups)
        purge_steps = cls.intraday_purge_steps(
            kline_interval=kline_interval,
            horizons=horizons,
            execution_delay_seconds=execution_delay_seconds,
            no_new_entry_before_close_minutes=no_new_entry_before_close_minutes,
        )

        def _find_purged_day_idx(fit_day_end: int) -> int:
            fit_bar_end = day_groups[fit_day_end - 1][2]
            for d_idx in range(fit_day_end, total_days):
                if day_groups[d_idx][1] - fit_bar_end >= purge_steps:
                    return d_idx
            return total_days

        folds: list[tuple[int, int, int, int]] = []
        for fit_ratio, end_ratio in fold_ratios:
            fit_day_end = max(1, int(total_days * fit_ratio))
            val_day_end = max(fit_day_end + 1, int(total_days * end_ratio))
            val_day_start = _find_purged_day_idx(fit_day_end)
            fit_bar_end = day_groups[fit_day_end - 1][2]
            if val_day_start >= val_day_end or val_day_end > total_days:
                folds.append((fit_bar_end, len(bars), len(bars), 0))
            else:
                test_start = day_groups[val_day_start][1]
                test_end = day_groups[val_day_end - 1][2]
                folds.append((fit_bar_end, test_start, test_end, val_day_end - val_day_start))

        # 留出集默认取尾部 30% 完整交易日；若指定连续复评的非重叠起点，则严格取其后的完整交易日
        if holdout_start_date_after is not None:
            eligible_start_day = next(
                (i for i, (d_str, _, _) in enumerate(day_groups) if d_str > holdout_start_date_after),
                total_days,
            )
            if eligible_start_day >= total_days:
                return folds, (len(bars), len(bars), len(bars), "", ""), total_days
            # 向前预留隔离期作为重训截止
            h_test_start = day_groups[eligible_start_day][1]
            h_fit_day_end = eligible_start_day
            while h_fit_day_end > 0 and h_test_start - day_groups[h_fit_day_end - 1][2] < purge_steps:
                h_fit_day_end -= 1
            if h_fit_day_end <= 0:
                return (
                    folds,
                    (0, h_test_start, len(bars), day_groups[eligible_start_day][0], day_groups[-1][0]),
                    total_days,
                )
            h_fit_end = day_groups[h_fit_day_end - 1][2]
            return (
                folds,
                (h_fit_end, h_test_start, len(bars), day_groups[eligible_start_day][0], day_groups[-1][0]),
                total_days,
            )

        h_fit_day_end = max(1, int(total_days * 0.70))
        h_test_day_start = _find_purged_day_idx(h_fit_day_end)
        h_fit_end = day_groups[h_fit_day_end - 1][2]
        if h_test_day_start >= total_days:
            return folds, (h_fit_end, len(bars), len(bars), "", ""), total_days
        h_test_start = day_groups[h_test_day_start][1]
        h_start_date = day_groups[h_test_day_start][0]
        h_end_date = day_groups[-1][0]
        return folds, (h_fit_end, h_test_start, len(bars), h_start_date, h_end_date), total_days

    @classmethod
    def build_horizon_candidates(
        cls,
        kline_interval: str,
        candidate_horizons: Sequence[HoldingPeriod] | None = None,
    ) -> tuple[tuple[HoldingPeriod, ...], ...]:
        """根据 K 线周期与可选候选持有期池构造去重后的搜索组合（含全部单周期与代表性多周期组合）。"""
        if not candidate_horizons:
            return cls.DAY_HORIZON_CANDIDATES if kline_interval == "day" else cls.INTRADAY_HORIZON_CANDIDATES
        unique = tuple(dict.fromkeys(candidate_horizons))
        pool = set(unique)
        ordered: list[tuple[HoldingPeriod, ...]] = []
        has_multi_week = bool(pool & {HoldingPeriod.W2, HoldingPeriod.M1})
        if has_multi_week:
            # 波段搜索优先评估可覆盖往返手续费与点差的中长周期组合，避免预算优先消耗在高频费率拖累的 1d 上
            if {HoldingPeriod.W1, HoldingPeriod.W2}.issubset(pool):
                ordered.append((HoldingPeriod.W1, HoldingPeriod.W2))
            if {HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2}.issubset(pool):
                ordered.append((HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2))
            for preferred in (
                HoldingPeriod.W1,
                HoldingPeriod.W2,
                HoldingPeriod.M1,
            ):
                if preferred in pool:
                    ordered.append((preferred,))
            if {HoldingPeriod.D1, HoldingPeriod.W1}.issubset(pool):
                ordered.append((HoldingPeriod.D1, HoldingPeriod.W1))
            for horizon in unique:
                ordered.append((horizon,))
            if len(unique) > 1:
                ordered.append(unique)
            return tuple(dict.fromkeys(ordered))
        if HoldingPeriod.D1 in pool and HoldingPeriod.W1 in pool:
            ordered.append((HoldingPeriod.D1, HoldingPeriod.W1))
        for horizon in unique:
            ordered.append((horizon,))
        if {HoldingPeriod.W1, HoldingPeriod.W2}.issubset(pool):
            ordered.append((HoldingPeriod.W1, HoldingPeriod.W2))
        if {HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2}.issubset(pool):
            ordered.append((HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2))
        if len(unique) > 1:
            ordered.append(unique)
        return tuple(dict.fromkeys(ordered))

    @classmethod
    def global_purge_steps(
        cls,
        kline_interval: str,
        horizons: Sequence[HoldingPeriod] | None = None,
    ) -> int:
        """返回候选空间与当前请求共用的最大持有期隔离步数，保证搜索与复盘留出边界一致。"""
        horizon_sets = cls.DAY_HORIZON_CANDIDATES if kline_interval == "day" else cls.INTRADAY_HORIZON_CANDIDATES
        max_step = max(cls.horizon_steps(h, kline_interval) for h_tuple in horizon_sets for h in h_tuple)
        if horizons:
            max_step = max(max_step, max(cls.horizon_steps(h, kline_interval) for h in horizons))
        return max_step

    @classmethod
    def compute_holdout_split(
        cls,
        *,
        total_bars: int,
        kline_interval: str,
        horizons: Sequence[HoldingPeriod] | None = None,
        fit_end: int | None = None,
    ) -> tuple[int, int, int]:
        """按显式训练边界或默认 70%/30% 切分，并按统一候选空间最大持有期隔离。"""
        purge_steps = cls.global_purge_steps(kline_interval, horizons=horizons)
        if fit_end is None:
            fit_end = int(total_bars * 0.70)
        test_start = fit_end + purge_steps
        test_end = total_bars
        return fit_end, test_start, test_end

    @classmethod
    def bar_available_at_utc(cls, bar: KLineBar) -> datetime:
        """返回 K 线收盘信息实际可用的 UTC 时刻（严格不早于 bar_time）。"""
        bar_ts = cls.bar_time_utc(bar)
        if bar.available_at is not None:
            return max(bar_ts, cls._to_utc(bar.available_at))
        return max(bar_ts, cls._to_utc(bar.collected_at))

    @classmethod
    def dedupe_bars(cls, bars: Sequence[KLineBar]) -> list[KLineBar]:
        """按 bar_time 去重并升序排列 K 线序列。"""
        by_time: dict[datetime, KLineBar] = {}
        for bar in bars:
            by_time[cls.bar_time_utc(bar)] = bar
        return [by_time[ts] for ts in sorted(by_time)]

    @classmethod
    def horizon_steps(cls, horizon: HoldingPeriod, interval: str) -> int:
        """将持有期映射为指定 K 线周期的步数。"""
        bars_per_day = cls._INTERVAL_BARS_PER_DAY.get(interval, 1)
        days = cls._HORIZON_DAYS.get(horizon, 1.0)
        return max(1, round(days * bars_per_day))

    @classmethod
    def compute_bars_hash(
        cls,
        bars: Sequence[KLineBar],
        *,
        include_exec_open_time: bool = False,
    ) -> str:
        """按评估实际使用的浮点精度计算排序后行情快照的确定性 SHA256 哈希。"""
        trade_dates = cls.observed_trade_dates(bars) if include_exec_open_time else None
        digest = hashlib.sha256()
        for bar in bars:
            payload: dict[str, object] = {
                "product_code": bar.product_code,
                "interval": bar.interval,
                "source": bar.source,
                "bar_time": cls.bar_time_utc(bar).isoformat(),
                "trade_date": bar.trade_date,
                "available_at": cls._to_utc(bar.available_at).isoformat() if bar.available_at is not None else None,
                "open": repr(float(bar.open_price)),
                "high": repr(float(bar.high_price)),
                "low": repr(float(bar.low_price)),
                "close": repr(float(bar.close_price)),
                "volume": None if bar.volume is None else repr(float(bar.volume)),
                "turnover": None if bar.turnover is None else repr(float(bar.turnover)),
            }
            if include_exec_open_time:
                payload["exec_open_time"] = cls.bar_executable_open_time_utc(
                    bar,
                    observed_trade_dates=trade_dates,
                ).isoformat()
            digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    @classmethod
    def compute_factor_coverage(cls, factor_rows: Sequence[dict[str, float | None]]) -> dict[str, float]:
        """统计各底座因子组在给定区间内的实际非空有限覆盖率。"""
        if not factor_rows:
            return {"timesfm": 0.0, "kronos": 0.0, "hmm": 0.0, "tabular": 0.0}
        all_keys = sorted({k for row in factor_rows for k in row})
        groups: dict[str, list[str]] = {
            "timesfm": [k for k in all_keys if k.startswith("timesfm_")],
            "kronos": [k for k in all_keys if k.startswith("kronos_")],
            "hmm": [k for k in all_keys if k.startswith("hmm_")],
            "tabular": [k for k in all_keys if not k.startswith(("timesfm_", "kronos_", "hmm_"))],
        }
        coverage: dict[str, float] = {}
        for group_name, cols in groups.items():
            if not cols:
                coverage[group_name] = 0.0
                continue
            total = len(factor_rows) * len(cols)
            present = 0
            for row in factor_rows:
                for col in cols:
                    val = row.get(col)
                    if val is not None and math.isfinite(float(val)):
                        present += 1
            coverage[group_name] = round(present / total, 4) if total > 0 else 0.0
        return coverage

    @classmethod
    def generate_oof_hmm_states(
        cls,
        hmm_obs: NDArray[np.float64],
        *,
        split_idx: int,
        n_states: int,
        fit_start: int = 0,
        seed: int = 42,
    ) -> tuple[int, dict[int, HMMRegimeState]]:
        """按时间扩展滚动拟合 HMM，每折仅用历史前缀拟合参数并输出验证区间的严格折外状态。"""
        min_fit = max(n_states * 4, 16)
        fit_size = split_idx - fit_start
        min_train = fit_start + max(min_fit, min(fit_size // 3, fit_size - 16))
        if split_idx - min_train < 4:
            raise ValueError(f"训练区间长度 {split_idx} 不足以执行滚动折外 HMM 拟合")

        val_span = split_idx - min_train
        n_folds = min(4, max(2, val_span // 8))
        boundaries = np.linspace(min_train, split_idx, n_folds + 1, dtype=int).tolist()
        oof_states: dict[int, HMMRegimeState] = {}
        for fold_idx in range(len(boundaries) - 1):
            val_start = int(boundaries[fold_idx])
            val_end = int(boundaries[fold_idx + 1])
            if val_end <= val_start:
                continue
            fold_agent = HMMRegimeAgent(n_states=n_states, seed=seed).fit(hmm_obs[fit_start:val_start])
            filtered = fold_agent.filter_causal(hmm_obs[:val_end])
            for idx in range(val_start, val_end):
                oof_states[idx] = filtered[idx]
        return min_train, oof_states

    @classmethod
    def find_next_executable_bar(
        cls,
        bars: Sequence[KLineBar],
        signal_idx: int,
        signal_available_at: datetime,
        *,
        end_idx: int | None = None,
        strict_open_time: bool = True,
        observed_trade_dates: frozenset[date] | None = None,
    ) -> int | None:
        """在信号产生并可用之后，于当前窗口内寻找首个可执行 K 线。"""
        limit = len(bars) if end_idx is None else min(len(bars), end_idx)
        for candidate_idx in range(signal_idx + 1, limit):
            if strict_open_time:
                exec_open = cls.bar_executable_open_time_utc(
                    bars[candidate_idx],
                    observed_trade_dates=observed_trade_dates,
                )
                if exec_open > signal_available_at:
                    return candidate_idx
            else:
                if cls.bar_time_utc(bars[candidate_idx]) >= signal_available_at:
                    return candidate_idx
        return None

    @classmethod
    def simulate_strategy(
        cls,
        *,
        bars: Sequence[KLineBar],
        start_idx: int,
        signals: Sequence[int],
        fee_rule: FeeRule,
        spread_pct: float,
        use_state_machine: bool,
        use_portfolio_gate: bool,
        max_gold_exposure_pct: float,
        instrument_id: str,
        cooldown_seconds: float = 0.0,
        proposed_position_pct: float = 0.50,
        other_instruments_exposure_cny: float = 0.0,
        end_idx: int | None = None,
        strict_open_time: bool = True,
        observed_trade_dates: frozenset[date] | None = None,
        execution_log: list[dict[str, Any]] | None = None,
        max_holding_days: int | None = None,
        spread_multiplier: float = 1.0,
        extra_slippage_bps: float = 0.0,
        extra_delay_bars: int = 0,
        extra_delay_seconds: float = 0.0,
        session_calendar: SessionCalendar | None = None,
        news_engine: NewsRiskEngine | None = None,
        daily_loss_trigger_pct: float | None = None,
        weekly_loss_trigger_pct: float | None = None,
        metrics_sink: dict[str, Any] | None = None,
        trailing_stop_vol_mult: float = 0.0,
        take_profit_vol_mult: float = 0.0,
        trailing_stop_vol_scale: Literal["bar", "daily_atr"] = "bar",
        signal_horizons: Sequence[HoldingPeriod | None] | None = None,
        allow_horizon_rollover: bool = False,
    ) -> tuple[float, float, float, float, int, float, int]:
        """在严格样本外区间按行情可用时刻与下一可执行报价回放策略，返回绩效与风控拦截统计。"""
        initial_cash = cls.DEFAULT_INITIAL_CASH_CNY
        cash = initial_cash
        grams = 0.0
        entry_cost = 0.0
        effective_spread = max(0.0, spread_pct * max(1.0, spread_multiplier))
        half_spread = effective_spread / 2.0
        extra_slip_rate = max(0.0, extra_slippage_bps) / 10000.0
        trade_count = 0
        wins = 0
        total_fees = 0.0
        explicit_fee_cny = 0.0
        slippage_cost_cny = 0.0
        turnover_cny = 0.0
        realized_pnl_cny = 0.0
        active_trade_dates: set[date] = set()
        holding_days_list: list[float] = []
        entry_exec_ts: datetime | None = None
        blocked_count = 0
        holding_period_limit = timedelta(days=max_holding_days) if max_holding_days is not None else None
        expiry: tuple[datetime, int, datetime] | None = None
        active_entry_horizon: HoldingPeriod = HoldingPeriod.D1
        active_source_freq: str = bars[start_idx].interval if start_idx < len(bars) else "m15"
        active_planned_exit_ts: datetime | None = None
        active_scheduled_td: int | None = None
        daily_equity_by_date: dict[date, float] = {}
        entry_fill_price = 0.0
        peak_close_price = 0.0
        dynamic_exit: tuple[int, int, datetime, str] | None = None
        current_day_key: date | None = None
        day_start_equity = initial_cash
        current_week_key: tuple[int, int] | None = None
        week_start_equity = initial_cash

        state_machine = PositionStateMachine(cooldown_seconds=cooldown_seconds) if use_state_machine else None
        daily_atr_series: list[float] | None = (
            cls._compute_causal_daily_atr_series(bars)
            if trailing_stop_vol_scale == "daily_atr" and (trailing_stop_vol_mult > 0.0 or take_profit_vol_mult > 0.0)
            else None
        )
        equity_curve: list[float] = []
        if end_idx is None:
            window_end = min(len(bars), start_idx + len(signals))
        else:
            window_end = min(len(bars), end_idx, start_idx + len(signals))
        if window_end <= start_idx:
            return 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0

        trade_dates = (
            observed_trade_dates
            if observed_trade_dates is not None
            else (cls.observed_trade_dates(bars) if strict_open_time else None)
        )
        # 将每根信号柱按其 available_at 映射到当前窗口内首个可执行 K 线（窗口外成交丢弃）
        scheduled_signals: dict[int, tuple[int, datetime, int]] = {}
        for offset in range(window_end - start_idx):
            sig = signals[offset]
            if sig == 0:
                continue
            sig_idx = start_idx + offset
            sig_avail = cls.bar_available_at_utc(bars[sig_idx])
            effective_avail = (
                sig_avail + timedelta(seconds=max(0.0, extra_delay_seconds)) if extra_delay_seconds > 0.0 else sig_avail
            )
            exec_idx = cls.find_next_executable_bar(
                bars,
                sig_idx,
                effective_avail,
                end_idx=window_end,
                strict_open_time=strict_open_time,
                observed_trade_dates=trade_dates,
            )
            if exec_idx is not None:
                delayed_idx = exec_idx + max(0, int(extra_delay_bars))
                if delayed_idx < window_end:
                    scheduled_signals[delayed_idx] = (sig_idx, sig_avail, sig)

        cost_calc = CostCalculator(fee_rule)
        for idx in range(start_idx, window_end):
            bar = bars[idx]
            exec_ts = (
                cls.bar_executable_open_time_utc(bar, observed_trade_dates=trade_dates)
                if strict_open_time
                else cls.bar_time_utc(bar)
            )
            exec_open = bar.open_price
            open_ask = exec_open * (1.0 + half_spread + extra_slip_rate)
            open_bid = exec_open * max(1e-8, 1.0 - half_spread - extra_slip_rate)
            close_bid = bar.close_price * max(1e-8, 1.0 - half_spread - extra_slip_rate)

            local_day = exec_ts.astimezone(cls._SHANGHAI).date()
            iso_cal = local_day.isocalendar()
            week_key = (iso_cal.year, iso_cal.week)
            equity_at_open = cash + grams * open_bid
            if current_day_key != local_day:
                current_day_key = local_day
                day_start_equity = equity_at_open
            if current_week_key != week_key:
                current_week_key = week_key
                week_start_equity = equity_at_open

            pending = scheduled_signals.get(idx)
            expired = expiry is not None and exec_ts >= expiry[0]
            exit_reason = "MODEL_SIGNAL"
            if expiry is not None and expired:
                loss_breached = (
                    weekly_loss_trigger_pct is not None
                    and week_start_equity > 0.0
                    and (week_start_equity - equity_at_open) / week_start_equity >= weekly_loss_trigger_pct
                ) or (
                    daily_loss_trigger_pct is not None
                    and day_start_equity > 0.0
                    and (day_start_equity - equity_at_open) / day_start_equity >= daily_loss_trigger_pct
                )
                can_rollover = (
                    allow_horizon_rollover
                    and holding_period_limit is None
                    and grams > 1e-8
                    and not loss_breached
                    and (pending is None or pending[2] >= 0)
                    and (dynamic_exit is None or idx < dynamic_exit[0])
                )
                if can_rollover:
                    rollover_td = active_scheduled_td if active_scheduled_td and active_scheduled_td > 0 else 1
                    active_planned_exit_ts = cls._add_trading_days(exec_ts, rollover_td, calendar=session_calendar)
                    expiry = (active_planned_exit_ts, idx, exec_ts)
                else:
                    pending = (expiry[1], expiry[2], -1)
                    exit_reason = "MAX_HOLDING_DAYS"
            if (
                exit_reason != "MAX_HOLDING_DAYS"
                and dynamic_exit is not None
                and idx >= dynamic_exit[0]
                and grams > 1e-8
            ):
                pending = (dynamic_exit[1], dynamic_exit[2], -1)
                exit_reason = dynamic_exit[3]
            if pending is not None:
                sig_idx, sig_avail, sig = pending
                if sig > 0 and grams <= 1e-8:
                    # 周末风险窗口、新闻/宏观事件锁仓及日/周亏损熔断前置拦截新开仓
                    pre_block_reason: str | None = None
                    if session_calendar is not None and session_calendar.is_in_weekend_risk_window(exec_ts):
                        pre_block_reason = "WEEKEND_RISK_WINDOW"
                    elif news_engine is not None:
                        ev_locked, _ = news_engine.is_event_locked(exec_ts)
                        if ev_locked:
                            pre_block_reason = "EVENT_LOCK"
                        elif news_engine.get_active_risk_flags(exec_ts):
                            pre_block_reason = "NEWS_RISK_ACTIVE"
                    if (
                        pre_block_reason is None
                        and weekly_loss_trigger_pct is not None
                        and week_start_equity > 0.0
                        and (week_start_equity - equity_at_open) / week_start_equity >= weekly_loss_trigger_pct
                    ):
                        pre_block_reason = "WEEKLY_LOSS_LIMIT_BREACHED"
                    if (
                        pre_block_reason is None
                        and daily_loss_trigger_pct is not None
                        and day_start_equity > 0.0
                        and (day_start_equity - equity_at_open) / day_start_equity >= daily_loss_trigger_pct
                    ):
                        pre_block_reason = "DAILY_LOSS_LIMIT_BREACHED"
                    if pre_block_reason is not None:
                        blocked_count += 1
                        if execution_log is not None:
                            execution_log.append(
                                {
                                    "action": "BLOCKED",
                                    "reason": pre_block_reason,
                                    "signal_idx": sig_idx,
                                    "signal_available_at": sig_avail,
                                    "exec_idx": idx,
                                    "exec_time": exec_ts,
                                }
                            )
                        equity_curve.append(cash + grams * close_bid)
                        continue
                    if state_machine is not None:
                        ok, sm_reason = state_machine.can_open_position(instrument_id, as_of=exec_ts)
                        if not ok:
                            blocked_count += 1
                            if execution_log is not None:
                                execution_log.append(
                                    {
                                        "action": "BLOCKED",
                                        "reason": sm_reason,
                                        "signal_idx": sig_idx,
                                        "signal_available_at": sig_avail,
                                        "exec_idx": idx,
                                        "exec_time": exec_ts,
                                    }
                                )
                            equity_curve.append(cash + grams * close_bid)
                            continue
                    alloc_cny = min(cash, equity_at_open * proposed_position_pct)
                    if use_portfolio_gate:
                        exposures: dict[str, float] = {instrument_id: grams * open_bid}
                        if other_instruments_exposure_cny > 0.0:
                            exposures["__OTHER_GOLD__"] = other_instruments_exposure_cny
                        allowed, _, pg_reason = RiskEngine.check_portfolio_exposure(
                            instrument_exposures_cny=exposures,
                            proposed_delta_cny=alloc_cny,
                            total_equity_cny=equity_at_open,
                            max_gold_exposure_pct=max_gold_exposure_pct,
                        )
                        if not allowed:
                            blocked_count += 1
                            if execution_log is not None:
                                execution_log.append(
                                    {
                                        "action": "BLOCKED",
                                        "reason": pg_reason,
                                        "signal_idx": sig_idx,
                                        "signal_available_at": sig_avail,
                                        "exec_idx": idx,
                                        "exec_time": exec_ts,
                                    }
                                )
                            equity_curve.append(cash + grams * close_bid)
                            continue
                    chosen_horizon = HoldingPeriod.D1
                    has_explicit_horizon = False
                    sig_offset = sig_idx - start_idx
                    if (
                        signal_horizons is not None
                        and 0 <= sig_offset < len(signal_horizons)
                        and signal_horizons[sig_offset] is not None
                    ):
                        picked_h = signal_horizons[sig_offset]
                        if picked_h is not None:
                            chosen_horizon = picked_h
                            has_explicit_horizon = True
                    active_entry_horizon = chosen_horizon
                    active_source_freq = bar.interval
                    horizon_trading_days_map = {
                        HoldingPeriod.H1: 1,
                        HoldingPeriod.H4: 1,
                        HoldingPeriod.D1: 1,
                        HoldingPeriod.D3: 3,
                        HoldingPeriod.W1: 5,
                        HoldingPeriod.W2: 10,
                        HoldingPeriod.M1: 21,
                    }
                    horizon_td = horizon_trading_days_map.get(chosen_horizon, 1)
                    planned_td = min(horizon_td, max_holding_days) if max_holding_days is not None else horizon_td
                    active_scheduled_td = planned_td
                    active_planned_exit_ts = cls._add_trading_days(exec_ts, planned_td, calendar=session_calendar)
                    if state_machine is not None:
                        state_machine.begin_entry(
                            instrument_id,
                            source_freq=bar.interval,
                            entry_horizon=chosen_horizon,
                            as_of=exec_ts,
                        )
                    unit_cash_out = cost_calc.entry_cash_out(1.0, open_ask)
                    bought_g = alloc_cny / max(unit_cash_out, 1e-8)
                    gross_buy = bought_g * open_ask
                    buy_fee = max(0.0, alloc_cny - gross_buy)
                    buy_slip = max(0.0, bought_g * (open_ask - exec_open))
                    cash -= alloc_cny
                    grams += bought_g
                    entry_cost = alloc_cny
                    entry_exec_ts = exec_ts
                    entry_fill_price = open_ask
                    peak_close_price = max(open_ask, float(bar.close_price))
                    dynamic_exit = None
                    turnover_cny += gross_buy
                    explicit_fee_cny += buy_fee
                    slippage_cost_cny += buy_slip
                    if has_explicit_horizon:
                        expiry = (active_planned_exit_ts, idx, exec_ts)
                    elif holding_period_limit is not None:
                        expiry = (exec_ts + holding_period_limit, idx, exec_ts)
                    total_fees += buy_fee + buy_slip
                    if state_machine is not None:
                        state_machine.confirm_entry_filled(instrument_id, as_of=exec_ts)
                    if execution_log is not None:
                        execution_log.append(
                            {
                                "action": "BUY",
                                "signal_idx": sig_idx,
                                "signal_available_at": sig_avail,
                                "exec_idx": idx,
                                "exec_time": exec_ts,
                                "exec_price": round(open_ask, 6),
                                "filled_grams": round(bought_g, 6),
                                "fee_cny": round(buy_fee, 4),
                                "amount_cny": round(alloc_cny, 4),
                                "entry_horizon": chosen_horizon.value,
                                "source_freq": active_source_freq,
                                "scheduled_exit_trading_days": active_scheduled_td,
                                "planned_exit_time": active_planned_exit_ts,
                            }
                        )
                elif sig < 0 and grams > 1e-8:
                    if (
                        state_machine is not None
                        and state_machine.get_state(instrument_id, as_of=exec_ts).state == PositionState.LONG
                    ):
                        state_machine.begin_exit(instrument_id, as_of=exec_ts)
                    gross = grams * open_bid
                    sell_fee = gross * fee_rule.sell_fee_rate
                    sell_slip = max(0.0, grams * (exec_open - open_bid))
                    net_proceeds = gross - sell_fee
                    total_fees += sell_fee + sell_slip
                    explicit_fee_cny += sell_fee
                    slippage_cost_cny += sell_slip
                    turnover_cny += gross
                    realized_pnl_cny += net_proceeds - entry_cost
                    active_trade_dates.add(local_day)
                    sold_grams = grams
                    actual_hold_days = (
                        round(max(0.0, (exec_ts - entry_exec_ts).total_seconds() / 86400.0), 4)
                        if entry_exec_ts is not None
                        else 0.0
                    )
                    actual_hold_td = (
                        cls._count_trading_days_between(entry_exec_ts, exec_ts, calendar=session_calendar)
                        if entry_exec_ts is not None
                        else 0
                    )
                    if entry_exec_ts is not None:
                        holding_days_list.append(actual_hold_days)
                    if net_proceeds > entry_cost:
                        wins += 1
                    trade_count += 1
                    cash += net_proceeds
                    grams = 0.0
                    entry_cost = 0.0
                    entry_exec_ts = None
                    entry_fill_price = 0.0
                    peak_close_price = 0.0
                    dynamic_exit = None
                    expiry = None
                    if (
                        state_machine is not None
                        and state_machine.get_state(instrument_id, as_of=exec_ts).state == PositionState.EXIT_PENDING
                    ):
                        state_machine.confirm_exit_filled(instrument_id, remaining_grams=0.0, as_of=exec_ts)
                    delay_reason: str | None = None
                    if (
                        exit_reason == "MAX_HOLDING_DAYS"
                        and active_planned_exit_ts is not None
                        and exec_ts > active_planned_exit_ts + timedelta(hours=1)
                    ):
                        delay_reason = "DELAYED_BY_CLOSURE_OR_GAP"
                    if execution_log is not None:
                        execution_log.append(
                            {
                                "action": "SELL",
                                "reason": exit_reason,
                                "delay_reason": delay_reason,
                                "signal_idx": sig_idx,
                                "signal_available_at": sig_avail,
                                "exec_idx": idx,
                                "exec_time": exec_ts,
                                "exec_price": round(open_bid, 6),
                                "filled_grams": round(sold_grams, 6),
                                "fee_cny": round(sell_fee, 4),
                                "net_proceeds_cny": round(net_proceeds, 4),
                                "entry_horizon": active_entry_horizon.value,
                                "source_freq": active_source_freq,
                                "scheduled_exit_trading_days": active_scheduled_td,
                                "planned_exit_time": active_planned_exit_ts,
                                "actual_holding_days": actual_hold_days,
                                "actual_holding_trading_days": actual_hold_td,
                            }
                        )
                    active_planned_exit_ts = None
                    active_scheduled_td = None

            # 柱末因果检查波动率自适应追踪止损与动态止盈，仅预约次柱及以后可执行卖出
            if grams > 1e-8 and dynamic_exit is None and (trailing_stop_vol_mult > 0.0 or take_profit_vol_mult > 0.0):
                curr_close = float(bar.close_price)
                if curr_close > peak_close_price:
                    peak_close_price = curr_close
                bar_avail = cls.bar_available_at_utc(bar)
                if entry_exec_ts is not None and bar_avail > entry_exec_ts:
                    bar_vol = (
                        daily_atr_series[idx]
                        if daily_atr_series is not None
                        else cls._compute_causal_bar_vol(bars, idx)
                    )
                    if bar_vol > 0.0:
                        trigger_reason: str | None = None
                        if trailing_stop_vol_mult > 0.0 and peak_close_price > 0.0:
                            stop_dist = max(1e-4, trailing_stop_vol_mult * bar_vol)
                            if curr_close <= peak_close_price * (1.0 - stop_dist):
                                trigger_reason = "TRAILING_STOP"
                        if trigger_reason is None and take_profit_vol_mult > 0.0 and entry_fill_price > 0.0:
                            tp_dist = (
                                max(1e-4, take_profit_vol_mult * bar_vol) + fee_rule.sell_fee_rate + effective_spread
                            )
                            if curr_close >= entry_fill_price * (1.0 + tp_dist):
                                trigger_reason = "TAKE_PROFIT"
                        if trigger_reason is not None:
                            next_exec = cls.find_next_executable_bar(
                                bars,
                                idx,
                                bar_avail,
                                end_idx=window_end,
                                strict_open_time=strict_open_time,
                                observed_trade_dates=trade_dates,
                            )
                            if next_exec is not None:
                                delayed_next = next_exec + max(0, int(extra_delay_bars))
                                if delayed_next < window_end:
                                    dynamic_exit = (delayed_next, idx, bar_avail, trigger_reason)

            bar_equity = cash + grams * close_bid
            equity_curve.append(bar_equity)
            daily_equity_by_date[local_day] = bar_equity

        # 期末按最后收盘买价估值（若持仓则计入退出费用，同时显式报告未平仓克数与未实现损益）
        last_bar = bars[window_end - 1]
        last_bid = last_bar.close_price * max(1e-8, 1.0 - half_spread - extra_slip_rate)
        final_equity = cost_calc.net_realizable_equity(cash, 0.0, grams, last_bid)
        if not equity_curve:
            equity_curve = [final_equity]
        else:
            equity_curve[-1] = final_equity
        if daily_equity_by_date:
            last_day_key = max(daily_equity_by_date.keys())
            daily_equity_by_date[last_day_key] = final_equity

        # 按交易日净值序列计算真实日夏普比率（含首日相对初始资金收益，平坦净值与样本不足返回 0.0）
        daily_sharpe_ratio: float | None = None
        sorted_daily_keys = sorted(daily_equity_by_date.keys())
        daily_equity_series = {d.isoformat(): round(float(daily_equity_by_date[d]), 4) for d in sorted_daily_keys}
        if len(sorted_daily_keys) >= 2:
            daily_arr = np.asarray(
                [initial_cash, *(daily_equity_by_date[d] for d in sorted_daily_keys)],
                dtype=np.float64,
            )
            d_rets = np.diff(daily_arr) / np.maximum(daily_arr[:-1], 1e-8)
            d_std = float(np.std(d_rets))
            daily_sharpe_ratio = round((float(np.mean(d_rets)) / d_std) * math.sqrt(252.0), 4) if d_std > 1e-9 else 0.0
        elif len(sorted_daily_keys) == 1:
            daily_sharpe_ratio = 0.0

        # 最大回撤包含初始净值，避免遗漏首柱亏损回撤
        mdd_arr = np.asarray([initial_cash, *equity_curve], dtype=np.float64)
        peaks = np.maximum.accumulate(mdd_arr)
        drawdowns = (peaks - mdd_arr) / np.maximum(peaks, 1e-8)
        mdd_pct = float(np.max(drawdowns)) * 100.0

        total_ret_pct = (final_equity / initial_cash - 1.0) * 100.0
        # 主夏普统一采用按交易日净值计算的真实日夏普，避免用逐柱收益乘 sqrt(252) 虚增
        sharpe = float(daily_sharpe_ratio) if daily_sharpe_ratio is not None else 0.0
        win_rate = (wins / trade_count) if trade_count > 0 else 0.0
        fee_drag_pct = (total_fees / initial_cash) * 100.0
        open_positions_at_boundary = 1 if grams > 1e-8 else 0
        unrealized_pnl_cny = round((final_equity - initial_cash) - realized_pnl_cny, 2)
        valuation_source = "proxy_close_mark_to_market" if grams > 1e-8 else "cash_only"
        if metrics_sink is not None:
            metrics_sink.update(
                {
                    "realized_net_pnl_cny": round(realized_pnl_cny, 2),
                    "unrealized_pnl_cny": unrealized_pnl_cny,
                    "ending_grams": round(grams, 6),
                    "open_positions_at_boundary": open_positions_at_boundary,
                    "valuation_source": valuation_source,
                    "initial_equity_cny": round(initial_cash, 2),
                    "daily_equity_series": daily_equity_series,
                    "daily_sharpe_ratio": daily_sharpe_ratio,
                    "stability_score": daily_sharpe_ratio,
                    "total_net_pnl_cny": round(final_equity - initial_cash, 2),
                    "fee_cost_cny": round(explicit_fee_cny, 2),
                    "slippage_cost_cny": round(slippage_cost_cny, 2),
                    "turnover_ratio": round(turnover_cny / initial_cash, 4),
                    "active_trade_days": len(active_trade_dates),
                    "avg_holding_days": round(float(np.mean(holding_days_list)), 2) if holding_days_list else 0.0,
                }
            )
        return (
            round(total_ret_pct, 4),
            round(sharpe, 4),
            round(mdd_pct, 4),
            round(win_rate, 4),
            trade_count,
            round(fee_drag_pct, 4),
            blocked_count,
        )

    @classmethod
    def compute_session_diagnostics(
        cls,
        *,
        bars: Sequence[KLineBar],
        session_mode: SessionMode,
        session_ablation: SessionFactorAblation | None = None,
        spread_pct: float = 0.002,
        execution_mode: Literal["proxy_v0", "bank_quote_v1"] = "proxy_v0",
        quotes: Sequence[QuoteRaw] | None = None,
        ask_bars: Sequence[KLineBar] | None = None,
        max_quote_age_seconds: float = 60.0,
        extra_slippage_bps: float = 0.0,
        min_verified_quote_coverage: float = 0.80,
    ) -> SessionModeDiagnostics:
        """按盘型、各国际盘段及欧盘/美盘重叠区间汇总样本量、重叠去重、可成交覆盖与执行校验诊断。"""
        resolved_ablation = session_ablation or SessionFactorEngine.default_ablation_for_mode(session_mode)
        engine = MarketSessionEngine()
        buckets = ("asia", "europe", "us", "eu_us_overlap", "off_session")
        sample_counts: dict[str, int] = dict.fromkeys(buckets, 0)
        decision_sets: dict[str, set[datetime]] = {b: set() for b in buckets}
        tradable_counts: dict[str, int] = dict.fromkeys(buckets, 0)
        quote_bar_counts: dict[str, int] = dict.fromkeys(buckets, 0)
        spread_sums: dict[str, float] = dict.fromkeys(buckets, 0.0)
        obs_bid_ask_counts: dict[str, int] = dict.fromkeys(buckets, 0)
        obs_bid_ask_spread_sums: dict[str, float] = dict.fromkeys(buckets, 0.0)
        gap_pcts: dict[str, list[float]] = {b: [] for b in buckets}

        # 预处理同周期历史卖一 K 线（如 dukascopy_ask），仅用于历史点差诊断，不替代真实银行双边报价
        ask_by_time: dict[datetime, tuple[datetime, float]] = {}
        if ask_bars:
            for ab in ask_bars:
                if ab.close_price <= 0.0:
                    continue
                ask_by_time[cls.bar_time_utc(ab)] = (cls.bar_available_at_utc(ab), float(ab.close_price))
        total_obs_bid_ask_count = 0
        total_obs_bid_ask_spread_sum = 0.0

        # 预处理真实非合成双边银行报价，按可用时间排序用于 O(log M) 因果匹配
        valid_quotes: list[tuple[datetime, float]] = []
        if quotes:
            for q in quotes:
                if q.is_synthetic or q.quality_state != DataQualityState.NORMAL or not q.is_tradable:
                    continue
                if q.bid_price <= 0.0 or q.ask_price < q.bid_price:
                    continue
                q_ts = cls._to_utc(q.available_at or q.quote_at)
                mid = 0.5 * (float(q.bid_price) + float(q.ask_price))
                q_spread = (float(q.ask_price) - float(q.bid_price)) / max(mid, 1e-8)
                valid_quotes.append((q_ts, q_spread))
            valid_quotes.sort(key=operator.itemgetter(0))
        quote_times = [item[0] for item in valid_quotes]

        seen_ts: set[datetime] = set()
        duplicate_removed = 0
        allowed_entries = 0
        prev_bar_ts: datetime | None = None
        prev_close: float | None = None

        for bar in bars:
            bar_ts = cls.bar_time_utc(bar)
            info = engine.classify(bar_ts)
            is_dup = bar_ts in seen_ts
            if is_dup:
                duplicate_removed += 1
            else:
                seen_ts.add(bar_ts)
                if engine.is_entry_allowed(bar_ts, session_mode):
                    allowed_entries += 1

            # 匹配截至当前 K 线可用时刻的最新真实银行双边报价
            bar_avail = cls.bar_available_at_utc(bar)
            has_real_quote = False
            matched_spread = spread_pct
            if quote_times:
                pos = bisect_right(quote_times, bar_avail) - 1
                if pos >= 0 and (bar_avail - quote_times[pos]).total_seconds() <= max_quote_age_seconds:
                    has_real_quote = True
                    matched_spread = valid_quotes[pos][1]

            # 匹配同期历史卖一 K 线以记录实际买卖点差诊断（严格要求 ask.available_at <= bar_avail）
            obs_bid_ask_spread: float | None = None
            ask_entry = ask_by_time.get(bar_ts)
            if ask_entry is not None and ask_entry[0] <= bar_avail:
                bid_close = float(bar.close_price)
                ask_close = ask_entry[1]
                if bid_close > 0.0 and ask_close >= bid_close:
                    mid_px = 0.5 * (bid_close + ask_close)
                    obs_bid_ask_spread = (ask_close - bid_close) / max(mid_px, 1e-8)
                    total_obs_bid_ask_count += 1
                    total_obs_bid_ask_spread_sum += obs_bid_ask_spread

            # 统计跨休市或隔夜跳空（相邻 K 线间隔 >= 4 小时或跨维护休市切日）
            abs_gap_pct: float | None = None
            if prev_bar_ts is not None and prev_close is not None and prev_close > 0.0:
                delta_hours = (bar_ts - prev_bar_ts).total_seconds() / 3600.0
                if delta_hours >= 4.0:
                    abs_gap_pct = abs(float(bar.open_price) - prev_close) / prev_close * 100.0
            prev_bar_ts = bar_ts
            prev_close = float(bar.close_price)

            matched_buckets: list[str] = []
            if info.is_asia:
                matched_buckets.append("asia")
            if info.is_europe:
                matched_buckets.append("europe")
            if info.is_us:
                matched_buckets.append("us")
            if info.is_eu_us_overlap:
                matched_buckets.append("eu_us_overlap")
            if not matched_buckets:
                matched_buckets.append("off_session")

            for b_name in matched_buckets:
                sample_counts[b_name] += 1
                decision_sets[b_name].add(bar_ts)
                if info.is_bank_tradable:
                    tradable_counts[b_name] += 1
                if has_real_quote:
                    quote_bar_counts[b_name] += 1
                spread_sums[b_name] += matched_spread
                if obs_bid_ask_spread is not None:
                    obs_bid_ask_counts[b_name] += 1
                    obs_bid_ask_spread_sums[b_name] += obs_bid_ask_spread
                if abs_gap_pct is not None:
                    gap_pcts[b_name].append(abs_gap_pct)

        rows: list[SessionDiagnosticsRow] = []
        row_by_bucket: dict[str, SessionDiagnosticsRow] = {}
        for b_name in buckets:
            cnt = sample_counts[b_name]
            trad_cov = round(tradable_counts[b_name] / cnt, 4) if cnt > 0 else 0.0
            quote_cov = round(quote_bar_counts[b_name] / cnt, 4) if cnt > 0 else 0.0
            verified = execution_mode == "bank_quote_v1" and cnt > 0 and quote_cov >= min_verified_quote_coverage
            avg_sp = round(spread_sums[b_name] / cnt, 6) if cnt > 0 else round(spread_pct, 6)
            gaps = gap_pcts[b_name]
            avg_gap = round(sum(gaps) / len(gaps), 4) if gaps else 0.0
            max_gap = round(max(gaps), 4) if gaps else 0.0
            obs_cnt = obs_bid_ask_counts[b_name]
            obs_cov = round(obs_cnt / cnt, 4) if cnt > 0 else 0.0
            obs_avg_sp = round(obs_bid_ask_spread_sums[b_name] / obs_cnt, 6) if obs_cnt > 0 else None
            row = SessionDiagnosticsRow(
                bucket=b_name,
                sample_count=cnt,
                decision_count=len(decision_sets[b_name]),
                tradable_bar_count=tradable_counts[b_name],
                tradable_coverage=trad_cov,
                bank_quote_bar_count=quote_bar_counts[b_name],
                bank_quote_coverage=quote_cov,
                execution_verified=verified,
                avg_spread_pct=avg_sp,
                avg_slippage_bps=round(extra_slippage_bps, 4),
                overnight_gap_count=len(gaps),
                avg_abs_overnight_gap_pct=avg_gap,
                max_abs_overnight_gap_pct=max_gap,
                observed_bid_ask_bar_count=obs_cnt,
                observed_bid_ask_coverage=obs_cov,
                observed_bid_ask_spread_pct=obs_avg_sp,
            )
            rows.append(row)
            row_by_bucket[b_name] = row

        required_sessions: tuple[str, ...]
        if session_mode == SessionMode.ASIA:
            required_sessions = (TradingSession.ASIA.value,)
        elif session_mode == SessionMode.EUROPE:
            required_sessions = (TradingSession.EUROPE.value,)
        elif session_mode == SessionMode.US:
            required_sessions = (TradingSession.US.value,)
        else:
            required_sessions = (
                TradingSession.ASIA.value,
                TradingSession.EUROPE.value,
                TradingSession.US.value,
                "eu_us_overlap",
            )
        unverified = [s for s in required_sessions if not row_by_bucket[s].execution_verified]
        overall_obs_cov = round(total_obs_bid_ask_count / len(bars), 4) if bars else 0.0
        overall_obs_sp = (
            round(total_obs_bid_ask_spread_sum / total_obs_bid_ask_count, 6) if total_obs_bid_ask_count > 0 else None
        )
        return SessionModeDiagnostics(
            session_mode=session_mode,
            session_ablation=resolved_ablation,
            total_bars=len(bars),
            unique_decision_timestamps=len(seen_ts),
            duplicate_overlap_timestamps_removed=duplicate_removed,
            allowed_entry_timestamps=allowed_entries,
            execution_verified=not unverified and len(bars) > 0,
            unverified_sessions=unverified,
            by_session=rows,
            observed_bid_ask_spread_pct=overall_obs_sp,
            observed_bid_ask_coverage=overall_obs_cov,
        )

    @classmethod
    def evaluate_ablation_signals(
        cls,
        *,
        bars: Sequence[KLineBar],
        base_feats: Sequence[dict[str, float | None]],
        hmm_test_states: Sequence[HMMRegimeState] | None,
        predictions_by_offset: Sequence[dict[HoldingPeriod, ModelPrediction]],
        request: FullPipelineExperimentRequest,
        fee_rule: FeeRule,
        test_start: int,
        test_end: int,
        strict_open_time: bool = True,
        ablation_codes: Sequence[str] | None = None,
        execution_logs: Mapping[str, list[dict[str, Any]]] | None = None,
        quotes: Sequence[QuoteRaw] | None = None,
        trade_rule: TradeRule | None = None,
        session_config: SessionConfig | None = None,
        holidays: tuple[date, ...] = (),
        stress_spread_multiplier: float = 1.0,
        stress_extra_slippage_bps: float = 0.0,
        stress_extra_delay_seconds: float = 0.0,
        session_calendar: SessionCalendar | None = None,
        news_engine: NewsRiskEngine | None = None,
        daily_loss_trigger_pct: float | None = None,
        weekly_loss_trigger_pct: float | None = None,
    ) -> list[AblationMetricRow]:
        """根据单折模型预测生成 E00/E01/E06/E09/E11 信号并执行统一扣费回放。"""
        test_len = test_end - test_start
        multi_window = MultiWindowFusion(is_enabled=True, allowed_horizons=list(request.horizons))
        round_trip_cost = fee_rule.buy_fee_rate + fee_rule.sell_fee_rate + request.spread_pct

        sig_e00 = [1] + [0] * (test_len - 1)
        sig_e01: list[int] = []
        sig_e06: list[int] = []
        sig_e09: list[int] = []
        sig_e11: list[int] = []
        sig_e11_horizons: list[HoldingPeriod | None] = []

        cost_calc = CostCalculator(fee_rule)
        half_spread = request.spread_pct / 2.0
        session_engine = MarketSessionEngine() if request.session_mode is not None else None
        seen_decision_ts: set[datetime] = set()
        vol_history: deque[float] = deque(maxlen=200)
        if request.vol_adaptive_threshold_scale > 0.0:
            for pre_idx in range(max(0, test_start - 200), test_start):
                pre_vol = base_feats[pre_idx].get("realized_volatility")
                if pre_vol is not None and math.isfinite(float(pre_vol)) and float(pre_vol) > 0.0:
                    vol_history.append(float(pre_vol))
        rolling_dd_series: list[float] | None = (
            cls._compute_causal_rolling_drawdown_series(bars) if request.regime_drawdown_gate_pct > 0.0 else None
        )
        in_drawdown_lock = False
        if rolling_dd_series is not None and request.regime_drawdown_force_exit:
            reentry_threshold = request.regime_drawdown_gate_pct * request.regime_drawdown_reentry_ratio
            for pre_idx in range(max(0, test_start - 200), test_start):
                pre_dd = rolling_dd_series[pre_idx]
                if pre_dd >= request.regime_drawdown_gate_pct:
                    in_drawdown_lock = True
                elif pre_dd <= reentry_threshold:
                    in_drawdown_lock = False
        daily_sma_series: list[float | None] | None = (
            cls._compute_causal_daily_sma_series(bars, request.trend_ma_gate_days)
            if request.trend_ma_gate_days > 0
            else None
        )
        for offset in range(test_len):
            idx = test_start + offset
            bar_ts = cls.bar_time_utc(bars[idx])
            is_duplicate_ts = False
            entry_allowed = True
            if session_engine is not None and request.session_mode is not None:
                # 重叠盘段同一决策时点仅处理一次；单盘模式仅在选定盘段窗口内允许产生入场信号，
                # 平仓与风控退出保持全盘统一规则不被盘型屏蔽
                if bar_ts in seen_decision_ts:
                    is_duplicate_ts = True
                    entry_allowed = False
                else:
                    seen_decision_ts.add(bar_ts)
                    entry_allowed = session_engine.is_entry_allowed(bar_ts, request.session_mode)

            f = base_feats[idx]
            raw_ret_3d = f.get("return_3d")
            raw_ret_1d = f.get("return_1d")
            ret_3d = float(raw_ret_3d) if raw_ret_3d is not None else 0.0
            ret_1d = float(raw_ret_1d) if raw_ret_1d is not None else 0.0
            raw_e01 = 1 if ret_3d > round_trip_cost else (-1 if ret_1d < -0.004 else 0)
            if is_duplicate_ts or (raw_e01 > 0 and not entry_allowed):
                sig_e01.append(0)
            else:
                sig_e01.append(raw_e01)

            preds = predictions_by_offset[offset]
            ref_close = bars[idx].close_price
            ref_ask = ref_close * (1.0 + half_spread)
            ref_bid = ref_close * (1.0 - half_spread)
            # E06 保持固定默认仲裁与开平仓阈值作为对照
            _, best_pred_e06, score_e06 = multi_window.arbitrate_candidates(
                preds,
                lambda_downside=0.5,
                lambda_uncertainty=0.5,
            )
            e06_hold_ret = cost_calc.round_trip_to_hold_return(best_pred_e06.expected_net_return, ref_ask, ref_bid)
            if is_duplicate_ts:
                sig_e06.append(0)
            elif best_pred_e06.expected_net_return > 0.0 and score_e06 > 0.0:
                sig_e06.append(1 if entry_allowed else 0)
            elif e06_hold_ret < -0.003:
                sig_e06.append(-1)
            else:
                sig_e06.append(0)

            # 仅 E09 与 E11 共用可调仲裁与信号参数，平仓比较持仓净值变化避免重复扣费
            _, best_pred_tuned, score_tuned = multi_window.arbitrate_candidates(
                preds,
                lambda_downside=request.lambda_downside,
                lambda_uncertainty=request.lambda_uncertainty,
            )
            hmm_penalty = 0.0
            if hmm_test_states is not None:
                st = hmm_test_states[idx]
                if st.switch_prob > request.hmm_switch_prob_threshold or st.dominant_state == request.hmm_n_states - 1:
                    hmm_penalty = request.hmm_entry_penalty
            effective_entry = request.entry_threshold + hmm_penalty
            effective_exit = request.exit_threshold
            if request.vol_adaptive_threshold_scale > 0.0:
                curr_vol_raw = f.get("realized_volatility")
                if curr_vol_raw is not None and math.isfinite(float(curr_vol_raw)) and float(curr_vol_raw) > 0.0:
                    curr_vol = float(curr_vol_raw)
                    vol_history.append(curr_vol)
                    if len(vol_history) >= 5:
                        vol_baseline = float(np.median(vol_history))
                        vol_ratio = curr_vol / max(vol_baseline, 1e-6)
                        excess_vol = min(3.0, max(0.0, vol_ratio - 1.0))
                        vol_scale = 1.0 + request.vol_adaptive_threshold_scale * excess_vol
                        effective_entry += round_trip_cost * request.vol_adaptive_threshold_scale * excess_vol
                        effective_exit = request.exit_threshold / vol_scale
            if request.cost_deadband_multiplier > 0.0:
                cost_deadband = request.cost_deadband_multiplier * round_trip_cost
                effective_entry = max(effective_entry, cost_deadband)
                effective_exit = min(effective_exit, -cost_deadband)
            tuned_hold_ret = cost_calc.round_trip_to_hold_return(best_pred_tuned.expected_net_return, ref_ask, ref_bid)
            sma_val = daily_sma_series[idx] if daily_sma_series is not None else None
            dd_blocked = False
            if rolling_dd_series is not None:
                curr_dd = rolling_dd_series[idx]
                if request.regime_drawdown_force_exit:
                    if curr_dd >= request.regime_drawdown_gate_pct:
                        in_drawdown_lock = True
                    elif curr_dd <= request.regime_drawdown_gate_pct * request.regime_drawdown_reentry_ratio:
                        in_drawdown_lock = False
                    dd_blocked = in_drawdown_lock
                else:
                    dd_blocked = curr_dd >= request.regime_drawdown_gate_pct
            regime_entry_blocked = dd_blocked or (sma_val is not None and ref_close < sma_val)
            if is_duplicate_ts:
                sig_hmm = 0
            elif request.regime_drawdown_force_exit and dd_blocked:
                sig_hmm = -1
            elif best_pred_tuned.expected_net_return > effective_entry and score_tuned > effective_entry:
                sig_hmm = 1 if (entry_allowed and not regime_entry_blocked) else 0
            elif tuned_hold_ret < effective_exit:
                sig_hmm = -1
            else:
                sig_hmm = 0
            sig_e09.append(sig_hmm)
            sig_e11.append(sig_hmm)
            sig_e11_horizons.append(best_pred_tuned.horizon)

        ablation_specs = [
            ("E00", "买入持有基线", "buy_and_hold", sig_e00, False, False, cls.REFERENCE_POSITION_PCT),
            ("E01", "纯表格动量基线", "tabular_baseline", sig_e01, False, False, cls.REFERENCE_POSITION_PCT),
            ("E06", "两级融合模型 (Fusion)", "fusion_lgb", sig_e06, False, False, request.proposed_position_pct),
            ("E09", "融合模型 + 因果 HMM 体制", "fusion_hmm", sig_e09, False, False, request.proposed_position_pct),
            (
                "E11",
                "完整主流程（融合 + HMM + 状态机 + 组合风控）",
                "full_pipeline",
                sig_e11,
                True,
                True,
                request.proposed_position_pct,
            ),
        ]
        allowed_codes = set(ablation_codes) if ablation_codes is not None else None
        trade_dates = cls.observed_trade_dates(bars) if strict_open_time else None
        rows: list[AblationMetricRow] = []

        if request.intraday_mode:
            window_bars = list(bars[test_start:test_end])
            bar_sec = cls.interval_seconds(request.kline_interval)
            resolved_trade_rule = trade_rule or TradeRule()
            resolved_session_cfg = session_config or SessionConfig()
            for code, name, backend, sigs, use_sm, use_pg, pos_pct in ablation_specs:
                if allowed_codes is not None and code not in allowed_codes:
                    continue
                if code == "E00":
                    # 原有买入持有 E00 保留为跨日诊断对照
                    ret_pct, sharpe, mdd_pct, win_rate, trades, fee_drag, blocked = cls.simulate_strategy(
                        bars=bars,
                        start_idx=test_start,
                        end_idx=test_end,
                        signals=sigs,
                        fee_rule=fee_rule,
                        spread_pct=request.spread_pct,
                        use_state_machine=False,
                        use_portfolio_gate=False,
                        max_gold_exposure_pct=request.max_gold_exposure_pct,
                        instrument_id=request.instrument_id,
                        cooldown_seconds=0.0,
                        proposed_position_pct=pos_pct,
                        other_instruments_exposure_cny=0.0,
                        strict_open_time=strict_open_time,
                        observed_trade_dates=trade_dates,
                    )
                    rows.append(
                        AblationMetricRow(
                            experiment_code=code,
                            name=f"{name}（跨日诊断）",
                            backend=backend,
                            total_net_return_pct=ret_pct,
                            sharpe_ratio=sharpe,
                            max_drawdown_pct=mdd_pct,
                            win_rate=win_rate,
                            trade_count=trades,
                            fee_drag_pct=fee_drag,
                            blocked_by_state_or_risk=blocked,
                        )
                    )
                    continue

                intents: list[IntradayIntent] = []
                for offset, sig in enumerate(sigs):
                    if sig == 0:
                        continue
                    b = window_bars[offset]
                    intents.append(
                        IntradayIntent(
                            signal_idx=offset,
                            signal_time=cls.bar_time_utc(b),
                            signal_available_at=cls.bar_available_at_utc(b),
                            direction=TradeDirection.BUY if sig > 0 else TradeDirection.SELL,
                            proposed_position_pct=pos_pct,
                            reason=f"{code}_SIGNAL",
                        )
                    )
                replay_cfg = IntradayReplayConfig(
                    instrument_id=request.instrument_id,
                    execution_mode=request.execution_mode,
                    fee_rule=fee_rule,
                    trade_rule=resolved_trade_rule,
                    session_config=resolved_session_cfg,
                    holidays=holidays,
                    initial_cash_cny=cls.DEFAULT_INITIAL_CASH_CNY,
                    spread_pct=request.spread_pct,
                    execution_delay_seconds=request.execution_delay_seconds,
                    no_new_entry_before_close_minutes=request.no_new_entry_before_close_minutes,
                    force_exit_before_close_minutes=request.force_exit_before_close_minutes,
                    max_holding_minutes=request.max_holding_minutes if code == "E11" else None,
                    use_state_machine=use_sm,
                    use_portfolio_gate=use_pg,
                    cooldown_seconds=request.cooldown_seconds if use_sm else 0.0,
                    max_gold_exposure_pct=request.max_gold_exposure_pct,
                    other_instruments_exposure_cny=request.other_instruments_exposure_cny if use_pg else 0.0,
                    max_quote_age_seconds=request.max_quote_age_seconds,
                    is_programmatic=request.is_programmatic_execution,
                    quote_product_code=request.quote_product_code,
                    quote_source_id=request.quote_source_id,
                    spread_multiplier=stress_spread_multiplier,
                    extra_slippage_bps=stress_extra_slippage_bps,
                    extra_delay_seconds=stress_extra_delay_seconds,
                    bar_interval_seconds=bar_sec,
                    trailing_stop_vol_mult=request.trailing_stop_vol_mult if code == "E11" else 0.0,
                    take_profit_vol_mult=request.take_profit_vol_mult if code == "E11" else 0.0,
                )
                res = IntradayReplayEngine(replay_cfg).replay(
                    bars=window_bars,
                    intents=intents,
                    quotes=quotes,
                )
                rows.append(
                    AblationMetricRow(
                        experiment_code=code,
                        name=name,
                        backend=backend,
                        total_net_return_pct=res.total_net_return_pct,
                        sharpe_ratio=res.sharpe_ratio,
                        max_drawdown_pct=res.max_drawdown_pct,
                        win_rate=res.win_rate,
                        trade_count=res.trade_count,
                        fee_drag_pct=res.fee_drag_pct,
                        blocked_by_state_or_risk=res.blocked_by_state_or_risk,
                        realized_net_pnl_cny=res.realized_net_pnl_cny,
                        fee_cost_cny=res.fee_cost_cny,
                        slippage_cost_cny=res.slippage_cost_cny,
                        turnover_ratio=res.turnover_ratio,
                        rejected_orders=res.rejected_orders,
                        exit_failures=res.exit_failures,
                        open_positions_at_boundary=res.open_positions_at_boundary,
                        active_trade_days=res.active_trade_days,
                        daily_sharpe_ratio=res.sharpe_ratio,
                        execution_accepted=res.execution_accepted,
                    )
                )
            if allowed_codes is None or "CASH" in allowed_codes:
                rows.append(
                    AblationMetricRow(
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
                        rejected_orders=0,
                        exit_failures=0,
                        open_positions_at_boundary=0,
                        active_trade_days=0,
                        daily_sharpe_ratio=0.0,
                        execution_accepted=True,
                    )
                )
            return rows

        resolved_swing_calendar = session_calendar
        if resolved_swing_calendar is None and session_config is not None:
            resolved_swing_calendar = SessionCalendar(config=session_config, holidays=list(holidays))
        for code, name, backend, sigs, use_sm, use_pg, pos_pct in ablation_specs:
            if allowed_codes is not None and code not in allowed_codes:
                continue
            sink: dict[str, Any] = {}
            ret_pct, sharpe, mdd_pct, win_rate, trades, fee_drag, blocked = cls.simulate_strategy(
                bars=bars,
                start_idx=test_start,
                end_idx=test_end,
                signals=sigs,
                fee_rule=fee_rule,
                spread_pct=request.spread_pct,
                use_state_machine=use_sm,
                use_portfolio_gate=use_pg,
                max_gold_exposure_pct=request.max_gold_exposure_pct,
                instrument_id=request.instrument_id,
                cooldown_seconds=request.cooldown_seconds if use_sm else 0.0,
                proposed_position_pct=pos_pct,
                other_instruments_exposure_cny=request.other_instruments_exposure_cny if use_pg else 0.0,
                strict_open_time=strict_open_time,
                observed_trade_dates=trade_dates,
                execution_log=execution_logs.get(code) if execution_logs is not None else None,
                max_holding_days=request.max_holding_days if code == "E11" else None,
                spread_multiplier=stress_spread_multiplier,
                extra_slippage_bps=stress_extra_slippage_bps,
                extra_delay_seconds=stress_extra_delay_seconds,
                session_calendar=resolved_swing_calendar if use_pg and code == "E11" else None,
                news_engine=news_engine if use_pg and code == "E11" else None,
                daily_loss_trigger_pct=daily_loss_trigger_pct if use_pg and code == "E11" else None,
                weekly_loss_trigger_pct=weekly_loss_trigger_pct if use_pg and code == "E11" else None,
                metrics_sink=sink,
                trailing_stop_vol_mult=request.trailing_stop_vol_mult if code == "E11" else 0.0,
                take_profit_vol_mult=request.take_profit_vol_mult if code == "E11" else 0.0,
                trailing_stop_vol_scale=request.trailing_stop_vol_scale,
                signal_horizons=sig_e11_horizons if code == "E11" else None,
                allow_horizon_rollover=request.allow_horizon_rollover if code == "E11" else False,
            )
            open_pos_cnt = int(sink.get("open_positions_at_boundary", 0))
            rows.append(
                AblationMetricRow(
                    experiment_code=code,
                    name=name,
                    backend=backend,
                    total_net_return_pct=ret_pct,
                    sharpe_ratio=sharpe,
                    max_drawdown_pct=mdd_pct,
                    win_rate=win_rate,
                    trade_count=trades,
                    fee_drag_pct=fee_drag,
                    blocked_by_state_or_risk=blocked,
                    realized_net_pnl_cny=sink.get("realized_net_pnl_cny"),
                    fee_cost_cny=sink.get("fee_cost_cny"),
                    slippage_cost_cny=sink.get("slippage_cost_cny"),
                    turnover_ratio=sink.get("turnover_ratio"),
                    open_positions_at_boundary=open_pos_cnt,
                    active_trade_days=int(sink.get("active_trade_days", 0)),
                    daily_sharpe_ratio=sink.get("daily_sharpe_ratio"),
                    execution_accepted=open_pos_cnt == 0,
                    unrealized_pnl_cny=sink.get("unrealized_pnl_cny"),
                    ending_grams=float(sink.get("ending_grams", 0.0)),
                    valuation_source=sink.get("valuation_source"),
                    initial_equity_cny=sink.get("initial_equity_cny"),
                    daily_equity_series=dict(sink.get("daily_equity_series") or {}),
                    stability_score=sink.get("stability_score"),
                )
            )
        return rows

    def load_basis_reference_bars(
        self,
        *,
        as_of: datetime,
        basis_product: str = "SGE-Au99.99",
        basis_source: str = "sge_daily",
        basis_interval: str = "day",
    ) -> list[BasisReferenceBar]:
        """严格因果加载境内外基差参考行情（默认 SGE-Au99.99 sge_daily 日线，强制不早于上海收盘可见）。"""
        as_of_utc = self._to_utc(as_of)
        raw_bars = self._market_bars.query_klines(
            basis_product,
            basis_interval,
            source=basis_source,
            end_time=as_of_utc,
            limit=None,
        )
        deduped = self.dedupe_bars(raw_bars)
        if not deduped:
            return []

        # 若本地快照存在同期 USDCNY 汇率序列则按 PIT 匹配；缺失时保持 None，严禁编造汇率
        fx_points: list[tuple[datetime, float]] = []
        for fx_code in ("MACRO-USDCNY", "USDCNY"):
            fx_raw = self._market_bars.query_klines(fx_code, "day", end_time=as_of_utc, limit=None)
            if fx_raw:
                for fb in self.dedupe_bars(fx_raw):
                    if fb.available_at is None or fb.close_price <= 0.0:
                        continue
                    f_avail = self._to_utc(fb.available_at)
                    if f_avail <= as_of_utc:
                        fx_points.append((f_avail, float(fb.close_price)))
                if fx_points:
                    fx_points.sort(key=operator.itemgetter(0))
                    break
        fx_times = [pt[0] for pt in fx_points]

        refs: list[BasisReferenceBar] = []
        for bar in deduped:
            if bar.close_price <= 0.0 or bar.available_at is None:
                continue
            bar_ts = self.bar_time_utc(bar)
            raw_avail = self._to_utc(bar.available_at)
            min_avail = self._sge_daily_min_available_at(bar) if basis_source == "sge_daily" else bar_ts
            strict_avail = max(raw_avail, min_avail)
            if strict_avail > as_of_utc:
                continue
            matched_fx: float | None = None
            if fx_times:
                pos = bisect_right(fx_times, strict_avail) - 1
                if pos >= 0:
                    matched_fx = fx_points[pos][1]
            refs.append(
                BasisReferenceBar(
                    bar_time=bar_ts,
                    available_at=strict_avail,
                    price_cny_per_g=float(bar.close_price),
                    fx_usdcny=matched_fx,
                    source=bar.source,
                )
            )
        refs.sort(key=lambda item: item.available_at)
        return refs

    def load_macro_cross_series(self, *, as_of: datetime) -> dict[str, list[tuple[datetime, float]]]:
        """严格因果加载宏观与跨品种日线（MACRO-DXY、MACRO-US10Y、WG-XAGUSD），按 available_at 升序排列。"""
        as_of_utc = self._to_utc(as_of)
        specs: tuple[tuple[str, str], ...] = (
            ("MACRO-DXY", "macro_daily"),
            ("MACRO-US10Y", "macro_daily"),
            ("WG-XAGUSD", "fx678_gold"),
        )
        result: dict[str, list[tuple[datetime, float]]] = {}
        for product_code, source in specs:
            raw = self._market_bars.query_klines(product_code, "day", source=source, end_time=as_of_utc, limit=None)
            pts: list[tuple[datetime, float]] = []
            for bar in self.dedupe_bars(raw):
                if bar.available_at is None or bar.close_price <= 0.0:
                    continue
                avail = self._to_utc(bar.available_at)
                if avail <= as_of_utc:
                    pts.append((avail, float(bar.close_price)))
            pts.sort(key=operator.itemgetter(0))
            if pts:
                result[product_code] = pts
        return result

    def load_cross_market_series(self, *, as_of: datetime) -> dict[str, list[tuple[datetime, float]]]:
        """严格因果加载 8 维跨市场基差与分数阶差分因子所需的 7 条辅助日线，按 available_at 升序排列。"""
        as_of_utc = self._to_utc(as_of)
        result: dict[str, list[tuple[datetime, float]]] = {}
        for product_code, source in CrossMarketSwingFactorEngine.REQUIRED_AUX_SPECS:
            raw = self._market_bars.query_klines(product_code, "day", source=source, end_time=as_of_utc, limit=None)
            pts: list[tuple[datetime, float]] = []
            for bar in self.dedupe_bars(raw):
                if bar.available_at is None or bar.close_price <= 0.0:
                    continue
                avail = self._to_utc(bar.available_at)
                if avail <= as_of_utc:
                    pts.append((avail, float(bar.close_price)))
            pts.sort(key=operator.itemgetter(0))
            if pts:
                result[product_code] = pts
        return result

    def load_companion_ask_bars(
        self,
        *,
        product: str,
        interval: str,
        kline_source: str,
        as_of: datetime,
    ) -> list[KLineBar]:
        """当主数据源为 *_bid（如 dukascopy_bid）时，加载同期 *_ask K 线用于历史点差诊断。"""
        source_clean = kline_source.strip()
        if not source_clean.endswith("_bid"):
            return []
        ask_source = f"{source_clean[:-4]}_ask"
        as_of_utc = self._to_utc(as_of)
        raw_ask = self._market_bars.query_klines(
            product,
            interval,
            source=ask_source,
            end_time=as_of_utc,
            limit=None,
        )
        deduped = self.dedupe_bars(raw_ask)
        validated: list[KLineBar] = []
        for bar in deduped:
            if bar.available_at is None or bar.close_price <= 0.0:
                continue
            avail_utc = self._to_utc(bar.available_at)
            if avail_utc <= as_of_utc and avail_utc >= self.bar_time_utc(bar):
                validated.append(bar)
        return validated

    def load_strict_snapshot(
        self,
        *,
        instrument_id: str,
        kline_product: str | None,
        kline_interval: str,
        kline_source: str,
        as_of: datetime,
        spread_pct: float,
        other_instruments_exposure_cny: float = 0.0,
    ) -> StrictSnapshotBundle:
        """加载单一来源固定快照，严格校验可用时间并生成数据证据。"""
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("as_of 必须携带显式时区信息")
        source_clean = kline_source.strip()
        if not source_clean:
            raise ValueError("严格研究模式与参数搜索必须指定单一 kline_source")
        as_of_utc = self._to_utc(as_of)
        resolved_product = self.resolve_kline_product(instrument_id, kline_product)

        raw_bars = self._market_bars.query_klines(
            resolved_product,
            kline_interval,
            source=source_clean,
            end_time=as_of_utc,
            limit=None,
        )
        deduped = self.dedupe_bars(raw_bars)
        trade_dates = self.observed_trade_dates(deduped)
        validated: list[KLineBar] = []
        prev_avail: datetime | None = None
        for bar in deduped:
            bar_ts = self.bar_time_utc(bar)
            if bar.available_at is None:
                raise ValueError(
                    f"行情快照 {resolved_product}/{kline_interval}/{source_clean} "
                    f"在 {bar_ts.isoformat()} 缺失 available_at"
                )
            avail_utc = self._to_utc(bar.available_at)
            if avail_utc < bar_ts:
                raise ValueError(
                    f"行情快照 {resolved_product}/{kline_interval}/{source_clean} "
                    f"在 {bar_ts.isoformat()} 的 available_at 早于 bar_time"
                )
            if prev_avail is not None and avail_utc < prev_avail:
                raise ValueError(
                    f"行情快照 {resolved_product}/{kline_interval}/{source_clean} "
                    f"在 {bar_ts.isoformat()} 的 available_at 随 bar_time 倒退"
                )
            prev_avail = avail_utc
            # 校验每根柱均具备经来源与交易日历确认的可执行开盘时刻
            self.bar_executable_open_time_utc(bar, observed_trade_dates=trade_dates)
            if avail_utc > as_of_utc:
                continue
            validated.append(bar)

        product_cfg = self._products.get_product_config(instrument_id)
        fee_rule = product_cfg.fee_rule if product_cfg is not None else FeeRule()
        trade_rule = product_cfg.trade_rule if product_cfg is not None else TradeRule()
        session_cfg = product_cfg.session_config if product_cfg is not None else SessionConfig()
        if validated:
            first_ts = self.bar_time_utc(validated[0])
            last_ts = self.bar_time_utc(validated[-1])
            if fee_rule.effective_from is not None and first_ts < self._to_utc(fee_rule.effective_from):
                raise ValueError(
                    f"费率规则有效起始时间 {self._to_utc(fee_rule.effective_from).isoformat()} "
                    f"晚于快照首柱 {first_ts.isoformat()}，费率有效区间断裂"
                )
            if fee_rule.effective_to is not None and last_ts > self._to_utc(fee_rule.effective_to):
                raise ValueError(
                    f"费率规则有效截止时间 {self._to_utc(fee_rule.effective_to).isoformat()} "
                    f"早于快照末柱 {last_ts.isoformat()}，费率有效区间断裂"
                )
        proxy_degraded_reason: str | None = None
        if len(validated) >= 10 and kline_interval != "day":
            distinct_avail = {self.bar_available_at_utc(b) for b in validated}
            if len(distinct_avail) == 1:
                proxy_degraded_reason = "批量回填数据缺少逐柱真实历史可见时间，已降级为代理研究证据"

        if product_cfg is not None:
            cfg_fp = hashlib.sha256(product_cfg.model_dump_json().encode("utf-8")).hexdigest()[:12]
            product_cfg_version = f"{product_cfg.instrument_id}:{product_cfg.config_version}:{cfg_fp}"
        else:
            product_cfg_version = f"default:{fee_rule.buy_fee_rate:.6f}:{fee_rule.sell_fee_rate:.6f}"
        calendar_version = f"{session_cfg.timezone}:{session_cfg.rule_version}"

        evidence = FullPipelineSnapshotEvidence(
            instrument_id=instrument_id,
            kline_product=resolved_product,
            kline_interval=kline_interval,  # type: ignore[arg-type]
            kline_source=source_clean,
            as_of=as_of_utc,
            total_bars=len(validated),
            first_bar_time=self.bar_time_utc(validated[0]) if validated else None,
            last_bar_time=self.bar_time_utc(validated[-1]) if validated else None,
            data_hash=self.compute_bars_hash(validated, include_exec_open_time=True),
            product_config_version=product_cfg_version,
            buy_fee_rate=fee_rule.buy_fee_rate,
            sell_fee_rate=fee_rule.sell_fee_rate,
            spread_pct=spread_pct,
            other_instruments_exposure_cny=other_instruments_exposure_cny,
            initial_cash_cny=self.DEFAULT_INITIAL_CASH_CNY,
            execution_time_policy=self.execution_time_policy_for(source_clean, kline_interval),
            factor_coverage={},
        )
        return StrictSnapshotBundle(
            bars=validated,
            fee_rule=fee_rule,
            evidence=evidence,
            trade_rule=trade_rule,
            session_config=session_cfg,
            proxy_degraded_reason=proxy_degraded_reason,
            calendar_version=calendar_version,
        )

    def evaluate_fold_with_diagnostics(
        self,
        bars: Sequence[KLineBar],
        request: FullPipelineExperimentRequest,
        *,
        fit_end: int,
        test_start: int,
        test_end: int,
        seed: int = 42,
        fee_rule: FeeRule | None = None,
        prediction_cache: dict[tuple[Any, ...], FoldPredictionCacheEntry] | None = None,
        ablation_codes: Sequence[str] | None = None,
        quotes: Sequence[QuoteRaw] | None = None,
        trade_rule: TradeRule | None = None,
        session_config: SessionConfig | None = None,
        holidays: tuple[date, ...] = (),
        stress_spread_multiplier: float = 1.0,
        stress_extra_slippage_bps: float = 0.0,
        stress_extra_delay_seconds: float = 0.0,
        frozen_base_models: SelectedBaseModels | None = None,
        base_factor_cache: dict[tuple[Any, ...], dict[Any, dict[str, float | None]]] | None = None,
        cache_entry_sink: list[FoldPredictionCacheEntry] | None = None,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        news_engine: NewsRiskEngine | None = None,
        daily_loss_trigger_pct: float | None = None,
        weekly_loss_trigger_pct: float | None = None,
        session_calendar: SessionCalendar | None = None,
        execution_logs: dict[str, list[dict[str, Any]]] | None = None,
    ) -> tuple[list[AblationMetricRow], bool, dict[str, float]]:
        """执行单折无泄露训练与回放，同时返回降级校验状态与因子覆盖率。"""
        if fit_end <= 0 or test_start < fit_end or test_end <= test_start or test_end > len(bars):
            raise ValueError(
                f"无效的折边界：fit_end={fit_end}, test_start={test_start}, test_end={test_end}, total={len(bars)}"
            )
        max_step = max(self.horizon_steps(h, request.kline_interval) for h in request.horizons)
        if test_start - fit_end < max_step:
            raise ValueError(f"隔离期不足：需要至少 {max_step} 根 K 线隔离，实际仅 {test_start - fit_end} 根")
        if test_end - test_start < 2:
            raise ValueError(f"验证窗口长度不足：仅 {test_end - test_start} 根 K 线（至少需要 2 根）")

        resolved_fee = fee_rule
        product_cfg = self._products.get_product_config(request.instrument_id)
        if resolved_fee is None:
            resolved_fee = product_cfg.fee_rule if product_cfg is not None else FeeRule()
        resolved_trade_rule = trade_rule or (product_cfg.trade_rule if product_cfg is not None else TradeRule())
        resolved_session_cfg = session_config or (
            product_cfg.session_config if product_cfg is not None else SessionConfig()
        )

        snapshot_hash = self.compute_bars_hash(bars[:test_end], include_exec_open_time=False)
        exec_policy = self.execution_time_policy_for(
            request.kline_source or (bars[0].source if bars else ""),
            request.kline_interval,
        )
        intraday_label_policy = (
            (
                "intraday_v1",
                resolved_session_cfg.timezone,
                resolved_session_cfg.rule_version,
                request.no_new_entry_before_close_minutes,
                round(request.execution_delay_seconds, 4),
                tuple(d.isoformat() for d in holidays),
            )
            if request.intraday_mode
            else ("open_to_open_v2",)
        )
        effective_base_enabled = request.enable_base_models and request.base_factor_group != "tabular_only"
        frozen_key: tuple[Any, ...] = ()
        if effective_base_enabled and frozen_base_models is not None:
            tfm_m = frozen_base_models.timesfm_manifest or {}
            kr_m = frozen_base_models.kronos_manifest or {}
            frozen_key = (
                frozen_base_models.timesfm.model_id,
                frozen_base_models.timesfm.checksum_sha256,
                tfm_m.get("backbone_digest"),
                frozen_base_models.kronos.model_id,
                frozen_base_models.kronos.checksum_sha256,
                kr_m.get("source_digest"),
                kr_m.get("tokenizer_digest"),
                int(frozen_base_models.timesfm.metrics.get("forecast_steps") or 0),
                int(frozen_base_models.timesfm.metrics.get("context_length") or 0),
                int(frozen_base_models.kronos.metrics.get("context_length") or 0),
            )
        elif effective_base_enabled and request.frozen_timesfm_model_id and request.frozen_kronos_model_id:
            frozen_key = (request.frozen_timesfm_model_id, request.frozen_kronos_model_id)

        resolved_basis_bars: Sequence[BasisReferenceBar] | None = basis_bars
        if (
            resolved_basis_bars is None
            and request.include_basis_factors
            and (request.session_mode is not None or request.session_ablation is not None)
        ):
            resolved_basis_bars = self.load_basis_reference_bars(as_of=self.bar_available_at_utc(bars[test_end - 1]))
        basis_cache_sig = (
            (len(resolved_basis_bars), resolved_basis_bars[-1].available_at.isoformat())
            if resolved_basis_bars
            else (0, None)
        )

        cache_key = (
            snapshot_hash,
            request.instrument_id,
            round(resolved_fee.buy_fee_rate, 8),
            round(resolved_fee.sell_fee_rate, 8),
            exec_policy,
            intraday_label_policy,
            fit_end,
            test_start,
            test_end,
            tuple(h.value for h in request.horizons),
            request.enable_hmm,
            request.hmm_n_states if request.enable_hmm else 0,
            request.num_boost_round,
            request.training_lookback_bars,
            request.calibration_recent_samples,
            request.training_half_life_samples,
            round(request.learning_rate, 8),
            round(request.group_dropout_rate, 8),
            round(request.spread_pct, 8),
            seed,
            effective_base_enabled,
            request.base_factor_group if effective_base_enabled else "tabular_only",
            frozen_key,
            request.kronos_sample_count if effective_base_enabled else 0,
            request.base_factor_stride if effective_base_enabled else 0,
            request.session_mode.value if request.session_mode is not None else None,
            request.session_ablation.value if request.session_ablation is not None else None,
            (
                request.include_basis_factors
                if (request.session_mode is not None or request.session_ablation is not None)
                else False
            ),
            basis_cache_sig,
            request.include_macro_cross_factors,
            request.include_cross_market_factors,
            tuple(sorted(set(request.extra_factor_names))),
            tuple(sorted(set(request.excluded_factor_names))),
        )
        fold_val_start_avail = self.bar_available_at_utc(bars[test_start])
        if effective_base_enabled and frozen_base_models is not None:
            self.verify_base_models_pit_for_fold(frozen_base_models, fold_val_start_avail)
        cached = prediction_cache.get(cache_key) if prediction_cache is not None else None
        if cached is not None and effective_base_enabled and frozen_base_models is not None:
            if self._base_factor_service is not None:
                self._base_factor_service.verify_models(frozen_base_models)
            if request.intraday_mode:
                try:
                    BaseArtifactStore.resolve_and_verify_frozen_assets(
                        frozen_base_models.timesfm,
                        "timesfm",
                        verify_checksum=True,
                        require_complete=True,
                    )
                    BaseArtifactStore.resolve_and_verify_frozen_assets(
                        frozen_base_models.kronos,
                        "kronos",
                        verify_checksum=True,
                        require_complete=True,
                    )
                except BaseArtifactError as exc:
                    raise BaseModelUnavailableError(str(exc)) from exc
        if cached is None:
            window_bars = list(bars[:test_end])
            anchor_cache_bucket: dict[Any, dict[str, float | None]] | None = None
            if effective_base_enabled and base_factor_cache is not None and frozen_base_models is not None:
                # 锚点因子缓存分桶覆盖品种、周期、来源、冻结资产摘要与推理口径（不含消融组别），
                # 具体锚点键在 BaseModelFactorService.compute 内再绑定因果输入前缀哈希
                anchor_scope_key = (
                    request.instrument_id,
                    request.kline_product,
                    request.kline_interval,
                    request.kline_source,
                    frozen_key,
                    request.kronos_sample_count,
                    request.base_factor_stride,
                    seed,
                )
                anchor_cache_bucket = base_factor_cache.setdefault(anchor_scope_key, {})

            def _hook(
                hook_bars: Sequence[KLineBar], feats: list[dict[str, float | None]], start: int, end: int
            ) -> SelectedBaseModels | None:
                attached = self.attach_base_factors(
                    hook_bars,
                    feats,
                    request,
                    train_start_idx=start,
                    end_idx=end,
                    frozen_models=frozen_base_models,
                    factor_cache=anchor_cache_bucket,
                    fold_val_start=fold_val_start_avail,
                )
                return attached[0] if attached is not None else None

            series_cache_key = (
                snapshot_hash,
                test_end,
                round(request.spread_pct, 8),
                request.hmm_n_states if request.enable_hmm else 0,
                bool(request.intraday_mode and request.kline_interval != "day"),
                not request.intraday_mode,
                request.session_mode.value if request.session_mode is not None else None,
                request.session_ablation.value if request.session_ablation is not None else None,
                (
                    request.include_basis_factors
                    if (request.session_mode is not None or request.session_ablation is not None)
                    else False
                ),
                basis_cache_sig,
                request.include_macro_cross_factors,
                request.include_cross_market_factors,
                tuple(sorted(set(request.extra_factor_names))),
            )
            resolved_macro_cross = (
                self.load_macro_cross_series(as_of=self.bar_available_at_utc(bars[test_end - 1]))
                if request.include_macro_cross_factors
                else None
            )
            resolved_cross_market = (
                self.load_cross_market_series(as_of=self.bar_available_at_utc(bars[test_end - 1]))
                if request.include_cross_market_factors
                else None
            )

            def _horizon_cache_key(h: HoldingPeriod) -> tuple[Any, ...]:
                return (*cache_key[:9], (h.value,), *cache_key[10:])

            cached_by_h: dict[HoldingPeriod, FoldPredictionCacheEntry] = {}
            missing_horizons: list[HoldingPeriod] = []
            if prediction_cache is not None:
                for h in request.horizons:
                    h_entry = prediction_cache.get(_horizon_cache_key(h))
                    if h_entry is not None:
                        cached_by_h[h] = h_entry
                    else:
                        missing_horizons.append(h)
            else:
                missing_horizons = list(request.horizons)

            if missing_horizons:
                missing_req = (
                    request
                    if len(missing_horizons) == len(request.horizons)
                    else request.model_copy(update={"horizons": missing_horizons})
                )
                built_missing = self._build_fold_predictions(
                    window_bars=window_bars,
                    request=missing_req,
                    fee_rule=resolved_fee,
                    fit_end=fit_end,
                    test_start=test_start,
                    test_end=test_end,
                    seed=seed,
                    base_hook=_hook if effective_base_enabled else None,
                    session_config=resolved_session_cfg,
                    holidays=holidays,
                    basis_bars=resolved_basis_bars,
                    macro_cross_series=resolved_macro_cross,
                    cross_market_series=resolved_cross_market,
                    series_factor_cache=self._series_factor_cache,
                    series_factor_cache_key=series_cache_key,
                )
                if prediction_cache is not None:
                    for h in missing_horizons:
                        single_entry = (
                            built_missing
                            if len(missing_horizons) == 1
                            else FoldPredictionCacheEntry(
                                base_feats=built_missing.base_feats,
                                hmm_test_states=built_missing.hmm_test_states,
                                predictions_by_offset=[{h: row[h]} for row in built_missing.predictions_by_offset],
                                degradation_ok=built_missing.degradation_ok,
                                factor_coverage=built_missing.factor_coverage,
                                dropped_label_counts=(
                                    {h.value: built_missing.dropped_label_counts[h.value]}
                                    if h.value in built_missing.dropped_label_counts
                                    else {}
                                ),
                                valid_anchor_count=built_missing.valid_anchor_count,
                                timesfm_valid_anchor_count=built_missing.timesfm_valid_anchor_count,
                                kronos_valid_anchor_count=built_missing.kronos_valid_anchor_count,
                                warmup_bar_count=built_missing.warmup_bar_count,
                                candidate_sample_count=built_missing.candidate_sample_count,
                            )
                        )
                        prediction_cache[_horizon_cache_key(h)] = single_entry
                        cached_by_h[h] = single_entry
                if len(missing_horizons) == len(request.horizons):
                    cached = built_missing

            if cached is None:
                primary_entry = cached_by_h[request.horizons[0]]
                n_offsets = len(primary_entry.predictions_by_offset)
                merged_preds = [
                    {h: cached_by_h[h].predictions_by_offset[offset][h] for h in request.horizons}
                    for offset in range(n_offsets)
                ]
                merged_dropped: dict[str, int] = {}
                for h in request.horizons:
                    merged_dropped.update(cached_by_h[h].dropped_label_counts)
                cached = FoldPredictionCacheEntry(
                    base_feats=primary_entry.base_feats,
                    hmm_test_states=primary_entry.hmm_test_states,
                    predictions_by_offset=merged_preds,
                    degradation_ok=primary_entry.degradation_ok,
                    factor_coverage=primary_entry.factor_coverage,
                    dropped_label_counts=merged_dropped,
                    valid_anchor_count=primary_entry.valid_anchor_count,
                    timesfm_valid_anchor_count=primary_entry.timesfm_valid_anchor_count,
                    kronos_valid_anchor_count=primary_entry.kronos_valid_anchor_count,
                    warmup_bar_count=primary_entry.warmup_bar_count,
                    candidate_sample_count=primary_entry.candidate_sample_count,
                )
            if prediction_cache is not None:
                prediction_cache[cache_key] = cached

        rows = self.evaluate_ablation_signals(
            bars=bars[:test_end],
            base_feats=cached.base_feats,
            hmm_test_states=cached.hmm_test_states,
            predictions_by_offset=cached.predictions_by_offset,
            request=request,
            fee_rule=resolved_fee,
            test_start=test_start,
            test_end=test_end,
            strict_open_time=True,
            ablation_codes=ablation_codes,
            quotes=quotes,
            trade_rule=resolved_trade_rule,
            session_config=resolved_session_cfg,
            holidays=holidays,
            stress_spread_multiplier=stress_spread_multiplier,
            stress_extra_slippage_bps=stress_extra_slippage_bps,
            stress_extra_delay_seconds=stress_extra_delay_seconds,
            session_calendar=session_calendar,
            news_engine=news_engine,
            daily_loss_trigger_pct=daily_loss_trigger_pct,
            weekly_loss_trigger_pct=weekly_loss_trigger_pct,
            execution_logs=execution_logs,
        )
        if cache_entry_sink is not None:
            cache_entry_sink.append(cached)
        return rows, cached.degradation_ok, cached.factor_coverage

    def evaluate_fold(
        self,
        bars: Sequence[KLineBar],
        request: FullPipelineExperimentRequest,
        *,
        fit_end: int,
        test_start: int,
        test_end: int,
    ) -> list[AblationMetricRow]:
        """严格单折评估标准入口（索引均为左闭右开），无持久化副作用。"""
        rows, _, _ = self.evaluate_fold_with_diagnostics(
            bars,
            request,
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
        )
        return rows
