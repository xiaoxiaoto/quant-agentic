"""线上推理与离线融合实验共享的因果因子构建器。

确保 FeatureEngine（线上实时/回测入口）与 FullPipelineExperimentService（离线训练与消融入口）
使用完全一致的因子命名、时间回望口径、年化波动率定义与缺失掩码语义。
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import ClassVar
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import HMMRegimeState, KronosPathStats
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.session import BasisReferenceBar
from src.contracts.domains.timesfm_multifactor import TimesFMForecastDistribution
from src.contracts.enums.trading import SessionFactorAblation, SessionMode
from src.services.market.session_windows import MarketSessionEngine
from src.services.prediction.cross_market_factors import CrossMarketSwingFactorEngine
from src.services.prediction.session_factors import SessionFactorEngine

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FusionFactorBuilder:
    """线上与离线共享的多模型融合因果因子构建器。"""

    _VOL_WINDOW: int = 20
    _SHANGHAI_TZ: ZoneInfo = ZoneInfo("Asia/Shanghai")
    _BARS_PER_DAY_MAP: ClassVar[dict[str, int]] = {
        "day": 1,
        "h4": 6,
        "m60": 24,
        "m30": 48,
        "m15": 96,
        "m5": 288,
    }
    SWING_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "efficiency_ratio_10",
        "return_1m",
        "clv_ma5",
        "drawdown_20",
        "gap_ret_1d",
        "rsi_14",
        "donchian_60",
        "vol_regime_ratio_5_20",
        "rebound_from_low_20",
        "momentum_persistence_10",
    )
    INTRADAY_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "donchian_20",
        "intraday_range_pos",
        "intraday_rally_low",
        "vol_ratio_8_48",
        "session_sin",
        "session_cos",
        "session_dip_alpha",
        "session_vol_expand",
    )
    SESSION_TAG_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.SESSION_TAG_NAMES
    ASIA_SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.ASIA_FACTOR_NAMES
    EUROPE_SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.EUROPE_FACTOR_NAMES
    US_SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.US_FACTOR_NAMES
    CROSS_SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.CROSS_SESSION_FACTOR_NAMES
    BASIS_FACTOR_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.BASIS_FACTOR_NAMES
    SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = SessionFactorEngine.ALL_SESSION_FACTOR_NAMES
    RSI_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "ret_skew_20d",
        "mom_align_3_10_21d",
        "timesfm_snr",
        "timesfm_tail_asym",
    )
    CROSS_MARKET_SWING_FACTOR_NAMES: ClassVar[tuple[str, ...]] = CrossMarketSwingFactorEngine.FACTOR_NAMES

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _round_finite(val: float) -> float | None:
        return round(float(val), 6) if math.isfinite(val) else None

    @classmethod
    def _calc_return_over_hours(
        cls,
        timestamps: Sequence[datetime],
        prices: Sequence[float],
        target_hours: float,
    ) -> float | None:
        if not timestamps or len(timestamps) != len(prices):
            return None
        curr_price = float(prices[-1])
        if curr_price <= 0.0:
            return None
        curr_ts = cls._to_utc(timestamps[-1])
        for idx in range(len(timestamps) - 2, -1, -1):
            diff_h = (curr_ts - cls._to_utc(timestamps[idx])).total_seconds() / 3600.0
            if diff_h >= target_hours:
                past_price = float(prices[idx])
                if past_price > 0.0:
                    return round((curr_price - past_price) / past_price, 6)
                return None
        return None

    @classmethod
    def _calc_volatility_stats(
        cls,
        timestamps: Sequence[datetime],
        prices: Sequence[float],
        *,
        window: int = _VOL_WINDOW,
    ) -> tuple[float, float]:
        """返回 (年化已实现波动率, 单步收益率标准差)，与 FeatureEngine 年化口径一致。"""
        n = len(prices)
        if n < 3 or len(timestamps) != n:
            return 0.0, 0.0
        start = max(0, n - (window + 1))
        returns: list[float] = []
        intervals: list[float] = []
        for idx in range(start + 1, n):
            p0 = float(prices[idx - 1])
            p1 = float(prices[idx])
            interval = (cls._to_utc(timestamps[idx]) - cls._to_utc(timestamps[idx - 1])).total_seconds()
            if p0 > 0.0 and interval > 0.0:
                returns.append((p1 - p0) / p0)
                intervals.append(interval)
        if len(returns) < 2:
            return 0.0, 0.0
        step_std = statistics.stdev(returns)
        annual_periods = 365.0 * 86400.0 / statistics.mean(intervals)
        annualized = step_std * math.sqrt(annual_periods)
        return round(annualized, 6), round(step_std, 6)

    @staticmethod
    def _calc_return_from_past(curr_price: float, past_price: float) -> float | None:
        if curr_price <= 0.0 or past_price <= 0.0:
            return None
        return round((curr_price - past_price) / past_price, 6)

    @classmethod
    def _calc_return_over_hours_at(
        cls,
        utc_timestamps: Sequence[datetime],
        prices: Sequence[float],
        end_idx: int,
        target_hours: float,
    ) -> float | None:
        if end_idx < 0 or end_idx >= len(utc_timestamps) or end_idx >= len(prices):
            return None
        curr_price = float(prices[end_idx])
        if curr_price <= 0.0:
            return None
        curr_ts = utc_timestamps[end_idx]
        for idx in range(end_idx - 1, -1, -1):
            diff_h = (curr_ts - utc_timestamps[idx]).total_seconds() / 3600.0
            if diff_h >= target_hours:
                return cls._calc_return_from_past(curr_price, float(prices[idx]))
        return None

    @staticmethod
    def _calc_volatility_stats_at(
        utc_timestamps: Sequence[datetime],
        prices: Sequence[float],
        end_idx: int,
        *,
        window: int = _VOL_WINDOW,
    ) -> tuple[float, float]:
        """按结束下标在固定滚动窗口内计算 (年化已实现波动率, 单步收益率标准差)，避免前缀切片。"""
        n = end_idx + 1
        if n < 3 or len(utc_timestamps) < n or len(prices) < n:
            return 0.0, 0.0
        start = max(0, n - (window + 1))
        returns: list[float] = []
        intervals: list[float] = []
        for idx in range(start + 1, n):
            p0 = float(prices[idx - 1])
            p1 = float(prices[idx])
            interval = (utc_timestamps[idx] - utc_timestamps[idx - 1]).total_seconds()
            if p0 > 0.0 and interval > 0.0:
                returns.append((p1 - p0) / p0)
                intervals.append(interval)
        if len(returns) < 2:
            return 0.0, 0.0
        step_std = statistics.stdev(returns)
        annual_periods = 365.0 * 86400.0 / statistics.mean(intervals)
        annualized = step_std * math.sqrt(annual_periods)
        return round(annualized, 6), round(step_std, 6)

    @classmethod
    def _resolve_bars_per_day(
        cls,
        bar_interval: str | None,
        utc_timestamps: Sequence[datetime],
        end_idx: int | None = None,
    ) -> int:
        """按显式周期或严格因果前缀间隔解析每日 K 线根数，确保高频波段窗口按时间尺度对齐。"""
        if bar_interval is not None and bar_interval in cls._BARS_PER_DAY_MAP:
            return cls._BARS_PER_DAY_MAP[bar_interval]
        n = len(utc_timestamps) if end_idx is None else min(len(utc_timestamps), end_idx + 1)
        if n < 2:
            return 1
        start = max(1, n - 20)
        diffs: list[float] = []
        for idx in range(start, n):
            dt_sec = (utc_timestamps[idx] - utc_timestamps[idx - 1]).total_seconds()
            if dt_sec > 0.0:
                diffs.append(dt_sec)
        if not diffs:
            return 1
        diffs.sort()
        median_sec = diffs[len(diffs) // 2]
        if median_sec >= 43200.0:
            return 1
        return max(1, int(round(86400.0 / median_sec)))

    @staticmethod
    def _rolling_extrema(values: Sequence[float], window: int, *, find_max: bool) -> list[float]:
        """使用单调队列在 O(N) 内严格因果计算滑动窗口极值。"""
        n = len(values)
        if n == 0:
            return []
        eff_win = max(1, window)
        dq: deque[int] = deque()
        out: list[float] = [0.0] * n
        for idx, val in enumerate(values):
            cutoff = idx - eff_win
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if find_max:
                while dq and values[dq[-1]] <= val:
                    dq.pop()
            else:
                while dq and values[dq[-1]] >= val:
                    dq.pop()
            dq.append(idx)
            out[idx] = float(values[dq[0]])
        return out

    @staticmethod
    def _calc_swing_factors_at(
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        end_idx: int,
        *,
        bars_per_day: int = 1,
        day_highs: Sequence[float] | None = None,
        day_lows: Sequence[float] | None = None,
        high_20d: Sequence[float] | None = None,
        low_20d: Sequence[float] | None = None,
        high_60d: Sequence[float] | None = None,
        low_60d: Sequence[float] | None = None,
    ) -> dict[str, float | None]:
        """按结束下标与频率感知步长严格因果计算 10 项中短线波段因子（仅使用 <= end_idx 数据）。"""
        step = max(1, bars_per_day)
        curr = float(closes[end_idx])
        gap_ret_1d: float | None = None
        if end_idx >= step and float(closes[end_idx - step]) > 0.0:
            gap_ret_1d = round(float(opens[end_idx]) / float(closes[end_idx - step]) - 1.0, 6)

        clv_ma5: float | None = None
        if end_idx >= 5 * step - 1:
            clv_vals: list[float] = []
            for d_off in range(5):
                j = end_idx - d_off * step
                if step == 1:
                    hi = float(highs[j])
                    lo = float(lows[j])
                elif day_highs is not None and day_lows is not None:
                    hi = float(day_highs[j])
                    lo = float(day_lows[j])
                else:
                    w_start = j - step + 1
                    hi = max(float(highs[k]) for k in range(w_start, j + 1))
                    lo = min(float(lows[k]) for k in range(w_start, j + 1))
                rng = hi - lo
                clv_vals.append((float(closes[j]) - lo) / rng if rng > 1e-10 else 0.5)
            clv_ma5 = round(statistics.fmean(clv_vals), 6)

        efficiency_ratio_10: float | None = None
        if end_idx >= 10 * step:
            abs_path = sum(
                abs(float(closes[end_idx - k * step]) - float(closes[end_idx - (k + 1) * step])) for k in range(10)
            )
            net_move = abs(curr - float(closes[end_idx - 10 * step]))
            efficiency_ratio_10 = round(net_move / abs_path, 6) if abs_path > 1e-10 else 0.0

        rsi_14: float | None = None
        if end_idx >= 14 * step:
            gains = 0.0
            losses = 0.0
            for k in range(14):
                diff = float(closes[end_idx - k * step]) - float(closes[end_idx - (k + 1) * step])
                if diff > 0.0:
                    gains += diff
                elif diff < 0.0:
                    losses -= diff
            denom = gains + losses
            rsi_14 = round(gains / denom, 6) if denom > 1e-10 else 0.5

        drawdown_20: float | None = None
        rebound_from_low_20: float | None = None
        win_20 = 20 * step
        if end_idx >= win_20 - 1:
            if high_20d is not None:
                h20 = float(high_20d[end_idx])
            else:
                h20 = max(float(highs[j]) for j in range(end_idx - win_20 + 1, end_idx + 1))
            if low_20d is not None:
                l20 = float(low_20d[end_idx])
            else:
                l20 = min(float(lows[j]) for j in range(end_idx - win_20 + 1, end_idx + 1))
            drawdown_20 = round((curr / max(h20, 1e-8)) - 1.0, 6)
            rebound_from_low_20 = round((curr / max(l20, 1e-8)) - 1.0, 6)

        vol_regime_ratio_5_20: float | None = None
        if end_idx >= 20 * step:
            sum_5 = 0.0
            sum2_5 = 0.0
            sum_20 = 0.0
            sum2_20 = 0.0
            for k in range(20):
                c_now = float(closes[end_idx - k * step])
                c_prev = float(closes[end_idx - (k + 1) * step])
                ret_k = (c_now / c_prev - 1.0) if c_prev > 0.0 else 0.0
                ret_k2 = ret_k * ret_k
                sum_20 += ret_k
                sum2_20 += ret_k2
                if k < 5:
                    sum_5 += ret_k
                    sum2_5 += ret_k2
            mean_5 = sum_5 / 5.0
            mean_20 = sum_20 / 20.0
            short_vol = math.sqrt(max(0.0, sum2_5 / 5.0 - mean_5 * mean_5))
            long_vol = math.sqrt(max(0.0, sum2_20 / 20.0 - mean_20 * mean_20))
            vol_regime_ratio_5_20 = round(short_vol / long_vol, 6) if long_vol > 1e-10 else 1.0

        momentum_persistence_10: float | None = None
        if end_idx >= 10 * step:
            pos_days = sum(
                1 for k in range(10) if float(closes[end_idx - k * step]) > float(closes[end_idx - (k + 1) * step])
            )
            momentum_persistence_10 = round(pos_days / 10.0, 6)

        return_1m: float | None = None
        if end_idx >= 21 * step and float(closes[end_idx - 21 * step]) > 0.0:
            return_1m = round((curr / float(closes[end_idx - 21 * step])) - 1.0, 6)

        donchian_60: float | None = None
        win_60 = 60 * step
        if end_idx >= win_60 - 1:
            if high_60d is not None and low_60d is not None:
                h60 = float(high_60d[end_idx])
                l60 = float(low_60d[end_idx])
            else:
                h60 = max(float(highs[j]) for j in range(end_idx - win_60 + 1, end_idx + 1))
                l60 = min(float(lows[j]) for j in range(end_idx - win_60 + 1, end_idx + 1))
            donchian_60 = round((curr - l60) / (h60 - l60), 6) if (h60 - l60) > 1e-10 else 0.5

        return {
            "efficiency_ratio_10": efficiency_ratio_10,
            "return_1m": return_1m,
            "clv_ma5": clv_ma5,
            "drawdown_20": drawdown_20,
            "gap_ret_1d": gap_ret_1d,
            "rsi_14": rsi_14,
            "donchian_60": donchian_60,
            "vol_regime_ratio_5_20": vol_regime_ratio_5_20,
            "rebound_from_low_20": rebound_from_low_20,
            "momentum_persistence_10": momentum_persistence_10,
        }

    @classmethod
    def _attach_ohlcv_rsi_factors(
        cls,
        *,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        timestamps: Sequence[datetime],
        series_factors: Sequence[dict[str, float | None]],
        extra_factor_names: Sequence[str],
        bars_per_day: int,
    ) -> None:
        """严格因果计算经 RSI 消融留用的 OHLCV 扩展因子（仅使用 <= idx 历史数据）。"""
        if not series_factors or not extra_factor_names:
            return
        _ = (opens, highs, lows, timestamps)
        requested = set(extra_factor_names)
        need_skew = "ret_skew_20d" in requested
        need_mom_align = "mom_align_3_10_21d" in requested
        if not (need_skew or need_mom_align):
            return

        n = len(closes)
        step = max(1, bars_per_day)
        for idx in range(n):
            row = series_factors[idx]
            curr = float(closes[idx])

            if need_skew:
                val_sk: float | None = None
                if idx >= 20 * step:
                    rets_20 = [
                        (float(closes[idx - k * step]) / float(closes[idx - (k + 1) * step])) - 1.0
                        for k in range(20)
                        if float(closes[idx - (k + 1) * step]) > 0.0
                    ]
                    if len(rets_20) >= 12:
                        arr20 = np.asarray(rets_20, dtype=np.float64)
                        mu = float(np.mean(arr20))
                        centered = arr20 - mu
                        m2 = float(np.mean(centered * centered))
                        if m2 > 1e-12:
                            m3 = float(np.mean(centered * centered * centered))
                            val_sk = round(max(-5.0, min(5.0, m3 / (m2**1.5))), 6)
                        else:
                            val_sk = 0.0
                row["ret_skew_20d"] = val_sk

            if need_mom_align:
                val_ma: float | None = None
                if idx >= 21 * step:
                    c3 = float(closes[idx - 3 * step])
                    c10 = float(closes[idx - 10 * step])
                    c21 = float(closes[idx - 21 * step])
                    if c3 > 0.0 and c10 > 0.0 and c21 > 0.0:
                        s3 = 1.0 if curr > c3 else (-1.0 if curr < c3 else 0.0)
                        s10 = 1.0 if curr > c10 else (-1.0 if curr < c10 else 0.0)
                        s21 = 1.0 if curr > c21 else (-1.0 if curr < c21 else 0.0)
                        val_ma = round((s3 + s10 + s21) / 3.0, 6)
                row["mom_align_3_10_21d"] = val_ma

    @classmethod
    def allowed_session_factor_names(
        cls,
        ablation: SessionFactorAblation | None = None,
        *,
        session_mode: SessionMode | None = None,
        include_basis_factors: bool = True,
    ) -> frozenset[str]:
        """根据消融分组与盘型模式返回允许输出的盘段因子名集合。"""
        return SessionFactorEngine.allowed_factor_names(
            ablation,
            session_mode=session_mode,
            include_basis_factors=include_basis_factors,
        )

    @classmethod
    def build_hmm_observations(
        cls,
        timestamps: Sequence[datetime],
        prices: Sequence[float],
        *,
        highs: Sequence[float] | None = None,
        lows: Sequence[float] | None = None,
    ) -> NDArray[np.float64]:
        """构造与线上/离线共享的严格因果 2 维 HMM 观测序列 [单步收益, 局部波动幅度]。"""
        n = len(prices)
        utc_timestamps = [cls._to_utc(ts) for ts in timestamps]
        obs = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            c = float(prices[i])
            prev_c = float(prices[i - 1]) if i >= 1 else 0.0
            ret_1 = (c / prev_c - 1.0) if i >= 1 and prev_c > 0.0 else 0.0
            _, step_vol = cls._calc_volatility_stats_at(utc_timestamps, prices, i)
            bar_range = 0.0
            if highs is not None and lows is not None and i < len(highs) and i < len(lows):
                bar_range = max(0.0, (float(highs[i]) - float(lows[i])) / max(c, 1e-8))
            obs[i, 0] = ret_1
            obs[i, 1] = max(step_vol, bar_range, 1e-4)
        return obs

    @classmethod
    def build_point_factors(
        cls,
        *,
        timestamps: Sequence[datetime],
        prices: Sequence[float],
        spread_pct: float,
        intl_ref_cny: float | None = None,
        mid_price: float | None = None,
        timesfm_forecast_return: float | None = None,
        timesfm_dist: TimesFMForecastDistribution | None = None,
        kronos_stats: KronosPathStats | None = None,
        hmm_state: HMMRegimeState | None = None,
        hmm_n_states: int | None = None,
        opens: Sequence[float] | None = None,
        highs: Sequence[float] | None = None,
        lows: Sequence[float] | None = None,
        include_swing_factors: bool = False,
        available_at: Sequence[datetime | None] | None = None,
        decision_at: datetime | None = None,
        product_code: str | None = None,
        bar_interval: str | None = None,
        include_session_factors: bool = False,
        session_mode: SessionMode | None = None,
        session_ablation: SessionFactorAblation | None = None,
        include_basis_factors: bool = True,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        max_basis_staleness_seconds: int = 86400,
        session_engine: MarketSessionEngine | None = None,
        extra_factor_names: Sequence[str] | None = None,
    ) -> dict[str, float | None]:
        """在单个历史/实时时点构建统一命名与口径的融合因子字典。"""
        if not prices or len(timestamps) != len(prices):
            return {}
        curr_price = float(prices[-1])
        effective_mid = float(mid_price) if mid_price is not None and mid_price > 0.0 else curr_price

        ret_1d = cls._calc_return_over_hours(timestamps, prices, 24.0)
        ret_3d = cls._calc_return_over_hours(timestamps, prices, 72.0)
        ret_1w = cls._calc_return_over_hours(timestamps, prices, 168.0)
        ann_vol, _ = cls._calc_volatility_stats(timestamps, prices)

        ma10_slice = [float(p) for p in prices[max(0, len(prices) - 10) :]]
        ma10 = statistics.fmean(ma10_slice) if ma10_slice else curr_price
        price_ma10_dev = round((curr_price / max(ma10, 1e-8)) - 1.0, 6)

        price_ma20_dev: float | None = None
        if len(prices) >= 20:
            ma20 = statistics.fmean(float(p) for p in prices[-20:])
            price_ma20_dev = round((curr_price / max(ma20, 1e-8)) - 1.0, 6)

        bank_basis: float | None = None
        if intl_ref_cny is not None and intl_ref_cny > 0.0 and effective_mid > 0.0:
            bank_basis = round((effective_mid / intl_ref_cny) - 1.0, 6)

        timesfm_ret: float | None = None
        timesfm_iqr: float | None = None
        timesfm_q10: float | None = None
        timesfm_q90: float | None = None
        timesfm_skew: float | None = None
        timesfm_path_min: float | None = None
        if timesfm_dist is not None:
            timesfm_ret = cls._round_finite(timesfm_dist.point_return)
            timesfm_iqr = cls._round_finite(timesfm_dist.iqr_return)
            timesfm_q10 = cls._round_finite(timesfm_dist.q10_return)
            timesfm_q90 = cls._round_finite(timesfm_dist.q90_return)
            timesfm_skew = cls._round_finite(timesfm_dist.skew)
            timesfm_path_min = cls._round_finite(timesfm_dist.path_min_return)
        elif timesfm_forecast_return is not None:
            timesfm_ret = cls._round_finite(timesfm_forecast_return)

        kronos_ret: float | None = None
        kronos_std: float | None = None
        kronos_mfe: float | None = None
        kronos_mae: float | None = None
        kronos_range: float | None = None
        kronos_up_prob: float | None = None
        if kronos_stats is not None:
            kronos_ret = round(float(kronos_stats.ret_mean), 6)
            kronos_std = round(float(kronos_stats.ret_std), 6)
            kronos_mfe = round(float(kronos_stats.mfe), 6)
            kronos_mae = round(float(kronos_stats.mae), 6)
            kronos_range = round(float(kronos_stats.range_pct), 6)
            kronos_up_prob = round(float(kronos_stats.up_barrier_prob), 6)

        factors: dict[str, float | None] = {
            "return_1d": ret_1d,
            "return_3d": ret_3d,
            "return_1w": ret_1w,
            "realized_volatility": ann_vol,
            "price_ma10_dev": price_ma10_dev,
            "price_ma20_dev": price_ma20_dev,
            "bank_basis": bank_basis,
            "spread_pct": round(float(spread_pct), 6),
            "timesfm_ret": timesfm_ret,
            "timesfm_iqr": timesfm_iqr,
            "timesfm_q10": timesfm_q10,
            "timesfm_q90": timesfm_q90,
            "timesfm_skew": timesfm_skew,
            "timesfm_path_min": timesfm_path_min,
            "kronos_ret": kronos_ret,
            "kronos_std": kronos_std,
            "kronos_mfe": kronos_mfe,
            "kronos_mae": kronos_mae,
            "kronos_range": kronos_range,
            "kronos_up_prob": kronos_up_prob,
        }

        if include_swing_factors:
            eff_opens = opens if opens is not None and len(opens) == len(prices) else prices
            eff_highs = highs if highs is not None and len(highs) == len(prices) else prices
            eff_lows = lows if lows is not None and len(lows) == len(prices) else prices
            utc_ts = [cls._to_utc(ts) for ts in timestamps]
            bars_per_day = cls._resolve_bars_per_day(bar_interval, utc_ts, len(prices) - 1)
            factors.update(
                cls._calc_swing_factors_at(
                    eff_opens,
                    eff_highs,
                    eff_lows,
                    prices,
                    len(prices) - 1,
                    bars_per_day=bars_per_day,
                )
            )

        enable_session = (
            include_session_factors
            or session_mode is not None
            or (session_ablation is not None and session_ablation != SessionFactorAblation.BASELINE)
        )
        if enable_session:
            eff_opens = opens if opens is not None and len(opens) == len(prices) else prices
            eff_highs = highs if highs is not None and len(highs) == len(prices) else prices
            eff_lows = lows if lows is not None and len(lows) == len(prices) else prices
            factors.update(
                SessionFactorEngine.build_point_factors(
                    timestamps=timestamps,
                    available_at=available_at,
                    opens=eff_opens,
                    highs=eff_highs,
                    lows=eff_lows,
                    closes=prices,
                    decision_at=decision_at,
                    product_code=product_code,
                    bar_interval=bar_interval,
                    session_mode=session_mode,
                    ablation=session_ablation,
                    include_basis_factors=include_basis_factors,
                    basis_bars=basis_bars,
                    max_basis_staleness_seconds=max_basis_staleness_seconds,
                    session_engine=session_engine,
                )
            )

        if hmm_state is not None:
            hmm_dict = HMMRegimeAgent.to_factor_dict(hmm_state, prefix="hmm")
            for key, val in hmm_dict.items():
                factors[key] = round(float(val), 6)
        elif hmm_n_states is not None and hmm_n_states >= 2:
            for idx in range(hmm_n_states):
                factors[f"hmm_state_{idx}_prob"] = None
            factors["hmm_expected_vol"] = None
            factors["hmm_entropy"] = None
            factors["hmm_switch_prob"] = None
            factors["hmm_duration_bars"] = None

        if extra_factor_names:
            eff_opens = opens if opens is not None and len(opens) == len(prices) else prices
            eff_highs = highs if highs is not None and len(highs) == len(prices) else prices
            eff_lows = lows if lows is not None and len(lows) == len(prices) else prices
            utc_ts = [cls._to_utc(ts) for ts in timestamps]
            bars_per_day = cls._resolve_bars_per_day(bar_interval, utc_ts, len(prices) - 1)
            point_list: list[dict[str, float | None]] = [{} for _ in range(len(prices) - 1)] + [factors]
            cls._attach_ohlcv_rsi_factors(
                opens=eff_opens,
                highs=eff_highs,
                lows=eff_lows,
                closes=prices,
                timestamps=utc_ts,
                series_factors=point_list,
                extra_factor_names=extra_factor_names,
                bars_per_day=bars_per_day,
            )
            cls.attach_derived_rsi_factors([factors], extra_factor_names)

        return factors

    @classmethod
    def attach_derived_rsi_factors(
        cls,
        series_factors: Sequence[dict[str, float | None]],
        extra_factor_names: Sequence[str] | None,
        *,
        bars_per_day: int = 1,
    ) -> None:
        """在基础、盘段、HMM 与底座因子就绪后，严格因果挂载经 RSI 消融留用的派生因子（仅使用 <= idx 数据）。"""
        if not series_factors or not extra_factor_names:
            return
        _ = bars_per_day
        requested = set(extra_factor_names)
        need_tfm_snr = "timesfm_snr" in requested
        need_tfm_tail = "timesfm_tail_asym" in requested
        if not (need_tfm_snr or need_tfm_tail):
            return
        for row in series_factors:
            if need_tfm_snr:
                val_snr: float | None = None
                t_ret = row.get("timesfm_ret")
                t_iqr = row.get("timesfm_iqr")
                if t_ret is not None and t_iqr is not None:
                    val_snr = round(max(-10.0, min(10.0, float(t_ret) / max(abs(float(t_iqr)), 1e-4))), 6)
                row["timesfm_snr"] = val_snr
            if need_tfm_tail:
                val_tail: float | None = None
                t_ret = row.get("timesfm_ret")
                t_q10 = row.get("timesfm_q10")
                t_q90 = row.get("timesfm_q90")
                if t_ret is not None and t_q10 is not None and t_q90 is not None:
                    up_wing = max(0.0, float(t_q90) - float(t_ret))
                    dn_wing = max(0.0, float(t_ret) - float(t_q10))
                    denom = up_wing + dn_wing
                    val_tail = round((up_wing - dn_wing) / denom, 6) if denom > 1e-6 else 0.0
                row["timesfm_tail_asym"] = val_tail

    @classmethod
    def build_bar_series_factors(
        cls,
        bars: Sequence[KLineBar],
        *,
        spread_pct: float,
        hmm_n_states: int | None = None,
        base_factors_by_idx: Sequence[Mapping[str, float | None]] | None = None,
        include_intraday_factors: bool = False,
        include_swing_factors: bool = False,
        include_session_factors: bool = False,
        session_mode: SessionMode | None = None,
        session_ablation: SessionFactorAblation | None = None,
        include_basis_factors: bool = True,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        max_basis_staleness_seconds: int = 86400,
        session_engine: MarketSessionEngine | None = None,
        extra_factor_names: Sequence[str] | None = None,
        include_cross_market_factors: bool = False,
        cross_market_series: Mapping[str, Sequence[tuple[datetime, float]]] | None = None,
    ) -> tuple[list[dict[str, float | None]], NDArray[np.float64]]:
        """为 K 线序列逐根构建严格因果基础融合因子与 2 维 HMM 观测矩阵。"""
        n = len(bars)
        if base_factors_by_idx is not None and len(base_factors_by_idx) != n:
            raise ValueError("底座因子行数与 K 线数量不一致")
        timestamps = [cls._to_utc(b.bar_time) for b in bars]
        local_timestamps = [ts.astimezone(cls._SHANGHAI_TZ) for ts in timestamps]
        opens = [float(b.open_price) for b in bars]
        closes = [float(b.close_price) for b in bars]
        highs = [float(b.high_price) for b in bars]
        lows = [float(b.low_price) for b in bars]
        is_monotonic = all(timestamps[i] >= timestamps[i - 1] for i in range(1, n))
        bar_interval = bars[0].interval if bars else None
        product_code = bars[0].product_code if bars else None

        swing_bars_per_day = cls._resolve_bars_per_day(bar_interval, timestamps) if include_swing_factors else 1
        day_highs: list[float] | None = None
        day_lows: list[float] | None = None
        high_20d: list[float] | None = None
        low_20d: list[float] | None = None
        high_60d: list[float] | None = None
        low_60d: list[float] | None = None
        if include_swing_factors and swing_bars_per_day > 1:
            day_highs = cls._rolling_extrema(highs, swing_bars_per_day, find_max=True)
            day_lows = cls._rolling_extrema(lows, swing_bars_per_day, find_max=False)
            high_20d = cls._rolling_extrema(highs, 20 * swing_bars_per_day, find_max=True)
            low_20d = cls._rolling_extrema(lows, 20 * swing_bars_per_day, find_max=False)
            high_60d = cls._rolling_extrema(highs, 60 * swing_bars_per_day, find_max=True)
            low_60d = cls._rolling_extrema(lows, 60 * swing_bars_per_day, find_max=False)

        enable_session = (
            include_session_factors
            or session_mode is not None
            or (session_ablation is not None and session_ablation != SessionFactorAblation.BASELINE)
        )
        session_rows: list[dict[str, float | None]] | None = None
        if enable_session and n > 0:
            session_rows = SessionFactorEngine.build_series_factors(
                timestamps=timestamps,
                available_at=[b.available_at for b in bars],
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                product_code=product_code,
                bar_interval=bar_interval,
                session_mode=session_mode,
                ablation=session_ablation,
                include_basis_factors=include_basis_factors,
                basis_bars=basis_bars,
                max_basis_staleness_seconds=max_basis_staleness_seconds,
                session_engine=session_engine,
            )

        hmm_obs = np.zeros((n, 2), dtype=np.float64)
        ret1_arr = np.zeros(n, dtype=np.float64)
        series_factors: list[dict[str, float | None]] = []
        spread_val = round(float(spread_pct), 6)
        hmm_placeholders: dict[str, float | None] | None = None
        if hmm_n_states is not None and hmm_n_states >= 2:
            hmm_placeholders = {f"hmm_state_{state_idx}_prob": None for state_idx in range(hmm_n_states)}
            hmm_placeholders["hmm_expected_vol"] = None
            hmm_placeholders["hmm_entropy"] = None
            hmm_placeholders["hmm_switch_prob"] = None
            hmm_placeholders["hmm_duration_bars"] = None

        ptr_1d = -1
        ptr_3d = -1
        ptr_1w = -1
        cur_day: date | None = None
        day_high = 0.0
        day_low = 0.0
        for idx in range(n):
            curr_price = closes[idx]
            curr_ts = timestamps[idx]
            curr_local = local_timestamps[idx]
            prev_c = closes[idx - 1] if idx >= 1 else 0.0
            ret_1 = (curr_price / prev_c - 1.0) if idx >= 1 and prev_c > 0.0 else 0.0
            ret1_arr[idx] = ret_1
            ann_vol, step_vol = cls._calc_volatility_stats_at(timestamps, closes, idx)
            bar_range = max(0.0, (highs[idx] - lows[idx]) / max(curr_price, 1e-8))
            hmm_obs[idx, 0] = ret_1
            hmm_obs[idx, 1] = max(step_vol, bar_range, 1e-4)

            # 因果维护上海时区自然日内最高/最低价，用于构建无前视偏差的日内微结构因子
            local_day = curr_local.date()
            if local_day != cur_day:
                cur_day = local_day
                day_high = highs[idx]
                day_low = lows[idx]
            else:
                if highs[idx] > day_high:
                    day_high = highs[idx]
                if lows[idx] < day_low:
                    day_low = lows[idx]
            day_rng = day_high - day_low
            intraday_range_pos = round((curr_price - day_low) / day_rng, 6) if day_rng > 1e-10 else 0.5
            intraday_rally_low = round((curr_price / max(day_low, 1e-8)) - 1.0, 6)

            # 20 根因果 Donchian 通道位置与短长周期波动比
            donchian_20: float | None = None
            if idx >= 19:
                h20 = max(highs[idx - 19 : idx + 1])
                l20 = min(lows[idx - 19 : idx + 1])
                donchian_20 = round((curr_price - l20) / (h20 - l20), 6) if (h20 - l20) > 1e-10 else 0.5

            vol_ratio_8_48: float | None = None
            if idx >= 48:
                v8 = float(np.std(ret1_arr[idx - 7 : idx + 1]))
                v48 = float(np.std(ret1_arr[idx - 47 : idx + 1]))
                vol_ratio_8_48 = round(v8 / max(v48, 1e-6), 6)

            # 上海时区周期性时段编码及复合日内超卖/波动扩展因子
            minute_of_day = curr_local.hour * 60 + curr_local.minute
            session_angle = 2.0 * math.pi * minute_of_day / 1440.0
            session_sin = round(math.sin(session_angle), 6)
            session_cos = round(math.cos(session_angle), 6)
            pos_sin = max(0.0, session_sin)
            session_dip_alpha = round(pos_sin * (0.5 - donchian_20), 6) if donchian_20 is not None else None
            session_vol_expand = round(pos_sin * vol_ratio_8_48, 6) if vol_ratio_8_48 is not None else None

            if is_monotonic:
                while ptr_1d + 1 < idx and (curr_ts - timestamps[ptr_1d + 1]).total_seconds() / 3600.0 >= 24.0:
                    ptr_1d += 1
                while ptr_3d + 1 < idx and (curr_ts - timestamps[ptr_3d + 1]).total_seconds() / 3600.0 >= 72.0:
                    ptr_3d += 1
                while ptr_1w + 1 < idx and (curr_ts - timestamps[ptr_1w + 1]).total_seconds() / 3600.0 >= 168.0:
                    ptr_1w += 1
                ret_1d = cls._calc_return_from_past(curr_price, closes[ptr_1d]) if ptr_1d >= 0 else None
                ret_3d = cls._calc_return_from_past(curr_price, closes[ptr_3d]) if ptr_3d >= 0 else None
                ret_1w = cls._calc_return_from_past(curr_price, closes[ptr_1w]) if ptr_1w >= 0 else None
            else:
                ret_1d = cls._calc_return_over_hours_at(timestamps, closes, idx, 24.0)
                ret_3d = cls._calc_return_over_hours_at(timestamps, closes, idx, 72.0)
                ret_1w = cls._calc_return_over_hours_at(timestamps, closes, idx, 168.0)

            ma10 = statistics.fmean(closes[max(0, idx - 9) : idx + 1])
            price_ma10_dev = round((curr_price / max(ma10, 1e-8)) - 1.0, 6)
            price_ma20_dev: float | None = None
            if idx >= 19:
                ma20 = statistics.fmean(closes[idx - 19 : idx + 1])
                price_ma20_dev = round((curr_price / max(ma20, 1e-8)) - 1.0, 6)

            point: dict[str, float | None] = {
                "return_1d": ret_1d,
                "return_3d": ret_3d,
                "return_1w": ret_1w,
                "realized_volatility": ann_vol,
                "price_ma10_dev": price_ma10_dev,
                "price_ma20_dev": price_ma20_dev,
                "bank_basis": None,
                "spread_pct": spread_val,
                "timesfm_ret": None,
                "timesfm_iqr": None,
                "timesfm_q10": None,
                "timesfm_q90": None,
                "timesfm_skew": None,
                "timesfm_path_min": None,
                "kronos_ret": None,
                "kronos_std": None,
                "kronos_mfe": None,
                "kronos_mae": None,
                "kronos_range": None,
                "kronos_up_prob": None,
            }
            if include_intraday_factors:
                point["donchian_20"] = donchian_20
                point["intraday_range_pos"] = intraday_range_pos
                point["intraday_rally_low"] = intraday_rally_low
                point["vol_ratio_8_48"] = vol_ratio_8_48
                point["session_sin"] = session_sin
                point["session_cos"] = session_cos
                point["session_dip_alpha"] = session_dip_alpha
                point["session_vol_expand"] = session_vol_expand
            if include_swing_factors:
                point.update(
                    cls._calc_swing_factors_at(
                        opens,
                        highs,
                        lows,
                        closes,
                        idx,
                        bars_per_day=swing_bars_per_day,
                        day_highs=day_highs,
                        day_lows=day_lows,
                        high_20d=high_20d,
                        low_20d=low_20d,
                        high_60d=high_60d,
                        low_60d=low_60d,
                    )
                )
            if session_rows is not None:
                point.update(session_rows[idx])
            if hmm_placeholders is not None:
                point.update(hmm_placeholders)
            if base_factors_by_idx is not None:
                point.update(base_factors_by_idx[idx])
            series_factors.append(point)
        if extra_factor_names:
            cls._attach_ohlcv_rsi_factors(
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                timestamps=timestamps,
                series_factors=series_factors,
                extra_factor_names=extra_factor_names,
                bars_per_day=cls._resolve_bars_per_day(bar_interval, timestamps),
            )
        if include_cross_market_factors and n > 0:
            cross_rows = CrossMarketSwingFactorEngine.build_series_factors(
                timestamps=timestamps,
                available_at=[b.available_at for b in bars],
                closes=closes,
                cross_market_series=cross_market_series,
                bars_per_day=cls._resolve_bars_per_day(bar_interval, timestamps),
            )
            for row, cross_row in zip(series_factors, cross_rows, strict=True):
                row.update(cross_row)
        return series_factors, hmm_obs
