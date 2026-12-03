"""线上推理与离线融合实验共享的因果因子构建器。

确保 FeatureEngine（线上实时/回测入口）与 FullPipelineExperimentService（离线训练与消融入口）
使用完全一致的因子命名、时间回望口径、年化波动率定义与缺失掩码语义。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import HMMRegimeState, KronosPathStats
from src.contracts.domains.market_bar import KLineBar

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FusionFactorBuilder:
    """线上与离线共享的多模型融合因果因子构建器。"""

    _VOL_WINDOW: int = 20

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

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
        obs = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            c = float(prices[i])
            prev_c = float(prices[i - 1]) if i >= 1 else 0.0
            ret_1 = (c / prev_c - 1.0) if i >= 1 and prev_c > 0.0 else 0.0
            _, step_vol = cls._calc_volatility_stats(timestamps[: i + 1], prices[: i + 1])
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
        kronos_stats: KronosPathStats | None = None,
        hmm_state: HMMRegimeState | None = None,
        hmm_n_states: int | None = None,
    ) -> dict[str, float | None]:
        """在单个历史/实时时点构建统一命名与口径的融合因子字典。"""
        if not prices or len(timestamps) != len(prices):
            return {}
        curr_price = float(prices[-1])
        effective_mid = float(mid_price) if mid_price is not None and mid_price > 0.0 else curr_price

        ret_1d = cls._calc_return_over_hours(timestamps, prices, 24.0)
        ret_3d = cls._calc_return_over_hours(timestamps, prices, 72.0)
        ret_1w = cls._calc_return_over_hours(timestamps, prices, 168.0)
        ann_vol, step_vol = cls._calc_volatility_stats(timestamps, prices)

        ma10_slice = [float(p) for p in prices[max(0, len(prices) - 10) :]]
        ma10 = statistics.fmean(ma10_slice) if ma10_slice else curr_price
        price_ma10_dev = round((curr_price / max(ma10, 1e-8)) - 1.0, 6)

        bank_basis: float | None = None
        if intl_ref_cny is not None and intl_ref_cny > 0.0 and effective_mid > 0.0:
            bank_basis = round((effective_mid / intl_ref_cny) - 1.0, 6)

        timesfm_ret: float | None = None
        timesfm_iqr: float | None = None
        if timesfm_forecast_return is not None and math.isfinite(timesfm_forecast_return):
            timesfm_ret = round(float(timesfm_forecast_return), 6)
            timesfm_iqr = round(max(step_vol * 2.0, 1e-4), 6)

        kronos_ret: float | None = None
        kronos_mfe: float | None = None
        kronos_mae: float | None = None
        if kronos_stats is not None:
            kronos_ret = round(float(kronos_stats.ret_mean), 6)
            kronos_mfe = round(float(kronos_stats.mfe), 6)
            kronos_mae = round(float(kronos_stats.mae), 6)

        factors: dict[str, float | None] = {
            "return_1d": ret_1d,
            "return_3d": ret_3d,
            "return_1w": ret_1w,
            "realized_volatility": ann_vol,
            "price_ma10_dev": price_ma10_dev,
            "bank_basis": bank_basis,
            "spread_pct": round(float(spread_pct), 6),
            "timesfm_ret": timesfm_ret,
            "timesfm_iqr": timesfm_iqr,
            "kronos_ret": kronos_ret,
            "kronos_mfe": kronos_mfe,
            "kronos_mae": kronos_mae,
        }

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

        return factors

    @classmethod
    def build_bar_series_factors(
        cls,
        bars: Sequence[KLineBar],
        *,
        spread_pct: float,
        hmm_n_states: int | None = None,
    ) -> tuple[list[dict[str, float | None]], NDArray[np.float64]]:
        """为 K 线序列逐根构建严格因果基础融合因子与 2 维 HMM 观测矩阵。"""
        timestamps = [cls._to_utc(b.bar_time) for b in bars]
        closes = [float(b.close_price) for b in bars]
        highs = [float(b.high_price) for b in bars]
        lows = [float(b.low_price) for b in bars]
        hmm_obs = cls.build_hmm_observations(timestamps, closes, highs=highs, lows=lows)

        series_factors: list[dict[str, float | None]] = []
        for idx in range(len(bars)):
            point = cls.build_point_factors(
                timestamps=timestamps[: idx + 1],
                prices=closes[: idx + 1],
                spread_pct=spread_pct,
                intl_ref_cny=None,
                mid_price=closes[idx],
                timesfm_forecast_return=None,
                kronos_stats=None,
                hmm_state=None,
                hmm_n_states=hmm_n_states,
            )
            series_factors.append(point)
        return series_factors, hmm_obs
