"""严格因果（PIT）多盘段、跨盘联动与境内外基差因子引擎。

基于冻结的亚盘/欧盘/美盘窗口规范（MarketSessionEngine），以流式与逐点一致的口径计算：
1. 盘段激活标记（含欧盘/美盘重叠显式标记）；
2. 已完结盘段统计（须同时满足窗口关闭且全部组成 K 线在决策时刻可见）；
3. 盘中实时统计（仅使用截至决策时刻已完结且可见的 K 线，记录覆盖率与缺失状态）；
4. 跨盘延续/反转与前序完结盘段特征；
5. 境内外黄金基差（仅在同期、单位与汇率对齐且 PIT 可见时输出，否则优雅记录缺失与零覆盖）。
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import ClassVar

from src.commons.logging import LogManager
from src.contracts.domains.market_bar import XAUUSD_PRODUCT
from src.contracts.domains.session import (
    BasisReferenceBar,
    SessionWindowInstance,
)
from src.contracts.enums.trading import SessionFactorAblation, SessionMode, TradingSession
from src.services.market.session_windows import MarketSessionEngine

logger = LogManager.get_logger(__name__)


@dataclass
class _SessionWindowAccumulator:
    """单个盘段窗口实例的严格因果流式统计累加器。"""

    window: SessionWindowInstance
    expected_bars: int
    count: int = 0
    first_open: float = 0.0
    last_close: float = 0.0
    max_high: float = 0.0
    min_low: float = 0.0
    prev_close: float | None = None
    sum_sq_ret: float = 0.0
    last_bar_time: datetime | None = None
    max_available_at: datetime | None = None

    def update(
        self,
        *,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
        bar_time: datetime,
        available_at: datetime,
    ) -> None:
        """按因果顺序并入一根已可见 K 线。"""
        if self.count == 0:
            self.first_open = open_price
            self.max_high = high_price
            self.min_low = low_price
        else:
            if high_price > self.max_high:
                self.max_high = high_price
            if low_price < self.min_low:
                self.min_low = low_price
            if self.prev_close is not None and self.prev_close > 0.0:
                step_ret = (close_price - self.prev_close) / self.prev_close
                self.sum_sq_ret += step_ret * step_ret
        self.last_close = close_price
        self.prev_close = close_price
        self.count += 1
        self.last_bar_time = bar_time
        if self.max_available_at is None or available_at > self.max_available_at:
            self.max_available_at = available_at

    def to_stats(self) -> tuple[float | None, float | None, float | None, float, float]:
        """导出 (收益率, 振幅, 已实现波动率, 覆盖率, 缺失标记)。"""
        if self.count <= 0 or self.first_open <= 0.0:
            return None, None, None, 0.0, 1.0
        ret = round((self.last_close - self.first_open) / self.first_open, 6)
        rng = round((self.max_high - self.min_low) / self.first_open, 6)
        vol = round(math.sqrt(self.sum_sq_ret), 6)
        cov = round(min(1.0, self.count / max(self.expected_bars, 1)), 6)
        return ret, rng, vol, cov, 0.0


@LogManager.trace_class
class SessionFactorEngine:
    """严格因果多盘段、跨盘联动与境内外基差因子构建引擎。"""

    _GRAMS_PER_TROY_OUNCE: ClassVar[float] = 31.1034768
    _INTERVAL_SECONDS: ClassVar[dict[str, int]] = {
        "m5": 300,
        "m15": 900,
        "m30": 1800,
        "m60": 3600,
        "h4": 14400,
        "day": 86400,
    }
    _MAX_CACHED_WINDOWS: ClassVar[int] = 8
    _DEFAULT_BASIS_STALENESS_SEC: ClassVar[int] = 86400

    SESSION_TAG_NAMES: ClassVar[tuple[str, ...]] = (
        "session_is_asia",
        "session_is_europe",
        "session_is_us",
        "session_is_eu_us_overlap",
    )
    ASIA_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "asia_prev_ret",
        "asia_prev_range",
        "asia_prev_vol",
        "asia_prev_coverage",
        "asia_prev_missing",
        "asia_live_ret",
        "asia_live_range",
        "asia_live_vol",
        "asia_live_coverage",
        "asia_live_missing",
    )
    EUROPE_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "europe_prev_ret",
        "europe_prev_range",
        "europe_prev_vol",
        "europe_prev_coverage",
        "europe_prev_missing",
        "europe_live_ret",
        "europe_live_range",
        "europe_live_vol",
        "europe_live_coverage",
        "europe_live_missing",
    )
    US_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "us_prev_ret",
        "us_prev_range",
        "us_prev_vol",
        "us_prev_coverage",
        "us_prev_missing",
        "us_live_ret",
        "us_live_range",
        "us_live_vol",
        "us_live_coverage",
        "us_live_missing",
    )
    CROSS_SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "cross_asia_to_eu_cont",
        "cross_eu_to_us_cont",
        "cross_us_to_asia_cont",
        "cross_prior_session_ret",
        "cross_prior_session_vol",
        "cross_prior_session_range",
        "cross_eu_us_vol_ratio",
        "cross_asia_us_ret_diff",
    )
    BASIS_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "basis_cny_per_g_spread",
        "basis_cny_per_g_diff",
        "basis_coverage",
        "basis_missing",
    )
    ALL_SESSION_FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        SESSION_TAG_NAMES
        + ASIA_FACTOR_NAMES
        + EUROPE_FACTOR_NAMES
        + US_FACTOR_NAMES
        + CROSS_SESSION_FACTOR_NAMES
        + BASIS_FACTOR_NAMES
    )

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """规范化时间为带时区的 UTC 时间戳。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _sign(value: float) -> float:
        """返回数值方向符号（+1 / -1 / 0）。"""
        if value > 0.0:
            return 1.0
        if value < 0.0:
            return -1.0
        return 0.0

    @classmethod
    def _resolve_bar_seconds(
        cls,
        bar_interval: str | None,
        utc_timestamps: Sequence[datetime],
    ) -> int:
        """结合显式周期或前缀时间间隔确定单根 K 线时长（秒）。"""
        if bar_interval is not None and bar_interval in cls._INTERVAL_SECONDS:
            return cls._INTERVAL_SECONDS[bar_interval]
        diffs: list[float] = []
        limit = min(len(utc_timestamps), 25)
        for i in range(1, limit):
            dt_sec = (utc_timestamps[i] - utc_timestamps[i - 1]).total_seconds()
            if dt_sec > 0.0:
                diffs.append(dt_sec)
        if not diffs:
            return 86400
        diffs.sort()
        median_sec = diffs[len(diffs) // 2]
        if median_sec >= 43200.0:
            return 86400
        return max(60, int(round(median_sec)))

    @classmethod
    def _is_usd_per_oz_product(cls, product_code: str | None) -> bool:
        """判断标的报价单位是否为美元每盎司（USD/oz）。"""
        if not product_code:
            return False
        upper = product_code.upper()
        return upper == XAUUSD_PRODUCT.upper() or "XAUUSD" in upper

    @classmethod
    def _expected_bars_in_window(cls, window: SessionWindowInstance, bar_seconds: int) -> int:
        """估算单个盘段窗口内理论应包含的 K 线根数。"""
        window_seconds = (window.end_utc - window.start_utc).total_seconds()
        return max(1, int(round(window_seconds / max(bar_seconds, 1))))

    @classmethod
    def _resolve_completed_window(
        cls,
        engine: MarketSessionEngine,
        session: TradingSession,
        decision_at: datetime,
        curr_bar_time: datetime,
        bar_seconds: int,
    ) -> SessionWindowInstance:
        """解析决策时刻已严格完结的最近盘段窗口，防范延迟到达导致的未完结泄漏。"""
        candidate = engine.latest_completed_session_window(session, decision_at)
        # 若当前 K 线本身仍落在该窗口内且尚未触达窗口尾端，说明窗口后续 K 线尚未到达，须回退至上一完结窗口
        if curr_bar_time < candidate.end_utc and (curr_bar_time + timedelta(seconds=bar_seconds)) < candidate.end_utc:
            return engine.latest_completed_session_window(session, candidate.start_utc)
        return candidate

    @classmethod
    def _compute_basis_factors(
        cls,
        *,
        decision_at: datetime,
        curr_close: float,
        is_target_usd_per_oz: bool,
        sorted_basis: Sequence[BasisReferenceBar],
        basis_avail_utc: Sequence[datetime],
        max_staleness_seconds: int,
    ) -> dict[str, float | None]:
        """严格因果计算境内外黄金基差；缺乏同期对齐可见数据时记录缺失与零覆盖。"""
        if not sorted_basis or curr_close <= 0.0:
            return {
                "basis_cny_per_g_spread": None,
                "basis_cny_per_g_diff": None,
                "basis_coverage": 0.0,
                "basis_missing": 1.0,
            }

        pos = bisect_right(basis_avail_utc, decision_at) - 1
        chosen: BasisReferenceBar | None = None
        while pos >= 0:
            candidate = sorted_basis[pos]
            bar_utc = cls._to_utc(candidate.bar_time)
            if bar_utc <= decision_at:
                staleness = (decision_at - bar_utc).total_seconds()
                if 0.0 <= staleness <= max_staleness_seconds:
                    chosen = candidate
                break
            pos -= 1

        if chosen is None:
            return {
                "basis_cny_per_g_spread": None,
                "basis_cny_per_g_diff": None,
                "basis_coverage": 0.0,
                "basis_missing": 1.0,
            }

        ref_cny = chosen.resolved_cny_per_g()
        if ref_cny is None or ref_cny <= 0.0:
            return {
                "basis_cny_per_g_spread": None,
                "basis_cny_per_g_diff": None,
                "basis_coverage": 0.0,
                "basis_missing": 1.0,
            }

        if is_target_usd_per_oz:
            if chosen.fx_usdcny is None or chosen.fx_usdcny <= 0.0:
                return {
                    "basis_cny_per_g_spread": None,
                    "basis_cny_per_g_diff": None,
                    "basis_coverage": 0.0,
                    "basis_missing": 1.0,
                }
            intl_cny = curr_close * float(chosen.fx_usdcny) / cls._GRAMS_PER_TROY_OUNCE
            domestic_cny = ref_cny
        else:
            domestic_cny = curr_close
            intl_cny = ref_cny

        if domestic_cny <= 0.0 or intl_cny <= 0.0 or not (math.isfinite(domestic_cny) and math.isfinite(intl_cny)):
            return {
                "basis_cny_per_g_spread": None,
                "basis_cny_per_g_diff": None,
                "basis_coverage": 0.0,
                "basis_missing": 1.0,
            }

        return {
            "basis_cny_per_g_spread": round((domestic_cny - intl_cny) / intl_cny, 6),
            "basis_cny_per_g_diff": round(domestic_cny - intl_cny, 6),
            "basis_coverage": 1.0,
            "basis_missing": 0.0,
        }

    @classmethod
    def _assemble_point_dict(
        cls,
        *,
        engine: MarketSessionEngine,
        decision_at: datetime,
        curr_bar_time: datetime,
        curr_close: float,
        bar_seconds: int,
        accumulators: dict[TradingSession, dict[datetime, _SessionWindowAccumulator]],
        is_target_usd_per_oz: bool,
        sorted_basis: Sequence[BasisReferenceBar],
        basis_avail_utc: Sequence[datetime],
        max_basis_staleness_seconds: int,
        allowed_names: frozenset[str],
    ) -> dict[str, float | None]:
        """汇总单个决策时点的盘段标记、盘段统计、跨盘特征与基差并按消融掩码过滤。"""
        if not allowed_names:
            return {}

        dec_info = engine.classify(decision_at)
        raw: dict[str, float | None] = {
            "session_is_asia": 1.0 if dec_info.is_asia else 0.0,
            "session_is_europe": 1.0 if dec_info.is_europe else 0.0,
            "session_is_us": 1.0 if dec_info.is_us else 0.0,
            "session_is_eu_us_overlap": 1.0 if dec_info.is_eu_us_overlap else 0.0,
        }

        prev_ret_map: dict[TradingSession, float | None] = {}
        prev_vol_map: dict[TradingSession, float | None] = {}
        prev_rng_map: dict[TradingSession, float | None] = {}
        prev_end_map: dict[TradingSession, datetime] = {}
        live_ret_map: dict[TradingSession, float | None] = {}

        for session in (TradingSession.ASIA, TradingSession.EUROPE, TradingSession.US):
            prefix = session.value
            done_win = cls._resolve_completed_window(engine, session, decision_at, curr_bar_time, bar_seconds)
            done_acc = accumulators[session].get(done_win.start_utc)
            if (
                done_acc is not None
                and done_acc.max_available_at is not None
                and done_acc.max_available_at <= decision_at
            ):
                p_ret, p_rng, p_vol, p_cov, p_miss = done_acc.to_stats()
            else:
                p_ret, p_rng, p_vol, p_cov, p_miss = None, None, None, 0.0, 1.0

            raw[f"{prefix}_prev_ret"] = p_ret
            raw[f"{prefix}_prev_range"] = p_rng
            raw[f"{prefix}_prev_vol"] = p_vol
            raw[f"{prefix}_prev_coverage"] = p_cov
            raw[f"{prefix}_prev_missing"] = p_miss
            prev_ret_map[session] = p_ret
            prev_vol_map[session] = p_vol
            prev_rng_map[session] = p_rng
            if p_ret is not None:
                prev_end_map[session] = done_win.end_utc

            active_win = dec_info.session_windows.get(session)
            if active_win is not None:
                live_acc = accumulators[session].get(active_win.start_utc)
                if live_acc is not None:
                    l_ret, l_rng, l_vol, l_cov, l_miss = live_acc.to_stats()
                else:
                    l_ret, l_rng, l_vol, l_cov, l_miss = None, None, None, 0.0, 1.0
            else:
                l_ret, l_rng, l_vol, l_cov, l_miss = None, None, None, 0.0, 1.0

            raw[f"{prefix}_live_ret"] = l_ret
            raw[f"{prefix}_live_range"] = l_rng
            raw[f"{prefix}_live_vol"] = l_vol
            raw[f"{prefix}_live_coverage"] = l_cov
            raw[f"{prefix}_live_missing"] = l_miss
            live_ret_map[session] = l_ret

        # 跨盘延续与反转特征
        asia_prev_ret = prev_ret_map[TradingSession.ASIA]
        eu_prev_ret = prev_ret_map[TradingSession.EUROPE]
        us_prev_ret = prev_ret_map[TradingSession.US]
        asia_live_ret = live_ret_map[TradingSession.ASIA]
        eu_live_ret = live_ret_map[TradingSession.EUROPE]
        us_live_ret = live_ret_map[TradingSession.US]

        eu_target = eu_live_ret if eu_live_ret is not None else eu_prev_ret
        raw["cross_asia_to_eu_cont"] = (
            round(cls._sign(asia_prev_ret) * eu_target, 6)
            if asia_prev_ret is not None and eu_target is not None
            else None
        )

        eu_driver = eu_live_ret if (dec_info.is_eu_us_overlap and eu_live_ret is not None) else eu_prev_ret
        us_target = us_live_ret if us_live_ret is not None else us_prev_ret
        raw["cross_eu_to_us_cont"] = (
            round(cls._sign(eu_driver) * us_target, 6) if eu_driver is not None and us_target is not None else None
        )

        asia_target = asia_live_ret if asia_live_ret is not None else asia_prev_ret
        raw["cross_us_to_asia_cont"] = (
            round(cls._sign(us_prev_ret) * asia_target, 6)
            if us_prev_ret is not None and asia_target is not None
            else None
        )

        # 最近完结盘段的收益、波动与振幅
        if prev_end_map:
            latest_session = max(prev_end_map, key=lambda s: prev_end_map[s])
            raw["cross_prior_session_ret"] = prev_ret_map[latest_session]
            raw["cross_prior_session_vol"] = prev_vol_map[latest_session]
            raw["cross_prior_session_range"] = prev_rng_map[latest_session]
        else:
            raw["cross_prior_session_ret"] = None
            raw["cross_prior_session_vol"] = None
            raw["cross_prior_session_range"] = None

        eu_prev_vol = prev_vol_map[TradingSession.EUROPE]
        us_prev_vol = prev_vol_map[TradingSession.US]
        raw["cross_eu_us_vol_ratio"] = (
            round(eu_prev_vol / max(us_prev_vol, 1e-6), 6)
            if eu_prev_vol is not None and us_prev_vol is not None
            else None
        )
        raw["cross_asia_us_ret_diff"] = (
            round(asia_prev_ret - us_prev_ret, 6) if asia_prev_ret is not None and us_prev_ret is not None else None
        )

        # 境内外基差特征（仅在允许集合包含基差因子时计算）
        if any(name in allowed_names for name in cls.BASIS_FACTOR_NAMES):
            raw.update(
                cls._compute_basis_factors(
                    decision_at=decision_at,
                    curr_close=curr_close,
                    is_target_usd_per_oz=is_target_usd_per_oz,
                    sorted_basis=sorted_basis,
                    basis_avail_utc=basis_avail_utc,
                    max_staleness_seconds=max_basis_staleness_seconds,
                )
            )

        return {name: raw[name] for name in cls.ALL_SESSION_FACTOR_NAMES if name in allowed_names}

    @classmethod
    def default_ablation_for_mode(cls, session_mode: SessionMode | None) -> SessionFactorAblation:
        """按盘型模式返回默认盘段因子消融分组。"""
        if session_mode == SessionMode.ASIA:
            return SessionFactorAblation.ASIA_FACTORS
        if session_mode == SessionMode.EUROPE:
            return SessionFactorAblation.EUROPE_FACTORS
        if session_mode == SessionMode.US:
            return SessionFactorAblation.US_FACTORS
        return SessionFactorAblation.CROSS_SESSION_FACTORS

    @classmethod
    def allowed_factor_names(
        cls,
        ablation: SessionFactorAblation | None = None,
        *,
        session_mode: SessionMode | None = None,
        include_basis_factors: bool = True,
    ) -> frozenset[str]:
        """根据消融分组与盘型模式返回允许输出的盘段因子名集合。"""
        effective = ablation if ablation is not None else cls.default_ablation_for_mode(session_mode)
        if effective == SessionFactorAblation.BASELINE:
            return frozenset()
        if effective == SessionFactorAblation.SESSION_TAGS:
            return frozenset(cls.SESSION_TAG_NAMES)

        names: set[str] = set(cls.SESSION_TAG_NAMES)
        if effective == SessionFactorAblation.ASIA_FACTORS:
            names.update(cls.ASIA_FACTOR_NAMES)
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.EUROPE_FACTORS:
            names.update(cls.EUROPE_FACTOR_NAMES)
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.US_FACTORS:
            names.update(cls.US_FACTOR_NAMES)
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.SESSION_STATS:
            names.update(cls.ASIA_FACTOR_NAMES)
            names.update(cls.EUROPE_FACTOR_NAMES)
            names.update(cls.US_FACTOR_NAMES)
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.CROSS_SESSION_FACTORS:
            names.update(cls.ASIA_FACTOR_NAMES)
            names.update(cls.EUROPE_FACTOR_NAMES)
            names.update(cls.US_FACTOR_NAMES)
            names.update(cls.CROSS_SESSION_FACTOR_NAMES)
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.DROP_ASIA:
            names.update(cls.EUROPE_FACTOR_NAMES)
            names.update(cls.US_FACTOR_NAMES)
            names.update(
                (
                    "cross_eu_to_us_cont",
                    "cross_prior_session_ret",
                    "cross_prior_session_vol",
                    "cross_prior_session_range",
                    "cross_eu_us_vol_ratio",
                )
            )
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.DROP_EUROPE:
            names.update(cls.ASIA_FACTOR_NAMES)
            names.update(cls.US_FACTOR_NAMES)
            names.update(
                (
                    "cross_us_to_asia_cont",
                    "cross_prior_session_ret",
                    "cross_prior_session_vol",
                    "cross_prior_session_range",
                    "cross_asia_us_ret_diff",
                )
            )
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        if effective == SessionFactorAblation.DROP_US:
            names.update(cls.ASIA_FACTOR_NAMES)
            names.update(cls.EUROPE_FACTOR_NAMES)
            names.update(
                (
                    "cross_asia_to_eu_cont",
                    "cross_prior_session_ret",
                    "cross_prior_session_vol",
                    "cross_prior_session_range",
                )
            )
            if include_basis_factors:
                names.update(cls.BASIS_FACTOR_NAMES)
            return frozenset(names)
        return frozenset(names)

    @classmethod
    def build_series_factors(
        cls,
        *,
        timestamps: Sequence[datetime],
        available_at: Sequence[datetime | None],
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        product_code: str | None = None,
        bar_interval: str | None = None,
        session_mode: SessionMode | None = None,
        ablation: SessionFactorAblation | None = None,
        include_basis_factors: bool = True,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        max_basis_staleness_seconds: int = _DEFAULT_BASIS_STALENESS_SEC,
        session_engine: MarketSessionEngine | None = None,
    ) -> list[dict[str, float | None]]:
        """为整段 K 线序列流式构建严格因果盘段、跨盘与基差因子。"""
        n = len(closes)
        if n == 0:
            return []
        allowed_names = cls.allowed_factor_names(
            ablation,
            session_mode=session_mode,
            include_basis_factors=include_basis_factors,
        )
        if not allowed_names:
            return [{} for _ in range(n)]

        engine = session_engine or MarketSessionEngine()
        utc_times = [cls._to_utc(ts) for ts in timestamps]
        utc_avail = [
            cls._to_utc(avail) if avail is not None else utc_times[idx] for idx, avail in enumerate(available_at)
        ]
        bar_seconds = cls._resolve_bar_seconds(bar_interval, utc_times)
        is_usd_oz = cls._is_usd_per_oz_product(product_code)

        sorted_basis: list[BasisReferenceBar] = []
        basis_avail_utc: list[datetime] = []
        if basis_bars:
            sorted_basis = sorted(basis_bars, key=lambda b: cls._to_utc(b.available_at))
            basis_avail_utc = [cls._to_utc(b.available_at) for b in sorted_basis]

        accumulators: dict[TradingSession, dict[datetime, _SessionWindowAccumulator]] = {
            TradingSession.ASIA: {},
            TradingSession.EUROPE: {},
            TradingSession.US: {},
        }

        rows: list[dict[str, float | None]] = []
        for idx in range(n):
            bar_ts = utc_times[idx]
            avail_ts = utc_avail[idx]
            decision_at = max(avail_ts, bar_ts)

            bar_info = engine.classify(bar_ts)
            for session, win in bar_info.session_windows.items():
                sess_map = accumulators[session]
                acc = sess_map.get(win.start_utc)
                if acc is None:
                    acc = _SessionWindowAccumulator(
                        window=win,
                        expected_bars=cls._expected_bars_in_window(win, bar_seconds),
                    )
                    sess_map[win.start_utc] = acc
                    if len(sess_map) > cls._MAX_CACHED_WINDOWS:
                        oldest_key = min(sess_map)
                        del sess_map[oldest_key]
                acc.update(
                    open_price=float(opens[idx]),
                    high_price=float(highs[idx]),
                    low_price=float(lows[idx]),
                    close_price=float(closes[idx]),
                    bar_time=bar_ts,
                    available_at=avail_ts,
                )

            rows.append(
                cls._assemble_point_dict(
                    engine=engine,
                    decision_at=decision_at,
                    curr_bar_time=bar_ts,
                    curr_close=float(closes[idx]),
                    bar_seconds=bar_seconds,
                    accumulators=accumulators,
                    is_target_usd_per_oz=is_usd_oz,
                    sorted_basis=sorted_basis,
                    basis_avail_utc=basis_avail_utc,
                    max_basis_staleness_seconds=max_basis_staleness_seconds,
                    allowed_names=allowed_names,
                )
            )
        return rows

    @classmethod
    def build_point_factors(
        cls,
        *,
        timestamps: Sequence[datetime],
        available_at: Sequence[datetime | None] | None,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        decision_at: datetime | None = None,
        product_code: str | None = None,
        bar_interval: str | None = None,
        session_mode: SessionMode | None = None,
        ablation: SessionFactorAblation | None = None,
        include_basis_factors: bool = True,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        max_basis_staleness_seconds: int = _DEFAULT_BASIS_STALENESS_SEC,
        session_engine: MarketSessionEngine | None = None,
    ) -> dict[str, float | None]:
        """在单个历史/实时决策时点构建严格因果盘段、跨盘与基差因子，与序列入口逐位一致。"""
        n = len(closes)
        if n == 0:
            return {}
        allowed_names = cls.allowed_factor_names(
            ablation,
            session_mode=session_mode,
            include_basis_factors=include_basis_factors,
        )
        if not allowed_names:
            return {}

        engine = session_engine or MarketSessionEngine()
        utc_times = [cls._to_utc(ts) for ts in timestamps]
        utc_avail: list[datetime] = []
        for idx in range(n):
            raw_avail = available_at[idx] if available_at is not None else None
            utc_avail.append(cls._to_utc(raw_avail) if raw_avail is not None else utc_times[idx])
        eff_decision_at = cls._to_utc(decision_at) if decision_at is not None else max(utc_avail[-1], utc_times[-1])
        bar_seconds = cls._resolve_bar_seconds(bar_interval, utc_times)
        is_usd_oz = cls._is_usd_per_oz_product(product_code)

        # 仅保留决策时刻前（含）已可见的 K 线，避免任何未来泄漏
        visible_indices = [idx for idx in range(n) if utc_avail[idx] <= eff_decision_at]
        if not visible_indices:
            return {name: None for name in cls.ALL_SESSION_FACTOR_NAMES if name in allowed_names}

        sorted_basis: list[BasisReferenceBar] = []
        basis_avail_utc: list[datetime] = []
        if basis_bars:
            sorted_basis = sorted(basis_bars, key=lambda b: cls._to_utc(b.available_at))
            basis_avail_utc = [cls._to_utc(b.available_at) for b in sorted_basis]

        accumulators: dict[TradingSession, dict[datetime, _SessionWindowAccumulator]] = {
            TradingSession.ASIA: {},
            TradingSession.EUROPE: {},
            TradingSession.US: {},
        }
        # 仅需扫描最近 14 天内的可见 K 线即可覆盖全部最近完结盘段与当前盘段
        cutoff_time = eff_decision_at - timedelta(days=14)
        for idx in visible_indices:
            bar_ts = utc_times[idx]
            if bar_ts < cutoff_time:
                continue
            avail_ts = utc_avail[idx]
            bar_info = engine.classify(bar_ts)
            for session, win in bar_info.session_windows.items():
                sess_map = accumulators[session]
                acc = sess_map.get(win.start_utc)
                if acc is None:
                    acc = _SessionWindowAccumulator(
                        window=win,
                        expected_bars=cls._expected_bars_in_window(win, bar_seconds),
                    )
                    sess_map[win.start_utc] = acc
                acc.update(
                    open_price=float(opens[idx]),
                    high_price=float(highs[idx]),
                    low_price=float(lows[idx]),
                    close_price=float(closes[idx]),
                    bar_time=bar_ts,
                    available_at=avail_ts,
                )

        last_vis = visible_indices[-1]
        return cls._assemble_point_dict(
            engine=engine,
            decision_at=eff_decision_at,
            curr_bar_time=utc_times[last_vis],
            curr_close=float(closes[last_vis]),
            bar_seconds=bar_seconds,
            accumulators=accumulators,
            is_target_usd_per_oz=is_usd_oz,
            sorted_basis=sorted_basis,
            basis_avail_utc=basis_avail_utc,
            max_basis_staleness_seconds=max_basis_staleness_seconds,
            allowed_names=allowed_names,
        )
