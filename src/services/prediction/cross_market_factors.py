"""严格因果（PIT）跨市场基差、价格发现与分数阶差分中短线因子引擎。

面向中短线波段（W1/W2）主流程，在线上推理与离线研究之间共用同一套严格因果计算逻辑：
1. 跨市场基差与价格发现（4 维）：td_spot_basis、efp_pct、lead_xau_cny_gap5、sge_prem_chg5；
2. 分数阶差分宏观与期现锚（4 维）：shfe_sge_fd、sge_prem_fd、us10y_fd、dxy_fd；
3. 陈旧度感知与缺失容错：任一辅助序列缺失或超过最大陈旧度时输出 None，由融合树模型原生缺失分支处理。
"""

from __future__ import annotations

import math
import operator
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import ClassVar

from src.commons.logging import LogManager

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class CrossMarketSwingFactorEngine:
    """构建严格时点一致（PIT）的 8 维跨市场与分数阶差分中短线波段因子。"""

    _GRAMS_PER_TROY_OUNCE: ClassVar[float] = 31.1034768
    _FFD_THRESH: ClassVar[float] = 1e-4
    _FFD_MAX_LEN: ClassVar[int] = 60
    _FFD_D_SHFE_SGE: ClassVar[float] = 0.05
    _FFD_D_SGE_PREM: ClassVar[float] = 0.05
    _FFD_D_US10Y: ClassVar[float] = 0.30
    _FFD_D_DXY: ClassVar[float] = 0.25
    _DEFAULT_STALENESS_SECONDS: ClassVar[dict[str, int]] = {
        "WG-XAUUSD": 7 * 86400,
        "COMEX-GC": 7 * 86400,
        "SHFE-AU0": 7 * 86400,
        "SGE-Au(T+D)": 7 * 86400,
        "MACRO-USDCNY": 10 * 86400,
        "MACRO-US10Y": 10 * 86400,
        "MACRO-DXY": 16 * 86400,
    }

    FACTOR_NAMES: ClassVar[tuple[str, ...]] = (
        "td_spot_basis",
        "efp_pct",
        "lead_xau_cny_gap5",
        "sge_prem_chg5",
        "shfe_sge_fd",
        "sge_prem_fd",
        "us10y_fd",
        "dxy_fd",
    )
    REQUIRED_AUX_SPECS: ClassVar[tuple[tuple[str, str], ...]] = (
        ("WG-XAUUSD", "fx678_gold"),
        ("COMEX-GC", "fx678_gold"),
        ("SHFE-AU0", "fx678_gold"),
        ("SGE-Au(T+D)", "fx678_gold"),
        ("MACRO-USDCNY", "macro_daily"),
        ("MACRO-US10Y", "macro_daily"),
        ("MACRO-DXY", "macro_daily"),
    )

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """规范化时间戳为带时区的 UTC 时间。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _round_finite(val: float | None) -> float | None:
        """有限值保留 6 位小数，非法或缺失值返回 None。"""
        if val is None or not math.isfinite(val):
            return None
        return round(float(val), 6)

    @classmethod
    def _ffd_weights(cls, order_d: float) -> tuple[float, ...]:
        """构造固定窗口分数阶差分（FFD）的因果卷积权重（按时间从旧到新排列）。"""
        weights: list[float] = [1.0]
        for k in range(1, cls._FFD_MAX_LEN):
            w_k = -weights[-1] * (order_d - k + 1.0) / k
            if abs(w_k) < cls._FFD_THRESH:
                break
            weights.append(w_k)
        weights.reverse()
        return tuple(weights)

    @classmethod
    def _apply_causal_ffd(cls, values: Sequence[float | None], order_d: float) -> list[float | None]:
        """对单条因果序列逐点应用固定窗口分数阶差分，窗口内含缺失时输出 None。"""
        weights = cls._ffd_weights(order_d)
        width = len(weights)
        n = len(values)
        out: list[float | None] = [None] * n
        for idx in range(width - 1, n):
            total = 0.0
            valid = True
            start = idx - width + 1
            for offset, w in enumerate(weights):
                val = values[start + offset]
                if val is None or not math.isfinite(val):
                    valid = False
                    break
                total += w * val
            if valid:
                out[idx] = cls._round_finite(total)
        return out

    @classmethod
    def _normalize_aux_series(
        cls,
        raw_series: Sequence[tuple[datetime, float]] | None,
    ) -> tuple[list[datetime], list[float]]:
        """将辅助序列按可用时间升序去重整理为并行时间戳与收盘价列表。"""
        if not raw_series:
            return [], []
        cleaned = sorted(
            ((cls._to_utc(ts), float(val)) for ts, val in raw_series if math.isfinite(val) and val > 0.0),
            key=operator.itemgetter(0),
        )
        return [item[0] for item in cleaned], [item[1] for item in cleaned]

    @classmethod
    def _pit_lookup(
        cls,
        decision_at: datetime,
        aux_ts: Sequence[datetime],
        aux_vals: Sequence[float],
        max_staleness_seconds: int,
    ) -> tuple[float | None, float | None]:
        """严格按 available_at <= decision_at 查找当前值与 5 期收益率；超时陈旧返回 None。"""
        if not aux_ts:
            return None, None
        pos = bisect_right(aux_ts, decision_at) - 1
        if pos < 0:
            return None, None
        age_sec = (decision_at - aux_ts[pos]).total_seconds()
        if age_sec < 0.0 or age_sec > max_staleness_seconds:
            return None, None
        curr_val = aux_vals[pos]
        ret5: float | None = None
        if pos >= 5 and aux_vals[pos - 5] > 0.0:
            ret5 = curr_val / aux_vals[pos - 5] - 1.0
        return curr_val, ret5

    @classmethod
    def build_series_factors(
        cls,
        *,
        timestamps: Sequence[datetime],
        available_at: Sequence[datetime | None],
        closes: Sequence[float],
        cross_market_series: Mapping[str, Sequence[tuple[datetime, float]]] | None = None,
        bars_per_day: int = 1,
        max_staleness_overrides: Mapping[str, int] | None = None,
    ) -> list[dict[str, float | None]]:
        """为目标 K 线序列逐根构建严格 PIT 的 8 维跨市场与分数阶差分波段因子。"""
        n = len(closes)
        if n == 0:
            return []
        if len(timestamps) != n or len(available_at) != n:
            raise ValueError("目标 K 线时间戳、可用时间与收盘价长度不一致")

        if not cross_market_series:
            return [dict.fromkeys(cls.FACTOR_NAMES) for _ in range(n)]

        staleness_map = dict(cls._DEFAULT_STALENESS_SECONDS)
        if max_staleness_overrides:
            staleness_map.update(max_staleness_overrides)

        norm: dict[str, tuple[list[datetime], list[float]]] = {
            code: cls._normalize_aux_series(cross_market_series.get(code)) for code in staleness_map
        }

        step_5d = max(1, 5 * max(1, bars_per_day))
        td_spot_basis_list: list[float | None] = [None] * n
        efp_pct_list: list[float | None] = [None] * n
        lead_gap5_list: list[float | None] = [None] * n
        sge_prem_list: list[float | None] = [None] * n
        sge_prem_chg5_list: list[float | None] = [None] * n
        shfe_sge_basis_list: list[float | None] = [None] * n
        us10y_level_list: list[float | None] = [None] * n
        dxy_level_list: list[float | None] = [None] * n

        for idx in range(n):
            decision_at = cls._to_utc(available_at[idx] or timestamps[idx])
            curr_close = float(closes[idx])
            if not math.isfinite(curr_close) or curr_close <= 0.0:
                continue

            xau_val, xau_r5 = cls._pit_lookup(decision_at, *norm["WG-XAUUSD"], staleness_map["WG-XAUUSD"])
            comex_val, _ = cls._pit_lookup(decision_at, *norm["COMEX-GC"], staleness_map["COMEX-GC"])
            shfe_val, _ = cls._pit_lookup(decision_at, *norm["SHFE-AU0"], staleness_map["SHFE-AU0"])
            td_val, _ = cls._pit_lookup(decision_at, *norm["SGE-Au(T+D)"], staleness_map["SGE-Au(T+D)"])
            fx_val, fx_r5 = cls._pit_lookup(decision_at, *norm["MACRO-USDCNY"], staleness_map["MACRO-USDCNY"])
            us10y_val, _ = cls._pit_lookup(decision_at, *norm["MACRO-US10Y"], staleness_map["MACRO-US10Y"])
            dxy_val, _ = cls._pit_lookup(decision_at, *norm["MACRO-DXY"], staleness_map["MACRO-DXY"])

            if td_val is not None:
                td_spot_basis_list[idx] = cls._round_finite(td_val / curr_close - 1.0)
            if comex_val is not None and xau_val is not None and xau_val > 0.0:
                efp_pct_list[idx] = cls._round_finite(comex_val / xau_val - 1.0)
            if shfe_val is not None:
                shfe_sge_basis_list[idx] = shfe_val / curr_close - 1.0
            if xau_val is not None and fx_val is not None:
                imp_cny = xau_val * fx_val / cls._GRAMS_PER_TROY_OUNCE
                if imp_cny > 0.0:
                    sge_prem_list[idx] = curr_close / imp_cny - 1.0
            if idx >= step_5d:
                prev_close = float(closes[idx - step_5d])
                if prev_close > 0.0 and xau_r5 is not None and fx_r5 is not None:
                    dom_r5 = curr_close / prev_close - 1.0
                    intl_cny_r5 = (1.0 + xau_r5) * (1.0 + fx_r5) - 1.0
                    lead_gap5_list[idx] = cls._round_finite(intl_cny_r5 - dom_r5)
                prev_prem = sge_prem_list[idx - step_5d]
                curr_prem = sge_prem_list[idx]
                if prev_prem is not None and curr_prem is not None:
                    sge_prem_chg5_list[idx] = cls._round_finite(curr_prem - prev_prem)

            us10y_level_list[idx] = us10y_val
            dxy_level_list[idx] = dxy_val

        shfe_sge_fd = cls._apply_causal_ffd(shfe_sge_basis_list, cls._FFD_D_SHFE_SGE)
        sge_prem_fd = cls._apply_causal_ffd(sge_prem_list, cls._FFD_D_SGE_PREM)
        us10y_fd = cls._apply_causal_ffd(us10y_level_list, cls._FFD_D_US10Y)
        dxy_fd = cls._apply_causal_ffd(dxy_level_list, cls._FFD_D_DXY)

        rows: list[dict[str, float | None]] = []
        for idx in range(n):
            rows.append(
                {
                    "td_spot_basis": td_spot_basis_list[idx],
                    "efp_pct": efp_pct_list[idx],
                    "lead_xau_cny_gap5": lead_gap5_list[idx],
                    "sge_prem_chg5": sge_prem_chg5_list[idx],
                    "shfe_sge_fd": shfe_sge_fd[idx],
                    "sge_prem_fd": sge_prem_fd[idx],
                    "us10y_fd": us10y_fd[idx],
                    "dxy_fd": dxy_fd[idx],
                }
            )
        return rows
