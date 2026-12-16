"""黄金联合预测模型 Stage 1：统一 PIT 快照、覆盖矩阵与物理独立标签构建器。"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import shutil
import tempfile
import uuid
from bisect import bisect_left, insort
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo

from src.commons.logging import LogManager
from src.contracts.domains.gold_unified import (
    GOLD_UNIFIED_FREQS,
    GOLD_UNIFIED_HORIZONS,
    GOLD_UNIFIED_TARGET_INSTRUMENTS,
    DataCoverageMatrix,
    IndependentLabelRecord,
    SeriesCoverageItem,
    UnifiedFeatureSnapshot,
    UnifiedSnapshotManifest,
)
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
from src.services.market.cost_calculator import CostCalculator

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class GoldUnifiedSnapshotBuilder:
    """构建严格时点一致（PIT）的多市场多周期黄金特征快照与物理独立标签。"""

    _INTERVAL_DELTAS: ClassVar[dict[str, timedelta]] = {
        "m1": timedelta(minutes=1),
        "m5": timedelta(minutes=5),
        "m15": timedelta(minutes=15),
        "m30": timedelta(minutes=30),
        "m60": timedelta(hours=1),
        "day": timedelta(days=1),
        "week": timedelta(days=7),
    }
    _HORIZON_DELTAS: ClassVar[dict[HoldingPeriod, timedelta]] = {
        HoldingPeriod.H1: timedelta(hours=1),
        HoldingPeriod.H4: timedelta(hours=4),
        HoldingPeriod.D1: timedelta(days=1),
        HoldingPeriod.D3: timedelta(days=3),
        HoldingPeriod.W1: timedelta(days=7),
        HoldingPeriod.W2: timedelta(days=14),
        HoldingPeriod.M1: timedelta(days=30),
    }
    _DEFAULT_SOURCE_PRIORITY: ClassVar[tuple[str, ...]] = (
        "dukascopy_bid",
        "dukascopy_ask",
        "histdata_bid",
        "jd_public_kline",
        "sge_daily",
        "jd_sim_kline",
        "macro_daily",
    )
    _DEFAULT_STRIDES: ClassVar[dict[str, int]] = {
        "m1": 30,
        "m5": 6,
        "m15": 2,
        "m30": 1,
        "m60": 1,
        "day": 1,
        "week": 1,
    }
    _GRAMS_PER_TROY_OUNCE: ClassVar[float] = 31.1034768
    _LONDON_TZ: ClassVar[ZoneInfo] = ZoneInfo("Europe/London")
    _SHANGHAI_TZ: ClassVar[ZoneInfo] = ZoneInfo("Asia/Shanghai")
    _CNY_GOLD_INSTRUMENTS: ClassVar[frozenset[str]] = frozenset({"CZBANK_GOLD", "SGE_AU9999", "GOLD_ACCUMULATION"})

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @classmethod
    def _compute_fixing_features(cls, decision_at: datetime) -> dict[str, float]:
        """计算距离 LBMA（伦敦 10:30/15:00）与 SHAU（上海 10:15/14:15）定盘价窗口的因果微结构特征。"""
        utc_dt = cls._to_utc(decision_at)
        ldn = utc_dt.astimezone(cls._LONDON_TZ)
        sha = utc_dt.astimezone(cls._SHANGHAI_TZ)
        ldn_min = ldn.hour * 60 + ldn.minute + ldn.second / 60.0
        sha_min = sha.hour * 60 + sha.minute + sha.second / 60.0

        def _circ_dist(now_m: float, target_m: float) -> float:
            diff = abs(now_m - target_m)
            return round(min(diff, 1440.0 - diff), 3)

        lbma_am = _circ_dist(ldn_min, 10 * 60 + 30)
        lbma_pm = _circ_dist(ldn_min, 15 * 60)
        shau_am = _circ_dist(sha_min, 10 * 60 + 15)
        shau_pm = _circ_dist(sha_min, 14 * 60 + 15)
        in_win = 1.0 if min(lbma_am, lbma_pm, shau_am, shau_pm) <= 15.0 else 0.0
        return {
            "fixing_lbma_am_dist_min": lbma_am,
            "fixing_lbma_pm_dist_min": lbma_pm,
            "fixing_shau_am_dist_min": shau_am,
            "fixing_shau_pm_dist_min": shau_pm,
            "fixing_in_window": in_win,
        }

    @staticmethod
    def _rolling_zscore(series: Sequence[float], window: int = 20) -> float | None:
        """计算序列尾值相对最近 window 期的因果 Z 分数。"""
        if len(series) < 3:
            return None
        tail = series[-window:]
        mean_v = sum(tail) / len(tail)
        var_v = sum((v - mean_v) ** 2 for v in tail) / max(1, len(tail) - 1)
        std_v = math.sqrt(var_v)
        if std_v <= 1e-12:
            return 0.0
        return round((tail[-1] - mean_v) / std_v, 6)

    @staticmethod
    def _resolve_aux_closes(
        aux_visible_by_time: dict[str, dict[datetime, KLineBar]],
        aux_visible_times: dict[str, list[datetime]],
        candidates: Sequence[str],
        *,
        limit: int = 25,
    ) -> list[float]:
        """按候选别名查找首个已有可见历史柱的辅助序列，返回最近 limit 根收盘价。"""
        lower_map = {k.lower(): k for k in aux_visible_times}
        for alias in candidates:
            key = lower_map.get(alias.lower())
            if key is None:
                continue
            times = aux_visible_times[key]
            if not times:
                continue
            vis_map = aux_visible_by_time[key]
            return [float(vis_map[ts].close_price) for ts in times[-limit:]]
        return []

    @classmethod
    def _sha256_bytes(cls, payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def _source_rank(cls, source: str, priority: Sequence[str]) -> int:
        try:
            return priority.index(source)
        except ValueError:
            return len(priority)

    @classmethod
    def _prefer_source_bar(
        cls,
        candidate: KLineBar,
        existing: KLineBar | None,
        order: Sequence[str],
    ) -> KLineBar:
        if existing is None:
            return candidate
        new_rank = cls._source_rank(candidate.source, order)
        old_rank = cls._source_rank(existing.source, order)
        if new_rank < old_rank or (
            new_rank == old_rank and cls._to_utc(candidate.collected_at) > cls._to_utc(existing.collected_at)
        ):
            return candidate
        return existing

    @classmethod
    def _select_first_visible_per_bar_time(
        cls,
        bars: Sequence[KLineBar],
        *,
        order: Sequence[str],
    ) -> list[tuple[datetime, datetime, KLineBar]]:
        """按 bar_time 选取各柱首次可见版本，同一可用时刻按来源优先级决胜。"""
        chosen: dict[datetime, tuple[datetime, int, datetime, KLineBar]] = {}
        for bar in bars:
            ts = cls._to_utc(bar.bar_time)
            avail = cls.effective_available_at(bar)[0]
            rank = cls._source_rank(bar.source, order)
            collected = cls._to_utc(bar.collected_at)
            prev = chosen.get(ts)
            if prev is None:
                chosen[ts] = (avail, rank, collected, bar)
                continue
            prev_avail, prev_rank, prev_collected, _ = prev
            if (
                avail < prev_avail
                or (avail == prev_avail and rank < prev_rank)
                or (avail == prev_avail and rank == prev_rank and collected > prev_collected)
            ):
                chosen[ts] = (avail, rank, collected, bar)
        return [(ts, chosen[ts][0], chosen[ts][3]) for ts in sorted(chosen)]

    @classmethod
    def compute_bar_end_at(cls, bar: KLineBar) -> datetime:
        """按 K 线周期计算聚合柱完成时刻（UTC），防止未收盘柱泄漏。"""
        start = cls._to_utc(bar.bar_time)
        delta = cls._INTERVAL_DELTAS.get(bar.interval, timedelta(days=1))
        return start + delta

    @classmethod
    def effective_available_at(cls, bar: KLineBar) -> tuple[datetime, bool]:
        """返回单根 K 线的严格 PIT 首次可用时刻及是否经由柱结束时刻重建。"""
        bar_end = cls.compute_bar_end_at(bar)
        if bar.available_at is None:
            return bar_end, True
        avail = cls._to_utc(bar.available_at)
        return max(bar_end, avail), False

    @classmethod
    def filter_pit_visible(cls, bars: Sequence[KLineBar], decision_at: datetime) -> list[KLineBar]:
        """严格过滤仅在 decision_at 之前已收盘且首次可用的 K 线，拦截未来柱、未收盘柱与事后修订。"""
        cutoff = cls._to_utc(decision_at)
        visible: list[KLineBar] = []
        for bar in bars:
            eff_avail, _ = cls.effective_available_at(bar)
            if eff_avail <= cutoff:
                visible.append(bar)
        visible.sort(key=lambda item: (cls._to_utc(item.bar_time), cls.effective_available_at(item)[0]))
        return visible

    @classmethod
    def dedupe_by_source_priority(
        cls,
        bars: Sequence[KLineBar],
        *,
        priority: Sequence[str] | None = None,
    ) -> tuple[list[KLineBar], dict[datetime, str]]:
        """同一行情时刻多来源按明确优先级去重，并记录每个时点选中的来源。"""
        order = tuple(priority) if priority is not None else cls._DEFAULT_SOURCE_PRIORITY
        chosen: dict[datetime, KLineBar] = {}
        for bar in bars:
            ts = cls._to_utc(bar.bar_time)
            existing = chosen.get(ts)
            if existing is None:
                chosen[ts] = bar
                continue
            new_rank = cls._source_rank(bar.source, order)
            old_rank = cls._source_rank(existing.source, order)
            if new_rank < old_rank or (
                new_rank == old_rank and cls._to_utc(bar.collected_at) > cls._to_utc(existing.collected_at)
            ):
                chosen[ts] = bar
        sorted_times = sorted(chosen)
        deduped = [chosen[ts] for ts in sorted_times]
        selected_sources = {ts: chosen[ts].source for ts in sorted_times}
        return deduped, selected_sources

    @classmethod
    def compute_sampling_plan(
        cls,
        items: Sequence[SeriesCoverageItem],
        *,
        temperature: float = 0.35,
        max_freq_share: float = 0.40,
    ) -> list[SeriesCoverageItem]:
        """按 (instrument_id, interval) 温度缩放分配采样权重并施加高频上限与步长去重叠。"""
        if not 0.0 < temperature <= 1.0:
            raise ValueError("采样温度系数必须在 (0, 1] 范围内")
        if not 0.0 < max_freq_share <= 1.0:
            raise ValueError("单周期采样上限必须在 (0, 1] 范围内")

        updated: list[SeriesCoverageItem] = []
        raw_weights: dict[int, float] = {}
        for idx, item in enumerate(items):
            stride = cls._DEFAULT_STRIDES.get(item.interval, 1)
            eff_n = max(1, item.clean_count // stride) if item.included and item.clean_count > 0 else 0
            if item.included and eff_n > 0:
                raw_weights[idx] = float(eff_n) ** temperature
            updated.append(item.model_copy(update={"stride": stride, "sampling_weight": 0.0}))

        total_w = sum(raw_weights.values())
        if total_w <= 0.0:
            return updated

        norm_w = {idx: w / total_w for idx, w in raw_weights.items()}
        # 按周期汇总并压平超出单周期上限的权重，防止高频样本淹没低频梯度
        for _ in range(4):
            freq_totals: dict[str, float] = {}
            for idx, w in norm_w.items():
                freq = updated[idx].interval
                freq_totals[freq] = freq_totals.get(freq, 0.0) + w
            capped_freqs = {f for f, tot in freq_totals.items() if tot > max_freq_share + 1e-9}
            if not capped_freqs:
                break
            excess = 0.0
            for idx in list(norm_w):
                freq = updated[idx].interval
                if freq in capped_freqs:
                    scale = max_freq_share / freq_totals[freq]
                    new_val = norm_w[idx] * scale
                    excess += norm_w[idx] - new_val
                    norm_w[idx] = new_val
            uncapped_total = sum(w for idx, w in norm_w.items() if updated[idx].interval not in capped_freqs)
            if uncapped_total <= 0.0:
                break
            for idx in list(norm_w):
                if updated[idx].interval not in capped_freqs:
                    norm_w[idx] += excess * (norm_w[idx] / uncapped_total)

        final_total = sum(norm_w.values()) or 1.0
        for idx, w in norm_w.items():
            updated[idx] = updated[idx].model_copy(update={"sampling_weight": round(w / final_total, 6)})
        return updated

    @classmethod
    def build_coverage_matrix(
        cls,
        series_by_key: dict[tuple[str, str, str, str], Sequence[KLineBar]],
        *,
        as_of_cutoff: datetime,
        snapshot_id: str | None = None,
        executable_coverage_by_instrument: dict[str, float] | None = None,
        min_clean_bars: int = 30,
    ) -> DataCoverageMatrix:
        """盘点所有已接入黄金数据源并生成包含采样权重、步长与数据缺口的覆盖矩阵。"""
        cutoff = cls._to_utc(as_of_cutoff)
        snap_id = snapshot_id or f"gold_snap_{datetime.now(UTC):%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
        exec_cov = executable_coverage_by_instrument or {}

        items: list[SeriesCoverageItem] = []
        covered_targets: set[str] = set()
        for (instrument_id, product_code, interval, source), bars in sorted(series_by_key.items()):
            raw_count = len(bars)
            visible = cls.filter_pit_visible(bars, cutoff)
            reconstructed = sum(1 for bar in visible if cls.effective_available_at(bar)[1])
            clean_count = len(visible)
            start_at = cls._to_utc(visible[0].bar_time) if visible else None
            end_at = cls._to_utc(visible[-1].bar_time) if visible else None
            missing_rate = round(1.0 - (clean_count / raw_count), 6) if raw_count > 0 else 1.0
            included = clean_count >= min_clean_bars and interval in GOLD_UNIFIED_FREQS
            if not included:
                reason = (
                    f"有效柱数不足（{clean_count} < {min_clean_bars}）"
                    if clean_count < min_clean_bars
                    else "非首期五周期范围"
                )
            else:
                reason = "满足首期五周期与最小长度要求"
                covered_targets.add(instrument_id)
            items.append(
                SeriesCoverageItem(
                    instrument_id=instrument_id,
                    product_code=product_code,
                    interval=interval,
                    source=source,
                    raw_count=raw_count,
                    clean_count=clean_count,
                    start_at=start_at,
                    end_at=end_at,
                    missing_rate=missing_rate,
                    available_at_reconstructed_count=reconstructed,
                    executable_label_coverage=float(exec_cov.get(instrument_id, 0.0)),
                    included=included,
                    reason=reason,
                )
            )

        planned_items = cls.compute_sampling_plan(items)
        gaps: list[str] = []
        for target in GOLD_UNIFIED_TARGET_INSTRUMENTS:
            if target not in covered_targets:
                gaps.append(f"目标标的 {target} 缺少满足最小长度要求的历史 K 线，暂列为采集补库缺口")
            elif exec_cov.get(target, 0.0) <= 0.0 and target == "CZBANK_GOLD":
                gaps.append(f"目标标的 {target} 缺少真实双边可执行报价历史")

        return DataCoverageMatrix(
            snapshot_id=snap_id,
            created_at=datetime.now(UTC),
            as_of_cutoff=cutoff,
            items=planned_items,
            gaps=gaps,
        )

    @classmethod
    def build_pit_features_and_labels(
        cls,
        *,
        instrument_id: str,
        target_bars: Sequence[KLineBar],
        auxiliary_series: dict[str, Sequence[KLineBar]] | None = None,
        ask_bars: Sequence[KLineBar] | None = None,
        horizons: Sequence[HoldingPeriod] = GOLD_UNIFIED_HORIZONS,
        feature_version: str = "gold_feat_v1",
        label_version: str = "gold_label_v1",
        fee_rule: FeeRule | None = None,
        is_synthetic_bilateral: bool = False,
        min_warmup: int = 20,
        as_of_cutoff: datetime | None = None,
    ) -> tuple[list[UnifiedFeatureSnapshot], list[IndependentLabelRecord]]:
        """构造物理分离的 PIT 特征快照与多期限独立标签（含参考收益、可执行净收益与下行风险）。"""
        order = cls._DEFAULT_SOURCE_PRIORITY
        cutoff_utc = cls._to_utc(as_of_cutoff) if as_of_cutoff is not None else None

        all_target_entries: list[tuple[datetime, datetime, KLineBar]] = []
        for bar in target_bars:
            avail = cls.effective_available_at(bar)[0]
            all_target_entries.append((avail, cls._to_utc(bar.bar_time), bar))
        if not all_target_entries:
            return [], []

        # 特征计算固定读取最近 21 根可见柱（含 20 期回看收益），最低历史长度不得低于 21
        required_history = max(min_warmup + 1, 21)

        # 标签退出与路径计算先基于完整行情版本构造（避免截止过滤提前剔除延迟路径柱或退出柱），
        # 再在完整路径最晚可用时刻确定后按 as_of_cutoff 过滤
        first_visible_target = cls._select_first_visible_per_bar_time(
            [item[2] for item in all_target_entries],
            order=order,
        )
        if len(first_visible_target) < required_history:
            return [], []

        label_bar_times = [item[0] for item in first_visible_target]
        label_bar_ends = [cls.compute_bar_end_at(item[2]) for item in first_visible_target]
        label_bar_avails = [item[1] for item in first_visible_target]
        label_bars = [item[2] for item in first_visible_target]
        ends_monotonic = all(label_bar_ends[idx] <= label_bar_ends[idx + 1] for idx in range(len(label_bar_ends) - 1))
        decision_times = sorted(
            {item[1] for item in first_visible_target if cutoff_utc is None or item[1] <= cutoff_utc}
        )
        if not decision_times:
            return [], []

        # 特征回看流按有效可用时间过滤（<= cutoff）并升序扫描，确保先筛选可见版本再按来源优先级去重
        target_entries = [item for item in all_target_entries if cutoff_utc is None or item[0] <= cutoff_utc]
        target_entries.sort(key=operator.itemgetter(0, 1))
        target_ptr = 0
        visible_target_by_time: dict[datetime, KLineBar] = {}
        visible_target_times: list[datetime] = []

        cost_calc = CostCalculator(fee_rule or FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.0))
        ask_candidates_by_time: dict[datetime, list[tuple[datetime, KLineBar]]] = {}
        if ask_bars:
            for bar in ask_bars:
                avail = cls.effective_available_at(bar)[0]
                if cutoff_utc is not None and avail > cutoff_utc:
                    continue
                ask_candidates_by_time.setdefault(cls._to_utc(bar.bar_time), []).append((avail, bar))

        aux_streams: dict[str, list[tuple[datetime, datetime, KLineBar]]] = {}
        aux_ptrs: dict[str, int] = {}
        aux_visible_by_time: dict[str, dict[datetime, KLineBar]] = {}
        aux_visible_times: dict[str, list[datetime]] = {}
        for aux_name, raw_aux_bars in (auxiliary_series or {}).items():
            stream: list[tuple[datetime, datetime, KLineBar]] = []
            for bar in raw_aux_bars:
                avail = cls.effective_available_at(bar)[0]
                if cutoff_utc is not None and avail > cutoff_utc:
                    continue
                stream.append((avail, cls._to_utc(bar.bar_time), bar))
            stream.sort(key=operator.itemgetter(0, 1))
            aux_streams[aux_name] = stream
            aux_ptrs[aux_name] = 0
            aux_visible_by_time[aux_name] = {}
            aux_visible_times[aux_name] = []

        features_out: list[UnifiedFeatureSnapshot] = []
        labels_out: list[IndependentLabelRecord] = []

        for decision_at in decision_times:
            while target_ptr < len(target_entries) and target_entries[target_ptr][0] <= decision_at:
                _, bar_ts, cand = target_entries[target_ptr]
                target_ptr += 1
                existing = visible_target_by_time.get(bar_ts)
                if existing is None:
                    insort(visible_target_times, bar_ts)
                    visible_target_by_time[bar_ts] = cand
                else:
                    visible_target_by_time[bar_ts] = cls._prefer_source_bar(cand, existing, order)

            if len(visible_target_times) < required_history:
                continue

            tail_times = visible_target_times[-21:]
            win_tail = [visible_target_by_time[ts] for ts in tail_times]
            bar = win_tail[-1]
            entry_bar_time = tail_times[-1]

            close_now = float(bar.close_price)
            prev_1 = float(win_tail[-2].close_price)
            prev_5 = float(win_tail[-6].close_price)
            prev_20 = float(win_tail[-21].close_price)

            ret_1 = (close_now / prev_1 - 1.0) if prev_1 > 0.0 else 0.0
            ret_5 = (close_now / prev_5 - 1.0) if prev_5 > 0.0 else 0.0
            ret_20 = (close_now / prev_20 - 1.0) if prev_20 > 0.0 else 0.0
            window_rets = [
                float(win_tail[pos].close_price) / float(win_tail[pos - 1].close_price) - 1.0
                for pos in range(1, len(win_tail))
                if float(win_tail[pos - 1].close_price) > 0.0
            ]
            mean_r = sum(window_rets) / len(window_rets) if window_rets else 0.0
            vol_20 = (
                math.sqrt(sum((r - mean_r) ** 2 for r in window_rets) / max(1, len(window_rets) - 1))
                if len(window_rets) >= 2
                else 0.0
            )
            rets_5 = window_rets[-5:]
            mean_r5 = sum(rets_5) / len(rets_5) if rets_5 else 0.0
            vol_5 = (
                math.sqrt(sum((r - mean_r5) ** 2 for r in rets_5) / max(1, len(rets_5) - 1))
                if len(rets_5) >= 2
                else 0.0
            )
            vol_ratio_5_20 = (vol_5 / vol_20) if vol_20 > 1e-12 else 1.0
            bar_range = (float(bar.high_price) - float(bar.low_price)) / max(close_now, 1e-8)

            feat_map: dict[str, float | None] = {
                "target_ret_1": round(ret_1, 6),
                "target_ret_5": round(ret_5, 6),
                "target_ret_20": round(ret_20, 6),
                "target_vol_5": round(vol_5, 6),
                "target_vol_20": round(vol_20, 6),
                "target_vol_ratio_5_20": round(vol_ratio_5_20, 6),
                "target_bar_range": round(bar_range, 6),
                **cls._compute_fixing_features(decision_at),
            }
            ages: dict[str, float | None] = {"target": 0.0}
            missing: dict[str, bool] = {"target": False}
            selected: dict[str, str] = {"target": bar.source}

            # 若存在双边 ask，仅使用在 decision_at 时刻已发布的 ask 柱，特征与标签共用同一双边有效性判断
            raw_ask_candidates = ask_candidates_by_time.get(entry_bar_time, [])
            visible_asks = [cand for avail, cand in raw_ask_candidates if avail <= decision_at]
            ask_now: KLineBar | None = None
            if visible_asks:
                deduped_visible_asks, _ = cls.dedupe_by_source_priority(visible_asks)
                ask_now = deduped_visible_asks[0]
            has_valid_bilateral_ask = (
                ask_now is not None and float(ask_now.close_price) > 0.0 and float(ask_now.close_price) >= close_now
            )
            if has_valid_bilateral_ask and ask_now is not None:
                spread_pct = (float(ask_now.close_price) - close_now) / max(close_now, 1e-8)
                feat_map["spread_pct"] = round(spread_pct, 6)
                missing["bilateral_ask"] = False
            else:
                feat_map["spread_pct"] = None
                missing["bilateral_ask"] = True

            # 跨市场辅助序列先筛选可见版本并按来源优先级去重，再按行情时间取最近两根计算收益
            for aux_name, stream in aux_streams.items():
                ptr = aux_ptrs[aux_name]
                vis_map = aux_visible_by_time[aux_name]
                vis_times = aux_visible_times[aux_name]
                while ptr < len(stream) and stream[ptr][0] <= decision_at:
                    _, aux_ts, aux_cand = stream[ptr]
                    ptr += 1
                    existing_aux = vis_map.get(aux_ts)
                    if existing_aux is None:
                        insort(vis_times, aux_ts)
                        vis_map[aux_ts] = aux_cand
                    else:
                        vis_map[aux_ts] = cls._prefer_source_bar(aux_cand, existing_aux, order)
                aux_ptrs[aux_name] = ptr
                if not vis_times:
                    feat_map[f"aux_{aux_name}_ret_1"] = None
                    ages[aux_name] = None
                    missing[aux_name] = True
                    continue
                latest_aux = vis_map[vis_times[-1]]
                latest_aux_avail = cls.effective_available_at(latest_aux)[0]
                aux_age = round(max(0.0, (decision_at - latest_aux_avail).total_seconds()), 3)
                if len(vis_times) >= 2:
                    prev_aux = vis_map[vis_times[-2]]
                    aux_ret = (
                        (float(latest_aux.close_price) / float(prev_aux.close_price) - 1.0)
                        if float(prev_aux.close_price) > 0.0
                        else 0.0
                    )
                else:
                    aux_ret = 0.0
                feat_map[f"aux_{aux_name}_ret_1"] = round(aux_ret, 6)
                ages[aux_name] = aux_age
                missing[aux_name] = False
                selected[aux_name] = latest_aux.source

            # 全球黄金结构化跨市场特征（严格仅基于当前 PIT 可见辅助序列构建）
            xau_closes = cls._resolve_aux_closes(
                aux_visible_by_time, aux_visible_times, ("xauusd", "wg-xauusd", "intl_gold")
            )
            gc_closes = cls._resolve_aux_closes(aux_visible_by_time, aux_visible_times, ("comex_gc", "comex-gc"))
            xag_closes = cls._resolve_aux_closes(aux_visible_by_time, aux_visible_times, ("xagusd", "wg-xagusd"))
            fx_closes = cls._resolve_aux_closes(aux_visible_by_time, aux_visible_times, ("usdcny", "macro-usdcny"))
            real_y_closes = cls._resolve_aux_closes(
                aux_visible_by_time, aux_visible_times, ("us10y_real", "macro-us10y-real", "dfii10")
            )
            nom_y_closes = cls._resolve_aux_closes(aux_visible_by_time, aux_visible_times, ("us10y", "macro-us10y"))
            be_closes = cls._resolve_aux_closes(
                aux_visible_by_time, aux_visible_times, ("breakeven_10y", "macro-t10yie", "t10yie")
            )

            if xau_closes and gc_closes:
                pair_len = min(len(xau_closes), len(gc_closes))
                efp_hist = [
                    (gc_closes[-pair_len + k] / xau_closes[-pair_len + k] - 1.0)
                    for k in range(pair_len)
                    if xau_closes[-pair_len + k] > 0.0
                ]
                if efp_hist:
                    feat_map["efp_pct"] = round(efp_hist[-1], 6)
                    feat_map["efp_zscore_20"] = cls._rolling_zscore(efp_hist, 20)
            if xau_closes and xag_closes:
                pair_len = min(len(xau_closes), len(xag_closes))
                gsr_hist = [
                    (xau_closes[-pair_len + k] / xag_closes[-pair_len + k])
                    for k in range(pair_len)
                    if xag_closes[-pair_len + k] > 0.0
                ]
                if gsr_hist:
                    feat_map["gsr_level"] = round(gsr_hist[-1], 4)
                    if len(gsr_hist) >= 6 and gsr_hist[-6] > 0.0:
                        feat_map["gsr_ret_5"] = round(gsr_hist[-1] / gsr_hist[-6] - 1.0, 6)
                    feat_map["gsr_zscore_20"] = cls._rolling_zscore(gsr_hist, 20)
            if instrument_id in cls._CNY_GOLD_INSTRUMENTS and xau_closes and fx_closes:
                pair_len = min(len(win_tail), len(xau_closes), len(fx_closes))
                prem_hist: list[float] = []
                for k in range(pair_len):
                    imp_cny = xau_closes[-pair_len + k] * fx_closes[-pair_len + k] / cls._GRAMS_PER_TROY_OUNCE
                    cny_px = float(win_tail[-pair_len + k].close_price)
                    if imp_cny > 0.0:
                        prem_hist.append(cny_px / imp_cny - 1.0)
                if prem_hist:
                    feat_map["sge_premium_pct"] = round(prem_hist[-1], 6)
                    feat_map["sge_premium_zscore_20"] = cls._rolling_zscore(prem_hist, 20)
            if real_y_closes:
                feat_map["real_yield_10y"] = round(real_y_closes[-1], 6)
                if len(real_y_closes) >= 6:
                    feat_map["real_yield_diff_5"] = round(real_y_closes[-1] - real_y_closes[-6], 6)
                if be_closes:
                    feat_map["breakeven_10y"] = round(be_closes[-1], 6)
                elif nom_y_closes:
                    feat_map["breakeven_10y"] = round(nom_y_closes[-1] - real_y_closes[-1], 6)

            snap_key = f"{instrument_id}|{decision_at.isoformat()}|{feature_version}"
            features_out.append(
                UnifiedFeatureSnapshot(
                    snapshot_key=snap_key,
                    instrument_id=instrument_id,
                    decision_at=decision_at,
                    feature_version=feature_version,
                    available_at=decision_at,
                    selected_sources=selected,
                    features=feat_map,
                    data_ages_seconds=ages,
                    missing_mask=missing,
                    quality_flag="NORMAL",
                )
            )

            # 物理独立构造各持有期标签：按决策时刻与持有期计算最早退出收盘时刻，
            # 按行情顺序选择首根收盘时间达到该下界的退出柱，成熟时间取整条路径最晚可用时刻后再按任务截止过滤
            entry_pos = bisect_left(label_bar_times, entry_bar_time)
            if entry_pos >= len(label_bar_times) or label_bar_times[entry_pos] != entry_bar_time:
                continue
            for horizon in horizons:
                earliest_exit_end = decision_at + cls._HORIZON_DELTAS[horizon]
                if ends_monotonic:
                    exit_pos = bisect_left(label_bar_ends, earliest_exit_end, lo=entry_pos + 1)
                else:
                    exit_pos = next(
                        (
                            pos
                            for pos in range(entry_pos + 1, len(label_bars))
                            if label_bar_ends[pos] >= earliest_exit_end
                        ),
                        len(label_bars),
                    )
                if exit_pos <= entry_pos or exit_pos >= len(label_bars):
                    continue
                path_indices = range(entry_pos + 1, exit_pos + 1)
                label_mature_at = max(label_bar_avails[p] for p in path_indices)
                if label_mature_at <= decision_at:
                    continue
                if cutoff_utc is not None and label_mature_at > cutoff_utc:
                    continue

                exit_bar = label_bars[exit_pos]
                path_lows = [float(label_bars[p].low_price) for p in path_indices]
                min_low = min(path_lows) if path_lows else float(exit_bar.close_price)

                if has_valid_bilateral_ask and ask_now is not None:
                    entry_ask = float(ask_now.close_price)
                    exit_bid = float(exit_bar.close_price)
                    net_ret = cost_calc.net_return(entry_ask=entry_ask, exit_bid=exit_bid)
                    downside = (min_low - entry_ask) / entry_ask
                    labels_out.append(
                        IndependentLabelRecord(
                            instrument_id=instrument_id,
                            decision_at=decision_at,
                            horizon=horizon,
                            label_version=label_version,
                            label_kind="executable_net_return",
                            is_synthetic=is_synthetic_bilateral,
                            net_return=round(net_ret, 6),
                            downside_risk=round(downside, 6),
                            entry_price_kind="ask",
                            exit_price_kind="bid",
                            label_mature_at=label_mature_at,
                            valid=True,
                        )
                    )
                else:
                    ref_ret = (float(exit_bar.close_price) - close_now) / close_now
                    downside = (min_low - close_now) / close_now
                    labels_out.append(
                        IndependentLabelRecord(
                            instrument_id=instrument_id,
                            decision_at=decision_at,
                            horizon=horizon,
                            label_version=label_version,
                            label_kind="reference_return",
                            is_synthetic=False,
                            net_return=round(ref_ret, 6),
                            downside_risk=round(downside, 6),
                            entry_price_kind="close",
                            exit_price_kind="close",
                            label_mature_at=label_mature_at,
                            valid=True,
                        )
                    )

        return features_out, labels_out

    @classmethod
    def save_snapshot_atomic(
        cls,
        output_dir: Path,
        *,
        coverage: DataCoverageMatrix,
        features: Sequence[UnifiedFeatureSnapshot],
        labels: Sequence[IndependentLabelRecord],
        feature_version: str = "gold_feat_v1",
        label_version: str = "gold_label_v1",
        target_instruments: Sequence[str] = GOLD_UNIFIED_TARGET_INSTRUMENTS,
        freqs: Sequence[str] = GOLD_UNIFIED_FREQS,
        horizons: Sequence[HoldingPeriod] = GOLD_UNIFIED_HORIZONS,
    ) -> UnifiedSnapshotManifest:
        """原子落盘冻结 PIT 快照（临时目录写入 → 校验回读 → 原子重命名），物理分离特征与标签文件。"""
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}_tmp_", dir=output_dir.parent))
        try:
            feat_bytes = "\n".join(item.model_dump_json() for item in features).encode("utf-8")
            label_bytes = "\n".join(item.model_dump_json() for item in labels).encode("utf-8")
            (tmp_dir / "features.jsonl").write_bytes(feat_bytes)
            (tmp_dir / "labels.jsonl").write_bytes(label_bytes)

            combined_hash = cls._sha256_bytes(feat_bytes + b"\n---\n" + label_bytes)
            manifest = UnifiedSnapshotManifest(
                snapshot_id=coverage.snapshot_id,
                feature_version=feature_version,
                label_version=label_version,
                created_at=datetime.now(UTC),
                cutoff_at=coverage.as_of_cutoff,
                target_instruments=list(target_instruments),
                freqs=list(freqs),
                horizons=list(horizons),
                coverage=coverage,
                feature_count=len(features),
                label_count=len(labels),
                checksum_sha256=combined_hash,
            )
            manifest_path = tmp_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # 回读校验
            verified = UnifiedSnapshotManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if verified.checksum_sha256 != combined_hash:
                raise ValueError("冻结快照回读校验失败：SHA256 不一致")

            if output_dir.exists():
                shutil.rmtree(output_dir)
            tmp_dir.rename(output_dir)
            return verified
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
