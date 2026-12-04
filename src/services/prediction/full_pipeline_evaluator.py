"""全流程融合实验的固定快照校验、单折严格训练与扣费回放评估器。"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import HMMRegimeState, ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod, PositionState
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    FullPipelineExperimentRequest,
    FullPipelineSnapshotEvidence,
)
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.decision.cost_calculator import CostCalculator
from src.services.decision.position_state_machine import PositionStateMachine
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.prediction.multi_window import MultiWindowFusion
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)


@dataclass(frozen=True)
class FoldPredictionCacheEntry:
    """同快照、同折、同训练参数下的缓存预测产物，供下游信号与风控候选复用。"""

    base_feats: list[dict[str, float | None]]
    hmm_test_states: list[HMMRegimeState] | None
    predictions_by_offset: list[dict[HoldingPeriod, ModelPrediction]]
    degradation_ok: bool
    factor_coverage: dict[str, float]


@dataclass(frozen=True)
class StrictSnapshotBundle:
    """经过可用时间校验的固定行情快照及其可追溯证据。"""

    bars: list[KLineBar]
    fee_rule: FeeRule
    evidence: FullPipelineSnapshotEvidence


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

    DEFAULT_INITIAL_CASH_CNY: ClassVar[float] = 100000.0
    REFERENCE_POSITION_PCT: ClassVar[float] = 0.50
    DAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.D1, HoldingPeriod.W1),
        (HoldingPeriod.D1,),
        (HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1),
    )
    INTRADAY_HORIZON_CANDIDATES: ClassVar[tuple[tuple[HoldingPeriod, ...], ...]] = (
        (HoldingPeriod.H4, HoldingPeriod.D1),
        (HoldingPeriod.H4,),
        (HoldingPeriod.H1, HoldingPeriod.H4, HoldingPeriod.D1),
    )

    def __init__(
        self,
        *,
        market_bars: MarketBarRepository,
        products: ProductRepository,
    ) -> None:
        self._market_bars = market_bars
        self._products = products

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将任意 datetime 规范化为 UTC 时区。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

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
    ) -> FoldPredictionCacheEntry:
        """在临时目录内完成单折 HMM 与融合 LightGBM 训练，并输出测试区间预测。"""
        base_feats, hmm_obs = FusionFactorBuilder.build_bar_series_factors(
            window_bars,
            spread_pct=request.spread_pct,
            hmm_n_states=request.hmm_n_states if request.enable_hmm else None,
        )
        train_start_idx = 10
        hmm_test_states: list[HMMRegimeState] | None = None
        if request.enable_hmm:
            oof_start, oof_hmm_states = cls.generate_oof_hmm_states(
                hmm_obs,
                split_idx=fit_end,
                n_states=request.hmm_n_states,
                seed=seed,
            )
            train_start_idx = max(train_start_idx, oof_start)
            for idx, state in oof_hmm_states.items():
                base_feats[idx].update(
                    {k: round(float(v), 6) for k, v in HMMRegimeAgent.to_factor_dict(state, prefix="hmm").items()}
                )
            deploy_hmm = HMMRegimeAgent(n_states=request.hmm_n_states, seed=seed).fit(hmm_obs[:fit_end])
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

        feature_names = sorted(base_feats[train_start_idx].keys())
        cost_calc = CostCalculator(fee_rule)
        fit_cutoff_avail = cls.bar_available_at_utc(window_bars[fit_end - 1])
        samples_by_horizon, timestamps_by_horizon, _ = cls.build_open_aligned_horizon_samples(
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
            )
            fusion_agent = FusionModelAgent(artifact_dir, verify_checksum=True)
            primary_h = request.horizons[0]
            degraded_input: dict[str, float | None] = {
                k: (None if v is None else float(v)) for k, v in base_feats[test_start].items()
            }
            for key in list(degraded_input.keys()):
                if key.startswith("timesfm_"):
                    degraded_input[key] = None
            test_start_avail = cls.bar_available_at_utc(window_bars[test_start])
            degraded_pred = fusion_agent.predict_from_factors(
                degraded_input,
                primary_h,
                as_of=test_start_avail,
                strict_calibration_gate=True,
            )
            degradation_ok = (
                math.isfinite(degraded_pred.expected_net_return)
                and "DEGRADED_TIMESFM" in degraded_pred.feature_importance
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
        return FoldPredictionCacheEntry(
            base_feats=base_feats,
            hmm_test_states=hmm_test_states,
            predictions_by_offset=predictions_by_offset,
            degradation_ok=degradation_ok,
            factor_coverage=coverage,
        )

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
    ) -> tuple[
        dict[HoldingPeriod, tuple[NDArray[np.float64], NDArray[np.float64]]],
        dict[HoldingPeriod, tuple[list[datetime], list[datetime]]],
        dict[str, int],
    ]:
        """按严格晚于信号可见时刻的下一可执行开盘价构建对齐标签，并记录剔除统计。"""
        half_spread = spread_pct / 2.0
        trade_dates = cls.observed_trade_dates(bars[:fit_end])
        samples_by_horizon: dict[HoldingPeriod, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        timestamps_by_horizon: dict[HoldingPeriod, tuple[list[datetime], list[datetime]]] = {}
        rejections: dict[str, int] = {}

        for horizon in horizons:
            step = cls.horizon_steps(horizon, kline_interval)
            x_list: list[list[float]] = []
            y_list: list[float] = []
            sample_times: list[datetime] = []
            label_avail_times: list[datetime] = []
            for idx in range(train_start_idx, fit_end - step):
                sig_avail = cls.bar_available_at_utc(bars[idx])
                entry_idx = cls.find_next_executable_bar(
                    bars,
                    idx,
                    sig_avail,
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
                exit_open_ts = (
                    cls.bar_executable_open_time_utc(bars[exit_idx], observed_trade_dates=trade_dates)
                    if strict_open_time
                    else cls.bar_time_utc(bars[exit_idx])
                )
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
        return samples_by_horizon, timestamps_by_horizon, rejections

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
        if bar.source not in cls._VERIFIED_OPEN_TIME_SOURCES:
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
    ) -> tuple[int, int, int]:
        """按 70%/30% 与统一候选空间最大持有期隔离计算留出集左闭右开边界。"""
        purge_steps = cls.global_purge_steps(kline_interval, horizons=horizons)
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
        seed: int = 42,
    ) -> tuple[int, dict[int, HMMRegimeState]]:
        """按时间扩展滚动拟合 HMM，每折仅用历史前缀拟合参数并输出验证区间的严格折外状态。"""
        min_fit = max(n_states * 4, 16)
        min_train = max(min_fit, min(split_idx // 3, split_idx - 16))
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
            fold_agent = HMMRegimeAgent(n_states=n_states, seed=seed).fit(hmm_obs[:val_start])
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
    ) -> tuple[float, float, float, float, int, float, int]:
        """在严格样本外区间按行情可用时刻与下一可执行报价回放策略，返回绩效与风控拦截统计。"""
        initial_cash = cls.DEFAULT_INITIAL_CASH_CNY
        cash = initial_cash
        grams = 0.0
        entry_cost = 0.0
        half_spread = spread_pct / 2.0
        trade_count = 0
        wins = 0
        total_fees = 0.0
        blocked_count = 0

        state_machine = PositionStateMachine(cooldown_seconds=cooldown_seconds) if use_state_machine else None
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
            exec_idx = cls.find_next_executable_bar(
                bars,
                sig_idx,
                sig_avail,
                end_idx=window_end,
                strict_open_time=strict_open_time,
                observed_trade_dates=trade_dates,
            )
            if exec_idx is not None:
                scheduled_signals[exec_idx] = (sig_idx, sig_avail, sig)

        cost_calc = CostCalculator(fee_rule)
        for idx in range(start_idx, window_end):
            bar = bars[idx]
            exec_ts = (
                cls.bar_executable_open_time_utc(bar, observed_trade_dates=trade_dates)
                if strict_open_time
                else cls.bar_time_utc(bar)
            )
            exec_open = bar.open_price
            open_ask = exec_open * (1.0 + half_spread)
            open_bid = exec_open * (1.0 - half_spread)
            close_bid = bar.close_price * (1.0 - half_spread)

            pending = scheduled_signals.get(idx)
            if pending is not None:
                sig_idx, sig_avail, sig = pending
                equity_at_open = cash + grams * open_bid
                if sig > 0 and grams <= 1e-8:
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
                    if state_machine is not None:
                        state_machine.begin_entry(
                            instrument_id, source_freq="60m", entry_horizon=HoldingPeriod.D1, as_of=exec_ts
                        )
                    unit_cash_out = cost_calc.entry_cash_out(1.0, open_ask)
                    bought_g = alloc_cny / max(unit_cash_out, 1e-8)
                    gross_buy = bought_g * open_ask
                    buy_fee = max(0.0, alloc_cny - gross_buy)
                    cash -= alloc_cny
                    grams += bought_g
                    entry_cost = alloc_cny
                    total_fees += buy_fee + bought_g * (open_ask - exec_open)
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
                                "amount_cny": round(alloc_cny, 4),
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
                    net_proceeds = gross - sell_fee
                    total_fees += sell_fee + grams * (exec_open - open_bid)
                    if net_proceeds > entry_cost:
                        wins += 1
                    trade_count += 1
                    cash += net_proceeds
                    grams = 0.0
                    entry_cost = 0.0
                    if (
                        state_machine is not None
                        and state_machine.get_state(instrument_id, as_of=exec_ts).state == PositionState.EXIT_PENDING
                    ):
                        state_machine.confirm_exit_filled(instrument_id, remaining_grams=0.0, as_of=exec_ts)
                    if execution_log is not None:
                        execution_log.append(
                            {
                                "action": "SELL",
                                "signal_idx": sig_idx,
                                "signal_available_at": sig_avail,
                                "exec_idx": idx,
                                "exec_time": exec_ts,
                                "exec_price": round(open_bid, 6),
                                "net_proceeds_cny": round(net_proceeds, 4),
                            }
                        )

            equity_curve.append(cash + grams * close_bid)

        # 期末按最后收盘买价估值（若持仓则计入退出费用）
        last_bar = bars[window_end - 1]
        last_bid = last_bar.close_price * (1.0 - half_spread)
        final_equity = cost_calc.net_realizable_equity(cash, 0.0, grams, last_bid)
        if not equity_curve:
            equity_curve = [final_equity]
        else:
            equity_curve[-1] = final_equity

        # 最大回撤包含初始净值，避免遗漏首柱亏损回撤
        mdd_arr = np.asarray([initial_cash, *equity_curve], dtype=np.float64)
        peaks = np.maximum.accumulate(mdd_arr)
        drawdowns = (peaks - mdd_arr) / np.maximum(peaks, 1e-8)
        mdd_pct = float(np.max(drawdowns)) * 100.0

        arr = np.asarray(equity_curve, dtype=np.float64)
        total_ret_pct = (final_equity / initial_cash - 1.0) * 100.0
        step_rets = np.diff(arr) / np.maximum(arr[:-1], 1e-8)
        std = float(np.std(step_rets)) if len(step_rets) >= 2 else 0.0
        sharpe = (float(np.mean(step_rets)) / std) * math.sqrt(252.0) if std > 1e-9 else 0.0
        win_rate = (wins / trade_count) if trade_count > 0 else 0.0
        fee_drag_pct = (total_fees / initial_cash) * 100.0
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

        cost_calc = CostCalculator(fee_rule)
        half_spread = request.spread_pct / 2.0
        for offset in range(test_len):
            idx = test_start + offset
            f = base_feats[idx]
            raw_ret_3d = f.get("return_3d")
            raw_ret_1d = f.get("return_1d")
            ret_3d = float(raw_ret_3d) if raw_ret_3d is not None else 0.0
            ret_1d = float(raw_ret_1d) if raw_ret_1d is not None else 0.0
            sig_e01.append(1 if ret_3d > round_trip_cost else (-1 if ret_1d < -0.004 else 0))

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
            if best_pred_e06.expected_net_return > 0.0 and score_e06 > 0.0:
                sig_e06.append(1)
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
            tuned_hold_ret = cost_calc.round_trip_to_hold_return(best_pred_tuned.expected_net_return, ref_ask, ref_bid)
            sig_hmm = (
                1
                if (best_pred_tuned.expected_net_return > effective_entry and score_tuned > effective_entry)
                else (-1 if tuned_hold_ret < request.exit_threshold else 0)
            )
            sig_e09.append(sig_hmm)
            sig_e11.append(sig_hmm)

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
        for code, name, backend, sigs, use_sm, use_pg, pos_pct in ablation_specs:
            if allowed_codes is not None and code not in allowed_codes:
                continue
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
            )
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
                )
            )
        return rows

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
        if product_cfg is not None:
            cfg_fp = hashlib.sha256(product_cfg.model_dump_json().encode("utf-8")).hexdigest()[:12]
            product_cfg_version = f"{product_cfg.instrument_id}:{product_cfg.config_version}:{cfg_fp}"
        else:
            product_cfg_version = f"default:{fee_rule.buy_fee_rate:.6f}:{fee_rule.sell_fee_rate:.6f}"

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
        return StrictSnapshotBundle(bars=validated, fee_rule=fee_rule, evidence=evidence)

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

        snapshot_hash = self.compute_bars_hash(bars[:test_end], include_exec_open_time=False)
        exec_policy = self.execution_time_policy_for(
            request.kline_source or (bars[0].source if bars else ""),
            request.kline_interval,
        )
        cache_key = (
            snapshot_hash,
            request.instrument_id,
            round(resolved_fee.buy_fee_rate, 8),
            round(resolved_fee.sell_fee_rate, 8),
            exec_policy,
            "open_to_open_v2",
            fit_end,
            test_start,
            test_end,
            tuple(h.value for h in request.horizons),
            request.enable_hmm,
            request.hmm_n_states if request.enable_hmm else 0,
            request.num_boost_round,
            round(request.learning_rate, 8),
            round(request.group_dropout_rate, 8),
            round(request.spread_pct, 8),
            seed,
        )
        cached = prediction_cache.get(cache_key) if prediction_cache is not None else None
        if cached is None:
            window_bars = list(bars[:test_end])
            cached = self._build_fold_predictions(
                window_bars=window_bars,
                request=request,
                fee_rule=resolved_fee,
                fit_end=fit_end,
                test_start=test_start,
                test_end=test_end,
                seed=seed,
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
        )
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
