"""为已备案的融合模型提供与训练一致的 K 线点时输入。"""

import operator
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime
from threading import Lock, RLock, Thread
from time import monotonic
from typing import ClassVar

from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.commons.logging import LogManager
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.model_registry import FusionBarFeatureSource
from src.contracts.domains.session import BasisReferenceBar
from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation
from src.repositories.market_bar import MarketBarRepository
from src.services.market.session_windows import MarketSessionEngine
from src.services.prediction.base_model_factors import BaseModelFactorService, FactorRow, SelectedBaseModels
from src.services.prediction.cross_market_factors import CrossMarketSwingFactorEngine
from src.services.prediction.fusion_factors import FusionFactorBuilder

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class BarAlignedFusionModel:
    """以冻结的行情源和 HMM 血缘构建可按时点查询的因果特征。"""

    _REFRESH_SECONDS: ClassVar[float] = 60.0
    _BASE_TAIL_BARS: ClassVar[int] = 64
    _BASE_CACHE_MAX_SIZE: ClassVar[int] = 256

    def __init__(
        self,
        model: FusionModelAgent,
        market_bars: MarketBarRepository,
        source: FusionBarFeatureSource,
        hmm: HMMRegimeAgent | None,
        *,
        base_service: BaseModelFactorService | None = None,
        base_models: SelectedBaseModels | None = None,
        basis_bars: Sequence[BasisReferenceBar] | None = None,
        session_engine: MarketSessionEngine | None = None,
    ) -> None:
        if source.base_factors is not None and (base_service is None or base_models is None):
            raise ValueError("融合模型绑定了 TimesFM / Kronos 底座因子，必须提供对应底座服务")
        self._model = model
        self._market_bars = market_bars
        self._source = source
        self._hmm = hmm
        self._base_service = base_service
        self._base_models = base_models
        self._basis_bars: tuple[BasisReferenceBar, ...] | None = tuple(basis_bars) if basis_bars is not None else None
        self._session_engine = session_engine
        self._base_cache: OrderedDict[tuple[datetime, datetime], FactorRow] = OrderedDict()
        self._bars: list[KLineBar] = []
        self._cached_bar_keys: list[tuple[datetime, datetime]] = []
        self._base_computed_indices: frozenset[int] = frozenset()
        self._lock = RLock()
        self._refresh_lock = Lock()
        self._refresh_in_progress: bool = False
        self._series_signature: tuple[int, str | None, str | None, str | None] | None = None
        self._refreshed_at: float | None = None
        self._availability: list[datetime] = []
        self._factors: list[dict[str, float | None]] = []

    def _compute_base_window(
        self,
        bars: list[KLineBar],
        bar_keys: list[tuple[datetime, datetime]],
        start_idx: int,
        end_idx: int,
    ) -> list[FactorRow]:
        """在持有刷新锁的前提下计算指定区间的底座因子并更新 LRU 缓存。"""
        spec = self._source.base_factors
        if spec is None or self._base_service is None or self._base_models is None:
            raise RuntimeError("底座因子服务未配置")
        anchor_positions = set(BaseModelFactorService.anchor_positions(start_idx, end_idx, spec).values())
        pos_cache: dict[int, FactorRow] = {}
        for pos in anchor_positions:
            key = bar_keys[pos]
            cached = self._base_cache.get(key)
            if cached is not None:
                self._base_cache.move_to_end(key)
                pos_cache[pos] = cached
        rows = self._base_service.compute(
            bars,
            models=self._base_models,
            spec=spec,
            interval=self._source.interval,
            start_idx=start_idx,
            end_idx=end_idx,
            cache=pos_cache,
        )
        for pos, row in pos_cache.items():
            key = bar_keys[pos]
            self._base_cache[key] = row
            self._base_cache.move_to_end(key)
        while len(self._base_cache) > self._BASE_CACHE_MAX_SIZE:
            self._base_cache.popitem(last=False)
        return rows

    def _refresh(self) -> None:
        with self._refresh_lock:
            source = self._source
            signature = self._market_bars.query_kline_signature(
                source.product_code,
                source.interval,
                source=source.source,
                start_time=source.first_bar_time,
            )
            with self._lock:
                if self._refreshed_at is not None and signature == self._series_signature:
                    self._refreshed_at = monotonic()
                    return

            bars = self._market_bars.query_klines(
                source.product_code, source.interval, source=source.source, start_time=source.first_bar_time, limit=None
            )
            if not bars or bars[0].bar_time != source.first_bar_time:
                raise ValueError("融合模型缺少与训练口径一致的起始 K 线")
            availability: list[datetime] = []
            for bar in bars:
                stamp = bar.available_at
                if stamp is None or stamp < bar.bar_time or (availability and stamp < availability[-1]):
                    raise ValueError("融合模型的 K 线可用时间缺失或乱序")
                availability.append(stamp)

            model_features = set(self._model.get_model_info().get("features", ()))
            include_intraday = any(name in model_features for name in FusionFactorBuilder.INTRADAY_FACTOR_NAMES)
            include_swing = any(name in model_features for name in FusionFactorBuilder.SWING_FACTOR_NAMES)
            include_session = (
                source.session_mode is not None
                or (source.session_ablation is not None and source.session_ablation != SessionFactorAblation.BASELINE)
                or any(name in model_features for name in FusionFactorBuilder.SESSION_FACTOR_NAMES)
            )
            include_cross_market = any(
                name in model_features for name in FusionFactorBuilder.CROSS_MARKET_SWING_FACTOR_NAMES
            )
            cross_market_series: dict[str, list[tuple[datetime, float]]] | None = None
            if include_cross_market and availability:
                cutoff_utc = availability[-1]
                cross_market_series = {}
                for prod_code, aux_src in CrossMarketSwingFactorEngine.REQUIRED_AUX_SPECS:
                    aux_bars = self._market_bars.query_klines(
                        prod_code, "day", source=aux_src, end_time=cutoff_utc, limit=None
                    )
                    pts = sorted(
                        (
                            (aux_bar.available_at, float(aux_bar.close_price))
                            for aux_bar in aux_bars
                            if aux_bar.available_at is not None
                            and aux_bar.available_at <= cutoff_utc
                            and aux_bar.close_price > 0.0
                        ),
                        key=operator.itemgetter(0),
                    )
                    if pts:
                        cross_market_series[prod_code] = pts
            factors, observations = FusionFactorBuilder.build_bar_series_factors(
                bars,
                spread_pct=source.spread_pct,
                include_intraday_factors=include_intraday,
                include_swing_factors=include_swing,
                include_session_factors=include_session,
                session_mode=source.session_mode,
                session_ablation=source.session_ablation,
                basis_bars=self._basis_bars,
                session_engine=self._session_engine,
                include_cross_market_factors=include_cross_market,
                cross_market_series=cross_market_series,
            )
            if self._hmm is not None:
                states = self._hmm.filter_causal(observations)
                for row, state in zip(factors, states, strict=True):
                    row.update(
                        {
                            key: round(value, 6)
                            for key, value in HMMRegimeAgent.to_factor_dict(state, prefix="hmm").items()
                        }
                    )
            spec = source.base_factors
            bar_keys = [(bar.bar_time, stamp) for bar, stamp in zip(bars, availability, strict=True)]
            if (
                len(bar_keys) < len(self._cached_bar_keys)
                or bar_keys[: len(self._cached_bar_keys)] != self._cached_bar_keys
            ):
                # 历史 K 线发生补录、修正或去重变化时清空底座缓存，避免下标偏移导致因子错位
                self._base_cache.clear()
            base_computed_indices: frozenset[int] = frozenset()
            if spec is not None and self._base_service is not None and self._base_models is not None:
                # 线上仅对尾部窗口增量推理，锚点按绝对索引对齐步长，与离线训练口径一致
                start_idx = max(0, len(bars) - self._BASE_TAIL_BARS)
                rows = self._compute_base_window(bars, bar_keys, start_idx, len(bars))
                BaseModelFactorService.merge_into(factors, rows)
                base_computed_indices = frozenset(range(start_idx, len(bars)))
            with self._lock:
                self._bars = bars
                self._cached_bar_keys = bar_keys
                self._availability = availability
                self._factors = factors
                self._base_computed_indices = base_computed_indices
                self._series_signature = signature
                self._refreshed_at = monotonic()

    def _ensure_base_factors(self, as_of: datetime) -> dict[str, float | None]:
        """按需补算落在尾部缓存窗口之外的历史区间底座因子，避免回测静默降级。"""
        spec = self._source.base_factors
        if spec is None or self._base_service is None or self._base_models is None:
            raise RuntimeError("底座因子服务未配置")
        with self._refresh_lock:
            with self._lock:
                availability = self._availability
                factors_series = self._factors
                bars = self._bars
                bar_keys = self._cached_bar_keys
                computed_indices = self._base_computed_indices
            idx = bisect_right(availability, as_of) - 1
            if idx < 0:
                raise ValueError("决策时刻之前没有可用的融合模型 K 线因子")
            anchor_pos = (idx // spec.stride) * spec.stride
            if idx in computed_indices or anchor_pos + 1 < spec.min_context:
                return factors_series[idx]

            window_start = anchor_pos
            raw_end = min(len(bars), ((idx + self._BASE_TAIL_BARS + spec.stride - 1) // spec.stride) * spec.stride)
            end_idx = raw_end
            for pos_idx in range(idx + 1, raw_end):
                if pos_idx in computed_indices:
                    end_idx = pos_idx
                    break
            rows = self._compute_base_window(bars, bar_keys, window_start, end_idx)
            with self._lock:
                for target_idx in range(window_start, end_idx):
                    if target_idx not in self._base_computed_indices:
                        self._factors[target_idx] = {**self._factors[target_idx], **rows[target_idx]}
                self._base_computed_indices = self._base_computed_indices | frozenset(range(window_start, end_idx))
                return self._factors[idx]

    def _run_background_refresh(self) -> None:
        try:
            self._refresh()
        except Exception:
            logger.exception("融合模型后台刷新 K 线因子失败，继续沿用上一份可用快照")
        finally:
            with self._lock:
                self._refresh_in_progress = False

    def _trigger_background_refresh(self) -> None:
        with self._lock:
            if self._refresh_in_progress:
                return
            self._refresh_in_progress = True
        worker = Thread(target=self._run_background_refresh, name="bar-aligned-fusion-refresh", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            with self._lock:
                self._refresh_in_progress = False
            logger.exception("启动融合模型后台刷新线程失败")

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        """仅向融合头传入决策时刻已经可见的最近一根 K 线因子。"""
        with self._lock:
            refreshed_at = self._refreshed_at
            availability = self._availability
            factors_series = self._factors
            computed_indices = self._base_computed_indices
        if refreshed_at is None:
            self._refresh()
            with self._lock:
                availability = self._availability
                factors_series = self._factors
                computed_indices = self._base_computed_indices
        elif monotonic() - refreshed_at >= self._REFRESH_SECONDS:
            self._trigger_background_refresh()
        idx = bisect_right(availability, features.as_of) - 1
        if idx < 0:
            raise ValueError("决策时刻之前没有可用的融合模型 K 线因子")
        factors = factors_series[idx]
        spec = self._source.base_factors
        if spec is not None and self._base_service is not None and self._base_models is not None:
            anchor_pos = (idx // spec.stride) * spec.stride
            if idx not in computed_indices and anchor_pos + 1 >= spec.min_context:
                factors = self._ensure_base_factors(features.as_of)
        return self._model.predict_from_factors(factors, horizon, as_of=features.as_of)

    def get_model_info(self) -> dict[str, object]:
        """透传模型元信息并记录实际使用的点时行情源。"""
        return {**self._model.get_model_info(), "bar_feature_source": self._source.model_dump(mode="json")}
