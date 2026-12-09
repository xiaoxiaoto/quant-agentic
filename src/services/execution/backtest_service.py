"""历史 PIT 回测与被动基准横向对比编排服务。

从 PIT 行情仓储或离线 JSONL 文件加载历史报价，串联 ShadowRunner 与 BaselineEngine，
输出包含超额收益指标的结构化回测汇总报告。
"""

import json
import math
import operator
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.commons.logging import LogManager
from src.contracts.domains.benchmark import BacktestKLineBar, BacktestSummary
from src.contracts.domains.feature import LightGBMTrainingSource
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceProductCatalog
from src.contracts.enums.trading import DataQualityState
from src.repositories.quote import QuoteRepository
from src.services.decision.baseline import BaselineEngine
from src.services.decision.decision_engine import DecisionEngine
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_runner import ShadowRunner
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.prediction.training_pipeline import TrainingPipelineService
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class BacktestService:
    """历史回测与被动基准对比统一编排服务。"""

    _KLINE_BUCKETS: tuple[tuple[str, int], ...] = (
        ("m1", 60),
        ("m5", 300),
        ("m15", 900),
        ("m30", 1800),
        ("m60", 3600),
        ("day", 86400),
    )
    _BEIJING_OFFSET_SECONDS: int = 8 * 3600
    _DEFAULT_OOS_WARMUP_LOOKBACK: timedelta = timedelta(days=14)

    def __init__(
        self,
        quotes: QuoteRepository,
        feature_engine: FeatureEngine,
        predictor: ModelPredictor,
        decision_engine: DecisionEngine,
        risk_engine: RiskEngine,
        fee_rule: FeeRule,
        *,
        calendar: SessionCalendar | None = None,
        training_pipeline: TrainingPipelineService | None = None,
        default_product_code: str = "GOLD_ACCUMULATION",
        execution_delay_seconds: float = 0.0,
        oos_warmup_lookback: timedelta = _DEFAULT_OOS_WARMUP_LOOKBACK,
    ) -> None:
        self._quotes = quotes
        self._features = feature_engine
        self._predictor = predictor
        self._decision = decision_engine
        self._risk = risk_engine
        self._fee_rule = fee_rule
        self._calendar = calendar
        self._training_pipeline = training_pipeline
        self._default_product_code = default_product_code
        self._execution_delay_seconds = max(0.0, execution_delay_seconds)
        self._oos_warmup_lookback = max(timedelta(0), oos_warmup_lookback)

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """统一补齐时区为 UTC，确保离线文件与仓储时间边界比较一致。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    def _load_quotes_from_file(
        self,
        quotes_file: Path,
        product_code: str | None,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> list[QuoteRaw]:
        """从离线 JSONL 文件加载满足时间区间与标的过滤条件的行情。

        统一按 PIT 截止时间（源时间、接收时间、可用时间三者的最大值）过滤，
        与仓储的 pit_cutoff_utc 保持一致，避免纳入截止时间后才收到的报价。
        """
        if not quotes_file.exists():
            raise FileNotFoundError(f"未找到回测行情文件：{quotes_file}")
        if not quotes_file.is_file():
            raise ValueError(f"回测行情路径不是有效文件：{quotes_file}")
        start_utc = self._to_utc(start_time) if start_time is not None else None
        end_utc = self._to_utc(end_time) if end_time is not None else None
        if start_utc is not None and end_utc is not None and start_utc > end_utc:
            raise ValueError("回测起始时间不得晚于结束时间")
        loaded: list[QuoteRaw] = []
        with quotes_file.open(encoding="utf-8") as stream:
            for line in stream:
                clean = line.strip()
                if not clean:
                    continue
                quote = QuoteRaw.model_validate(json.loads(clean))
                if product_code is not None and quote.product_code != product_code:
                    continue
                if quote.quality_state != DataQualityState.NORMAL:
                    continue
                quote_at_utc = self._to_utc(quote.quote_at)
                received_utc = self._to_utc(quote.received_at)
                available_utc = self._to_utc(quote.available_at) if quote.available_at is not None else received_utc
                pit_cutoff = max(quote_at_utc, received_utc, available_utc)
                if start_utc is not None and quote_at_utc < start_utc:
                    continue
                if end_utc is not None and (quote_at_utc > end_utc or pit_cutoff > end_utc):
                    continue
                loaded.append(quote)
        loaded.sort(
            key=lambda q: max(
                self._to_utc(q.quote_at),
                self._to_utc(q.received_at),
                self._to_utc(q.available_at or q.received_at),
            )
        )
        return loaded

    def _load_quotes_from_repo(
        self,
        product_code: str,
        start_time: datetime | None,
        end_time: datetime | None,
        *,
        exclude_synthetic: bool = False,
        reference_spread_pct: float | None = None,
    ) -> list[QuoteRaw]:
        """从 PIT 仓储按时间顺序回放历史行情。"""
        effective_end = self._to_utc(end_time) if end_time is not None else datetime.now(UTC)
        effective_start = self._to_utc(start_time) if start_time is not None else (effective_end - timedelta(days=3650))
        if effective_start > effective_end:
            raise ValueError("回测起始时间不得晚于结束时间")
        if reference_spread_pct is not None:
            if self._training_pipeline is None:
                raise ValueError("未配置参考行情研究数据源")
            if ReferenceProductCatalog.get(product_code).unit != "CNY/g":
                raise ValueError("积存金影子回测仅支持人民币/克参考行情，可在滚动验证中评估该标的")
            return self._training_pipeline.load_reference_quotes(
                product_code, spread_pct=reference_spread_pct, start_time=effective_start, end_time=effective_end
            )
        return list(
            self._quotes.iter_replay(
                start_time=effective_start,
                end_time=effective_end,
                product_code=product_code,
                exclude_synthetic=exclude_synthetic,
            )
        )

    @classmethod
    def _model_calibrated_until(cls, predictor: ModelPredictor) -> datetime | None:
        """提取已校准模型的最晚校准截止时间，用于自动切分样本外回测起点。"""
        info = predictor.get_model_info()
        if not isinstance(info, dict):
            return None
        horizons = info.get("horizons")
        raw_top_cutoff = info.get("calibrated_until")
        if isinstance(raw_top_cutoff, str) and raw_top_cutoff.strip():
            try:
                return cls._to_utc(datetime.fromisoformat(raw_top_cutoff))
            except ValueError:
                pass
        if not isinstance(horizons, dict):
            return None
        latest: datetime | None = None
        for entry in horizons.values():
            if not isinstance(entry, dict):
                continue
            raw = entry.get("calibrated_until")
            if not isinstance(raw, str):
                continue
            try:
                parsed = cls._to_utc(datetime.fromisoformat(raw))
            except ValueError:
                continue
            if latest is None or parsed > latest:
                latest = parsed
        return latest

    @classmethod
    def _infer_kline_interval(cls, timestamps: list[datetime]) -> tuple[str, int]:
        """根据回测行情的时间跨度与中位采样间隔推断最匹配的 K 线时间周期。"""
        if len(timestamps) < 2:
            return "m1", 60
        span = max((timestamps[-1] - timestamps[0]).total_seconds(), 0.0)
        deltas = [
            (timestamps[i] - timestamps[i - 1]).total_seconds()
            for i in range(1, len(timestamps))
            if timestamps[i] > timestamps[i - 1]
        ]
        median_step = statistics.median(deltas) if deltas else 60.0
        # 目标控制在约 20~400 根 K 线区间内，同时不细于原始中位采样步长
        min_bucket_seconds = max(median_step, span / 360.0 if span > 0 else 60.0)
        for label, seconds in cls._KLINE_BUCKETS:
            if seconds >= min_bucket_seconds:
                return label, seconds
        return "day", 86400

    @classmethod
    def _aggregate_quotes_to_klines(cls, quotes: list[QuoteRaw]) -> tuple[str | None, list[BacktestKLineBar]]:
        """将历史报价按推断出的时间周期聚合为 OHLC K 线序列。"""
        points: list[tuple[datetime, float]] = []
        for quote in quotes:
            if quote.quality_state != DataQualityState.NORMAL:
                continue
            if not (
                math.isfinite(quote.bid_price)
                and math.isfinite(quote.ask_price)
                and 0 < quote.bid_price <= quote.ask_price
            ):
                continue
            ts = max(
                cls._to_utc(quote.quote_at),
                cls._to_utc(quote.received_at),
                cls._to_utc(quote.available_at or quote.received_at),
            )
            mid = (quote.bid_price + quote.ask_price) / 2.0
            points.append((ts, mid))
        if not points:
            return None, []
        points.sort(key=operator.itemgetter(0))
        interval, bucket_seconds = cls._infer_kline_interval([p[0] for p in points])
        buckets: dict[int, list[float]] = {}
        for ts, price in points:
            epoch = int(ts.timestamp())
            if interval == "day":
                bucket_epoch = ((epoch + cls._BEIJING_OFFSET_SECONDS) // 86400) * 86400 - cls._BEIJING_OFFSET_SECONDS
            else:
                bucket_epoch = (epoch // bucket_seconds) * bucket_seconds
            bar = buckets.get(bucket_epoch)
            if bar is None:
                buckets[bucket_epoch] = [price, price, price, price]
            else:
                if price > bar[1]:
                    bar[1] = price
                if price < bar[2]:
                    bar[2] = price
                bar[3] = price
        bars = [
            BacktestKLineBar(
                bar_time=datetime.fromtimestamp(bucket_epoch, UTC),
                open_price=round(ohlc[0], 4),
                high_price=round(ohlc[1], 4),
                low_price=round(ohlc[2], 4),
                close_price=round(ohlc[3], 4),
            )
            for bucket_epoch, ohlc in sorted(buckets.items())
        ]
        return interval, bars

    def run(
        self,
        *,
        product_code: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        quotes_file: Path | str | None = None,
        initial_cash: float = 100000.0,
        trade_grams_per_order: float = 2.0,
        dca_step_interval: int = 5,
        predictor: ModelPredictor | None = None,
        allow_cross_source: bool = False,
        edge_threshold: float | None = None,
        use_lcb_gate: bool | None = None,
        apply_news_risk: bool | None = None,
    ) -> BacktestSummary:
        """执行全链路影子回测并与被动基准策略横向对比。"""
        effective_predictor = predictor or self._predictor
        info = effective_predictor.get_model_info() or {}
        raw_source = info.get("training_source")
        source = LightGBMTrainingSource.model_validate(raw_source) if raw_source is not None else None
        if source is not None and not allow_cross_source:
            if product_code is not None and product_code != source.product_code:
                raise ValueError("回测标的与训练标的不一致，跨标的实验须显式允许")
            if quotes_file is not None and source.reference_spread_pct is not None:
                raise ValueError("离线双边报价与参考行情训练来源不一致，跨源实验须显式允许")
        product_code = product_code or (source.product_code if source is not None else self._default_product_code)
        reference_spread_pct = source.reference_spread_pct if source is not None else None
        if source is not None and allow_cross_source and product_code != source.product_code:
            try:
                ReferenceProductCatalog.get(product_code)
            except ValueError:
                # 显式跨标的时，非参考行情目录中的编码指向双边报价库。
                reference_spread_pct = None
        calibrated_until = self._model_calibrated_until(effective_predictor)
        if calibrated_until is not None and start_time is not None and self._to_utc(start_time) <= calibrated_until:
            raise ValueError("回测起始时间不得早于或等于模型校准结束时间，否则属于样本内回测")

        logger.info(
            "开始执行历史 PIT 回测 product=%s start=%s end=%s initial_cash=%.2f trade_grams=%.4f",
            product_code,
            start_time.isoformat() if start_time else None,
            end_time.isoformat() if end_time else None,
            initial_cash,
            trade_grams_per_order,
        )
        warmup_start: datetime | None = None
        load_start_time: datetime | None = start_time
        if start_time is None and calibrated_until is not None:
            if end_time is not None and self._to_utc(end_time) <= calibrated_until:
                raise ValueError("样本外区间内无有效行情数据")
            warmup_start = calibrated_until - self._oos_warmup_lookback
            load_start_time = warmup_start

        if quotes_file is not None:
            quotes = self._load_quotes_from_file(
                Path(quotes_file),
                product_code=product_code,
                start_time=load_start_time,
                end_time=end_time,
            )
        else:
            quotes = self._load_quotes_from_repo(
                product_code=product_code,
                start_time=load_start_time,
                end_time=end_time,
                exclude_synthetic=source.exclude_synthetic if source is not None else False,
                reference_spread_pct=reference_spread_pct,
            )

        if (
            quotes_file is not None
            and source is not None
            and source.reference_spread_pct is None
            and source.exclude_synthetic
        ):
            quotes = [quote for quote in quotes if not quote.is_synthetic]

        feature_engine: FeatureEngine = self._features
        if start_time is None and calibrated_until is not None:
            warmup: list[QuoteRaw] = []
            oos_quotes: list[QuoteRaw] = []
            for quote in quotes:
                pit_ts = max(
                    self._to_utc(quote.quote_at),
                    self._to_utc(quote.received_at),
                    self._to_utc(quote.available_at or quote.received_at),
                )
                if pit_ts <= calibrated_until:
                    if warmup_start is None or pit_ts >= warmup_start:
                        warmup.append(quote)
                else:
                    oos_quotes.append(quote)
            if not oos_quotes:
                raise ValueError("样本外区间内无有效行情数据")
            if warmup:
                feature_engine = self._features.with_warmup(warmup)
            quotes = oos_quotes

        # 历史回测始终派生独立决策引擎，默认隔离实时新闻风控，防止当前新闻误伤历史区间
        decision_engine = self._decision.for_backtest(
            edge_threshold=edge_threshold,
            use_lcb_gate=use_lcb_gate,
            apply_news_risk=False if apply_news_risk is None else apply_news_risk,
        )

        basis_series = self._training_pipeline.get_basis_series() if self._training_pipeline is not None else None
        runner = ShadowRunner(
            initial_cash=initial_cash,
            feature_engine=feature_engine,
            predictor=effective_predictor,
            decision_engine=decision_engine,
            risk_engine=self._risk,
            rfq_engine=RFQExecutionEngine(fee_rule=self._fee_rule),
            fee_rule=self._fee_rule,
            execution_delay_seconds=self._execution_delay_seconds,
            basis_series=basis_series,
        )
        shadow_report = runner.run_shadow_simulation(
            quotes=quotes,
            trade_grams_per_order=trade_grams_per_order,
        )

        baseline_engine = BaselineEngine(
            initial_cash=initial_cash,
            fee_rule=self._fee_rule,
            calendar=self._calendar,
        )
        baseline_report = baseline_engine.compare_all(
            quotes=quotes,
            dca_step_interval=dca_step_interval,
        )

        metrics_by_name = {item.strategy_name: item for item in baseline_report.metrics}
        bh_metrics = metrics_by_name.get("BUY_AND_HOLD")
        dca_metrics = metrics_by_name.get("DCA")
        excess_bh = (
            round(shadow_report.total_return_pct - bh_metrics.total_return_pct, 6) if bh_metrics is not None else None
        )
        excess_dca = (
            round(shadow_report.total_return_pct - dca_metrics.total_return_pct, 6) if dca_metrics is not None else None
        )

        kline_interval, kline_bars = self._aggregate_quotes_to_klines(quotes)
        synthetic_count = sum(1 for quote in quotes if quote.is_synthetic)

        return BacktestSummary(
            product_code=product_code,
            quote_count=len(quotes),
            kline_interval=kline_interval,
            kline_bars=kline_bars,
            shadow_report=shadow_report,
            baseline_report=baseline_report,
            excess_return_vs_buy_and_hold=excess_bh,
            excess_return_vs_dca=excess_dca,
            is_proxy_cost_backtest=synthetic_count > 0,
            synthetic_quote_count=synthetic_count,
        )
