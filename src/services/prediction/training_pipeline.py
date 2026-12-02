"""PIT 训练样本构建、Walk-Forward 样本外滚动验证与 LightGBM 训练闭环服务。"""

from __future__ import annotations

import bisect
import math
import operator
import statistics
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import ValidationError

from src.agents.lightgbm import LightGBMAgent, TrainingSample
from src.contracts.domains.feature import LightGBMTrainingSource
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceProductCatalog, ReferenceQuote
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.schemas.model import (
    LightGBMSamplesReport,
    LightGBMTrainReport,
    LightGBMValidateReport,
    TrainingPipelineReport,
    WalkForwardFoldReport,
)
from src.repositories.quote import QuoteRepository
from src.services.decision.cost_calculator import CostCalculator
from src.services.market.live_quotes import LiveQuoteCollector
from src.services.prediction.feature_engine import FeatureEngine


class TrainingPipelineService:
    """从 SQLite 历史行情自动生成 PIT 样本、执行滚动样本外评估并产出 LightGBM 模型。"""

    _HORIZON_HOURS: dict[HoldingPeriod, int] = {
        HoldingPeriod.H1: 1,
        HoldingPeriod.H4: 4,
        HoldingPeriod.D1: 24,
        HoldingPeriod.D3: 72,
        HoldingPeriod.W1: 168,
        HoldingPeriod.W2: 336,
        HoldingPeriod.M1: 720,
    }

    def __init__(
        self,
        quotes: QuoteRepository,
        feature_engine: FeatureEngine,
        *,
        live_quotes: LiveQuoteCollector | None = None,
        fee_rule: FeeRule | None = None,
        basis_reference_product: str = "SGE-Au99.99",
        default_product_code: str = "GOLD_ACCUMULATION",
    ) -> None:
        self._quotes = quotes
        self._features = feature_engine
        self._live_quotes = live_quotes
        self._calculator = CostCalculator(fee_rule)
        self._basis_reference_product = basis_reference_product
        self._default_product_code = default_product_code

    @staticmethod
    def _reference_to_quote(reference: ReferenceQuote, *, spread_pct: float) -> QuoteRaw:
        """将单边参考行情按配置点差转换为内存研究用双边报价。"""
        half = spread_pct / 2.0
        source_time = reference.quote_at or reference.received_at
        return QuoteRaw(
            quote_id=f"train_ref_{reference.product_code}_{reference.quote_id}",
            source_id=f"TRAIN_REF_{reference.product_code}",
            product_code=reference.product_code,
            bid_price=round(reference.price * (1.0 - half), 4),
            ask_price=round(reference.price * (1.0 + half), 4),
            quote_at=source_time,
            received_at=reference.received_at,
            available_at=reference.available_at or reference.received_at,
            is_tradable=True,
            is_synthetic=True,
            payload_hash=reference.payload_hash,
            quality_state=DataQualityState.NORMAL,
        )

    def _load_source_quotes(
        self,
        *,
        product_code: str,
        reference_product_code: str | None,
        spread_pct: float,
        exclude_synthetic: bool,
    ) -> tuple[list[QuoteRaw], list[datetime], Literal["quotes", "reference"], str]:
        """按模式加载严格递增、质量正常的报价序列及对齐的 PIT 时间戳。"""
        if reference_product_code is not None:
            raw_quotes = self.load_reference_quotes(reference_product_code, spread_pct=spread_pct)
            source_mode: Literal["quotes", "reference"] = "reference"
            effective_code = reference_product_code
        else:
            now_utc = datetime.now(UTC)
            raw_quotes = self._quotes.query_pit_series(
                start_time=datetime(1970, 1, 1, tzinfo=UTC),
                end_time=now_utc,
                as_of=now_utc,
                product_code=product_code,
                exclude_synthetic=exclude_synthetic,
            )
            source_mode = "quotes"
            effective_code = product_code

        decorated = [
            (self._pit_time(quote), quote)
            for quote in raw_quotes
            if (
                quote.quality_state == DataQualityState.NORMAL
                and math.isfinite(quote.bid_price)
                and math.isfinite(quote.ask_price)
                and quote.bid_price > 0
                and quote.ask_price >= quote.bid_price
            )
        ]
        decorated.sort(key=operator.itemgetter(0))

        deduped: list[QuoteRaw] = []
        pit_times: list[datetime] = []
        last_pit: datetime | None = None
        for pit_ts, quote in decorated:
            if last_pit is not None and pit_ts <= last_pit:
                continue
            deduped.append(quote)
            pit_times.append(pit_ts)
            last_pit = pit_ts
        return deduped, pit_times, source_mode, effective_code

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """统一将时间戳归一化为 UTC 带时区 datetime，避免 naive/aware 比较报错。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @classmethod
    def _pit_time(cls, quote: QuoteRaw) -> datetime:
        """计算单条报价的 PIT 可用时间戳（UTC）。"""
        received_utc = cls._to_utc(quote.received_at)
        available_utc = cls._to_utc(quote.available_at) if quote.available_at is not None else received_utc
        return max(cls._to_utc(quote.quote_at), received_utc, available_utc)

    @staticmethod
    def _normalize_horizons(horizons: list[HoldingPeriod] | None) -> list[HoldingPeriod]:
        """按保序去重归一化目标持有期列表。"""
        return list(dict.fromkeys(horizons)) if horizons else [HoldingPeriod.D1, HoldingPeriod.W1]

    @staticmethod
    def _is_cny_per_g_instrument(code: str) -> bool:
        """判断标的是否为人民币/克计价（未知本地产品默认按 CNY/g 处理）。"""
        try:
            return ReferenceProductCatalog.get(code).unit == "CNY/g"
        except ValueError:
            return True

    def _load_basis_series(self) -> tuple[list[datetime], list[float]]:
        """加载基准参考价序列，用于按 PIT 时点查找最新内外盘基差参考价。"""
        if self._live_quotes is None:
            return [], []
        try:
            refs = self._live_quotes.query_series(self._basis_reference_product, limit=None, valid_only=True)
        except ValueError:
            return [], []
        pairs: list[tuple[datetime, float]] = []
        for item in refs:
            if (
                item.unit != "CNY/g"
                or item.price <= 0
                or item.quality_state in (DataQualityState.ANOMALY, DataQualityState.STALE)
            ):
                continue
            ts_utc = max(
                self._to_utc(item.quote_at or item.received_at),
                self._to_utc(item.received_at),
                self._to_utc(item.available_at or item.received_at),
            )
            pairs.append((ts_utc, item.price))
        pairs.sort(key=operator.itemgetter(0))
        times = [pair[0] for pair in pairs]
        prices = [pair[1] for pair in pairs]
        return times, prices

    @classmethod
    def _lookup_basis_price(cls, times: list[datetime], prices: list[float], as_of: datetime) -> float | None:
        """按 PIT 时点二分查找不晚于 as_of 的最新基准参考价。"""
        if not times:
            return None
        as_of_utc = cls._to_utc(as_of)
        idx = bisect.bisect_right(times, as_of_utc) - 1
        return prices[idx] if idx >= 0 else None

    @staticmethod
    def _count_samples_by_horizon(
        samples: list[TrainingSample],
        horizons: list[HoldingPeriod],
    ) -> dict[str, int]:
        """按目标持仓周期统计有效 PIT 样本数量。"""
        counts: dict[str, int] = {h.value: 0 for h in horizons}
        for sample in samples:
            counts[sample.horizon.value] = counts.get(sample.horizon.value, 0) + 1
        return counts

    @staticmethod
    def _infer_product_code_from_samples(samples: list[TrainingSample]) -> str | None:
        """从已加载的 PIT 样本 quote_id 中尽量推断参考行情标的代码。"""
        if not samples:
            return None
        quote_id = samples[0].features.quote_id
        prefix = "train_ref_"
        if quote_id.startswith(prefix):
            rest = quote_id[len(prefix) :]
            marker = rest.find("_ref_")
            if marker > 0:
                return rest[:marker]
            parts = rest.split("_", 1)
            if parts[0]:
                return parts[0]
        return None

    def _resolve_samples_source(
        self,
        *,
        samples_path: str | Path | None,
        product_code: str | None,
        reference_product_code: str | None,
        spread_pct: float,
        horizons: list[HoldingPeriod],
        exclude_synthetic: bool,
    ) -> tuple[list[TrainingSample], Literal["quotes", "reference", "jsonl"], str]:
        """优先从上游 JSONL 文件加载样本，未提供时从 SQLite 实时构建。"""
        if samples_path is not None:
            loaded = self.load_samples_jsonl(samples_path, horizons=horizons)
            source = loaded[0].source if loaded else None
            if any(sample.source != source for sample in loaded):
                raise ValueError("PIT 样本文件混用了不同的行情来源或标的")
            inferred = source.product_code if source is not None else self._infer_product_code_from_samples(loaded)
            declared = reference_product_code or product_code
            if declared is not None and inferred is not None and declared != inferred:
                raise ValueError("指定标的与 PIT 样本文件记录的标的不一致")
            if loaded and source is None and (declared or inferred):
                source = LightGBMTrainingSource(
                    product_code=declared or inferred or "jsonl",
                    reference_spread_pct=spread_pct
                    if reference_product_code is not None or inferred is not None
                    else None,
                    exclude_synthetic=exclude_synthetic,
                )
                loaded = [sample.model_copy(update={"source": source}) for sample in loaded]
            return loaded, "jsonl", inferred or declared or "jsonl"
        return self.build_samples(
            product_code=product_code or self._default_product_code,
            reference_product_code=reference_product_code,
            spread_pct=spread_pct,
            horizons=horizons,
            exclude_synthetic=exclude_synthetic,
        )

    def load_reference_quotes(
        self,
        product_code: str,
        *,
        spread_pct: float,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[QuoteRaw]:
        """用与训练相同的过滤和点差将参考行情转换为研究双边报价。"""
        if self._live_quotes is None:
            raise ValueError("未配置参考行情采集器，无法读取参考行情")
        start_utc = self._to_utc(start_time) if start_time is not None else None
        end_utc = self._to_utc(end_time) if end_time is not None else None
        refs = self._live_quotes.query_series(
            product_code, start_time=start_utc, end_time=end_utc, limit=None, valid_only=True
        )
        quotes = [
            self._reference_to_quote(item, spread_pct=spread_pct)
            for item in refs
            if item.unit in ("CNY/g", "USD/oz") and item.price > 0
        ]
        return [quote for quote in quotes if end_utc is None or self._pit_time(quote) <= end_utc]

    def build_samples(
        self,
        *,
        product_code: str | None = None,
        reference_product_code: str | None = None,
        spread_pct: float = 0.002,
        horizons: list[HoldingPeriod] | None = None,
        exclude_synthetic: bool = True,
    ) -> tuple[list[TrainingSample], Literal["quotes", "reference"], str]:
        """按严格 PIT 因果边界生成扣费净收益标签训练样本。"""
        target_horizons = self._normalize_horizons(horizons)
        resolved_product_code = product_code or self._default_product_code
        series, pit_times, source_mode, effective_code = self._load_source_quotes(
            product_code=resolved_product_code,
            reference_product_code=reference_product_code,
            spread_pct=spread_pct,
            exclude_synthetic=exclude_synthetic,
        )
        if len(series) < 2:
            return [], source_mode, effective_code
        basis_times, basis_prices = (
            self._load_basis_series() if self._is_cny_per_g_instrument(effective_code) else ([], [])
        )
        samples: list[TrainingSample] = []
        source = LightGBMTrainingSource(
            product_code=effective_code,
            reference_spread_pct=spread_pct if source_mode == "reference" else None,
            exclude_synthetic=exclude_synthetic,
        )
        monotonic_pit = all(pit_times[i] >= pit_times[i - 1] for i in range(1, len(pit_times)))
        stream = self._features.create_stream() if monotonic_pit and hasattr(self._features, "create_stream") else None

        for idx, entry_q in enumerate(series):
            as_of = pit_times[idx]
            basis_ref = self._lookup_basis_price(basis_times, basis_prices, as_of)
            exits: dict[HoldingPeriod, tuple[datetime, float]] = {}

            for horizon in target_horizons:
                horizon_hours = self._HORIZON_HOURS[horizon]
                target_end = as_of + timedelta(hours=horizon_hours)
                max_exit_at = target_end + timedelta(hours=max(72, horizon_hours))
                exit_idx = bisect.bisect_left(pit_times, target_end, lo=idx + 1)
                if exit_idx >= len(series):
                    continue
                exit_pit = pit_times[exit_idx]
                if exit_pit > max_exit_at:
                    continue
                exit_q = series[exit_idx]
                net_ret = self._calculator.net_return(entry_ask=entry_q.ask_price, exit_bid=exit_q.bid_price)
                if not math.isfinite(net_ret) or net_ret <= -1.0:
                    continue
                exits[horizon] = (exit_pit, net_ret)

            if stream is not None:
                feats_by_horizon = stream.push_and_extract(
                    entry_q,
                    as_of=as_of,
                    horizons=tuple(exits.keys()),
                    intl_ref_cny=basis_ref,
                )
            elif exits:
                history = series[: idx + 1]
                feats_by_horizon = {
                    horizon: self._features.extract_features(
                        history,
                        intl_ref_cny=basis_ref,
                        as_of=as_of,
                        horizon=horizon,
                    )
                    for horizon in exits
                }
            else:
                continue

            for horizon, (exit_pit, net_ret) in exits.items():
                # 特征与标签统一锚定至 PIT 可用时刻，防止延迟到达报价破坏因果边界
                features = feats_by_horizon[horizon].model_copy(update={"as_of": as_of})
                samples.append(
                    TrainingSample(
                        features=features,
                        horizon=horizon,
                        net_return=round(net_ret, 8),
                        label_end_at=exit_pit,
                        source=source,
                    )
                )

        return samples, source_mode, effective_code

    @staticmethod
    def export_samples_jsonl(samples: list[TrainingSample], output_path: str | Path) -> Path:
        """将构建好的 PIT 样本流式原子导出为 LightGBMAgent 标准 JSONL 格式。"""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.parent / f".{path.name}.tmp_{uuid4().hex[:8]}"
        try:
            with tmp_path.open("w", encoding="utf-8") as stream:
                for sample in samples:
                    stream.write(sample.model_dump_json())
                    stream.write("\n")
            tmp_path.replace(path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return path

    @staticmethod
    def load_samples_jsonl(
        samples_path: str | Path,
        *,
        horizons: list[HoldingPeriod] | None = None,
    ) -> list[TrainingSample]:
        """流式逐行从已导出的 JSONL 文件加载 PIT 训练样本，可选按持仓周期过滤。"""
        path = Path(samples_path)
        if not path.is_file():
            raise ValueError(f"未找到指定的 PIT 样本文件：{path.name}")
        if horizons is not None and not horizons:
            return []
        target_set = set(horizons) if horizons is not None else None
        loaded: list[TrainingSample] = []
        try:
            with path.open("r", encoding="utf-8") as stream:
                for line_no, raw_line in enumerate(stream, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        sample = TrainingSample.model_validate_json(line)
                    except ValidationError as exc:
                        raise ValueError(f"PIT 样本文件 {path.name} 第 {line_no} 行格式无效") from exc
                    if target_set is None or sample.horizon in target_set:
                        loaded.append(sample)
        except UnicodeDecodeError as exc:
            raise ValueError(f"PIT 样本文件 {path.name} 编码无效，请确认 UTF-8 文本格式") from exc
        except OSError as exc:
            raise ValueError(f"读取 PIT 样本文件 {path.name} 失败") from exc
        return loaded

    @staticmethod
    def walk_forward_evaluate(
        samples: list[TrainingSample],
        *,
        n_splits: int = 3,
        confidence_level: float = 0.9,
        num_boost_round: int = 80,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        num_leaves: int = 7,
        min_data_in_leaf: int = 5,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        feature_fraction: float = 1.0,
        bagging_fraction: float = 1.0,
    ) -> tuple[dict[str, list[WalkForwardFoldReport]], dict[str, dict[str, float]]]:
        """执行扩张窗口时间滚动（Walk-Forward）样本外验证，自动清除跨分割点标签。"""
        grouped: dict[HoldingPeriod, list[TrainingSample]] = {}
        for sample in samples:
            grouped.setdefault(sample.horizon, []).append(sample)

        folds_by_horizon: dict[str, list[WalkForwardFoldReport]] = {}
        summary_by_horizon: dict[str, dict[str, float]] = {}

        for horizon, rows in grouped.items():
            ordered = sorted(rows, key=lambda r: r.features.as_of)
            total = len(ordered)
            folds: list[WalkForwardFoldReport] = []
            # 至少预留 80 条样本供初始训练+校准，剩余切分为 n_splits 折样本外测试
            if total >= 90:
                min_train = max(80, int(total * 0.5))
                oos_total = total - min_train
                fold_size = max(1, oos_total // n_splits)

                for fold_idx in range(n_splits):
                    test_start = min_train + fold_idx * fold_size
                    test_end = total if fold_idx == n_splits - 1 else min(total, test_start + fold_size)
                    if test_start >= test_end:
                        break
                    test_rows = ordered[test_start:test_end]
                    test_start_at = test_rows[0].features.as_of
                    train_rows = [row for row in ordered[:test_start] if row.label_end_at < test_start_at]
                    if len(train_rows) < 80:
                        continue

                    try:
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            agent = LightGBMAgent.train(
                                train_rows,
                                tmp_dir,
                                confidence_level=confidence_level,
                                num_boost_round=num_boost_round,
                                learning_rate=learning_rate,
                                max_depth=max_depth,
                                num_leaves=num_leaves,
                                min_data_in_leaf=min_data_in_leaf,
                                reg_alpha=reg_alpha,
                                reg_lambda=reg_lambda,
                                feature_fraction=feature_fraction,
                                bagging_fraction=bagging_fraction,
                            )
                    except ValueError:
                        continue

                    abs_errors: list[float] = []
                    hits: list[float] = []
                    briers: list[float] = []
                    pred_returns: list[float] = []
                    actual_returns: list[float] = []
                    lcb_hits: list[float] = []

                    for row in test_rows:
                        pred = agent.predict(row.features, horizon=horizon)
                        actual = row.net_return
                        abs_errors.append(abs(pred.expected_net_return - actual))
                        hits.append(1.0 if (pred.expected_net_return > 0) == (actual > 0) else 0.0)
                        briers.append((pred.win_probability - (1.0 if actual > 0 else 0.0)) ** 2)
                        pred_returns.append(pred.expected_net_return)
                        actual_returns.append(actual)
                        lcb_hits.append(1.0 if actual >= pred.net_return_lcb else 0.0)

                    folds.append(
                        WalkForwardFoldReport(
                            fold_index=len(folds) + 1,
                            train_count=len(train_rows),
                            test_count=len(test_rows),
                            test_start_at=test_rows[0].features.as_of,
                            test_end_at=test_rows[-1].features.as_of,
                            mae=round(statistics.mean(abs_errors), 6),
                            directional_accuracy=round(statistics.mean(hits), 4),
                            brier_score=round(statistics.mean(briers), 6),
                            mean_predicted_return=round(statistics.mean(pred_returns), 6),
                            mean_actual_return=round(statistics.mean(actual_returns), 6),
                            lcb_coverage=round(statistics.mean(lcb_hits), 4),
                        )
                    )

            folds_by_horizon[horizon.value] = folds
            if folds:
                summary_by_horizon[horizon.value] = {
                    "valid_folds": float(len(folds)),
                    "avg_mae": round(statistics.mean(f.mae for f in folds), 6),
                    "avg_directional_accuracy": round(statistics.mean(f.directional_accuracy for f in folds), 4),
                    "avg_brier_score": round(statistics.mean(f.brier_score for f in folds), 6),
                    "avg_lcb_coverage": round(statistics.mean(f.lcb_coverage for f in folds), 4),
                }

        return folds_by_horizon, summary_by_horizon

    def run_pipeline(
        self,
        *,
        product_code: str | None = None,
        reference_product_code: str | None = None,
        spread_pct: float = 0.002,
        horizons: list[HoldingPeriod] | None = None,
        n_splits: int = 3,
        num_boost_round: int = 80,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        num_leaves: int = 7,
        min_data_in_leaf: int = 5,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        feature_fraction: float = 1.0,
        bagging_fraction: float = 1.0,
        confidence_level: float = 0.9,
        export_samples_path: str | None = None,
        output_model_dir: str | None = None,
        exclude_synthetic: bool = True,
    ) -> TrainingPipelineReport:
        """一键串联 PIT 样本构建、导出、Walk-Forward 样本外验证与最终模型训练。"""
        target_horizons = self._normalize_horizons(horizons)
        samples, source_mode, effective_code = self.build_samples(
            product_code=product_code,
            reference_product_code=reference_product_code,
            spread_pct=spread_pct,
            horizons=target_horizons,
            exclude_synthetic=exclude_synthetic,
        )
        counts = self._count_samples_by_horizon(samples, target_horizons)

        exported_path: str | None = None
        if export_samples_path is not None:
            exported_path = str(self.export_samples_jsonl(samples, export_samples_path))

        folds, oos_summary = self.walk_forward_evaluate(
            samples,
            n_splits=n_splits,
            confidence_level=confidence_level,
            num_boost_round=num_boost_round,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_data_in_leaf=min_data_in_leaf,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            feature_fraction=feature_fraction,
            bagging_fraction=bagging_fraction,
        )

        trained_info: dict[str, object] | None = None
        model_dir_str: str | None = None
        if output_model_dir is not None:
            if not samples:
                raise ValueError("未生成有效 PIT 训练样本，无法训练 LightGBM 模型")
            agent = LightGBMAgent.train(
                samples,
                output_model_dir,
                confidence_level=confidence_level,
                num_boost_round=num_boost_round,
                learning_rate=learning_rate,
                max_depth=max_depth,
                num_leaves=num_leaves,
                min_data_in_leaf=min_data_in_leaf,
                reg_alpha=reg_alpha,
                reg_lambda=reg_lambda,
                feature_fraction=feature_fraction,
                bagging_fraction=bagging_fraction,
            )
            trained_info = agent.get_model_info()
            model_dir_str = str(Path(output_model_dir))

        return TrainingPipelineReport(
            product_code=effective_code,
            source_mode=source_mode,
            horizons=target_horizons,
            sample_counts=counts,
            samples_output_path=exported_path,
            model_output_dir=model_dir_str,
            walk_forward_folds=folds,
            oos_summary=oos_summary,
            trained_model_info=trained_info,
        )

    def build_and_export_samples(
        self,
        *,
        product_code: str | None = None,
        reference_product_code: str | None = None,
        spread_pct: float = 0.002,
        horizons: list[HoldingPeriod] | None = None,
        export_samples_path: str | Path,
        exclude_synthetic: bool = True,
    ) -> LightGBMSamplesReport:
        """单步构建 PIT 训练样本并导出为 JSONL，供下游验证与训练节点复用。"""
        target_horizons = self._normalize_horizons(horizons)
        samples, source_mode, effective_code = self.build_samples(
            product_code=product_code,
            reference_product_code=reference_product_code,
            spread_pct=spread_pct,
            horizons=target_horizons,
            exclude_synthetic=exclude_synthetic,
        )
        counts = self._count_samples_by_horizon(samples, target_horizons)
        exported = self.export_samples_jsonl(samples, export_samples_path)
        return LightGBMSamplesReport(
            product_code=effective_code,
            source_mode=source_mode,
            horizons=target_horizons,
            sample_counts=counts,
            samples_output_path=str(exported),
        )

    def validate_samples(
        self,
        *,
        samples_path: str | Path | None = None,
        product_code: str | None = None,
        reference_product_code: str | None = None,
        spread_pct: float = 0.002,
        horizons: list[HoldingPeriod] | None = None,
        n_splits: int = 3,
        num_boost_round: int = 80,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        num_leaves: int = 7,
        min_data_in_leaf: int = 5,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        feature_fraction: float = 1.0,
        bagging_fraction: float = 1.0,
        confidence_level: float = 0.9,
        exclude_synthetic: bool = True,
    ) -> LightGBMValidateReport:
        """单步执行 Walk-Forward 样本外滚动验证，优先复用上游导出的 JSONL 样本。"""
        target_horizons = self._normalize_horizons(horizons)
        samples, source_mode, effective_code = self._resolve_samples_source(
            samples_path=samples_path,
            product_code=product_code,
            reference_product_code=reference_product_code,
            spread_pct=spread_pct,
            horizons=target_horizons,
            exclude_synthetic=exclude_synthetic,
        )
        if samples_path is not None and not samples:
            raise ValueError("PIT 样本文件为空或不包含目标持仓周期样本")
        counts = self._count_samples_by_horizon(samples, target_horizons)
        folds, oos_summary = self.walk_forward_evaluate(
            samples,
            n_splits=n_splits,
            confidence_level=confidence_level,
            num_boost_round=num_boost_round,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_data_in_leaf=min_data_in_leaf,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            feature_fraction=feature_fraction,
            bagging_fraction=bagging_fraction,
        )
        if not oos_summary:
            raise ValueError(
                "滚动样本外验证未产生有效折次，请延长行情积累周期或确认训练/校准窗口同时包含盈利与亏损样本"
            )
        return LightGBMValidateReport(
            product_code=effective_code,
            source_mode=source_mode,
            horizons=target_horizons,
            sample_counts=counts,
            samples_path=str(samples_path) if samples_path is not None else None,
            walk_forward_folds=folds,
            oos_summary=oos_summary,
        )

    def train_model(
        self,
        *,
        samples_path: str | Path | None = None,
        product_code: str | None = None,
        reference_product_code: str | None = None,
        spread_pct: float = 0.002,
        horizons: list[HoldingPeriod] | None = None,
        num_boost_round: int = 80,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        num_leaves: int = 7,
        min_data_in_leaf: int = 5,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        feature_fraction: float = 1.0,
        bagging_fraction: float = 1.0,
        confidence_level: float = 0.9,
        output_model_dir: str | Path,
        exclude_synthetic: bool = True,
    ) -> LightGBMTrainReport:
        """单步训练最终 LightGBM 模型、执行时间校准并落盘产物。"""
        target_horizons = self._normalize_horizons(horizons)
        samples, source_mode, effective_code = self._resolve_samples_source(
            samples_path=samples_path,
            product_code=product_code,
            reference_product_code=reference_product_code,
            spread_pct=spread_pct,
            horizons=target_horizons,
            exclude_synthetic=exclude_synthetic,
        )
        if not samples:
            raise ValueError("未生成有效 PIT 训练样本，无法训练 LightGBM 模型")
        counts = self._count_samples_by_horizon(samples, target_horizons)
        agent = LightGBMAgent.train(
            samples,
            output_model_dir,
            confidence_level=confidence_level,
            num_boost_round=num_boost_round,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_data_in_leaf=min_data_in_leaf,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            feature_fraction=feature_fraction,
            bagging_fraction=bagging_fraction,
        )
        return LightGBMTrainReport(
            product_code=effective_code,
            source_mode=source_mode,
            horizons=target_horizons,
            sample_counts=counts,
            samples_path=str(samples_path) if samples_path is not None else None,
            model_output_dir=str(Path(output_model_dir)),
            trained_model_info=agent.get_model_info(),
        )
