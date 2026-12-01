"""TimesFM 多因子严格样本外 PIT 回测：预测层指标评估与交易层影子仿真。"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from src.agents.timesfm import TimesFMAgent
from src.agents.timesfm_multifactor import TimesFMMultiFactorAgent
from src.contracts.domains.benchmark import BacktestKLineBar, BacktestSummary
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.market_bar import XAUUSD_PRODUCT
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceProductCatalog
from src.contracts.domains.timesfm_multifactor import (
    TimesFMDatasetManifest,
    TimesFMForecastDistribution,
    TimesFMHorizonBacktestMetrics,
)
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.exceptions import TimesFMDatasetError
from src.contracts.schemas.timesfm_multifactor import TimesFMBacktestReport, TimesFMBacktestRequest
from src.services.decision.baseline import BaselineEngine
from src.services.decision.decision_engine import DecisionEngine
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_runner import ShadowRunner
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.risk_engine import RiskEngine
from src.services.timesfm.dataset_builder import TimesFMDatasetBuilder
from src.services.timesfm.trainer import TimesFMTrainer


class _PrecomputedDistributions:
    """按决策时点与持有期保存批量因果预计算的 TimesFM 分布特征。"""

    def __init__(self) -> None:
        self._store: dict[tuple[int, str], TimesFMForecastDistribution] = {}

    def put(self, epoch: float, horizon: HoldingPeriod, dist: TimesFMForecastDistribution) -> None:
        """登记某决策时点的分布特征。"""
        self._store[(round(epoch), horizon.value)] = dist

    def get_cached_distribution(self, as_of: datetime, horizon: HoldingPeriod) -> TimesFMForecastDistribution | None:
        """返回与决策时点对齐的分布特征。"""
        return self._store.get((round(as_of.timestamp()), horizon.value))


class _MappedModel:
    """将影子仿真请求的持有期映射到已训练持有期，并还原预测结果上的持有期标识。"""

    def __init__(
        self,
        inner: TimesFMMultiFactorAgent,
        mapping: dict[HoldingPeriod, HoldingPeriod],
        *,
        decision_epochs: set[int] | None = None,
    ) -> None:
        self._inner = inner
        self._mapping = mapping
        self._decision_epochs = decision_epochs

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        """以映射后的持有期预测，并保留调用方请求的持有期；非决策步返回中性观望预测。"""
        if self._decision_epochs is not None and round(features.as_of.timestamp()) not in self._decision_epochs:
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.0,
                net_return_lcb=0.0,
                win_probability=0.5,
                uncertainty=1e-6,
                feature_importance={},
            )
        mapped = self._mapping.get(horizon, horizon)
        return self._inner.predict(features, mapped).model_copy(update={"horizon": horizon})

    def get_model_info(self) -> dict[str, Any]:
        """返回内部模型元信息。"""
        return self._inner.get_model_info()


class TimesFMBacktestEngine:
    """在严格晚于校准结束的样本外区间评估 TimesFM 多因子模型的预测质量与交易表现。"""

    def __init__(
        self,
        builder: TimesFMDatasetBuilder,
        trainer: TimesFMTrainer,
        timesfm_agent: TimesFMAgent,
        decision_engine: DecisionEngine,
        risk_engine: RiskEngine,
        fee_rule: FeeRule,
        *,
        agent_factory: Callable[[str | None], TimesFMAgent] | None = None,
        execution_delay_seconds: float = 0.0,
    ) -> None:
        self._builder = builder
        self._trainer = trainer
        self._agent = timesfm_agent
        self._decision = decision_engine
        self._risk = risk_engine
        self._fee_rule = fee_rule
        self._agent_factory = agent_factory
        self._execution_delay_seconds = max(0.0, execution_delay_seconds)

    def _resolve_eval_agent(self, checkpoint_dir: Path | None) -> TimesFMAgent:
        """回测使用微调权重时构造隔离实例，避免修改全局共享 TimesFMAgent。"""
        if checkpoint_dir is None:
            return self._agent
        if self._agent_factory is not None:
            return self._agent_factory(str(checkpoint_dir))
        return self._agent.clone_isolated(checkpoint_path=str(checkpoint_dir))

    @staticmethod
    def _utc(epoch: float) -> datetime:
        return datetime.fromtimestamp(float(epoch), UTC)

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将时间对象归一化为 UTC，避免无时区时间戳按本地时区解释。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _is_cny_per_g_product(product_code: str) -> bool:
        """判断标的是否为人民币/克计价，避免 USD/oz 等外盘单位直接进入 CNY/g 积存金交易仿真。"""
        try:
            return ReferenceProductCatalog.get(product_code).unit == "CNY/g"
        except ValueError:
            return product_code != XAUUSD_PRODUCT

    @staticmethod
    def _to_quotes(
        arrays: dict[str, np.ndarray],
        manifest: TimesFMDatasetManifest,
        indices: np.ndarray,
        *,
        calendar: SessionCalendar | None = None,
    ) -> list[QuoteRaw]:
        synthetic = manifest.source_mode != "quotes"
        quotes: list[QuoteRaw] = []
        for index in indices:
            at = datetime.fromtimestamp(float(arrays["times"][index]), UTC)
            tradable = calendar.is_trading_time(at) if calendar is not None else True
            quotes.append(
                QuoteRaw(
                    quote_id=f"tfm_bt_{int(index)}",
                    source_id="TFM_BACKTEST",
                    product_code=manifest.product_code,
                    bid_price=float(arrays["bid"][index]),
                    ask_price=float(arrays["ask"][index]),
                    quote_at=at,
                    received_at=at,
                    available_at=at,
                    is_tradable=tradable,
                    is_synthetic=synthetic,
                    quality_state=DataQualityState.NORMAL,
                )
            )
        return quotes

    @staticmethod
    def _to_kline_bars(arrays: dict[str, np.ndarray], indices: np.ndarray) -> list[BacktestKLineBar]:
        """从多因子数据集数组中提取样本外区间对应的 OHLC K 线序列。"""
        bars: list[BacktestKLineBar] = []
        has_ohlc = all(key in arrays for key in ("open", "high", "low", "close"))
        for index in indices:
            idx = int(index)
            at = datetime.fromtimestamp(float(arrays["times"][idx]), UTC)
            if has_ohlc:
                o = float(arrays["open"][idx])
                h = float(arrays["high"][idx])
                low = float(arrays["low"][idx])
                c = float(arrays["close"][idx])
            else:
                mid = (float(arrays["bid"][idx]) + float(arrays["ask"][idx])) / 2.0
                o = h = low = c = mid
            if not (math.isfinite(c) and c > 0):
                continue
            o = o if math.isfinite(o) and o > 0 else c
            h = max(h if math.isfinite(h) and h > 0 else c, o, c)
            low = min(low if math.isfinite(low) and low > 0 else c, o, c)
            bars.append(
                BacktestKLineBar(
                    bar_time=at,
                    open_price=round(o, 4),
                    high_price=round(h, 4),
                    low_price=round(low, 4),
                    close_price=round(c, 4),
                )
            )
        return bars

    @staticmethod
    def _correlations(pred: np.ndarray, actual: np.ndarray) -> tuple[float | None, float | None]:
        if len(pred) < 3 or float(np.std(pred)) < 1e-15 or float(np.std(actual)) < 1e-15:
            return None, None
        ic = float(np.corrcoef(pred, actual)[0, 1])
        rank = float(getattr(spearmanr(pred, actual), "statistic", float("nan")))
        return (ic if math.isfinite(ic) else None, rank if math.isfinite(rank) else None)

    def _evaluate_horizon(
        self,
        model: TimesFMMultiFactorAgent,
        arrays: dict[str, np.ndarray],
        manifest: TimesFMDatasetManifest,
        horizon: HoldingPeriod,
        window: tuple[float, float],
        *,
        precomputed: dict[int, np.ndarray],
    ) -> TimesFMHorizonBacktestMetrics | None:
        key = horizon.value
        idx = arrays[f"idx_{key}"]
        label = arrays[f"label_{key}"]
        label_end = arrays[f"label_end_{key}"]
        as_of = arrays["times"][idx]
        keep = (as_of > window[0]) & (label_end <= window[1])
        idx, label, as_of = idx[keep], label[keep], as_of[keep]
        if len(idx) == 0:
            return None
        dist = np.vstack([precomputed[int(i)] for i in idx])
        x = np.hstack([dist, arrays["tabular"][idx]])
        names = list(TimesFMMultiFactorAgent.DIST_FEATURE_NAMES) + list(manifest.tabular_factors)
        preds: list[float] = []
        probs: list[float] = []
        lcbs: list[float] = []
        for row, stamp in zip(x, as_of, strict=True):
            result = model.predict_from_factors(
                {name: (None if np.isnan(value) else float(value)) for name, value in zip(names, row, strict=True)},
                horizon,
                as_of=self._utc(float(stamp)),
            )
            preds.append(result.expected_net_return)
            probs.append(result.win_probability)
            lcbs.append(result.net_return_lcb)
        pred_arr = np.asarray(preds)
        actual = label.astype(np.float64)
        ic, rank_ic = self._correlations(pred_arr, actual)
        return TimesFMHorizonBacktestMetrics(
            horizon=horizon,
            sample_count=len(actual),
            mae=round(float(np.mean(np.abs(pred_arr - actual))), 6),
            directional_accuracy=round(float(np.mean((pred_arr > 0) == (actual > 0))), 4),
            brier_score=round(float(np.mean((np.asarray(probs) - (actual > 0)) ** 2)), 6),
            lcb_coverage=round(float(np.mean(actual >= np.asarray(lcbs))), 4),
            ic=ic,
            rank_ic=rank_ic,
            mean_predicted_return=round(float(np.mean(pred_arr)), 6),
            mean_actual_return=round(float(np.mean(actual)), 6),
        )

    def _shadow(
        self,
        model: TimesFMMultiFactorAgent,
        arrays: dict[str, np.ndarray],
        manifest: TimesFMDatasetManifest,
        oos_indices: np.ndarray,
        decision_indices: np.ndarray,
        request: TimesFMBacktestRequest,
        *,
        mapping: dict[HoldingPeriod, HoldingPeriod],
        precomputed_by_horizon: dict[HoldingPeriod, dict[int, np.ndarray]],
    ) -> tuple[BacktestSummary, dict[str, str]]:
        mapped_report = {h.value: m.value for h, m in mapping.items() if h != m}
        provider = _PrecomputedDistributions()
        decision_epochs = {round(float(arrays["times"][index])) for index in decision_indices}
        for mapped in dict.fromkeys(mapping.values()):
            dist_map = precomputed_by_horizon[mapped]
            for index in decision_indices:
                row = dist_map[int(index)]
                provider.put(
                    float(arrays["times"][index]),
                    mapped,
                    TimesFMForecastDistribution(
                        point_return=float(row[0]),
                        q10_return=float(row[1]),
                        q90_return=float(row[2]),
                        iqr_return=float(row[3]),
                        path_mean_return=float(row[4]),
                        path_min_return=float(row[5]),
                        skew=float(row[6]),
                    ),
                )
        bound_model = TimesFMMultiFactorAgent(model.model_dir, timesfm_agent=provider)
        active_epochs = decision_epochs if len(decision_indices) < len(oos_indices) else None
        predictor = ModelPredictor(
            fee_rule=self._fee_rule,
            model=_MappedModel(bound_model, mapping, decision_epochs=active_epochs),
        )
        warmup_start = max(0, int(oos_indices[0]) - manifest.context_length)
        warmup = self._to_quotes(
            arrays,
            manifest,
            np.arange(warmup_start, int(oos_indices[0])),
            calendar=self._builder.calendar,
        )
        decision_engine = self._decision.for_backtest(
            edge_threshold=request.edge_threshold,
            use_lcb_gate=request.use_lcb_gate,
            apply_news_risk=request.apply_news_risk,
        )
        runner = ShadowRunner(
            initial_cash=request.initial_cash,
            feature_engine=FeatureEngine(calendar=self._builder.calendar).with_warmup(warmup),
            predictor=predictor,
            decision_engine=decision_engine,
            risk_engine=self._risk,
            rfq_engine=RFQExecutionEngine(fee_rule=self._fee_rule),
            fee_rule=self._fee_rule,
            execution_delay_seconds=self._execution_delay_seconds,
        )
        # 特征流与被动基准始终消费完整连续样本外序列，仅在决策步触发模型调仓，避免尺度与定投步长失真
        quotes = self._to_quotes(arrays, manifest, oos_indices, calendar=self._builder.calendar)
        shadow = runner.run_shadow_simulation(quotes=quotes, trade_grams_per_order=request.trade_grams_per_order)
        baseline = BaselineEngine(
            initial_cash=request.initial_cash,
            fee_rule=self._fee_rule,
            calendar=self._builder.calendar,
        ).compare_all(quotes=quotes, dca_step_interval=request.dca_step_interval)
        by_name = {item.strategy_name: item for item in baseline.metrics}
        bh = by_name.get("BUY_AND_HOLD")
        dca = by_name.get("DCA")
        kline_interval = "m60" if manifest.freq == "1h" else manifest.freq
        kline_bars = self._to_kline_bars(arrays, oos_indices)
        synthetic_count = sum(1 for quote in quotes if quote.is_synthetic)
        summary = BacktestSummary(
            product_code=manifest.product_code,
            quote_count=len(quotes),
            kline_interval=kline_interval,
            kline_bars=kline_bars,
            shadow_report=shadow,
            baseline_report=baseline,
            excess_return_vs_buy_and_hold=round(shadow.total_return_pct - bh.total_return_pct, 6) if bh else None,
            excess_return_vs_dca=round(shadow.total_return_pct - dca.total_return_pct, 6) if dca else None,
            is_proxy_cost_backtest=synthetic_count > 0,
            synthetic_quote_count=synthetic_count,
        )
        return summary, mapped_report

    def run(
        self,
        request: TimesFMBacktestRequest,
        *,
        model: TimesFMMultiFactorAgent,
        dataset_dir: Path,
        run_id: str | None,
    ) -> TimesFMBacktestReport:
        """执行严格样本外回测；回测区间若不晚于模型校准结束则拒绝。"""
        manifest, arrays = self._builder.load_dataset(dataset_dir)
        expected = list(TimesFMMultiFactorAgent.DIST_FEATURE_NAMES) + list(manifest.tabular_factors)
        if list(model.manifest["features"]) != expected:
            raise TimesFMDatasetError("数据集因子与模型特征清单不一致，无法回测")
        for key, label in (
            ("product_code", "标的"),
            ("source_mode", "行情来源"),
            ("freq", "频率"),
            ("factor_preset", "因子组合"),
            ("context_length", "上下文长度"),
            ("spread_pct", "点差"),
            ("buy_fee_rate", "买入费率"),
            ("sell_fee_rate", "卖出费率"),
        ):
            if key in model.manifest and model.manifest[key] != getattr(manifest, key):
                raise TimesFMDatasetError(f"数据集与模型的{label}不一致，无法回测")
        for horizon in model.horizons:
            steps = manifest.horizon_steps.get(horizon.value)
            if horizon not in manifest.horizons or steps != model.manifest["horizons"][horizon.value]["steps"]:
                raise TimesFMDatasetError(f"数据集与模型的 {horizon.value} 持有期步数不一致，无法回测")
        need_shadow = self._is_cny_per_g_product(manifest.product_code)
        if need_shadow and (manifest.buy_fee_rate, manifest.sell_fee_rate) != (
            self._fee_rule.buy_fee_rate,
            self._fee_rule.sell_fee_rate,
        ):
            raise TimesFMDatasetError("数据集费用与影子回测运行时费用不一致")
        calibrated_epoch = self._to_utc(model.calibrated_until).timestamp()
        times = arrays["times"]
        req_start_epoch = self._to_utc(request.start_time).timestamp() if request.start_time is not None else None
        if req_start_epoch is not None and req_start_epoch <= calibrated_epoch:
            raise TimesFMDatasetError("回测起始时间不得早于或等于模型校准结束时间，否则属于样本内回测")
        start_epoch = max(calibrated_epoch, req_start_epoch) if req_start_epoch is not None else calibrated_epoch
        end_epoch = self._to_utc(request.end_time).timestamp() if request.end_time is not None else float(times[-1])
        oos = np.where((times > start_epoch) & (times <= end_epoch))[0]
        if len(oos) < 2:
            raise TimesFMDatasetError("样本外区间内没有足够的行情数据")
        # 遵循数据集采样步长选择高频样本外决策点并显式包含期末索引，同时保持回放与基准使用完整连续序列
        step = max(1, int(manifest.stride))
        if step > 1 and len(oos) > 2:
            decision_oos = oos[::step]
            if decision_oos[-1] != oos[-1]:
                decision_oos = np.append(decision_oos, oos[-1])
        else:
            decision_oos = oos
        eval_idx_parts: list[np.ndarray] = [decision_oos] if need_shadow else []
        eval_horizons: list[HoldingPeriod] = []
        for horizon in model.horizons:
            key = horizon.value
            h_idx = arrays[f"idx_{key}"]
            h_as_of = arrays["times"][h_idx]
            h_end = arrays[f"label_end_{key}"]
            keep = (h_as_of > start_epoch) & (h_end <= end_epoch)
            if np.any(keep):
                eval_idx_parts.append(h_idx[keep])
                eval_horizons.append(horizon)

        mapping: dict[HoldingPeriod, HoldingPeriod] = {}
        if need_shadow:
            trained = model.horizons
            required = (HoldingPeriod.W1, HoldingPeriod.D1)
            primary = HoldingPeriod.W1 if HoldingPeriod.W1 in trained else trained[0]
            mapping = {h: (h if h in trained else primary) for h in required}
        horizons_to_precompute = list(dict.fromkeys([*eval_horizons, *mapping.values()]))
        # 同一样本外区间仅执行一次 TimesFM 批量推理，供预测指标评估与影子回测共享。
        precomputed_by_horizon: dict[HoldingPeriod, dict[int, np.ndarray]] = {}
        if eval_idx_parts and horizons_to_precompute:
            infer_indices = np.unique(np.concatenate(eval_idx_parts))
            use_covariates = bool(model.manifest.get("use_covariates", True))
            eval_agent = self._resolve_eval_agent(model.checkpoint_dir)
            for horizon in horizons_to_precompute:
                steps = manifest.horizon_steps.get(horizon.value) or self._builder.horizon_steps(horizon, manifest.freq)
                dists = self._trainer.extract_distributions(
                    arrays,
                    manifest,
                    infer_indices,
                    steps,
                    use_covariates=use_covariates,
                    batch_size=request.batch_size,
                    agent=eval_agent,
                )
                precomputed_by_horizon[horizon] = {int(idx): row for idx, row in zip(infer_indices, dists, strict=True)}

        metrics: dict[str, TimesFMHorizonBacktestMetrics] = {}
        for horizon in model.horizons:
            item = self._evaluate_horizon(
                model,
                arrays,
                manifest,
                horizon,
                (start_epoch, end_epoch),
                precomputed=precomputed_by_horizon.get(horizon, {}),
            )
            if item is not None:
                metrics[horizon.value] = item
        summary: BacktestSummary | None = None
        mapped: dict[str, str] = {}
        if need_shadow:
            summary, mapped = self._shadow(
                model,
                arrays,
                manifest,
                oos,
                decision_oos,
                request,
                mapping=mapping,
                precomputed_by_horizon=precomputed_by_horizon,
            )
        return TimesFMBacktestReport(
            run_id=run_id,
            model_info=model.get_model_info(),
            holdout_start_at=self._utc(max(start_epoch, float(times[oos[0]]))),
            holdout_end_at=self._utc(float(times[oos[-1]])),
            horizon_metrics=metrics,
            mapped_horizons=mapped,
            backtest_summary=summary,
        )
