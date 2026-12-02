"""Kronos 多周期 K 线严格样本外 PIT 回测：预测层指标评估与主流程交易层影子仿真。"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from src.agents.kronos import KronosAgent
from src.contracts.domains.benchmark import BacktestKLineBar, BacktestSummary
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.kronos import KronosDatasetManifest, KronosHorizonBacktestMetrics
from src.contracts.domains.market_bar import XAUUSD_PRODUCT
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceProductCatalog
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.exceptions import KronosDatasetError
from src.contracts.schemas.kronos import KronosBacktestReport, KronosBacktestRequest
from src.services.decision.baseline import BaselineEngine
from src.services.decision.decision_engine import DecisionEngine
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_runner import ShadowRunner
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.kronos.trainer import KronosTrainer
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.risk_engine import RiskEngine


class _MappedModel:
    """将主流程影子仿真请求的持有期映射到已训练持有期，直接查预计算表并在非决策步返回中性观望预测。"""

    def __init__(
        self,
        inner: KronosAgent,
        mapping: dict[HoldingPeriod, HoldingPeriod],
        precomputed: dict[tuple[int, HoldingPeriod], ModelPrediction],
        *,
        decision_epochs: set[int] | None = None,
    ) -> None:
        self._inner = inner
        self._mapping = mapping
        self._precomputed = precomputed
        self._decision_epochs = decision_epochs

    def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
        """按映射后的持有期从预计算表输出预测，保留请求持有期标识。"""
        epoch = round(features.as_of.timestamp())
        if self._decision_epochs is not None and epoch not in self._decision_epochs:
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.0,
                net_return_lcb=0.0,
                win_probability=0.5,
                uncertainty=1e-6,
                feature_importance={},
            )
        mapped = self._mapping.get(horizon, horizon)
        pred = self._precomputed.get((epoch, mapped))
        if pred is None:
            raise KronosDatasetError(
                f"影子回测缺少预计算预测：as_of={features.as_of.isoformat()} horizon={mapped.value}"
            )
        return pred.model_copy(update={"horizon": horizon})

    def get_model_info(self) -> dict[str, Any]:
        """返回底层 Kronos 模型元信息。"""
        return self._inner.get_model_info()


class KronosBacktestEngine:
    """在严格晚于校准结束的样本外区间评估 Kronos 预测质量并复用主流程执行交易仿真。"""

    def __init__(
        self,
        builder: KronosDatasetBuilder,
        trainer: KronosTrainer,
        kronos_agent: KronosAgent,
        decision_engine: DecisionEngine,
        risk_engine: RiskEngine,
        fee_rule: FeeRule,
        *,
        agent_factory: Callable[[Path | None], KronosAgent] | None = None,
        execution_delay_seconds: float = 0.0,
    ) -> None:
        self._builder = builder
        self._trainer = trainer
        self._agent = kronos_agent
        self._decision = decision_engine
        self._risk = risk_engine
        self._fee_rule = fee_rule
        self._agent_factory = agent_factory
        self._execution_delay_seconds = max(0.0, execution_delay_seconds)

    @staticmethod
    def _utc(epoch: float) -> datetime:
        return datetime.fromtimestamp(float(epoch), UTC)

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @staticmethod
    def _is_cny_per_g_product(product_code: str) -> bool:
        try:
            return ReferenceProductCatalog.get(product_code).unit == "CNY/g"
        except ValueError:
            return product_code != XAUUSD_PRODUCT

    @staticmethod
    def _to_quotes(
        arrays: dict[str, np.ndarray],
        manifest: KronosDatasetManifest,
        indices: np.ndarray,
        *,
        calendar: SessionCalendar | None = None,
    ) -> list[QuoteRaw]:
        quotes: list[QuoteRaw] = []
        for index in indices:
            idx = int(index)
            at = datetime.fromtimestamp(float(arrays["times"][idx]), UTC)
            tradable = calendar.is_trading_time(at) if calendar is not None else True
            quotes.append(
                QuoteRaw(
                    quote_id=f"kronos_bt_{idx}",
                    source_id="KRONOS_BACKTEST",
                    product_code=manifest.product_code,
                    bid_price=float(arrays["bid"][idx]),
                    ask_price=float(arrays["ask"][idx]),
                    quote_at=at,
                    received_at=at,
                    available_at=at,
                    is_tradable=tradable,
                    is_synthetic=True,
                    quality_state=DataQualityState.NORMAL,
                )
            )
        return quotes

    @staticmethod
    def _to_kline_bars(arrays: dict[str, np.ndarray], indices: np.ndarray) -> list[BacktestKLineBar]:
        bars: list[BacktestKLineBar] = []
        for index in indices:
            idx = int(index)
            at = datetime.fromtimestamp(float(arrays["times"][idx]), UTC)
            open_price = float(arrays["open"][idx])
            high_price = float(arrays["high"][idx])
            low_price = float(arrays["low"][idx])
            close_price = float(arrays["close"][idx])
            if not (math.isfinite(close_price) and close_price > 0):
                continue
            bars.append(
                BacktestKLineBar(
                    bar_time=at,
                    open_price=round(open_price, 4),
                    high_price=round(max(high_price, open_price, close_price), 4),
                    low_price=round(min(low_price, open_price, close_price), 4),
                    close_price=round(close_price, 4),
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

    def _resolve_eval_agent(self, model: KronosAgent) -> KronosAgent:
        checkpoint = model.checkpoint_dir
        if self._agent_factory is not None:
            return self._agent_factory(checkpoint)
        if model.is_available():
            return model.clone_isolated()
        return self._agent.clone_isolated(model_path=checkpoint, manifest=model.manifest)

    def _evaluate_horizon(
        self,
        model: KronosAgent,
        arrays: dict[str, np.ndarray],
        horizon: HoldingPeriod,
        window: tuple[float, float],
        *,
        steps: int,
        precomputed: dict[int, float],
    ) -> KronosHorizonBacktestMetrics | None:
        key = horizon.value
        idx = arrays[f"idx_{key}"]
        label = arrays[f"label_{key}"]
        label_end = arrays[f"label_end_{key}"]
        as_of = arrays["times"][idx]
        keep = (as_of > window[0]) & (label_end <= window[1])
        idx, label = idx[keep], label[keep]
        if len(idx) == 0:
            return None
        raw_preds: list[float] = []
        preds: list[float] = []
        probs: list[float] = []
        lcbs: list[float] = []
        for raw_i in idx:
            raw_ret = precomputed[int(raw_i)]
            raw_preds.append(raw_ret)
            pred = model.calibrate_return(raw_ret, horizon)
            preds.append(pred.expected_net_return)
            probs.append(pred.win_probability)
            lcbs.append(pred.net_return_lcb)
        raw_arr = np.asarray(raw_preds, dtype=np.float64)
        pred_arr = np.asarray(preds, dtype=np.float64)
        actual = label.astype(np.float64)
        closes = arrays["close"]
        actual_gross = (closes[idx + steps] - closes[idx]) / closes[idx]
        ic, rank_ic = self._correlations(pred_arr, actual)
        return KronosHorizonBacktestMetrics(
            horizon=horizon,
            sample_count=len(actual),
            mae=round(float(np.mean(np.abs(pred_arr - actual))), 6),
            directional_accuracy=round(float(np.mean((pred_arr > 0) == (actual > 0))), 4),
            gross_directional_accuracy=round(float(np.mean((raw_arr > 0) == (actual_gross > 0))), 4),
            positive_pred_rate=round(float(np.mean(pred_arr > 0)), 4),
            positive_actual_rate=round(float(np.mean(actual > 0)), 4),
            brier_score=round(float(np.mean((np.asarray(probs) - (actual > 0)) ** 2)), 6),
            lcb_coverage=round(float(np.mean(actual >= np.asarray(lcbs))), 4),
            ic=ic,
            rank_ic=rank_ic,
            mean_predicted_return=round(float(np.mean(pred_arr)), 6),
            mean_actual_return=round(float(np.mean(actual)), 6),
        )

    def _shadow(
        self,
        model: KronosAgent,
        arrays: dict[str, np.ndarray],
        manifest: KronosDatasetManifest,
        oos_indices: np.ndarray,
        decision_indices: np.ndarray,
        request: KronosBacktestRequest,
        *,
        mapping: dict[HoldingPeriod, HoldingPeriod],
        precomputed_by_horizon: dict[HoldingPeriod, dict[int, float]],
    ) -> tuple[BacktestSummary, dict[str, str]]:
        mapped_report = {h.value: m.value for h, m in mapping.items() if h != m}
        decision_epochs = {round(float(arrays["times"][index])) for index in decision_indices}
        precomputed_predictions: dict[tuple[int, HoldingPeriod], ModelPrediction] = {}
        for mapped in dict.fromkeys(mapping.values()):
            ret_map = precomputed_by_horizon[mapped]
            for index in decision_indices:
                idx = int(index)
                epoch = round(float(arrays["times"][idx]))
                precomputed_predictions[(epoch, mapped)] = model.calibrate_return(ret_map[idx], mapped)
        active_epochs = decision_epochs if len(decision_indices) < len(oos_indices) else None
        predictor = ModelPredictor(
            fee_rule=self._fee_rule,
            model=_MappedModel(
                model,
                mapping,
                precomputed_predictions,
                decision_epochs=active_epochs,
            ),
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
            exit_threshold=request.exit_threshold,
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
        kline_bars = self._to_kline_bars(arrays, oos_indices)
        synthetic_count = sum(1 for quote in quotes if quote.is_synthetic)
        summary = BacktestSummary(
            product_code=manifest.product_code,
            quote_count=len(quotes),
            kline_interval=manifest.freq,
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
        request: KronosBacktestRequest,
        *,
        model: KronosAgent,
        dataset_dir: Path,
        run_id: str | None,
    ) -> KronosBacktestReport:
        """执行严格样本外 PIT 回测；回测起始早于或等于校准结束时拒绝。"""
        manifest, arrays = self._builder.load_dataset(dataset_dir)
        for key, label in (
            ("product_code", "标的"),
            ("freq", "周期"),
            ("context_length", "上下文长度"),
            ("spread_pct", "点差"),
            ("buy_fee_rate", "买入费率"),
            ("sell_fee_rate", "卖出费率"),
        ):
            if key in model.manifest and model.manifest[key] != getattr(manifest, key):
                raise KronosDatasetError(f"数据集与模型的{label}不一致，无法回测")
        for horizon in model.horizons:
            steps = manifest.horizon_steps.get(horizon.value)
            if horizon not in manifest.horizons or steps != model.manifest["horizons"][horizon.value]["steps"]:
                raise KronosDatasetError(f"数据集与模型的 {horizon.value} 持有期步数不一致，无法回测")
        need_shadow = self._is_cny_per_g_product(manifest.product_code)
        if need_shadow and (manifest.buy_fee_rate, manifest.sell_fee_rate) != (
            self._fee_rule.buy_fee_rate,
            self._fee_rule.sell_fee_rate,
        ):
            raise KronosDatasetError("数据集费用与影子回测运行时费用不一致")

        calibrated_epoch = model.calibrated_until.timestamp()
        times = arrays["times"]
        req_start_epoch = self._to_utc(request.start_time).timestamp() if request.start_time is not None else None
        if req_start_epoch is not None and req_start_epoch <= calibrated_epoch:
            raise KronosDatasetError("回测起始时间不得早于或等于模型校准结束时间，否则属于样本内回测")
        start_epoch = max(calibrated_epoch, req_start_epoch) if req_start_epoch is not None else calibrated_epoch
        end_epoch = self._to_utc(request.end_time).timestamp() if request.end_time is not None else float(times[-1])
        oos = np.where((times > start_epoch) & (times <= end_epoch))[0]
        if len(oos) < 2:
            raise KronosDatasetError("样本外区间内没有足够的 K 线数据")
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

        precomputed_by_horizon: dict[HoldingPeriod, dict[int, float]] = {}
        if eval_idx_parts and horizons_to_precompute:
            infer_indices = np.unique(np.concatenate(eval_idx_parts))
            eval_agent = self._resolve_eval_agent(model)
            seed = int(model.manifest.get("seed", 42))
            sample_count = int(model.manifest.get("sample_count", 8))
            for horizon in horizons_to_precompute:
                steps = manifest.horizon_steps.get(horizon.value) or self._builder.horizon_steps(horizon, manifest.freq)
                rets = self._trainer.extract_returns(
                    arrays,
                    manifest,
                    infer_indices,
                    steps,
                    agent=eval_agent,
                    seed=seed,
                    sample_count=sample_count,
                )
                precomputed_by_horizon[horizon] = {
                    int(idx): float(val) for idx, val in zip(infer_indices, rets, strict=True)
                }

        metrics: dict[str, KronosHorizonBacktestMetrics] = {}
        for horizon in model.horizons:
            steps = manifest.horizon_steps.get(horizon.value) or self._builder.horizon_steps(horizon, manifest.freq)
            item = self._evaluate_horizon(
                model,
                arrays,
                horizon,
                (start_epoch, end_epoch),
                steps=steps,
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
        return KronosBacktestReport(
            run_id=run_id,
            model_info=model.get_model_info(),
            holdout_start_at=self._utc(max(start_epoch, float(times[oos[0]]))),
            holdout_end_at=self._utc(float(times[oos[-1]])),
            horizon_metrics=metrics,
            mapped_horizons=mapped,
            backtest_summary=summary,
        )
