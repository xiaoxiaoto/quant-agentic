"""Kronos 严格样本外 PIT 回测引擎：预测层评估、TimesFM 基准对照与影子账本交易回放。"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from typing import Any

import numpy as np

from src.agents.kronos import KronosAgent
from src.agents.timesfm import TimesFMAgent
from src.contracts.domains.kronos import KronosCalibratedForecast, KronosPredictionMetrics, KronosTradingMetrics
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import RiskState, TradeDirection
from src.contracts.schemas.kronos import KronosBacktestReport, KronosBacktestRequest
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.kronos.dataset_builder import KronosDatasetBuilder
from src.services.kronos.execution import KronosExecution
from src.services.kronos.market import KronosMarket


class KronosBacktestEngine:
    """在冻结校准结束后按日线时钟执行 Kronos 预测评估与交易层回放。"""

    def __init__(
        self,
        builder: KronosDatasetBuilder,
        market: KronosMarket,
        execution: KronosExecution,
        *,
        timesfm: TimesFMAgent | None = None,
    ) -> None:
        self._builder = builder
        self._market = market
        self._execution = execution
        self._state = market.state
        self._timesfm = timesfm

    @staticmethod
    def _predict(agent: KronosAgent, row: dict[str, Any], seed: int) -> list[float]:
        return agent.forecast(row["inputs"], row["history"], row["target"], seed)

    @staticmethod
    def _error(row: dict[str, Any], prediction: list[float]) -> float:
        return float(
            np.mean([abs(actual[3] - estimate) for actual, estimate in zip(row["labels"], prediction, strict=True)])
        )

    def _actual_return(self, sample: dict[str, Any], quotes: dict[str, Any], *, proxy: bool) -> float | None:
        mode = "proxy" if proxy else "bank"
        first, second = (quotes.get(day, {}).get(mode) for day in sample["target"])
        if proxy:
            if not sample["labels"] and second is None:
                return None
            entry = first["ask_price"] if first else sample["inputs"][-1][3] * 1.001
            exit_ = second["bid_price"] if second else sample["labels"][0][3] * 0.999
        elif first is not None and second is not None:
            entry, exit_ = first["ask_price"], second["bid_price"]
        else:
            return None
        return exit_ * (1 - self._execution.fee.sell_fee_rate) / (entry * (1 + self._execution.fee.buy_fee_rate)) - 1

    def _replay(
        self,
        signals: dict[date, tuple[date, KronosCalibratedForecast]],
        days: list[date],
        execution: str,
        versions: dict[str, list[dict[str, Any]]],
        quotes: dict[str, Any],
        *,
        double_cost: bool = False,
    ) -> dict[str, Any]:
        ledger = ShadowLedger(self._execution.initial_cash, self._execution.fee)
        risk_state = RiskState.NORMAL
        exit_at = None
        peak = equity = self._execution.initial_cash
        baseline_price = None
        last_bid = None
        dca_ledger = ShadowLedger(self._execution.initial_cash, self._execution.fee)
        buy_hold = ShadowLedger(self._execution.initial_cash, self._execution.fee)
        drawdown = turnover = fees = 0.0
        fills: list[dict[str, Any]] = []
        equity_curve: list[dict[str, Any]] = []
        reasons: Counter[str] = Counter()
        covered = round_trips = 0
        prior_sessions = self._market.sessions(days[0] - timedelta(days=30), days[0]) if days else []
        preceding: list[date | None] = [prior_sessions[-2] if len(prior_sessions) > 1 else None, *days]
        for index, day in enumerate(days):
            end = self._market.at(day, "execution_end")
            raw = quotes.get(day.isoformat(), {}).get(execution)
            quote = QuoteRaw.model_validate(raw) if raw else None
            if quote is None and execution == "proxy":
                prior = preceding[index]
                bar = self._market.input_as_of(versions, prior, end, proxy=True) if prior else None
                if bar:
                    price = bar["values"][3]
                    quote = QuoteRaw(
                        quote_id=f"proxy_sge_previous_close_{day}",
                        source_id="PROXY_SGE_PREVIOUS_CLOSE",
                        quote_at=end,
                        received_at=end,
                        available_at=end,
                        is_tradable=True,
                        is_synthetic=True,
                        bid_price=price * 0.999,
                        ask_price=price * 1.001,
                    )
            if quote is None:
                reasons["NO_ELIGIBLE_QUOTE"] += 1
                continue
            covered += 1
            last_bid = quote.bid_price
            for account, due in ((buy_hold, baseline_price is None), (dca_ledger, index % 5 == 0)):
                if due:
                    decision, _, _ = self._execution.authorize(
                        account,
                        quote,
                        TradeDirection.BUY,
                        f"base-{day}",
                        end,
                        RiskState.NORMAL,
                    )
                    fill = self._execution.simulate(decision, quote, double_cost=double_cost)
                    if fill is not None and self._execution.affordable(account, fill):
                        self._execution.book(account, fill)
                        if account is buy_hold:
                            baseline_price = quote.ask_price
            inventory = ledger.take_snapshot().gold_total_g
            direction = None
            if inventory > 0 and exit_at is not None and day >= exit_at:
                direction = TradeDirection.SELL
            elif inventory == 0 and day in signals and signals[day][1].prediction.net_return_lcb > 0:
                direction = TradeDirection.BUY
            elif day not in signals:
                reasons["NO_DAILY_SIGNAL"] += 1
            if direction is not None:
                decision, risk_state, violations = self._execution.authorize(
                    ledger,
                    quote,
                    direction,
                    f"bt-{day}-{direction.value}",
                    end,
                    risk_state,
                )
                reasons.update(violations)
                fill = self._execution.simulate(decision, quote, double_cost=double_cost)
                if fill is not None and self._execution.affordable(ledger, fill):
                    self._execution.book(ledger, fill)
                    fills.append(fill)
                    fees += fill["fee"]
                    turnover += fill["price"] * fill["grams"]
                    if direction == TradeDirection.BUY:
                        exit_at = signals[day][0]
                    else:
                        exit_at = None
                        round_trips += 1
                elif not violations:
                    reasons["RFQ_REJECTED"] += 1
            equity = ledger.get_total_equity(quote.bid_price)
            peak = max(peak, equity)
            drawdown = max(drawdown, (peak - equity) / peak)
            equity_curve.append({"day": day.isoformat(), "equity": equity})
        cash = self._execution.initial_cash
        return {
            "trading_days": len(days),
            "covered_windows": covered,
            "coverage": covered / max(1, len(days)),
            "round_trips": round_trips,
            "net_return": equity / cash - 1,
            "max_drawdown": drawdown,
            "turnover_cny": turnover,
            "fees_cny": fees,
            "risk_state": risk_state.value,
            "fills": fills,
            "equity_curve": equity_curve,
            "reasons": dict(reasons),
            "baselines": {
                "cash": 0.0,
                "buy_hold": buy_hold.get_total_equity(last_bid) / cash - 1 if last_bid else 0.0,
                "dca": dca_ledger.get_total_equity(last_bid) / cash - 1 if last_bid else 0.0,
            },
        }

    @staticmethod
    def calibrate_forecast(prices: list[float], fit: dict[str, Any], version: str) -> KronosCalibratedForecast | None:
        """把两步价格路径变换为可审计的预期净收益及盈利概率。"""
        return KronosAgent.calibrate_forecast(prices, fit, version)

    def run(
        self,
        request: KronosBacktestRequest,
        *,
        manifest: dict[str, Any],
        agent: KronosAgent,
        baseline: KronosAgent,
    ) -> KronosBacktestReport:
        """在冻结校准结束后按日线时钟执行预测和交易回放。"""
        data = self._builder.load_dataset(request.dataset_dir or manifest["dataset_dir"])
        if data["manifest"]["dataset_id"] != manifest["dataset_id"]:
            raise ValueError("Kronos 回测数据集与实验不一致")
        start = request.start_date or date.fromisoformat(manifest["holdout_start"])
        if start <= date.fromisoformat(manifest["calibrated_until"]):
            raise ValueError("回测起点必须晚于 Kronos 校准结束交易日")
        end = request.end_date or date.fromisoformat(data["manifest"]["end_date"])
        if end < start or end.isoformat() > data["manifest"]["end_date"]:
            raise ValueError("回测日期必须在数据集结束日期内，且开始日期不得晚于结束日期")
        proxy = request.execution == "proxy"
        config = manifest["config"]
        fit = manifest["proxy_calibration" if proxy else "bank_calibration"]
        samples = [
            row
            for row in self._builder.build_samples(data, config["lookback"], proxy=proxy, require_labels=False)
            if start.isoformat() <= row["day"] and row["target"][-1] <= end.isoformat()
        ]
        signals: dict[date, tuple[date, KronosCalibratedForecast]] = {}
        mae: list[float] = []
        baseline_mae: list[float] = []
        correct: list[bool] = []
        calibration_errors: list[float] = []
        lcb_coverage: list[bool] = []
        quotes = data.get("quotes", {})
        for row in samples:
            prices = self._predict(agent, row, config["seed"])
            base = prices if agent is baseline else self._predict(baseline, row, config["seed"])
            if row["labels"]:
                mae.append(self._error(row, prices))
                baseline_mae.append(self._error(row, base))
                correct.append((prices[1] > prices[0]) == (row["labels"][1][3] > row["labels"][0][3]))
            forecast = self.calibrate_forecast(prices, fit, manifest["run_id"])
            if forecast is not None:
                entry, exit_ = (date.fromisoformat(raw) for raw in row["target"])
                signals[entry] = (exit_, forecast)
                actual = self._actual_return(row, quotes, proxy=proxy)
                if actual is not None:
                    calibration_errors.append((forecast.prediction.win_probability - float(actual > 0)) ** 2)
                    lcb_coverage.append(actual >= forecast.prediction.net_return_lcb)
        timesfm_mae = None
        timesfm_status = "DISABLED"
        if self._timesfm is not None and mae:
            labeled = [row for row in samples if row["labels"]]
            contexts = [np.asarray([value[3] for value in row["inputs"]], dtype=np.float32) for row in labeled]
            try:
                isolated = self._timesfm.clone_isolated()
                first = isolated.predict_multifactor_batch(contexts, 1)
                second = isolated.predict_multifactor_batch(contexts, 2)
                timesfm_mae = float(
                    np.mean(
                        [
                            self._error(
                                row,
                                [
                                    float(series[-1]) * (1 + a.point_return),
                                    float(series[-1]) * (1 + b.point_return),
                                ],
                            )
                            for row, series, a, b in zip(labeled, contexts, first, second, strict=True)
                        ]
                    )
                )
                timesfm_status = "OK"
            except (RuntimeError, ValueError, OSError, ImportError) as exc:
                timesfm_status = f"UNAVAILABLE:{type(exc).__name__}"
        days = self._market.sessions(start, end)
        result = self._replay(signals, days, request.execution, data["versions"], quotes)
        stress = self._replay(signals, days, request.execution, data["versions"], quotes, double_cost=True)
        report: dict[str, Any] = {
            "run_id": manifest["run_id"],
            "dataset_id": manifest["dataset_id"],
            "validation_level": "V0" if proxy else "V1",
            "prediction": {
                "samples": len(samples),
                "mae": float(np.mean(mae)) if mae else None,
                "zero_shot_mae": float(np.mean(baseline_mae)) if baseline_mae else None,
                "direction_accuracy": float(np.mean(correct)) if correct else None,
                "calibration_samples": fit["sample_count"],
                "calibration_eval_samples": len(calibration_errors),
                "win_probability_brier": float(np.mean(calibration_errors)) if calibration_errors else None,
                "lcb_coverage": float(np.mean(lcb_coverage)) if lcb_coverage else None,
                "labeled_samples": len(mae),
                "timesfm_mae": timesfm_mae,
                "timesfm_status": timesfm_status,
            },
            "trading": result,
            "double_cost_net_return": stress["net_return"],
            "passed": bool(samples)
            if proxy
            else (
                bool(fit.get("eligible"))
                and manifest["eligible_candidate"]
                and len(days) >= 60
                and result["coverage"] >= 0.9
                and result["round_trips"] >= 10
                and result["net_return"] > 0
                and stress["net_return"] >= 0
                and result["risk_state"] == RiskState.NORMAL.value
            ),
        }
        self._state.put("backtest", f"{manifest['run_id']}:{request.execution}", report, replace=True)
        return KronosBacktestReport(
            run_id=report["run_id"],
            dataset_id=report["dataset_id"],
            validation_level=report["validation_level"],
            prediction=KronosPredictionMetrics.model_validate(report["prediction"]),
            trading=KronosTradingMetrics.model_validate(report["trading"]),
            double_cost_net_return=report["double_cost_net_return"],
            passed=report["passed"],
        )
