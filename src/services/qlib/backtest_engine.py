"""Qlib 单标的（Au99.99）滚动样本外阈值择时回测服务。"""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from src.contracts.domains.benchmark import BacktestKLineBar
from src.contracts.domains.market_bar import XAUUSD_PRODUCT
from src.contracts.domains.qlib import (
    QLIB_BARS_PER_HOUR,
    QlibBacktestEquityPoint,
    QlibBacktestSummary,
    QlibBacktestTrade,
    QlibExecutionProfile,
)
from src.contracts.exceptions import QlibDatasetError
from src.contracts.schemas.qlib import QlibBacktestReport, QlibBacktestRequest
from src.services.market.session_calendar import SessionCalendar
from src.services.qlib.pipeline_service import QlibPipelineService


class QlibBacktestEngine:
    """消费严格样本外滚动预测序列，模拟黄金现货/积存金单标的做多/空仓阈值择时回测。"""

    def __init__(self, research: QlibPipelineService, *, calendar: SessionCalendar | None = None) -> None:
        self._research = research
        self._calendar = calendar or SessionCalendar()

    @staticmethod
    def _resolve_execution_profile(request: QlibBacktestRequest) -> QlibExecutionProfile:
        """按标的解析有效执行口径，缺省时为 WG-XAUUSD 采用 reference_spot，显式冲突则拒绝。"""
        if request.instrument == XAUUSD_PRODUCT and request.execution_profile == "gold_accumulation":
            if "execution_profile" in request.model_fields_set:
                raise ValueError(
                    f"标的 {XAUUSD_PRODUCT} 不支持 gold_accumulation 执行口径，请使用 reference_spot 或省略该参数"
                )
            return "reference_spot"
        return request.execution_profile

    @staticmethod
    def _annual_factor(freq: str, execution_profile: QlibExecutionProfile = "gold_accumulation") -> float:
        """根据行情频率与执行规则档位返回年化换算系数。"""
        if freq == "day":
            return 252.0
        bph = float(max(1, QLIB_BARS_PER_HOUR.get(freq, 0)))
        # 积存金每周交易 113.5 小时，全年约 5902 小时；日内周期按每小时根数放大
        if execution_profile == "gold_accumulation":
            return 113.5 * 52.0 * bph
        return 252.0 * 24.0 * bph

    @staticmethod
    def _round_down_grams(grams: float) -> float:
        """按积存金 4 位小数精度向下截断克重，避免浮点超额扣款。"""
        if grams <= 0:
            return 0.0
        return float(Decimal(str(grams)).quantize(Decimal("0.0001"), rounding=ROUND_DOWN))

    @classmethod
    def _compute_summary(
        cls,
        *,
        initial_cash: float,
        equity_curve: list[QlibBacktestEquityPoint],
        trades: list[QlibBacktestTrade],
        round_trip_pnls: list[float],
        total_fees: float,
        freq: str,
        execution_profile: QlibExecutionProfile = "gold_accumulation",
    ) -> QlibBacktestSummary:
        final_equity = equity_curve[-1].strategy_equity if equity_curve else initial_cash
        total_return = (final_equity / initial_cash) - 1.0 if initial_cash > 0 else 0.0
        bench_final = equity_curve[-1].benchmark_equity if equity_curve else initial_cash
        benchmark_return = (bench_final / initial_cash) - 1.0 if initial_cash > 0 else 0.0
        excess_return = total_return - benchmark_return

        n_bars = len(equity_curve)
        ann_factor = cls._annual_factor(freq, execution_profile)
        if n_bars >= 2 and final_equity > 0:
            years = max(n_bars / ann_factor, 1.0 / ann_factor)
            annual_return = (final_equity / initial_cash) ** (1.0 / years) - 1.0
        else:
            annual_return = total_return

        bar_returns: list[float] = []
        peak = initial_cash
        max_drawdown = 0.0
        prev_eq = initial_cash
        for point in equity_curve:
            eq = point.strategy_equity
            if eq > peak:
                peak = eq
            if peak > 0:
                dd = (peak - eq) / peak
                if dd > max_drawdown:
                    max_drawdown = dd
            if prev_eq > 0:
                bar_returns.append((eq / prev_eq) - 1.0)
            prev_eq = eq

        sharpe = 0.0
        if len(bar_returns) >= 2:
            ret_std = statistics.stdev(bar_returns)
            if ret_std > 1e-12:
                sharpe = (statistics.mean(bar_returns) / ret_std) * math.sqrt(ann_factor)

        calmar = (annual_return / max_drawdown) if max_drawdown > 1e-12 else 0.0
        wins = sum(1 for pnl in round_trip_pnls if pnl > 0)
        win_rate = (wins / len(round_trip_pnls)) if round_trip_pnls else 0.0

        return QlibBacktestSummary(
            initial_cash=round(initial_cash, 2),
            final_equity=round(final_equity, 2),
            total_return=round(total_return, 6),
            annual_return=round(annual_return, 6),
            sharpe_ratio=round(sharpe, 4),
            max_drawdown=round(max_drawdown, 6),
            calmar_ratio=round(calmar, 4),
            benchmark_return=round(benchmark_return, 6),
            excess_return=round(excess_return, 6),
            trade_count=len(trades),
            round_trip_count=len(round_trip_pnls),
            win_rate=round(win_rate, 4),
            total_fees=round(total_fees, 4),
            bars_evaluated=n_bars,
        )

    @classmethod
    def simulate_timing(
        cls,
        *,
        oos_predictions: list[tuple[datetime, float, float, float, float]],
        closes_by_dt: dict[datetime, float],
        request: QlibBacktestRequest,
        calendar: SessionCalendar | None = None,
    ) -> tuple[QlibBacktestSummary, list[QlibBacktestTrade], list[QlibBacktestEquityPoint]]:
        """根据样本外预测得分与收盘价序列执行单标的阈值择时仿真（做多/空仓）。"""
        valid_closes = sorted((dt, price) for dt, price in closes_by_dt.items() if math.isfinite(price) and price > 0)
        signals = {dt: (score, lcb) for dt, score, _prob, lcb, _actual in oos_predictions}
        first_signal_idx = next((i for i, (dt, _) in enumerate(valid_closes) if dt in signals), None)
        if first_signal_idx is None:
            raise QlibDatasetError("样本外预测与收盘价无有效对齐区间，无法执行择时回测")

        execution_profile = cls._resolve_execution_profile(request)
        is_gold_acc = execution_profile == "gold_accumulation"
        uses_reference_spread = is_gold_acc or execution_profile == "reference_spot"
        half_spread = request.spread_pct / 2.0 if uses_reference_spread else 0.0
        bar_span = timedelta(minutes=int(request.freq[:-3])) if request.freq.endswith("min") else timedelta(0)
        session_calendar = calendar or (SessionCalendar() if is_gold_acc else None)
        cash = request.initial_cash
        position_grams = 0.0
        entry_cost_total = 0.0
        total_fees = 0.0
        trades: list[QlibBacktestTrade] = []
        round_trip_pnls: list[float] = []
        equity_curve: list[QlibBacktestEquityPoint] = []

        max_gap = timedelta(days=10) if request.freq == "day" else timedelta(hours=6)
        benchmark_grams = 0.0
        benchmark_cash = request.initial_cash
        for idx in range(first_signal_idx, len(valid_closes)):
            dt, price = valid_closes[idx]
            exec_dt = dt + bar_span
            # 收盘后生成的信号仅能在下一根有效 K 线上执行。
            prev_entry = valid_closes[idx - 1] if idx > first_signal_idx else None
            signal = signals.get(prev_entry[0]) if prev_entry is not None else None
            if prev_entry is not None and bar_span and dt - prev_entry[0] > bar_span:
                signal = None
            score, lcb = signal if signal is not None else (0.0, 0.0)
            ask_price = price * (1.0 + half_spread)
            bid_price = price * (1.0 - half_spread)
            if idx == first_signal_idx + 1:
                benchmark_grams = benchmark_cash / (ask_price * (1.0 + request.open_cost))
                benchmark_cash = 0.0

            if prev_entry is not None and prev_entry[1] > 0 and (dt - prev_entry[0]) <= max_gap:
                daily_ret = (price / prev_entry[1]) - 1.0
                limit_up = request.limit_threshold is not None and daily_ret >= request.limit_threshold
                limit_down = request.limit_threshold is not None and daily_ret <= -request.limit_threshold
            else:
                limit_up = False
                limit_down = False

            # 积存金口径在日内周期下按实际成交时刻检查连续交易时段与周末风控禁入窗口
            in_closed_session = (
                is_gold_acc
                and request.freq != "day"
                and session_calendar is not None
                and not session_calendar.is_trading_time(exec_dt)
            )
            in_weekend_window = (
                is_gold_acc
                and request.freq != "day"
                and session_calendar is not None
                and session_calendar.is_in_weekend_risk_window(exec_dt)
            )

            buy_allowed = (
                signal is not None
                and score > request.buy_thresh
                and (not request.use_lcb_gate or lcb > 0.0)
                and not in_closed_session
                and not in_weekend_window
            )
            sell_allowed = signal is not None and score < request.sell_thresh and not in_closed_session

            if position_grams == 0.0 and buy_allowed and not limit_up:
                budget = cash * request.cash_utilization
                cost_per_g = ask_price * (1.0 + request.open_cost)
                if is_gold_acc and request.trade_unit_grams <= 1.0:
                    raw_grams = cls._round_down_grams(budget / cost_per_g) if cost_per_g > 0 else 0.0
                    min_grams = max(1.0, request.trade_unit_grams)
                    grams = raw_grams if raw_grams >= min_grams else 0.0
                else:
                    unit_cost = cost_per_g * request.trade_unit_grams
                    lots = int(budget // unit_cost) if unit_cost > 0 else 0
                    grams = lots * request.trade_unit_grams
                if grams > 0:
                    gross = grams * ask_price
                    fee = gross * request.open_cost
                    total_out = gross + fee
                    if total_out <= cash + 1e-9:
                        cash = max(0.0, cash - total_out)
                        position_grams = grams
                        entry_cost_total = total_out
                        total_fees += fee
                        mark_value = (
                            position_grams * bid_price * (1.0 - request.close_cost)
                            if uses_reference_spread
                            else position_grams * price
                        )
                        equity_after = cash + mark_value
                        trades.append(
                            QlibBacktestTrade(
                                timestamp=exec_dt,
                                signal_at=prev_entry[0] + bar_span if prev_entry is not None else None,
                                action="BUY",
                                price=round(ask_price, 4),
                                grams=round(grams, 4),
                                fee=round(fee, 4),
                                score=round(score, 6),
                                net_return_lcb=round(lcb, 6),
                                cash_after=round(cash, 2),
                                position_grams_after=round(position_grams, 4),
                                equity_after=round(equity_after, 2),
                            )
                        )
            elif position_grams > 0.0 and sell_allowed and not limit_down:
                grams = position_grams
                gross = grams * bid_price
                fee = gross * request.close_cost
                net_in = gross - fee
                cash += net_in
                position_grams = 0.0
                total_fees += fee
                round_trip_pnls.append(net_in - entry_cost_total)
                entry_cost_total = 0.0
                trades.append(
                    QlibBacktestTrade(
                        timestamp=exec_dt,
                        signal_at=prev_entry[0] + bar_span if prev_entry is not None else None,
                        action="SELL",
                        price=round(bid_price, 4),
                        grams=round(grams, 4),
                        fee=round(fee, 4),
                        score=round(score, 6),
                        net_return_lcb=round(lcb, 6),
                        cash_after=round(cash, 2),
                        position_grams_after=0.0,
                        equity_after=round(cash, 2),
                    )
                )

            if uses_reference_spread:
                strategy_equity = cash + position_grams * bid_price * (1.0 - request.close_cost)
                benchmark_equity = benchmark_cash + benchmark_grams * bid_price * (1.0 - request.close_cost)
            else:
                strategy_equity = cash + position_grams * price
                benchmark_equity = benchmark_cash + benchmark_grams * price
            equity_curve.append(
                QlibBacktestEquityPoint(
                    timestamp=exec_dt,
                    close_price=round(price, 4),
                    score=round(signals.get(dt, (0.0, 0.0))[0], 6),
                    position_grams=round(position_grams, 4),
                    strategy_equity=round(strategy_equity, 2),
                    benchmark_equity=round(benchmark_equity, 2),
                )
            )

        summary = cls._compute_summary(
            initial_cash=request.initial_cash,
            equity_curve=equity_curve,
            trades=trades,
            round_trip_pnls=round_trip_pnls,
            total_fees=total_fees,
            freq=request.freq,
            execution_profile=execution_profile,
        )
        return summary, trades, equity_curve

    def run_backtest(
        self,
        request: QlibBacktestRequest,
        *,
        provider_uri_override: Path | None = None,
    ) -> QlibBacktestReport:
        """执行单标的滚动样本外训练与阈值择时回测。"""
        execution_profile = self._resolve_execution_profile(request)
        train_window = request.train_window_bars
        step_bars = request.step_bars
        if request.freq.endswith("min"):
            if "train_window_bars" not in request.model_fields_set:
                train_window = None
            if "step_bars" not in request.model_fields_set:
                step_bars = None
        provider_uri, folds, oos_preds, closes_by_dt, ohlc_by_dt = self._research.run_rolling_predictions(
            source_type=request.source_type,
            provider_uri_override=provider_uri_override,
            provider_uri_raw=request.provider_uri,
            instrument=request.instrument,
            freq=request.freq,
            horizon=request.horizon,
            factor_preset=request.factor_preset,
            label_mode=request.label_mode,
            custom_expressions=request.custom_expressions,
            model_type=request.model_type,
            window_mode=request.window_mode,
            train_window_bars=train_window,
            step_bars=step_bars,
            use_robust_zscore=request.use_robust_zscore,
            n_splits=request.n_splits,
            num_boost_round=request.num_boost_round,
            lgb_learning_rate=request.lgb_learning_rate,
            lgb_max_depth=request.lgb_max_depth,
            lgb_num_leaves=request.lgb_num_leaves,
            lgb_min_data_in_leaf=request.lgb_min_data_in_leaf,
            lgb_reg_alpha=request.lgb_reg_alpha,
            lgb_reg_lambda=request.lgb_reg_lambda,
            lgb_feature_fraction=request.lgb_feature_fraction,
            lgb_bagging_fraction=request.lgb_bagging_fraction,
            ridge_alpha=request.ridge_alpha,
            confidence_level=request.confidence_level,
            spread_pct=request.spread_pct,
            start_time=request.start_time,
            end_time=request.end_time,
        )
        if not oos_preds:
            raise QlibDatasetError(f"品种 {request.instrument} 样本数不足，未能生成有效滚动样本外预测")
        summary, trades, equity_curve = self.simulate_timing(
            oos_predictions=oos_preds,
            closes_by_dt=closes_by_dt,
            request=request,
            calendar=self._calendar,
        )
        kline_bars: list[BacktestKLineBar] = []
        bar_span = timedelta(minutes=int(request.freq[:-3])) if request.freq.endswith("min") else timedelta(0)
        for point in equity_curve:
            ohlc = ohlc_by_dt.get(point.timestamp - bar_span)
            if ohlc is not None:
                o, h, low, c = ohlc
            else:
                o = h = low = c = point.close_price
            kline_bars.append(
                BacktestKLineBar(
                    bar_time=point.timestamp,
                    open_price=round(o, 4),
                    high_price=round(h, 4),
                    low_price=round(low, 4),
                    close_price=round(c, 4),
                )
            )
        return QlibBacktestReport(
            instrument=request.instrument,
            provider_uri=str(provider_uri),
            freq=request.freq,
            horizon=request.horizon,
            factor_preset=request.factor_preset,
            window_mode=request.window_mode,
            execution_profile=execution_profile,
            currency="USD" if execution_profile == "reference_spot" else "CNY",
            quantity_unit="oz" if execution_profile == "reference_spot" else "g",
            summary=summary,
            walk_forward_folds=folds,
            trades=trades,
            equity_curve=equity_curve,
            kline_bars=kline_bars,
        )
