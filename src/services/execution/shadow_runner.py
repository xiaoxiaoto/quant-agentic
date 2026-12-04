"""影子运行与消融验证仿真服务。

驱动行情流式回放，串联特征工程、模型预测、元决策、独立风控与 RFQ 成交模型。
核算净值曲线、最大回撤、交易成本与夏普比率。
"""

import bisect
import math
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from src.commons.logging import LogManager
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.benchmark import BacktestTradeRecord, ShadowRunReport
from src.contracts.domains.decision import Decision
from src.contracts.domains.execution import RFQRequest
from src.contracts.domains.feature import FeatureSet
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, DecisionAction, HoldingPeriod, RiskState, TradeDirection
from src.services.decision.cost_calculator import CostCalculator
from src.services.decision.decision_engine import DecisionEngine
from src.services.decision.strategy_evaluation import StrategyEvaluationService
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.feature_engine import FeatureEngine, ModelContextUnavailableError
from src.services.prediction.predictor import ModelPredictor
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)


@dataclass(slots=True)
class _PendingExecutionOrder:
    """延迟执行待成交挂单上下文。"""

    order_index: int
    request: RFQRequest
    reserved_cash: float = 0.0
    reserved_gold_g: float = 0.0


@LogManager.trace_class
class ShadowRunner:
    """全链路影子运行仿真引擎。"""

    def __init__(
        self,
        initial_cash: float = 100000.0,
        feature_engine: FeatureEngine | None = None,
        predictor: ModelPredictor | None = None,
        decision_engine: DecisionEngine | None = None,
        risk_engine: RiskEngine | None = None,
        rfq_engine: RFQExecutionEngine | None = None,
        fee_rule: FeeRule | None = None,
        execution_delay_seconds: float = 0.0,
        *,
        strategy_eval: StrategyEvaluationService | None = None,
        basis_series: tuple[list[datetime], list[float]] | None = None,
        portfolio_max_gold_exposure_pct: float = 0.60,
    ) -> None:
        if not math.isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("初始资金必须为正且有限")
        if not math.isfinite(execution_delay_seconds) or execution_delay_seconds < 0:
            raise ValueError("执行延迟秒数必须为非负有限值")
        self._initial_cash = initial_cash
        self._fee_rule = fee_rule or FeeRule()
        self._calculator = CostCalculator(self._fee_rule)
        self._features = feature_engine or FeatureEngine()
        self._predictor = predictor or ModelPredictor(fee_rule=self._fee_rule)
        self._decision = decision_engine or DecisionEngine(fee_rule=self._fee_rule)
        self._risk = risk_engine or RiskEngine(fee_rule=self._fee_rule)
        self._rfq = rfq_engine or RFQExecutionEngine(fee_rule=self._fee_rule)
        self._execution_delay_seconds = execution_delay_seconds
        self._portfolio_max_gold_exposure_pct = portfolio_max_gold_exposure_pct
        self._strategy_eval = strategy_eval or StrategyEvaluationService(
            feature_engine=self._features,
            predictor=self._predictor,
            decision_engine=self._decision,
            risk_engine=self._risk,
            portfolio_max_gold_exposure_pct=portfolio_max_gold_exposure_pct,
        )
        self._basis_times: list[datetime] = basis_series[0] if basis_series is not None else []
        self._basis_prices: list[float] = basis_series[1] if basis_series is not None else []

    def _now(self) -> datetime:
        return datetime.now(UTC)

    def _apply_pending_reservations(
        self,
        snapshot: AccountSnapshot,
        pending_orders: deque[_PendingExecutionOrder],
    ) -> AccountSnapshot:
        """将待成交延迟挂单的资金与克重冻结叠加到账本快照，防止重复下单。"""
        if not pending_orders:
            return snapshot
        reserved_cash = min(sum(item.reserved_cash for item in pending_orders), snapshot.cash_available)
        reserved_gold = min(sum(item.reserved_gold_g for item in pending_orders), snapshot.gold_available_g)
        if reserved_cash <= 0.0 and reserved_gold <= 0.0:
            return snapshot
        return snapshot.model_copy(
            update={
                "cash_available": round(max(snapshot.cash_available - reserved_cash, 0.0), 2),
                "cash_frozen": round(snapshot.cash_frozen + reserved_cash, 2),
                "gold_available_g": round(max(snapshot.gold_available_g - reserved_gold, 0.0), 4),
                "gold_frozen_g": round(snapshot.gold_frozen_g + reserved_gold, 4),
            }
        )

    def _lookup_basis_ref(self, as_of: datetime) -> float | None:
        """按 PIT 时点查找不晚于当前决策时刻的最新基准参考价。"""
        if not self._basis_times:
            return None
        as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)
        idx = bisect.bisect_right(self._basis_times, as_of_utc) - 1
        return self._basis_prices[idx] if idx >= 0 else None

    def _execute_order(
        self,
        *,
        order_index: int,
        request: RFQRequest,
        quote: QuoteRaw,
        current_time: datetime,
        ledger: ShadowLedger,
        risk_state: RiskState = RiskState.NORMAL,
    ) -> tuple[bool, float, int, int, BacktestTradeRecord | None, RiskState]:
        """在当前可见报价上重新校验会话、风控与报价资格后执行单笔 RFQ 撮合并写入影子账本。"""
        calendar = getattr(self._decision, "calendar", None)
        if isinstance(calendar, SessionCalendar) and not calendar.is_trading_time(current_time):
            return False, 0.0, 0, 0, None, risk_state

        snap = ledger.take_snapshot(current_time)
        is_buy = request.direction == TradeDirection.BUY
        action = DecisionAction.BUY if is_buy else DecisionAction.SELL
        delta_g = request.grams if is_buy else -request.grams
        exec_decision = Decision(
            decision_id=f"exec_{request.request_id}",
            decision_at=current_time,
            action=action,
            delta_g=delta_g,
            target_inventory_g=max(0.0, snap.gold_total_g + delta_g),
            horizon_primary=HoldingPeriod.W1,
        )
        daily_pnl, weekly_pnl = (
            ledger.compute_period_pnl(current_time, quote.bid_price)
            if math.isfinite(quote.bid_price) and quote.bid_price > 0
            else (None, None)
        )
        checked_dec, next_risk_state, _ = self._risk.check_decision(
            decision=exec_decision,
            account=snap,
            current_ask_price=quote.ask_price,
            current_bid_price=quote.bid_price,
            risk_state=risk_state,
            daily_pnl=daily_pnl,
            weekly_pnl=weekly_pnl,
        )
        if checked_dec.action != action:
            return False, 0.0, 0, 0, None, next_risk_state
        if is_buy:
            current_gold_val = snap.gold_total_g * quote.bid_price
            total_equity = snap.cash_available + snap.cash_frozen + current_gold_val
            ok_exp, _, _ = self._risk.check_portfolio_exposure(
                instrument_exposures_cny={quote.product_code: current_gold_val},
                proposed_delta_cny=abs(checked_dec.delta_g) * quote.ask_price,
                total_equity_cny=total_equity,
                max_gold_exposure_pct=self._portfolio_max_gold_exposure_pct,
            )
            if not ok_exp:
                return False, 0.0, 0, 0, None, next_risk_state

        fill = self._rfq.simulate_execution(request, candidate_quotes=[quote])
        if not fill.is_filled or fill.filled_price is None:
            return False, 0.0, 0, 0, None, next_risk_state

        fill_ts = fill.filled_at or current_time
        previous_pnl = ledger.take_snapshot().realized_pnl
        try:
            self.record_trade(
                ledger,
                request.direction,
                f"cid_{order_index}",
                fill.filled_grams,
                fill.filled_price,
                fee=fill.fee_cny,
                timestamp=fill_ts,
            )
        except ValueError:
            # 滑点或可用持仓限制导致记账失败时按拒单处理。
            return False, 0.0, 0, 0, None, next_risk_state
        if request.direction == TradeDirection.BUY:
            return (
                True,
                fill.fee_cny,
                0,
                0,
                BacktestTradeRecord(
                    timestamp=fill_ts,
                    action="BUY",
                    price=round(fill.filled_price, 4),
                    grams=round(fill.filled_grams, 4),
                    fee=round(fill.fee_cny, 4),
                ),
                next_risk_state,
            )

        current_snap = ledger.take_snapshot(current_time)
        trade_pnl = current_snap.realized_pnl - previous_pnl
        return (
            True,
            fill.fee_cny,
            1,
            1 if trade_pnl > 0 else 0,
            BacktestTradeRecord(
                timestamp=fill_ts,
                action="SELL",
                price=round(fill.filled_price, 4),
                grams=round(fill.filled_grams, 4),
                fee=round(fill.fee_cny, 4),
                realized_pnl=round(trade_pnl, 4),
            ),
            next_risk_state,
        )

    @staticmethod
    def record_trade(
        ledger: ShadowLedger,
        direction: TradeDirection,
        client_order_id: str,
        grams: float,
        price: float,
        *,
        fee: float,
        timestamp: datetime,
        bank_order_id: str | None = None,
    ) -> None:
        """按统一成交口径将已撮合或已核验的凭证写入指定账本。"""
        record = ledger.record_buy if direction == TradeDirection.BUY else ledger.record_sell
        record(client_order_id, grams, price, fee=fee, timestamp=timestamp, bank_order_id=bank_order_id)

    def run_shadow_simulation(
        self,
        quotes: list[QuoteRaw],
        trade_grams_per_order: float = 2.0,
    ) -> ShadowRunReport:
        """在历史连续报价序列上执行全链路影子仿真。"""
        run_id = f"shadow_{uuid.uuid4().hex[:10]}"
        if not quotes:
            now_dt = self._now()
            return ShadowRunReport(
                run_id=run_id,
                start_time=now_dt,
                end_time=now_dt,
                initial_cash=self._initial_cash,
                final_equity=self._initial_cash,
                total_return_pct=0.0,
                annualized_return_pct=0.0,
                max_drawdown_pct=0.0,
            )

        sorted_quotes = sorted(quotes, key=lambda q: max(q.quote_at, q.received_at, q.available_at or q.received_at))
        start_time = max(
            sorted_quotes[0].quote_at,
            sorted_quotes[0].received_at,
            sorted_quotes[0].available_at or sorted_quotes[0].received_at,
        )
        end_time = max(
            sorted_quotes[-1].quote_at,
            sorted_quotes[-1].received_at,
            sorted_quotes[-1].available_at or sorted_quotes[-1].received_at,
        )

        ledger = ShadowLedger(initial_cash=self._initial_cash, fee_rule=self._fee_rule)
        equity_curve: list[float] = []
        trade_records: list[BacktestTradeRecord] = []
        trades_count = 0
        winning_trades = 0
        closed_trades = 0
        total_fees = 0.0
        warmup_count = 0
        last_valid_bid: float | None = None
        last_signal_at: datetime | None = None
        risk_state = RiskState.NORMAL

        # 增量特征提取会话，复用双周期公共特征与在线波动率统计，避免 O(n²) 重复计算
        feature_stream = self._features.create_stream() if hasattr(self._features, "create_stream") else None
        history_window: list[QuoteRaw] = []
        pending_orders: deque[_PendingExecutionOrder] = deque()

        for i in range(len(sorted_quotes)):
            curr_q = sorted_quotes[i]
            is_valid_quote = (
                curr_q.quality_state == DataQualityState.NORMAL
                and math.isfinite(curr_q.bid_price)
                and math.isfinite(curr_q.ask_price)
                and 0 < curr_q.bid_price <= curr_q.ask_price
            )
            if is_valid_quote:
                last_valid_bid = curr_q.bid_price
            current_time = max(curr_q.quote_at, curr_q.received_at, curr_q.available_at or curr_q.received_at)

            # 先结算已到达可成交时点的延迟挂单，消除前视时间穿越并保持账本时间戳单调
            while pending_orders and pending_orders[0].request.eligible_at <= current_time:
                pending = pending_orders.popleft()
                filled, fee_cny, closed_delta, won_delta, record, risk_state = self._execute_order(
                    order_index=pending.order_index,
                    request=pending.request,
                    quote=curr_q,
                    current_time=current_time,
                    ledger=ledger,
                    risk_state=risk_state,
                )
                if filled and record is not None:
                    trades_count += 1
                    total_fees += fee_cny
                    closed_trades += closed_delta
                    winning_trades += won_delta
                    trade_records.append(record)

            # 上下文不足只预热并弃权；真实推理失败不得继续生成交易建议。
            basis_ref = self._lookup_basis_ref(current_time)
            features_by_horizon: dict[HoldingPeriod, FeatureSet] = {}
            try:
                features_by_horizon = self._strategy_eval.extract_features_for_horizons(
                    quote=curr_q,
                    history=None if feature_stream is not None else history_window + [curr_q],
                    feature_stream=feature_stream,
                    as_of=current_time,
                    basis_ref_cny=basis_ref,
                )
                if feature_stream is None:
                    history_window.append(curr_q)
            except ModelContextUnavailableError:
                if feature_stream is None:
                    history_window.append(curr_q)
                warmup_count += 1

            # 3-4. 统一策略评估与独立风控一票否决（叠加在途挂单冻结，防止延迟期间重复下单）
            snap = self._apply_pending_reservations(ledger.take_snapshot(current_time), pending_orders)
            valuation_bid = curr_q.bid_price if is_valid_quote else last_valid_bid
            if valuation_bid is not None:
                daily_pnl, weekly_pnl = ledger.compute_period_pnl(current_time, valuation_bid)
            else:
                daily_pnl, weekly_pnl = None, None
            eval_res = self._strategy_eval.evaluate_from_features(
                quote=curr_q,
                features_by_horizon=features_by_horizon,
                account=snap,
                target_buy_grams=trade_grams_per_order,
                as_of=current_time,
                last_signal_at=last_signal_at,
                risk_state=risk_state,
                daily_pnl=daily_pnl,
                weekly_pnl=weekly_pnl,
            )
            approved_dec = eval_res.approved_decision
            risk_state = eval_res.next_risk_state

            # 5. RFQ 成交模型仿真（延迟场景入队待到期结算，零延迟即时撮合）
            if approved_dec.action in (DecisionAction.BUY, DecisionAction.SELL):
                last_signal_at = current_time
                direction = TradeDirection.BUY if approved_dec.action == DecisionAction.BUY else TradeDirection.SELL
                eligible_at = current_time + timedelta(seconds=self._execution_delay_seconds)
                req = RFQRequest(
                    request_id=f"req_{i}",
                    direction=direction,
                    grams=abs(approved_dec.delta_g),
                    decision_time=current_time,
                    eligible_at=eligible_at,
                    is_programmatic=True,
                )
                if self._execution_delay_seconds > 0:
                    reserved_cash = (
                        self._calculator.entry_cash_out(req.grams, curr_q.ask_price)
                        if direction == TradeDirection.BUY and is_valid_quote
                        else 0.0
                    )
                    reserved_gold_g = req.grams if direction == TradeDirection.SELL else 0.0
                    pending_orders.append(
                        _PendingExecutionOrder(
                            order_index=i,
                            request=req,
                            reserved_cash=reserved_cash,
                            reserved_gold_g=reserved_gold_g,
                        )
                    )
                else:
                    filled, fee_cny, closed_delta, won_delta, record, risk_state = self._execute_order(
                        order_index=i,
                        request=req,
                        quote=curr_q,
                        current_time=current_time,
                        ledger=ledger,
                        risk_state=risk_state,
                    )
                    if filled and record is not None:
                        trades_count += 1
                        total_fees += fee_cny
                        closed_trades += closed_delta
                        winning_trades += won_delta
                        trade_records.append(record)

            # 仅使用有效正常报价更新净值曲线，防止异常报价污染指标或崩溃
            if last_valid_bid is not None:
                ledger.mark_to_market(last_valid_bid)
                snapshot = ledger.take_snapshot(current_time)
                eq = self._calculator.net_realizable_equity(
                    snapshot.cash_available,
                    snapshot.cash_frozen,
                    snapshot.gold_total_g,
                    last_valid_bid,
                )
                equity_curve.append(eq)

        # 结算绩效指标
        final_equity = equity_curve[-1] if equity_curve else self._initial_cash
        total_return = (final_equity - self._initial_cash) / self._initial_cash

        # 计算最大回撤
        peak = self._initial_cash
        max_dd = 0.0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            elif peak > 0:
                dd = (peak - eq) / peak
                if dd > max_dd:
                    max_dd = dd

        duration_days = max((end_time - start_time).total_seconds() / 86400.0, 1.0)
        annualized = max(1.0 + total_return, 0.0) ** (365.0 / duration_days) - 1.0

        # 计算夏普
        sharpe: float | None = None
        if len(equity_curve) >= 2:
            returns = [
                (equity_curve[j] - equity_curve[j - 1]) / equity_curve[j - 1]
                for j in range(1, len(equity_curve))
                if equity_curve[j - 1] > 0
            ]
            if returns:
                m_ret = sum(returns) / len(returns)
                var = sum((r - m_ret) ** 2 for r in returns) / len(returns)
                std_ret = math.sqrt(var)
                if std_ret > 1e-8:
                    # 按观测区间平均采样频率年化；不等间隔数据仍是近似。
                    elapsed = (end_time - start_time).total_seconds()
                    if elapsed > 0:
                        annual_periods = len(returns) * 365.0 * 86400.0 / elapsed
                        sharpe = round((m_ret / std_ret) * math.sqrt(annual_periods), 4)

        win_rate = winning_trades / closed_trades if closed_trades > 0 else 0.0

        summary = (
            f"影子运行完成：总收益率 {total_return * 100:.2f}%，最大回撤 {max_dd * 100:.2f}%，"
            f"交易笔数 {trades_count}，夏普比率 {sharpe}；模型上下文预热弃权 {warmup_count} 次；未计算多重检验修正指标"
        )

        return ShadowRunReport(
            run_id=run_id,
            start_time=start_time,
            end_time=end_time,
            initial_cash=self._initial_cash,
            final_equity=round(final_equity, 2),
            total_return_pct=round(total_return, 6),
            annualized_return_pct=round(annualized, 6),
            max_drawdown_pct=round(max_dd, 6),
            sharpe_ratio=sharpe,
            total_trades=trades_count,
            winning_trades=winning_trades,
            win_rate=round(win_rate, 4),
            total_fees_cny=round(total_fees, 2),
            summary=summary,
            trades=trade_records,
        )
