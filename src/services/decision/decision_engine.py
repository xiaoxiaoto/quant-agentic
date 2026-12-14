"""规则型元决策引擎服务。

整合数据质量门禁、宏观事件锁定、周末风控窗口、分层模型预测与持仓状态。
按严格优先级输出标准化交易决策与原因码。
"""

import math
import uuid
from datetime import UTC, datetime
from typing import Self

from src.commons.logging import LogManager
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.decision import Decision
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, DecisionAction, HoldingPeriod
from src.services.market.cost_calculator import CostCalculator
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.multi_window import MultiWindowFusion
from src.services.risk.news_risk import NewsRiskEngine

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class DecisionEngine:
    """规则型元决策（Meta-Decision）引擎。"""

    def __init__(
        self,
        edge_threshold: float = 0.001,
        calendar: SessionCalendar | None = None,
        news_engine: NewsRiskEngine | None = None,
        fusion_engine: MultiWindowFusion | None = None,
        fee_rule: FeeRule | None = None,
        cooldown_seconds: float = 0.0,
        use_lcb_gate: bool = True,
        max_spread_pct: float = 0.01,
        exit_threshold: float = -0.005,
        fusion_risk_weights: tuple[float, float] | None = None,
        allow_position_additions: bool = True,
        regime_drawdown_gate_pct: float = 0.0,
        regime_drawdown_force_exit: bool = False,
        regime_drawdown_reentry_ratio: float = 0.5,
        regime_drawdown_lookback_days: int = 28,
        min_hold_seconds: float = 0.0,
        cost_deadband_multiplier: float = 0.0,
    ) -> None:
        self._fee_rule: FeeRule | None = fee_rule
        self._calculator = CostCalculator(fee_rule)
        self._edge_th: float = edge_threshold
        self._exit_th: float = exit_threshold
        self._calendar: SessionCalendar = calendar or SessionCalendar()
        self._news_engine: NewsRiskEngine = news_engine or NewsRiskEngine()
        self._fusion: MultiWindowFusion = fusion_engine or MultiWindowFusion()
        self._fusion_risk_weights = fusion_risk_weights
        self._allow_position_additions = allow_position_additions
        self._cooldown_seconds: float = max(0.0, cooldown_seconds)
        self._use_lcb_gate: bool = use_lcb_gate
        self._max_spread_pct: float = max(0.0, max_spread_pct)
        self._regime_drawdown_gate_pct: float = max(0.0, regime_drawdown_gate_pct)
        self._regime_drawdown_force_exit: bool = regime_drawdown_force_exit
        self._regime_drawdown_reentry_ratio: float = min(1.0, max(0.0, regime_drawdown_reentry_ratio))
        self._regime_drawdown_lookback_days: int = max(1, regime_drawdown_lookback_days)
        self._min_hold_seconds: float = max(0.0, min_hold_seconds)
        self._cost_deadband_multiplier: float = max(0.0, cost_deadband_multiplier)

    def _now(self) -> datetime:
        return datetime.now(UTC)

    def _to_utc(self, dt: datetime) -> datetime:
        """将输入时间统一归一化为 UTC 时区感知时间，无时区时间默认按 UTC 解释。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @property
    def calendar(self) -> SessionCalendar:
        """返回决策引擎使用的交易时段日历。"""
        return self._calendar

    @property
    def edge_threshold(self) -> float:
        """返回开仓净收益门槛阈值。"""
        return self._edge_th

    @property
    def exit_threshold(self) -> float:
        """返回持仓退出净收益比较阈值。"""
        return self._exit_th

    @property
    def regime_drawdown_gate_pct(self) -> float:
        """返回牛熊拐点滚动回撤门控阈值（0 表示禁用）。"""
        return self._regime_drawdown_gate_pct

    @property
    def regime_drawdown_force_exit(self) -> bool:
        """返回触发回撤门控时是否对已持仓主动平仓并启用回滞锁。"""
        return self._regime_drawdown_force_exit

    @property
    def regime_drawdown_reentry_ratio(self) -> float:
        """返回回撤门控回滞解除比例。"""
        return self._regime_drawdown_reentry_ratio

    @property
    def regime_drawdown_lookback_days(self) -> int:
        """返回回撤门控滚动高点统计自然日数。"""
        return self._regime_drawdown_lookback_days

    @property
    def min_hold_seconds(self) -> float:
        """返回普通退出信号前的最小持仓保护时长（秒，0 表示禁用）。"""
        return self._min_hold_seconds

    @property
    def cost_deadband_multiplier(self) -> float:
        """返回基于实时往返成本动态放大的无交易区倍率（0 表示仅用静态阈值）。"""
        return self._cost_deadband_multiplier

    def for_backtest(
        self,
        *,
        edge_threshold: float | None = None,
        exit_threshold: float | None = None,
        use_lcb_gate: bool | None = None,
        apply_news_risk: bool = False,
    ) -> Self:
        """派生回测专用决策引擎，支持独立控制开仓门槛、平仓阈值、LCB 门禁与实时新闻风控隔离。"""
        return type(self)(
            edge_threshold=self._edge_th if edge_threshold is None else edge_threshold,
            calendar=self._calendar,
            news_engine=self._news_engine if apply_news_risk else NewsRiskEngine(),
            fusion_engine=self._fusion,
            fee_rule=self._fee_rule,
            cooldown_seconds=self._cooldown_seconds,
            use_lcb_gate=self._use_lcb_gate if use_lcb_gate is None else use_lcb_gate,
            max_spread_pct=self._max_spread_pct,
            exit_threshold=self._exit_th if exit_threshold is None else exit_threshold,
            fusion_risk_weights=self._fusion_risk_weights,
            allow_position_additions=self._allow_position_additions,
            regime_drawdown_gate_pct=self._regime_drawdown_gate_pct,
            regime_drawdown_force_exit=self._regime_drawdown_force_exit,
            regime_drawdown_reentry_ratio=self._regime_drawdown_reentry_ratio,
            regime_drawdown_lookback_days=self._regime_drawdown_lookback_days,
            min_hold_seconds=self._min_hold_seconds,
            cost_deadband_multiplier=self._cost_deadband_multiplier,
        )

    def is_in_cooldown(self, as_of: datetime, last_signal_at: datetime | None) -> bool:
        """判断指定时点是否仍处于上次有效信号后的冷却期内。"""
        if self._cooldown_seconds <= 0 or last_signal_at is None:
            return False
        now_utc = self._to_utc(as_of)
        last_utc = self._to_utc(last_signal_at)
        elapsed = (now_utc - last_utc).total_seconds()
        return 0.0 <= elapsed < self._cooldown_seconds

    def is_in_min_hold_period(self, as_of: datetime, position_opened_at: datetime | None) -> bool:
        """判断当前持仓是否仍处于最小持有保护期内，以抑制高摩擦下的频繁震荡卖出。"""
        if self._min_hold_seconds <= 0 or position_opened_at is None:
            return False
        now_utc = self._to_utc(as_of)
        opened_utc = self._to_utc(position_opened_at)
        elapsed = (now_utc - opened_utc).total_seconds()
        return 0.0 <= elapsed < self._min_hold_seconds

    def evaluate_decision(
        self,
        quote: QuoteRaw,
        predictions: dict[HoldingPeriod, ModelPrediction],
        account: AccountSnapshot,
        target_buy_grams: float = 1.0,
        as_of: datetime | None = None,
        last_signal_at: datetime | None = None,
        *,
        allow_research_quote: bool = False,
        rolling_drawdown_pct: float | None = None,
        drawdown_locked: bool = False,
        position_opened_at: datetime | None = None,
    ) -> Decision:
        """执行完整分层决策流水线并生成不可变决策指令契约。"""
        dec_id = f"dec_{uuid.uuid4().hex[:12]}"
        now_dt = self._to_utc(as_of or quote.quote_at)
        reasons: list[str] = []
        risk_flags: list[str] = []

        quality_state = quote.quality_state
        if (
            not all(math.isfinite(p) for p in (quote.bid_price, quote.ask_price))
            or quote.bid_price <= 0
            or quote.ask_price < quote.bid_price
        ):
            quality_state = DataQualityState.ANOMALY

        # 数据、点差、交易时段与事件门禁共用弃权出口，避免各分支的持仓字段漂移。
        mid_price = (quote.ask_price + quote.bid_price) / 2.0 if quality_state == DataQualityState.NORMAL else 0.0
        spread_pct = (quote.ask_price - quote.bid_price) / mid_price if mid_price > 0 else 0.0
        if quality_state != DataQualityState.NORMAL:
            reasons.append(f"DATA_QUALITY_FAIL_{quality_state.value}")
            risk_flags.append("DATA_QUALITY_BREACH")
        elif not quote.is_tradable and not allow_research_quote:
            reasons.append("MARKET_NOT_TRADABLE")
        elif not self._calendar.is_trading_time(now_dt):
            reasons.append("MARKET_CLOSED")
            risk_flags.append("OUTSIDE_TRADING_SESSION")
        elif self._max_spread_pct > 0 and spread_pct > self._max_spread_pct:
            reasons.append("SPREAD_ANOMALY_EXCEEDED")
            risk_flags.append("SPREAD_ANOMALY")
        elif self._news_engine.is_event_locked(now_dt)[0]:
            reasons.append("EVENT_LOCK_ACTIVE")
            risk_flags.append("EVENT_LOCK")
        elif news_flags := self._news_engine.get_active_risk_flags(now_dt):
            reasons.append("NEWS_RISK_ACTIVE")
            risk_flags.extend(news_flags)

        primary_pred: ModelPrediction | None = None
        fusion_score: float | None = None
        best_horizon = HoldingPeriod.W1
        if not reasons:
            try:
                if self._fusion_risk_weights is None:
                    best_horizon, primary_pred = self._fusion.select_primary_horizon(predictions)
                else:
                    downside_weight, uncertainty_weight = self._fusion_risk_weights
                    best_horizon, primary_pred, fusion_score = self._fusion.arbitrate_candidates(
                        predictions, lambda_downside=downside_weight, lambda_uncertainty=uncertainty_weight
                    )
            except ValueError:
                reasons.append("NO_VALID_PREDICTIONS")

        if primary_pred is None:
            return Decision(
                decision_id=dec_id,
                decision_at=now_dt,
                action=DecisionAction.ABSTAIN,
                delta_g=0.0,
                target_inventory_g=account.gold_total_g,
                horizon_primary=best_horizon,
                risk_flags=risk_flags,
                quality_state=quality_state.value,
                reason_codes=reasons,
            )

        if self._calendar.is_in_weekend_risk_window(now_dt):
            risk_flags.append("WEEKEND_RISK_WINDOW")

        # 5. 开仓与退出逻辑判定
        action = DecisionAction.HOLD
        delta_g = 0.0
        target_inv = account.gold_total_g

        dd_blocked = False
        if self._regime_drawdown_gate_pct > 0.0:
            if self._regime_drawdown_force_exit:
                if rolling_drawdown_pct is not None and rolling_drawdown_pct >= self._regime_drawdown_gate_pct:
                    dd_blocked = True
                elif (
                    rolling_drawdown_pct is not None
                    and rolling_drawdown_pct <= self._regime_drawdown_gate_pct * self._regime_drawdown_reentry_ratio
                ):
                    dd_blocked = False
                else:
                    dd_blocked = drawdown_locked
            elif rolling_drawdown_pct is not None:
                dd_blocked = rolling_drawdown_pct >= self._regime_drawdown_gate_pct
        if dd_blocked:
            risk_flags.append("REGIME_DRAWDOWN_GATE_ACTIVE")

        # 结合实时双边成本动态收紧无交易区，防止高点差或高费率时段产生负期望往返交易
        round_trip_cost = self._calculator.total_round_trip_cost_pct(
            (quote.ask_price - quote.bid_price) / quote.ask_price
        )
        effective_entry_th = (
            max(self._edge_th, self._cost_deadband_multiplier * round_trip_cost)
            if self._cost_deadband_multiplier > 0.0
            else self._edge_th
        )
        effective_exit_th = (
            min(self._exit_th, -self._cost_deadband_multiplier * round_trip_cost)
            if self._cost_deadband_multiplier > 0.0
            else self._exit_th
        )

        # 开仓条件：按配置使用置信下界 LCB 或期望净收益覆盖门槛阈值，且不在周末禁入窗口与回撤门控锁定内
        entry_metric = primary_pred.net_return_lcb if self._use_lcb_gate else primary_pred.expected_net_return
        metric_tag = "LCB" if self._use_lcb_gate else "EXPECTED"
        if fusion_score is not None and fusion_score < entry_metric:
            entry_metric = fusion_score
            metric_tag = "RISK_ADJUSTED"
        dd_tag = f"{rolling_drawdown_pct:.4f}" if rolling_drawdown_pct is not None else "LOCKED"
        is_forced_drawdown_exit = False
        if self._regime_drawdown_force_exit and dd_blocked:
            if account.gold_available_g > 0:
                action = DecisionAction.SELL
                delta_g = -account.gold_available_g
                target_inv = account.gold_total_g + delta_g
                is_forced_drawdown_exit = True
                reasons.append(f"FORCE_EXIT_REGIME_DRAWDOWN_{dd_tag}")
            else:
                action = DecisionAction.HOLD
                reasons.append(f"BLOCKED_BY_REGIME_DRAWDOWN_{dd_tag}")
        elif entry_metric > effective_entry_th:
            if dd_blocked:
                action = DecisionAction.HOLD
                reasons.append(f"BLOCKED_BY_REGIME_DRAWDOWN_{dd_tag}")
            elif account.gold_total_g > 0.0 and not self._allow_position_additions:
                reasons.append("POSITION_ADDITIONS_DISABLED")
            elif "WEEKEND_RISK_WINDOW" in risk_flags:
                reasons.append("BLOCKED_BY_WEEKEND_RISK_WINDOW")
                action = DecisionAction.ABSTAIN
            else:
                action = DecisionAction.BUY
                delta_g = target_buy_grams
                target_inv = account.gold_total_g + delta_g
                reasons.append(f"EDGE_EXCEEDS_THRESHOLD_{metric_tag}_{entry_metric:.4f}")
        elif account.gold_available_g > 0:
            # 退出条件：比较同数量继续持有的预计净变现与立即卖出净收入，避免对已入场头寸重复扣减买入手续费与点差
            hold_vs_sell_return = self._calculator.round_trip_to_hold_return(
                primary_pred.expected_net_return,
                quote.ask_price,
                quote.bid_price,
            )
            if hold_vs_sell_return < effective_exit_th:
                action = DecisionAction.SELL
                delta_g = -account.gold_available_g
                target_inv = account.gold_total_g + delta_g
                reasons.append(f"EXIT_DUE_TO_NEGATIVE_HOLD_OUTLOOK_{hold_vs_sell_return:.4f}")
            else:
                action = DecisionAction.HOLD
                reasons.append("NO_SIGNIFICANT_EDGE")
        else:
            action = DecisionAction.HOLD
            reasons.append("NO_SIGNIFICANT_EDGE")

        if action == DecisionAction.BUY and self.is_in_cooldown(now_dt, last_signal_at):
            action = DecisionAction.HOLD
            delta_g = 0.0
            target_inv = account.gold_total_g
            risk_flags.append("COOLDOWN_ACTIVE")
            reasons.append("SIGNAL_COOLDOWN_ACTIVE")

        if (
            action == DecisionAction.SELL
            and not is_forced_drawdown_exit
            and self.is_in_min_hold_period(now_dt, position_opened_at)
        ):
            action = DecisionAction.HOLD
            delta_g = 0.0
            target_inv = account.gold_total_g
            risk_flags.append("MIN_HOLD_PERIOD_ACTIVE")
            reasons.append("SELL_BLOCKED_BY_MIN_HOLD_PERIOD")

        return Decision(
            decision_id=dec_id,
            decision_at=now_dt,
            action=action,
            delta_g=delta_g,
            target_inventory_g=target_inv,
            horizon_primary=best_horizon,
            expected_net_return=primary_pred.expected_net_return,
            net_return_lcb=primary_pred.net_return_lcb,
            win_probability=primary_pred.win_probability,
            expected_cost=round(round_trip_cost, 6),
            uncertainty=primary_pred.uncertainty,
            risk_flags=risk_flags,
            quality_state=quote.quality_state.value,
            reason_codes=reasons,
        )
