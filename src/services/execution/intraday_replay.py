"""日内同日平仓执行回放引擎（支持 V0 代理价与 V1 银行双边报价 RFQ）。

承接已产生的带时间戳交易意图，统一使用 SessionCalendar、CostCalculator、
RiskEngine、PositionStateMachine、RFQExecutionEngine 与 ShadowLedger 完成
同日边界强平、风控门控、逐笔扣费核算、净变现回撤及按交易日计算的夏普统计。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from typing import ClassVar, Literal

import numpy as np

from src.commons.logging import LogManager
from src.contracts.domains.decision import Decision, RiskBudget
from src.contracts.domains.execution import RFQRequest
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import (
    DataQualityState,
    DecisionAction,
    HoldingPeriod,
    PositionState,
    RiskState,
    TradeDirection,
)
from src.services.decision.cost_calculator import CostCalculator
from src.services.decision.position_state_machine import PositionStateMachine
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.market.session_calendar import SessionCalendar
from src.services.risk.risk_engine import RiskEngine

logger = LogManager.get_logger(__name__)


@dataclass(frozen=True)
class IntradayIntent:
    """带时间戳的单笔日内交易意图。"""

    signal_idx: int
    signal_time: datetime
    signal_available_at: datetime
    direction: TradeDirection
    proposed_position_pct: float
    reason: str = "MODEL_SIGNAL"


@dataclass(frozen=True)
class IntradayReplayConfig:
    """日内执行回放配置（V0 代理价与 V1 银行双边报价共用）。"""

    instrument_id: str
    execution_mode: Literal["proxy_v0", "bank_quote_v1"] = "proxy_v0"
    fee_rule: FeeRule = field(default_factory=FeeRule)
    trade_rule: TradeRule = field(default_factory=TradeRule)
    session_config: SessionConfig = field(default_factory=SessionConfig)
    holidays: tuple[date, ...] = ()
    initial_cash_cny: float = 100000.0
    spread_pct: float = 0.002
    execution_delay_seconds: float = 60.0
    no_new_entry_before_close_minutes: int = 30
    force_exit_before_close_minutes: int = 15
    max_holding_minutes: int | None = None
    use_state_machine: bool = True
    use_portfolio_gate: bool = True
    cooldown_seconds: float = 0.0
    max_gold_exposure_pct: float = 0.60
    other_instruments_exposure_cny: float = 0.0
    max_quote_age_seconds: float = 60.0
    is_programmatic: bool = True
    quote_product_code: str | None = None
    quote_source_id: str | None = None
    spread_multiplier: float = 1.0
    extra_slippage_bps: float = 0.0
    extra_delay_seconds: float = 0.0
    bar_interval_seconds: int = 900
    risk_budget: RiskBudget | None = None
    trailing_stop_vol_mult: float = 0.0
    take_profit_vol_mult: float = 0.0


@dataclass(frozen=True)
class IntradayFillRecord:
    """单次日内执行尝试（成交、拒单、拦截或边界未平仓）的审计记录。"""

    action: Literal["BUY", "SELL", "BLOCKED", "REJECTED", "BOUNDARY_OPEN"]
    reason: str
    signal_time: datetime
    eligible_at: datetime
    exec_time: datetime | None = None
    filled_price: float | None = None
    filled_grams: float = 0.0
    fee_cny: float = 0.0
    slippage_cny: float = 0.0
    realized_pnl_cny: float | None = None
    quote_id: str | None = None


@dataclass(frozen=True)
class IntradayReplayResult:
    """日内同日平仓回放的完整扣费绩效与执行验收结果。"""

    total_net_return_pct: float
    realized_net_pnl_cny: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    trade_count: int
    active_trade_days: int
    fee_drag_pct: float
    fee_cost_cny: float
    slippage_cost_cny: float
    turnover_ratio: float
    blocked_by_state_or_risk: int
    rejected_orders: int
    exit_failures: int
    open_positions_at_boundary: int
    execution_accepted: bool
    fills: list[IntradayFillRecord]
    daily_equity_series: dict[str, float]


@LogManager.trace_class
class IntradayReplayEngine:
    """承接日内交易意图并执行同日平仓、风控与影子账本核算的共享回放引擎。"""

    _DEFAULT_PROG_DRIFT: ClassVar[float] = 0.00005
    _DEFAULT_MANUAL_DRIFT: ClassVar[float] = 0.0002

    def __init__(self, config: IntradayReplayConfig) -> None:
        self._config = config
        self._calendar = SessionCalendar(config.session_config, list(config.holidays))
        self._cost_calc = CostCalculator(config.fee_rule)
        self._budget = config.risk_budget or RiskBudget(max_gold_exposure_pct=config.max_gold_exposure_pct)
        if (
            self._budget.max_gold_exposure_pct is None
            or self._budget.max_gold_exposure_pct > config.max_gold_exposure_pct
        ):
            self._budget = self._budget.model_copy(update={"max_gold_exposure_pct": config.max_gold_exposure_pct})
        self._risk_engine = RiskEngine(
            risk_budget=self._budget,
            trade_rule=config.trade_rule,
            fee_rule=config.fee_rule,
        )
        extra_drift = max(0.0, config.extra_slippage_bps) / 10000.0
        self._rfq_engine = RFQExecutionEngine(
            fee_rule=config.fee_rule,
            max_quote_age_seconds=config.max_quote_age_seconds,
            manual_delay_drift_rate=self._DEFAULT_MANUAL_DRIFT + extra_drift,
            prog_delay_drift_rate=self._DEFAULT_PROG_DRIFT + extra_drift,
        )

    @staticmethod
    def _to_utc(dt: datetime) -> datetime:
        """将任意时间戳规范化为 UTC 时区。"""
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    @classmethod
    def _quote_visible_at(cls, quote: QuoteRaw) -> datetime:
        """计算单条双边报价按源时间、接收时间与可用时间最大值推进的可见时刻（UTC）。"""
        q_at = cls._to_utc(quote.quote_at)
        r_at = cls._to_utc(quote.received_at)
        a_at = cls._to_utc(quote.available_at) if quote.available_at is not None else r_at
        return max(q_at, r_at, a_at)

    @classmethod
    def _bar_open_utc(cls, bar: KLineBar) -> datetime:
        """返回分钟 K 线的开盘时刻（UTC）。"""
        return cls._to_utc(bar.bar_time)

    @classmethod
    def _bar_avail_utc(cls, bar: KLineBar) -> datetime:
        """返回 K 线收盘可用时刻（UTC，严格不早于 bar_time）。"""
        bar_ts = cls._to_utc(bar.bar_time)
        if bar.available_at is not None:
            return max(bar_ts, cls._to_utc(bar.available_at))
        return max(bar_ts, cls._to_utc(bar.collected_at))

    def _quantize_grams_down(self, raw_grams: float) -> float:
        """按产品克重精度向下取整，避免买入后因舍入突破现金或风控上限。"""
        if not math.isfinite(raw_grams) or raw_grams <= 0.0:
            return 0.0
        precision = self._config.trade_rule.gram_precision if self._config.trade_rule.gram_precision is not None else 4
        quant = Decimal(1).scaleb(-precision)
        return float(Decimal(str(raw_grams)).quantize(quant, rounding=ROUND_DOWN))

    def _compute_buy_grams(
        self,
        *,
        proposed_position_pct: float,
        cash_available: float,
        total_equity: float,
        ask_price: float,
        bid_price: float,
    ) -> float:
        """按仓位意图、可用现金、组合敞口与单笔净退出损失预算计算合规买入克重。"""
        if ask_price <= 0.0 or bid_price <= 0.0 or total_equity <= 0.0 or cash_available <= 0.0:
            return 0.0
        target_cny = min(cash_available, total_equity * proposed_position_pct)
        if self._config.use_portfolio_gate:
            max_exp_cny = max(
                0.0,
                total_equity * self._config.max_gold_exposure_pct - self._config.other_instruments_exposure_cny,
            )
            target_cny = min(target_cny, max_exp_cny)
            spread = max(0.0, ask_price - bid_price)
            exit_loss_per_g = self._cost_calc.net_exit_loss_per_gram(ask_price, 0.005, spread / ask_price)
            loss_budget_cny = total_equity * self._budget.single_trade_net_exit_loss_pct
            if exit_loss_per_g > 0.0:
                max_g_by_loss = loss_budget_cny / exit_loss_per_g
                target_cny = min(target_cny, max_g_by_loss * ask_price * (1.0 + self._config.fee_rule.buy_fee_rate))
        unit_cash_out = self._cost_calc.entry_cash_out(1.0, ask_price)
        if unit_cash_out <= 0.0:
            return 0.0
        grams = self._quantize_grams_down(target_cny / unit_cash_out)
        # 逐笔分币舍入后确保不超可用现金
        while grams >= self._config.trade_rule.buy_min_grams:
            exact_out, _ = self._cost_calc.entry_cash_out_exact(grams, ask_price)
            if exact_out <= cash_available + 1e-9:
                return grams
            step = float(Decimal(1).scaleb(-(self._config.trade_rule.gram_precision or 4)))
            grams = self._quantize_grams_down(grams - step)
        return 0.0

    def _find_v0_bar_in_window(
        self,
        bars: Sequence[KLineBar],
        *,
        start_idx: int,
        eligible_at: datetime,
        cutoff_at: datetime,
        trade_day: str,
        strict_after_time: datetime | None = None,
    ) -> tuple[int, KLineBar, datetime] | None:
        """在 V0 代理价模式下寻找满足延迟、同日与截止边界的首根可执行 K 线。"""
        for idx in range(start_idx, len(bars)):
            bar = bars[idx]
            exec_open = self._bar_open_utc(bar)
            if exec_open > cutoff_at:
                break
            if strict_after_time is not None and exec_open <= strict_after_time:
                continue
            if exec_open < eligible_at:
                continue
            if self.trading_day_key(exec_open) != trade_day:
                break
            if not self._calendar.is_trading_time(exec_open):
                continue
            return idx, bar, exec_open
        return None

    def _select_v1_quotes_in_window(
        self,
        quotes: Sequence[QuoteRaw],
        *,
        eligible_at: datetime,
        cutoff_at: datetime,
        trade_day: str,
    ) -> list[QuoteRaw]:
        """在已按可见时间升序排列的双边报价池中截取 [eligible_at, cutoff_at] 内的同日报价。"""
        selected: list[QuoteRaw] = []
        for quote in quotes:
            vis = self._quote_visible_at(quote)
            if vis < eligible_at:
                continue
            if vis > cutoff_at:
                break
            if self.trading_day_key(vis) != trade_day:
                break
            if not self._calendar.is_trading_time(vis):
                continue
            age_sec = (max(vis, eligible_at) - self._to_utc(quote.quote_at)).total_seconds()
            if age_sec < 0.0 or age_sec > self._config.max_quote_age_seconds:
                continue
            selected.append(quote)
        return selected

    @staticmethod
    def _compute_causal_bar_vol(bars: Sequence[KLineBar], idx: int, lookback: int = 20) -> float:
        """严格因果计算截至 idx 柱收盘的滚动归一化波幅（ATR/Close 近似）。"""
        start = max(0, idx - lookback + 1)
        tr_ratios: list[float] = []
        for i in range(start, idx + 1):
            b = bars[i]
            close_p = float(b.close_price)
            if close_p <= 0.0:
                continue
            high_p = float(b.high_price)
            low_p = float(b.low_price)
            if i > 0 and bars[i - 1].close_price > 0.0:
                prev_c = float(bars[i - 1].close_price)
                tr = max(high_p - low_p, abs(high_p - prev_c), abs(low_p - prev_c))
            else:
                tr = max(0.0, high_p - low_p)
            tr_ratios.append(tr / close_p)
        if not tr_ratios:
            return 0.0
        return sum(tr_ratios) / len(tr_ratios)

    def _latest_valuation_bid(
        self,
        *,
        as_of: datetime,
        bar: KLineBar,
        quotes: Sequence[QuoteRaw] | None,
    ) -> float:
        """获取指定估值时刻（不晚于 as_of）的可变现买价。"""
        if self._config.execution_mode == "bank_quote_v1" and quotes:
            latest_bid: float | None = None
            for quote in quotes:
                vis = self._quote_visible_at(quote)
                if vis > as_of:
                    break
                if (as_of - self._to_utc(quote.quote_at)).total_seconds() <= self._config.max_quote_age_seconds:
                    latest_bid = quote.bid_price
            if latest_bid is not None and latest_bid > 0.0:
                return latest_bid
        effective_spread = self._config.spread_pct * self._config.spread_multiplier
        return self._cost_calc.round_price(bar.close_price * (1.0 - effective_spread / 2.0))

    @classmethod
    def quote_visible_at(cls, quote: QuoteRaw) -> datetime:
        """返回单条双边报价按源时间、接收时间与可用时间最大值推进的可见时刻（UTC）。"""
        return cls._quote_visible_at(quote)

    @staticmethod
    def is_entry_eligible(eligible_at: datetime, no_new_entry_at: datetime) -> bool:
        """判断信号可执行时刻是否严格早于禁开仓截止时刻（与回放引擎保持一致）。"""
        return eligible_at < no_new_entry_at

    def can_execute_v1_rfq(
        self,
        quotes: Sequence[QuoteRaw],
        *,
        direction: TradeDirection,
        signal_time: datetime,
        eligible_at: datetime,
        cutoff_at: datetime,
        trade_day: str,
        grams: float = 1.0,
    ) -> bool:
        """复用窗口筛选与真实 RFQ 引擎（allow_prior_quote=False）判定首条候选报价是否可成交。"""
        candidates = self._select_v1_quotes_in_window(
            quotes,
            eligible_at=eligible_at,
            cutoff_at=cutoff_at,
            trade_day=trade_day,
        )
        if not candidates:
            return False
        rfq_req = RFQRequest(
            request_id=f"rfq_check_{direction.value}_{int(eligible_at.timestamp())}",
            direction=direction,
            grams=grams,
            decision_time=signal_time,
            eligible_at=eligible_at,
            is_programmatic=self._config.is_programmatic,
        )
        fill_res = self._rfq_engine.simulate_execution(rfq_req, candidates, allow_prior_quote=False)
        return bool(fill_res.is_filled and fill_res.filled_price is not None and fill_res.filled_at is not None)

    def select_v1_quotes_in_window(
        self,
        quotes: Sequence[QuoteRaw],
        *,
        eligible_at: datetime,
        cutoff_at: datetime,
        trade_day: str,
    ) -> list[QuoteRaw]:
        """在已按可见时间升序排列的双边报价池中截取 [eligible_at, cutoff_at] 内的同日可执行报价。"""
        return self._select_v1_quotes_in_window(
            quotes,
            eligible_at=eligible_at,
            cutoff_at=cutoff_at,
            trade_day=trade_day,
        )

    @classmethod
    def filter_v1_quotes(
        cls,
        quotes: Sequence[QuoteRaw],
        *,
        product_code: str,
        source_id: str,
        as_of: datetime,
    ) -> list[QuoteRaw]:
        """严格筛选同标的、授权来源、真实非合成、正常、可交易且满足 PIT 截断的双边报价。"""
        as_of_utc = cls._to_utc(as_of)
        filtered: list[QuoteRaw] = []
        for quote in quotes:
            if quote.product_code != product_code or quote.source_id != source_id:
                continue
            if quote.is_synthetic or not quote.is_tradable:
                continue
            if quote.quality_state != DataQualityState.NORMAL:
                continue
            if not (
                math.isfinite(quote.bid_price)
                and math.isfinite(quote.ask_price)
                and 0.0 < quote.bid_price <= quote.ask_price
            ):
                continue
            vis = cls._quote_visible_at(quote)
            if vis > as_of_utc:
                continue
            filtered.append(quote)
        filtered.sort(key=lambda q: (cls._quote_visible_at(q), cls._to_utc(q.quote_at), q.quote_id))
        return filtered

    @classmethod
    def compute_quotes_hash(cls, quotes: Sequence[QuoteRaw]) -> str:
        """计算冻结双边报价序列的确定性 SHA256 哈希。"""
        digest = hashlib.sha256()
        for q in quotes:
            payload = {
                "quote_id": q.quote_id,
                "source_id": q.source_id,
                "product_code": q.product_code,
                "bid_price": repr(float(q.bid_price)),
                "ask_price": repr(float(q.ask_price)),
                "quote_at": cls._to_utc(q.quote_at).isoformat(),
                "received_at": cls._to_utc(q.received_at).isoformat(),
                "available_at": cls._to_utc(q.available_at).isoformat() if q.available_at is not None else None,
            }
            digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    @property
    def calendar(self) -> SessionCalendar:
        """返回当前回放引擎使用的交易日历实例。"""
        return self._calendar

    def trading_day_key(self, dt: datetime) -> str:
        """返回时间戳在产品时区下的自然交易日标识（YYYY-MM-DD）。"""
        local = self._to_utc(dt).astimezone(self._calendar.timezone)
        return local.date().isoformat()

    def intraday_boundary_utc(self, dt: datetime) -> datetime | None:
        """计算产品时区自然日末与交易日历闭市时刻中较早者（UTC）。"""
        utc_dt = self._to_utc(dt)
        if not self._calendar.is_trading_time(utc_dt):
            return None
        local = utc_dt.astimezone(self._calendar.timezone)
        natural_day_end = datetime.combine(local.date() + timedelta(days=1), time.min, tzinfo=self._calendar.timezone)
        session_end = self._calendar.current_session_end(utc_dt)
        if session_end is None:
            return None
        return min(natural_day_end, session_end).astimezone(UTC)

    def day_cutoffs_utc(self, dt: datetime) -> tuple[datetime, datetime, datetime] | None:
        """返回指定时刻所在交易日的 (禁开仓时刻, 强制退出起始时刻, 日内边界时刻)（UTC）。"""
        boundary = self.intraday_boundary_utc(dt)
        if boundary is None:
            return None
        no_new_entry_at = boundary - timedelta(minutes=self._config.no_new_entry_before_close_minutes)
        force_exit_at = boundary - timedelta(minutes=self._config.force_exit_before_close_minutes)
        return no_new_entry_at, force_exit_at, boundary

    def replay(
        self,
        *,
        bars: Sequence[KLineBar],
        intents: Sequence[IntradayIntent],
        quotes: Sequence[QuoteRaw] | None = None,
    ) -> IntradayReplayResult:
        """执行同日平仓回放，返回扣费净利润、费用分解、换手、回撤与按日夏普。"""
        cfg = self._config
        if not bars:
            return IntradayReplayResult(
                total_net_return_pct=0.0,
                realized_net_pnl_cny=0.0,
                sharpe_ratio=0.0,
                max_drawdown_pct=0.0,
                win_rate=0.0,
                trade_count=0,
                active_trade_days=0,
                fee_drag_pct=0.0,
                fee_cost_cny=0.0,
                slippage_cost_cny=0.0,
                turnover_ratio=0.0,
                blocked_by_state_or_risk=0,
                rejected_orders=0,
                exit_failures=0,
                open_positions_at_boundary=0,
                execution_accepted=True,
                fills=[],
                daily_equity_series={},
            )

        sorted_quotes: list[QuoteRaw] | None = None
        if cfg.execution_mode == "bank_quote_v1":
            raw_quotes = list(quotes or ())
            if cfg.quote_product_code and cfg.quote_source_id:
                last_avail = self._bar_avail_utc(bars[-1]) + timedelta(days=1)
                sorted_quotes = self.filter_v1_quotes(
                    raw_quotes,
                    product_code=cfg.quote_product_code,
                    source_id=cfg.quote_source_id,
                    as_of=last_avail,
                )
            else:
                sorted_quotes = sorted(
                    (
                        q
                        for q in raw_quotes
                        if not q.is_synthetic and q.is_tradable and q.quality_state == DataQualityState.NORMAL
                    ),
                    key=lambda q: (self._quote_visible_at(q), self._to_utc(q.quote_at), q.quote_id),
                )

        ledger = ShadowLedger(initial_cash=cfg.initial_cash_cny, fee_rule=cfg.fee_rule)
        state_machine = PositionStateMachine(cooldown_seconds=cfg.cooldown_seconds) if cfg.use_state_machine else None
        effective_spread = cfg.spread_pct * cfg.spread_multiplier
        half_spread = effective_spread / 2.0
        total_delay = timedelta(seconds=cfg.execution_delay_seconds + cfg.extra_delay_seconds)

        intents_by_idx: dict[int, list[IntradayIntent]] = {}
        for intent in intents:
            intents_by_idx.setdefault(intent.signal_idx, []).append(intent)

        fills: list[IntradayFillRecord] = []
        valuation_equities: list[float] = [cfg.initial_cash_cny]
        daily_equity: dict[str, float] = {}
        active_days: set[str] = set()

        total_fee_cny = 0.0
        total_slippage_cny = 0.0
        total_turnover_cny = 0.0
        trade_count = 0
        wins = 0
        blocked_count = 0
        rejected_orders = 0
        exit_failures = 0
        open_positions_at_boundary = 0
        boundary_breach_halted = False

        order_seq = 0
        open_entry_time: datetime | None = None
        open_entry_day: str | None = None
        open_entry_cutoffs: tuple[datetime, datetime, datetime] | None = None
        open_entry_cost_cny = 0.0
        open_entry_price = 0.0
        open_peak_close = 0.0
        risk_state = RiskState.NORMAL
        current_day_start_equity = cfg.initial_cash_cny
        current_day_key: str | None = None

        def _try_execute_sell(
            *,
            reason: str,
            signal_idx: int,
            signal_time: datetime,
            eligible_at: datetime,
            cutoff_at: datetime,
            trade_day: str,
            is_forced: bool,
        ) -> bool:
            nonlocal \
                order_seq, \
                total_fee_cny, \
                total_slippage_cny, \
                total_turnover_cny, \
                trade_count, \
                wins, \
                rejected_orders, \
                exit_failures, \
                open_entry_time, \
                open_entry_day, \
                open_entry_cutoffs, \
                open_entry_cost_cny, \
                open_entry_price, \
                open_peak_close, \
                risk_state

            snap = ledger.take_snapshot(as_of=eligible_at)
            grams = snap.gold_available_g
            if grams <= 1e-8:
                return True

            if cfg.execution_mode == "proxy_v0":
                matched = self._find_v0_bar_in_window(
                    bars,
                    start_idx=min(signal_idx + (0 if is_forced else 1), len(bars)),
                    eligible_at=eligible_at,
                    cutoff_at=cutoff_at,
                    trade_day=trade_day,
                    strict_after_time=None if is_forced else signal_time,
                )
                if matched is None:
                    rejected_orders += 1
                    if is_forced:
                        exit_failures += 1
                    fills.append(
                        IntradayFillRecord(
                            action="REJECTED",
                            reason=f"{reason}_NO_ELIGIBLE_BAR",
                            signal_time=signal_time,
                            eligible_at=eligible_at,
                        )
                    )
                    return False
                _, exec_bar, exec_ts = matched
                fill_price = self._cost_calc.round_price(exec_bar.open_price * (1.0 - half_spread))
                ask_price = self._cost_calc.round_price(exec_bar.open_price * (1.0 + half_spread))
                if not is_forced:
                    decision = Decision(
                        decision_id=f"sell_{order_seq + 1}",
                        decision_at=exec_ts,
                        action=DecisionAction.SELL,
                        delta_g=-grams,
                        target_inventory_g=0.0,
                        horizon_primary=HoldingPeriod.H1,
                    )
                    approved, risk_state, violations = self._risk_engine.check_decision(
                        decision, snap, ask_price, fill_price, risk_state
                    )
                    if violations or approved.action != DecisionAction.SELL:
                        rejected_orders += 1
                        fills.append(
                            IntradayFillRecord(
                                action="BLOCKED",
                                reason=";".join(violations) or "RISK_VETO",
                                signal_time=signal_time,
                                eligible_at=eligible_at,
                                exec_time=exec_ts,
                            )
                        )
                        return False
                net_in, fee_cny = self._cost_calc.exit_cash_in_exact(grams, fill_price)
                slippage_cny = self._cost_calc.round_cash(grams * max(0.0, exec_bar.open_price - fill_price))
                quote_id = None
            else:
                candidates = self._select_v1_quotes_in_window(
                    sorted_quotes or (),
                    eligible_at=eligible_at,
                    cutoff_at=cutoff_at,
                    trade_day=trade_day,
                )
                order_seq += 1
                rfq_req = RFQRequest(
                    request_id=f"rfq_sell_{order_seq}",
                    direction=TradeDirection.SELL,
                    grams=grams,
                    decision_time=signal_time,
                    eligible_at=eligible_at,
                    is_programmatic=cfg.is_programmatic,
                )
                fill_res = self._rfq_engine.simulate_execution(rfq_req, candidates, allow_prior_quote=False)
                if not fill_res.is_filled or fill_res.filled_price is None or fill_res.filled_at is None:
                    rejected_orders += 1
                    if is_forced:
                        exit_failures += 1
                    fills.append(
                        IntradayFillRecord(
                            action="REJECTED",
                            reason=fill_res.rejection_reason or "RFQ_SELL_REJECTED",
                            signal_time=signal_time,
                            eligible_at=eligible_at,
                        )
                    )
                    return False
                fill_price = fill_res.filled_price
                exec_ts = self._to_utc(fill_res.filled_at)
                fee_cny = fill_res.fee_cny
                net_in = self._cost_calc.round_cash(grams * fill_price - fee_cny)
                slippage_cny = self._cost_calc.round_cash(grams * fill_res.slippage_cny)
                quote_id = candidates[0].quote_id if candidates else None

            if (
                state_machine is not None
                and state_machine.get_state(cfg.instrument_id, as_of=exec_ts).state == PositionState.LONG
            ):
                state_machine.begin_exit(cfg.instrument_id, as_of=exec_ts)

            order_seq += 1
            prev_realized = ledger.take_snapshot(as_of=exec_ts).realized_pnl
            ledger.record_sell(
                client_order_id=f"intraday_sell_{order_seq}",
                grams=grams,
                price=fill_price,
                fee=fee_cny,
                timestamp=exec_ts,
            )
            new_realized = ledger.take_snapshot(as_of=exec_ts).realized_pnl
            trade_pnl = round(new_realized - prev_realized, 2)

            if (
                state_machine is not None
                and state_machine.get_state(cfg.instrument_id, as_of=exec_ts).state == PositionState.EXIT_PENDING
            ):
                state_machine.confirm_exit_filled(cfg.instrument_id, remaining_grams=0.0, as_of=exec_ts)

            total_fee_cny += fee_cny
            total_slippage_cny += slippage_cny
            total_turnover_cny += grams * fill_price
            trade_count += 1
            if net_in > open_entry_cost_cny:
                wins += 1
            active_days.add(trade_day)
            fills.append(
                IntradayFillRecord(
                    action="SELL",
                    reason=reason,
                    signal_time=signal_time,
                    eligible_at=eligible_at,
                    exec_time=exec_ts,
                    filled_price=fill_price,
                    filled_grams=grams,
                    fee_cny=fee_cny,
                    slippage_cny=slippage_cny,
                    realized_pnl_cny=trade_pnl,
                    quote_id=quote_id,
                )
            )
            open_entry_time = None
            open_entry_day = None
            open_entry_cutoffs = None
            open_entry_cost_cny = 0.0
            open_entry_price = 0.0
            open_peak_close = 0.0
            return True

        def _enforce_open_position_deadlines(current_ts: datetime, bar_idx: int) -> None:
            """在进入下一根柱或跨日之前，对已到期或到达强平窗口的持仓执行强制退出。"""
            nonlocal open_positions_at_boundary, exit_failures, boundary_breach_halted
            if open_entry_time is None or open_entry_day is None or open_entry_cutoffs is None:
                return
            _, force_exit_at, boundary = open_entry_cutoffs
            # 1. 最长持仓分钟数到期强平
            if cfg.max_holding_minutes is not None:
                max_hold_at = open_entry_time + timedelta(minutes=cfg.max_holding_minutes)
                if max_hold_at < force_exit_at and current_ts >= max_hold_at:
                    _try_execute_sell(
                        reason="MAX_HOLDING_MINUTES",
                        signal_idx=bar_idx,
                        signal_time=max_hold_at,
                        eligible_at=max_hold_at,
                        cutoff_at=boundary,
                        trade_day=open_entry_day,
                        is_forced=True,
                    )
                    if open_entry_time is None:
                        return
            # 2. 日内边界强制退出窗口
            if current_ts >= force_exit_at:
                closed = _try_execute_sell(
                    reason="INTRADAY_BOUNDARY_EXIT",
                    signal_idx=bar_idx,
                    signal_time=force_exit_at,
                    eligible_at=force_exit_at,
                    cutoff_at=boundary,
                    trade_day=open_entry_day,
                    is_forced=True,
                )
                if not closed and current_ts >= boundary and ledger.take_snapshot(as_of=boundary).gold_total_g > 1e-8:
                    open_positions_at_boundary += 1
                    exit_failures += 1
                    boundary_breach_halted = True
                    fills.append(
                        IntradayFillRecord(
                            action="BOUNDARY_OPEN",
                            reason="UNCLOSED_POSITION_AT_INTRADAY_BOUNDARY",
                            signal_time=force_exit_at,
                            eligible_at=force_exit_at,
                            exec_time=boundary,
                            filled_grams=ledger.take_snapshot(as_of=boundary).gold_total_g,
                        )
                    )

        for idx, bar in enumerate(bars):
            bar_open = self._bar_open_utc(bar)
            bar_avail = self._bar_avail_utc(bar)
            day_key = self.trading_day_key(bar_open)

            if current_day_key is None or day_key != current_day_key:
                # 若上一日仍有持仓，先按上一日边界强平校验
                if open_entry_time is not None and open_entry_cutoffs is not None:
                    _enforce_open_position_deadlines(open_entry_cutoffs[2], idx)
                current_day_key = day_key
                val_bid = self._latest_valuation_bid(as_of=bar_open, bar=bar, quotes=sorted_quotes)
                current_day_start_equity = ledger.get_net_realizable_equity(val_bid)
                if not boundary_breach_halted and risk_state == RiskState.NO_NEW_RISK:
                    risk_state = RiskState.NORMAL

            _enforce_open_position_deadlines(bar_open, idx)

            # 处理该柱产生的交易意图
            for intent in intents_by_idx.get(idx, ()):
                sig_avail = self._to_utc(intent.signal_available_at)
                eligible_at = sig_avail + total_delay
                cutoffs = self.day_cutoffs_utc(eligible_at)
                if cutoffs is None:
                    blocked_count += 1
                    continue
                no_new_entry_at, _, boundary = cutoffs
                intent_day = self.trading_day_key(eligible_at)

                if intent.direction == TradeDirection.BUY:
                    if boundary_breach_halted:
                        blocked_count += 1
                        fills.append(
                            IntradayFillRecord(
                                action="BLOCKED",
                                reason="HALTED_AFTER_BOUNDARY_UNCLOSED_POSITION",
                                signal_time=sig_avail,
                                eligible_at=eligible_at,
                            )
                        )
                        continue
                    if not self.is_entry_eligible(eligible_at, no_new_entry_at):
                        blocked_count += 1
                        fills.append(
                            IntradayFillRecord(
                                action="BLOCKED",
                                reason="AFTER_NO_NEW_ENTRY_CUTOFF",
                                signal_time=sig_avail,
                                eligible_at=eligible_at,
                            )
                        )
                        continue
                    snap = ledger.take_snapshot(as_of=eligible_at)
                    if snap.gold_total_g > 1e-8:
                        continue
                    if state_machine is not None:
                        ok, sm_reason = state_machine.can_open_position(cfg.instrument_id, as_of=eligible_at)
                        if not ok:
                            blocked_count += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="BLOCKED",
                                    reason=sm_reason,
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                )
                            )
                            continue

                    if cfg.execution_mode == "proxy_v0":
                        matched = self._find_v0_bar_in_window(
                            bars,
                            start_idx=idx + 1,
                            eligible_at=eligible_at,
                            cutoff_at=no_new_entry_at,
                            trade_day=intent_day,
                            strict_after_time=sig_avail,
                        )
                        if matched is None:
                            rejected_orders += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="REJECTED",
                                    reason="NO_ELIGIBLE_BUY_BAR",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                )
                            )
                            continue
                        _, exec_bar, exec_ts = matched
                        ask_price = self._cost_calc.round_price(exec_bar.open_price * (1.0 + half_spread))
                        bid_price = self._cost_calc.round_price(exec_bar.open_price * (1.0 - half_spread))
                        total_eq = ledger.get_total_equity(bid_price)
                        buy_grams = self._compute_buy_grams(
                            proposed_position_pct=intent.proposed_position_pct,
                            cash_available=snap.cash_available,
                            total_equity=total_eq,
                            ask_price=ask_price,
                            bid_price=bid_price,
                        )
                        if buy_grams < cfg.trade_rule.buy_min_grams:
                            blocked_count += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="BLOCKED",
                                    reason="BUY_GRAMS_BELOW_MIN_OR_RISK_BUDGET",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                    exec_time=exec_ts,
                                )
                            )
                            continue
                        # 执行前复用 RiskEngine 逐笔检查与组合敞口检查
                        daily_pnl = ledger.get_net_realizable_equity(bid_price) - current_day_start_equity
                        decision = Decision(
                            decision_id=f"buy_{order_seq + 1}",
                            decision_at=exec_ts,
                            action=DecisionAction.BUY,
                            delta_g=buy_grams,
                            target_inventory_g=buy_grams,
                            horizon_primary=HoldingPeriod.H1,
                        )
                        approved, risk_state, violations = self._risk_engine.check_decision(
                            decision, snap, ask_price, bid_price, risk_state, daily_pnl=daily_pnl
                        )
                        if cfg.use_portfolio_gate and not violations:
                            exposures: dict[str, float] = {cfg.instrument_id: snap.gold_total_g * bid_price}
                            if cfg.other_instruments_exposure_cny > 0.0:
                                exposures["__OTHER_GOLD__"] = cfg.other_instruments_exposure_cny
                            pg_ok, _, pg_reason = RiskEngine.check_portfolio_exposure(
                                instrument_exposures_cny=exposures,
                                proposed_delta_cny=buy_grams * ask_price,
                                total_equity_cny=total_eq,
                                max_gold_exposure_pct=cfg.max_gold_exposure_pct,
                            )
                            if not pg_ok and pg_reason:
                                violations.append(pg_reason)
                        if violations or approved.action != DecisionAction.BUY:
                            blocked_count += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="BLOCKED",
                                    reason=";".join(violations) or "RISK_VETO",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                    exec_time=exec_ts,
                                )
                            )
                            continue
                        fill_price = ask_price
                        exact_out, fee_cny = self._cost_calc.entry_cash_out_exact(buy_grams, fill_price)
                        slippage_cny = self._cost_calc.round_cash(
                            buy_grams * max(0.0, fill_price - exec_bar.open_price)
                        )
                        quote_id = None
                    else:
                        candidates = self._select_v1_quotes_in_window(
                            sorted_quotes or (),
                            eligible_at=eligible_at,
                            cutoff_at=no_new_entry_at,
                            trade_day=intent_day,
                        )
                        if not candidates:
                            rejected_orders += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="REJECTED",
                                    reason="NO_ELIGIBLE_QUOTES_AFTER_DELAY",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                )
                            )
                            continue
                        first_q = candidates[0]
                        total_eq = ledger.get_total_equity(first_q.bid_price)
                        buy_grams = self._compute_buy_grams(
                            proposed_position_pct=intent.proposed_position_pct,
                            cash_available=snap.cash_available,
                            total_equity=total_eq,
                            ask_price=first_q.ask_price,
                            bid_price=first_q.bid_price,
                        )
                        if buy_grams < cfg.trade_rule.buy_min_grams:
                            blocked_count += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="BLOCKED",
                                    reason="BUY_GRAMS_BELOW_MIN_OR_RISK_BUDGET",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                )
                            )
                            continue
                        daily_pnl = ledger.get_net_realizable_equity(first_q.bid_price) - current_day_start_equity
                        decision = Decision(
                            decision_id=f"buy_{order_seq + 1}",
                            decision_at=eligible_at,
                            action=DecisionAction.BUY,
                            delta_g=buy_grams,
                            target_inventory_g=buy_grams,
                            horizon_primary=HoldingPeriod.H1,
                        )
                        approved, risk_state, violations = self._risk_engine.check_decision(
                            decision, snap, first_q.ask_price, first_q.bid_price, risk_state, daily_pnl=daily_pnl
                        )
                        if cfg.use_portfolio_gate and not violations:
                            exposures = {cfg.instrument_id: snap.gold_total_g * first_q.bid_price}
                            if cfg.other_instruments_exposure_cny > 0.0:
                                exposures["__OTHER_GOLD__"] = cfg.other_instruments_exposure_cny
                            pg_ok, _, pg_reason = RiskEngine.check_portfolio_exposure(
                                instrument_exposures_cny=exposures,
                                proposed_delta_cny=buy_grams * first_q.ask_price,
                                total_equity_cny=total_eq,
                                max_gold_exposure_pct=cfg.max_gold_exposure_pct,
                            )
                            if not pg_ok and pg_reason:
                                violations.append(pg_reason)
                        if violations or approved.action != DecisionAction.BUY:
                            blocked_count += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="BLOCKED",
                                    reason=";".join(violations) or "RISK_VETO",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                )
                            )
                            continue
                        order_seq += 1
                        rfq_req = RFQRequest(
                            request_id=f"rfq_buy_{order_seq}",
                            direction=TradeDirection.BUY,
                            grams=buy_grams,
                            decision_time=sig_avail,
                            eligible_at=eligible_at,
                            is_programmatic=cfg.is_programmatic,
                        )
                        fill_res = self._rfq_engine.simulate_execution(rfq_req, candidates, allow_prior_quote=False)
                        if not fill_res.is_filled or fill_res.filled_price is None or fill_res.filled_at is None:
                            rejected_orders += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="REJECTED",
                                    reason=fill_res.rejection_reason or "RFQ_BUY_REJECTED",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                )
                            )
                            continue
                        fill_price = fill_res.filled_price
                        exec_ts = self._to_utc(fill_res.filled_at)
                        fee_cny = fill_res.fee_cny
                        exact_out = self._cost_calc.round_cash(buy_grams * fill_price + fee_cny)
                        if exact_out > snap.cash_available + 1e-9:
                            rejected_orders += 1
                            fills.append(
                                IntradayFillRecord(
                                    action="REJECTED",
                                    reason="INSUFFICIENT_CASH_AFTER_RFQ_SLIPPAGE",
                                    signal_time=sig_avail,
                                    eligible_at=eligible_at,
                                    exec_time=exec_ts,
                                )
                            )
                            continue
                        slippage_cny = self._cost_calc.round_cash(buy_grams * fill_res.slippage_cny)
                        quote_id = first_q.quote_id

                    if state_machine is not None:
                        state_machine.begin_entry(
                            cfg.instrument_id,
                            source_freq="15m" if cfg.bar_interval_seconds <= 900 else "60m",
                            entry_horizon=HoldingPeriod.H1,
                            as_of=exec_ts,
                        )
                    order_seq += 1
                    ledger.record_buy(
                        client_order_id=f"intraday_buy_{order_seq}",
                        grams=buy_grams,
                        price=fill_price,
                        fee=fee_cny,
                        timestamp=exec_ts,
                    )
                    if state_machine is not None:
                        state_machine.confirm_entry_filled(cfg.instrument_id, as_of=exec_ts)

                    total_fee_cny += fee_cny
                    total_slippage_cny += slippage_cny
                    total_turnover_cny += buy_grams * fill_price
                    open_entry_time = exec_ts
                    open_entry_day = intent_day
                    open_entry_cutoffs = self.day_cutoffs_utc(exec_ts)
                    open_entry_cost_cny = exact_out
                    open_entry_price = fill_price
                    open_peak_close = max(fill_price, float(bar.close_price))
                    fills.append(
                        IntradayFillRecord(
                            action="BUY",
                            reason=intent.reason,
                            signal_time=sig_avail,
                            eligible_at=eligible_at,
                            exec_time=exec_ts,
                            filled_price=fill_price,
                            filled_grams=buy_grams,
                            fee_cny=fee_cny,
                            slippage_cny=slippage_cny,
                            quote_id=quote_id,
                        )
                    )

                elif intent.direction == TradeDirection.SELL:
                    if open_entry_time is not None and open_entry_day is not None and open_entry_cutoffs is not None:
                        _try_execute_sell(
                            reason=intent.reason,
                            signal_idx=idx,
                            signal_time=sig_avail,
                            eligible_at=eligible_at,
                            cutoff_at=open_entry_cutoffs[2],
                            trade_day=open_entry_day,
                            is_forced=False,
                        )

            # 柱末因果检查波动率自适应追踪止损与动态止盈（仅使用已完结柱收盘价，次柱/下一报价执行）
            if (
                open_entry_time is not None
                and open_entry_day is not None
                and open_entry_cutoffs is not None
                and (cfg.trailing_stop_vol_mult > 0.0 or cfg.take_profit_vol_mult > 0.0)
            ):
                curr_close = float(bar.close_price)
                if curr_close > open_peak_close:
                    open_peak_close = curr_close
                if bar_avail > open_entry_time:
                    bar_vol = self._compute_causal_bar_vol(bars, idx)
                    if bar_vol > 0.0:
                        stop_reason: str | None = None
                        if cfg.trailing_stop_vol_mult > 0.0 and open_peak_close > 0.0:
                            stop_dist = max(1e-4, cfg.trailing_stop_vol_mult * bar_vol)
                            if curr_close <= open_peak_close * (1.0 - stop_dist):
                                stop_reason = "TRAILING_STOP"
                        if stop_reason is None and cfg.take_profit_vol_mult > 0.0 and open_entry_price > 0.0:
                            tp_dist = (
                                max(1e-4, cfg.take_profit_vol_mult * bar_vol)
                                + cfg.fee_rule.sell_fee_rate
                                + effective_spread
                            )
                            if curr_close >= open_entry_price * (1.0 + tp_dist):
                                stop_reason = "TAKE_PROFIT"
                        if stop_reason is not None:
                            _try_execute_sell(
                                reason=stop_reason,
                                signal_idx=idx,
                                signal_time=bar_avail,
                                eligible_at=bar_avail + total_delay,
                                cutoff_at=open_entry_cutoffs[2],
                                trade_day=open_entry_day,
                                is_forced=False,
                            )

            # 按扣卖出费后的可变现净值记录每个估值点，用于计算回撤与按日收益
            val_bid = self._latest_valuation_bid(as_of=bar_avail, bar=bar, quotes=sorted_quotes)
            net_eq = ledger.get_net_realizable_equity(val_bid)
            valuation_equities.append(net_eq)
            daily_equity[day_key] = net_eq

        # 序列结束时，若仍有未平仓位则触发最终强制退出校验
        if open_entry_time is not None and open_entry_cutoffs is not None:
            _enforce_open_position_deadlines(open_entry_cutoffs[2], max(0, len(bars) - 1))
            # 更新末日可变现净值
            last_bar = bars[-1]
            last_day = self.trading_day_key(self._bar_open_utc(last_bar))
            last_bid = self._latest_valuation_bid(
                as_of=self._bar_avail_utc(last_bar), bar=last_bar, quotes=sorted_quotes
            )
            final_eq = ledger.get_net_realizable_equity(last_bid)
            valuation_equities.append(final_eq)
            daily_equity[last_day] = final_eq
        else:
            final_eq = valuation_equities[-1]

        snap_end = ledger.take_snapshot()
        realized_pnl_cny = round(snap_end.realized_pnl, 2)
        if snap_end.gold_total_g > 1e-8 and open_positions_at_boundary == 0:
            open_positions_at_boundary += 1
            exit_failures += 1

        eq_arr = np.asarray(valuation_equities, dtype=np.float64)
        peaks = np.maximum.accumulate(eq_arr)
        drawdowns = (peaks - eq_arr) / np.maximum(peaks, 1e-8)
        mdd_pct = float(np.max(drawdowns)) * 100.0 if len(drawdowns) > 0 else 0.0

        # 按交易日净值收益率计算年化夏普
        sorted_days = sorted(daily_equity.keys())
        day_eq_vals = [cfg.initial_cash_cny, *(daily_equity[d] for d in sorted_days)]
        day_arr = np.asarray(day_eq_vals, dtype=np.float64)
        daily_rets = np.diff(day_arr) / np.maximum(day_arr[:-1], 1e-8)
        std = float(np.std(daily_rets)) if len(daily_rets) >= 2 else 0.0
        daily_sharpe = (float(np.mean(daily_rets)) / std) * math.sqrt(252.0) if std > 1e-9 else 0.0

        total_ret_pct = (final_eq / cfg.initial_cash_cny - 1.0) * 100.0
        win_rate = (wins / trade_count) if trade_count > 0 else 0.0
        fee_drag_pct = ((total_fee_cny + total_slippage_cny) / cfg.initial_cash_cny) * 100.0
        turnover_ratio = total_turnover_cny / cfg.initial_cash_cny

        return IntradayReplayResult(
            total_net_return_pct=round(total_ret_pct, 4),
            realized_net_pnl_cny=realized_pnl_cny,
            sharpe_ratio=round(daily_sharpe, 4),
            max_drawdown_pct=round(mdd_pct, 4),
            win_rate=round(win_rate, 4),
            trade_count=trade_count,
            active_trade_days=len(active_days),
            fee_drag_pct=round(fee_drag_pct, 4),
            fee_cost_cny=round(total_fee_cny, 2),
            slippage_cost_cny=round(total_slippage_cny, 2),
            turnover_ratio=round(turnover_ratio, 4),
            blocked_by_state_or_risk=blocked_count,
            rejected_orders=rejected_orders,
            exit_failures=exit_failures,
            open_positions_at_boundary=open_positions_at_boundary,
            execution_accepted=open_positions_at_boundary == 0,
            fills=fills,
            daily_equity_series=daily_equity,
        )
