"""Kronos 日频回放和影子盘共用的风控与 RFQ 成交规则。"""

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from src.contracts.domains.decision import Decision
from src.contracts.domains.execution import RFQRequest
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DecisionAction, HoldingPeriod, RiskState, TradeDirection
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.execution.shadow_runner import ShadowRunner
from src.services.kronos.market import KronosMarket
from src.services.risk.risk_engine import RiskEngine


class KronosExecution:
    """统一积存金日频策略的意向与模拟成交。"""

    def __init__(self, fee: FeeRule, risk: RiskEngine, initial_cash: float, grams: float) -> None:
        self.fee = fee
        self.risk = risk
        self.initial_cash = initial_cash
        self.grams = grams
        self._rfq = RFQExecutionEngine(fee_rule=fee)

    def authorize(
        self,
        ledger: ShadowLedger,
        quote: QuoteRaw,
        direction: TradeDirection,
        order_id: str,
        expires: datetime,
        risk_state: RiskState,
        *,
        grams: float | None = None,
    ) -> tuple[Decision, RiskState, list[str]]:
        """按当前资产、风险状态和有效报价审核交易意向。"""
        stamp = KronosMarket.visible(quote)
        account = ledger.take_snapshot(stamp)
        delta = (grams or self.grams) if direction == TradeDirection.BUY else -account.gold_available_g
        decision = Decision(
            decision_id=order_id,
            decision_at=stamp,
            action=DecisionAction(direction.value),
            delta_g=delta,
            target_inventory_g=account.gold_total_g + delta,
            horizon_primary=HoldingPeriod.D1,
            expires_at=expires,
            reason_codes=["KRONOS_DAILY"],
        )
        daily, weekly = ledger.compute_period_pnl(stamp, quote.bid_price)
        return self.risk.check_decision(
            decision,
            account,
            quote.ask_price,
            quote.bid_price,
            risk_state,
            daily_pnl=daily,
            weekly_pnl=weekly,
        )

    def simulate(
        self,
        decision: Decision,
        quote: QuoteRaw,
        *,
        double_cost: bool = False,
    ) -> dict[str, Any] | None:
        """返回独立成交凭证，可由账本重复消费。"""
        if decision.action not in (DecisionAction.BUY, DecisionAction.SELL):
            return None
        request = RFQRequest(
            request_id=decision.decision_id,
            direction=TradeDirection(decision.action.value),
            grams=abs(decision.delta_g),
            decision_time=decision.decision_at,
            eligible_at=decision.decision_at,
        )
        if double_cost:
            mid = (quote.ask_price + quote.bid_price) / 2
            quote = quote.model_copy(
                update={"bid_price": 2 * quote.bid_price - mid, "ask_price": 2 * quote.ask_price - mid}
            )
        result = self._rfq.simulate_execution(request, [quote])
        if not result.is_filled or result.filled_at is None or result.filled_price is None:
            return None
        penalty = result.slippage_cny if double_cost else 0.0
        price = (
            result.filled_price + penalty if decision.action == DecisionAction.BUY else result.filled_price - penalty
        )
        return {
            "order_id": decision.decision_id,
            "direction": request.direction.value,
            "grams": result.filled_grams,
            "price": round(price, 4),
            "fee": result.fee_cny,
            "executed_at": result.filled_at.isoformat(),
            "quote_id": quote.quote_id,
            "quote_source": quote.source_id,
            "synthetic": quote.is_synthetic,
        }

    @staticmethod
    def affordable(ledger: ShadowLedger, fill: dict[str, Any]) -> bool:
        """按实际成交价和账本舍入规则核验可用资金或克重。"""
        account = ledger.take_snapshot()
        if fill["direction"] == TradeDirection.SELL:
            return fill["grams"] <= account.gold_available_g
        total = (Decimal(str(fill["price"])) * Decimal(str(fill["grams"]))).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )
        return total + Decimal(str(fill["fee"])) <= Decimal(str(account.cash_available))

    @staticmethod
    def book(ledger: ShadowLedger, fill: dict[str, Any]) -> None:
        """用成交凭证登记独立账本，订单号保持幂等。"""
        ShadowRunner.record_trade(
            ledger,
            TradeDirection(fill["direction"]),
            fill["order_id"],
            fill["grams"],
            fill["price"],
            fee=fill["fee"],
            timestamp=datetime.fromisoformat(fill["executed_at"]),
            bank_order_id=fill.get("bank_order_id"),
        )
