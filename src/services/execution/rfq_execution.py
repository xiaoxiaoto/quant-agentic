"""RFQ（报价接受）成交模型服务。

用于回测仿真与影子运行，替代交易所撮合模式：
成交价 = 决策后 eligible_at 起的最早可成交报价 + 延迟情景下的报价漂移 + 校准滑点
成交概率 = f(报价有效期, 点差状态, 波动状态, 临近开盘/事件)
"""

import uuid
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite

from src.commons.logging import LogManager
from src.contracts.domains.execution import RFQFillResult, RFQRequest
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, TradeDirection

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class RFQExecutionEngine:
    """RFQ（报价接受）成交仿真与撮合模型引擎。"""

    def __init__(
        self,
        fee_rule: FeeRule | None = None,
        max_quote_age_seconds: float = 60.0,
        manual_delay_drift_rate: float = 0.0002,
        prog_delay_drift_rate: float = 0.00005,
        max_fill_grams: float | None = None,
    ) -> None:
        if max_fill_grams is not None and (not isfinite(max_fill_grams) or max_fill_grams <= 0):
            raise ValueError("单笔最大可成交克重必须为正且有限")
        self._fee_rule = fee_rule or FeeRule()
        self._max_quote_age_s = max_quote_age_seconds
        self._manual_drift = manual_delay_drift_rate
        self._prog_drift = prog_delay_drift_rate
        self._max_fill_grams = max_fill_grams

    def _now(self) -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def _visible_at(quote: QuoteRaw) -> datetime:
        return max(quote.quote_at, quote.received_at, quote.available_at or quote.received_at)

    def _compute_fill_probability(
        self,
        quote: QuoteRaw,
        request: RFQRequest,
        spread_pct: float,
    ) -> float:
        """评估本次请求在当前市况下的接受成交概率。"""
        # 1. 基础成交率（程序化更高，人工稍低）
        base_prob = 0.98 if request.is_programmatic else 0.92

        # 2. 报价时效惩罚（按实际可执行时点与报价源时间之差评估，接近最大允许时效时按比例衰减）
        effective_at = max(self._visible_at(quote), request.eligible_at)
        quote_age = max((effective_at - quote.quote_at).total_seconds(), 0.0)
        if self._max_quote_age_s > 0 and quote_age > self._max_quote_age_s * 0.5:
            age_ratio = min((quote_age - self._max_quote_age_s * 0.5) / (self._max_quote_age_s * 0.5), 1.0)
            base_prob -= 0.35 * age_ratio

        # 3. 点差异常扩张惩罚（高波动下拒单率上升）
        if spread_pct > 0.002:  # 点差大于 20bp
            base_prob -= 0.15

        return max(min(base_prob, 1.0), 0.0)

    def _estimate_slippage(
        self,
        base_price: float,
        is_programmatic: bool,
        latency_drift_pct: float = 0.0,
    ) -> float:
        """根据执行路径情景与执行延迟窗口波动率估计不利漂移与滑点偏差。"""
        drift_rate = self._prog_drift if is_programmatic else self._manual_drift
        extra_drift = max(latency_drift_pct, 0.0) if isfinite(latency_drift_pct) else 0.0
        slippage = base_price * (drift_rate + extra_drift)
        return round(slippage, 4)

    def simulate_execution(
        self,
        request: RFQRequest,
        candidate_quotes: list[QuoteRaw],
        *,
        allow_prior_quote: bool = False,
    ) -> RFQFillResult:
        """在报价流中撮合执行 RFQ 请求。

        默认寻找 eligible_at 起的首条可成交报价；当 allow_prior_quote=True 时允许使用
        在 eligible_at 之前已可见的当前报价，但仍严格按实际执行时点校验报价是否过期。
        """
        if not isfinite(request.grams) or request.grams <= 0:
            raise ValueError("请求克重必须为正且有限")
        if request.limit_price is not None and (not isfinite(request.limit_price) or request.limit_price <= 0):
            raise ValueError("委托限价必须为正且有限")
        if request.eligible_at < request.decision_time:
            raise ValueError("可成交时间不得早于决策时间")
        fill_id = f"fill_{uuid.uuid4().hex[:10]}"

        # 1. 筛选有效报价：校验可成交性、时间边界与截至执行时点的报价时效
        eligible_quotes = sorted(
            (
                q
                for q in candidate_quotes
                if q.is_tradable
                and q.quality_state == DataQualityState.NORMAL
                and (allow_prior_quote or self._visible_at(q) >= request.eligible_at)
                and (max(self._visible_at(q), request.eligible_at) - q.quote_at).total_seconds()
                <= self._max_quote_age_s
                and isfinite(q.bid_price)
                and isfinite(q.ask_price)
                and 0 < q.bid_price <= q.ask_price
            ),
            key=self._visible_at,
        )
        if not eligible_quotes:
            return RFQFillResult(
                fill_id=fill_id,
                request_id=request.request_id,
                is_filled=False,
                rejection_reason="NO_ELIGIBLE_QUOTES_AFTER_DELAY",
            )

        target_quote = eligible_quotes[0]
        mid = (target_quote.bid_price + target_quote.ask_price) / 2.0
        spread = target_quote.ask_price - target_quote.bid_price
        spread_pct = spread / mid if mid > 0 else 0.0

        # 2. 评估成交概率
        fill_prob = self._compute_fill_probability(target_quote, request, spread_pct)
        if fill_prob < 0.5:
            return RFQFillResult(
                fill_id=fill_id,
                request_id=request.request_id,
                is_filled=False,
                rejection_reason=f"REJECTED_DUE_TO_LOW_ACCEPTANCE_PROBABILITY_{fill_prob:.2f}",
            )

        # 3. 计算实际成交价（客户买入看 ask_price，客户卖出看 bid_price）
        base_price = target_quote.ask_price if request.direction == TradeDirection.BUY else target_quote.bid_price
        slippage = self._estimate_slippage(base_price, request.is_programmatic, request.latency_drift_pct)

        if request.direction == TradeDirection.BUY:
            final_price = base_price + slippage
            fee_rate = self._fee_rule.buy_fee_rate
        else:
            final_price = max(base_price - slippage, 0.0)
            fee_rate = self._fee_rule.sell_fee_rate

        final_price = round(final_price, 4)

        # 4. 限价约束核验：买单成交价不得高于限价，卖单成交价不得低于限价
        if request.limit_price is not None:
            if request.direction == TradeDirection.BUY and final_price > request.limit_price:
                return RFQFillResult(
                    fill_id=fill_id,
                    request_id=request.request_id,
                    is_filled=False,
                    rejection_reason="LIMIT_PRICE_NOT_MET",
                )
            if request.direction == TradeDirection.SELL and final_price < request.limit_price:
                return RFQFillResult(
                    fill_id=fill_id,
                    request_id=request.request_id,
                    is_filled=False,
                    rejection_reason="LIMIT_PRICE_NOT_MET",
                )

        # 5. 容量上限约束：配置了单笔最大可成交克重时按部分成交、剩余撤销处理
        filled_grams = request.grams
        if self._max_fill_grams is not None and request.grams > self._max_fill_grams:
            filled_grams = float(Decimal(str(self._max_fill_grams)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
        total_trade_amount = Decimal(str(filled_grams)) * Decimal(str(final_price))
        fee_cny = float((total_trade_amount * Decimal(str(fee_rate))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        return RFQFillResult(
            fill_id=fill_id,
            request_id=request.request_id,
            is_filled=True,
            filled_price=final_price,
            filled_grams=filled_grams,
            fee_cny=fee_cny,
            slippage_cny=slippage,
            filled_at=max(self._visible_at(target_quote), request.eligible_at),
        )
