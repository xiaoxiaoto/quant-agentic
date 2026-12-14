import type { OrderEvent } from "../api/types";

/** 订单批次在先进先出核算下的持仓状态。 */
export type LotStatus = "HOLDING" | "PARTIAL" | "CLOSED" | "SELL" | "UNFILLED";

/** 附带 FIFO 持仓状态与浮盈信息的订单条目。 */
export interface EnrichedOrder {
  order: OrderEvent;
  lotStatus: LotStatus;
  remainingGrams: number;
  lotPnl: number | null;
}

function isOrderExecuted(state: string): boolean {
  return state === "FILLED" || state === "PARTIALLY_FILLED";
}

/** 按先进先出规则匹配买卖订单批次并核算剩余克重与当前浮盈。 */
export function computeFifoOrders(orders: OrderEvent[], currentPrice: number | null): EnrichedOrder[] {
  const buyLots: Array<{ idx: number; filled: number; remaining: number }> = [];
  const results: EnrichedOrder[] = orders.map((order) => ({
    order,
    lotStatus: !isOrderExecuted(order.state) ? "UNFILLED" : order.direction === "BUY" ? "HOLDING" : "SELL",
    remainingGrams: 0,
    lotPnl: null,
  }));

  orders.forEach((order, idx) => {
    if (!isOrderExecuted(order.state)) return;
    const grams = order.filled_grams ?? order.requested_grams;
    if (grams <= 0) return;
    if (order.direction === "BUY") {
      buyLots.push({ idx, filled: grams, remaining: grams });
    } else if (order.direction === "SELL") {
      let need = grams;
      for (const lot of buyLots) {
        if (lot.remaining <= 1e-7) continue;
        const take = Math.min(lot.remaining, need);
        lot.remaining = Math.max(0, Math.round((lot.remaining - take) * 10000) / 10000);
        need = Math.max(0, Math.round((need - take) * 10000) / 10000);
        if (need <= 1e-7) break;
      }
    }
  });

  for (const lot of buyLots) {
    const entry = results[lot.idx];
    entry.remainingGrams = lot.remaining;
    if (lot.remaining <= 1e-7) {
      entry.lotStatus = "CLOSED";
    } else if (lot.remaining + 1e-7 < lot.filled) {
      entry.lotStatus = "PARTIAL";
    } else {
      entry.lotStatus = "HOLDING";
    }
    if (lot.remaining > 1e-7 && currentPrice !== null && entry.order.execution_price != null) {
      entry.lotPnl = (currentPrice - entry.order.execution_price) * lot.remaining;
    }
  }

  return results;
}
