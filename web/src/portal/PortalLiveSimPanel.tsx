import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type {
  AlertPayload,
  JDSimAutoTradeStatus,
  JDSimDailyTradesResponse,
  JDSimPaperStatusResponse,
  LiveStatusResponse,
} from "../api/types";
import type { LedgerActionResult, SimulationStepFeedback } from "./portalData";
import { formatBjtDateTime, formatBjtTime, getBjtTodayDateString } from "./portalTime";

interface PortalLiveSimPanelProps {
  liveStatus: LiveStatusResponse | null;
  liveFailed?: boolean;
  jdSimAutoStatus: JDSimAutoTradeStatus | null;
  jdSimAutoFailed?: boolean;
  alerts: AlertPayload[];
  alertsFailed?: boolean;
  lastStepFeedback: SimulationStepFeedback | null;
  busyAction: string | null;
  onRunAction: (key: string, fn: (() => Promise<LedgerActionResult>) | undefined) => Promise<void>;
  onRunLiveStep?: () => Promise<LedgerActionResult>;
  onStepPaper?: () => Promise<LedgerActionResult>;
  onToggleKillSwitch?: (resume: boolean) => Promise<LedgerActionResult>;
  onConfirmAlert?: (alertId: string) => Promise<LedgerActionResult>;
  onDeclineAlert?: (alertId: string) => Promise<LedgerActionResult>;
  onExecuteAlert?: (
    alertId: string,
    payload: { filled_grams: number; filled_price: number; fee?: number; bank_order_id?: string }
  ) => Promise<LedgerActionResult>;
}

const ACTION_LABELS: Record<string, string> = {
  BUY: "买入",
  SELL: "卖出",
  HOLD: "持有观望",
  ABSTAIN: "空仓观望",
};

const RISK_STATE_LABELS: Record<string, { label: string; tone: "ok" | "stale" | "ref" }> = {
  NORMAL: { label: "风控正常", tone: "ok" },
  NO_NEW_RISK: { label: "禁止开新仓", tone: "stale" },
  REDUCE_ONLY: { label: "仅允许减仓", tone: "stale" },
  HALT_RECONCILE: { label: "对账停机", tone: "stale" },
};

const ALERT_STATE_LABELS: Record<string, { label: string; tone: "ok" | "stale" | "ref" }> = {
  ALERT_SENT: { label: "待确认", tone: "stale" },
  USER_CONFIRMED: { label: "已确认待执行", tone: "ok" },
  USER_DECLINED: { label: "已忽略", tone: "ref" },
  USER_EXECUTED: { label: "已登记成交", tone: "ok" },
  EXPIRED: { label: "已过期", tone: "ref" },
};

function readNumberField(source: unknown, keys: string[]): number | null {
  if (!source || typeof source !== "object") return null;
  const obj = source as Record<string, unknown>;
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === "number" && Number.isFinite(val)) return val;
    if (typeof val === "string" && val.trim() !== "") {
      const parsed = Number(val);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  const nested = obj.data ?? obj.resultData ?? obj.result;
  if (nested && typeof nested === "object") {
    return readNumberField(nested, keys);
  }
  return null;
}

function formatCny(value: number, signed = false): string {
  const formatted = Math.abs(value).toLocaleString("zh-CN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (!signed) return `¥${formatted}`;
  return `${value >= 0 ? "+" : "-"}¥${formatted}`;
}

export function PortalLiveSimPanel({
  liveStatus,
  liveFailed = false,
  jdSimAutoStatus,
  jdSimAutoFailed = false,
  alerts,
  alertsFailed = false,
  lastStepFeedback,
  busyAction,
  onRunAction,
  onRunLiveStep,
  onStepPaper,
  onToggleKillSwitch,
  onConfirmAlert,
  onDeclineAlert,
  onExecuteAlert,
}: PortalLiveSimPanelProps) {
  const [jdDailyTrades, setJdDailyTrades] = useState<JDSimDailyTradesResponse | null>(null);
  const [jdPaperStatus, setJdPaperStatus] = useState<JDSimPaperStatusResponse | null>(null);
  const [jdRemoteLoading, setJdRemoteLoading] = useState(false);
  const [jdRemoteError, setJdRemoteError] = useState<string | null>(null);

  const [execAlertId, setExecAlertId] = useState<string | null>(null);
  const [execGrams, setExecGrams] = useState("");
  const [execPrice, setExecPrice] = useState("");
  const [execFee, setExecFee] = useState("0");

  const jdLoggedIn = Boolean(liveStatus?.jd_logged_in && !liveStatus?.jd_token_expired);

  const loadJdRemoteSim = useCallback(
    async (signal?: AbortSignal) => {
      if (!jdLoggedIn) {
        setJdDailyTrades(null);
        setJdPaperStatus(null);
        setJdRemoteError(null);
        return;
      }
      setJdRemoteLoading(true);
      setJdRemoteError(null);
      const today = getBjtTodayDateString();
      const [statusResult, tradesResult] = await Promise.allSettled([
        api.getJdPaperStatus(signal),
        api.getJdPaperTrades(today, signal),
      ]);
      if (signal?.aborted) return;
      if (statusResult.status === "fulfilled") {
        setJdPaperStatus(statusResult.value);
      }
      if (tradesResult.status === "fulfilled") {
        setJdDailyTrades(tradesResult.value);
      }
      if (statusResult.status === "rejected" && tradesResult.status === "rejected") {
        const msg =
          statusResult.reason instanceof Error
            ? statusResult.reason.message
            : "京东远程模拟盘接口读取失败";
        setJdRemoteError(msg);
      }
      setJdRemoteLoading(false);
    },
    [jdLoggedIn]
  );

  useEffect(() => {
    if (!jdLoggedIn) {
      setJdDailyTrades(null);
      setJdPaperStatus(null);
      setJdRemoteError(null);
      return;
    }
    const controller = new AbortController();
    void loadJdRemoteSim(controller.signal);
    return () => controller.abort();
  }, [jdLoggedIn, loadJdRemoteSim, jdSimAutoStatus?.trade_count]);

  const killSwitchActive = Boolean(liveStatus?.kill_switch_active);
  const riskMeta =
    RISK_STATE_LABELS[liveStatus?.risk_state ?? ""] ?? {
      label: liveStatus?.risk_state ?? "待连接",
      tone: "ref" as const,
    };

  const autoBadge = (() => {
    if (jdSimAutoFailed) return { text: "读取失败", tone: "stale" as const };
    if (!jdSimAutoStatus) return { text: "待连接", tone: "ref" as const };
    switch (jdSimAutoStatus.last_status) {
      case "halted":
        return { text: "急停拦截中", tone: "stale" as const };
      case "auth_required":
        return { text: "等待京东授权", tone: "stale" as const };
      case "error":
      case "jd_error":
        return { text: "守护异常", tone: "stale" as const };
      case "traded":
        return { text: "已自动下单", tone: "ok" as const };
      default:
        return jdSimAutoStatus.running
          ? { text: "守护运行中", tone: "ok" as const }
          : jdSimAutoStatus.enabled
            ? { text: "已启用待运行", tone: "ref" as const }
            : { text: "未启用", tone: "ref" as const };
    }
  })();

  const jdSimCash =
    readNumberField(jdPaperStatus?.account, ["availableAmount", "availableCash", "cashAvailable", "balance"]) ??
    readNumberField(jdPaperStatus?.overview, ["availableAmount", "availableCash", "cashAvailable", "balance"]);
  const jdSimTotalAsset =
    readNumberField(jdPaperStatus?.overview, ["totalAsset", "totalAssets", "totalAmount", "netAsset"]) ??
    readNumberField(jdPaperStatus?.account, ["totalAsset", "totalAssets", "totalAmount"]);
  const jdSimHoldingGrams =
    readNumberField(jdPaperStatus?.overview, ["totalGram", "holdGram", "holdingGram", "goldGram"]) ??
    readNumberField(jdPaperStatus?.account, ["totalGram", "holdGram", "holdingGram"]);
  const jdSimPnl =
    readNumberField(jdPaperStatus?.overview, ["totalIncome", "totalProfit", "floatingProfit", "profit"]) ??
    readNumberField(jdPaperStatus?.account, ["totalIncome", "totalProfit"]);

  const actionableAlerts = alerts.filter(
    (item) => item.state === "ALERT_SENT" || item.state === "USER_CONFIRMED"
  );
  const recentAlerts = alerts.slice(0, 6);

  const openExecuteForm = (alert: AlertPayload) => {
    setExecAlertId(alert.alert_id);
    setExecGrams(String(alert.suggested_grams));
    const defaultPrice = alert.action === "BUY" ? alert.current_ask_price : alert.current_bid_price;
    setExecPrice(defaultPrice > 0 ? defaultPrice.toFixed(2) : "");
    setExecFee("0");
  };

  const handleSubmitExecute = (alertId: string) => {
    if (!onExecuteAlert) return;
    const gramsVal = Number(execGrams);
    const priceVal = Number(execPrice);
    const feeVal = execFee.trim() === "" ? 0 : Number(execFee);
    if (!Number.isFinite(gramsVal) || gramsVal <= 0 || !Number.isFinite(priceVal) || priceVal <= 0) {
      return;
    }
    void onRunAction(`alert-execute-${alertId}`, async () => {
      const res = await onExecuteAlert(alertId, {
        filled_grams: gramsVal,
        filled_price: priceVal,
        ...(Number.isFinite(feeVal) && feeVal >= 0 ? { fee: feeVal } : {}),
      });
      if (res.ok) setExecAlertId(null);
      return res;
    });
  };

  const quantSummary = jdSimAutoStatus?.last_quant_summary ?? null;

  return (
    <div className="ledger-sim-grid" aria-label="实盘评估与远程模拟盘控制台">
      {/* 左卡：实盘信号评估、本地模拟单步推演、风控急停与交易提醒 */}
      <div className="ledger-card">
        <div className="ledger-card-head">
          <div>
            <strong>实盘模拟与风控闭环</strong>
            <span className="sub">
              {liveStatus
                ? liveStatus.is_trading_session
                  ? "交易时段内"
                  : "非交易时段"
                : liveFailed
                  ? "后端状态读取失败"
                  : "连接中"}
            </span>
          </div>
          <div className="ledger-head-actions">
            <span className={`mkt-tag ${killSwitchActive ? "stale" : riskMeta.tone}`}>
              {killSwitchActive ? "急停已激活" : riskMeta.label}
            </span>
            <button
              type="button"
              className="account-btn ledger-btn-emerald"
              disabled={busyAction !== null || liveFailed || !onRunLiveStep}
              onClick={() => void onRunAction("live-step", onRunLiveStep)}
            >
              {busyAction === "live-step" ? "评估中…" : "单步实盘评估"}
            </button>
            <button
              type="button"
              className="account-btn gold"
              disabled={busyAction !== null || liveFailed || !onStepPaper}
              onClick={() => void onRunAction("paper-step", onStepPaper)}
            >
              {busyAction === "paper-step" ? "推演中…" : "单步本地模拟"}
            </button>
            <button
              type="button"
              className={`account-btn ${killSwitchActive ? "ledger-btn-emerald" : "ledger-btn-danger"}`}
              disabled={busyAction !== null || liveFailed || !onToggleKillSwitch}
              onClick={() =>
                void onRunAction("kill-switch", () =>
                  onToggleKillSwitch ? onToggleKillSwitch(killSwitchActive) : Promise.resolve({ ok: false, message: "不可用" })
                )
              }
            >
              {busyAction === "kill-switch"
                ? "处理中…"
                : killSwitchActive
                  ? "解除急停"
                  : "人工急停"}
            </button>
          </div>
        </div>

        <div className="ledger-custody-body">
          {/* 最近一次手动评估/推演结果 */}
          {lastStepFeedback && (
            <div className="ledger-sim-box" role="status">
              <div className="ledger-sim-box-head">
                <strong>
                  {lastStepFeedback.kind === "live" ? "最近实盘信号评估" : "最近本地模拟推演"}
                </strong>
                <span>{formatBjtDateTime(lastStepFeedback.at)}</span>
              </div>
              <p className="ledger-sim-msg">{lastStepFeedback.result.message}</p>
              {lastStepFeedback.result.risk_violations.length > 0 && (
                <p className="ledger-sim-warn">
                  风控拦截：{lastStepFeedback.result.risk_violations.join("、")}
                </p>
              )}
              {lastStepFeedback.kind === "live" &&
                lastStepFeedback.result.strategy_results &&
                lastStepFeedback.result.strategy_results.length > 0 && (
                  <ul className="ledger-strategy-list">
                    {lastStepFeedback.result.strategy_results.map((item) => (
                      <li key={item.strategy_id}>
                        <span className="ledger-strategy-name">
                          {item.strategy_label}
                          {item.is_primary ? "（主策略）" : ""}
                        </span>
                        <span className="ledger-strategy-meta">
                          {item.approved_decision
                            ? `${ACTION_LABELS[item.approved_decision.action] ?? item.approved_decision.action} ${item.approved_decision.delta_g}g`
                            : "无决策"}
                          {item.prediction
                            ? ` · 净收益 ${(item.prediction.expected_net_return * 100).toFixed(2)}% / LCB ${(item.prediction.net_return_lcb * 100).toFixed(2)}%`
                            : ""}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
            </div>
          )}

          {/* 交易提醒队列 */}
          <div className="ledger-sim-subhead">
            <strong>
              实盘合规提醒队列
              <span>
                {actionableAlerts.length > 0
                  ? ` · 待处理 ${actionableAlerts.length} 条`
                  : ` · 共 ${alerts.length} 条`}
              </span>
            </strong>
            {alertsFailed && <span className="ledger-warn-text">提醒接口读取失败</span>}
          </div>

          {recentAlerts.length === 0 ? (
            <div className="ledger-sim-empty">
              暂无实盘交易提醒，点击「单步实盘评估」可基于最新行情与模型实时生成信号。
            </div>
          ) : (
            <ul className="ledger-alert-list">
              {recentAlerts.map((alert) => {
                const stateMeta =
                  ALERT_STATE_LABELS[alert.state] ?? { label: alert.state, tone: "ref" as const };
                const canConfirm = alert.state === "ALERT_SENT";
                const canExecute = alert.state === "ALERT_SENT" || alert.state === "USER_CONFIRMED";
                const side = alert.action.toUpperCase();
                return (
                  <li key={alert.alert_id} className="ledger-alert-item">
                    <div className="ledger-alert-top">
                      <div className="ledger-alert-title">
                        <span className={`ledger-dir ${side === "BUY" ? "buy" : side === "SELL" ? "sell" : "hold"}`}>
                          {ACTION_LABELS[side] ?? side}
                        </span>
                        <b>{alert.suggested_grams.toFixed(4)} g</b>
                        <span className="ledger-alert-meta">
                          买 ¥{alert.current_bid_price.toFixed(2)} / 卖 ¥{alert.current_ask_price.toFixed(2)} · 盈亏平衡 ¥
                          {alert.break_even_price.toFixed(2)}
                        </span>
                      </div>
                      <span className={`mkt-tag ${stateMeta.tone}`}>{stateMeta.label}</span>
                    </div>
                    <div className="ledger-alert-foot">
                      <span>
                        {alert.horizon_primary} · {formatBjtDateTime(alert.created_at)}
                        {alert.reason_codes.length > 0 ? ` · ${alert.reason_codes.join(", ")}` : ""}
                      </span>
                      {canExecute && (
                        <div className="ledger-alert-actions">
                          {canConfirm && onConfirmAlert && (
                            <button
                              type="button"
                              className="account-btn ledger-btn-emerald"
                              disabled={busyAction !== null}
                              onClick={() =>
                                void onRunAction(`alert-confirm-${alert.alert_id}`, () =>
                                  onConfirmAlert(alert.alert_id)
                                )
                              }
                            >
                              确认
                            </button>
                          )}
                          {canConfirm && onDeclineAlert && (
                            <button
                              type="button"
                              className="account-btn"
                              disabled={busyAction !== null}
                              onClick={() =>
                                void onRunAction(`alert-decline-${alert.alert_id}`, () =>
                                  onDeclineAlert(alert.alert_id)
                                )
                              }
                            >
                              忽略
                            </button>
                          )}
                          {onExecuteAlert && (
                            <button
                              type="button"
                              className="account-btn gold"
                              disabled={busyAction !== null}
                              onClick={() =>
                                execAlertId === alert.alert_id
                                  ? setExecAlertId(null)
                                  : openExecuteForm(alert)
                              }
                            >
                              {execAlertId === alert.alert_id ? "收起" : "登记成交"}
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                    {execAlertId === alert.alert_id && (
                      <div className="ledger-alert-exec-form">
                        <input
                          type="number"
                          step="0.0001"
                          min="0.0001"
                          value={execGrams}
                          onChange={(e) => setExecGrams(e.target.value)}
                          placeholder="成交克重"
                          aria-label="成交克重"
                        />
                        <input
                          type="number"
                          step="0.01"
                          min="0.01"
                          value={execPrice}
                          onChange={(e) => setExecPrice(e.target.value)}
                          placeholder="成交价"
                          aria-label="成交价"
                        />
                        <input
                          type="number"
                          step="0.01"
                          min="0"
                          value={execFee}
                          onChange={(e) => setExecFee(e.target.value)}
                          placeholder="手续费"
                          aria-label="手续费"
                        />
                        <button
                          type="button"
                          className="account-btn ledger-btn-emerald"
                          disabled={busyAction !== null}
                          onClick={() => handleSubmitExecute(alert.alert_id)}
                        >
                          提交成交
                        </button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      {/* 右卡：京东远程模拟盘守护、量化决策摘要与当日成交 */}
      <div className="ledger-card">
        <div className="ledger-card-head">
          <div>
            <strong>京东远程模拟盘 · 实盘模拟</strong>
            {jdSimAutoStatus?.last_run_at && (
              <span className="sub">最近轮询 {formatBjtTime(jdSimAutoStatus.last_run_at)}</span>
            )}
          </div>
          <div className="ledger-head-actions">
            <span className={`mkt-tag ${autoBadge.tone}`}>{autoBadge.text}</span>
            {jdLoggedIn && (
              <button
                type="button"
                className="account-btn"
                disabled={jdRemoteLoading}
                onClick={() => void loadJdRemoteSim()}
              >
                {jdRemoteLoading ? "刷新中…" : "刷新模拟盘"}
              </button>
            )}
          </div>
        </div>

        <div className="ledger-custody-body">
          <dl className="ledger-subkpis cols-3" aria-label="京东远程模拟盘运行指标">
            <div className="ledger-subkpi">
              <dt>守护通道 / 克重</dt>
              <dd className="gold">
                {jdSimAutoStatus ? `${jdSimAutoStatus.bank} · ${jdSimAutoStatus.trade_grams}g` : "—"}
              </dd>
              <p>周期 {jdSimAutoStatus ? `${jdSimAutoStatus.interval_seconds}s` : "—"}</p>
            </div>
            <div className="ledger-subkpi">
              <dt>轮询 / 成交</dt>
              <dd>
                {jdSimAutoStatus
                  ? `${jdSimAutoStatus.run_count} / ${jdSimAutoStatus.trade_count}`
                  : "—"}
              </dd>
              <p>自动守护累计</p>
            </div>
            <div className="ledger-subkpi">
              <dt>模拟账户资产</dt>
              <dd>{jdSimTotalAsset !== null ? formatCny(jdSimTotalAsset) : jdSimCash !== null ? formatCny(jdSimCash) : "—"}</dd>
              <p>
                {jdSimHoldingGrams !== null
                  ? `持仓 ${jdSimHoldingGrams.toFixed(4)}g`
                  : jdSimPnl !== null
                    ? `收益 ${formatCny(jdSimPnl, true)}`
                    : jdLoggedIn
                      ? "点击刷新读取"
                      : "需京东授权"}
              </p>
            </div>
          </dl>

          {quantSummary && (
            <div className="ledger-sim-box">
              <div className="ledger-sim-box-head">
                <strong>最近量化决策摘要</strong>
                <span>
                  {quantSummary.horizon ?? "—"} ·{" "}
                  {quantSummary.approved_action
                    ? (ACTION_LABELS[quantSummary.approved_action] ?? quantSummary.approved_action)
                    : "—"}
                </span>
              </div>
              <p className="ledger-sim-msg">{quantSummary.conclusion}</p>
              <dl className="ledger-quant-metrics">
                <div>
                  <dt>期望净收益</dt>
                  <dd>
                    {quantSummary.expected_net_return != null
                      ? `${(quantSummary.expected_net_return * 100).toFixed(2)}%`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>置信下界 LCB</dt>
                  <dd>
                    {quantSummary.net_return_lcb != null
                      ? `${(quantSummary.net_return_lcb * 100).toFixed(2)}%`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>预估胜率</dt>
                  <dd>
                    {quantSummary.win_probability != null
                      ? `${(quantSummary.win_probability * 100).toFixed(1)}%`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>往返成本</dt>
                  <dd>
                    {quantSummary.expected_cost != null
                      ? `${(quantSummary.expected_cost * 100).toFixed(2)}%`
                      : "—"}
                  </dd>
                </div>
              </dl>
              {quantSummary.risk_flag_details && quantSummary.risk_flag_details.length > 0 && (
                <ul className="ledger-risk-flag-list">
                  {quantSummary.risk_flag_details.map((item) => (
                    <li key={item.flag}>
                      <span className="mkt-tag stale">{item.kind}</span>
                      <span>{item.title}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {jdSimAutoStatus?.last_message && (
            <p className="ledger-sim-footnote">{jdSimAutoStatus.last_message}</p>
          )}

          {/* 今日京东远程模拟盘成交 */}
          <div className="ledger-sim-subhead">
            <strong>
              今日京东模拟成交
              <span>{Array.isArray(jdDailyTrades?.trades) ? ` · ${jdDailyTrades.trades.length} 笔` : ""}</span>
            </strong>
            {jdRemoteError && <span className="ledger-warn-text">{jdRemoteError}</span>}
          </div>

          {!jdLoggedIn ? (
            <div className="ledger-sim-empty">
              京东账号未授权，请在右上角「京东黄金账号」完成登录后查看远程模拟盘资产与今日成交。
            </div>
          ) : !Array.isArray(jdDailyTrades?.trades) || jdDailyTrades.trades.length === 0 ? (
            <div className="ledger-sim-empty">
              {jdRemoteLoading ? "正在读取今日京东模拟盘成交…" : "今日暂无京东远程模拟盘成交记录"}
            </div>
          ) : (
            <ul className="ledger-jd-trade-list">
              {jdDailyTrades.trades.slice(0, 5).map((t) => (
                <li key={t.trade_id}>
                  <span className={`ledger-dir ${t.direction === "BUY" ? "buy" : "sell"}`}>
                    {t.direction === "BUY" ? "买入" : "卖出"}
                  </span>
                  <span>
                    {t.bank_name} · <b>{t.grams.toFixed(4)}g</b>
                  </span>
                  <span className="ledger-gold-num">
                    {t.price != null ? `¥${t.price.toFixed(2)}` : "—"}
                  </span>
                  <time>{formatBjtTime(t.executed_at)}</time>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
