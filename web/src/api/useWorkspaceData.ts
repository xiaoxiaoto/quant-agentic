import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./client";
import { replaceEqualDeep } from "./structuralSharing";
import type { AlertPayload } from "./types";

const QUERIES = {
  live: api.getLiveStatus,
  models: api.getModelStatus,
  news: (signal: AbortSignal) => api.getNewsOverview(50, signal),
  products: api.getReferenceProducts,
  holdings: api.getJdHoldings,
  jdAuth: api.getJdAuthStatus,
  jdSimAuto: api.getJdSimAutoStatus,
  quotes: api.getAllQuoteStatuses,
  alerts: (signal: AbortSignal) => api.listAlerts(30, signal),
  orders: (signal: AbortSignal) => api.listOrders(signal),
  reconciliation: (signal: AbortSignal) => api.listReconciliationReports(15, signal),
};

export type QueryKey = keyof typeof QUERIES;

export const QUERY_LABELS: Record<QueryKey, string> = {
  live: "实盘状态",
  models: "模型状态",
  news: "资讯",
  products: "品种清单",
  holdings: "京东持仓",
  jdAuth: "京东账号",
  jdSimAuto: "京东模拟盘守护",
  quotes: "行情",
  alerts: "交易提醒",
  orders: "订单",
  reconciliation: "对账记录",
};

/**
 * 分级刷新周期（Tiered Scan Rate）：按资源变更频率控制前台定时轮询间隔，
 * 避免静态/低频接口每 10 秒重复打击 SQLite。
 */
export const QUERY_STALE_MS: Record<QueryKey, number> = {
  products: Number.POSITIVE_INFINITY,
  models: 60_000,
  news: 60_000,
  reconciliation: 60_000,
  jdAuth: 30_000,
  holdings: 30_000,
  orders: 30_000,
  live: 10_000,
  quotes: 10_000,
  alerts: 10_000,
  jdSimAuto: 10_000,
};

const SCREEN_QUERIES: QueryKey[] = ["live", "products", "quotes"];
const CORE_QUERIES: QueryKey[] = [
  "live",
  "models",
  "news",
  "products",
  "quotes",
  "holdings",
  "jdAuth",
  "jdSimAuto",
  "alerts",
  "reconciliation",
];

type QueryState = {
  [K in QueryKey]?: {
    data?: Awaited<ReturnType<(typeof QUERIES)[K]>>;
    updatedAt?: string;
    failed: boolean;
  };
};

export type WorkspaceTab = "overview" | "markets" | "news" | "portfolio" | "research" | "accounts";

export interface RefreshOptions {
  /** 是否跳过分级 staleTime 限制（例如页面从隐藏恢复可见时立即校准）。 */
  bypassStale?: boolean;
}

function isKeyRelevantToTab(key: QueryKey, tab: WorkspaceTab | undefined): boolean {
  if (!tab) return true;
  if (key === "models") return tab === "news" || tab === "research";
  if (key === "news") return tab === "news" || tab === "overview";
  if (key === "reconciliation") return tab === "portfolio";
  if (key === "jdSimAuto" || key === "alerts") return tab === "overview" || tab === "portfolio";
  if (key === "quotes") return tab === "overview" || tab === "markets" || tab === "portfolio";
  if (key === "holdings") return tab === "overview" || tab === "portfolio" || tab === "accounts";
  if (key === "jdAuth") return tab === "overview" || tab === "portfolio" || tab === "accounts";
  return true;
}

export function useWorkspaceData(
  autoRefresh: boolean,
  screenOnly = false,
  includeOrders = false,
  activeTab?: WorkspaceTab
) {
  const [queries, setQueries] = useState<QueryState>({});
  const [refreshing, setRefreshing] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const active = useRef<AbortController | null>(null);
  const ordersControllerRef = useRef<AbortController | null>(null);
  const scopedControllersRef = useRef<Set<AbortController>>(new Set());
  const seqRef = useRef<Partial<Record<QueryKey, number>>>({});
  const lastFetchedAtRef = useRef<Partial<Record<QueryKey, number>>>({});
  const productsLoadedRef = useRef(false);
  const includeOrdersRef = useRef(includeOrders);
  includeOrdersRef.current = includeOrders;
  const activeTabRef = useRef<WorkspaceTab | undefined>(activeTab);
  activeTabRef.current = activeTab;

  const activeKeys: QueryKey[] = screenOnly
    ? SCREEN_QUERIES
    : includeOrders
      ? [...CORE_QUERIES, "orders"]
      : CORE_QUERIES;

  const nextSeq = (key: QueryKey): number => {
    const next = (seqRef.current[key] ?? 0) + 1;
    seqRef.current[key] = next;
    return next;
  };

  const applyUpdates = useCallback((updates: QueryState) => {
    const updateKeys = Object.keys(updates) as QueryKey[];
    if (updateKeys.length === 0) return;

    setQueries((previous) => {
      let changed = false;
      const merged: QueryState = { ...previous };

      const applyPatch = <K extends QueryKey>(key: K) => {
        const patch = updates[key];
        if (!patch) return;
        const prevEntry = previous[key];

        if (patch.failed) {
          if (prevEntry?.failed) return;
          merged[key] = { ...prevEntry, failed: true };
          changed = true;
          return;
        }

        const sharedData =
          prevEntry && prevEntry.data !== undefined
            ? replaceEqualDeep(prevEntry.data, patch.data)
            : patch.data;

        // 若数据引用经结构共享后完全未变，且之前已是成功态并记录过 updatedAt，直接保活旧切片引用
        if (
          prevEntry &&
          !prevEntry.failed &&
          prevEntry.updatedAt &&
          Object.is(sharedData, prevEntry.data)
        ) {
          return;
        }

        merged[key] = {
          data: sharedData,
          updatedAt: patch.updatedAt,
          failed: false,
        } as QueryState[K];
        changed = true;
      };

      for (const key of updateKeys) {
        applyPatch(key);
      }

      return changed ? merged : previous;
    });
  }, []);

  const refresh = useCallback(
    async (priority = true, options?: RefreshOptions) => {
      if (!priority && active.current) return;
      if (!priority && typeof document !== "undefined" && document.hidden) return;
      const includesOrders = !screenOnly && priority && includeOrdersRef.current;
      active.current?.abort();
      if (includesOrders) {
        ordersControllerRef.current?.abort();
        ordersControllerRef.current = null;
      }
      const controller = new AbortController();
      active.current = controller;
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(8000)]);
      if (priority) setRefreshing(true);

      const baseKeys: QueryKey[] = screenOnly
        ? SCREEN_QUERIES
        : includesOrders
          ? [...CORE_QUERIES, "orders"]
          : CORE_QUERIES;
      const tab = activeTabRef.current;
      const now = Date.now();
      const bypassStale = options?.bypassStale ?? false;

      const keys = priority
        ? baseKeys
        : baseKeys.filter((k) => {
            if (k === "products" && productsLoadedRef.current) return false;
            if (!isKeyRelevantToTab(k, tab)) return false;
            if (!bypassStale) {
              const lastFetchedAt = lastFetchedAtRef.current[k];
              if (lastFetchedAt !== undefined && now - lastFetchedAt < QUERY_STALE_MS[k]) {
                return false;
              }
            }
            return true;
          });

      if (keys.length === 0) {
        if (active.current === controller) {
          active.current = null;
          if (priority) setRefreshing(false);
        }
        return;
      }

      const seqs = Object.fromEntries(keys.map((key) => [key, nextSeq(key)])) as Record<
        QueryKey,
        number
      >;
      const updates: QueryState = {};

      const read = async <K extends QueryKey>(key: K) => {
        try {
          const data = await QUERIES[key](signal);
          if (controller.signal.aborted || seqRef.current[key] !== seqs[key]) return false;
          const updatedAt = new Date().toISOString();
          lastFetchedAtRef.current[key] = Date.now();
          if (key === "products") productsLoadedRef.current = true;
          updates[key] = { data, updatedAt, failed: false } as QueryState[K];
          return true;
        } catch {
          if (!controller.signal.aborted && seqRef.current[key] === seqs[key]) {
            updates[key] = { failed: true } as QueryState[K];
          }
          return false;
        }
      };

      const results = await Promise.all(keys.map(read));
      if (active.current === controller) {
        active.current = null;
        applyUpdates(updates);
        if (results.some(Boolean)) setLastUpdated(new Date().toISOString());
        setRefreshing(false);
      }
    },
    [applyUpdates, screenOnly]
  );

  /**
   * 精准查询失效（Query Invalidation）：仅重新拉取受写操作影响的指定切片，
   * 不中止或重拉无关接口。
   */
  const invalidate = useCallback(
    async (targetKeys: readonly QueryKey[]) => {
      const uniqueKeys = Array.from(new Set(targetKeys));
      if (uniqueKeys.length === 0) return;

      const controller = new AbortController();
      scopedControllersRef.current.add(controller);
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(8000)]);
      const seqs = Object.fromEntries(uniqueKeys.map((key) => [key, nextSeq(key)])) as Record<
        QueryKey,
        number
      >;
      const updates: QueryState = {};

      const read = async <K extends QueryKey>(key: K) => {
        try {
          const data = await QUERIES[key](signal);
          if (controller.signal.aborted || seqRef.current[key] !== seqs[key]) return false;
          const updatedAt = new Date().toISOString();
          lastFetchedAtRef.current[key] = Date.now();
          if (key === "products") productsLoadedRef.current = true;
          updates[key] = { data, updatedAt, failed: false } as QueryState[K];
          return true;
        } catch {
          if (!controller.signal.aborted && seqRef.current[key] === seqs[key]) {
            updates[key] = { failed: true } as QueryState[K];
          }
          return false;
        }
      };

      try {
        const results = await Promise.all(uniqueKeys.map(read));
        if (!controller.signal.aborted) {
          applyUpdates(updates);
          if (results.some(Boolean)) setLastUpdated(new Date().toISOString());
        }
      } finally {
        scopedControllersRef.current.delete(controller);
      }
    },
    [applyUpdates]
  );

  useEffect(() => {
    void refresh();
    return () => {
      active.current?.abort();
      active.current = null;
      ordersControllerRef.current?.abort();
      ordersControllerRef.current = null;
      for (const ctrl of scopedControllersRef.current) {
        ctrl.abort();
      }
      scopedControllersRef.current.clear();
    };
  }, [refresh]);

  const prevIncludeOrdersRef = useRef(includeOrders);
  const prevScreenOnlyRef = useRef(screenOnly);

  useEffect(() => {
    const wasIncludeOrders = prevIncludeOrdersRef.current;
    const wasScreenOnly = prevScreenOnlyRef.current;
    prevIncludeOrdersRef.current = includeOrders;
    prevScreenOnlyRef.current = screenOnly;

    // 首屏挂载或 screenOnly 切换已由上方 refresh() 统一拉取 orders，此处仅处理运行期懒开启
    if (screenOnly || !includeOrders) return;
    if (wasScreenOnly !== screenOnly || wasIncludeOrders) return;
    ordersControllerRef.current?.abort();
    const controller = new AbortController();
    ordersControllerRef.current = controller;
    const seq = nextSeq("orders");
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(8000)]);
    void (async () => {
      try {
        const data = await QUERIES.orders(signal);
        if (controller.signal.aborted || seqRef.current.orders !== seq) return;
        const updatedAt = new Date().toISOString();
        lastFetchedAtRef.current.orders = Date.now();
        applyUpdates({ orders: { data, updatedAt, failed: false } });
      } catch {
        if (!controller.signal.aborted && seqRef.current.orders === seq) {
          applyUpdates({ orders: { failed: true } });
        }
      } finally {
        if (ordersControllerRef.current === controller) {
          ordersControllerRef.current = null;
        }
      }
    })();
    return () => {
      controller.abort();
      if (ordersControllerRef.current === controller) {
        ordersControllerRef.current = null;
      }
    };
  }, [applyUpdates, includeOrders, screenOnly]);

  const prevTabRef = useRef<WorkspaceTab | undefined>(activeTab);
  useEffect(() => {
    if (screenOnly || !activeTab) return;
    if (prevTabRef.current === activeTab) return;
    prevTabRef.current = activeTab;
    void refresh(false, { bypassStale: true });
  }, [activeTab, refresh, screenOnly]);

  useEffect(() => {
    if (!autoRefresh) return;
    const timer = window.setInterval(() => {
      if (typeof document === "undefined" || !document.hidden) {
        void refresh(false);
      }
    }, 10000);
    const handleVisibilityChange = () => {
      if (typeof document !== "undefined" && !document.hidden) {
        void refresh(false, { bypassStale: true });
      }
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [autoRefresh, refresh]);

  const rememberAlert = useCallback((alert: AlertPayload) => {
    setQueries((previous) => {
      const data = previous.alerts?.data ?? [];
      if (data.some((item) => item.alert_id === alert.alert_id)) return previous;
      return {
        ...previous,
        alerts: {
          ...previous.alerts,
          failed: false,
          updatedAt: previous.alerts?.updatedAt ?? new Date().toISOString(),
          data: [alert, ...data],
        },
      };
    });
  }, []);

  return { queries, activeKeys, lastUpdated, refreshing, refresh, invalidate, rememberAlert };
}
