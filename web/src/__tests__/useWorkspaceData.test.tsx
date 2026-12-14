import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AlertPayload } from "../api/types";
import { useWorkspaceData } from "../api/useWorkspaceData";

describe("useWorkspaceData", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("rememberAlert 写入提醒、置位 failed=false 并去重", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "临时失败" }), {
        status: 500,
        headers: { "Content-Type": "application/json" },
      })
    );

    const { result } = renderHook(() => useWorkspaceData(false, false, false));
    await waitFor(() => {
      expect(result.current.queries.quotes?.failed).toBe(true);
    });

    const alert: AlertPayload = {
      alert_id: "alt_1",
      decision_id: "dec_1",
      created_at: "2026-05-10T00:00:00Z",
      expires_at: "2026-05-10T01:00:00Z",
      action: "BUY",
      suggested_grams: 2,
      current_bid_price: 600,
      current_ask_price: 601,
      spread: 1,
      break_even_price: 603,
      net_exit_loss_cny: 3,
      horizon_primary: "1w",
      reason_codes: [],
      risk_flags: [],
      state: "ALERT_SENT",
      disclaimer: "研究输出",
      is_reference_estimated: false,
      user_confirmed_at: null,
      user_executed_at: null,
    };

    act(() => {
      result.current.rememberAlert(alert);
      result.current.rememberAlert(alert);
    });

    expect(result.current.queries.alerts?.failed).toBe(false);
    expect(result.current.queries.alerts?.data).toHaveLength(1);
    expect(result.current.activeKeys).not.toContain("orders");
    expect(result.current.activeKeys).toContain("alerts");
    expect(result.current.activeKeys).toContain("jdSimAuto");
  });

  it("首屏仅拉取一次 orders 并包含 alerts/jdSimAuto，后台轮询在页面隐藏时暂停并按页签过滤", async () => {
    vi.useFakeTimers();
    try {
      const requestedUrls: string[] = [];
      vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        requestedUrls.push(url);
        if (url.includes("/quotes/live/products")) {
          return new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      });

      const hiddenSpy = vi.spyOn(document, "hidden", "get").mockReturnValue(false);
      renderHook(() => useWorkspaceData(true, false, true, "portfolio"));

      await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });

      // 首轮加载完成：orders 仅拉取 1 次，且包含实盘提醒 alerts 与京东模拟盘守护 jdSimAuto
      expect(requestedUrls.some((u) => u.includes("/quotes/live/products"))).toBe(true);
      expect(requestedUrls.filter((u) => u.includes("/ledger/orders"))).toHaveLength(1);
      expect(requestedUrls.some((u) => u.includes("/api/v1/alerts"))).toBe(true);
      expect(requestedUrls.some((u) => u.includes("/paper/jd/auto/status"))).toBe(true);
      requestedUrls.length = 0;

      // 页面隐藏期间不触发后台轮询
      hiddenSpy.mockReturnValue(true);
      await act(async () => {
        vi.advanceTimersByTime(10000);
        await Promise.resolve();
      });
      expect(requestedUrls).toHaveLength(0);

      // 页面恢复可见触发后台轮询：跳过 products、orders 以及非 portfolio 页签的 models，保留 portfolio 相关接口
      hiddenSpy.mockReturnValue(false);
      await act(async () => {
        document.dispatchEvent(new Event("visibilitychange"));
        await Promise.resolve();
        await Promise.resolve();
      });
      expect(requestedUrls.length).toBeGreaterThan(0);
      expect(requestedUrls.some((u) => u.includes("/quotes/live/products"))).toBe(false);
      expect(requestedUrls.some((u) => u.includes("/ledger/orders"))).toBe(false);
      expect(requestedUrls.some((u) => u.includes("/models/status"))).toBe(false);
      expect(requestedUrls.some((u) => u.includes("/api/v1/alerts"))).toBe(true);
      expect(requestedUrls.some((u) => u.includes("/paper/jd/auto/status"))).toBe(true);
      expect(requestedUrls.some((u) => u.includes("/reconciliation"))).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("后台轮询 refresh(false) 不应中断正在进行中的 orders 懒加载请求", async () => {
    let resolveOrders!: (res: Response) => void;
    let ordersAborted = false;
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/ledger/orders")) {
        init?.signal?.addEventListener("abort", () => {
          ordersAborted = true;
        });
        return new Promise<Response>((resolve) => {
          resolveOrders = resolve;
        });
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    });

    const { result, rerender } = renderHook(
      ({ includeOrders, tab }: { includeOrders: boolean; tab: "overview" | "portfolio" }) =>
        useWorkspaceData(false, false, includeOrders, tab),
      { initialProps: { includeOrders: false, tab: "overview" as "overview" | "portfolio" } }
    );
    await waitFor(() => {
      expect(result.current.refreshing).toBe(false);
    });

    rerender({ includeOrders: true, tab: "portfolio" });
    await act(async () => {
      await Promise.resolve();
    });

    // 触发后台轮询，不应 abort 进行中的 orders 请求
    await act(async () => {
      await result.current.refresh(false);
    });
    expect(ordersAborted).toBe(false);

    await act(async () => {
      resolveOrders(
        new Response(JSON.stringify([{ order_id: "ord_1" }]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
      await Promise.resolve();
    });
    await waitFor(() => {
      expect(result.current.queries.orders?.data).toHaveLength(1);
    });
  });

  it("后续刷新失败时标记 failed 并保留历史数据，卸载时中止进行中的轮询请求", async () => {
    let failQuotes = false;
    const pendingSignals: AbortSignal[] = [];
    let holdQuotes = false;

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/quotes/live/status")) {
        if (holdQuotes) {
          if (init?.signal) pendingSignals.push(init.signal);
          return new Promise<Response>(() => {});
        }
        if (failQuotes) {
          return Promise.resolve(
            new Response(JSON.stringify({ detail: "行情源超时" }), {
              status: 503,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify([{ product_code: "CZB-JCJ" }]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    });

    const { result, unmount } = renderHook(() => useWorkspaceData(true, true, false));
    await waitFor(() => {
      expect(result.current.queries.quotes?.data).toHaveLength(1);
      expect(result.current.queries.quotes?.failed).toBe(false);
    });

    // 后续刷新失败：应标记 failed=true 同时保留上次成功的 data
    failQuotes = true;
    await act(async () => {
      await result.current.refresh(true);
    });
    expect(result.current.queries.quotes?.failed).toBe(true);
    expect(result.current.queries.quotes?.data).toHaveLength(1);

    // 挂起一次请求后卸载 hook，应触发 AbortController 中止在途请求
    holdQuotes = true;
    act(() => {
      void result.current.refresh(true);
    });
    await waitFor(() => {
      expect(pendingSignals.length).toBeGreaterThan(0);
    });
    const pendingSignal = pendingSignals[pendingSignals.length - 1];
    expect(pendingSignal.aborted).toBe(false);
    unmount();
    expect(pendingSignal.aborted).toBe(true);
  });

  it("分级刷新周期生效，等价轮询结果通过结构共享保活引用，且 invalidate 仅刷新目标切片", async () => {
    vi.useFakeTimers();
    try {
      const requestedUrls: string[] = [];
      vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
        const url =
          typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
        requestedUrls.push(url);
        if (url.includes("/quotes/live/status")) {
          return new Response(JSON.stringify([{ product_code: "CMBC-JCJ", price: 798.5 }]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      });

      vi.spyOn(document, "hidden", "get").mockReturnValue(false);
      const { result } = renderHook(() => useWorkspaceData(true, false, false, "portfolio"));

      await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });

      const initialQuotesRef = result.current.queries.quotes?.data;
      expect(initialQuotesRef).toHaveLength(1);
      requestedUrls.length = 0;

      // 10s 定时轮询：高频接口（quotes/alerts/live/jdSimAuto）刷新，低频接口（holdings/jdAuth 30s、reconciliation 60s）跳过
      await act(async () => {
        vi.advanceTimersByTime(10_000);
        await Promise.resolve();
        await Promise.resolve();
      });
      expect(requestedUrls.some((u) => u.includes("/quotes/live/status"))).toBe(true);
      expect(requestedUrls.some((u) => u.includes("/api/v1/alerts"))).toBe(true);
      expect(requestedUrls.some((u) => u.includes("/reconciliation"))).toBe(false);
      expect(requestedUrls.some((u) => u.includes("/jd/holdings"))).toBe(false);
      // 结构共享：内容未变化时保持同一数组引用
      expect(result.current.queries.quotes?.data).toBe(initialQuotesRef);

      // 精准失效：仅重新拉取 alerts，不触碰行情/持仓/订单
      requestedUrls.length = 0;
      await act(async () => {
        await result.current.invalidate(["alerts"]);
      });
      expect(requestedUrls).toHaveLength(1);
      expect(requestedUrls[0]).toContain("/api/v1/alerts");
    } finally {
      vi.useRealTimers();
    }
  });
});
