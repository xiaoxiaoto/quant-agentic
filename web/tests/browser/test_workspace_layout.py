"""使用生产构建验证新版门户七大板块布局与核心交互。"""

import re
from collections.abc import Generator, Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from datetime import UTC, datetime
from os import getenv
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Error, Page, Route, expect, sync_playwright

_DIST = Path(__file__).resolve().parents[2] / "dist"
_HOST = "goldquant.test"
_QUOTE_API = "/api/v1/quotes/live/status/all"
_PRODUCTS_API = "/api/v1/quotes/live/products"
_KLINE_API = "/api/v1/quotes/bars/kline"
_LIVE_STATUS_API = "/api/v1/live/status"
_NEWS_API = "/api/v1/models/news/overview"
_MODELS_API = "/api/v1/models/status"
_HOLDINGS_API = "/api/v1/jd/holdings/snapshot"
_JD_AUTH_STATUS_API = "/api/v1/jd/auth/status"
_JD_AUTH_VERIFY_API = "/api/v1/jd/auth/verify"
_JD_AUTO_API = "/api/v1/paper/jd/auto/status"
_JD_PAPER_STATUS_API = "/api/v1/paper/status"
_JD_PAPER_TRADES_API = "/api/v1/paper/jd/trades"
_ALERTS_API = "/api/v1/alerts"
_ORDERS_API = "/api/v1/ledger/orders"
_RECON_REPORTS_API = "/api/v1/reconciliation/reports"
_RECON_JD_API = "/api/v1/reconciliation/jd-holdings"
_PAPER_ORDER_API = "/api/v1/paper/orders"

_READ_AT = datetime(2026, 12, 14, 3, 25, tzinfo=UTC)
_QUOTE_AT = "2026-12-14T03:20:00Z"
_RECEIVED_AT = "2026-12-14T03:20:01Z"
_LONG_PRODUCT_NAME = "浙商银行积存金计划长期持有黄金参考报价产品"

_VIEWPORTS = [
    (1920, 1080),
    (1440, 900),
    (1366, 768),
    (1024, 768),
    (768, 1024),
    (390, 844),
    (320, 700),
    (767, 900),
    (1023, 768),
]


def make_quote(
    code: str,
    price: float,
    *,
    unit: str = "CNY/g",
    has_source_time: bool = True,
    cny_per_g: float | None = None,
    fx_rate_usd_cny: float | None = None,
) -> dict[str, object]:
    """构造实时行情状态模拟数据。"""
    payload: dict[str, object] = {
        "product_code": code,
        "enabled": True,
        "running": True,
        "interval_seconds": 60,
        "records_saved": 10,
        "failures": 0,
        "last_attempt_at": _QUOTE_AT,
        "last_success_at": _QUOTE_AT,
        "last_error": None,
        "latest": {
            "quote_id": f"q-{code}",
            "source_id": "jd",
            "product_code": code,
            "unit": unit,
            "price_side": "reference",
            "price": price,
            "quote_at": _QUOTE_AT if has_source_time else None,
            "received_at": _RECEIVED_AT,
            "available_at": _RECEIVED_AT if has_source_time else None,
            "is_tradable": False,
            "quality_state": "NORMAL" if has_source_time else "GAP",
        },
    }
    if cny_per_g is not None:
        payload["cny_per_g"] = cny_per_g
    if fx_rate_usd_cny is not None:
        payload["fx_rate_usd_cny"] = fx_rate_usd_cny
    return payload


def make_kline_bars() -> list[dict[str, object]]:
    """构造分时、融合盘及日线共用的模拟 K 线序列。"""
    return [
        {
            "bar_time": "2026-12-13T00:00:00Z",
            "open_price": 795.0,
            "high_price": 799.0,
            "low_price": 793.5,
            "close_price": 797.5,
            "volume": 120,
        },
        {
            "bar_time": "2026-12-13T08:00:00Z",
            "open_price": 797.5,
            "high_price": 801.0,
            "low_price": 796.0,
            "close_price": 799.2,
            "volume": 150,
        },
        {
            "bar_time": "2026-12-14T00:00:00Z",
            "open_price": 799.2,
            "high_price": 803.5,
            "low_price": 798.0,
            "close_price": 801.8,
            "volume": 180,
        },
    ]


class WorkspaceApi:
    """模拟门户读取接口与写操作请求，并记录提交载荷。"""

    def __init__(self) -> None:
        self.quotes_failed = False
        self.order_failed = False
        self.writes: list[tuple[str, dict[str, object] | None]] = []

    def handle(self, route: Route) -> None:
        """拦截页面请求并返回模拟接口数据或静态构建资源。"""
        url = urlsplit(route.request.url)
        if url.hostname != _HOST:
            route.abort()
            return

        path = url.path
        method = route.request.method

        if method == "POST" and path.startswith("/api/"):
            payload = route.request.post_data_json if route.request.post_data else None
            self.writes.append((path, payload))
            if path == _PAPER_ORDER_API and self.order_failed:
                route.fulfill(status=503, json={"detail": "模拟盘委托暂时不可用"})
                return
            route.fulfill(json=self.post_response(path, payload))
            return

        if path == _QUOTE_API and self.quotes_failed:
            route.fulfill(status=503, json={"detail": "行情读取失败"})
            return

        if path.startswith("/api/"):
            route.fulfill(json=self.response(path))
            return

        asset = _DIST / (path.lstrip("/") or "index.html")
        if asset.is_file():
            route.fulfill(path=asset)
        else:
            route.fulfill(status=404)

    def post_response(self, path: str, payload: dict[str, object] | None) -> object:
        """构造写操作接口的模拟响应。"""
        if path == _JD_AUTH_VERIFY_API:
            return {"message": "授权有效"}
        if path == _RECON_JD_API:
            return {
                "report": {
                    "report_id": "rec-new",
                    "as_of": _QUOTE_AT,
                    "matched": True,
                    "summary": "京东持仓对账一致",
                    "discrepancies": [],
                }
            }
        if path == _PAPER_ORDER_API:
            direction = str((payload or {}).get("direction", "BUY"))
            grams = float((payload or {}).get("grams", 2))
            limit_price = (payload or {}).get("limit_price")
            filled_price = float(limit_price) if limit_price is not None else 799.2
            return {
                "order": {
                    "client_order_id": "ord-paper-new",
                    "bank_order_id": "PAPER-001",
                    "order_type": "LIMIT" if limit_price is not None else "MARKET",
                    "direction": direction,
                    "requested_grams": grams,
                    "filled_grams": grams,
                    "execution_price": filled_price,
                    "fee": 0.0,
                    "state": "FILLED",
                    "bank_event_at": _QUOTE_AT,
                    "received_at": _RECEIVED_AT,
                },
                "fill": {
                    "is_filled": True,
                    "filled_grams": grams,
                    "filled_price": filled_price,
                    "rejection_reason": None,
                },
            }
        return {"message": "操作已完成"}

    def response(self, path: str) -> object:
        """构造只读查询接口的模拟响应。"""
        responses: dict[str, object] = {
            _QUOTE_API: [
                make_quote("WG-XAUUSD", 3415.20, unit="USD/oz", cny_per_g=795.40, fx_rate_usd_cny=7.2450),
                make_quote("SGE-Au99.99", 796.80),
                make_quote("CMBC-JCJ", 799.20),
                make_quote("CZB-JCJ", 798.50, has_source_time=False),
                make_quote("WG-JDAU", 798.10),
            ],
            _PRODUCTS_API: [
                {
                    "code": "WG-XAUUSD",
                    "name": "伦敦金",
                    "unit": "USD/oz",
                    "category": "international",
                    "price_side": "reference",
                },
                {
                    "code": "SGE-Au99.99",
                    "name": "黄金9999",
                    "unit": "CNY/g",
                    "category": "sge",
                    "price_side": "reference",
                },
                {
                    "code": "CMBC-JCJ",
                    "name": "民生银行积存金",
                    "unit": "CNY/g",
                    "category": "bank",
                    "price_side": "reference",
                },
                {
                    "code": "CZB-JCJ",
                    "name": _LONG_PRODUCT_NAME,
                    "unit": "CNY/g",
                    "category": "bank",
                    "price_side": "reference",
                },
                {
                    "code": "WG-JDAU",
                    "name": "京东金价指数",
                    "unit": "CNY/g",
                    "category": "index",
                    "price_side": "reference",
                },
            ],
            _KLINE_API: make_kline_bars(),
            _LIVE_STATUS_API: {
                "risk_state": "NORMAL",
                "kill_switch_active": False,
                "is_trading_session": True,
                "total_alerts": 0,
                "pending_alerts": 0,
                "jd_logged_in": True,
                "jd_token_expired": False,
                "default_initial_cash": 100000,
                "sell_fee_rate": 0.004,
                "last_reconciliation": None,
                "snapshot": {
                    "as_of": _QUOTE_AT,
                    "cash_available": 93000.0,
                    "cash_frozen": 0.0,
                    "gold_available_g": 10.0,
                    "gold_frozen_g": 0.0,
                    "gold_total_g": 10.0,
                    "cost_basis_per_g": 790.0,
                    "realized_pnl": 120.0,
                    "unrealized_pnl": 92.0,
                    "interest_credited_g": 0.0123,
                    "interest_pending_g": 0.001,
                },
            },
            _NEWS_API: {
                "event_locked": False,
                "lock_reason": None,
                "active_risk_flags": [],
                "news_events": [
                    {
                        "event_id": "ev-1",
                        "source": "京东黄金快讯",
                        "title": "美联储释放降息预期信号",
                        "content": "偏鸽表态提振国际金价。",
                        "published_at": "2026-12-14T02:00:00Z",
                        "available_at": "2026-12-14T02:01:00Z",
                        "event_type": "MONETARY",
                        "severity": 0.82,
                        "confidence": 0.9,
                        "summary": "偏鸽信号提振金价",
                        "risk_flags": ["EVENT_HIGH_RISK"],
                    },
                    {
                        "event_id": "ev-2",
                        "source": "京东早报",
                        "title": "国内现货成交平稳",
                        "content": "点差保持稳定。",
                        "published_at": "2026-12-14T00:30:00Z",
                        "available_at": "2026-12-14T00:31:00Z",
                        "event_type": "MARKET",
                        "severity": 0.35,
                        "confidence": 0.8,
                        "summary": "点差稳定",
                        "risk_flags": [],
                    },
                ],
                "jd_articles": [
                    {
                        "article_id": "art-1",
                        "channel": "morning",
                        "source": "京东早报",
                        "title": "黄金早报：隔夜金价企稳",
                        "content": "美元指数走弱带动现货黄金回升。",
                        "published_at": "2026-12-14T00:15:00Z",
                    }
                ],
                "macro_events": [],
            },
            _MODELS_API: {
                "predictor": {
                    "backend": "lightgbm",
                    "model_version": "v1.0.0",
                    "instrument_id": "CMBC-JCJ",
                    "is_calibrated": True,
                },
                "timesfm": {"enabled": True, "loaded": False},
                "kronos": {"enabled": True, "available": True},
                "news_llm": {"enabled": True, "model": "mock-llm"},
            },
            _HOLDINGS_API: {
                "status": "fresh",
                "last_success_at": _QUOTE_AT,
                "data": {
                    "totalGramAll": 10.0,
                    "avgCostPrice": 790.0,
                    "holdingList": [
                        {
                            "bankCode": "CMBC",
                            "bankName": "民生银行",
                            "totalGram": 10.0,
                            "avgCostPrice": 790.0,
                            "totalIncome": 88.5,
                        }
                    ],
                },
            },
            _JD_AUTH_STATUS_API: {
                "logged_in": True,
                "usable_seconds": 259200,
                "expires_at": "2026-12-17T03:20:00Z",
                "reauth_recommended": False,
                "refresh_supported": True,
                "pending_login": False,
                "pending_login_expires_at": None,
                "authorize_url": None,
            },
            _JD_AUTO_API: {
                "enabled": False,
                "running": False,
                "bank": "CMBC",
                "trade_grams": 2,
                "run_count": 0,
                "trade_count": 0,
                "interval_seconds": 60,
                "last_status": None,
                "last_message": None,
            },
            _JD_PAPER_STATUS_API: {
                "engine": "jd",
                "kill_switch_active": False,
                "account": {
                    "availableAmount": 12000.0,
                    "goldGram": 10.0,
                    "totalAsset": 20000.0,
                    "totalIncome": 88.5,
                    "todayIncome": 12.4,
                },
                "overview": None,
                "records": [],
            },
            _JD_PAPER_TRADES_API: {
                "date": "2026-12-14",
                "total": 0,
                "trades": [],
                "skipped_unrecognized": 0,
            },
            _ALERTS_API: [],
            _ORDERS_API: [
                {
                    "client_order_id": "ord-b1",
                    "bank_order_id": "BK001",
                    "order_type": "MARKET",
                    "direction": "BUY",
                    "requested_grams": 10.0,
                    "filled_grams": 10.0,
                    "execution_price": 790.0,
                    "fee": 0.0,
                    "state": "FILLED",
                    "bank_event_at": "2026-12-10T02:00:00Z",
                    "received_at": "2026-12-10T02:00:00Z",
                },
                {
                    "client_order_id": "ord-r1",
                    "bank_order_id": "BK002",
                    "order_type": "LIMIT",
                    "direction": "BUY",
                    "requested_grams": 2.0,
                    "filled_grams": 0.0,
                    "execution_price": None,
                    "fee": 0.0,
                    "state": "REJECTED",
                    "bank_event_at": "2026-12-14T02:00:00Z",
                    "received_at": "2026-12-14T02:00:00Z",
                },
            ],
            _RECON_REPORTS_API: [
                {
                    "report_id": "rec-1",
                    "as_of": _QUOTE_AT,
                    "matched": True,
                    "summary": "持仓与成本逐批一致",
                    "discrepancies": [],
                }
            ],
        }
        return responses.get(path, [])


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def browser(request: pytest.FixtureRequest) -> Iterator[Browser]:
    """按浏览器引擎启动 Playwright 实例。"""
    assert (_DIST / "index.html").is_file(), "先运行 make web-build"
    with sync_playwright() as playwright:
        instance = getattr(playwright, request.param).launch()
        yield instance
        instance.close()


@contextmanager
def workspace_case(
    browser: Browser,
    test_name: str,
    tmp_path: Path,
    *,
    reduced_motion: str = "reduce",
) -> Generator[tuple[Page, WorkspaceApi], None, None]:
    """创建隔离上下文并在失败时保存截图与 trace。"""
    context = browser.new_context(locale="zh-CN", reduced_motion=reduced_motion)  # type: ignore[arg-type]
    page = context.new_page()
    api = WorkspaceApi()
    context.route("**/*", api.handle)
    context.tracing.start(screenshots=True, snapshots=True)
    try:
        yield page, api
    except Exception:
        artifacts = Path(getenv("PLAYWRIGHT_ARTIFACTS") or tmp_path)
        artifacts.mkdir(parents=True, exist_ok=True)
        with suppress(Error):
            page.screenshot(path=artifacts / f"{test_name}.png", timeout=3000)
        context.tracing.stop(path=artifacts / f"{test_name}.zip")
        raise
    else:
        context.tracing.stop()
    finally:
        context.close()


@pytest.fixture
def workspace(
    browser: Browser, request: pytest.FixtureRequest, tmp_path: Path
) -> AbstractContextManager[tuple[Page, WorkspaceApi]]:
    """为单条浏览器用例提供页面与模拟后端。"""
    return workspace_case(browser, request.node.name, tmp_path)


def open_workspace(page: Page, width: int, height: int) -> None:
    """按指定视口打开门户首页并等待核心实时行情就绪。"""
    page.set_viewport_size({"width": width, "height": height})
    page.clock.set_fixed_time(_READ_AT)
    page.goto(f"http://{_HOST}/")
    expect(page.get_by_role("heading", name="全球黄金市场")).to_be_visible()
    expect(page.locator(".dial[data-market='london'] .dial-value")).to_have_text("3,415.20")
    expect(page.locator(".dial[data-market='bank'] .dial-value")).to_have_text("799.20")


@pytest.mark.parametrize(("width", "height"), _VIEWPORTS)
def test_portal_layout_and_sections(
    workspace: AbstractContextManager[tuple[Page, WorkspaceApi]],
    width: int,
    height: int,
) -> None:
    """验证新版门户在桌面与移动端视口下无横向溢出且七大板块完整渲染。"""
    with workspace as (page, _):
        open_workspace(page, width, height)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        nav = page.get_by_role("navigation", name="网站导航")
        expect(nav).to_have_count(1)
        expect(page.locator("#account-open")).to_be_visible()
        if width > 1100:
            expect(page.get_by_role("button", name=re.compile("京东黄金账号"))).to_be_visible()

        for title in ("全球黄金市场", "融合盘", "市场行情", "研究方法", "宏观资讯", "影子账本", "研究洞察"):
            expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (1440, 900),
        (1366, 768),
        (1024, 768),
        (961, 768),
        (960, 768),
        (390, 844),
    ],
)
def test_hero_satellite_layout_geometry_and_zero_shift(
    workspace: AbstractContextManager[tuple[Page, WorkspaceApi]],
    width: int,
    height: int,
) -> None:
    """验证全球黄金市场首屏卫星轨道布局零碰撞、完整落屏且交互零抖动。"""
    geom_script = """() => {
      const box = (sel) => {
        const r = document.querySelector(sel).getBoundingClientRect();
        return { x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom };
      };
      const ov = (a, b) => Math.max(0, Math.min(a.right, b.right) - Math.max(a.x, b.x))
        * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.y, b.y));
      const circleOv = (a, b) => {
        const ax = a.x + a.w / 2;
        const ay = a.y + a.h / 2;
        const bx = b.x + b.w / 2;
        const by = b.y + b.h / 2;
        const dist = Math.hypot(ax - bx, ay - by);
        return Math.max(0, (a.w / 2 + b.w / 2) - dist);
      };
      const hero = box(".hero");
      const intro = box(".hero-intro");
      const detail = box(".market-detail");
      const scene = box(".market-scene");
      const cluster = box(".orbital-cluster");
      const globe = box(".globe");
      const holo = box(".holo-panel");
      const dials = box(".dial-row");
      const dialNodes = Array.from(document.querySelectorAll(".dial"));
      const dialItems = dialNodes.map((el) => {
        const r = el.getBoundingClientRect();
        return { x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom };
      });
      const calloutItems = dialNodes.map((el) => {
        const r = el.querySelector(".sat-callout").getBoundingClientRect();
        return { el, x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom };
      });
      const venueSpans = Array.from(document.querySelectorAll(".venue"))
        .filter((el) => parseFloat(getComputedStyle(el).opacity) > 0.2)
        .map((el) => {
          const r = el.querySelector("span").getBoundingClientRect();
          return { x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom };
        });
      const spriteItems = Array.from(document.querySelectorAll(".sat-sprite")).map((el) => {
        const r = el.getBoundingClientRect();
        const rad = Math.min(r.width, r.height) * 0.42;
        return { x: r.x + r.width / 2 - rad, y: r.y + r.height / 2 - rad, w: rad * 2, h: rad * 2 };
      });
      const satLines = Array.from(document.querySelectorAll(".sat-orbit-svg line"))
        .filter((el) => Number(el.getAttribute("opacity") || "0") > 0).length;
      const satEllipses = Array.from(document.querySelectorAll(".sat-orbit-ellipse"))
        .filter((el) => Number(el.getAttribute("rx") || "0") > 0 && Number(el.getAttribute("ry") || "0") > 0).length;
      let ovDialDial = 0;
      for (let i = 0; i < dialItems.length; i++) {
        for (let j = i + 1; j < dialItems.length; j++) {
          ovDialDial += ov(dialItems[i], dialItems[j]);
        }
      }
      let ovVenueVenue = 0;
      for (let i = 0; i < venueSpans.length; i++) {
        for (let j = i + 1; j < venueSpans.length; j++) {
          ovVenueVenue += ov(venueSpans[i], venueSpans[j]);
        }
      }
      const ovVenueDial = venueSpans.reduce(
        (acc, v) => acc + dialItems.reduce((inner, d) => inner + ov(v, d), 0),
        0,
      );
      let stackOccluded = 0;
      for (const c of calloutItems) {
        const pts = [
          [c.x + c.w / 2, c.y + c.h / 2],
          [c.x + 4, c.y + 4],
          [c.right - 4, c.bottom - 4],
        ];
        for (const [px, py] of pts) {
          const stack = document.elementsFromPoint(px, py);
          const idx = stack.findIndex((el) => el === c.el || c.el.contains(el));
          if (idx > 0) {
            const blockers = stack.slice(0, idx).filter(
              (el) => !el.classList.contains("holo-beam-svg") && el.closest(".holo-beam-svg") === null,
            );
            if (blockers.length > 0) stackOccluded += 1;
          }
        }
      }
      const dialOverflowCluster = dialItems.some(
        (d) =>
          d.x < cluster.x - 1.5
          || d.right > cluster.right + 1.5
          || d.y < cluster.y - 1.5
          || d.bottom > cluster.bottom + 1.5,
      );
      return {
        hero,
        scene,
        cluster,
        globe,
        holo,
        dials,
        ovHoloGlobe: ov(holo, globe),
        ovHoloDials: dialItems.reduce((acc, d) => acc + ov(holo, d), 0),
        ovDialsGlobe: spriteItems.reduce((acc, s) => acc + circleOv(s, globe), 0),
        ovCalloutGlobe: calloutItems.reduce((acc, c) => acc + ov(c, globe), 0),
        ovDialDial,
        ovDialIntro: dialItems.reduce((acc, d) => acc + ov(d, intro), 0),
        ovDialDetail: dialItems.reduce((acc, d) => acc + ov(d, detail), 0),
        ovVenueVenue,
        ovVenueDial,
        dialOverflowCluster,
        stackOccluded,
        satLines,
        satEllipses,
      };
    }"""
    with workspace as (page, _):
        open_workspace(page, width, height)
        base = page.evaluate(geom_script)

        # 关键容器零碰撞、全息面板不超出视口、主视口完整落于首屏
        assert base["ovHoloGlobe"] == 0
        assert base["ovHoloDials"] == 0
        assert base["ovDialsGlobe"] == 0
        assert base["ovCalloutGlobe"] == 0
        assert base["ovDialDial"] == 0
        assert base["ovDialIntro"] == 0
        assert base["ovDialDetail"] == 0
        assert base["ovVenueVenue"] == 0
        assert base["ovVenueDial"] == 0
        assert not base["dialOverflowCluster"]
        assert base["stackOccluded"] == 0
        assert base["holo"]["x"] >= 0
        assert base["holo"]["right"] <= width + 0.5
        assert base["hero"]["bottom"] <= height + 0.5

        # 桌面与移动端统一保留 3 条椭圆轨道与 3 条星地遥测连线；地球在星群舞台居中，窄屏单列时同步居中于整页视口
        assert base["satLines"] == 3
        assert base["satEllipses"] == 3
        globe_center_x = base["globe"]["x"] + base["globe"]["w"] / 2
        cluster_center_x = base["cluster"]["x"] + base["cluster"]["w"] / 2
        assert abs(globe_center_x - cluster_center_x) <= 2.0
        if width < 960:
            assert abs(globe_center_x - width / 2) <= 2.0

        # 切换三市场与图表周期时不引发容器布局偏移
        if (width, height) in {(1440, 900), (390, 844)}:
            for market in ("shanghai", "bank", "london"):
                page.locator(f".dial[data-market='{market}']").click()
                cur = page.evaluate(geom_script)
                for key in ("hero", "scene", "holo", "dials"):
                    for field in ("x", "y", "w", "h"):
                        assert abs(base[key][field] - cur[key][field]) <= 0.5

            for tf_label in ("5m", "15m", "60m", "分时"):
                page.locator(".holo-tf").first.get_by_role("button", name=tf_label, exact=True).click()
                cur = page.evaluate(geom_script)
                for key in ("hero", "scene", "holo", "dials"):
                    for field in ("x", "y", "w", "h"):
                        assert abs(base[key][field] - cur[key][field]) <= 0.5


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (1440, 900),
        (1280, 720),
        (390, 844),
    ],
)
def test_hero_real_motion_no_occlusion_or_stack_trap(
    browser: Browser,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    width: int,
    height: int,
) -> None:
    """开启动画（非 reduced-motion）验证首屏入场动画结束态无元素错位、碰撞或层叠遮挡。"""
    audit_script = """() => {
      const box = (sel) => {
        const r = document.querySelector(sel).getBoundingClientRect();
        return { x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom };
      };
      const ov = (a, b) => Math.max(0, Math.min(a.right, b.right) - Math.max(a.x, b.x))
        * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.y, b.y));
      const globe = box(".globe");
      const cluster = box(".orbital-cluster");
      const intro = box(".hero-intro");
      const detail = box(".market-detail");
      const holo = box(".holo-panel");
      const dials = Array.from(document.querySelectorAll(".dial")).map((el) => ({
        el,
        box: el.getBoundingClientRect(),
        callout: el.querySelector(".sat-callout").getBoundingClientRect(),
      }));
      const venues = Array.from(document.querySelectorAll(".venue"))
        .filter((el) => parseFloat(getComputedStyle(el).opacity) > 0.2)
        .map((el) => el.querySelector("span").getBoundingClientRect());
      let ovVenueVenue = 0;
      for (let i = 0; i < venues.length; i++) {
        for (let j = i + 1; j < venues.length; j++) {
          ovVenueVenue += ov(venues[i], venues[j]);
        }
      }
      let stackOccluded = 0;
      for (const d of dials) {
        const c = d.callout;
        for (const [px, py] of [
          [c.x + c.width / 2, c.y + c.height / 2],
          [c.x + 4, c.y + 4],
          [c.right - 4, c.bottom - 4],
        ]) {
          const stack = document.elementsFromPoint(px, py);
          const idx = stack.findIndex((el) => el === d.el || d.el.contains(el));
          if (idx > 0) {
            const blockers = stack.slice(0, idx).filter(
              (el) => !el.classList.contains("holo-beam-svg") && el.closest(".holo-beam-svg") === null,
            );
            if (blockers.length > 0) stackOccluded += 1;
          }
        }
      }
      return {
        ovCalloutGlobe: dials.reduce((acc, d) => acc + ov(d.callout, globe), 0),
        ovDialIntro: dials.reduce((acc, d) => acc + ov(d.box, intro), 0),
        ovDialDetail: dials.reduce((acc, d) => acc + ov(d.box, detail), 0),
        ovDialHolo: dials.reduce((acc, d) => acc + ov(d.box, holo), 0),
        ovVenueVenue,
        dialOverflowCluster: dials.some(
          (d) =>
            d.box.x < cluster.x - 1.5
            || d.box.right > cluster.right + 1.5
            || d.box.y < cluster.y - 1.5
            || d.box.bottom > cluster.bottom + 1.5,
        ),
        stackOccluded,
      };
    }"""
    with workspace_case(browser, request.node.name, tmp_path, reduced_motion="no-preference") as (page, _):
        open_workspace(page, width, height)
        # 等待入场动画（dial-arrive / globe-arrive / holo-project）彻底结束
        page.wait_for_timeout(950)
        for market in ("london", "shanghai", "bank"):
            page.locator(f".dial[data-market='{market}']").click()
            page.wait_for_timeout(350)
            res = page.evaluate(audit_script)
            assert res["ovCalloutGlobe"] == 0
            assert res["ovDialIntro"] == 0
            assert res["ovDialDetail"] == 0
            assert res["ovDialHolo"] == 0
            assert res["ovVenueVenue"] == 0
            assert not res["dialOverflowCluster"]
            assert res["stackOccluded"] == 0


def test_hero_fullscreen_chart_and_market_filtering(
    workspace: AbstractContextManager[tuple[Page, WorkspaceApi]],
) -> None:
    """验证全息图表全屏切换与市场行情分类搜索交互。"""
    with workspace as (page, _):
        open_workspace(page, 1440, 900)

        fs_btn = page.get_by_role("button", name="全屏查看图表")
        fs_btn.click()
        dialog = page.get_by_role("dialog", name="全球黄金市场图表全屏视图")
        expect(dialog).to_be_visible()
        expect(dialog.get_by_role("img", name="全球黄金市场全屏分时与K线图")).to_be_visible()

        dialog.get_by_role("group", name="全屏切换黄金市场").get_by_role("button", name="上金所黄金").click()
        expect(dialog.get_by_text("SGE Au99.99")).to_be_visible()

        btn_15m = dialog.get_by_role("group", name="全屏切换图表周期").get_by_role("button", name="15m")
        btn_15m.click()
        expect(btn_15m).to_have_attribute("aria-pressed", "true")

        dialog.get_by_role("button", name="退出全屏").click()
        expect(dialog).to_have_count(0)

        fs_btn.click()
        expect(dialog).to_be_visible()
        page.keyboard.press("Escape")
        expect(dialog).to_have_count(0)

        markets = page.locator("#markets")
        expect(markets.get_by_text("显示 5 项")).to_be_visible()
        markets.get_by_role("group", name="按品种分类筛选行情").get_by_role("button", name="银行积存金").click()
        expect(markets.get_by_text("显示 2 项")).to_be_visible()

        markets.get_by_role("searchbox", name="搜索行情品种").fill("浙商")
        expect(markets.get_by_text("显示 1 项")).to_be_visible()
        row = markets.locator("tbody tr")
        expect(row).to_contain_text(_LONG_PRODUCT_NAME)
        expect(row).to_contain_text("缺源时间")
        expect(row).to_contain_text("仅供展示")


def test_method_modules_and_account_dialog(
    workspace: AbstractContextManager[tuple[Page, WorkspaceApi]],
) -> None:
    """验证研究方法模块切换、PIT 截断验证及京东账号弹窗交互。"""
    with workspace as (page, api):
        open_workspace(page, 1280, 800)

        method = page.locator("#method")
        method.get_by_role("group", name="选择研究架构模块").get_by_role("button", name="03 融合预测").click()
        expect(method.get_by_text("Point-in-Time 截断与决策矩阵")).to_be_visible()

        method.get_by_role("group", name="选择回放截止时点").get_by_role("button", name="截止 09:30:02").click()
        expect(method.get_by_text("拦截 · 数据尚未可用")).to_be_visible()

        page.get_by_role("button", name=re.compile("京东黄金账号")).click()
        dialog = page.get_by_role("dialog", name="京东黄金账号")
        expect(dialog).to_be_visible()
        expect(dialog.get_by_text("授权有效")).to_be_visible()

        dialog.get_by_role("button", name="复核授权").click()
        expect(dialog.get_by_role("status")).to_have_text("授权有效")
        assert api.writes == [(_JD_AUTH_VERIFY_API, None)]

        dialog.get_by_role("button", name="关闭").click()
        expect(dialog).to_be_hidden()


def test_shadow_ledger_operations(
    workspace: AbstractContextManager[tuple[Page, WorkspaceApi]],
) -> None:
    """验证影子账本净值区间、仿真委托、对账与 FIFO 流水筛选。"""
    with workspace as (page, api):
        open_workspace(page, 1280, 800)

        ledger = page.locator("#ledger")
        expect(ledger.get_by_text("民生银行")).to_be_visible()

        ledger.get_by_role("group", name="选择净值区间").get_by_role("button", name="近 7 日").click()
        expect(ledger.get_by_text(re.compile("近 7 日 · 区间首日归零"))).to_be_visible()

        ledger.get_by_role("group", name="快捷克重").get_by_role("button", name="5g").click()
        ledger.get_by_label("委托限价").fill("798.5")
        ledger.get_by_role("button", name="模拟买入").click()
        expect(ledger.locator(".ledger-feedback")).to_contain_text("本地模拟盘已成交：买入 5g @ ¥798.50")

        api.order_failed = True
        ledger.get_by_role("button", name="模拟卖出").click()
        expect(ledger.get_by_role("alert")).to_contain_text("模拟盘委托暂时不可用")
        api.order_failed = False

        ledger.get_by_role("button", name="京东持仓对账").click()
        expect(ledger.locator(".ledger-feedback")).to_contain_text("京东持仓对账一致")

        assert api.writes == [
            (_PAPER_ORDER_API, {"engine": "local", "direction": "BUY", "grams": 5, "limit_price": 798.5}),
            (_PAPER_ORDER_API, {"engine": "local", "direction": "SELL", "grams": 5, "limit_price": 798.5}),
            (_RECON_JD_API, None),
        ]

        ledger.get_by_role("group", name="按流水类型筛选").get_by_role("button", name="风控拦截").click()
        table_region = ledger.get_by_role("region", name="影子账本历史流水表")
        expect(table_region.get_by_text("BK002")).to_be_visible()
        expect(table_region.get_by_text("BK001")).to_have_count(0)

        ledger.get_by_role("group", name="按流水类型筛选").get_by_role("button", name="全部").click()
        ledger.get_by_role("button", name="仅看在持 (1)").click()
        expect(table_region.get_by_text("BK001")).to_be_visible()
        expect(table_region.get_by_text("BK002")).to_have_count(0)
