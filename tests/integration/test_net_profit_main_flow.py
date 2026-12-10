"""扣费净盈利主流程端到端集成测试。

以固定虚拟时钟、隔离 RuntimeDependencies 与真实训练后重载的 LightGBM 模型，
顺序串联行情录入、PIT 查询、训练与分阶段构建、决策评估、回测、本地纸面交易闭环（含策略买卖）、
对账与融合流水线研究/登记模式隔离校验。
"""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.apps.https.v1.decisions as decisions_router
import src.apps.https.v1.quotes as quotes_router
from main import app
from src.configs.settings import Settings
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, OrderState, RiskState, TradeDirection
from src.repositories.market_bar import MarketBarRepository
from src.runtime.dependencies import RuntimeDependencies
from src.services.execution.reconciliation import ReconciliationService


class _VirtualClock:
    """可控虚拟时钟：推进 FastAPI 路由与纸面服务的单调 UTC 时间。"""

    def __init__(self, initial: datetime) -> None:
        self.current = initial

    def advance(self, delta: timedelta) -> datetime:
        self.current = self.current + delta
        return self.current

    def now_fn(self, tz: object = None) -> datetime:
        del tz
        return self.current


class _FrozenDatetime:
    """替代路由模块内 `datetime`，保留 `fromisoformat`/`combine` 等静态方法。"""

    def __init__(self, clock: _VirtualClock) -> None:
        self._clock = clock

    def now(self, tz: object = None) -> datetime:
        return self._clock.now_fn(tz)

    def __getattr__(self, name: str) -> object:
        return getattr(datetime, name)


def _bind_clock(runtime: RuntimeDependencies, clock: _VirtualClock, monkeypatch: pytest.MonkeyPatch) -> None:
    """将虚拟时钟绑定至行情、决策路由与本地纸面执行组件。"""
    frozen = _FrozenDatetime(clock)
    monkeypatch.setattr(quotes_router, "datetime", frozen)
    monkeypatch.setattr(decisions_router, "datetime", frozen)
    runtime.paper._now = lambda: clock.current  # type: ignore[method-assign]
    runtime.paper_execution._now = lambda: clock.current  # type: ignore[method-assign]
    runtime.execution._now = lambda: clock.current  # type: ignore[method-assign]


def _make_settings(
    tmp_path: Path,
    *,
    lightgbm_model_dir: str | None = None,
    predictor_backend: str = "heuristic",
) -> Settings:
    env_kw: dict[str, object] = {"_env_file": None}
    return Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        qlib_enabled=False,
        kronos_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        paper_execution_delay_seconds=0.0,
        jd_proactive_auth_enabled=False,
        predictor_backend=predictor_backend,  # type: ignore[arg-type]
        lightgbm_model_dir=lightgbm_model_dir,
        default_initial_cash=20000.0,
        default_trade_grams=2.0,
        backtest_rfq_delay_seconds=0.0,
        buy_fee_rate=0.0,
        sell_fee_rate=0.004,
        signal_cooldown_seconds=0.0,
        portfolio_max_gold_exposure_pct=0.80,
        **env_kw,  # type: ignore[arg-type]
    )


def _wave_price(idx: int) -> float:
    """构造具有清晰 48 小时周期峰谷波动的价格曲线，使 1d LightGBM 能触发真实买入与卖出往返。"""
    phase = idx % 48
    if phase < 24:
        return 580.0 + phase * 3.0
    return 580.0 + (48 - phase) * 3.0


def test_end_to_end_http_train_reload_backtest_paper_parity_and_reconcile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """覆盖行情、训练重载、决策、回测与纸面一致闭环、对账熔断及研究/登记融合实验。"""
    t0 = datetime(2026, 5, 4, 2, 0, tzinfo=UTC)
    clock = _VirtualClock(t0)

    # 1. 启动隔离 RuntimeDependencies 并通过 HTTP POST /quotes 与 GET /quotes/latest 录入及回溯行情
    runtime = RuntimeDependencies(_make_settings(tmp_path))
    _bind_clock(runtime, clock, monkeypatch)
    app.state.runtime = runtime
    try:
        client = TestClient(app)

        # 前段行情直接通过 HTTP 接口录入 192 小时序列（覆盖训练与验证区间），最后一段从周二交易日开始纸面闭环
        total_seed = 192
        for idx in range(total_seed):
            clock.current = t0 + timedelta(hours=idx)
            mid = _wave_price(idx)
            resp = client.post(
                "/api/v1/quotes",
                json={
                    "quote_id": f"e2e_q_{idx:04d}",
                    "source_id": "bank_e2e",
                    "product_code": "GOLD_ACCUMULATION",
                    "bid_price": round(mid - 0.15, 4),
                    "ask_price": round(mid + 0.15, 4),
                    "quote_at": clock.current.isoformat(),
                    "is_tradable": True,
                },
            )
            assert resp.status_code == 200
            assert resp.json()["quality_state"] == DataQualityState.NORMAL.value

        # 校验 GET /quotes/latest?as_of=... 的 PIT 截断准确性
        pit_probe_ts = t0 + timedelta(hours=50)
        latest_resp = client.get(
            "/api/v1/quotes/latest",
            params={"as_of": pit_probe_ts.isoformat(), "product_code": "GOLD_ACCUMULATION"},
        )
        assert latest_resp.status_code == 200
        assert latest_resp.json()["quote_id"] == "e2e_q_0050"

        # 2. 训练 LightGBM：验证端到端 /train 与分阶段 /lightgbm/{samples,validate,train}
        train_resp = client.post(
            "/api/v1/models/train",
            json={
                "product_code": "GOLD_ACCUMULATION",
                "horizons": ["1d"],
                "n_splits": 2,
                "num_boost_round": 25,
                "confidence_level": 0.80,
                "min_data_in_leaf": 5,
            },
        )
        assert train_resp.status_code == 200
        train_body = train_resp.json()
        assert train_body["sample_counts"]["1d"] >= 160
        assert train_body["model_output_dir"] is not None

        samples_resp = client.post(
            "/api/v1/models/lightgbm/samples",
            json={"product_code": "GOLD_ACCUMULATION", "horizons": ["1d"]},
        )
        assert samples_resp.status_code == 200
        samples_path = samples_resp.json()["samples_output_path"]

        val_resp = client.post(
            "/api/v1/models/lightgbm/validate",
            json={"samples_path": samples_path, "horizons": ["1d"], "n_splits": 2, "num_boost_round": 25},
        )
        assert val_resp.status_code == 200

        staged_train_resp = client.post(
            "/api/v1/models/lightgbm/train",
            json={
                "samples_path": samples_path,
                "horizons": ["1d"],
                "num_boost_round": 25,
                "confidence_level": 0.80,
                "min_data_in_leaf": 5,
            },
        )
        assert staged_train_resp.status_code == 200
        reloaded_model_dir = staged_train_resp.json()["model_output_dir"]
        assert Path(reloaded_model_dir).is_dir()
    finally:
        app.state.runtime = None
        asyncio.run(runtime.close())

    # 3. 用训练并重载后的 LightGBM 构建全链路比对：同序列行情下的 /backtest/run 与 /paper/step 逐拍一致性
    reloaded = RuntimeDependencies(
        _make_settings(tmp_path, lightgbm_model_dir=reloaded_model_dir, predictor_backend="lightgbm")
    )
    eval_start = t0 + timedelta(hours=total_seed)
    clock.current = eval_start
    _bind_clock(reloaded, clock, monkeypatch)
    app.state.runtime = reloaded
    try:
        client = TestClient(app)
        # 确保 live ledger 在纸面执行前后始终隔离为空仓初始态
        assert reloaded.ledger.take_snapshot(clock.current).gold_total_g == pytest.approx(0.0)

        # 单步决策评估路由校验（含真实 LightGBM model_name 与 prediction 输出）
        probe_q = reloaded.quotes.get_latest_as_of(as_of=clock.current, product_code="GOLD_ACCUMULATION")
        assert probe_q is not None
        dec_resp = client.post(
            "/api/v1/decisions/evaluate",
            json={
                "quote": {
                    "quote_id": probe_q.quote_id,
                    "source_id": probe_q.source_id,
                    "product_code": probe_q.product_code,
                    "bid_price": probe_q.bid_price,
                    "ask_price": probe_q.ask_price,
                    "quote_at": probe_q.quote_at.isoformat(),
                    "received_at": probe_q.received_at.isoformat(),
                    "available_at": (probe_q.available_at or probe_q.received_at).isoformat(),
                    "is_tradable": True,
                },
                "target_buy_grams": 2.0,
            },
        )
        assert dec_resp.status_code == 200
        dec_body = dec_resp.json()
        assert dec_body["prediction"]["model_version"].startswith("lightgbm")

        # 逐步注入新一轮完整 48 小时峰谷波形（48 根新报价），并在每拍通过 POST /paper/step 运行本地纸面策略
        paper_actions: list[str] = []
        paper_horizons: list[str | None] = []
        paper_reason_codes: list[list[str]] = []
        step_quote_times: list[datetime] = []
        for step_idx in range(48):
            step_ts = eval_start + timedelta(hours=step_idx)
            clock.current = step_ts
            step_quote_times.append(step_ts)
            mid = _wave_price(total_seed + step_idx)
            q_resp = client.post(
                "/api/v1/quotes",
                json={
                    "quote_id": f"e2e_live_{step_idx:04d}",
                    "source_id": "bank_e2e",
                    "product_code": "GOLD_ACCUMULATION",
                    "bid_price": round(mid - 0.15, 4),
                    "ask_price": round(mid + 0.15, 4),
                    "quote_at": step_ts.isoformat(),
                    "is_tradable": True,
                },
            )
            assert q_resp.status_code == 200
            step_resp = client.post(
                "/api/v1/paper/step",
                json={"product_code": "GOLD_ACCUMULATION", "trade_grams": 2.0},
            )
            assert step_resp.status_code == 200
            step_body = step_resp.json()
            paper_actions.append(step_body["approved_decision"]["action"])
            paper_horizons.append(step_body["prediction"]["horizon"] if step_body["prediction"] else None)
            paper_reason_codes.append(step_body["approved_decision"]["reason_codes"])

        # 验证真实训练后的 LightGBM 策略至少完成一次实际 BUY 与一次实际 SELL 成交
        assert "BUY" in paper_actions, (
            f"actions={paper_actions}, horizons={paper_horizons}, reasons={paper_reason_codes}"
        )
        assert "SELL" in paper_actions, (
            f"actions={paper_actions}, horizons={paper_horizons}, reasons={paper_reason_codes}"
        )
        paper_orders = reloaded.paper_ledger.get_order_history()
        buy_fills = [o for o in paper_orders if o.direction == TradeDirection.BUY and o.state == OrderState.FILLED]
        sell_fills = [o for o in paper_orders if o.direction == TradeDirection.SELL and o.state == OrderState.FILLED]
        assert len(buy_fills) >= 1
        assert len(sell_fills) >= 1
        assert all(h == "1d" for h in paper_horizons if h is not None)

        # 验证纸面账本与隔离 live 账本完全解耦（live 无成交记录）
        assert reloaded.ledger.take_snapshot(clock.current).gold_total_g == pytest.approx(0.0)
        assert len(reloaded.ledger.get_order_history()) == 0

        # 对同一样本外评价窗口执行历史回测（自动从 calibrated_until 之后切分并保留历史预热），核对与纸面交易一致
        bt_resp = client.post(
            "/api/v1/backtest/run",
            json={
                "product_code": "GOLD_ACCUMULATION",
                "end_time": step_quote_times[-1].isoformat(),
                "initial_cash": 20000.0,
                "trade_grams": 2.0,
                "edge_threshold": 0.001,
                "use_lcb_gate": True,
            },
        )
        assert bt_resp.status_code == 200, bt_resp.text
        bt_body = bt_resp.json()
        shadow_bt = bt_body["shadow_report"]
        assert shadow_bt["total_trades"] >= 2
        assert np.isfinite(shadow_bt["final_equity"])

        # 验证相同历史上下文与评价起点下，回测与本地纸面账本成交笔数、总手续费及净变现权益一致
        paper_snap_final = reloaded.paper_ledger.take_snapshot(clock.current)
        paper_total_fees = round(sum(float(o.fee or 0.0) for o in paper_orders), 2)
        last_bid = reloaded.quotes.get_latest_as_of(as_of=clock.current, product_code="GOLD_ACCUMULATION")
        assert last_bid is not None
        paper_net_equity = reloaded.paper_ledger.get_net_realizable_equity(last_bid.bid_price)
        assert shadow_bt["total_trades"] == len(paper_orders)
        assert shadow_bt["total_fees_cny"] == pytest.approx(paper_total_fees, abs=0.05)
        assert shadow_bt["final_equity"] == pytest.approx(paper_net_equity, abs=0.05)

        paper_reconcile = ReconciliationService()
        matched_report, matched_risk = paper_reconcile.reconcile_snapshot(
            paper_snap_final,
            bank_cash=paper_snap_final.cash_available,
            bank_gold_g=paper_snap_final.gold_total_g,
            bank_cost_basis=paper_snap_final.cost_basis_per_g,
            as_of=clock.current,
        )
        assert matched_report.matched is True
        assert matched_risk == RiskState.NORMAL

        # 4. 对 live ledger 测试 /api/v1/ledger/snapshot 与 /api/v1/reconciliation/{snapshot,orders,reports}
        ledger_snap_resp = client.get("/api/v1/ledger/snapshot")
        assert ledger_snap_resp.status_code == 200
        live_cash = ledger_snap_resp.json()["cash_available"]

        ok_rec_resp = client.post(
            "/api/v1/reconciliation/snapshot",
            json={"bank_cash": live_cash, "bank_gold_g": 0.0},
        )
        assert ok_rec_resp.status_code == 200
        assert ok_rec_resp.json()["report"]["matched"] is True
        assert ok_rec_resp.json()["recommended_risk_state"] == RiskState.NORMAL.value

        # 刻意触发流水不一致并验证差异报告持久化与急停熔断
        bad_orders_resp = client.post(
            "/api/v1/reconciliation/orders",
            json={
                "local_orders": [],
                "bank_statements": [
                    {
                        "bank_order_id": "BANK_ERR_001",
                        "direction": "BUY",
                        "grams": 2.0,
                        "price": 600.0,
                        "fee": 0.0,
                        "executed_at": clock.current.isoformat(),
                    }
                ],
            },
        )
        assert bad_orders_resp.status_code == 200
        assert bad_orders_resp.json()["report"]["matched"] is False
        assert bad_orders_resp.json()["recommended_risk_state"] == RiskState.HALT_RECONCILE.value
        assert reloaded.execution.is_kill_switch_active() is True

        reports_resp = client.get("/api/v1/reconciliation/reports", params={"limit": 10})
        assert reports_resp.status_code == 200
        assert len(reports_resp.json()) >= 2

        # 5. 验证 /api/v1/models/fusion/pipeline：research 无副作用，registered 写入隔离注册表
        market_bars = MarketBarRepository(reloaded.settings.database_path)
        k_t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
        k_rng = np.random.default_rng(123)
        k_price = 600.0
        k_bars: list[KLineBar] = []
        for k_idx in range(130):
            ts = k_t0 + timedelta(days=k_idx)
            close_p = round(k_price * (1.0 + float(k_rng.normal(0.0008, 0.005))), 4)
            k_bars.append(
                KLineBar(
                    product_code="SGE-Au99.99",
                    interval="day",
                    source="sge_daily",
                    bar_time=ts,
                    trade_date=ts.strftime("%Y-%m-%d"),
                    open_price=round(k_price, 4),
                    high_price=round(max(k_price, close_p) * 1.002, 4),
                    low_price=round(min(k_price, close_p) * 0.998, 4),
                    close_price=close_p,
                    collected_at=ts + timedelta(hours=8),
                    available_at=ts + timedelta(hours=8),
                )
            )
            k_price = close_p
        market_bars.save_klines(k_bars)

        res_pipe = client.post(
            "/api/v1/models/fusion/pipeline",
            json={
                "evaluation_mode": "research",
                "instrument_id": "SGE_AU9999",
                "kline_product": "SGE-Au99.99",
                "kline_interval": "day",
                "kline_source": "sge_daily",
                "as_of": (k_t0 + timedelta(days=130)).isoformat(),
                "horizons": ["1d", "1w"],
                "enable_base_models": False,
                "num_boost_round": 15,
            },
        )
        assert res_pipe.status_code == 200, res_pipe.text
        assert res_pipe.json()["evaluation_mode"] == "research"
        assert res_pipe.json()["registered_model_ids"] == []
        assert client.get("/api/v1/models/registry").json() == []

        reg_pipe = client.post(
            "/api/v1/models/fusion/pipeline",
            json={
                "evaluation_mode": "registered",
                "instrument_id": "SGE_AU9999",
                "kline_product": "SGE-Au99.99",
                "kline_interval": "day",
                "kline_source": "sge_daily",
                "horizons": ["1d", "1w"],
                "enable_base_models": False,
                "num_boost_round": 15,
                "auto_promote": False,
            },
        )
        assert reg_pipe.status_code == 200
        assert reg_pipe.json()["evaluation_mode"] == "registered"
        assert len(reg_pipe.json()["registered_model_ids"]) >= 1
        assert reloaded.paper_ledger.take_snapshot(clock.current) == paper_snap_final
    finally:
        app.state.runtime = None
        asyncio.run(reloaded.close())
