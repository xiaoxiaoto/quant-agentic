"""新增 App 级业务路由（backtest / paper / live / jd / quotes quality / alerts execute）单元测试。"""

import asyncio
import errno
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from main import app
from src.clients.jd_gold import JDGoldError
from src.configs.settings import Settings
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.schemas import BacktestRunRequest
from src.runtime.dependencies import RuntimeDependencies
from src.services.execution.backtest_service import BacktestService
from src.services.prediction.predictor import ModelPredictor

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path: Path) -> Iterator[RuntimeDependencies]:
    runtime = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            timesfm_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
            jd_proactive_auth_enabled=False,
        )
    )
    app.dependency_overrides[RuntimeDependencies.from_request] = lambda: runtime
    try:
        yield runtime
    finally:
        app.dependency_overrides.clear()
        asyncio.run(runtime.close())


def _seed_quote(runtime: RuntimeDependencies, quote_id: str = "app_q_1") -> None:
    now = datetime.now(UTC)
    runtime.quotes.save_quote(
        QuoteRaw(
            quote_id=quote_id,
            source_id="test_bank",
            bid_price=600.0,
            ask_price=600.4,
            quote_at=now,
            received_at=now,
            available_at=now,
            is_tradable=True,
            quality_state=DataQualityState.NORMAL,
            product_code="GOLD_ACCUMULATION",
        )
    )


def test_backtest_and_feasibility_routes(isolated_runtime: RuntimeDependencies) -> None:
    bt_resp = client.post("/api/v1/backtest/run", json={})
    assert bt_resp.status_code == 200
    bt_data = bt_resp.json()
    assert bt_data["product_code"] == "GOLD_ACCUMULATION"
    assert bt_data["quote_count"] == 0

    # 空白 quotes_file 与倒置时间区间应在请求模型层返回 422
    assert client.post("/api/v1/backtest/run", json={"quotes_file": ""}).status_code == 422
    assert client.post("/api/v1/backtest/run", json={"quotes_file": "   "}).status_code == 422
    assert (
        client.post(
            "/api/v1/backtest/run",
            json={
                "start_time": "2026-01-02T00:00:00+00:00",
                "end_time": "2026-01-01T00:00:00+00:00",
            },
        ).status_code
        == 422
    )

    # 指向已有子目录的 quotes_file 应返回 400 而非触发 IsADirectoryError 导致 500，且不泄露宿主机目录前缀
    models_dir = isolated_runtime.settings.resolved_data_dir / "models"
    models_dir.mkdir(exist_ok=True)
    dir_resp = client.post("/api/v1/backtest/run", json={"quotes_file": "models"})
    assert dir_resp.status_code == 400
    dir_detail = dir_resp.json()["detail"]
    assert "不是有效文件" in dir_detail
    assert str(isolated_runtime.settings.resolved_data_dir) not in dir_detail
    assert str(isolated_runtime.settings.resolved_data_dir.resolve()) not in dir_detail

    feas_resp = client.post("/api/v1/backtest/feasibility", json={"annual_volatility": 0.17})
    assert feas_resp.status_code == 200
    feas_data = feas_resp.json()
    assert feas_data["annual_volatility"] == 0.17
    assert len(feas_data["rows"]) > 0
    assert isinstance(feas_data["has_viable_period"], bool)


def test_backtest_route_quotes_file_errors_sanitize_paths_and_handle_oserror(
    isolated_runtime: RuntimeDependencies,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 /api/v1/backtest/run 对 quotes_file 404/400/500 均脱敏宿主机路径并兜底通用 OSError。"""
    data_dir = isolated_runtime.settings.resolved_data_dir
    resolved_data_dir = data_dir.resolve()

    # 1. 不存在的行情文件应返回 404，仅暴露 basename，不泄露 DATA_DIR 与子目录前缀
    missing_resp = client.post("/api/v1/backtest/run", json={"quotes_file": "nested/missing_quotes.jsonl"})
    assert missing_resp.status_code == 404
    missing_detail = missing_resp.json()["detail"]
    assert missing_detail == "未找到回测行情文件：missing_quotes.jsonl"
    assert str(data_dir) not in missing_detail
    assert str(resolved_data_dir) not in missing_detail
    assert "nested" not in missing_detail

    # 2. 指向嵌套子目录或数据根目录应返回 400，且剥离宿主机绝对路径前缀
    nested_dir = data_dir / "nested" / "sub_dir"
    nested_dir.mkdir(parents=True, exist_ok=True)
    for raw_target, expected_label in [("nested/sub_dir", "sub_dir"), (".", ".")]:
        dir_resp = client.post("/api/v1/backtest/run", json={"quotes_file": raw_target})
        assert dir_resp.status_code == 400
        dir_detail = dir_resp.json()["detail"]
        assert f"不是有效文件：{expected_label}" in dir_detail
        assert str(data_dir) not in dir_detail
        assert str(resolved_data_dir) not in dir_detail
        assert "nested" not in dir_detail

    # 2.5 路径穿越（../）应返回 400 且不泄露宿主机目录前缀
    traversal_resp = client.post("/api/v1/backtest/run", json={"quotes_file": "../escape.jsonl"})
    assert traversal_resp.status_code == 400
    traversal_detail = traversal_resp.json()["detail"]
    assert str(data_dir) not in traversal_detail
    assert str(resolved_data_dir) not in traversal_detail

    # 3. 读取行情文件遇到 PermissionError 等通用 OSError 时返回统一 500，且日志与响应均不泄露绝对路径
    locked_file = resolved_data_dir / "locked_quotes.jsonl"
    locked_file.write_text("", encoding="utf-8")
    with (
        caplog.at_level(logging.WARNING, logger="src.routers.v1.backtest"),
        patch.object(
            isolated_runtime.backtest,
            "_load_quotes_from_file",
            side_effect=PermissionError(errno.EACCES, "Permission denied", str(locked_file)),
        ),
    ):
        err_resp = client.post("/api/v1/backtest/run", json={"quotes_file": "locked_quotes.jsonl"})
    assert err_resp.status_code == 500
    err_detail = err_resp.json()["detail"]
    assert err_detail == "回测文件读写失败，请检查服务端存储状态"
    assert str(data_dir) not in err_detail
    assert str(resolved_data_dir) not in err_detail
    assert "Permission denied" not in err_detail
    assert "locked_quotes.jsonl" not in err_detail
    assert any("PermissionError" in record.getMessage() for record in caplog.records)
    assert all(
        str(data_dir) not in record.getMessage()
        and str(resolved_data_dir) not in record.getMessage()
        and "Permission denied" not in record.getMessage()
        for record in caplog.records
    )

    # 异常路径结束后应正确释放回测互斥锁
    assert isolated_runtime.backtest_lock.acquire(blocking=False)
    isolated_runtime.backtest_lock.release()


def test_backtest_route_enables_lcb_gate_by_default_and_allows_explicit_disable(
    isolated_runtime: RuntimeDependencies,
) -> None:
    """验证 /api/v1/backtest/run 缺省开启 LCB 门禁，且支持显式传 false 关闭。"""
    assert BacktestRunRequest().use_lcb_gate is True

    # 期望净收益高于门槛但 LCB 低于门槛：仅在关闭 LCB 门禁时才会产生开仓成交
    class _LcbGateStubModel:
        def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.008,
                net_return_lcb=-0.012,
                win_probability=0.72,
                uncertainty=0.02,
            )

        def get_model_info(self) -> dict[str, object]:
            return {"model_version": "lcb_stub_v1"}

    base = datetime(2026, 1, 5, 2, 0, tzinfo=UTC)
    for idx in range(5):
        ts = base + timedelta(hours=idx)
        isolated_runtime.quotes.save_quote(
            QuoteRaw(
                quote_id=f"lcb_gate_q_{idx}",
                source_id="test_bank",
                bid_price=600.0 + idx * 0.5,
                ask_price=600.3 + idx * 0.5,
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
                product_code="GOLD_ACCUMULATION",
            )
        )

    fee_rule = FeeRule(
        buy_fee_rate=isolated_runtime.settings.buy_fee_rate,
        sell_fee_rate=isolated_runtime.settings.sell_fee_rate,
    )
    isolated_runtime.backtest = BacktestService(
        quotes=isolated_runtime.quotes,
        feature_engine=isolated_runtime.features,
        predictor=ModelPredictor(fee_rule=fee_rule, model=_LcbGateStubModel()),
        decision_engine=isolated_runtime.decision,
        risk_engine=isolated_runtime.risk,
        fee_rule=fee_rule,
        calendar=isolated_runtime.calendar,
    )

    with patch.object(isolated_runtime.backtest, "run", wraps=isolated_runtime.backtest.run) as run_spy:
        default_resp = client.post("/api/v1/backtest/run", json={})
        assert default_resp.status_code == 200
        assert run_spy.call_args.kwargs["use_lcb_gate"] is True
        assert run_spy.call_args.kwargs["edge_threshold"] == pytest.approx(BacktestRunRequest().edge_threshold)
        assert run_spy.call_args.kwargs["apply_news_risk"] is False
        assert default_resp.json()["shadow_report"]["total_trades"] == 0

        relaxed_resp = client.post(
            "/api/v1/backtest/run",
            json={"use_lcb_gate": False, "edge_threshold": 0.002, "apply_news_risk": True},
        )
        assert relaxed_resp.status_code == 200
        assert run_spy.call_args.kwargs["use_lcb_gate"] is False
        assert run_spy.call_args.kwargs["edge_threshold"] == pytest.approx(0.002)
        assert run_spy.call_args.kwargs["apply_news_risk"] is True
        assert relaxed_resp.json()["shadow_report"]["total_trades"] > 0


def test_paper_routes_local_and_jd_guard(isolated_runtime: RuntimeDependencies) -> None:
    _seed_quote(isolated_runtime)

    status_resp = client.get("/api/v1/paper/status?engine=local")
    assert status_resp.status_code == 200
    assert status_resp.json()["engine"] == "local"

    step_resp = client.post("/api/v1/paper/step", json={})
    assert step_resp.status_code == 200
    assert step_resp.json()["product_code"] == "GOLD_ACCUMULATION"

    buy_resp = client.post(
        "/api/v1/paper/orders",
        json={"engine": "local", "direction": "BUY", "grams": 2.0},
    )
    assert buy_resp.status_code == 200
    assert buy_resp.json()["fill"]["is_filled"] is True

    # 京东模拟盘未传 confirm=true 返回 400
    jd_guard_resp = client.post(
        "/api/v1/paper/orders",
        json={"engine": "jd", "direction": "BUY", "grams": 1.0, "confirm": False},
    )
    assert jd_guard_resp.status_code == 400
    assert "显式确认" in jd_guard_resp.json()["detail"]


def test_live_routes_control_and_batch_orders(isolated_runtime: RuntimeDependencies) -> None:
    _seed_quote(isolated_runtime)

    status_resp = client.get("/api/v1/live/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["risk_state"] == "NORMAL"

    step_resp = client.post("/api/v1/live/step", json={})
    assert step_resp.status_code == 200
    assert step_resp.json()["kill_switch_active"] is False

    halt_resp = client.post("/api/v1/live/halt", json={"reason": "UNIT_TEST_HALT"})
    assert halt_resp.status_code == 200
    assert halt_resp.json()["kill_switch_active"] is True

    resume_resp = client.post("/api/v1/live/resume")
    assert resume_resp.status_code == 200
    assert resume_resp.json()["kill_switch_active"] is False

    reg_resp = client.post(
        "/api/v1/live/batch-orders",
        json={
            "instruction_id": "batch_api_1",
            "direction": "BUY",
            "grams": 2.0,
            "limit_price": 605.0,
            "target_open": "2026-11-30T01:00:00+00:00",
        },
    )
    assert reg_resp.status_code == 200
    assert reg_resp.json()["instruction_id"] == "batch_api_1"

    exec_resp = client.post(
        "/api/v1/live/batch-orders/batch_api_1/execute",
        json={"bank_batch_price": 602.0},
    )
    assert exec_resp.status_code == 200
    assert exec_resp.json()["filled"] is True


def test_quotes_quality_and_alert_execute_with_fill(isolated_runtime: RuntimeDependencies) -> None:
    _seed_quote(isolated_runtime)

    qual_resp = client.get("/api/v1/quotes/quality?product_code=GOLD_ACCUMULATION")
    assert qual_resp.status_code == 200
    assert qual_resp.json()["total_records"] == 1

    # 构造一条待执行提醒并验证带成交参数回填同步记账
    from src.contracts.domains.decision import Decision
    from src.contracts.enums.trading import DecisionAction, HoldingPeriod

    now = datetime.now(UTC)
    quote = isolated_runtime.quotes.get_latest_as_of(as_of=now, product_code="GOLD_ACCUMULATION")
    assert quote is not None
    decision = Decision(
        decision_id="dec_alert_test",
        decision_at=now,
        action=DecisionAction.BUY,
        delta_g=2.0,
        target_inventory_g=2.0,
        horizon_primary=HoldingPeriod.W1,
    )
    alert = isolated_runtime.alerts.create_alert(
        decision=decision,
        quote=quote,
        account=isolated_runtime.ledger.take_snapshot(now),
    )
    assert alert is not None
    assert client.post(f"/api/v1/alerts/{alert.alert_id}/confirm").status_code == 200

    exec_resp = client.post(
        f"/api/v1/alerts/{alert.alert_id}/execute",
        json={"filled_grams": 2.0, "filled_price": 600.4, "fee": 0.0, "bank_order_id": "BANK_001"},
    )
    assert exec_resp.status_code == 200
    assert exec_resp.json()["state"] == "USER_EXECUTED"
    assert isolated_runtime.ledger.take_snapshot().gold_total_g == pytest.approx(2.0)


def test_jd_routes_forwarding_and_error_mapping() -> None:
    with (
        patch(
            "src.services.jd_gold.trade.JDGoldTradeService.get_holdings",
            new=AsyncMock(side_effect=AssertionError("刷新访问了上游持仓")),
        ) as upstream_holdings,
        patch(
            "src.services.jd_gold.trade.JDGoldTradeService.list_conditional_orders",
            new=AsyncMock(return_value={"items": []}),
        ) as mock_cond,
        patch(
            "src.services.jd_gold.analysis.JDGoldAnalysisService.get_opportunities",
            new=AsyncMock(return_value={"signals": []}),
        ),
    ):
        assert client.get("/api/v1/jd/holdings").status_code == 401
        assert client.get("/api/v1/jd/holdings/snapshot").json()["status"] == "auth_required"
        upstream_holdings.assert_not_awaited()
        cond_resp = client.get("/api/v1/jd/conditional-orders?start_date=2026-11-01&end_date=2026-11-24")
        assert cond_resp.status_code == 200
        assert mock_cond.await_count == 1
        assert client.get("/api/v1/jd/analysis/opportunities").json() == {"signals": []}

    # 上游业务异常应映射为 502
    with patch(
        "src.services.jd_gold.analysis.JDGoldAnalysisService.get_order_book",
        new=AsyncMock(side_effect=JDGoldError("UPSTREAM_ERROR", "error")),
    ):
        resp_502 = client.get("/api/v1/jd/analysis/orderbook")
        assert resp_502.status_code == 502


def test_kronos_research_routes_and_scope_guards(isolated_runtime: RuntimeDependencies) -> None:
    state = client.get("/api/v1/kronos/status")
    assert state.status_code == 200
    assert state.json()["model_product"] == "SGE-Au99.99"
    assert client.get("/api/v1/kronos/experiments").json() == {"experiments": [], "total": 0}
    assert client.post("/api/v1/kronos/prepare", json={"output_dir": "../escape"}).status_code == 400
    assert client.post("/api/v1/kronos/train", json={"lookback": 1}).status_code == 422
    with isolated_runtime.kronos_pipeline.state.locked("research"):
        assert client.post("/api/v1/kronos/export", json={}).status_code == 409
    assert client.post("/api/v1/kronos/shadow-step").json()["status"] == "DISABLED"
