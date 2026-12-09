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
from src.apps.https.dependencies import from_request
from src.clients.jd_gold import JDGoldError
from src.configs.settings import Settings
from src.configs.trading import DecisionNetReturnPolicy
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod
from src.contracts.exceptions import KronosDatasetError, KronosTrainingError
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
            predictor_backend="auto",
            timesfm_enabled=False,
            kronos_enabled=False,
            kronos_experiment_dir=str(tmp_path / "kronos_experiments"),
            kronos_dataset_dir=str(tmp_path / "kronos_datasets"),
            timesfm_experiment_dir=str(tmp_path / "timesfm_experiments"),
            timesfm_dataset_dir=str(tmp_path / "timesfm_datasets"),
            news_enabled=False,
            live_quotes_enabled=False,
            jd_proactive_auth_enabled=False,
            jd_sim_auto_trade_enabled=False,
        )
    )
    app.dependency_overrides[from_request] = lambda: runtime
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
        caplog.at_level(logging.WARNING, logger="src.apps.https.v1.backtest"),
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
    """验证 /api/v1/backtest/run 缺省透传 None 继承决策引擎策略，且支持显式覆盖。"""
    default_req = BacktestRunRequest()
    assert default_req.edge_threshold is None
    assert default_req.use_lcb_gate is None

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
        assert run_spy.call_args.kwargs["use_lcb_gate"] is None
        assert run_spy.call_args.kwargs["edge_threshold"] is None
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

        policy = DecisionNetReturnPolicy(entry_threshold=0.003, exit_threshold=-0.006, use_lcb_gate=False)
        injected_decision = isolated_runtime.decision.for_backtest(
            edge_threshold=policy.entry_threshold,
            exit_threshold=policy.exit_threshold,
            use_lcb_gate=policy.use_lcb_gate,
        )
        with patch.object(isolated_runtime.backtest, "_decision", injected_decision):
            configured_resp = client.post("/api/v1/backtest/run", json={})
            assert configured_resp.status_code == 200
            assert run_spy.call_args.kwargs["edge_threshold"] is None
            assert run_spy.call_args.kwargs["use_lcb_gate"] is None
            assert configured_resp.json()["shadow_report"]["total_trades"] > 0

            override_resp = client.post("/api/v1/backtest/run", json={"edge_threshold": 0.004, "use_lcb_gate": True})
            assert override_resp.status_code == 200
            assert run_spy.call_args.kwargs["edge_threshold"] == pytest.approx(0.004)
            assert run_spy.call_args.kwargs["use_lcb_gate"] is True
            assert override_resp.json()["shadow_report"]["total_trades"] == 0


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


def test_paper_jd_daily_trades_route_auth_errors_and_readonly(isolated_runtime: RuntimeDependencies) -> None:
    """验证 GET /api/v1/paper/jd/trades 的日期校验、401/502 映射、响应模型与零写副作用。"""
    from pydantic import SecretStr

    from src.contracts.domains.jd_auth import JDGoldAuthState

    account_spy = AsyncMock(return_value={})
    buy_spy = AsyncMock(return_value={})
    sell_spy = AsyncMock(return_value={})
    step_spy = AsyncMock()
    isolated_runtime.jd_gold.trade.get_or_init_sim_account = account_spy  # type: ignore[method-assign]
    isolated_runtime.jd_gold.trade.execute_sim_buy = buy_spy  # type: ignore[method-assign]
    isolated_runtime.jd_gold.trade.execute_sim_sell = sell_spy  # type: ignore[method-assign]
    isolated_runtime.paper.step_jd = step_spy  # type: ignore[method-assign]

    # 非法日期参数返回 422
    assert client.get("/api/v1/paper/jd/trades?date=2026-02-30").status_code == 422
    assert client.get("/api/v1/paper/jd/trades?date=bad-date").status_code == 422

    # 未授权返回 401
    unauth_resp = client.get("/api/v1/paper/jd/trades?date=2026-12-09")
    assert unauth_resp.status_code == 401
    assert unauth_resp.headers.get("cache-control") == "no-store"

    # 注入有效授权，验证正常一买一卖脱敏回包与上游 502 映射
    valid_auth = JDGoldAuthState(
        access_token=SecretStr("router_sim_token"),
        expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
    )
    isolated_runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]
    isolated_runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "records": [
                {
                    "tradeNo": "RT_SELL_1",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "14:25:10",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.5000克",
                    "tradePriceDesc": "619.20元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "RT_BUY_1",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "10:05:30",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "612.80元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }
    )

    ok_resp = client.get("/api/v1/paper/jd/trades?date=2026-12-09")
    assert ok_resp.status_code == 200
    assert ok_resp.headers.get("cache-control") == "no-store"
    body = ok_resp.json()
    assert body["trade_date"] == "2026-12-09"
    assert body["is_complete"] is True
    assert len(body["trades"]) == 2
    assert body["trades"][0]["trade_id"] == "RT_BUY_1"
    assert body["trades"][0]["direction"] == "BUY"
    assert body["trades"][0]["bank_name"] == "浙商银行"
    assert body["trades"][0]["price"] == pytest.approx(612.80)
    assert body["trades"][1]["trade_id"] == "RT_SELL_1"
    assert body["trades"][1]["direction"] == "SELL"

    # 上游业务异常映射为 502
    isolated_runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
        side_effect=JDGoldError("UPSTREAM_ERROR", "upstream failed")
    )
    err_resp = client.get("/api/v1/paper/jd/trades?date=2026-12-09")
    assert err_resp.status_code == 502

    # 断言图表只读查询零开户与零交易副作用
    account_spy.assert_not_awaited()
    buy_spy.assert_not_awaited()
    sell_spy.assert_not_awaited()
    step_spy.assert_not_awaited()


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

    # 历史遗留 kronos-live- 前缀提醒可通过通用提醒成交入口正常闭环记账
    kronos_decision = Decision(
        decision_id="kronos-live-2026-01-02-BUY",
        decision_at=now,
        action=DecisionAction.BUY,
        delta_g=1.0,
        target_inventory_g=3.0,
        horizon_primary=HoldingPeriod.D1,
    )
    kronos_alert = isolated_runtime.alerts.create_alert(
        decision=kronos_decision,
        quote=quote,
        account=isolated_runtime.ledger.take_snapshot(now),
    )
    assert kronos_alert is not None

    resp_with_payload = client.post(
        f"/api/v1/alerts/{kronos_alert.alert_id}/execute",
        json={"filled_grams": 1.0, "filled_price": 600.4, "fee": 0.0, "bank_order_id": "BANK_K01"},
    )
    assert resp_with_payload.status_code == 200
    assert resp_with_payload.json()["state"] == "USER_EXECUTED"
    assert isolated_runtime.ledger.take_snapshot().gold_total_g == pytest.approx(3.0)
    assert isolated_runtime.live.get_status()["kill_switch_active"] is False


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


def test_kronos_research_routes_and_scope_guards(
    isolated_runtime: RuntimeDependencies,
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = client.get("/api/v1/kronos/status")
    assert state.status_code == 200
    assert state.json()["predictor_backend"] == "auto"
    assert state.json()["kronos_enabled"] is False
    assert client.get("/api/v1/kronos/experiments").json() == {"experiments": [], "total": 0}
    # 已移除特有交易/对账路由
    assert client.post("/api/v1/kronos/shadow-step").status_code == 404
    assert client.get("/api/v1/kronos/reconciliation").status_code == 404

    assert client.post("/api/v1/kronos/prepare", json={"output_dir": "../escape"}).status_code == 400
    assert client.post("/api/v1/kronos/prepare", json={"output_dir": "kronos_experiments/sub"}).status_code == 400
    with pytest.raises(ValueError, match="系统保留运行目录"):
        isolated_runtime.resolve_output_subdir("kronos_experiments")
    assert client.post("/api/v1/kronos/train", json={"n_splits": 0}).status_code == 422
    with isolated_runtime.kronos_lock:
        assert client.post("/api/v1/kronos/export", json={}).status_code == 409
    with isolated_runtime.kronos_file_lock("research"):
        assert client.post("/api/v1/kronos/export", json={}).status_code == 409
    with patch.object(
        isolated_runtime.kronos_pipeline,
        "prepare_dataset",
        side_effect=KronosDatasetError("bad data"),
    ):
        assert client.post("/api/v1/kronos/prepare", json={}).status_code == 400
    with patch.object(
        isolated_runtime.kronos_pipeline,
        "train_and_record",
        side_effect=KronosTrainingError("no torch"),
    ):
        assert client.post("/api/v1/kronos/train", json={}).status_code == 503
    secret_path = str(isolated_runtime.settings.resolved_data_dir / "kronos_experiments" / "secret_weights.bin")
    with (
        caplog.at_level(logging.WARNING, logger="src.apps.https.v1.kronos"),
        patch.object(
            isolated_runtime.kronos_pipeline,
            "export_model",
            side_effect=PermissionError(errno.EACCES, "Permission denied", secret_path),
        ),
    ):
        os_err_resp = client.post("/api/v1/kronos/export", json={})
    assert os_err_resp.status_code == 500
    assert os_err_resp.json()["detail"] == "Kronos 文件读写失败，请检查服务端存储状态"
    assert secret_path not in os_err_resp.json()["detail"]
    assert "Permission denied" not in os_err_resp.json()["detail"]
    assert any(
        "PermissionError" in record.getMessage() and f"errno={errno.EACCES}" in record.getMessage()
        for record in caplog.records
    )
    assert all(
        secret_path not in record.getMessage() and "Permission denied" not in record.getMessage()
        for record in caplog.records
    )

    # 导出未指定 output_model_dir 时应在路由层回退到默认 Kronos 模型目录
    default_export_dir = isolated_runtime.settings.resolved_data_dir / "models" / "kronos" / "v_test"
    with (
        patch.object(isolated_runtime, "default_model_output_dir", return_value=default_export_dir) as default_dir_mock,
        patch.object(
            isolated_runtime.kronos_pipeline,
            "export_model",
            side_effect=KronosDatasetError("stop_after_route"),
        ) as export_mock,
    ):
        assert client.post("/api/v1/kronos/export", json={}).status_code == 400
    default_dir_mock.assert_called_once_with("kronos")
    assert export_mock.call_args.args[0].output_model_dir == str(default_export_dir)

    # 一键流水线应在路由边界清空 train/backtest 子阶段路径字段，避免外部路径覆盖穿透至 Service
    with patch.object(
        isolated_runtime.kronos_pipeline,
        "run_full_pipeline",
        side_effect=KronosDatasetError("stop_after_route"),
    ) as pipeline_mock:
        pipeline_resp = client.post(
            "/api/v1/kronos/pipeline",
            json={
                "train": {"dataset_dir": "../escape_ds", "output_model_dir": "../escape_model"},
                "backtest": {"model_dir": "../escape_model", "dataset_dir": "../escape_ds"},
            },
        )
    assert pipeline_resp.status_code == 400
    forwarded_pipeline_req = pipeline_mock.call_args.args[0]
    assert forwarded_pipeline_req.train.dataset_dir is None
    assert forwarded_pipeline_req.train.output_model_dir is None
    assert forwarded_pipeline_req.backtest.model_dir is None
    assert forwarded_pipeline_req.backtest.dataset_dir is None


def test_kronos_pipeline_route_path_bounds_and_lock_conflicts(
    isolated_runtime: RuntimeDependencies,
) -> None:
    """验证 /api/v1/kronos/pipeline 的嵌套输出路径越界拦截与 409 锁冲突映射。"""
    # prepare.output_dir 与顶层 output_model_dir 越界或指向保留目录均应返回 400 且不触发 Service
    with patch.object(isolated_runtime.kronos_pipeline, "run_full_pipeline") as pipeline_mock:
        assert client.post("/api/v1/kronos/pipeline", json={"prepare": {"output_dir": "../escape"}}).status_code == 400
        assert (
            client.post(
                "/api/v1/kronos/pipeline", json={"prepare": {"output_dir": "kronos_experiments/sub"}}
            ).status_code
            == 400
        )
        assert client.post("/api/v1/kronos/pipeline", json={"output_model_dir": "../escape"}).status_code == 400
        assert (
            client.post("/api/v1/kronos/pipeline", json={"output_model_dir": "kronos_experiments/sub"}).status_code
            == 400
        )
        pipeline_mock.assert_not_called()

    # 进程内互斥锁与跨进程文件锁冲突均应返回 409
    with isolated_runtime.kronos_lock:
        assert client.post("/api/v1/kronos/pipeline", json={}).status_code == 409
    with isolated_runtime.kronos_file_lock("research"):
        assert client.post("/api/v1/kronos/pipeline", json={}).status_code == 409


def test_kronos_forecast_route_path_guard_and_error_mapping(
    isolated_runtime: RuntimeDependencies,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 /api/v1/kronos/forecast 的 model_dir 路径边界校验与异常状态码映射。"""
    # model_dir 路径穿越应返回 400 且不进入 Service
    with patch.object(isolated_runtime.kronos_pipeline, "forecast_klines") as forecast_mock:
        escape_resp = client.post("/api/v1/kronos/forecast", json={"model_dir": "../escape_model"})
        assert escape_resp.status_code == 400
        forecast_mock.assert_not_called()

    # 参数越界应返回 422
    assert client.post("/api/v1/kronos/forecast", json={"lookback": 1}).status_code == 422
    assert client.post("/api/v1/kronos/forecast", json={"pred_len": 0}).status_code == 422

    # 合法相对 model_dir 应在路由层解析到 DATA_DIR 下并透传
    expected_model_dir = str((isolated_runtime.settings.resolved_data_dir / "models" / "kronos" / "v1").resolve())
    with patch.object(
        isolated_runtime.kronos_pipeline,
        "forecast_klines",
        side_effect=KronosDatasetError("bars_missing"),
    ) as forecast_mock:
        ds_err_resp = client.post("/api/v1/kronos/forecast", json={"model_dir": "models/kronos/v1"})
    assert ds_err_resp.status_code == 400
    assert ds_err_resp.json()["detail"] == "bars_missing"
    assert forecast_mock.call_args.args[0].model_dir == expected_model_dir

    # KronosTrainingError -> 503，BlockingIOError -> 409
    with patch.object(
        isolated_runtime.kronos_pipeline,
        "forecast_klines",
        side_effect=KronosTrainingError("model unavailable"),
    ):
        train_err_resp = client.post("/api/v1/kronos/forecast", json={})
    assert train_err_resp.status_code == 503
    assert train_err_resp.json()["detail"] == "model unavailable"

    with patch.object(
        isolated_runtime.kronos_pipeline,
        "forecast_klines",
        side_effect=BlockingIOError("locked"),
    ):
        lock_err_resp = client.post("/api/v1/kronos/forecast", json={})
    assert lock_err_resp.status_code == 409

    # OSError -> 500 统一脱敏，不泄露宿主机路径与底层错误信息
    secret_path = str(isolated_runtime.settings.resolved_data_dir / "models" / "kronos" / "secret.bin")
    with (
        caplog.at_level(logging.WARNING, logger="src.apps.https.v1.kronos"),
        patch.object(
            isolated_runtime.kronos_pipeline,
            "forecast_klines",
            side_effect=PermissionError(errno.EACCES, "Permission denied", secret_path),
        ),
    ):
        os_err_resp = client.post("/api/v1/kronos/forecast", json={})
    assert os_err_resp.status_code == 500
    assert os_err_resp.json()["detail"] == "Kronos 文件读写失败，请检查服务端存储状态"
    assert secret_path not in os_err_resp.json()["detail"]
    assert "Permission denied" not in os_err_resp.json()["detail"]
    assert any(
        "PermissionError" in record.getMessage() and f"errno={errno.EACCES}" in record.getMessage()
        for record in caplog.records
    )
    assert all(
        secret_path not in record.getMessage() and "Permission denied" not in record.getMessage()
        for record in caplog.records
    )


def test_fusion_pipeline_defaults_and_research_guards(
    isolated_runtime: RuntimeDependencies,
) -> None:
    """覆盖默认参数无配置、命中配置、作用域不匹配、锁冲突与研究模式拒绝自动晋升。"""
    from src.contracts.enums.trading import HoldingPeriod
    from src.contracts.schemas.fusion import (
        AblationMetricRow,
        FullPipelineExperimentRequest,
        FullPipelineHoldoutResult,
        FullPipelineSearchReport,
        FullPipelineSnapshotEvidence,
    )
    from src.services.prediction.full_pipeline_experiment import FullPipelineExperimentService

    # 1. 无配置时返回内置默认值
    resp_empty = client.get(
        "/api/v1/models/fusion/pipeline/defaults",
        params={"instrument_id": "CZBANK_GOLD", "kline_interval": "day"},
    )
    assert resp_empty.status_code == 200
    body_empty = resp_empty.json()
    assert body_empty["source"] == "builtin_default"
    assert body_empty["preset_report"] is None
    assert body_empty["defaults"]["horizons"] == ["3d"]

    # 2. 注入已验收的 SGE_AU9999 推荐报告后，匹配作用域返回 preset_report，不匹配作用域回退内置默认
    as_of = datetime(2026, 11, 26, 7, 30, tzinfo=UTC)
    recommended_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=as_of,
        horizons=[HoldingPeriod.D1, HoldingPeriod.D3, HoldingPeriod.W1],
        num_boost_round=120,
        learning_rate=0.03,
        proposed_position_pct=0.40,
        max_gold_exposure_pct=0.45,
        cooldown_seconds=259200.0,
    )
    e11_row = AblationMetricRow(
        experiment_code="E11",
        name="完整主流程",
        backend="full_pipeline",
        total_net_return_pct=4.5,
        sharpe_ratio=1.5,
        max_drawdown_pct=1.2,
        win_rate=0.75,
        trade_count=5,
        fee_drag_pct=0.5,
    )
    preset_report = FullPipelineSearchReport(
        run_id="fsearch_20261203_000000_test1234",
        status="recommended",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=as_of,
        data_evidence=FullPipelineSnapshotEvidence(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="sge_daily",
            as_of=as_of,
            total_bars=500,
            data_hash="a" * 64,
            product_config_version="SGE_AU9999:abc123",
            buy_fee_rate=0.0,
            sell_fee_rate=0.0008,
            spread_pct=0.002,
        ),
        baseline_params=recommended_req,
        selected_candidate_id="cand_01",
        recommended_params=recommended_req,
        holdout=FullPipelineHoldoutResult(
            fit_end=350,
            test_start=355,
            test_end=500,
            candidate_id="cand_01",
            candidate_ablations=[e11_row],
            baseline_e11=e11_row.model_copy(update={"total_net_return_pct": 2.0}),
            passed=True,
        ),
        executed_at=as_of,
    )
    from src.repositories.market_bar import MarketBarRepository

    isolated_runtime.full_pipeline_experiment = FullPipelineExperimentService(
        market_bars=MarketBarRepository(isolated_runtime.settings.database_path),
        products=isolated_runtime.products,
        fusion_training=isolated_runtime.fusion_training,
        model_registry_repo=isolated_runtime.model_registry_repo,
        model_registry_service=isolated_runtime.model_registry,
        evaluator=isolated_runtime.full_pipeline_evaluator,
        preset_reports={("SGE_AU9999", "SGE-Au99.99", "day"): preset_report},
    )

    resp_hit = client.get(
        "/api/v1/models/fusion/pipeline/defaults",
        params={"instrument_id": "SGE_AU9999", "kline_product": "SGE-Au99.99", "kline_interval": "day"},
    )
    assert resp_hit.status_code == 200
    body_hit = resp_hit.json()
    assert body_hit["source"] == "preset_report"
    assert body_hit["preset_report"]["run_id"] == "fsearch_20261203_000000_test1234"
    assert body_hit["defaults"]["num_boost_round"] == 120
    assert body_hit["defaults"]["evaluation_mode"] == "research"

    # 作用域不匹配（m60）应回退内置默认
    resp_miss = client.get(
        "/api/v1/models/fusion/pipeline/defaults",
        params={"instrument_id": "SGE_AU9999", "kline_interval": "m60"},
    )
    assert resp_miss.status_code == 200
    assert resp_miss.json()["source"] == "builtin_default"

    # 3. research 模式拒绝 auto_promote=true（422），超大有限 cooldown_seconds 返回 422
    resp_bad = client.post(
        "/api/v1/models/fusion/pipeline",
        json={
            "evaluation_mode": "research",
            "instrument_id": "SGE_AU9999",
            "kline_interval": "day",
            "kline_source": "sge_daily",
            "as_of": "2026-11-26T07:30:00Z",
            "auto_promote": True,
        },
    )
    assert resp_bad.status_code == 422

    resp_huge_cooldown = client.post(
        "/api/v1/models/fusion/pipeline",
        json={
            "instrument_id": "SGE_AU9999",
            "kline_interval": "day",
            "cooldown_seconds": 1e20,
        },
    )
    assert resp_huge_cooldown.status_code == 422

    # 4. 训练锁冲突返回 409
    with isolated_runtime.training_lock:
        resp_locked = client.post(
            "/api/v1/models/fusion/pipeline",
            json={
                "evaluation_mode": "research",
                "instrument_id": "SGE_AU9999",
                "kline_interval": "day",
                "kline_source": "sge_daily",
                "as_of": "2026-11-26T07:30:00Z",
            },
        )
        assert resp_locked.status_code == 409
