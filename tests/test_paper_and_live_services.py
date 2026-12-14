"""双引擎模拟交易与实盘辅助闭环编排服务单元测试。"""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.configs.settings import Settings
from src.contracts.domains.decision import Decision
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import (
    AlertState,
    DataQualityState,
    DecisionAction,
    HoldingPeriod,
    RiskState,
    TradeDirection,
)
from src.runtime.dependencies import RuntimeDependencies


def _build_runtime(tmp_path: Path) -> RuntimeDependencies:
    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="auto",
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        jd_proactive_auth_enabled=False,
        jd_sim_auto_trade_enabled=False,
    )
    return RuntimeDependencies(settings)


def _seed_uptrend_quotes(runtime: RuntimeDependencies, count: int = 20) -> QuoteRaw:
    base = datetime.now(UTC) - timedelta(hours=count)
    last_quote: QuoteRaw | None = None
    for idx in range(count):
        ts = base + timedelta(hours=idx)
        bid = round(580.0 + idx * 2.0, 4)
        ask = round(bid + 0.2, 4)
        quote = QuoteRaw(
            quote_id=f"seed_q_{idx}",
            source_id="test_bank",
            bid_price=bid,
            ask_price=ask,
            quote_at=ts,
            received_at=ts,
            available_at=ts,
            is_tradable=True,
            quality_state=DataQualityState.NORMAL,
            product_code="GOLD_ACCUMULATION",
        )
        runtime.quotes.save_quote(quote)
        last_quote = quote
    assert last_quote is not None
    return last_quote


def test_paper_local_step_manual_order_and_kill_switch(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    try:
        latest = _seed_uptrend_quotes(runtime, count=10)
        step_res = runtime.paper.step_local(product_code="GOLD_ACCUMULATION", quote=latest, as_of=latest.quote_at)
        assert step_res.quote_id == latest.quote_id
        assert step_res.approved_decision is not None

        order, fill = runtime.paper.submit_local_order(
            direction=TradeDirection.BUY,
            grams=2.0,
            product_code="GOLD_ACCUMULATION",
            quote=latest,
            as_of=latest.quote_at,
        )
        assert fill.is_filled is True
        assert order.filled_grams == 2.0
        assert runtime.paper_ledger.take_snapshot().gold_total_g == pytest.approx(2.0)
        assert runtime.ledger.take_snapshot().gold_total_g == pytest.approx(0.0)

        runtime.execution.trigger_kill_switch("TEST_HALT")
        blocked = runtime.paper.step_local(product_code="GOLD_ACCUMULATION", quote=latest, as_of=latest.quote_at)
        assert "KILL_SWITCH_ACTIVE" in blocked.risk_violations
    finally:
        asyncio.run(runtime.close())


def test_paper_jd_requires_confirm_and_forwards_trade(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    try:
        runtime.jd_gold.trade.execute_sim_buy = AsyncMock(return_value={"status": "OK"})  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="显式确认"):
            asyncio.run(
                runtime.paper.execute_jd_order(
                    direction=TradeDirection.BUY,
                    grams=1.0,
                    confirm=False,
                )
            )

        res = asyncio.run(
            runtime.paper.execute_jd_order(
                direction=TradeDirection.BUY,
                grams=1.0,
                confirm=True,
            )
        )
        assert res == {"status": "OK"}
        runtime.jd_gold.trade.execute_sim_buy.assert_awaited_once()
    finally:
        asyncio.run(runtime.close())


def test_live_alert_lifecycle_and_reconcile_halt(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    try:
        latest = _seed_uptrend_quotes(runtime, count=5)

        def _force_buy(**_kwargs: object) -> Decision:
            return Decision(
                decision_id="dec_live_buy_01",
                decision_at=latest.quote_at,
                action=DecisionAction.BUY,
                target_inventory_g=2.0,
                delta_g=2.0,
                horizon_primary=HoldingPeriod.W1,
                reason_codes=["UNIT_TEST_SIGNAL"],
            )

        runtime.decision.evaluate_decision = _force_buy  # type: ignore[method-assign]
        step = runtime.live.evaluate_once(
            product_code="GOLD_ACCUMULATION",
            trade_grams=2.0,
            quote=latest,
            as_of=latest.quote_at,
        )
        assert step.alert is not None
        alert_id = step.alert.alert_id

        confirmed = runtime.live.confirm_alert(alert_id)
        assert confirmed.state == AlertState.USER_CONFIRMED

        executed = runtime.live.mark_executed(
            alert_id,
            filled_grams=2.0,
            filled_price=latest.ask_price,
            fee=0.0,
            bank_order_id="BANK_001",
        )
        assert executed.state == AlertState.USER_EXECUTED
        assert runtime.ledger.take_snapshot().gold_total_g == pytest.approx(2.0)

        # 刻意传入不一致的银行持仓，触发对账差异与自动熔断
        report, risk = runtime.live.reconcile_snapshot(bank_cash=100000.0, bank_gold_g=0.0)
        assert report.matched is False
        assert risk == RiskState.HALT_RECONCILE
        assert runtime.execution.is_kill_switch_active() is True

        blocked = runtime.live.evaluate_once(product_code="GOLD_ACCUMULATION", quote=latest, as_of=latest.quote_at)
        assert blocked.alert is None
        assert "HALT_RECONCILE_ACTIVE" in blocked.risk_violations
        assert "KILL_SWITCH_ACTIVE" in blocked.risk_violations

        runtime.live.reset_kill_switch()
        status = runtime.live.get_status()
        assert status["risk_state"] == RiskState.NORMAL.value
        assert status["kill_switch_active"] is False
    finally:
        asyncio.run(runtime.close())


def test_paper_step_local_idempotency_concurrency_and_restart_recovery(tmp_path: Path) -> None:
    """验证本地模拟盘稳定委托键在重试、并发与重启后保持幂等且持久化冷却状态。"""
    from concurrent.futures import ThreadPoolExecutor

    fixed_t = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    env_kw: dict[str, object] = {"_env_file": None}
    settings = Settings(
        data_dir=str(tmp_path),
        timesfm_enabled=False,
        news_enabled=False,
        live_quotes_enabled=False,
        jd_proactive_auth_enabled=False,
        **env_kw,  # type: ignore[arg-type]
    )
    runtime = RuntimeDependencies(settings)
    try:
        base = fixed_t - timedelta(hours=15)
        latest: QuoteRaw | None = None
        for idx in range(16):
            ts = base + timedelta(hours=idx)
            q = QuoteRaw(
                quote_id=f"paper_idem_q_{idx}",
                source_id="test_bank",
                bid_price=600.0 + idx * 0.5,
                ask_price=600.2 + idx * 0.5,
                quote_at=ts,
                received_at=ts,
                available_at=ts,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
                product_code="GOLD_ACCUMULATION",
            )
            runtime.quotes.save_quote(q)
            latest = q
        assert latest is not None

        def _force_buy(**kwargs: object) -> Decision:
            return Decision(
                decision_id="dec_paper_buy_1",
                decision_at=latest.quote_at,
                action=DecisionAction.BUY,
                target_inventory_g=2.0,
                delta_g=2.0,
                horizon_primary=HoldingPeriod.W1,
                reason_codes=["IDEM_TEST_BUY"],
            )

        runtime.decision.evaluate_decision = _force_buy  # type: ignore[method-assign]

        def _call_step() -> tuple[str | None, float]:
            res = runtime.paper.step_local(
                product_code="GOLD_ACCUMULATION",
                trade_grams=2.0,
                quote=latest,
                as_of=fixed_t,
            )
            return (res.order.client_order_id if res.order else None), res.snapshot.gold_total_g

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: _call_step(), range(4)))

        assert results[0][0] is not None
        assert runtime.paper_ledger.take_snapshot(fixed_t).gold_total_g == pytest.approx(2.0)
        assert runtime.state_store.load_last_signal_at(scope="paper") == fixed_t
    finally:
        asyncio.run(runtime.close())

    # 模拟进程重启后使用同一 sqlite 目录与相同信号时刻重放，不得重复下单或双倍扣款
    restarted = RuntimeDependencies(settings)
    try:
        assert restarted.state_store.load_last_signal_at(scope="paper") == fixed_t

        def _force_buy_again(**kwargs: object) -> Decision:
            return Decision(
                decision_id="dec_paper_buy_1",
                decision_at=fixed_t,
                action=DecisionAction.BUY,
                target_inventory_g=2.0,
                delta_g=2.0,
                horizon_primary=HoldingPeriod.W1,
                reason_codes=["IDEM_TEST_BUY"],
            )

        restarted.decision.evaluate_decision = _force_buy_again  # type: ignore[method-assign]
        replay = restarted.paper.step_local(
            product_code="GOLD_ACCUMULATION",
            trade_grams=2.0,
            quote=latest,
            as_of=fixed_t,
        )
        assert replay.snapshot.gold_total_g == pytest.approx(2.0)
        assert len(restarted.paper_ledger.get_order_history()) == 1
    finally:
        asyncio.run(restarted.close())


def test_paper_jd_step_and_auto_trader(tmp_path: Path) -> None:
    """验证京东远程模拟盘自动评估、未授权跳过、自动买入下单及急停阻断。"""
    from pydantic import SecretStr

    from src.contracts.domains.jd_auth import JDGoldAuthState

    runtime = _build_runtime(tmp_path)
    try:
        latest = _seed_uptrend_quotes(runtime, count=10)

        # 未登录时应安全跳过远程下单，但仍提供只读量化评估供面板展示
        unauth = asyncio.run(
            runtime.paper.step_jd(
                product_code="GOLD_ACCUMULATION",
                trade_grams=2.0,
                quote=latest,
                as_of=latest.quote_at,
                auto_execute=True,
            )
        )
        assert "JD_AUTH_REQUIRED" in unauth.risk_violations
        assert unauth.prediction is not None
        assert unauth.approved_decision is not None
        assert unauth.approved_decision.action == DecisionAction.ABSTAIN
        assert unauth.approved_decision.delta_g == 0.0
        assert unauth.approved_decision.expected_cost is not None

        # 模拟有效登录态 + 京东模拟账户资产 + 强制买入信号
        valid_auth = JDGoldAuthState(
            access_token=SecretStr("sim_token_123"),
            expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
        )
        runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]
        runtime.jd_gold.trade.get_or_init_sim_account = AsyncMock(  # type: ignore[method-assign]
            return_value={
                "availableAmount": 100000.0,
                "currentHoldingGram": 3.5,
                "costAvgPerGram": 585.0,
                "totalProfit": 42.5,
                "holdingProfit": 15.2,
            }
        )
        runtime.jd_gold.trade.get_sim_trade_overview = AsyncMock(  # type: ignore[method-assign]
            return_value={"buyInfo": {"totalAmount": 0.0, "count": 0}, "sellInfo": {"totalAmount": 0.0, "count": 0}}
        )
        runtime.jd_gold.trade.execute_sim_buy = AsyncMock(return_value={"status": "OK"})  # type: ignore[method-assign]

        def _force_jd_buy(**_kwargs: object) -> Decision:
            return Decision(
                decision_id="dec_jd_auto_buy_1",
                decision_at=latest.quote_at,
                action=DecisionAction.BUY,
                target_inventory_g=2.0,
                delta_g=2.0,
                horizon_primary=HoldingPeriod.W1,
                expected_cost=0.006,
                reason_codes=["JD_AUTO_TEST_BUY"],
            )

        runtime.decision.evaluate_decision = _force_jd_buy  # type: ignore[method-assign]

        traded = asyncio.run(
            runtime.paper.step_jd(
                product_code="GOLD_ACCUMULATION",
                trade_grams=2.0,
                bank="CZB",
                quote=latest,
                as_of=latest.quote_at,
                auto_execute=True,
            )
        )
        assert "自动下单成功" in traded.message
        assert traded.snapshot.cash_available == pytest.approx(100000.0)
        assert traded.snapshot.gold_total_g == pytest.approx(3.5)
        assert traded.snapshot.cost_basis_per_g == pytest.approx(585.0)
        assert traded.snapshot.realized_pnl == pytest.approx(42.5)
        assert traded.snapshot.unrealized_pnl == pytest.approx(15.2)
        runtime.jd_gold.trade.execute_sim_buy.assert_awaited_once()
        assert runtime.state_store.load_last_signal_at(scope="paper_jd") == latest.quote_at

        # 通过 JDSimAutoTrader.run_once 驱动并验证状态记录
        runner_res = asyncio.run(runtime.jd_sim_trader.run_once())
        assert runner_res is not None
        status = runtime.jd_sim_trader.status()
        assert status["run_count"] == 1
        assert status["last_status"] in ("traded", "evaluated")

        # 触发急停后应阻断自动下单，同时保留只读量化评估指标供摘要面板展示
        runtime.execution.trigger_kill_switch("JD_AUTO_HALT")
        halted = asyncio.run(
            runtime.paper.step_jd(
                product_code="GOLD_ACCUMULATION",
                trade_grams=2.0,
                quote=latest,
                as_of=latest.quote_at,
                auto_execute=True,
            )
        )
        assert "KILL_SWITCH_ACTIVE" in halted.risk_violations
        assert halted.prediction is not None
        assert halted.approved_decision is not None
        assert halted.approved_decision.action == DecisionAction.ABSTAIN
        assert halted.approved_decision.delta_g == 0.0
        assert halted.approved_decision.expected_cost is not None
        runtime.jd_gold.trade.execute_sim_buy.assert_awaited_once()

        # 写入一条当前时点的新鲜报价后，通过 JDSimAutoTrader 在急停状态下轮询，确认摘要指标非空且结论仍为前置阻断
        fresh_now = datetime.now(UTC)
        runtime.quotes.save_quote(
            QuoteRaw(
                quote_id="seed_q_fresh_halt",
                source_id="test_bank",
                bid_price=600.0,
                ask_price=600.2,
                quote_at=fresh_now,
                received_at=fresh_now,
                available_at=fresh_now,
                is_tradable=True,
                quality_state=DataQualityState.NORMAL,
                product_code="GOLD_ACCUMULATION",
            )
        )
        halted_runner_res = asyncio.run(runtime.jd_sim_trader.run_once())
        assert halted_runner_res is not None
        halted_status = runtime.jd_sim_trader.status()
        assert halted_status["last_status"] == "halted"
        halted_summary = halted_status["last_quant_summary"]
        assert isinstance(halted_summary, dict)
        assert "前置阻断（KILL_SWITCH_ACTIVE）" in str(halted_summary["conclusion"])
        assert halted_summary["horizon"] is not None
        assert halted_summary["approved_action"] == DecisionAction.ABSTAIN.value
        assert halted_summary["expected_net_return"] is not None
        assert halted_summary["net_return_lcb"] is not None
        assert halted_summary["win_probability"] is not None
        assert halted_summary["expected_cost"] is not None
    finally:
        asyncio.run(runtime.close())


def test_paper_jd_daily_trades_contract_pagination_dedup_and_boundaries(tmp_path: Path) -> None:
    """验证京东模拟盘按日只读流水契约、超 8 笔分页、跨页去重、零时边界、非成交过滤与零写副作用。"""
    from datetime import date
    from zoneinfo import ZoneInfo

    from pydantic import SecretStr

    from src.clients.jd_gold import JDGoldError
    from src.contracts.domains.jd_auth import JDGoldAuthState

    shanghai = ZoneInfo("Asia/Shanghai")
    runtime = _build_runtime(tmp_path)
    try:
        # 1. 未授权时直接拒绝，且不得触发任何远程流水查询或开户/下单调用
        records_spy = AsyncMock(return_value={"records": [], "hasMore": False, "lastId": None})
        account_spy = AsyncMock(return_value={})
        overview_spy = AsyncMock(return_value={})
        buy_spy = AsyncMock(return_value={})
        sell_spy = AsyncMock(return_value={})
        step_spy = AsyncMock()
        runtime.jd_gold.trade.list_sim_trade_records = records_spy  # type: ignore[method-assign]
        runtime.jd_gold.trade.get_or_init_sim_account = account_spy  # type: ignore[method-assign]
        runtime.jd_gold.trade.get_sim_trade_overview = overview_spy  # type: ignore[method-assign]
        runtime.jd_gold.trade.execute_sim_buy = buy_spy  # type: ignore[method-assign]
        runtime.jd_gold.trade.execute_sim_sell = sell_spy  # type: ignore[method-assign]
        runtime.paper.step_jd = step_spy  # type: ignore[method-assign]

        with pytest.raises(JDGoldError) as unauth_exc:
            asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert unauth_exc.value.code == "AUTH_REQUIRED"
        records_spy.assert_not_awaited()

        # 2. 注入有效授权，使用脱敏固定样本（含一买一卖、同分钟双向、超过 8 笔跨页、跨页重复、零时边界与非成交状态）
        valid_auth = JDGoldAuthState(
            access_token=SecretStr("sim_token_read_only"),
            expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
        )
        runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]

        page1 = {
            "records": [
                # 次日 00:00:00（北京时间），应归属 2026-12-10 而非 2026-12-09
                {
                    "tradeNo": "SIM_NEXT_DAY_0000",
                    "tradeDate": "2026-12-10",
                    "tradeTime": "00:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "620.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                # 仅已提交/观望/风控拦截/授权失败/建议等非确认记录，均不得产出标记
                {
                    "tradeNo": "SIM_SUBMITTED_ONLY",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "15:20:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "615.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUBMITTED",
                },
                {
                    "tradeNo": "SIM_HOLD_ACTION",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "15:10:00",
                    "tradeTypeDesc": "HOLD",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "614.00元/克",
                    "bankCode": "CZB",
                },
                {
                    "tradeNo": "SIM_RISK_BLOCKED",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "15:05:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "614.00元/克",
                    "bankCode": "CZB",
                    "tradeStatusDesc": "风控拦截",
                },
                # 当日 9 笔确认成交（倒序跨两页），含同一分钟 14:30 双向成交与一笔缺失成交价
                {
                    "tradeNo": "SIM_09",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "14:30:45",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.5000克",
                    "tradePriceDesc": "618.40元/克",
                    "bankCode": "CMBC",
                    "bankName": "民生银行",
                    "tradeStatus": "FILLED",
                },
                {
                    "tradeNo": "SIM_08",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "14:30:10",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "618.10元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_07",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "13:15:00",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "--",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_06",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "12:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "616.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_05",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "11:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "615.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
            ],
            "hasMore": True,
            "lastId": "cursor_page_2",
        }
        page2 = {
            "records": [
                # 与第一页重复的稳定流水号，应只保留一条
                {
                    "tradeNo": "SIM_05",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "11:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "615.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_04",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "10:30:00",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "0.5000克",
                    "tradePriceDesc": "614.20元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_03",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "10:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "613.50元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_02",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "09:30:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.2500克",
                    "tradePriceDesc": "612.80元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                # 当日北京时间零点整，必须归属 2026-12-09
                {
                    "tradeNo": "SIM_01",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "00:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "610.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                # 前一日 23:59:59（北京时间），不得落入 2026-12-09
                {
                    "tradeNo": "SIM_PREV_DAY_2359",
                    "tradeDate": "2026-12-08",
                    "tradeTime": "23:59:59",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "609.50元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }

        async def _fake_list(
            last_id: str | None = None,
            page_size: int = 50,
            account_type: int = 1,
        ) -> dict[str, object]:
            assert account_type == 1
            assert page_size == 8
            if last_id is None:
                return page1
            if last_id == "cursor_page_2":
                return page2
            raise AssertionError(f"意外的游标请求：{last_id}")

        paged_spy = AsyncMock(side_effect=_fake_list)
        runtime.jd_gold.trade.list_sim_trade_records = paged_spy  # type: ignore[method-assign]

        result = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9), page_size=8))
        assert result.trade_date == "2026-12-09"
        assert result.is_complete is True
        assert result.incomplete_reasons == []
        assert result.pages_fetched == 2
        assert result.skipped_unrecognized == 0
        assert [t.trade_id for t in result.trades] == [
            "SIM_01",
            "SIM_02",
            "SIM_03",
            "SIM_04",
            "SIM_05",
            "SIM_06",
            "SIM_07",
            "SIM_08",
            "SIM_09",
        ]
        # 校验时区、银行名称、来源标注、缺失成交价与同分钟双向成交
        assert result.trades[0].executed_at == datetime(2026, 12, 9, 0, 0, 0, tzinfo=shanghai)
        assert result.trades[0].bank_code == "CZB"
        assert result.trades[0].bank_name == "浙商银行"
        assert result.trades[0].source_label == "京东模拟成交"
        assert result.trades[6].trade_id == "SIM_07"
        assert result.trades[6].price is None
        assert result.trades[7].direction == TradeDirection.BUY
        assert result.trades[8].direction == TradeDirection.SELL
        assert result.trades[8].bank_name == "民生银行"
        assert result.trades[8].price == pytest.approx(618.40)

        # 前一日 23:59:59 归属 2026-12-08
        prev_pages = [
            {
                "records": [
                    {
                        "tradeNo": "SIM_01",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "00:00:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "2.0000克",
                        "tradePriceDesc": "610.00元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    },
                    {
                        "tradeNo": "SIM_PREV_DAY_2359",
                        "tradeDate": "2026-12-08",
                        "tradeTime": "23:59:59",
                        "tradeTypeDesc": "卖出",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "609.50元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    },
                ],
                "hasMore": False,
                "lastId": None,
            }
        ]
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(side_effect=prev_pages)  # type: ignore[method-assign]
        prev_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 8)))
        assert [t.trade_id for t in prev_res.trades] == ["SIM_PREV_DAY_2359"]

        # 断言零写入与零开户副作用
        account_spy.assert_not_awaited()
        overview_spy.assert_not_awaited()
        buy_spy.assert_not_awaited()
        sell_spy.assert_not_awaited()
        step_spy.assert_not_awaited()
    finally:
        asyncio.run(runtime.close())


def test_paper_jd_daily_trades_incomplete_conditions_and_non_descending_pages(tmp_path: Path) -> None:
    """验证重复游标、页数超预算、未识别记录及非倒序分页不会提前截断。"""
    from datetime import date

    from pydantic import SecretStr

    from src.contracts.domains.jd_auth import JDGoldAuthState

    runtime = _build_runtime(tmp_path)
    try:
        valid_auth = JDGoldAuthState(
            access_token=SecretStr("sim_token_incomplete"),
            expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
        )
        runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]

        # 1. 重复游标 + 未识别记录
        dup_pages = [
            {
                "records": [
                    {
                        "tradeNo": "SIM_GOOD_1",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "10:00:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "610.00元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    },
                    {
                        # 缺流水号且价格为负，无法识别
                        "tradeDate": "2026-12-09",
                        "tradeTime": "09:50:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "-5",
                        "tradeStatus": "SUCCESS",
                    },
                ],
                "hasMore": True,
                "lastId": "stuck_cursor",
            },
            {
                "records": [],
                "hasMore": True,
                "lastId": "stuck_cursor",
            },
        ]
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(side_effect=dup_pages)  # type: ignore[method-assign]
        dup_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert dup_res.is_complete is False
        assert "UNRECOGNIZED_RECORDS" in dup_res.incomplete_reasons
        assert "DUPLICATE_CURSOR" in dup_res.incomplete_reasons
        assert dup_res.skipped_unrecognized == 1
        assert [t.trade_id for t in dup_res.trades] == ["SIM_GOOD_1"]

        # 2. 达到页数预算
        budget_pages = [
            {
                "records": [
                    {
                        "tradeNo": "SIM_B1",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "11:00:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "611.00元/克",
                        "tradeStatus": "SUCCESS",
                    }
                ],
                "hasMore": True,
                "lastId": "c1",
            },
            {
                "records": [
                    {
                        "tradeNo": "SIM_B2",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "10:00:00",
                        "tradeTypeDesc": "卖出",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "612.00元/克",
                        "tradeStatus": "SUCCESS",
                    }
                ],
                "hasMore": True,
                "lastId": "c2",
            },
        ]
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(side_effect=budget_pages)  # type: ignore[method-assign]
        budget_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9), max_pages=2))
        assert budget_res.is_complete is False
        assert "PAGE_BUDGET_EXCEEDED" in budget_res.incomplete_reasons
        assert budget_res.pages_fetched == 2

        # 3. 前页局部降序且跨过目标日初，后页仍含目标日成交时不得提前退出，必须保留后页成交
        cross_day_out_of_order_pages = [
            {
                "records": [
                    {
                        "tradeNo": "SIM_DESC_TODAY",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "10:00:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "615.00元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    },
                    {
                        "tradeNo": "SIM_DESC_PREV_DAY",
                        "tradeDate": "2026-12-08",
                        "tradeTime": "23:55:00",
                        "tradeTypeDesc": "卖出",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "609.00元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    },
                ],
                "hasMore": True,
                "lastId": "page_after_cross_day",
            },
            {
                "records": [
                    {
                        "tradeNo": "SIM_LATE_PAGE_TARGET",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "09:05:00",
                        "tradeTypeDesc": "卖出",
                        "tradeGramDesc": "2.0000克",
                        "tradePriceDesc": "614.20元/克",
                        "bankCode": "CMBC",
                        "tradeStatus": "FILLED",
                    }
                ],
                "hasMore": False,
                "lastId": None,
            },
        ]
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
            side_effect=cross_day_out_of_order_pages
        )
        cross_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert cross_res.is_complete is True
        assert cross_res.pages_fetched == 2
        assert [t.trade_id for t in cross_res.trades] == ["SIM_LATE_PAGE_TARGET", "SIM_DESC_TODAY"]

        # 4. 无法确认终页（缺失 hasMore 字段且存在记录）时必须标记不完整
        unknown_end_pages = [
            {
                "records": [
                    {
                        "tradeNo": "SIM_UNKNOWN_END",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "10:15:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "615.00元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    }
                ],
            }
        ]
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(side_effect=unknown_end_pages)  # type: ignore[method-assign]
        unknown_end_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert unknown_end_res.is_complete is False
        assert "UNKNOWN_PAGINATION_END" in unknown_end_res.incomplete_reasons
        assert [t.trade_id for t in unknown_end_res.trades] == ["SIM_UNKNOWN_END"]
    finally:
        asyncio.run(runtime.close())


def test_paper_jd_daily_trades_rejects_missing_status_and_create_time_only(tmp_path: Path) -> None:
    """验证缺状态与仅有创建时间均不得画成交箭头并进入不完整状态，明确成交的买卖样本正常返回。"""
    from datetime import date

    from pydantic import SecretStr

    from src.contracts.domains.jd_auth import JDGoldAuthState

    runtime = _build_runtime(tmp_path)
    try:
        valid_auth = JDGoldAuthState(
            access_token=SecretStr("sim_token_strict"),
            expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
        )
        runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]

        # 1. 明确成交的一买一卖正例
        confirmed_payload = {
            "records": [
                {
                    "tradeNo": "STRICT_BUY_1",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "10:05:12",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "612.80元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "STRICT_SELL_1",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "14:20:30",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.5000克",
                    "tradePriceDesc": "618.40元/克",
                    "bankCode": "CMBC",
                    "tradeStatus": "FILLED",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=confirmed_payload)  # type: ignore[method-assign]
        ok_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert ok_res.is_complete is True
        assert ok_res.skipped_unrecognized == 0
        assert [(t.trade_id, t.direction) for t in ok_res.trades] == [
            ("STRICT_BUY_1", TradeDirection.BUY),
            ("STRICT_SELL_1", TradeDirection.SELL),
        ]

        # 2. 仅缺状态字段：不得视为已成交，标记不完整
        missing_status_payload = {
            "records": [
                {
                    "tradeNo": "NO_STATUS_1",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "10:15:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "613.00元/克",
                    "bankCode": "CZB",
                }
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=missing_status_payload)  # type: ignore[method-assign]
        no_status_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert no_status_res.trades == []
        assert no_status_res.is_complete is False
        assert no_status_res.skipped_unrecognized == 1
        assert "UNRECOGNIZED_RECORDS" in no_status_res.incomplete_reasons

        # 3. 仅有 createTime 而无实际成交时间：不得视为已成交，标记不完整
        create_time_only_payload = {
            "records": [
                {
                    "tradeNo": "CREATE_ONLY_1",
                    "createTime": "2026-12-09 11:00:00",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "616.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                }
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=create_time_only_payload)  # type: ignore[method-assign]
        create_only_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert create_only_res.trades == []
        assert create_only_res.is_complete is False
        assert create_only_res.skipped_unrecognized == 1
        assert "UNRECOGNIZED_RECORDS" in create_only_res.incomplete_reasons
    finally:
        asyncio.run(runtime.close())


def test_paper_jd_daily_trades_review_hardening_time_pagination_null_and_units(tmp_path: Path) -> None:
    """验证紧凑日期拒绝、未知终页续读、空页/null 对照以及克重与非人民币计价单位校验。"""
    from datetime import date
    from zoneinfo import ZoneInfo

    from pydantic import SecretStr

    from src.contracts.domains.jd_auth import JDGoldAuthState

    shanghai = ZoneInfo("Asia/Shanghai")
    runtime = _build_runtime(tmp_path)
    try:
        valid_auth = JDGoldAuthState(
            access_token=SecretStr("sim_token_hardening"),
            expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
        )
        runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]

        # 1. 紧凑日期 "20261209" 不得解析为零点成交并标记不完整，同时真实 00:00:00 成交正例保留
        compact_date_payload = {
            "records": [
                {
                    "tradeNo": "COMPACT_DATE_ONLY",
                    "tradeTime": "20261209",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "615.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "REAL_MIDNIGHT_FILL",
                    "tradeTime": "2026-12-09 00:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "610.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=compact_date_payload)  # type: ignore[method-assign]
        compact_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert compact_res.is_complete is False
        assert compact_res.skipped_unrecognized == 1
        assert "UNRECOGNIZED_RECORDS" in compact_res.incomplete_reasons
        assert [t.trade_id for t in compact_res.trades] == ["REAL_MIDNIGHT_FILL"]
        assert compact_res.trades[0].executed_at == datetime(2026, 12, 9, 0, 0, 0, tzinfo=shanghai)

        # 2. 第一页缺少 hasMore 但提供有效 lastId，应继续读取第二页并拿到目标日成交后明确结束
        missing_has_more_with_cursor_pages = [
            {
                "records": [
                    {
                        "tradeNo": "PAGE1_OTHER_DAY",
                        "tradeDate": "2026-12-10",
                        "tradeTime": "09:00:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": "620.00元/克",
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    }
                ],
                "lastId": "cursor_page_2",
            },
            {
                "records": [
                    {
                        "tradeNo": "PAGE2_TARGET_FILL",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "10:20:00",
                        "tradeTypeDesc": "卖出",
                        "tradeGramDesc": "1.5000克",
                        "tradePriceDesc": "616.80元/克",
                        "bankCode": "CMBC",
                        "tradeStatus": "FILLED",
                    }
                ],
                "hasMore": False,
                "lastId": None,
            },
        ]
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
            side_effect=missing_has_more_with_cursor_pages
        )
        follow_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert follow_res.is_complete is True
        assert follow_res.pages_fetched == 2
        assert [t.trade_id for t in follow_res.trades] == ["PAGE2_TARGET_FILL"]

        # 3. 空列表对照：明确 hasMore=False 返回完整；缺少 hasMore 且无游标返回 UNKNOWN_PAGINATION_END
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
            return_value={"records": [], "hasMore": False, "lastId": None}
        )
        explicit_empty = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert explicit_empty.is_complete is True
        assert explicit_empty.trades == []
        assert explicit_empty.incomplete_reasons == []

        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
            return_value={"records": []}
        )
        ambiguous_empty = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert ambiguous_empty.is_complete is False
        assert ambiguous_empty.trades == []
        assert "UNKNOWN_PAGINATION_END" in ambiguous_empty.incomplete_reasons

        # 4. records 为 null 时返回 INVALID_RECORDS_FIELD 并标记不完整（与显式空数组区分）
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(  # type: ignore[method-assign]
            return_value={"records": None, "hasMore": False}
        )
        null_records = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert null_records.is_complete is False
        assert null_records.trades == []
        assert "INVALID_RECORDS_FIELD" in null_records.incomplete_reasons

        # 5. 单位校验：非人民币单价（金叶子/克）保留成交且 price 置空；非克重单位（2元）进入不完整状态
        unit_check_payload = {
            "records": [
                {
                    "tradeNo": "SIM_LEAF_PRICE",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "11:05:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "615金叶子/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "SIM_BAD_GRAM_UNIT",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "11:10:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2元",
                    "tradePriceDesc": "615.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=unit_check_payload)  # type: ignore[method-assign]
        unit_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert unit_res.is_complete is False
        assert unit_res.skipped_unrecognized == 1
        assert "UNRECOGNIZED_RECORDS" in unit_res.incomplete_reasons
        assert [t.trade_id for t in unit_res.trades] == ["SIM_LEAF_PRICE"]
        assert unit_res.trades[0].grams == pytest.approx(2.0)
        assert unit_res.trades[0].price is None

        # 6. 基本 ISO 8601 带时分紧凑时间（20261209T103500+0800）与纯紧凑日期（20261209）对照
        basic_iso_payload = {
            "records": [
                {
                    "tradeNo": "BASIC_DATE_ONLY",
                    "tradeTime": "20261209",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "615.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "BASIC_ISO_WITH_HM",
                    "tradeTime": "20261209T103500+0800",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.2000克",
                    "tradePriceDesc": "617.50元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=basic_iso_payload)  # type: ignore[method-assign]
        basic_iso_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert basic_iso_res.is_complete is False
        assert basic_iso_res.skipped_unrecognized == 1
        assert "UNRECOGNIZED_RECORDS" in basic_iso_res.incomplete_reasons
        assert [t.trade_id for t in basic_iso_res.trades] == ["BASIC_ISO_WITH_HM"]
        assert basic_iso_res.trades[0].executed_at == datetime(2026, 12, 9, 10, 35, 0, tzinfo=shanghai)

        # 7. 等价外币单价前缀与后缀写法均应保留成交并将 price 置空
        for raw_price in ("615 USD/oz", "USD 615/oz", "$615/oz"):
            fx_payload = {
                "records": [
                    {
                        "tradeNo": "SIM_FX_PRICE",
                        "tradeDate": "2026-12-09",
                        "tradeTime": "11:25:00",
                        "tradeTypeDesc": "买入",
                        "tradeGramDesc": "1.0000克",
                        "tradePriceDesc": raw_price,
                        "bankCode": "CZB",
                        "tradeStatus": "SUCCESS",
                    }
                ],
                "hasMore": False,
                "lastId": None,
            }
            runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=fx_payload)  # type: ignore[method-assign]
            fx_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
            assert fx_res.is_complete is True
            assert len(fx_res.trades) == 1
            assert fx_res.trades[0].trade_id == "SIM_FX_PRICE"
            assert fx_res.trades[0].executed_at == datetime(2026, 12, 9, 11, 25, 0, tzinfo=shanghai)
            assert fx_res.trades[0].price is None

        # 8. 同页跨日对照：其他日期（12 月 8 日）缺状态记录不得污染目标日（12 月 9 日）完整性
        cross_day_unrec_payload = {
            "records": [
                {
                    "tradeNo": "TARGET_DAY_OK",
                    "tradeDate": "2026-12-09",
                    "tradeTime": "14:00:00",
                    "tradeTypeDesc": "买入",
                    "tradeGramDesc": "2.0000克",
                    "tradePriceDesc": "616.00元/克",
                    "bankCode": "CZB",
                    "tradeStatus": "SUCCESS",
                },
                {
                    "tradeNo": "OTHER_DAY_MISSING_STATUS",
                    "tradeDate": "2026-12-08",
                    "tradeTime": "15:00:00",
                    "tradeTypeDesc": "卖出",
                    "tradeGramDesc": "1.0000克",
                    "tradePriceDesc": "609.00元/克",
                    "bankCode": "CZB",
                },
            ],
            "hasMore": False,
            "lastId": None,
        }
        runtime.jd_gold.trade.list_sim_trade_records = AsyncMock(return_value=cross_day_unrec_payload)  # type: ignore[method-assign]
        cross_day_res = asyncio.run(runtime.paper.list_jd_daily_trades(trade_date=date(2026, 12, 9)))
        assert cross_day_res.is_complete is True
        assert cross_day_res.skipped_unrecognized == 0
        assert cross_day_res.incomplete_reasons == []
        assert [t.trade_id for t in cross_day_res.trades] == ["TARGET_DAY_OK"]
    finally:
        asyncio.run(runtime.close())
