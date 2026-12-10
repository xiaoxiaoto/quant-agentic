"""覆盖风控熔断、报价时效、合成洗白、限价/部分成交与模拟盘延迟漂移 5 项修复的单元测试。"""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from src.configs.settings import Settings
from src.contracts.domains.decision import Decision
from src.contracts.domains.execution import RFQFillResult, RFQRequest
from src.contracts.domains.jd_auth import JDGoldAuthState
from src.contracts.domains.quote import QuoteRaw
from src.contracts.domains.reference_quote import ReferenceQuote
from src.contracts.enums.trading import (
    DataQualityState,
    DecisionAction,
    HoldingPeriod,
    OrderState,
    RiskState,
    TradeDirection,
)
from src.repositories.quote import QuoteRepository
from src.runtime.dependencies import RuntimeDependencies
from src.services.execution.execution_adapter import ExecutionAdapter
from src.services.execution.paper_trading import PaperTradingService
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger


def _make_runtime(tmp_path: Path, **overrides: object) -> RuntimeDependencies:
    base_kwargs: dict[str, object] = {
        "data_dir": str(tmp_path),
        "predictor_backend": "heuristic",
        "timesfm_enabled": False,
        "news_enabled": False,
        "live_quotes_enabled": False,
        "jd_proactive_auth_enabled": False,
        "jd_sim_auto_trade_enabled": False,
        "_env_file": None,
    }
    base_kwargs.update(overrides)
    return RuntimeDependencies(Settings(**base_kwargs))  # type: ignore[arg-type]


def _make_quote(
    quote_id: str,
    ts: datetime,
    *,
    bid: float = 600.0,
    ask: float = 600.4,
    source_id: str = "test_bank",
) -> QuoteRaw:
    return QuoteRaw(
        quote_id=quote_id,
        source_id=source_id,
        product_code="GOLD_ACCUMULATION",
        bid_price=bid,
        ask_price=ask,
        quote_at=ts,
        received_at=ts,
        available_at=ts,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )


def test_jd_step_daily_and_weekly_loss_circuit_breakers(tmp_path: Path) -> None:
    """京东自动下单路径应根据权益变化核算日/周盈亏并触发日/周亏损熔断。"""
    runtime = _make_runtime(
        tmp_path,
        daily_loss_trigger_pct=0.01,
        weekly_loss_trigger_pct=0.03,
        decision_quote_max_age_seconds=120.0,
    )
    try:
        t0 = datetime(2026, 3, 2, 2, 0, tzinfo=UTC)  # 北京时间 10:00
        q0 = _make_quote("jd_q0", t0, bid=600.0, ask=600.4)
        q1 = _make_quote("jd_q1", t0 + timedelta(minutes=10), bid=590.0, ask=590.4)
        q2 = _make_quote("jd_q2", t0 + timedelta(days=1), bid=570.0, ask=570.4)
        for q in (q0, q1, q2):
            runtime.quotes.save_quote(q)

        valid_auth = JDGoldAuthState(
            access_token=SecretStr("sim_token"),
            expires_at=(datetime.now(UTC) + timedelta(hours=2)).timestamp(),
        )
        runtime.jd_gold.auth.auth_state_async = AsyncMock(return_value=valid_auth)  # type: ignore[method-assign]
        runtime.jd_gold.trade.get_sim_trade_overview = AsyncMock(return_value={})  # type: ignore[method-assign]
        runtime.jd_gold.trade.execute_sim_buy = AsyncMock(return_value={"status": "OK"})  # type: ignore[method-assign]

        def _force_buy(**kwargs: object) -> Decision:
            as_of = kwargs.get("as_of")
            assert isinstance(as_of, datetime)
            return Decision(
                decision_id=f"dec_{int(as_of.timestamp())}",
                decision_at=as_of,
                action=DecisionAction.BUY,
                target_inventory_g=2.0,
                delta_g=2.0,
                horizon_primary=HoldingPeriod.W1,
                reason_codes=["TEST_BUY"],
            )

        runtime.decision.evaluate_decision = _force_buy  # type: ignore[method-assign]

        # 第一次权益 = 100000，建立基线，允许下单
        runtime.jd_gold.trade.get_or_init_sim_account = AsyncMock(  # type: ignore[method-assign]
            return_value={"availableAmount": 100000.0, "currentHoldingGram": 0.0}
        )
        r0 = asyncio.run(runtime.paper.step_jd(quote=q0, as_of=t0, auto_execute=True))
        assert "自动下单成功" in r0.message
        assert runtime.jd_gold.trade.execute_sim_buy.await_count == 1

        # 同日权益回撤至 98500（日亏 -1500 / 98500 > 1%），触发日亏损熔断并阻止买入
        runtime.jd_gold.trade.get_or_init_sim_account = AsyncMock(  # type: ignore[method-assign]
            return_value={"availableAmount": 98500.0, "currentHoldingGram": 0.0}
        )
        r1 = asyncio.run(runtime.paper.step_jd(quote=q1, as_of=q1.quote_at, auto_execute=True))
        assert "DAILY_LOSS_LIMIT_BREACHED" in r1.risk_violations
        assert r1.approved_decision is not None
        assert r1.approved_decision.action == DecisionAction.ABSTAIN
        assert runtime.jd_gold.trade.execute_sim_buy.await_count == 1
        assert runtime.state_store.load_control_state(scope="paper_jd")[0] == RiskState.NO_NEW_RISK

        # 次日权益继续跌至 96500（相对昨日基线周亏 -3500 / 96500 > 3%），升级为 REDUCE_ONLY
        runtime.jd_gold.trade.get_or_init_sim_account = AsyncMock(  # type: ignore[method-assign]
            return_value={"availableAmount": 96500.0, "currentHoldingGram": 0.0}
        )
        r2 = asyncio.run(runtime.paper.step_jd(quote=q2, as_of=q2.quote_at, auto_execute=True))
        assert "WEEKLY_LOSS_LIMIT_BREACHED" in r2.risk_violations
        assert runtime.state_store.load_control_state(scope="paper_jd")[0] == RiskState.REDUCE_ONLY
        assert runtime.jd_gold.trade.execute_sim_buy.await_count == 1
    finally:
        asyncio.run(runtime.close())


def test_quote_repository_and_paper_service_enforce_max_age(tmp_path: Path) -> None:
    """报价仓储与模拟盘决策入口应拒绝超过时效上限的断流报价。"""
    repo = QuoteRepository(storage_dir=tmp_path)
    t0 = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    repo.save_quote(_make_quote("stale_q", t0))

    assert repo.get_latest_as_of(t0 + timedelta(seconds=60), max_age_seconds=60.0) is not None
    assert repo.get_latest_as_of(t0 + timedelta(seconds=61), max_age_seconds=60.0) is None

    runtime = _make_runtime(tmp_path / "rt", decision_quote_max_age_seconds=60.0)
    try:
        stale_q = _make_quote("stale_q2", t0)
        runtime.quotes.save_quote(stale_q)

        # 行情断流 2 小时后，自动查询返回空，显式传旧报价也触发 STALE_DECISION_QUOTE 阻断
        later = t0 + timedelta(hours=2)
        skipped = runtime.paper.step_local(as_of=later)
        assert skipped.quote_id is None
        blocked = runtime.paper.step_local(quote=stale_q, as_of=later)
        assert "STALE_DECISION_QUOTE" in blocked.risk_violations
        assert blocked.order is None

        with pytest.raises(ValueError, match="时效上限"):
            runtime.paper.submit_local_order(direction=TradeDirection.BUY, grams=1.0, quote=stale_q, as_of=later)
    finally:
        asyncio.run(runtime.close())


def test_synthetic_quote_does_not_launder_stale_or_gap_reference(tmp_path: Path) -> None:
    """合成双边报价必须继承 STALE/GAP 质量状态且标记为不可成交，桥接回调应跳过非 NORMAL 参考价。"""
    now = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    stale_ref = ReferenceQuote(
        quote_id="ref_stale",
        source_id="jd_live",
        product_code="CMBC-JCJ",
        price=610.0,
        unit="CNY/g",
        quote_at=now - timedelta(minutes=10),
        received_at=now,
        available_at=now,
        payload_hash="hash_stale",
        quality_state=DataQualityState.STALE,
    )
    syn_stale = PaperTradingService.build_synthetic_quote(stale_ref)
    assert syn_stale.quality_state == DataQualityState.STALE
    assert syn_stale.is_tradable is False

    gap_ref = ReferenceQuote(
        quote_id="ref_gap",
        source_id="jd_live",
        product_code="CMBC-JCJ",
        price=610.0,
        unit="CNY/g",
        quote_at=None,
        received_at=now,
        available_at=None,
        payload_hash="hash_gap",
        quality_state=DataQualityState.GAP,
    )
    syn_gap = PaperTradingService.build_synthetic_quote(gap_ref)
    assert syn_gap.quality_state == DataQualityState.GAP
    assert syn_gap.is_tradable is False

    runtime = _make_runtime(tmp_path, synthetic_paper_quote_enabled=True)
    try:
        runtime._bridge_reference_quote(stale_ref)
        runtime._bridge_reference_quote(gap_ref)
        assert runtime.quotes.get_latest_as_of(now, exclude_synthetic=False) is None
    finally:
        asyncio.run(runtime.close())


def test_limit_price_and_partial_fill_in_rfq_and_execution_adapter() -> None:
    """RFQ 与执行适配器应严格校验限价约束并支持部分成交状态与账本同步。"""
    now = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    quote = _make_quote("q_rfq", now, bid=600.0, ask=600.5)
    rfq = RFQExecutionEngine(max_fill_grams=2.0)

    # 1. 买单限价低于实际成交价（600.5 + slippage）应被拒单
    buy_reject = rfq.simulate_execution(
        RFQRequest(
            request_id="req_buy_rej",
            direction=TradeDirection.BUY,
            grams=5.0,
            decision_time=now,
            eligible_at=now,
            is_programmatic=True,
            limit_price=600.2,
        ),
        [quote],
    )
    assert buy_reject.is_filled is False
    assert buy_reject.rejection_reason == "LIMIT_PRICE_NOT_MET"

    # 2. 卖单限价高于实际成交价应被拒单
    sell_reject = rfq.simulate_execution(
        RFQRequest(
            request_id="req_sell_rej",
            direction=TradeDirection.SELL,
            grams=2.0,
            decision_time=now,
            eligible_at=now,
            is_programmatic=True,
            limit_price=600.1,
        ),
        [quote],
    )
    assert sell_reject.is_filled is False
    assert sell_reject.rejection_reason == "LIMIT_PRICE_NOT_MET"

    # 3. 买单满足限价但委托 5g 超过容量上限 2g -> 部分成交 2g
    partial_fill = rfq.simulate_execution(
        RFQRequest(
            request_id="req_partial",
            direction=TradeDirection.BUY,
            grams=5.0,
            decision_time=now,
            eligible_at=now,
            is_programmatic=True,
            limit_price=605.0,
        ),
        [quote],
    )
    assert partial_fill.is_filled is True
    assert partial_fill.filled_grams == pytest.approx(2.0)

    ledger = ShadowLedger(initial_cash=50000.0)
    adapter = ExecutionAdapter(ledger=ledger)
    adapter.submit_order("ord_partial", TradeDirection.BUY, grams=5.0, limit_price=605.0)
    order_partial = adapter.process_fill("ord_partial", partial_fill)
    assert order_partial.state == OrderState.PARTIALLY_FILLED
    assert order_partial.filled_grams == pytest.approx(2.0)
    assert ledger.take_snapshot().gold_total_g == pytest.approx(2.0)

    # 4. 绕过 RFQ 直接送入突破限价的回报，ExecutionAdapter 应拒单且不记账
    adapter.submit_order("ord_breach", TradeDirection.BUY, grams=1.0, limit_price=600.0)
    bad_fill = RFQFillResult(
        fill_id="fill_bad",
        request_id="ord_breach",
        is_filled=True,
        filled_price=602.0,
        filled_grams=1.0,
        fee_cny=0.0,
    )
    order_breach = adapter.process_fill("ord_breach", bad_fill)
    assert order_breach.state == OrderState.REJECTED
    assert ledger.take_snapshot().gold_total_g == pytest.approx(2.0)


def test_paper_execution_delay_uses_future_quote_or_volatility_drift(tmp_path: Path) -> None:
    """模拟盘应优先使用延迟后的新报价，无后续报价时按已实现波动率计入不利漂移成本。"""
    t0 = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)

    # 场景 A：无后续报价时，延迟 > 0 会按历史波动率叠加额外不利漂移，买价严格高于零延迟
    rt_zero = _make_runtime(tmp_path / "zero", paper_execution_delay_seconds=0.0)
    rt_delay = _make_runtime(tmp_path / "delay", paper_execution_delay_seconds=5.0)
    try:
        for rt in (rt_zero, rt_delay):
            for idx, px in enumerate((596.0, 602.0, 598.0, 604.0, 600.0)):
                ts = t0 - timedelta(seconds=(4 - idx) * 10)
                rt.quotes.save_quote(_make_quote(f"hist_{idx}", ts, bid=px, ask=px + 0.4))

        _, fill_zero = rt_zero.paper.submit_local_order(direction=TradeDirection.BUY, grams=1.0, as_of=t0)
        _, fill_delay = rt_delay.paper.submit_local_order(direction=TradeDirection.BUY, grams=1.0, as_of=t0)
        assert fill_zero.is_filled
        assert fill_delay.is_filled
        assert fill_zero.filled_price is not None
        assert fill_delay.filled_price is not None
        assert fill_delay.slippage_cny > fill_zero.slippage_cny
        assert fill_delay.filled_price > fill_zero.filled_price
    finally:
        asyncio.run(rt_zero.close())
        asyncio.run(rt_delay.close())

    # 场景 B：仓储中存在延迟后的真实新报价时，直接用延迟后报价成交（而非决策当刻报价）
    rt_future = _make_runtime(tmp_path / "future", paper_execution_delay_seconds=3.0)
    try:
        rt_future.quotes.save_quote(_make_quote("q_dec", t0, bid=600.0, ask=600.4))
        rt_future.quotes.save_quote(_make_quote("q_after_delay", t0 + timedelta(seconds=4), bid=605.0, ask=605.4))

        _, fill_future = rt_future.paper.submit_local_order(direction=TradeDirection.BUY, grams=1.0, as_of=t0)
        assert fill_future.is_filled is True
        assert fill_future.filled_price is not None
        assert fill_future.filled_price >= 605.4
    finally:
        asyncio.run(rt_future.close())
