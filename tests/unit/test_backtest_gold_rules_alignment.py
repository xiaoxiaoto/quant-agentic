"""各回测链路与积存金交易规则一致性回归测试。"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.configs.settings import Settings
from src.contracts.domains.account import AccountSnapshot
from src.contracts.domains.decision import Decision
from src.contracts.domains.event import NewsEvent
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.market_bar import XAUUSD_PRODUCT
from src.contracts.domains.product import FeeRule, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, DecisionAction, HoldingPeriod
from src.contracts.schemas.qlib import QlibBacktestRequest
from src.contracts.schemas.timesfm_multifactor import TimesFMBacktestRequest
from src.repositories.quote import QuoteRepository
from src.runtime import bootstrap as bootstrap_module
from src.runtime.bootstrap import RuntimeBootstrap
from src.runtime.dependencies import RuntimeDependencies
from src.services.decision.baseline import BaselineEngine
from src.services.decision.decision_engine import DecisionEngine
from src.services.execution.backtest_service import BacktestService
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_runner import ShadowRunner
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.feature_engine import FeatureEngine
from src.services.prediction.predictor import ModelPredictor
from src.services.qlib.backtest_engine import QlibBacktestEngine
from src.services.qlib.factor_library import QlibFactorLibrary
from src.services.risk.news_risk import NewsRiskEngine
from src.services.risk.risk_engine import RiskEngine
from src.services.timesfm.backtest_engine import TimesFMBacktestEngine
from src.services.timesfm.dataset_builder import TimesFMDatasetBuilder


def _bull_preds() -> dict[HoldingPeriod, ModelPrediction]:
    return {
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=0.02,
            net_return_lcb=0.01,
            win_probability=0.75,
        )
    }


def test_decision_blocks_closed_session_holiday_and_spread_anomaly() -> None:
    """验证休市时段（周末与节假日）及点差超阈值均强制弃权，杜绝绕过周末风控开仓。"""
    calendar = SessionCalendar(holidays=[date(2026, 3, 4)])
    engine = DecisionEngine(calendar=calendar, edge_threshold=0.001, max_spread_pct=0.01)
    snap = AccountSnapshot(cash_available=50000.0)

    # 1. 周日休市（北京时间 2026-03-08 12:00 = UTC 04:00）
    sunday_utc = datetime(2026, 3, 8, 4, 0, tzinfo=UTC)
    sunday_quote = QuoteRaw(
        quote_id="q_sun",
        source_id="src",
        bid_price=600.0,
        ask_price=600.6,
        quote_at=sunday_utc,
        received_at=sunday_utc,
        is_tradable=True,
    )
    dec_sun = engine.evaluate_decision(sunday_quote, _bull_preds(), snap, target_buy_grams=2.0)
    assert dec_sun.action == DecisionAction.ABSTAIN
    assert "MARKET_CLOSED" in dec_sun.reason_codes
    assert "OUTSIDE_TRADING_SESSION" in dec_sun.risk_flags

    # 2. 节假日休市（北京时间 2026-03-04 12:00 = UTC 04:00）
    holiday_utc = datetime(2026, 3, 4, 4, 0, tzinfo=UTC)
    holiday_quote = sunday_quote.model_copy(
        update={"quote_id": "q_hol", "quote_at": holiday_utc, "received_at": holiday_utc}
    )
    dec_hol = engine.evaluate_decision(holiday_quote, _bull_preds(), snap, target_buy_grams=2.0)
    assert dec_hol.action == DecisionAction.ABSTAIN
    assert "MARKET_CLOSED" in dec_hol.reason_codes

    # 3. 交易时段内点差超过 1% 阈值（600 vs 610，点差约 1.65%）
    tue_utc = datetime(2026, 3, 3, 4, 0, tzinfo=UTC)
    wide_quote = QuoteRaw(
        quote_id="q_wide",
        source_id="src",
        bid_price=600.0,
        ask_price=610.0,
        quote_at=tue_utc,
        received_at=tue_utc,
        is_tradable=True,
    )
    dec_wide = engine.evaluate_decision(wide_quote, _bull_preds(), snap, target_buy_grams=2.0)
    assert dec_wide.action == DecisionAction.ABSTAIN
    assert "SPREAD_ANOMALY_EXCEEDED" in dec_wide.reason_codes
    assert "SPREAD_ANOMALY" in dec_wide.risk_flags


def test_risk_engine_rejects_excessive_gram_precision() -> None:
    """验证风控前置拦截超过 4 位小数的克重，避免下游账本静默拒单。"""
    risk = RiskEngine(trade_rule=TradeRule(buy_min_grams=1.0, gram_precision=4))
    snap = AccountSnapshot(cash_available=50000.0, gold_total_g=2.0, gold_available_g=2.0)
    dec_buy = Decision(
        decision_id="d_prec",
        decision_at=datetime(2026, 3, 3, 4, 0, tzinfo=UTC),
        action=DecisionAction.BUY,
        delta_g=1.12345,
        target_inventory_g=3.12345,
        horizon_primary=HoldingPeriod.W1,
    )
    approved, _, violations = risk.check_decision(dec_buy, snap, 600.5, 600.0)
    assert approved.action == DecisionAction.ABSTAIN
    assert "GRAM_PRECISION_EXCEEDED_MAX_4" in violations


def test_shadow_runner_rfq_delay_uses_subsequent_quote() -> None:
    """验证配置执行延迟后，ShadowRunner 按延迟后首条真实报价撮合而非同 Tick 零延迟成交。"""
    base = datetime(2026, 3, 3, 4, 0, tzinfo=UTC)
    q0 = QuoteRaw(
        quote_id="q0",
        source_id="s",
        bid_price=600.0,
        ask_price=600.0,
        quote_at=base,
        received_at=base,
        is_tradable=True,
    )
    q1 = QuoteRaw(
        quote_id="q1",
        source_id="s",
        bid_price=605.0,
        ask_price=605.0,
        quote_at=base + timedelta(seconds=5),
        received_at=base + timedelta(seconds=5),
        is_tradable=True,
    )
    decision = MagicMock(spec=DecisionEngine)
    decision.evaluate_decision.side_effect = [
        Decision(
            decision_id="buy_0",
            decision_at=base,
            action=DecisionAction.BUY,
            delta_g=2.0,
            target_inventory_g=2.0,
            horizon_primary=HoldingPeriod.W1,
        ),
        Decision(
            decision_id="hold_1",
            decision_at=base + timedelta(seconds=5),
            action=DecisionAction.HOLD,
            delta_g=0.0,
            target_inventory_g=2.0,
            horizon_primary=HoldingPeriod.W1,
        ),
    ]
    rfq = RFQExecutionEngine(fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004), prog_delay_drift_rate=0.0)
    runner = ShadowRunner(
        initial_cash=100000.0,
        decision_engine=decision,
        rfq_engine=rfq,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        execution_delay_seconds=3.0,
    )
    report = runner.run_shadow_simulation([q0, q1])
    assert report.total_trades == 1
    assert report.trades[0].price == 605.0
    assert report.trades[0].timestamp == q1.received_at


def test_backtest_service_isolates_news_by_default_and_marks_proxy_cost(tmp_path: Path) -> None:
    """验证 BacktestService 未传覆写参数时默认隔离实时新闻，并显式标记合成代理成本回测。"""
    base = datetime(2026, 3, 3, 2, 0, tzinfo=UTC)
    quotes = [
        QuoteRaw(
            quote_id=f"syn_{i}",
            source_id="SYNTHETIC_CMBC-JCJ",
            product_code="GOLD_ACCUMULATION",
            bid_price=600.0 + i * 0.5,
            ask_price=600.5 + i * 0.5,
            quote_at=base + timedelta(hours=i),
            received_at=base + timedelta(hours=i),
            available_at=base + timedelta(hours=i),
            is_tradable=True,
            is_synthetic=True,
            quality_state=DataQualityState.NORMAL,
        )
        for i in range(10)
    ]
    repo = QuoteRepository(storage_dir=tmp_path)
    for item in quotes:
        repo.save_quote(item)

    class _StubModel:
        def predict(self, features: FeatureSet, horizon: HoldingPeriod) -> ModelPrediction:
            return ModelPrediction(
                horizon=horizon,
                expected_net_return=0.02,
                net_return_lcb=0.01,
                win_probability=0.75,
            )

        def get_model_info(self) -> dict[str, object]:
            return {"model_version": "stub"}

    news_engine = NewsRiskEngine()
    news_engine.ingest_news(
        NewsEvent(
            event_id="live_news_1",
            source="test",
            title="实时高危新闻",
            content="不应阻断未显式开启 apply_news_risk 的历史回测",
            published_at=quotes[0].quote_at,
            available_at=quotes[0].quote_at,
            event_type="MARKET",
            severity=0.95,
            confidence=0.95,
            risk_flags=["NEWS_RISK_TEST"],
        )
    )
    fee_rule = FeeRule()
    service = BacktestService(
        quotes=repo,
        feature_engine=FeatureEngine(),
        predictor=ModelPredictor(fee_rule=fee_rule, model=_StubModel()),
        decision_engine=DecisionEngine(fee_rule=fee_rule, news_engine=news_engine),
        risk_engine=RiskEngine(fee_rule=fee_rule),
        fee_rule=fee_rule,
        calendar=SessionCalendar(),
    )
    summary = service.run(product_code="GOLD_ACCUMULATION")
    assert summary.is_proxy_cost_backtest is True
    assert summary.synthetic_quote_count == 10
    assert summary.shadow_report.total_trades > 0


def test_qlib_backtest_gold_accumulation_profile_rules() -> None:
    """验证 Qlib 回测积存金口径：默认 0%/0.4% 费率、双边点差、1g 起购、变现净值与周末风控拦截。"""
    req = QlibBacktestRequest(
        freq="1h",
        buy_thresh=0.0,
        sell_thresh=-0.01,
        spread_pct=0.002,
        initial_cash=10000.0,
    )
    assert req.execution_profile == "gold_accumulation"
    assert req.open_cost == 0.0
    assert req.close_cost == 0.004
    assert req.trade_unit_grams == 1.0
    assert req.limit_threshold is None

    # 1. 周五收盘前 2 小时（周六 00:30 北京时间 = 周五 16:30 UTC）处于周末风控窗口，应禁开新仓
    fri_risk_utc = datetime(2026, 3, 6, 16, 30, tzinfo=UTC)
    # 2. 周二 10:00 北京时间（UTC 02:00）正常开仓；次小时正常平仓
    tue_open_utc = datetime(2026, 3, 3, 2, 0, tzinfo=UTC)
    tue_sell_utc = datetime(2026, 3, 3, 3, 0, tzinfo=UTC)
    fri_before_risk_utc = datetime(2026, 3, 6, 15, 30, tzinfo=UTC)
    oos_preds = [
        (tue_open_utc - timedelta(hours=1), 0.02, 0.7, 0.01, 0.01),
        (tue_open_utc, -0.02, 0.2, -0.03, -0.01),
        (fri_before_risk_utc, 0.03, 0.8, 0.02, 0.01),
    ]
    closes = {
        tue_open_utc - timedelta(hours=1): 600.0,
        tue_open_utc: 600.0,
        tue_sell_utc: 600.0,
        fri_before_risk_utc: 600.0,
        fri_risk_utc: 600.0,
    }
    summary, trades, _curve = QlibBacktestEngine.simulate_timing(
        oos_predictions=oos_preds,
        closes_by_dt=closes,
        request=req,
    )
    # 周末风险窗口的 BUY 被拦截，仅发生周二的 1 买 1 卖
    assert len(trades) == 2
    assert trades[0].action == "BUY"
    assert trades[0].price == round(600.0 * 1.001, 4)  # 按卖一价（ask_price）买入
    assert trades[0].fee == 0.0
    assert trades[1].action == "SELL"
    assert trades[1].price == round(600.0 * 0.999, 4)  # 按买一价（bid_price）卖出
    assert trades[1].fee > 0.0
    assert summary.total_return < 0.0  # 同价买卖扣除点差 0.2% + 卖出费 0.4% 后必为负收益


def test_qlib_backtest_minute_freq_checks_session_and_weekend_window_at_exec_dt() -> None:
    """验证分钟频积存金回测按 K 线收盘成交时刻（dt + bar_span）判定闭市与周末风控窗口。"""
    req = QlibBacktestRequest(
        freq="30min",
        buy_thresh=0.0,
        sell_thresh=-0.01,
        spread_pct=0.002,
        initial_cash=10000.0,
    )
    # 1. 周五 22:00 北京时间（UTC 14:00）开盘的 30min K 线，收盘成交为 22:30（进入 4h 周末风控窗口），应禁开新仓
    fri_2130_utc = datetime(2026, 3, 6, 13, 30, tzinfo=UTC)
    fri_2200_utc = datetime(2026, 3, 6, 14, 0, tzinfo=UTC)
    # 2. 周二 10:00 开仓，周六 02:00 北京时间（周五 18:00 UTC）开盘的 30min K 线，收盘成交为 02:30（已闭市），应拦截卖出
    tue_0930_utc = datetime(2026, 3, 3, 1, 30, tzinfo=UTC)
    tue_1000_utc = datetime(2026, 3, 3, 2, 0, tzinfo=UTC)
    sat_0130_utc = datetime(2026, 3, 6, 17, 30, tzinfo=UTC)
    sat_0200_utc = datetime(2026, 3, 6, 18, 0, tzinfo=UTC)

    # 场景 A：周五 22:00 开盘 K 线触发买入信号时，因收盘成交时刻 22:30 落入周末禁入窗口，不得成交
    _, trades_weekend, _ = QlibBacktestEngine.simulate_timing(
        oos_predictions=[(fri_2130_utc, 0.03, 0.8, 0.02, 0.01)],
        closes_by_dt={fri_2130_utc: 600.0, fri_2200_utc: 600.0},
        request=req,
    )
    assert trades_weekend == []

    # 场景 B：周二正常开仓后，周六 02:00 开盘 K 线触发卖出信号时，因收盘成交时刻 02:30 已闭市，不得成交
    _, trades_closed, _ = QlibBacktestEngine.simulate_timing(
        oos_predictions=[
            (tue_0930_utc, 0.03, 0.8, 0.02, 0.01),
            (sat_0130_utc, -0.03, 0.2, -0.02, -0.01),
        ],
        closes_by_dt={
            tue_0930_utc: 600.0,
            tue_1000_utc: 600.0,
            sat_0130_utc: 600.0,
            sat_0200_utc: 600.0,
        },
        request=req,
    )
    assert len(trades_closed) == 1
    assert trades_closed[0].action == "BUY"
    assert trades_closed[0].timestamp == tue_1000_utc + timedelta(minutes=30)


def test_baseline_dca_rolls_over_below_min_grams_and_respects_calendar() -> None:
    """验证 DCA 单期不足 1g 时自动滚存合并，且配置日历时过滤休市报价。"""
    tue = datetime(2026, 3, 3, 2, 0, tzinfo=UTC)
    sun = datetime(2026, 3, 8, 4, 0, tzinfo=UTC)
    quotes = [
        QuoteRaw(
            quote_id=f"q_{i}",
            source_id="src",
            bid_price=600.0,
            ask_price=600.5,
            quote_at=tue + timedelta(hours=i),
            received_at=tue + timedelta(hours=i),
            is_tradable=True,
        )
        for i in range(6)
    ]
    quotes.append(
        QuoteRaw(
            quote_id="q_sun",
            source_id="src",
            bid_price=900.0,
            ask_price=900.5,
            quote_at=sun,
            received_at=sun,
            is_tradable=True,
        )
    )
    # 初始资金 1201 元，分 6 步每步仅 ~200 元（< 1g），需累计满 3 步才够买 1g，最多成交 2 买 + 1 卖 = 3 笔
    engine = BaselineEngine(
        initial_cash=1201.0,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        trade_rule=TradeRule(buy_min_grams=1.0),
        calendar=SessionCalendar(),
    )
    res = engine.run_dca(quotes, step_intervals=1)
    assert res.total_trades == 3
    # 周日 900 元异常休市报价已被日历过滤，不会虚增收益
    assert res.total_return_pct < 0.0


def test_timesfm_and_qlib_1h_steps_currency_guard_and_holiday_config(tmp_path: Path) -> None:
    """验证 1h 步长对齐周交易小时、TimesFM 拒用 USD/oz 跑 CNY 交易仿真、默认开启 LCB 以及节假日注入。"""
    assert TimesFMDatasetBuilder.horizon_steps(HoldingPeriod.W1, "1h") == 114
    assert QlibFactorLibrary.horizon_steps(HoldingPeriod.W1, "1h") == 114
    assert TimesFMBacktestRequest().use_lcb_gate is True
    assert TimesFMBacktestEngine._is_cny_per_g_product(XAUUSD_PRODUCT) is False
    assert TimesFMBacktestEngine._is_cny_per_g_product("GOLD_ACCUMULATION") is True
    assert TimesFMBacktestEngine._is_cny_per_g_product("CMBC-JCJ") is True

    rt = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            trading_holidays=(date(2026, 3, 4),),
            timesfm_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
            market_bars_enabled=False,
            news_sync_enabled=False,
            jd_holdings_sync_enabled=False,
            jd_proactive_auth_enabled=False,
        )
    )
    assert rt.calendar.is_trading_time(datetime(2026, 3, 4, 4, 0, tzinfo=UTC)) is False
    assert rt.calendar.is_trading_time(datetime(2026, 3, 3, 4, 0, tzinfo=UTC)) is True

    # 配置层应在解析阶段直接校验 ISO 日期字符串并拒绝非法日期
    parsed = Settings.model_validate({"data_dir": str(tmp_path), "trading_holidays": ("2026-03-04",)})
    assert parsed.trading_holidays == (date(2026, 3, 4),)
    with pytest.raises(ValidationError):
        Settings.model_validate({"data_dir": str(tmp_path), "trading_holidays": ("not-a-date",)})
    asyncio.run(rt.close())


def test_runtime_bootstrap_prepare_native_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 RuntimeBootstrap 仅在 macOS 下设置默认单线程 OpenMP 并容错预加载 PyTorch。"""
    imported: list[str] = []

    def _fake_import(name: str) -> object:
        imported.append(name)
        return object()

    # 1. 非 macOS 平台不修改环境变量，也不尝试预加载 torch
    monkeypatch.setattr(bootstrap_module.sys, "platform", "linux")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(bootstrap_module.importlib, "import_module", _fake_import)
    RuntimeBootstrap.prepare_native_runtime()
    assert "OMP_NUM_THREADS" not in os.environ
    assert imported == []

    # 2. macOS 平台缺省写入 OMP_NUM_THREADS=1 并预加载 torch
    monkeypatch.setattr(bootstrap_module.sys, "platform", "darwin")
    RuntimeBootstrap.prepare_native_runtime()
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert imported == ["torch"]

    # 3. 已显式设置 OMP_NUM_THREADS 时不覆盖，且 torch 缺失时静默降级
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    def _raise_import_error(name: str) -> object:
        raise ImportError(f"missing {name}")

    monkeypatch.setattr(bootstrap_module.importlib, "import_module", _raise_import_error)
    RuntimeBootstrap.prepare_native_runtime()
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_backtest_rfq_delay_config_validation_and_injection(tmp_path: Path) -> None:
    """验证 backtest_rfq_delay_seconds 非法值被配置层拒绝，合法值透传至回测服务与 TimesFM 回测引擎。"""
    for invalid_value in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Settings(data_dir=str(tmp_path), backtest_rfq_delay_seconds=invalid_value)

    rt = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            backtest_rfq_delay_seconds=2.5,
            timesfm_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
            market_bars_enabled=False,
            news_sync_enabled=False,
            jd_holdings_sync_enabled=False,
            jd_proactive_auth_enabled=False,
        )
    )
    try:
        assert rt.backtest._execution_delay_seconds == pytest.approx(2.5)
        assert rt.timesfm_pipeline._backtest._execution_delay_seconds == pytest.approx(2.5)
    finally:
        asyncio.run(rt.close())
