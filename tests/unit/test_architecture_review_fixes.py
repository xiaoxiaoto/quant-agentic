"""架构评审 P1/P2 修复回归测试：K 线修订 PIT 可复现性、成交与提醒原子提交、实盘/影子评估一致性与统一训练队列。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.contracts.domains.gold_unified import GoldUnifiedTrainRequest
from src.contracts.domains.market_bar import KLineBar
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.gold_unified import GoldUnifiedRepository
from src.repositories.market_bar import MarketBarRepository
from src.services.gold_unified.pipeline_service import GoldUnifiedPipelineService


def _make_bar(
    *,
    bar_time: datetime,
    close: float,
    collected_at: datetime,
    available_at: datetime | None = None,
    product_code: str = "WG-XAUUSD",
    interval: str = "day",
    source: str = "dukascopy_bid",
) -> KLineBar:
    return KLineBar(
        product_code=product_code,
        interval=interval,
        source=source,  # type: ignore[arg-type]
        bar_time=bar_time,
        trade_date=bar_time.strftime("%Y-%m-%d"),
        open_price=close,
        high_price=close + 1.0,
        low_price=close - 1.0,
        close_price=close,
        collected_at=collected_at,
        available_at=available_at,
    )


def test_kline_revision_preserves_historical_pit_version(tmp_path: Path) -> None:
    """补录修订同一 K 线后，历史截止点必须稳定返回旧版 600，新截止点返回修订版 607。"""
    repo = MarketBarRepository(tmp_path / "kline_rev.sqlite3")
    bar_t = datetime(2026, 3, 1, 0, 0, tzinfo=UTC)
    v1_avail = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    cutoff_hist = datetime(2026, 3, 3, 0, 0, tzinfo=UTC)
    v2_avail = datetime(2026, 3, 5, 0, 0, tzinfo=UTC)
    cutoff_after = datetime(2026, 3, 6, 0, 0, tzinfo=UTC)

    # 1. 首次写入 600
    repo.save_klines([_make_bar(bar_time=bar_t, close=600.0, collected_at=v1_avail, available_at=v1_avail)])
    bars_before = repo.query_klines_as_of("WG-XAUUSD", "day", as_of_cutoff=cutoff_hist)
    assert len(bars_before) == 1
    assert bars_before[0].close_price == 600.0

    # 2. 补录修订 607，且把修订可见时间设在历史截止点之后
    repo.save_klines([_make_bar(bar_time=bar_t, close=607.0, collected_at=v2_avail, available_at=v2_avail)])

    # 历史截止点不得返回 607，也不得返回空结果，必须仍返回 600
    bars_hist_after_rev = repo.query_klines_as_of("WG-XAUUSD", "day", as_of_cutoff=cutoff_hist)
    assert len(bars_hist_after_rev) == 1
    assert bars_hist_after_rev[0].close_price == 600.0

    # 修订生效后的截止点返回 607
    bars_new = repo.query_klines_as_of("WG-XAUUSD", "day", as_of_cutoff=cutoff_after)
    assert len(bars_new) == 1
    assert bars_new[0].close_price == 607.0

    # 3. 即使补录修订沿用旧 available_at（仅 collected_at 更晚），也不得污染历史截止点
    v3_collected = datetime(2026, 3, 8, 0, 0, tzinfo=UTC)
    repo.save_klines([_make_bar(bar_time=bar_t, close=612.0, collected_at=v3_collected, available_at=v1_avail)])
    bars_hist_after_v3 = repo.query_klines_as_of("WG-XAUUSD", "day", as_of_cutoff=cutoff_hist)
    assert len(bars_hist_after_v3) == 1
    assert bars_hist_after_v3[0].close_price == 600.0
    bars_after_v3 = repo.query_klines_as_of("WG-XAUUSD", "day", as_of_cutoff=datetime(2026, 3, 9, 0, 0, tzinfo=UTC))
    assert len(bars_after_v3) == 1
    assert bars_after_v3[0].close_price == 612.0


def test_gold_unified_training_records_input_version_and_isolates_queued_revision(tmp_path: Path) -> None:
    """黄金联合训练排队期间发生 K 线修订时，按提交时间读取旧版并把输入版本写入训练快照清单。"""
    db_path = tmp_path / "gold_unified_rev.sqlite3"
    market_repo = MarketBarRepository(db_path)
    gu_repo = GoldUnifiedRepository(db_path)
    version_root = tmp_path / "versions"

    base = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    initial_bars = [
        _make_bar(
            bar_time=base + timedelta(days=i),
            close=600.0 + i * 0.5,
            collected_at=base + timedelta(days=i + 1),
            available_at=base + timedelta(days=i + 1),
        )
        for i in range(60)
    ]
    market_repo.save_klines(initial_bars)

    pipeline = GoldUnifiedPipelineService(
        gu_repo,
        version_root_dir=version_root,
        market_bars=market_repo,
    )
    req = GoldUnifiedTrainRequest(
        snapshot_id="snap_rev_test",
        horizons=[HoldingPeriod.D1],
        num_boost_round=10,
        min_cal_samples=3,
    )
    # 任务在 2025-03-05 提交（此时所有 60 根初始柱均已可见）
    submit_time = datetime(2025, 3, 5, 0, 0, tzinfo=UTC)
    job = gu_repo.create_job_if_idle(
        job_id="job_rev_001",
        job_type="gold_unified_train",
        request_json=req.model_dump_json(),
        now=submit_time,
    )
    _, expected_ver = market_repo.query_klines_as_of_with_version("WG-XAUUSD", "day", as_of_cutoff=submit_time)

    # 排队期间（2025-03-06）补录修订历史某根柱
    rev_time = datetime(2025, 3, 6, 0, 0, tzinfo=UTC)
    market_repo.save_klines(
        [
            _make_bar(
                bar_time=base + timedelta(days=10),
                close=999.0,
                collected_at=rev_time,
                available_at=rev_time,
            )
        ]
    )

    finished = pipeline.consume_one_queued_job(job_id=job.job_id)
    assert finished is not None
    assert finished.status == "succeeded"
    assert finished.artifact_dir is not None

    from src.agents.gold_unified import GoldUnifiedAgent

    agent = GoldUnifiedAgent(Path(finished.artifact_dir), verify_checksum=True)
    assert agent.manifest.input_data_version["content_sha256"] == expected_ver["content_sha256"]
    assert agent.manifest.input_data_version["max_revision_id"] == expected_ver["max_revision_id"]
    assert agent.manifest.input_data_version["bar_count"] == 60


def test_manual_fill_and_alert_update_are_atomic_across_fault_restart_and_expiry(tmp_path: Path) -> None:
    """注入提醒写入故障后重启与过期重试：不得留下孤儿成交，账本与提醒状态必须严格原子一致。"""
    from unittest.mock import MagicMock

    import pytest

    from src.contracts.domains.decision import Decision
    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import AlertCategory, AlertState, DataQualityState, DecisionAction
    from src.contracts.exceptions import StorageError
    from src.repositories.runtime_state import RuntimeStateRepository
    from src.services.execution.live_trading import LiveTradingService
    from src.services.execution.shadow_ledger import ShadowLedger
    from src.services.risk.alert_service import AlertService

    db_path = tmp_path / "atomic_fill.sqlite3"
    t0 = datetime(2026, 4, 1, 10, 0, tzinfo=UTC)
    current_clock = [t0]

    def _build_live(store: RuntimeStateRepository) -> tuple[ShadowLedger, AlertService, LiveTradingService]:
        ledger = ShadowLedger(initial_cash=100000.0, state_store=store, scope="live")
        alerts = AlertService(default_validity_minutes=5, state_store=store)
        alerts._now = lambda: current_clock[0]  # type: ignore[method-assign]
        svc = LiveTradingService(
            quotes=MagicMock(),
            ledger=ledger,
            feature_engine=MagicMock(),
            predictor=MagicMock(),
            decision_engine=MagicMock(),
            risk_engine=MagicMock(),
            alert_service=alerts,
            reconciliation_service=MagicMock(),
            execution_adapter=MagicMock(),
            jd_gold=MagicMock(),
            live_quotes=MagicMock(),
            state_store=store,
        )
        svc._now = lambda: current_clock[0]  # type: ignore[method-assign]
        return ledger, alerts, svc

    store1 = RuntimeStateRepository(db_path)
    ledger1, alerts1, live1 = _build_live(store1)
    quote = QuoteRaw(
        quote_id="q_atomic_1",
        source_id="cmbc_test",
        product_code="CMBC-JCJ",
        bid_price=599.0,
        ask_price=600.0,
        quote_at=t0,
        received_at=t0,
        available_at=t0,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )
    decision = Decision(
        decision_id="dec_atomic_1",
        decision_at=t0,
        action=DecisionAction.BUY,
        delta_g=10.0,
        target_inventory_g=10.0,
        horizon_primary=HoldingPeriod.W1,
        expires_at=t0 + timedelta(minutes=5),
    )
    alert = alerts1.create_alert(
        decision=decision,
        quote=quote,
        account=ledger1.take_snapshot(t0),
        category=AlertCategory.LIVE_EXECUTABLE,
    )
    assert alert is not None
    assert alert.state == AlertState.ALERT_SENT

    # 1. 注入提醒写入故障
    def _fail_alert_write(_session: object, _alert: object) -> None:
        raise StorageError("injected alert write failure")

    store1._upsert_alert_in_session = _fail_alert_write  # type: ignore[method-assign]

    with pytest.raises(StorageError, match="injected alert write failure"):
        live1.mark_executed(alert.alert_id, filled_grams=10.0, filled_price=600.0)

    # 内存状态也必须已回滚，未残留成交
    assert ledger1.get_order_history() == []
    assert ledger1.take_snapshot(t0).gold_total_g == 0.0
    assert alerts1.get_alert(alert.alert_id) is not None
    assert alerts1.get_alert(alert.alert_id).state == AlertState.ALERT_SENT  # type: ignore[union-attr]

    # 2. 模拟进程重启，重新从 SQLite 恢复账本与提醒
    store2 = RuntimeStateRepository(db_path)
    ledger2, alerts2, live2 = _build_live(store2)
    assert ledger2.get_order_history() == []
    assert ledger2.take_snapshot(t0).gold_total_g == 0.0
    restored_alert = alerts2.get_alert(alert.alert_id)
    assert restored_alert is not None
    assert restored_alert.state == AlertState.ALERT_SENT

    # 3. 提醒过期后用相同成交明细重试 -> 提醒变为 EXPIRED，账本仍无任何成交
    current_clock[0] = t0 + timedelta(minutes=10)
    with pytest.raises(ValueError, match="已过有效期"):
        live2.mark_executed(alert.alert_id, filled_grams=10.0, filled_price=600.0)

    assert ledger2.get_order_history() == []
    expired_alert = alerts2.get_alert(alert.alert_id)
    assert expired_alert is not None
    assert expired_alert.state == AlertState.EXPIRED

    # 4. 正常路径：有效期内登记成交，重启后账本与提醒状态均为已提交
    current_clock[0] = t0
    decision2 = Decision(
        decision_id="dec_atomic_2",
        decision_at=t0,
        action=DecisionAction.BUY,
        delta_g=5.0,
        target_inventory_g=5.0,
        horizon_primary=HoldingPeriod.W1,
        expires_at=t0 + timedelta(minutes=5),
    )
    alert2 = alerts2.create_alert(
        decision=decision2,
        quote=quote,
        account=ledger2.take_snapshot(t0),
        category=AlertCategory.LIVE_EXECUTABLE,
    )
    assert alert2 is not None
    done_alert = live2.mark_executed(alert2.alert_id, filled_grams=5.0, filled_price=600.0)
    assert done_alert.state == AlertState.USER_EXECUTED

    store3 = RuntimeStateRepository(db_path)
    ledger3, alerts3, _ = _build_live(store3)
    assert len(ledger3.get_order_history()) == 1
    assert ledger3.take_snapshot(t0).gold_total_g == 5.0
    reloaded_alert2 = alerts3.get_alert(alert2.alert_id)
    assert reloaded_alert2 is not None
    assert reloaded_alert2.state == AlertState.USER_EXECUTED


def test_live_and_shared_strategy_evaluation_agree_on_horizon_and_frozen_cash(tmp_path: Path) -> None:
    """相同模型、行情与含冻结现金账户快照下，实盘与共享评估服务必须产出一致持有期与敞口决策。"""
    from unittest.mock import MagicMock

    from src.contracts.domains.account import AccountSnapshot
    from src.contracts.domains.feature import ModelPrediction
    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import DataQualityState, DecisionAction
    from src.repositories.quote import QuoteRepository
    from src.services.decision.decision_engine import DecisionEngine
    from src.services.decision.strategy_evaluation import StrategyEvaluationService
    from src.services.execution.execution_adapter import ExecutionAdapter
    from src.services.execution.live_trading import LiveTradingService
    from src.services.execution.reconciliation import ReconciliationService
    from src.services.prediction.feature_engine import FeatureEngine
    from src.services.risk.alert_service import AlertService
    from src.services.risk.risk_engine import RiskEngine

    t0 = datetime(2026, 4, 10, 10, 0, tzinfo=UTC)
    quote_repo = QuoteRepository(tmp_path / "parity_quotes.sqlite3")
    quotes: list[QuoteRaw] = []
    for i in range(5):
        ts = t0 - timedelta(minutes=(4 - i) * 5)
        q = QuoteRaw(
            quote_id=f"q_parity_{i}",
            source_id="cmbc_test",
            product_code="CMBC-JCJ",
            bid_price=599.0 + i * 0.2,
            ask_price=600.0 + i * 0.2,
            quote_at=ts,
            received_at=ts,
            available_at=ts,
            is_tradable=True,
            quality_state=DataQualityState.NORMAL,
        )
        quotes.append(q)
        quote_repo.save_quote(q)
    latest_q = quotes[-1]

    # 构造仅训练了 D3 独立持有期的预测器
    predictor = MagicMock()
    predictor.get_model_info.return_value = {"horizons": ["3d"], "mapped_horizons": {}}

    def _predict(_feats: object, horizon: HoldingPeriod) -> ModelPrediction:
        assert horizon == HoldingPeriod.D3
        return ModelPrediction(
            horizon=horizon,
            expected_net_return=0.025,
            net_return_lcb=0.012,
            win_probability=0.72,
            uncertainty=0.005,
            feature_importance={"stub": 1.0},
        )

    predictor.predict.side_effect = _predict

    features = FeatureEngine()
    decision_engine = DecisionEngine()
    risk_engine = RiskEngine()
    strategy_eval = StrategyEvaluationService(
        feature_engine=features,
        predictor=predictor,
        decision_engine=decision_engine,
        risk_engine=risk_engine,
        portfolio_max_gold_exposure_pct=0.50,
    )

    # 构造含冻结现金的账户快照：
    # cash_available=4000, cash_frozen=6000, gold_total_g=5g (约 3000 元)
    # 买入 5g (约 3000 元)：
    # - 计入冻结现金：总权益=13000，敞口=(3000+3000)/13000=46.2% <= 50%（通过）
    # - 若漏掉冻结现金：总权益=7000，敞口=6000/7000=85.7% > 50%（被错误否决）
    snap = AccountSnapshot(
        as_of=t0,
        cash_available=4000.0,
        cash_frozen=6000.0,
        gold_total_g=5.0,
        gold_available_g=5.0,
        gold_frozen_g=0.0,
    )
    ledger_mock = MagicMock()
    ledger_mock.take_snapshot.return_value = snap
    ledger_mock.compute_period_pnl.return_value = (0.0, 0.0)

    live_quotes_mock = MagicMock()
    live_quotes_mock.latest.return_value = None
    live_svc = LiveTradingService(
        quotes=quote_repo,
        ledger=ledger_mock,
        feature_engine=features,
        predictor=predictor,
        decision_engine=decision_engine,
        risk_engine=risk_engine,
        alert_service=AlertService(default_validity_minutes=15),
        reconciliation_service=ReconciliationService(),
        execution_adapter=ExecutionAdapter(),
        jd_gold=MagicMock(),
        live_quotes=live_quotes_mock,
        portfolio_max_gold_exposure_pct=0.50,
        strategy_eval=strategy_eval,
    )

    shared_res = strategy_eval.evaluate_single_quote(
        quote=latest_q,
        history=quotes,
        account=snap,
        target_buy_grams=5.0,
        as_of=t0,
        daily_pnl=0.0,
        weekly_pnl=0.0,
    )
    live_res = live_svc.evaluate_once(product_code="CMBC-JCJ", trade_grams=5.0, as_of=t0)

    assert shared_res.approved_decision.action == DecisionAction.BUY
    assert live_res.approved_decision is not None
    assert live_res.approved_decision.action == shared_res.approved_decision.action
    assert live_res.approved_decision.horizon_primary == HoldingPeriod.D3
    assert live_res.approved_decision.horizon_primary == shared_res.approved_decision.horizon_primary
    assert live_res.approved_decision.delta_g == shared_res.approved_decision.delta_g
    assert live_res.risk_violations == shared_res.risk_violations


def test_unified_training_job_quota_tracking_and_crash_recovery(tmp_path: Path) -> None:
    """不同模型训练共享同一持久化任务表与单并发配额，并统一支持重启崩溃回收。"""
    import pytest

    from src.contracts.exceptions import ActiveTrainingJobConflictError

    db_path = tmp_path / "unified_jobs.sqlite3"
    gu_repo = GoldUnifiedRepository(db_path)
    pipeline = GoldUnifiedPipelineService(gu_repo, version_root_dir=tmp_path / "versions")

    # 1. 存在排队中的 gold_unified 任务时，LightGBM / TimesFM 均被统一单并发配额拒绝
    queued = pipeline.submit_training_job(GoldUnifiedTrainRequest(snapshot_id="snap_quota_1"))
    assert queued.status == "queued"

    with pytest.raises(ActiveTrainingJobConflictError):
        pipeline.execute_tracked_job(
            job_type="lightgbm_train",
            request_json="{}",
            action=lambda: {"ok": True},
        )
    with pytest.raises(ActiveTrainingJobConflictError):
        pipeline.execute_tracked_job(
            job_type="timesfm_train",
            request_json="{}",
            action=lambda: {"ok": True},
        )

    # 将 queued 任务置为失败终态以释放配额
    gu_repo.update_job(queued.job_id, status="failed", error="cancelled_for_test")

    # 2. LightGBM 训练通过 execute_tracked_job 成功落盘至统一任务表
    res = pipeline.execute_tracked_job(
        job_type="lightgbm_train",
        request_json='{"instrument_id":"CZBANK_GOLD"}',
        action=lambda: {"status": "trained"},
        result_serializer=lambda obj: '{"status":"trained"}',
    )
    assert res == {"status": "trained"}
    jobs = pipeline.list_jobs(limit=10)
    lgb_job = next(j for j in jobs if j.job_type == "lightgbm_train")
    assert lgb_job.status == "succeeded"
    assert lgb_job.progress == 1.0
    assert lgb_job.result_json == '{"status":"trained"}'

    # 3. 模拟 TimesFM 任务运行中进程崩溃遗留 running 记录 -> 重启回收为 failed 并释放配额
    crashed = gu_repo.create_job_if_idle(
        job_id="job_timesfm_crashed",
        job_type="timesfm_train",
        request_json="{}",
    )
    gu_repo.claim_job_for_execution(crashed.job_id, pid=999999)
    recovered = pipeline.recover_stale_jobs(current_pid=None)
    assert recovered == 1
    after_recover = gu_repo.get_job(crashed.job_id)
    assert after_recover is not None
    assert after_recover.status == "failed"

    # 配额恢复后允许新的任务执行
    res2 = pipeline.execute_tracked_job(
        job_type="timesfm_train",
        request_json="{}",
        action=lambda: "ok",
    )
    assert res2 == "ok"
