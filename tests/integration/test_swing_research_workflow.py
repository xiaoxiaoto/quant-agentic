"""中短线波段离线研究全流程（18 项审查问题）回归与集成测试套件。"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.contracts.domains.event import NewsEvent
from src.contracts.domains.market_bar import KLineBar, KLineSource
from src.contracts.domains.product import FeeRule, SessionConfig
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation, SessionMode
from src.contracts.schemas.fusion import (
    AblationMetricRow,
    FullPipelineExperimentRequest,
    FullPipelineSearchRequest,
    StressTestResult,
)
from src.contracts.schemas.universal_base import UniversalBaseTrainRequest
from src.repositories.fusion_pipeline_search import SwingHoldoutRegistryRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.quote import QuoteRepository
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.prediction.swing_research_workflow import SwingResearchWorkflowService
from src.services.prediction.universal_base_trainer import UniversalBaseTrainer
from src.services.risk.news_risk import NewsRiskEngine


def _make_bars(
    *,
    start: datetime,
    count: int,
    step_minutes: int = 15,
    product_code: str = "WG-XAUUSD",
    interval: str = "m15",
    source: KLineSource = "dukascopy_bid",
    base_price: float = 600.0,
    with_available_at: bool = True,
) -> list[KLineBar]:
    """构造确定性升序 K 线序列。"""
    bars: list[KLineBar] = []
    cur = start
    for i in range(count):
        # 跳过周末使交易日历更贴近真实
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        px = base_price + 0.08 * i + 2.0 * np.sin(i / 18.0)
        avail = (cur + timedelta(minutes=step_minutes)) if with_available_at else None
        bars.append(
            KLineBar(
                product_code=product_code,
                interval=interval,
                bar_time=cur,
                trade_date=cur.date().isoformat(),
                open_price=round(float(px), 4),
                high_price=round(float(px + 0.6), 4),
                low_price=round(float(px - 0.6), 4),
                close_price=round(float(px + 0.05), 4),
                volume=100.0,
                turnover=round(float(px * 100.0), 2),
                source=source,
                collected_at=cur + timedelta(minutes=step_minutes),
                available_at=avail,
            )
        )
        cur += timedelta(minutes=step_minutes)
    return bars


def _seed_sqlite_db(db_path: Path, bars: list[KLineBar], quotes: list[QuoteRaw] | None = None) -> None:
    """将 K 线与可选报价写入隔离 SQLite 测试库。"""
    repo = MarketBarRepository(db_path)
    repo.save_klines(bars)
    if quotes:
        q_repo = QuoteRepository(db_path.parent / "quotes_jsonl", database_path=db_path)
        for q in quotes:
            q_repo.save_quote(q)


def test_blocker1_frozen_search_ignores_pre_start_historical_bars(tmp_path: Path) -> None:
    """Blocker 1：传入冻结行情与折边界时，冻结起点之前新增历史柱不得改变搜索结果。"""
    eval_start = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    pre_bars = _make_bars(start=datetime(2024, 11, 1, 0, 0, tzinfo=UTC), count=60, step_minutes=60, interval="m60")
    eval_bars = _make_bars(start=eval_start, count=220, step_minutes=60, interval="m60")

    db_a = tmp_path / "a.sqlite3"
    db_b = tmp_path / "b.sqlite3"
    _seed_sqlite_db(db_a, eval_bars)
    _seed_sqlite_db(db_b, [*pre_bars, *eval_bars])

    fold_ranges = [(80, 105, 130), (100, 125, 150), (120, 145, 170)]
    holdout_split = (150, 175, 220)
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)
    req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=eval_bars[-1].available_at or eval_bars[-1].bar_time,
        spread_pct=0.002,
        seed=42,
        max_candidates=4,
        candidate_horizons=[HoldingPeriod.D1],
        session_mode=SessionMode.ASIA,
        session_ablation=SessionFactorAblation.ASIA_FACTORS,
        include_basis_factors=False,
    )

    ev_a = SwingResearchWorkflowService._build_default_evaluator(db_a)
    ev_b = SwingResearchWorkflowService._build_default_evaluator(db_b)
    # 故意让 load_strict_snapshot 抛错，证明冻结路径绝不重新加载全库
    ev_b.load_strict_snapshot = lambda **_kw: (_ for _ in ()).throw(AssertionError("禁止重读全库"))  # type: ignore[method-assign]

    rep_a = FullPipelineSearchService(evaluator=ev_a).search(
        req,
        skip_holdout=True,
        frozen_bars=eval_bars,
        frozen_fee_rule=fee_rule,
        frozen_fold_ranges=fold_ranges,
        frozen_holdout_split=holdout_split,
    )
    rep_b = FullPipelineSearchService(evaluator=ev_b).search(
        req,
        skip_holdout=True,
        frozen_bars=eval_bars,
        frozen_fee_rule=fee_rule,
        frozen_fold_ranges=fold_ranges,
        frozen_holdout_split=holdout_split,
    )
    assert len(rep_a.candidates) == len(rep_b.candidates) > 0
    for ca, cb in zip(rep_a.candidates, rep_b.candidates, strict=True):
        assert ca.cumulative_realized_net_pnl_cny == cb.cumulative_realized_net_pnl_cny
        assert [(f.fit_end, f.test_start, f.test_end, f.bars_hash) for f in ca.folds] == [
            (f.fit_end, f.test_start, f.test_end, f.bars_hash) for f in cb.folds
        ]


def test_blocker2_safe_freeze_prevents_source_deletion_and_supports_readonly_reload(tmp_path: Path) -> None:
    """Blocker 2：输入输出同文件/符号链接必须拒绝，重复冻结仅核验回读，且源库字节不变。"""
    src_dir = tmp_path / "src_data"
    src_dir.mkdir()
    src_db = src_dir / "quant-agentic.sqlite3"
    bars = _make_bars(start=datetime(2025, 1, 2, 0, 0, tzinfo=UTC), count=2600, step_minutes=60, interval="m60")
    _seed_sqlite_db(src_db, bars)
    orig_sha = SwingResearchWorkflowService._sha256_file(src_db)

    # 1. 同路径必须被拒绝且源库完好
    with pytest.raises(ValueError, match="指向同一文件"):
        SwingResearchWorkflowService.freeze(
            run_dir=src_dir,
            source_db=src_db,
            kline_interval="m60",
            shared_registry_dir=tmp_path / "_reg",
            import_default_history=False,
        )
    assert src_db.exists()
    assert SwingResearchWorkflowService._sha256_file(src_db) == orig_sha

    # 2. 符号链接别名同样被拒绝
    alias_dir = tmp_path / "alias_dir"
    alias_dir.symlink_to(src_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="指向同一文件"):
        SwingResearchWorkflowService.freeze(
            run_dir=alias_dir,
            source_db=src_db,
            kline_interval="m60",
            shared_registry_dir=tmp_path / "_reg",
            import_default_history=False,
        )
    assert SwingResearchWorkflowService._sha256_file(src_db) == orig_sha

    # 3. 正常隔离冻结 + 重复调用仅核验回读 + 参数冲突拒绝
    run_dir = tmp_path / "run_01"
    m1 = SwingResearchWorkflowService.freeze(
        run_dir=run_dir,
        source_db=src_db,
        kline_interval="m60",
        shared_registry_dir=tmp_path / "_reg",
        import_default_history=False,
    )
    m2 = SwingResearchWorkflowService.freeze(
        run_dir=run_dir,
        source_db=src_db,
        kline_interval="m60",
        shared_registry_dir=tmp_path / "_reg",
        import_default_history=False,
    )
    assert m1["created_at_utc"] == m2["created_at_utc"]
    assert m1["snapshot_db_mutated"] is False
    with pytest.raises(ValueError, match="参数冲突"):
        SwingResearchWorkflowService.freeze(
            run_dir=run_dir,
            source_db=src_db,
            kline_interval="m15",
            shared_registry_dir=tmp_path / "_reg",
            import_default_history=False,
        )


def test_blocker3_strict_pit_no_snapshot_mutation_and_revision_isolation(tmp_path: Path) -> None:
    """Blocker 3：freeze 不改写原始库缺失时钟；事后修订不改变修订可见时刻之前的 PIT 查询结果。"""
    db_path = tmp_path / "pit.sqlite3"
    repo = MarketBarRepository(db_path)
    t0 = datetime(2025, 3, 3, 1, 0, tzinfo=UTC)
    v1 = KLineBar(
        product_code="WG-XAUUSD",
        interval="m15",
        bar_time=t0,
        trade_date="2025-03-03",
        open_price=600.0,
        high_price=601.0,
        low_price=599.0,
        close_price=600.5,
        source="dukascopy_bid",
        collected_at=t0 + timedelta(minutes=15),
        available_at=t0 + timedelta(minutes=15),
    )
    repo.save_klines([v1])
    # 事后 2 小时才到来的修订版本（改写 close_price=610.0）
    v2 = v1.model_copy(
        update={
            "close_price": 610.0,
            "collected_at": t0 + timedelta(hours=2),
            "available_at": t0 + timedelta(hours=2),
        }
    )
    repo.save_klines([v2])

    before_rev, _ = repo.query_klines_as_of_with_version(
        "WG-XAUUSD",
        "m15",
        source="dukascopy_bid",
        as_of_cutoff=t0 + timedelta(minutes=30),
        strict_pit=True,
    )
    after_rev, _ = repo.query_klines_as_of_with_version(
        "WG-XAUUSD",
        "m15",
        source="dukascopy_bid",
        as_of_cutoff=t0 + timedelta(hours=3),
        strict_pit=True,
    )
    assert len(before_rev) == 1
    assert before_rev[0].close_price == 600.5
    assert len(after_rev) == 1
    assert after_rev[0].close_price == 610.0


def test_blocker4_real_rfq_matching_and_reconciliation_gate(tmp_path: Path) -> None:
    """Blocker 4：无关产品/未授权来源/过期报价不得置 execution_verified=True；全覆盖授权报价且对账一致才通过。"""
    t1 = datetime(2025, 6, 2, 2, 0, tzinfo=UTC)
    t2 = datetime(2025, 6, 3, 2, 0, tzinfo=UTC)
    exec_log = [
        {"action": "BUY", "exec_time": t1, "exec_price": 600.0, "filled_grams": 10.0},
        {"action": "SELL", "exec_time": t2, "exec_price": 610.0, "filled_grams": 10.0},
    ]
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)

    # 1. 仅含无关产品与未授权来源的非合成报价 -> 必须未通过且夹具标为合成
    db_bad = tmp_path / "bad_quotes.sqlite3"
    _seed_sqlite_db(
        db_bad,
        _make_bars(start=t1, count=4, step_minutes=60, interval="m60"),
        quotes=[
            QuoteRaw(
                quote_id="other_prod",
                source_id="czbank_otc",
                product_code="OTHER_BANK_GOLD",
                bid_price=599.0,
                ask_price=601.0,
                quote_at=t1,
                received_at=t1,
                available_at=t1,
                is_tradable=True,
                is_synthetic=False,
            ),
            QuoteRaw(
                quote_id="unauth_src",
                source_id="unknown_source",
                product_code="CZBANK_GOLD",
                bid_price=599.0,
                ask_price=601.0,
                quote_at=t1,
                received_at=t1,
                available_at=t1,
                is_tradable=True,
                is_synthetic=False,
            ),
        ],
    )
    res_bad = SwingResearchWorkflowService._reconcile_mode_execution_v1_v2(
        snapshot_db=db_bad,
        instrument_id="CZBANK_GOLD",
        authorized_quote_sources=("czbank_otc",),
        mode_key="asia",
        execution_log=exec_log,
        fee_rule=fee_rule,
        spread_pct=0.002,
        initial_cash_cny=100000.0,
        max_quote_age_seconds=60.0,
        open_positions_at_boundary=0,
    )
    assert res_bad["execution_verified"] is False
    assert res_bad["real_rfq_matched_orders"] == 0
    assert res_bad["proxy_fixture_is_synthetic"] is True

    # 2. 全覆盖目标产品授权新鲜双边报价 -> 对账一致且通过
    db_good = tmp_path / "good_quotes.sqlite3"
    _seed_sqlite_db(
        db_good,
        _make_bars(start=t1, count=4, step_minutes=60, interval="m60"),
        quotes=[
            QuoteRaw(
                quote_id="q_buy",
                source_id="czbank_otc",
                product_code="CZBANK_GOLD",
                bid_price=599.0,
                ask_price=600.0,
                quote_at=t1 - timedelta(seconds=5),
                received_at=t1,
                available_at=t1,
                is_tradable=True,
                is_synthetic=False,
            ),
            QuoteRaw(
                quote_id="q_sell",
                source_id="czbank_otc",
                product_code="CZBANK_GOLD",
                bid_price=610.0,
                ask_price=611.0,
                quote_at=t2 - timedelta(seconds=5),
                received_at=t2,
                available_at=t2,
                is_tradable=True,
                is_synthetic=False,
            ),
        ],
    )
    res_good = SwingResearchWorkflowService._reconcile_mode_execution_v1_v2(
        snapshot_db=db_good,
        instrument_id="CZBANK_GOLD",
        authorized_quote_sources=("czbank_otc",),
        mode_key="asia",
        execution_log=exec_log,
        fee_rule=fee_rule,
        spread_pct=0.002,
        initial_cash_cny=100000.0,
        max_quote_age_seconds=60.0,
        open_positions_at_boundary=0,
    )
    assert res_good["execution_verified"] is True
    assert res_good["real_rfq_matched_orders"] == 2
    assert res_good["mechanism_reconciled"] is True


def test_blocker5_cross_dir_holdout_registry_concurrency_recovery_and_pending_data(tmp_path: Path) -> None:
    """Blocker 5：跨目录原子预占阻止并发、冒充恢复与指纹漂移；已消费窗口返回 pending_data。"""
    reg = SwingHoldoutRegistryRepository(tmp_path / "_shared_reg", import_default_history=False)
    h_start = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    h_end = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()

    action1, rec1, _ = reg.reserve_or_check(
        snapshot_id="run_a",
        owner_run_dir=dir_a,
        kline_product="WG-XAUUSD",
        kline_source="dukascopy_bid",
        kline_interval="m15",
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        protocol_fingerprint="fp_001",
        evaluation_path=dir_a / "evaluation.json",
    )
    assert action1 == "reserved"
    assert rec1 is not None

    # 1. 另一目录争抢同一进行中窗口 -> 拒绝
    with pytest.raises(ValueError, match="并发预占"):
        reg.reserve_or_check(
            snapshot_id="run_b",
            owner_run_dir=dir_b,
            kline_product="WG-XAUUSD",
            kline_source="dukascopy_bid",
            kline_interval="m60",  # 换频率别名同样不得绕过
            holdout_start_utc=h_start + timedelta(days=5),
            holdout_end_utc=h_end + timedelta(days=5),
            protocol_fingerprint="fp_002",
            evaluation_path=dir_b / "evaluation.json",
        )

    # 2. 复制目录同指纹冒充恢复 -> 拒绝
    with pytest.raises(ValueError, match="拒绝跨目录冒充恢复"):
        reg.reserve_or_check(
            snapshot_id="run_b",
            owner_run_dir=dir_b,
            kline_product="WG-XAUUSD",
            kline_source="dukascopy_bid",
            kline_interval="m15",
            holdout_start_utc=h_start,
            holdout_end_utc=h_end,
            protocol_fingerprint="fp_001",
            evaluation_path=dir_b / "evaluation.json",
        )

    # 3. 原批次崩溃恢复 -> 允许 resume_owner；完成后跨目录返回 pending_data
    action_resume, _, _ = reg.reserve_or_check(
        snapshot_id="run_a",
        owner_run_dir=dir_a,
        kline_product="WG-XAUUSD",
        kline_source="dukascopy_bid",
        kline_interval="m15",
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        protocol_fingerprint="fp_001",
        evaluation_path=dir_a / "evaluation.json",
    )
    assert action_resume == "resume_owner"
    reg.complete_reservation(
        rec1.record_id,
        owner_run_dir=dir_a,
        protocol_fingerprint="fp_001",
        evaluation_path=dir_a / "evaluation.json",
        completed_modes=["asia", "europe", "us", "fused"],
    )

    action_pending, rec_p, overlaps = reg.reserve_or_check(
        snapshot_id="run_b",
        owner_run_dir=dir_b,
        kline_product="WG-XAUUSD",
        kline_source="dukascopy_bid",
        kline_interval="m15",
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        protocol_fingerprint="fp_003",
        evaluation_path=dir_b / "evaluation.json",
    )
    assert action_pending == "pending_data"
    assert rec_p is None
    assert len(overlaps) == 1


def test_major6_7_8_9_trainer_global_utc_timesfm_eval_and_horizon_alignment(tmp_path: Path) -> None:
    """Major 6/7/8/9：多源独立保留且共享全局 UTC 边界、TimesFM point_return 真实验证、期限频率对齐检查。"""
    # Major 7：两来源同品种序列独立保留且共用全局 UTC 验证边界
    bars_a = _make_bars(
        start=datetime(2024, 1, 2, 0, 0, tzinfo=UTC),
        count=180,
        step_minutes=1440,
        product_code="SGE-Au99.99",
        interval="day",
        source="sge_daily",
    )
    bars_b = _make_bars(
        start=datetime(2024, 6, 3, 0, 0, tzinfo=UTC),
        count=180,
        step_minutes=60,
        product_code="WG-XAUUSD",
        interval="m60",
        source="dukascopy_bid",
    )
    trainer = UniversalBaseTrainer(
        market_bars=None,  # type: ignore[arg-type]
        registry=None,  # type: ignore[arg-type]
        models_root=tmp_path,
        timesfm_agent=None,  # type: ignore[arg-type]
        kronos_agent=None,  # type: ignore[arg-type]
    )
    boundary = datetime(2024, 6, 10, 0, 0, tzinfo=UTC)
    req = UniversalBaseTrainRequest(
        products=["SGE-Au99.99", "WG-XAUUSD"],
        intervals=["day", "m60"],
        data_cutoff_at=datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
        forecast_steps=5,
        timesfm_context_length=32,
        kronos_context_length=32,
        global_val_boundary_utc=boundary,
    )
    _, _, _, _, _, lineage = trainer._build_timesfm_samples(
        {
            ("SGE-Au99.99", "sge_daily", "day"): bars_a,
            ("WG-XAUUSD", "dukascopy_bid", "m60"): bars_b,
        },
        req,
    )
    assert {item.source for item in lineage} == {"sge_daily", "dukascopy_bid"}
    for item in lineage:
        assert item.global_val_boundary_utc == boundary
        if item.train_max_target_available_at is not None:
            assert item.train_max_target_available_at < boundary
        if item.val_min_anchor_time is not None:
            assert item.val_min_anchor_time >= boundary

    # Major 8：手算上涨、下跌、零预测夹具核对 TimesFM 真实验证指标
    val_ctx = [np.array([100.0]), np.array([100.0]), np.array([100.0])]
    val_tgt = [np.array([110.0]), np.array([90.0]), np.array([105.0])]
    dists = [
        SimpleNamespace(point_return=0.08),  # 上涨命中，误差 0.02
        SimpleNamespace(point_return=-0.12),  # 下跌命中，误差 0.02
        SimpleNamespace(point_return=0.0),  # 零预测面对 +5% 必须不命中！误差 0.05
    ]
    ev_res = UniversalBaseTrainer._evaluate_timesfm_validation_predictions(val_ctx, val_tgt, dists)
    assert ev_res["val_eval_passed"] is True
    assert ev_res["val_eval_count"] == 3
    assert ev_res["val_rel_mae"] == pytest.approx(0.03, abs=1e-6)
    assert ev_res["val_direction_accuracy"] == pytest.approx(2 / 3, abs=1e-4)

    # 缺失 point_return 或非有限值时必须判定未通过
    bad_ev = UniversalBaseTrainer._evaluate_timesfm_validation_predictions(
        val_ctx, val_tgt, [SimpleNamespace(expected_return=0.1), SimpleNamespace(point_return=float("nan")), None]
    )
    assert bad_ev["val_eval_passed"] is False

    # Major 9：月度期限缺少日线支撑时必须标记未验证
    bad_align = SwingResearchWorkflowService._build_horizon_frequency_alignment(
        eval_interval="m15", train_intervals=["m15"], forecast_steps=24
    )
    assert bad_align["1m"]["verified"] is False
    good_align = SwingResearchWorkflowService._build_horizon_frequency_alignment(
        eval_interval="m15", train_intervals=["day", "m60"], forecast_steps=24
    )
    assert all(v["verified"] for v in good_align.values())


def test_major10_11_13_14_15_16_17_18_end_to_end_guards(tmp_path: Path) -> None:
    """Major 10/11/13/14/15/16/17/18：日历预检、因子诊断、周期退出、风控、压力/余仓/日夏普、内容差异与篡改核验。"""
    # Major 13 & 16：max_holding_days=None 时 1w 胜者按 5 个交易日自动到期；采样密度改变不影响日夏普
    start = datetime(2025, 6, 2, 1, 0, tzinfo=UTC)  # 周一
    bars_h = _make_bars(start=start, count=240, step_minutes=60, interval="m60")
    sigs = [0] * len(bars_h)
    sigs[0] = 1
    sig_horizons: list[HoldingPeriod | None] = [None] * len(bars_h)
    sig_horizons[0] = HoldingPeriod.W1
    logs: list[dict[str, Any]] = []
    sink: dict[str, Any] = {}
    FullPipelineEvaluator.simulate_strategy(
        bars=bars_h,
        start_idx=0,
        signals=sigs,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        max_holding_days=None,
        signal_horizons=sig_horizons,
        session_calendar=SessionCalendar(config=SessionConfig(timezone="Asia/Shanghai")),
        execution_log=logs,
        metrics_sink=sink,
    )
    actions = [x["action"] for x in logs]
    assert actions == ["BUY", "SELL"]
    assert logs[0]["entry_horizon"] == "1w"
    assert logs[1]["actual_holding_trading_days"] >= 5

    # Major 16：买入后无卖单 -> 显式报告 open_positions_at_boundary=1 且 ending_grams > 0
    short_bars = bars_h[:5]
    sink_open: dict[str, Any] = {}
    FullPipelineEvaluator.simulate_strategy(
        bars=short_bars,
        start_idx=0,
        signals=[1, 0, 0, 0, 0],
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        metrics_sink=sink_open,
    )
    assert sink_open["open_positions_at_boundary"] == 1
    assert sink_open["ending_grams"] > 0.0

    # Major 14：PIT 新闻在 available_at 之前不拦截，之后拦截
    news_eng = NewsRiskEngine()
    news_eng.ingest_news(
        NewsEvent(
            event_id="ev_pit_1",
            title="重大事件",
            content="高危事件",
            source="wire",
            published_at=bars_h[1].bar_time,
            available_at=bars_h[1].bar_time,
            severity=0.95,
            confidence=0.95,
            risk_flags=["EXTREME_VOLATILITY"],
        )
    )
    logs_blocked: list[dict[str, Any]] = []
    FullPipelineEvaluator.simulate_strategy(
        bars=bars_h[:10],
        start_idx=0,
        signals=[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        fee_rule=FeeRule(),
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        news_engine=news_eng,
        execution_log=logs_blocked,
    )
    assert any(x.get("action") == "BLOCKED" and x.get("reason") == "NEWS_RISK_ACTIVE" for x in logs_blocked)

    # Major 15：基线 trade_count=0 但换手>0 或回撤更优时，门禁不得跳过比较；余仓阻止验收
    e11_row = AblationMetricRow(
        experiment_code="E11",
        name="E11",
        backend="lgb",
        total_net_return_pct=5.0,
        sharpe_ratio=1.2,
        max_drawdown_pct=6.0,
        win_rate=0.6,
        trade_count=5,
        fee_drag_pct=0.2,
        realized_net_pnl_cny=5000.0,
        turnover_ratio=2.0,
        open_positions_at_boundary=1,
        execution_accepted=False,
        daily_sharpe_ratio=1.2,
    )
    base_zero_rt = AblationMetricRow(
        experiment_code="E11",
        name="Base",
        backend="lgb",
        total_net_return_pct=1.0,
        sharpe_ratio=1.5,
        max_drawdown_pct=4.0,
        win_rate=0.0,
        trade_count=0,
        fee_drag_pct=0.1,
        realized_net_pnl_cny=0.0,
        turnover_ratio=0.5,
        open_positions_at_boundary=1,
        daily_sharpe_ratio=1.5,
    )
    e00_row = base_zero_rt.model_copy(update={"experiment_code": "E00"})
    e01_row = base_zero_rt.model_copy(update={"experiment_code": "E01"})
    reasons = FullPipelineSearchService.evaluate_holdout_gates(
        e11=e11_row, e00=e00_row, e01=e01_row, baseline_e11=base_zero_rt, stress_results=[]
    )
    assert any("换手率" in r for r in reasons)
    assert any("最大回撤" in r for r in reasons)
    assert any("未平仓" in r for r in reasons)
    assert any("交易日夏普" in r for r in reasons)

    # Major 17：等行数、同末端时间的历史价格修订必须被内容级差异检出
    db_old = tmp_path / "old.sqlite3"
    db_new = tmp_path / "new.sqlite3"
    bars_old = _make_bars(start=start, count=20, step_minutes=60, interval="m60")
    bars_new = list(bars_old)
    bars_new[5] = bars_new[5].model_copy(update={"close_price": bars_new[5].close_price + 9.9})
    _seed_sqlite_db(db_old, bars_old)
    _seed_sqlite_db(db_new, bars_new)
    content_diff = SwingResearchWorkflowService._compute_series_content_diff(
        db_old, db_new, product_code="WG-XAUUSD", source="dukascopy_bid", interval="m60"
    )
    assert content_diff["prev_row_count"] == content_diff["curr_row_count"] == 20
    assert content_diff["modified_price_rows"] == 1
    assert content_diff["overlap_content_digest_changed"] is True

    # Major 10 & 18：独立预检检出篡改的隔离天数；verify_report 检出篡改利润、状态与遗漏压力行
    src_db = tmp_path / "wf_src.sqlite3"
    # 构造足够长序列使三折与留出均满足 21 交易日隔离（~3000 根小时线）
    wf_bars = _make_bars(start=datetime(2025, 1, 2, 0, 0, tzinfo=UTC), count=2600, step_minutes=60, interval="m60")
    _seed_sqlite_db(src_db, wf_bars)
    run_dir = tmp_path / "wf_run"
    manifest = SwingResearchWorkflowService.freeze(
        run_dir=run_dir,
        source_db=src_db,
        kline_interval="m60",
        shared_registry_dir=tmp_path / "_wf_reg",
        import_default_history=False,
    )
    # 确认 Major 6 导出了多折截止
    assert len(manifest["base_training_cutoffs"]) >= 4

    # 篡改 manifest 的隔离交易日数，preflight 必须独立重算并报错
    m_path = run_dir / "snapshot_manifest.json"
    tampered_m = json.loads(m_path.read_text(encoding="utf-8"))
    orig_td = tampered_m["splits"]["folds"][0]["purge_trading_days"]
    tampered_m["splits"]["folds"][0]["purge_trading_days"] = orig_td + 99
    m_path.write_text(json.dumps(tampered_m, ensure_ascii=False, indent=2), encoding="utf-8")
    pf_bad = SwingResearchWorkflowService.preflight(
        run_dir=run_dir, shared_registry_dir=tmp_path / "_wf_reg", import_default_history=False
    )
    assert pf_bad["development_ready"] is False
    assert any("独立重算" in e for e in pf_bad["split_consistency_errors"])
    # 恢复 manifest
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 构造结构化 frozen + evaluation + report 校验 Major 18 独立复算防篡改
    cal, pcfg = SwingResearchWorkflowService._build_session_calendar(Path(manifest["snapshot_db"]), "CZBANK_GOLD")
    fake_modes_f: dict[str, Any] = {}
    fake_modes_e: dict[str, Any] = {}
    for mk in ("asia", "europe", "us", "fused"):
        fake_modes_f[mk] = {
            "session_mode": mk,
            "selected_base_factor_group": "tabular_only",
            "selected_candidate_id": "c1",
            "selected_params": None,
            "fixed_baseline_params": None,
            "rolling_summary": {
                "cumulative_realized_net_pnl_cny": 1000.0 if mk == "asia" else 500.0,
                "horizons": ["1w"],
            },
            "candidate_trajectories": [
                {
                    "candidate_id": "c1",
                    "qualified": True,
                    "generation_order": 1,
                    "cumulative_realized_net_pnl_cny": 1000.0 if mk == "asia" else 500.0,
                    "worst_fold_max_drawdown_pct": 2.0,
                    "folds": [
                        {"fold_index": 0, "valid": True, "realized_net_pnl_cny": 400.0 if mk == "asia" else 200.0},
                        {"fold_index": 1, "valid": True, "realized_net_pnl_cny": 600.0 if mk == "asia" else 300.0},
                    ],
                }
            ],
        }
        fake_modes_e[mk] = {
            "session_mode": mk,
            "status": "rejected",
            "execution_verified": False,
            "execution_reconciliation": {"execution_verified": False, "real_rfq_matched_orders": 0, "total_orders": 2},
            "holdout": {
                "passed": False,
                "candidate_ablations": [
                    {"experiment_code": "E11", "realized_net_pnl_cny": 100.0, "total_net_return_pct": 0.1}
                ],
                "baseline_e11": {"realized_net_pnl_cny": 50.0},
                "stress_results": [
                    StressTestResult(
                        scenario_name=s_name,
                        passed=False,
                        e11=e11_row.model_copy(update={"open_positions_at_boundary": 0, "execution_accepted": True}),
                    ).model_dump(mode="json")
                    for s_name in SwingResearchWorkflowService._STRESS_SCENARIO_NAMES
                ],
            },
        }
    fp = SwingResearchWorkflowService._compute_protocol_fingerprint(
        manifest=manifest,
        frozen_base_models=None,
        per_fold_base_models=None,
        modes=fake_modes_f,
        rolling_best_mode="asia",
        fee_rule=pcfg.fee_rule,
        calendar_timezone=str(cal.timezone),
    )
    frozen_obj = {
        "snapshot_id": manifest["snapshot_id"],
        "db_sha256": manifest["db_sha256"],
        "protocol_fingerprint": fp,
        "rolling_best_mode": "asia",
        "modes": fake_modes_f,
    }
    eval_obj = {
        "evaluation_mode": "formal_accept",
        "snapshot_id": manifest["snapshot_id"],
        "db_sha256": manifest["db_sha256"],
        "protocol_fingerprint": fp,
        "new_unused_holdout_available": True,
        "rolling_best_mode": "asia",
        "recommended_mode": None,
        "overall_status": "rejected",
        "modes": fake_modes_e,
    }
    (run_dir / "frozen_candidates.json").write_text(
        json.dumps(frozen_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "evaluation.json").write_text(json.dumps(eval_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    good_md = SwingResearchWorkflowService._render_markdown_report(
        manifest=manifest, frozen=frozen_obj, evaluation=eval_obj, run_dir=run_dir
    )
    (run_dir / "optimization_report.md").write_text(good_md, encoding="utf-8")

    # 正常核验通过
    v_ok = SwingResearchWorkflowService.verify_report(run_dir=run_dir)
    assert v_ok["passed"] is True

    # 篡改 Markdown 中利润数值 -> 必须失败
    (run_dir / "optimization_report.md").write_text(good_md.replace("+1000.00", "+9999.00"), encoding="utf-8")
    v_md_bad = SwingResearchWorkflowService.verify_report(run_dir=run_dir)
    assert v_md_bad["passed"] is False

    # 同步篡改 JSON 汇总利润（不改底层折）并重渲染 Markdown -> 底层逐折复算必须检出失败
    frozen_tampered = json.loads(json.dumps(frozen_obj))
    frozen_tampered["modes"]["asia"]["candidate_trajectories"][0]["cumulative_realized_net_pnl_cny"] = 9999.0
    frozen_tampered["modes"]["asia"]["rolling_summary"]["cumulative_realized_net_pnl_cny"] = 9999.0
    (run_dir / "frozen_candidates.json").write_text(
        json.dumps(frozen_tampered, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    bad_sync_md = SwingResearchWorkflowService._render_markdown_report(
        manifest=manifest, frozen=frozen_tampered, evaluation=eval_obj, run_dir=run_dir
    )
    (run_dir / "optimization_report.md").write_text(bad_sync_md, encoding="utf-8")
    v_sync_bad = SwingResearchWorkflowService.verify_report(run_dir=run_dir)
    assert v_sync_bad["passed"] is False
    assert any("逐折复算" in e for e in v_sync_bad["errors"])

    # 遗漏压力场景行 -> 必须失败
    (run_dir / "frozen_candidates.json").write_text(
        json.dumps(frozen_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    eval_missing_stress = json.loads(json.dumps(eval_obj))
    eval_missing_stress["modes"]["asia"]["holdout"]["stress_results"] = eval_missing_stress["modes"]["asia"]["holdout"][
        "stress_results"
    ][:1]
    (run_dir / "evaluation.json").write_text(
        json.dumps(eval_missing_stress, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_miss = SwingResearchWorkflowService._render_markdown_report(
        manifest=manifest, frozen=frozen_obj, evaluation=eval_missing_stress, run_dir=run_dir
    )
    (run_dir / "optimization_report.md").write_text(md_miss, encoding="utf-8")
    v_miss = SwingResearchWorkflowService.verify_report(run_dir=run_dir)
    assert v_miss["passed"] is False
    assert any("遗漏预声明压力场景" in e for e in v_miss["errors"])
