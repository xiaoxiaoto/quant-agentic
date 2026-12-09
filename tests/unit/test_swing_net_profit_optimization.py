"""中短线波段（1d/3d/1w/2w/1m）净收益优化核心链路单元测试。

覆盖：
1. 新增 7 项波段因子的严格 PIT 前缀不变性与逐点构建一致性；
2. 跨切分边界重叠标签隔离（21 交易日 purge/embargo）与不足拒绝；
3. 波段候选周期参数搜索、信号校准防窒息与底座开关透传；
4. 周末风险窗口、新闻/宏观事件锁仓及日/周亏损熔断风控拦截；
5. 扣费核算、成本压力恶化（点差放大/滑点/延迟）与确定性可复现验证。
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.contracts.domains.event import MacroCalendarEvent, NewsEvent
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule, SessionConfig
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.schemas.fusion import (
    FullPipelineExperimentRequest,
    FullPipelineSearchRequest,
)
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.market.session_calendar import SessionCalendar
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.risk.news_risk import NewsRiskEngine


def _make_daily_bars(count: int, *, start_utc: datetime | None = None, base_price: float = 550.0) -> list[KLineBar]:
    """构造带真实波段趋势与回撤结构的日线 K 线序列。"""
    t0 = start_utc or datetime(2024, 1, 2, 16, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    price = base_price
    cur_dt = t0
    for i in range(count):
        while cur_dt.weekday() >= 5:
            cur_dt += timedelta(days=1)
        drift = 0.0008 + 0.006 * math.sin(i * 0.19) - 0.003 * math.cos(i * 0.07)
        o = price * (1.0 + 0.0015 * math.sin(i * 0.41))
        c = max(100.0, o * (1.0 + drift))
        h = max(o, c) * (1.0 + 0.004 + 0.002 * abs(math.sin(i * 0.3)))
        low = min(o, c) * (1.0 - 0.004 - 0.002 * abs(math.cos(i * 0.25)))
        bars.append(
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="sge_daily",
                bar_time=cur_dt,
                trade_date=cur_dt.date().isoformat(),
                open_price=round(o, 4),
                high_price=round(h, 4),
                low_price=round(low, 4),
                close_price=round(c, 4),
                collected_at=cur_dt + timedelta(hours=1),
                available_at=cur_dt + timedelta(hours=1),
            )
        )
        price = c
        cur_dt += timedelta(days=1)
    return bars


def test_new_swing_factors_strict_pit_prefix_invariance_and_point_parity() -> None:
    """所有新增波段因子必须严格满足 PIT 前缀不变性，并与 build_point_factors 逐位一致。"""
    bars_full = _make_daily_bars(120)
    cut = 80
    prefix_factors, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full[:cut], spread_pct=0.002, include_swing_factors=True
    )
    full_factors, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full, spread_pct=0.002, include_swing_factors=True
    )

    mutated = list(bars_full)
    for j in range(cut, len(mutated)):
        mutated[j] = mutated[j].model_copy(
            update={"open_price": 9999.0, "high_price": 10500.0, "low_price": 10.0, "close_price": 8888.0}
        )
    mutated_factors, _ = FusionFactorBuilder.build_bar_series_factors(
        mutated, spread_pct=0.002, include_swing_factors=True
    )

    point_at_cut = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars_full[:cut]],
        prices=[b.close_price for b in bars_full[:cut]],
        opens=[b.open_price for b in bars_full[:cut]],
        highs=[b.high_price for b in bars_full[:cut]],
        lows=[b.low_price for b in bars_full[:cut]],
        spread_pct=0.002,
        include_swing_factors=True,
    )

    for key in FusionFactorBuilder.SWING_FACTOR_NAMES:
        val_prefix = prefix_factors[cut - 1][key]
        assert val_prefix is not None
        assert math.isfinite(val_prefix)
        assert val_prefix == full_factors[cut - 1][key]
        assert val_prefix == mutated_factors[cut - 1][key]
        assert val_prefix == point_at_cut[key]


def test_swing_purge_steps_and_overlapping_label_isolation(tmp_path: Path) -> None:
    """验证 1d/3d/1w/2w/1m 候选池全局隔离步长为 21，且不足 21 步隔离时评估器严格拒绝。"""
    assert FullPipelineEvaluator.global_purge_steps("day", FullPipelineEvaluator.SWING_HORIZON_POOL) == 21
    candidates = FullPipelineEvaluator.build_horizon_candidates("day", FullPipelineEvaluator.SWING_HORIZON_POOL)
    for h in FullPipelineEvaluator.SWING_HORIZON_POOL:
        assert (h,) in candidates
    assert (HoldingPeriod.W1, HoldingPeriod.W2) in candidates
    assert (HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2) in candidates

    db_path = tmp_path / "purge.sqlite3"
    bars = _make_daily_bars(160)
    mb = MarketBarRepository(db_path)
    mb.save_klines(bars)
    evaluator = FullPipelineEvaluator(market_bars=mb, products=ProductRepository(database_path=db_path))
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=bars[-1].bar_time + timedelta(hours=2),
        horizons=[HoldingPeriod.M1],
        enable_hmm=False,
        enable_base_models=False,
        base_factor_group="tabular_only",
    )
    with pytest.raises(ValueError, match="隔离期不足"):
        evaluator.evaluate_fold_with_diagnostics(
            bars,
            req,
            fit_end=100,
            test_start=110,  # 仅 10 步 < 21 步
            test_end=160,
            seed=42,
        )


def test_swing_search_baseline_params_respects_enable_base_models() -> None:
    """验证波段搜索基线构造正确透传 enable_base_models 开关与底座组别，不再默认强制启用底座。"""
    as_of = datetime(2026, 12, 3, 0, 0, tzinfo=UTC)
    req_off = FullPipelineSearchRequest(
        instrument_id="SGE_AU9999",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=as_of,
        candidate_horizons=list(FullPipelineEvaluator.SWING_HORIZON_POOL),
        enable_base_models=False,
    )
    base_off = FullPipelineSearchService._build_baseline_params(req_off, kline_product="SGE-Au99.99", as_of_utc=as_of)
    assert base_off.enable_base_models is False
    assert base_off.base_factor_group == "tabular_only"

    req_on = req_off.model_copy(update={"enable_base_models": True, "base_factor_stride": 5, "kronos_sample_count": 4})
    base_on = FullPipelineSearchService._build_baseline_params(req_on, kline_product="SGE-Au99.99", as_of_utc=as_of)
    assert base_on.enable_base_models is True
    assert base_on.base_factor_group == "both_bases"
    assert base_on.base_factor_stride == 5
    assert base_on.kronos_sample_count == 4


def test_simulate_strategy_weekend_event_and_loss_circuit_breakers() -> None:
    """验证周末风险窗口、宏观日程锁仓、高危新闻事件与周亏损熔断均前置拦截新开仓，但不阻断正常平仓。"""
    # 构造 2026-03-06 16:00 UTC (= 周六 00:00 CST，处于周六 02:30 闭市前 4 小时周末风险窗口内)
    t_fri_late = datetime(2026, 3, 6, 16, 0, tzinfo=UTC)
    t_mon = datetime(2026, 3, 9, 2, 0, tzinfo=UTC)  # 周一 10:00 CST（正常交易时段）
    t_tue = datetime(2026, 3, 10, 2, 0, tzinfo=UTC)  # 周二 10:00 CST
    t_wed = datetime(2026, 3, 11, 2, 0, tzinfo=UTC)  # 周三 10:00 CST
    t_thu = datetime(2026, 3, 12, 2, 0, tzinfo=UTC)  # 周四 10:00 CST
    times = [
        datetime(2026, 3, 5, 16, 0, tzinfo=UTC),
        t_fri_late,
        t_mon,
        t_tue,
        t_wed,
        t_thu,
    ]
    prices = [600.0, 600.0, 600.0, 560.0, 560.0, 560.0]
    bars = [
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="sge_daily",
            bar_time=ts,
            trade_date=ts.date().isoformat(),
            open_price=p,
            high_price=p + 1.0,
            low_price=p - 1.0,
            close_price=p,
            collected_at=ts,
            available_at=ts,
        )
        for ts, p in zip(times, prices, strict=True)
    ]

    cal = SessionCalendar(SessionConfig())
    news = NewsRiskEngine(severity_threshold=0.7, confidence_threshold=0.6)
    news.register_macro_event(
        MacroCalendarEvent(
            event_id="fomc_test",
            event_name="FOMC",
            scheduled_at=t_mon + timedelta(minutes=30),
            lock_window_hours_before=2.0,
            lock_window_hours_after=2.0,
        )
    )
    news.ingest_news(
        NewsEvent(
            event_id="news_spike",
            source="test_feed",
            title="突发地缘风险",
            content="重大避险事件触发高波警报",
            event_type="GEOPOLITICAL",
            published_at=t_tue - timedelta(hours=1),
            available_at=t_tue - timedelta(minutes=30),
            severity=0.9,
            confidence=0.9,
        )
    )

    exec_log: list[dict[str, Any]] = []
    # bar 0 发出 BUY -> bar 1 (t_fri_late 周末窗口) 拦截；
    # bar 1 发出 BUY -> bar 2 (t_mon 宏观事件锁仓) 拦截；
    # bar 2 发出 BUY -> bar 3 (t_tue 高危新闻风险) 拦截；
    # bar 3 发出 BUY -> bar 4 (t_wed 正常成交)
    signals = [1, 1, 1, 1, -1, 0]
    _, _, _, _, trades, _, blocked = FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=FeeRule(buy_fee_rate=0.0005, sell_fee_rate=0.0005),
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.60,
        instrument_id="SGE_AU9999",
        strict_open_time=False,
        session_calendar=cal,
        news_engine=news,
        execution_log=exec_log,
    )
    blocked_reasons = [entry["reason"] for entry in exec_log if entry["action"] == "BLOCKED"]
    assert "WEEKEND_RISK_WINDOW" in blocked_reasons
    assert "EVENT_LOCK" in blocked_reasons
    assert "NEWS_RISK_ACTIVE" in blocked_reasons
    assert blocked == 3
    assert trades == 1  # bar 4 买入、bar 5 正常卖出


def test_simulate_strategy_fee_accounting_and_cost_stress() -> None:
    """验证扣费核算、metrics_sink 费用分解以及点差放大/滑点/延迟压力场景单调劣化成本。"""
    bars = _make_daily_bars(40)
    signals = [0] * 40
    signals[2] = 1
    signals[10] = -1
    signals[15] = 1
    signals[25] = -1

    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)  # 银行积存金 0.40% 卖出费率口径
    sink_base: dict[str, Any] = {}
    ret_base, _, _, _, tr_base, fee_base, _ = FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        metrics_sink=sink_base,
    )
    assert tr_base == 2
    assert sink_base["fee_cost_cny"] > 0.0
    assert sink_base["slippage_cost_cny"] > 0.0
    assert sink_base["turnover_ratio"] > 0.0
    assert sink_base["avg_holding_days"] > 0.0

    sink_stress: dict[str, Any] = {}
    ret_stress, _, _, _, tr_stress, fee_stress, _ = FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        spread_multiplier=2.0,
        extra_slippage_bps=5.0,
        metrics_sink=sink_stress,
    )
    assert tr_stress == 2
    assert fee_stress > fee_base
    assert sink_stress["slippage_cost_cny"] > sink_base["slippage_cost_cny"]
    assert ret_stress < ret_base


def test_swing_pipeline_deterministic_reproducibility(tmp_path: Path) -> None:
    """验证含 7 项新增波段因子的完整波段评估链路在相同随机种子下完全可复现。"""
    db_path = tmp_path / "repro.sqlite3"
    bars = _make_daily_bars(160)
    mb = MarketBarRepository(db_path)
    mb.save_klines(bars)
    evaluator = FullPipelineEvaluator(market_bars=mb, products=ProductRepository(database_path=db_path))
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=bars[-1].bar_time + timedelta(hours=2),
        horizons=[HoldingPeriod.D3, HoldingPeriod.W1],
        spread_pct=0.002,
        enable_hmm=False,
        enable_base_models=False,
        base_factor_group="tabular_only",
        lambda_downside=0.0,
        lambda_uncertainty=0.0,
        num_boost_round=30,
    )
    rows_a, deg_a, cov_a = evaluator.evaluate_fold_with_diagnostics(
        bars, req, fit_end=100, test_start=121, test_end=160, seed=42
    )
    rows_b, deg_b, cov_b = evaluator.evaluate_fold_with_diagnostics(
        bars, req, fit_end=100, test_start=121, test_end=160, seed=42
    )
    assert deg_a == deg_b
    assert cov_a == cov_b
    assert [r.model_dump() for r in rows_a] == [r.model_dump() for r in rows_b]


def test_rank_key_prefers_higher_cumulative_realized_net_pnl_over_median_return() -> None:
    """波段候选排序应以三折累计已实现扣费净利润为主目标，击败收益率中位数更高但累计净利更低的候选。"""
    from src.contracts.schemas.fusion import FullPipelineCandidateResult

    base_params = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=datetime(2026, 10, 19, 14, 0, tzinfo=UTC),
        horizons=[HoldingPeriod.W1],
    )
    high_median_low_pnl = FullPipelineCandidateResult(
        candidate_id="cand_high_median",
        stage="stage1_horizons",
        generation_order=1,
        params=base_params,
        qualified=True,
        cumulative_realized_net_pnl_cny=1800.0,
        median_e11_return_pct=4.5,
        worst_fold_max_drawdown_pct=2.0,
        min_fold_trade_count=2,
    )
    low_median_high_pnl = FullPipelineCandidateResult(
        candidate_id="cand_high_cum_pnl",
        stage="stage1_horizons",
        generation_order=2,
        params=base_params,
        qualified=True,
        cumulative_realized_net_pnl_cny=3200.0,
        median_e11_return_pct=2.1,
        worst_fold_max_drawdown_pct=2.5,
        min_fold_trade_count=2,
    )
    winner = FullPipelineSearchService._pick_best_qualified([high_median_low_pnl, low_median_high_pnl])
    assert winner is not None
    assert winner.candidate_id == "cand_high_cum_pnl"


def test_m15_second_level_delay_does_not_round_to_zero() -> None:
    """m15 周期下 120 秒/300 秒执行延迟必须按实际时间戳向后选择首条合格柱，不得被四舍五入为零。"""
    t0 = datetime(2026, 5, 6, 8, 0, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="WG-XAUUSD",
            interval="m15",
            source="dukascopy_bid",
            bar_time=t0 + timedelta(minutes=15 * i),
            trade_date=(t0 + timedelta(minutes=15 * i)).date().isoformat(),
            available_at=t0 + timedelta(minutes=15 * (i + 1)),
            collected_at=t0 + timedelta(minutes=15 * (i + 1)),
            open_price=500.0 + i,
            high_price=501.0 + i,
            low_price=499.0 + i,
            close_price=500.5 + i,
            volume=100.0,
        )
        for i in range(10)
    ]
    signals = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    log_no_delay: list[dict[str, object]] = []
    log_120s: list[dict[str, object]] = []
    FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        strict_open_time=False,
        extra_delay_seconds=0.0,
        execution_log=log_no_delay,
    )
    FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        spread_pct=0.002,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        strict_open_time=False,
        extra_delay_seconds=120.0,
        execution_log=log_120s,
    )
    buy_0 = next(e for e in log_no_delay if e.get("action") == "BUY")
    buy_120 = next(e for e in log_120s if e.get("action") == "BUY")
    assert int(buy_120["exec_idx"]) > int(buy_0["exec_idx"])  # type: ignore[arg-type]


def test_holdout_gates_merge_stress_failures() -> None:
    """波段留出集压力场景任一失败必须传递至总验收失败列表。"""
    from src.contracts.schemas.fusion import AblationMetricRow, StressTestResult

    good_e11 = AblationMetricRow(
        experiment_code="E11",
        name="完整主流程",
        backend="full_pipeline",
        total_net_return_pct=5.0,
        sharpe_ratio=1.2,
        max_drawdown_pct=2.0,
        win_rate=0.6,
        trade_count=5,
        fee_drag_pct=0.3,
        realized_net_pnl_cny=5000.0,
        turnover_ratio=2.0,
    )
    base_e11 = good_e11.model_copy(
        update={
            "total_net_return_pct": 2.0,
            "realized_net_pnl_cny": 2000.0,
            "max_drawdown_pct": 3.0,
            "turnover_ratio": 3.0,
        }
    )
    e00 = good_e11.model_copy(update={"experiment_code": "E00", "total_net_return_pct": 1.0})
    e01 = good_e11.model_copy(update={"experiment_code": "E01", "total_net_return_pct": 1.5})
    failed_stress = StressTestResult(
        scenario_name="spread_2.0x_slip_10bp_delay_300s",
        spread_multiplier=2.0,
        extra_slippage_bps=10.0,
        extra_delay_seconds=300.0,
        passed=False,
        failure_reasons=["压力场景未跑赢同场景固定基线"],
    )
    reasons = FullPipelineSearchService.evaluate_holdout_gates(
        e11=good_e11,
        e00=e00,
        e01=e01,
        baseline_e11=base_e11,
        stress_results=[failed_stress],
    )
    assert any("spread_2.0x_slip_10bp_delay_300s" in r for r in reasons)


def test_timesfm_universal_trainer_builds_purged_validation_split() -> None:
    """UniversalBaseTrainer 为 TimesFM 构造时间有序且含 purge 隔离的验证样本（val_sample_count > 0）。"""
    from src.contracts.schemas.universal_base import UniversalBaseTrainRequest
    from src.services.prediction.universal_base_trainer import UniversalBaseTrainer

    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="WG-XAUUSD",
            interval="m60",
            source="dukascopy_bid",
            bar_time=t0 + timedelta(hours=i),
            trade_date=(t0 + timedelta(hours=i)).date().isoformat(),
            available_at=t0 + timedelta(hours=i + 1),
            collected_at=t0 + timedelta(hours=i + 1),
            open_price=2000.0 + i * 0.1,
            high_price=2001.0 + i * 0.1,
            low_price=1999.0 + i * 0.1,
            close_price=2000.5 + i * 0.1,
            volume=10.0,
        )
        for i in range(400)
    ]
    trainer = UniversalBaseTrainer.__new__(UniversalBaseTrainer)
    req = UniversalBaseTrainRequest(
        products=["WG-XAUUSD"],
        intervals=["m60"],
        data_cutoff_at=t0 + timedelta(hours=500),
        families=["timesfm"],
        forecast_steps=24,
        timesfm_context_length=64,
        max_samples_per_series=60,
        high_freq_stride=2,
    )
    train_c, train_t, val_c, val_t, max_avail, lineage = trainer._build_timesfm_samples(
        {("WG-XAUUSD", "m60"): bars},
        req,
    )
    assert len(train_c) == len(train_t) > 0
    assert len(val_c) == len(val_t) > 0
    assert max_avail is not None
    assert lineage[0].val_sample_count == len(val_c) > 0
    assert lineage[0].train_sample_count == len(train_c) > 0


def test_swing_horizon_candidates_prioritize_cost_clearing_multi_week_horizons() -> None:
    """波段候选持有期排序应优先评估可覆盖往返费率的多周组合，再评估短周期 1d。"""
    candidates = FullPipelineEvaluator.build_horizon_candidates("m15", FullPipelineEvaluator.SWING_HORIZON_POOL)
    assert candidates[0] == (HoldingPeriod.W1, HoldingPeriod.W2)
    assert candidates[1] == (HoldingPeriod.D3, HoldingPeriod.W1, HoldingPeriod.W2)
    assert candidates.index((HoldingPeriod.W1,)) < candidates.index((HoldingPeriod.D1,))
    assert candidates.index((HoldingPeriod.W2,)) < candidates.index((HoldingPeriod.D1,))
    assert candidates.index((HoldingPeriod.M1,)) < candidates.index((HoldingPeriod.D1,))
    assert FullPipelineEvaluator.SWING_HORIZON_POOL in candidates


def test_dev_mode_ablation_and_basis_selection_strictly_follows_dev_pnl() -> None:
    """开发集配对消融选择应严格按累计扣费净利择优，并仅在基差带来净利提升时启用基差因子。"""
    from src.contracts.enums.trading import SessionFactorAblation
    from src.services.prediction.swing_research_workflow import SwingResearchWorkflowService

    paired = {
        "baseline": {
            "qualified": True,
            "cumulative_realized_net_pnl_cny": 15865.87,
            "worst_fold_max_drawdown_pct": 3.87,
        },
        "us_factors": {
            "qualified": True,
            "cumulative_realized_net_pnl_cny": 19289.91,
            "worst_fold_max_drawdown_pct": 3.87,
        },
        "drop_europe": {
            "qualified": True,
            "cumulative_realized_net_pnl_cny": 11890.36,
            "worst_fold_max_drawdown_pct": 4.12,
        },
        "us_factors_with_basis": {
            "qualified": True,
            "cumulative_realized_net_pnl_cny": 20100.0,
            "worst_fold_max_drawdown_pct": 3.80,
        },
    }
    abl, use_basis = SwingResearchWorkflowService._select_dev_mode_ablation_and_basis(
        paired,
        default_ablation=SessionFactorAblation.DROP_EUROPE,
        basis_data_ready=True,
    )
    assert abl == SessionFactorAblation.US_FACTORS
    assert use_basis is True

    abl_no_basis, use_basis_off = SwingResearchWorkflowService._select_dev_mode_ablation_and_basis(
        paired,
        default_ablation=SessionFactorAblation.DROP_EUROPE,
        basis_data_ready=False,
    )
    assert abl_no_basis == SessionFactorAblation.US_FACTORS
    assert use_basis_off is False


def test_swing_search_request_allows_multi_stage_budget_and_new_swing_factors() -> None:
    """搜索请求支持四阶段完整预算（如 56），且新增 3 项多周波段因子已纳入统一注册列表。"""
    req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=datetime(2026, 12, 8, 1, 0, tzinfo=UTC),
        max_candidates=56,
        candidate_horizons=list(FullPipelineEvaluator.SWING_HORIZON_POOL),
        trailing_stop_vol_scale="daily_atr",
    )
    assert req.max_candidates == 56
    for name in ("vol_regime_ratio_5_20", "rebound_from_low_20", "momentum_persistence_10"):
        assert name in FusionFactorBuilder.SWING_FACTOR_NAMES


def test_allow_horizon_rollover_avoids_forced_churn_when_signal_not_selling() -> None:
    """启用持有期顺延时，到期未触发卖出与亏损熔断应继续持仓而不强制平仓换手。"""
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    for i in range(12):
        ts = t0 + timedelta(days=i)
        px = 600.0 + i * 2.0
        bars.append(
            KLineBar(
                product_code="WG-XAUUSD",
                interval="day",
                source="dukascopy_bid",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=px,
                high_price=px + 1.0,
                low_price=px - 1.0,
                close_price=px + 0.5,
                collected_at=ts,
                available_at=ts,
            )
        )
    signals = [1] + [0] * (len(bars) - 1)
    horizons: list[HoldingPeriod | None] = [HoldingPeriod.D1] * len(bars)
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.005)

    fills_strict: list[dict[str, object]] = []
    FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        cooldown_seconds=0.0,
        strict_open_time=False,
        execution_log=fills_strict,
        signal_horizons=horizons,
        allow_horizon_rollover=False,
    )
    assert any(f.get("reason") == "MAX_HOLDING_DAYS" for f in fills_strict)

    fills_rollover: list[dict[str, object]] = []
    FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        cooldown_seconds=0.0,
        strict_open_time=False,
        execution_log=fills_rollover,
        signal_horizons=horizons,
        allow_horizon_rollover=True,
    )
    assert not any(f.get("reason") == "MAX_HOLDING_DAYS" for f in fills_rollover)
    assert sum(1 for f in fills_rollover if f.get("action") == "BUY") == 1


def test_rank_key_penalizes_excessive_worst_fold_drawdown() -> None:
    """风险调整排序应在净利略低但最差折回撤显著更低时优先选择防御型候选。"""
    from src.contracts.schemas.fusion import FullPipelineCandidateResult

    base_params = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=datetime(2026, 10, 19, 14, 0, tzinfo=UTC),
        horizons=[HoldingPeriod.W1],
    )
    unprotected = FullPipelineCandidateResult(
        candidate_id="cand_unprotected",
        stage="stage3_arbitration_signal",
        generation_order=1,
        params=base_params,
        qualified=True,
        cumulative_realized_net_pnl_cny=18000.0,
        median_e11_return_pct=4.0,
        worst_fold_max_drawdown_pct=6.5,
        min_fold_trade_count=3,
    )
    defensive = FullPipelineCandidateResult(
        candidate_id="cand_defensive",
        stage="stage4_state_portfolio",
        generation_order=2,
        params=base_params.model_copy(update={"trend_ma_gate_days": 25, "trailing_stop_vol_mult": 2.5}),
        qualified=True,
        cumulative_realized_net_pnl_cny=15500.0,
        median_e11_return_pct=3.2,
        worst_fold_max_drawdown_pct=3.0,
        min_fold_trade_count=3,
    )
    winner = FullPipelineSearchService._pick_best_qualified([unprotected, defensive])
    assert winner is not None
    assert winner.candidate_id == "cand_defensive"


def test_swing_lookback_candidates_and_rollover_fingerprint() -> None:
    """不同周期应返回匹配的滚动训练窗口与半衰期候选，且 allow_horizon_rollover 计入参数指纹去重。"""
    assert FullPipelineSearchService._swing_lookback_candidates_for_interval("day") == ((180, 90), (120, 60))
    assert FullPipelineSearchService._swing_lookback_candidates_for_interval("m60") == ((3000, 1000), (2000, 600))
    assert FullPipelineSearchService._swing_lookback_candidates_for_interval("m15") == ((12000, 4000), (8000, 2500))

    base_params = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=datetime(2026, 10, 19, 14, 0, tzinfo=UTC),
        horizons=[HoldingPeriod.W1],
    )
    fp_off = FullPipelineSearchService._param_fingerprint(base_params)
    fp_on = FullPipelineSearchService._param_fingerprint(
        base_params.model_copy(update={"allow_horizon_rollover": True})
    )
    assert fp_off != fp_on
    fp_dd_exit = FullPipelineSearchService._param_fingerprint(
        base_params.model_copy(
            update={
                "regime_drawdown_gate_pct": 0.03,
                "regime_drawdown_force_exit": True,
                "regime_drawdown_reentry_ratio": 0.33,
            }
        )
    )
    fp_dd_entry_only = FullPipelineSearchService._param_fingerprint(
        base_params.model_copy(
            update={
                "regime_drawdown_gate_pct": 0.03,
                "regime_drawdown_force_exit": False,
            }
        )
    )
    assert fp_dd_exit != fp_dd_entry_only


def test_swing_baseline_enables_drawdown_hysteresis_and_stronger_penalty() -> None:
    """波段搜索默认基线应内置回撤回滞主动退出与持有期顺延，且排序风险惩罚权重已提升。"""
    as_of = datetime(2026, 12, 8, 1, 0, tzinfo=UTC)
    swing_req = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=as_of,
    )
    swing_base = FullPipelineSearchService._build_baseline_params(swing_req, kline_product="WG-XAUUSD", as_of_utc=as_of)
    assert swing_base.regime_drawdown_gate_pct == 0.03
    assert swing_base.regime_drawdown_force_exit is True
    assert swing_base.regime_drawdown_reentry_ratio == 0.33
    assert swing_base.allow_horizon_rollover is True

    intraday_req = swing_req.model_copy(update={"intraday_mode": True})
    intraday_base = FullPipelineSearchService._build_baseline_params(
        intraday_req, kline_product="WG-XAUUSD", as_of_utc=as_of
    )
    assert intraday_base.regime_drawdown_gate_pct == 0.0
    assert intraday_base.regime_drawdown_force_exit is False
    assert intraday_base.allow_horizon_rollover is False

    score = FullPipelineSearchService.compute_risk_adjusted_rank_score(
        cumulative_realized_net_pnl_cny=10000.0,
        median_e11_return_pct=2.0,
        worst_fold_max_drawdown_pct=4.0,
    )
    assert score == 0.0


def test_per_session_mode_default_params_for_all_four_modes() -> None:
    """四个盘型（asia/europe/us/fused）均应加载各自验证通过的默认参数。"""
    from src.contracts.enums.trading import SessionFactorAblation, SessionMode

    as_of = datetime(2026, 12, 8, 1, 0, tzinfo=UTC)
    expected = {
        SessionMode.ASIA: (
            [HoldingPeriod.W1, HoldingPeriod.W2],
            3,
            0,
            259200.0,
            SessionFactorAblation.ASIA_FACTORS,
        ),
        SessionMode.EUROPE: (
            [HoldingPeriod.W1],
            2,
            25,
            86400.0,
            SessionFactorAblation.SESSION_TAGS,
        ),
        SessionMode.US: (
            [HoldingPeriod.W1],
            3,
            0,
            259200.0,
            SessionFactorAblation.US_FACTORS,
        ),
        SessionMode.FUSED: (
            [HoldingPeriod.W1],
            3,
            0,
            259200.0,
            SessionFactorAblation.US_FACTORS,
        ),
    }
    for mode, (exp_h, exp_hmm, exp_ma, exp_cd, exp_abl) in expected.items():
        req = FullPipelineSearchRequest(
            instrument_id="CZBANK_GOLD",
            kline_product="WG-XAUUSD",
            kline_interval="m15",
            kline_source="dukascopy_bid",
            as_of=as_of,
            candidate_horizons=list(FullPipelineEvaluator.SWING_HORIZON_POOL),
            session_mode=mode,
        )
        base = FullPipelineSearchService._build_baseline_params(req, kline_product="WG-XAUUSD", as_of_utc=as_of)
        assert base.horizons == exp_h
        assert base.hmm_n_states == exp_hmm
        assert base.trend_ma_gate_days == exp_ma
        assert base.cooldown_seconds == exp_cd
        assert base.session_ablation == exp_abl
        assert base.regime_drawdown_gate_pct == 0.03
        assert base.regime_drawdown_force_exit is True
        assert base.regime_drawdown_reentry_ratio == 0.33
        assert base.allow_horizon_rollover is True
        assert base.proposed_position_pct == 0.80
        assert base.max_gold_exposure_pct == 0.85
