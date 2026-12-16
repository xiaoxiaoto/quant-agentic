"""全流程端到端融合实验（Stage A OOF+HMM -> Stage B Fusion -> E00-E11 消融）单元测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.agents.fusion import FusionModelAgent
from src.agents.hmm import HMMRegimeAgent
from src.contracts.domains.feature import FeatureSet
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.market_bar import MarketBarRepository
from src.repositories.model_registry import ModelRegistryRepository
from src.repositories.product import ProductRepository
from src.services.prediction.bar_aligned_fusion import BarAlignedFusionModel
from src.services.prediction.fusion_factors import FusionFactorBuilder
from src.services.prediction.fusion_training import FusionTrainingService
from src.services.prediction.model_registry_service import ModelRegistryService
from src.services.research.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.research.full_pipeline_experiment import FullPipelineExperimentService


def _seed_klines(repo: MarketBarRepository, product_code: str = "CMBC-JCJ", count: int = 120) -> None:
    rng = np.random.default_rng(123)
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    price = 600.0
    bars: list[KLineBar] = []
    for i in range(count):
        drift = 0.0012 if (i % 20) < 12 else -0.0008
        ret = drift + float(rng.normal(0.0, 0.004))
        open_p = price
        close_p = max(100.0, open_p * (1.0 + ret))
        high_p = max(open_p, close_p) * 1.003
        low_p = min(open_p, close_p) * 0.997
        ts = t0 + timedelta(days=i)
        bars.append(
            KLineBar(
                product_code=product_code,
                interval="day",
                source="jd_public_kline",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=round(open_p, 4),
                high_price=round(high_p, 4),
                low_price=round(low_p, 4),
                close_price=round(close_p, 4),
                volume=100.0,
                collected_at=ts,
                available_at=ts,
            )
        )
        price = close_p
    repo.save_klines(bars)


def test_full_pipeline_experiment_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "fullpipe.sqlite3"
    market_bars = MarketBarRepository(db_path)
    _seed_klines(market_bars, "CMBC-JCJ", count=120)

    products = ProductRepository(database_path=db_path)
    factor_store = FactorStoreRepository(db_path)
    registry_repo = ModelRegistryRepository(db_path)
    fusion_training = FusionTrainingService(
        factor_store=factor_store,
        registry=registry_repo,
        models_root=tmp_path / "models",
    )
    registry_service = ModelRegistryService(registry_repo)
    service = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=fusion_training,
        model_registry_repo=registry_repo,
        model_registry_service=registry_service,
    )

    report = service.run_full_pipeline(
        FullPipelineExperimentRequest(
            instrument_id="CZBANK_GOLD",
            kline_product="CMBC-JCJ",
            kline_interval="day",
            horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
            enable_hmm=True,
            enable_base_models=False,
            hmm_n_states=3,
            num_boost_round=25,
            auto_promote=False,
        )
    )

    assert report.total_bars == 120
    assert report.oof_factors_written > 0
    assert len(report.registered_model_ids) == 2  # HMM + Fusion
    assert report.degradation_check_passed is True
    assert [row.experiment_code for row in report.ablations] == ["E00", "E01", "E06", "E09", "E11"]
    assert len(registry_repo.list_experiments(instrument_id="CZBANK_GOLD")) >= 5


def test_strict_snapshot_rejects_backwards_available_at_and_short_purge(tmp_path: Path) -> None:
    """严格快照应拒绝倒退的 available_at，且单折评估在隔离期不足时显式报错。"""
    db_path = tmp_path / "strict.sqlite3"
    market_bars = MarketBarRepository(db_path)
    products = ProductRepository(database_path=db_path)
    t0 = datetime(2026, 1, 1, 7, 30, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="sge_daily",
            bar_time=t0 + timedelta(days=0),
            trade_date="2026-01-01",
            open_price=600.0,
            high_price=605.0,
            low_price=598.0,
            close_price=602.0,
            collected_at=t0 + timedelta(days=2),
            available_at=t0 + timedelta(days=2),
        ),
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="sge_daily",
            bar_time=t0 + timedelta(days=1),
            trade_date="2026-01-02",
            open_price=602.0,
            high_price=606.0,
            low_price=600.0,
            close_price=604.0,
            collected_at=t0 + timedelta(days=1),
            available_at=t0 + timedelta(days=1),
        ),
    ]
    market_bars.save_klines(bars)
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)
    with pytest.raises(ValueError, match="available_at 随 bar_time 倒退"):
        evaluator.load_strict_snapshot(
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="sge_daily",
            as_of=t0 + timedelta(days=5),
            spread_pct=0.002,
        )

    # 隔离期不足（1w 需要 5 步，仅隔 2 步）必须直接拒绝
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="sge_daily",
        as_of=t0 + timedelta(days=100),
        horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
    )
    with pytest.raises(ValueError, match="隔离期不足"):
        evaluator.evaluate_fold(bars * 40, req, fit_end=50, test_start=52, test_end=70)


def test_evaluate_fold_is_invariant_to_mutations_after_test_end(tmp_path: Path) -> None:
    """修改验证窗口之后的 K 线数据，不得改变当前折的 HMM 拟合、信号与消融指标。"""
    db_path = tmp_path / "invariant.sqlite3"
    market_bars = MarketBarRepository(db_path)
    _seed_klines(market_bars, "SGE-Au99.99", count=140)
    products = ProductRepository(database_path=db_path)
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    bars_a = market_bars.query_klines("SGE-Au99.99", "day", limit=None)
    bars_b = list(bars_a)
    # 剧烈篡改 test_end=110 之后的数据
    for idx in range(110, len(bars_b)):
        b = bars_b[idx]
        bars_b[idx] = b.model_copy(
            update={
                "open_price": b.open_price * 2.5,
                "high_price": b.high_price * 2.5,
                "low_price": b.low_price * 2.5,
                "close_price": b.close_price * 2.5,
            }
        )

    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=datetime(2027, 1, 1, tzinfo=UTC),
        horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
        enable_hmm=True,
        enable_base_models=False,
        hmm_n_states=3,
        num_boost_round=20,
    )
    rows_a = evaluator.evaluate_fold(bars_a, req, fit_end=80, test_start=85, test_end=110)
    rows_b = evaluator.evaluate_fold(bars_b, req, fit_end=80, test_start=85, test_end=110)
    assert rows_a == rows_b


@pytest.mark.parametrize("training_lookback_bars", [None, 60])
def test_research_mode_has_no_persistence_and_rejects_auto_promote(
    tmp_path: Path, training_lookback_bars: int | None
) -> None:
    """research 模式拒绝 auto_promote=true，运行后不写 OOF/注册表/实验记录，且最大回撤含初始净值。"""
    with pytest.raises(ValidationError, match="auto_promote"):
        FullPipelineExperimentRequest(
            evaluation_mode="research",
            instrument_id="SGE_AU9999",
            kline_interval="day",
            kline_source="jd_public_kline",
            as_of=datetime(2027, 1, 1, tzinfo=UTC),
            auto_promote=True,
        )

    db_path = tmp_path / "research_mode.sqlite3"
    market_bars = MarketBarRepository(db_path)
    _seed_klines(market_bars, "SGE-Au99.99", count=120)
    seed_bars = market_bars.query_klines("SGE-Au99.99", "day")
    last_bar = seed_bars[-1]
    market_bars.save_klines([last_bar.model_copy(update={"available_at": datetime(2027, 1, 2, tzinfo=UTC)})])
    products = ProductRepository(database_path=db_path)
    factor_store = FactorStoreRepository(db_path)
    registry_repo = ModelRegistryRepository(db_path)
    fusion_training = FusionTrainingService(
        factor_store=factor_store,
        registry=registry_repo,
        models_root=tmp_path / "models",
    )
    service = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=fusion_training,
        model_registry_repo=registry_repo,
        model_registry_service=ModelRegistryService(registry_repo),
    )

    report = service.run_full_pipeline(
        FullPipelineExperimentRequest(
            evaluation_mode="research",
            instrument_id="SGE_AU9999",
            kline_product="SGE-Au99.99",
            kline_interval="day",
            kline_source="jd_public_kline",
            as_of=datetime(2027, 1, 1, tzinfo=UTC),
            horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
            enable_base_models=False,
            num_boost_round=20,
            training_lookback_bars=training_lookback_bars,
            training_cutoff_at=seed_bars[72].available_at if training_lookback_bars is not None else None,
        )
    )
    assert report.evaluation_mode == "research"
    assert report.total_bars == 119
    assert report.oof_factors_written == 0
    assert report.registered_model_ids == []
    assert report.data_hash is not None
    assert report.effective_request is not None
    assert registry_repo.list_models(limit=50) == []
    assert registry_repo.list_experiments(limit=50) == []

    registered = service.run_full_pipeline(
        report.effective_request.model_copy(update={"evaluation_mode": "registered"})
    )
    assert registered.data_hash == report.data_hash
    assert registered.test_bars == report.test_bars
    assert registered.train_bars == report.train_bars
    assert registered.ablations == report.ablations
    hmm_entry, fusion_entry = [registry_repo.get(model_id) for model_id in registered.registered_model_ids]
    assert fusion_entry is not None
    assert hmm_entry is not None
    fusion = FusionModelAgent(fusion_entry.artifact_dir)
    hmm = HMMRegimeAgent.load(hmm_entry.artifact_dir)
    source = fusion.bar_feature_source
    assert source is not None
    assert source.hmm_model_id == hmm_entry.model_id
    aligned = BarAlignedFusionModel(fusion, market_bars, source, hmm)
    available_bars = seed_bars[:-1]
    rows, observations = FusionFactorBuilder.build_bar_series_factors(
        available_bars,
        spread_pct=source.spread_pct,
        include_swing_factors=not report.effective_request.intraday_mode,
    )
    rows[-1].update(
        {
            name: round(value, 6)
            for name, value in HMMRegimeAgent.to_factor_dict(hmm.filter_causal(observations)[-1], prefix="hmm").items()
        }
    )
    feature_stub = FeatureSet(
        quote_id="quote-only",
        as_of=report.effective_request.as_of or datetime(2027, 1, 1, tzinfo=UTC),
        fusion_factors={"return_1w": 0.88, "hmm_switch_prob": 0.99},
    )
    expected = fusion.predict_from_factors(rows[-1], HoldingPeriod.W1, as_of=feature_stub.as_of)
    assert aligned.predict(feature_stub, HoldingPeriod.W1) == expected
    if training_lookback_bars is not None:
        assert report.train_bars == training_lookback_bars
        assert report.test_bars == 119 - 73 - FullPipelineEvaluator.global_purge_steps("day")
        earliest_fit = seed_bars[73 - training_lookback_bars].bar_time
        for horizon in (HoldingPeriod.D1, HoldingPeriod.W1):
            samples = factor_store.load_series(instrument_id="SGE_AU9999", bar_freq="day", horizon=horizon, is_oof=True)
            assert samples
            assert all(sample.as_of >= earliest_fit for sample in samples)

    # 校验最大回撤包含初始净值（首柱买入即下跌 10%）
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    drop_bars = [
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="sge_daily",
            bar_time=t0 + timedelta(days=i),
            trade_date=f"2026-06-0{i + 1}",
            open_price=100.0,
            high_price=100.0,
            low_price=90.0 if i > 0 else 100.0,
            close_price=90.0 if i > 0 else 100.0,
            collected_at=t0 + timedelta(days=i),
            available_at=t0 + timedelta(days=i),
        )
        for i in range(3)
    ]
    _, _, mdd_pct, *_ = FullPipelineEvaluator.simulate_strategy(
        bars=drop_bars,
        start_idx=0,
        signals=[1, 0, 0],
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.0),
        spread_pct=0.0,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=1.0,
        instrument_id="SGE_AU9999",
        proposed_position_pct=1.0,
    )
    assert mdd_pct == pytest.approx(10.0, abs=1e-4)


def test_e11_holding_expiry_sells_at_first_available_open_with_fees() -> None:
    """自然日到期后使用首个可执行开盘价，记录卖出费用并清空持仓。"""
    start = datetime(2026, 6, 4, 9, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=start + timedelta(days=days),
            trade_date=(start + timedelta(days=days)).date().isoformat(),
            open_price=price,
            high_price=price,
            low_price=price,
            close_price=price,
            collected_at=start + timedelta(days=days),
            available_at=start + timedelta(days=days),
        )
        for days, price in ((0, 100), (1, 100), (4, 102), (5, 80))
    ]
    fills: list[dict] = []
    result = FullPipelineEvaluator.simulate_strategy(
        bars=bars,
        start_idx=0,
        signals=[1, 0, 0, 0],
        fee_rule=FeeRule(buy_fee_rate=0, sell_fee_rate=0.004),
        spread_pct=0.0,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.60,
        instrument_id="CZBANK_GOLD",
        max_holding_days=2,
        execution_log=fills,
    )
    assert [fill["action"] for fill in fills] == ["BUY", "SELL"]
    assert fills[-1]["exec_time"] == bars[2].bar_time
    assert fills[-1]["signal_available_at"] == fills[0]["exec_time"]
    assert fills[-1]["reason"] == "MAX_HOLDING_DAYS"
    assert result[0] == pytest.approx(0.796)
    assert result[4] == 1


def test_strict_execution_open_time_and_buy_fee_parity() -> None:
    """校验同刻发布跳过、跨柱延迟、sge_daily 开盘时间映射及非零买入费与标签口径一致。"""
    from src.services.market.cost_calculator import CostCalculator

    # 1. 同刻发布（bar1 开盘 == bar0 available_at）不得在 bar1 成交，须顺延至 bar2
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    same_ts_bars = [
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0,
            trade_date="2026-06-01",
            open_price=100.0,
            high_price=101.0,
            low_price=99.0,
            close_price=100.0,
            collected_at=t0 + timedelta(days=1),
            available_at=t0 + timedelta(days=1),  # 恰等于 bar1 的 bar_time
        ),
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0 + timedelta(days=1),
            trade_date="2026-06-02",
            open_price=105.0,
            high_price=106.0,
            low_price=104.0,
            close_price=105.0,
            collected_at=t0 + timedelta(days=1, hours=7),
            available_at=t0 + timedelta(days=1, hours=7),
        ),
        KLineBar(
            product_code="CMBC-JCJ",
            interval="day",
            source="jd_public_kline",
            bar_time=t0 + timedelta(days=2),
            trade_date="2026-06-03",
            open_price=110.0,
            high_price=111.0,
            low_price=109.0,
            close_price=110.0,
            collected_at=t0 + timedelta(days=2, hours=7),
            available_at=t0 + timedelta(days=2, hours=7),
        ),
    ]
    assert FullPipelineEvaluator.find_next_executable_bar(same_ts_bars, 0, t0 + timedelta(days=1)) == 2

    # 2. sge_daily 日线可执行开盘时刻按夜盘/周末/节假日日历映射，并拒绝无法确定开盘时间的来源
    # 2026-11-24（周二）与 2026-11-25（周三）为连续交易日 -> 周三夜盘开盘为周二 20:00 北京时间（12:00Z）
    sge_tue = KLineBar(
        product_code="SGE-Au99.99",
        interval="day",
        source="sge_daily",
        bar_time=datetime(2026, 11, 23, 16, 0, tzinfo=UTC),
        trade_date="2026-11-24",
        open_price=778.0,
        high_price=794.5,
        low_price=775.4,
        close_price=777.72,
        collected_at=datetime(2026, 11, 24, 8, 0, tzinfo=UTC),
        available_at=datetime(2026, 11, 24, 7, 30, tzinfo=UTC),
    )
    sge_wed = KLineBar(
        product_code="SGE-Au99.99",
        interval="day",
        source="sge_daily",
        bar_time=datetime(2026, 11, 24, 16, 0, tzinfo=UTC),
        trade_date="2026-11-25",
        open_price=780.0,
        high_price=784.0,
        low_price=755.0,
        close_price=757.35,
        collected_at=datetime(2026, 11, 25, 8, 0, tzinfo=UTC),
        available_at=datetime(2026, 11, 25, 7, 30, tzinfo=UTC),
    )
    # 2026-11-30（周一，前一日周日非交易日）-> 无夜盘，开盘为周一 09:00 北京时间（01:00Z）
    sge_mon = KLineBar(
        product_code="SGE-Au99.99",
        interval="day",
        source="sge_daily",
        bar_time=datetime(2026, 11, 29, 16, 0, tzinfo=UTC),
        trade_date="2026-11-30",
        open_price=760.0,
        high_price=770.0,
        low_price=755.0,
        close_price=765.0,
        collected_at=datetime(2026, 11, 30, 8, 0, tzinfo=UTC),
        available_at=datetime(2026, 11, 30, 7, 30, tzinfo=UTC),
    )
    # 2026-10-08（节假日后首日，10-07 非交易日）-> 节前停开夜盘，开盘为 10-08 09:00 北京时间（01:00Z）
    sge_post_holiday = KLineBar(
        product_code="SGE-Au99.99",
        interval="day",
        source="sge_daily",
        bar_time=datetime(2026, 10, 7, 16, 0, tzinfo=UTC),
        trade_date="2026-10-08",
        open_price=750.0,
        high_price=760.0,
        low_price=745.0,
        close_price=755.0,
        collected_at=datetime(2026, 10, 8, 8, 0, tzinfo=UTC),
        available_at=datetime(2026, 10, 8, 7, 30, tzinfo=UTC),
    )
    sge_series = [sge_post_holiday, sge_tue, sge_wed, sge_mon]
    obs_dates = FullPipelineEvaluator.observed_trade_dates(sge_series)
    assert FullPipelineEvaluator.bar_executable_open_time_utc(sge_wed, observed_trade_dates=obs_dates) == datetime(
        2026, 11, 24, 12, 0, tzinfo=UTC
    )
    assert FullPipelineEvaluator.bar_executable_open_time_utc(sge_mon, observed_trade_dates=obs_dates) == datetime(
        2026, 11, 30, 1, 0, tzinfo=UTC
    )
    assert FullPipelineEvaluator.bar_executable_open_time_utc(
        sge_post_holiday, observed_trade_dates=obs_dates
    ) == datetime(2026, 10, 8, 1, 0, tzinfo=UTC)
    # 若周二信号延迟至周二 21:00 北京时间（13:00Z，晚于周三夜盘 20:00 开盘），不得按周三开盘价成交，须顺延至周一
    assert (
        FullPipelineEvaluator.find_next_executable_bar(
            sge_series,
            1,
            datetime(2026, 11, 24, 13, 0, tzinfo=UTC),
            observed_trade_dates=obs_dates,
        )
        == 3
    )
    macro_bar = sge_wed.model_copy(update={"source": "macro_daily"})
    with pytest.raises(ValueError, match="无法确定可执行开盘时刻"):
        FullPipelineEvaluator.bar_executable_open_time_utc(macro_bar)

    # 3. 非零买入费下，同买卖价的模拟净收益与 CostCalculator.net_return 完全一致
    fee_rule = FeeRule(buy_fee_rate=0.01, sell_fee_rate=0.005)
    calc = CostCalculator(fee_rule)
    expected_ret_pct = calc.net_return(entry_ask=100.0, exit_bid=110.0) * 100.0
    parity_bars = [
        KLineBar(
            product_code="SGE-Au99.99",
            interval="day",
            source="jd_public_kline",
            bar_time=t0 + timedelta(days=i),
            trade_date=f"2026-06-0{i + 1}",
            open_price=100.0 if i <= 1 else 110.0,
            high_price=110.0,
            low_price=100.0,
            close_price=100.0 if i <= 1 else 110.0,
            collected_at=t0 + timedelta(days=i, hours=2),
            available_at=t0 + timedelta(days=i, hours=2),
        )
        for i in range(3)
    ]
    sim_ret_pct, *_ = FullPipelineEvaluator.simulate_strategy(
        bars=parity_bars,
        start_idx=0,
        signals=[1, -1, 0],
        fee_rule=fee_rule,
        spread_pct=0.0,
        use_state_machine=False,
        use_portfolio_gate=False,
        max_gold_exposure_pct=1.0,
        instrument_id="SGE_AU9999",
        proposed_position_pct=1.0,
    )
    assert sim_ret_pct == pytest.approx(expected_ret_pct, abs=1e-4)


def test_preset_replay_consistency_invalidation_and_fallback_reasons(tmp_path: Path) -> None:
    """校验 [1d] 推荐复跑与搜索共用留出边界、修订行情或费率触发验收失效，以及 defaults 透出失败原因。"""
    from src.contracts.schemas.fusion import (
        AblationMetricRow,
        FullPipelineCandidateResult,
        FullPipelineFoldMetrics,
        FullPipelineHoldoutResult,
        FullPipelineSearchReport,
        FullPipelineSnapshotEvidence,
    )
    from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
    from src.services.research.full_pipeline_search import FullPipelineSearchService

    db_path = tmp_path / "preset_replay.sqlite3"
    market_bars = MarketBarRepository(db_path)
    _seed_klines(market_bars, "SGE-Au99.99", count=140)
    products = ProductRepository(database_path=db_path)
    factor_store = FactorStoreRepository(db_path)
    registry_repo = ModelRegistryRepository(db_path)
    search_repo = FusionPipelineSearchRepository(tmp_path / "fusion_pipeline_search")
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    as_of = datetime(2027, 1, 1, tzinfo=UTC)
    snap = evaluator.load_strict_snapshot(
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=as_of,
        spread_pct=0.002,
    )
    fit_end, test_start, test_end = FullPipelineEvaluator.compute_holdout_split(
        total_bars=len(snap.bars),
        kline_interval="day",
        horizons=[HoldingPeriod.D1],
    )
    # 即使推荐仅含 [1d]，日线统一留出隔离步数仍为 5（与候选空间一致）
    assert test_start - fit_end == 5

    rec_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=as_of,
        horizons=[HoldingPeriod.D1],
        enable_base_models=False,
        num_boost_round=20,
    )
    holdout_rows, _, _ = evaluator.evaluate_fold_with_diagnostics(
        snap.bars,
        rec_req,
        fit_end=fit_end,
        test_start=test_start,
        test_end=test_end,
        seed=42,
        fee_rule=snap.fee_rule,
    )
    e11_row = next(r for r in holdout_rows if r.experiment_code == "E11")
    passing_e11 = e11_row.model_copy(
        update={"total_net_return_pct": 5.0, "realized_net_pnl_cny": 5000.0, "max_drawdown_pct": 1.0, "trade_count": 4}
    )
    passing_e00 = next(r for r in holdout_rows if r.experiment_code == "E00").model_copy(
        update={"total_net_return_pct": 2.0}
    )
    passing_e01 = next(r for r in holdout_rows if r.experiment_code == "E01").model_copy(
        update={"total_net_return_pct": 1.5}
    )
    passing_base = passing_e11.model_copy(
        update={"total_net_return_pct": 2.5, "realized_net_pnl_cny": 2500.0, "max_drawdown_pct": 1.5}
    )
    fold_bounds = FullPipelineSearchService.compute_validation_fold_ranges(
        total_bars=len(snap.bars),
        kline_interval="day",
    )
    valid_folds = [
        FullPipelineFoldMetrics(
            fold_index=idx,
            fit_end=fe,
            test_start=ts,
            test_end=te,
            e11=passing_e11.model_copy(update={"total_net_return_pct": 1.0, "max_drawdown_pct": 1.0, "trade_count": 2}),
            valid=True,
        )
        for idx, (fe, ts, te) in enumerate(fold_bounds)
    ]
    preset = FullPipelineSearchReport(
        run_id="fsearch_20261203_000001_aabbccdd",
        status="recommended",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=as_of,
        data_evidence=snap.evidence,
        baseline_params=rec_req,
        candidates=[
            FullPipelineCandidateResult(
                candidate_id="cand_01",
                stage="stage1_horizons",
                generation_order=1,
                params=rec_req,
                folds=valid_folds,
                qualified=True,
                median_e11_return_pct=1.0,
                worst_fold_max_drawdown_pct=1.0,
                min_fold_trade_count=2,
            )
        ],
        selected_candidate_id="cand_01",
        recommended_params=rec_req,
        holdout=FullPipelineHoldoutResult(
            fit_end=fit_end,
            test_start=test_start,
            test_end=test_end,
            candidate_id="cand_01",
            candidate_ablations=[passing_e00, passing_e01, passing_e11],
            baseline_e11=passing_base,
            passed=True,
        ),
        executed_at=as_of,
    )
    service = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=FusionTrainingService(
            factor_store=factor_store,
            registry=registry_repo,
            models_root=tmp_path / "models",
        ),
        model_registry_repo=registry_repo,
        model_registry_service=ModelRegistryService(registry_repo),
        evaluator=evaluator,
        preset_reports={("SGE_AU9999", "SGE-Au99.99", "day"): preset},
        search_repo=search_repo,
    )

    defaults_resp = service.get_defaults(
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
    )
    assert defaults_resp.source == "preset_report"
    assert defaults_resp.defaults.preset_run_id == preset.run_id

    # 1. 原快照复跑：留出边界、种子与指标完全一致，核对状态为 matched
    replay_ok = service.run_full_pipeline(defaults_resp.defaults)
    assert replay_ok.preset_verification_status == "matched"
    assert replay_ok.train_bars == fit_end
    assert replay_ok.test_bars == test_end - test_start
    assert replay_ok.ablations == holdout_rows

    # 1b. 修改底座因子开关或采样步长参数 -> 触发验收失效
    verify_kwargs = {
        "kline_product": snap.evidence.kline_product,
        "data_hash": snap.evidence.data_hash,
        "execution_time_policy": snap.evidence.execution_time_policy,
        "product_config_version": snap.evidence.product_config_version,
        "buy_fee_rate": snap.evidence.buy_fee_rate,
        "sell_fee_rate": snap.evidence.sell_fee_rate,
        "kline_source": snap.evidence.kline_source,
        "as_of": snap.evidence.as_of,
    }
    for field_name, updated_value, expected_msg in (
        ("enable_base_models", not defaults_resp.defaults.enable_base_models, "底座因子开关已变更"),
        ("kronos_sample_count", defaults_resp.defaults.kronos_sample_count + 1, "Kronos 采样次数已变更"),
        ("base_factor_stride", defaults_resp.defaults.base_factor_stride + 1, "底座因子推理步长已变更"),
    ):
        _, status, reasons = service._verify_preset_binding(
            request=defaults_resp.defaults.model_copy(update={field_name: updated_value}),
            **verify_kwargs,
        )
        assert status == "invalidated"
        assert any(expected_msg in reason for reason in reasons)

    # 2. 仅费率变化（不改 K 线）-> 触发验收失效
    prod_cfg = products.get_product_config("SGE_AU9999")
    assert prod_cfg is not None
    products.register_product_config(
        prod_cfg.model_copy(update={"fee_rule": prod_cfg.fee_rule.model_copy(update={"sell_fee_rate": 0.0099})})
    )
    replay_fee_changed = service.run_full_pipeline(defaults_resp.defaults)
    assert replay_fee_changed.preset_verification_status == "invalidated"
    assert any("卖出费率已变更" in reason for reason in replay_fee_changed.preset_invalidation_reasons)

    # 3. 历史柱微小修订（第 9 位小数）-> 数据哈希变更并触发验收失效
    mutated_bar = snap.bars[0].model_copy(update={"close_price": snap.bars[0].close_price + 1e-9})
    assert FullPipelineEvaluator.compute_bars_hash([mutated_bar]) != FullPipelineEvaluator.compute_bars_hash(
        [snap.bars[0]]
    )
    market_bars.save_klines([mutated_bar])
    replay_bar_changed = service.run_full_pipeline(defaults_resp.defaults)
    assert replay_bar_changed.preset_verification_status == "invalidated"
    assert any("行情快照哈希已变更" in reason for reason in replay_bar_changed.preset_invalidation_reasons)

    # 4. defaults 在无推荐配置时应透出最近一次 rejected / insufficient_data 报告原因
    rejected_report = FullPipelineSearchReport(
        run_id="fsearch_20261203_000002_rej12345",
        status="rejected",
        instrument_id="CZBANK_GOLD",
        kline_product="CMBC-JCJ",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=as_of,
        baseline_params=rec_req.model_copy(update={"instrument_id": "CZBANK_GOLD", "kline_product": "CMBC-JCJ"}),
        failure_reasons=["三折均无往返交易"],
        executed_at=as_of,
    )
    search_repo.save(rejected_report)
    cz_defaults = service.get_defaults(instrument_id="CZBANK_GOLD", kline_interval="day")
    assert cz_defaults.source == "builtin_default"
    assert cz_defaults.reason is not None
    assert "fsearch_20261203_000002_rej12345" in cz_defaults.reason
    assert "三折均无往返交易" in cz_defaults.reason

    insuff_report = rejected_report.model_copy(
        update={
            "run_id": "fsearch_20261203_000003_ins12345",
            "status": "insufficient_data",
            "instrument_id": "XAUUSD",
            "kline_product": "WG-XAUUSD",
            "failure_reasons": ["缺失 available_at"],
        }
    )
    search_repo.save(insuff_report)
    xau_defaults = service.get_defaults(instrument_id="XAUUSD", kline_interval="day")
    assert xau_defaults.source == "builtin_default"
    assert xau_defaults.reason is not None
    assert "数据不足" in xau_defaults.reason
    assert "缺失 available_at" in xau_defaults.reason
    # 5. 显式传入已拒绝报告 ID 作为 preset_run_id 必须返回 invalidated，绝不可返回 matched
    rejected_same_scope = FullPipelineSearchReport(
        run_id="fsearch_20261203_000004_sge_rej0",
        status="rejected",
        instrument_id="SGE_AU9999",
        kline_product="SGE-Au99.99",
        kline_interval="day",
        kline_source="jd_public_kline",
        as_of=as_of,
        data_evidence=snap.evidence,
        baseline_params=rec_req,
        failure_reasons=["三折滚动验证中无满足最低交易次数与有限指标要求的合格候选"],
        executed_at=as_of,
    )
    search_repo.save(rejected_same_scope)
    replay_rejected_id = service.run_full_pipeline(
        defaults_resp.defaults.model_copy(update={"preset_run_id": rejected_same_scope.run_id})
    )
    assert replay_rejected_id.preset_verification_status == "invalidated"
    assert any("未通过留出集验收" in reason for reason in replay_rejected_id.preset_invalidation_reasons)
    del AblationMetricRow, FullPipelineSnapshotEvidence


def test_registered_mode_preserves_source_compatibility_and_avoids_partial_writes(tmp_path: Path) -> None:
    """registered 模式兼容 macro_daily 等既有来源，且预检失败时不残留任何模型或因子持久化记录。"""
    db_path = tmp_path / "reg_compat.sqlite3"
    market_bars = MarketBarRepository(db_path)
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(99)
    price = 600.0
    macro_bars: list[KLineBar] = []
    for i in range(120):
        close_p = max(100.0, price * (1.0 + float(rng.normal(0.0005, 0.004))))
        ts = t0 + timedelta(days=i)
        macro_bars.append(
            KLineBar(
                product_code="MACRO-GOLD",
                interval="day",
                source="macro_daily",
                bar_time=ts,
                trade_date=ts.strftime("%Y-%m-%d"),
                open_price=round(price, 4),
                high_price=round(max(price, close_p) * 1.002, 4),
                low_price=round(min(price, close_p) * 0.998, 4),
                close_price=round(close_p, 4),
                collected_at=ts,
                available_at=ts,
            )
        )
        price = close_p
    market_bars.save_klines(macro_bars)

    products = ProductRepository(database_path=db_path)
    factor_store = FactorStoreRepository(db_path)
    registry_repo = ModelRegistryRepository(db_path)
    service = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=FusionTrainingService(
            factor_store=factor_store,
            registry=registry_repo,
            models_root=tmp_path / "models",
        ),
        model_registry_repo=registry_repo,
        model_registry_service=ModelRegistryService(registry_repo),
    )

    # 1. 预检失败（M1 持有期在 62 根短序列中无足够成熟样本）时，不得先写 HMM 模型或因子
    short_bars = MarketBarRepository(tmp_path / "short.sqlite3")
    short_bars.save_klines(macro_bars[:62])
    short_registry = ModelRegistryRepository(tmp_path / "short.sqlite3")
    short_factors = FactorStoreRepository(tmp_path / "short.sqlite3")
    short_service = FullPipelineExperimentService(
        market_bars=short_bars,
        products=ProductRepository(database_path=tmp_path / "short.sqlite3"),
        fusion_training=FusionTrainingService(
            factor_store=short_factors,
            registry=short_registry,
            models_root=tmp_path / "short_models",
        ),
        model_registry_repo=short_registry,
        model_registry_service=ModelRegistryService(short_registry),
    )
    with pytest.raises(ValueError, match="有效训练样本不足"):
        short_service.run_full_pipeline(
            FullPipelineExperimentRequest(
                evaluation_mode="registered",
                instrument_id="CZBANK_GOLD",
                kline_product="MACRO-GOLD",
                kline_interval="day",
                kline_source="macro_daily",
                horizons=[HoldingPeriod.M1],
                enable_hmm=True,
                num_boost_round=15,
            )
        )
    assert short_registry.list_models(limit=50) == []
    assert short_registry.list_experiments(limit=50) == []

    # 2. 合法长度下 registered 模式支持 macro_daily 完整跑通，不触发 research 专用开盘白名单
    report = service.run_full_pipeline(
        FullPipelineExperimentRequest(
            evaluation_mode="registered",
            instrument_id="CZBANK_GOLD",
            kline_product="MACRO-GOLD",
            kline_interval="day",
            kline_source="macro_daily",
            horizons=[HoldingPeriod.D1, HoldingPeriod.W1],
            enable_base_models=False,
            num_boost_round=20,
        )
    )
    assert report.evaluation_mode == "registered"
    assert len(report.registered_model_ids) == 2


def test_fusion_agent_label_maturity_calibration_gate(tmp_path: Path) -> None:
    """验证 FusionModelAgent 按标签成熟边界记录 calibrated_until 并严格拦截未越界推理。"""
    from src.agents.fusion import FusionModelAgent

    rng = np.random.default_rng(7)
    n = 48
    x = rng.normal(0.0, 1.0, size=(n, 3))
    y = 0.01 * x[:, 0] - 0.005 * x[:, 1] + rng.normal(0.0, 0.002, size=n)
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    sample_times = [t0 + timedelta(days=i) for i in range(n)]
    mature_times = [t0 + timedelta(days=i + 3) for i in range(n)]

    model_dir = tmp_path / "fusion_cal"
    FusionModelAgent.train_and_export(
        output_dir=model_dir,
        instrument_id="SGE_AU9999",
        feature_names=["f0", "f1", "f2"],
        samples_by_horizon={HoldingPeriod.D1: (x, y)},
        sample_timestamps_by_horizon={HoldingPeriod.D1: (sample_times, mature_times)},
        num_boost_round=10,
    )
    loaded = FusionModelAgent(model_dir, verify_checksum=True)
    assert loaded._manifest.get("calibrated_until_source") == "label_maturity"
    cal_str = loaded.get_model_info()["calibrated_until"]
    assert isinstance(cal_str, str)
    calibrated_until = datetime.fromisoformat(cal_str)
    assert calibrated_until == mature_times[-1]

    with pytest.raises(ValueError, match="推理时间必须晚于模型校准标签结束时间"):
        loaded.predict_from_factors(
            {"f0": 0.5, "f1": -0.2, "f2": 0.1},
            HoldingPeriod.D1,
            as_of=calibrated_until,
            strict_calibration_gate=True,
        )

    ok_pred = loaded.predict_from_factors(
        {"f0": 0.5, "f1": -0.2, "f2": 0.1},
        HoldingPeriod.D1,
        as_of=calibrated_until + timedelta(seconds=1),
        strict_calibration_gate=True,
    )
    assert np.isfinite(ok_pred.expected_net_return)


def test_fusion_calibration_corrects_bias_from_recent_mature_samples(tmp_path: Path) -> None:
    n = 96
    x = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    y = np.zeros(n)
    y[-16:] = -0.02
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sample_times = [start + timedelta(days=i) for i in range(n)]
    mature_times = [stamp + timedelta(days=2) for stamp in sample_times]
    FusionModelAgent.train_and_export(
        output_dir=tmp_path,
        instrument_id="CZBANK_GOLD",
        feature_names=["return_1w"],
        samples_by_horizon={HoldingPeriod.W1: (x, y)},
        sample_timestamps_by_horizon={HoldingPeriod.W1: (sample_times, mature_times)},
        calibration_recent_samples=16,
        training_half_life_samples=32,
        num_boost_round=10,
    )
    loaded = FusionModelAgent(tmp_path)
    with pytest.raises(ValueError, match="推理时间必须晚于模型校准标签结束时间"):
        loaded.predict_from_factors({"return_1w": 0.0}, HoldingPeriod.W1, as_of=mature_times[-1])
    pred = loaded.predict_from_factors(
        {"return_1w": 0.0}, HoldingPeriod.W1, as_of=mature_times[-1] + timedelta(seconds=1)
    )
    assert pred.expected_net_return == pytest.approx(-0.02)
    assert pred.net_return_lcb == pytest.approx(-0.02)


def test_intraday_experiment_request_guards_and_research_replay() -> None:
    """日内研究请求必须拒绝 registered 模式、日线周期与跨日持有期。"""
    as_of = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="仅支持 evaluation_mode='research'"):
        FullPipelineExperimentRequest(
            evaluation_mode="registered",
            kline_interval="m15",
            kline_source="jd_sim_kline",
            as_of=as_of,
            horizons=[HoldingPeriod.H1],
            intraday_mode=True,
            enable_base_models=False,
        )
    with pytest.raises(ValueError, match="仅允许 H1/H4"):
        FullPipelineExperimentRequest(
            evaluation_mode="research",
            kline_interval="m15",
            kline_source="jd_sim_kline",
            as_of=as_of,
            horizons=[HoldingPeriod.D1],
            intraday_mode=True,
            enable_base_models=False,
        )
    valid_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of,
        horizons=[HoldingPeriod.H1, HoldingPeriod.H4],
        intraday_mode=True,
        enable_base_models=False,
    )
    assert valid_req.intraday_mode is True
    assert valid_req.execution_mode == "proxy_v0"


def test_intraday_frozen_replay_binds_original_report_and_rejects_mismatches(tmp_path: Path) -> None:
    """日内复盘应绑定原报告的折/留出索引、行情哈希与 V1 报价哈希，证据不齐或哈希不符时报错。"""
    from zoneinfo import ZoneInfo

    from src.contracts.domains.quote import QuoteRaw
    from src.contracts.enums.trading import DataQualityState
    from src.contracts.schemas.fusion import (
        FullPipelineHoldoutResult,
        FullPipelineSearchReport,
        IntradayExecutionEvidence,
    )
    from src.repositories.fusion_pipeline_search import FusionPipelineSearchRepository
    from src.repositories.quote import QuoteRepository
    from src.services.execution.intraday_replay import IntradayReplayEngine

    db_path = tmp_path / "frozen_replay.sqlite3"
    market_bars = MarketBarRepository(db_path)
    products = ProductRepository(database_path=db_path)
    factor_store = FactorStoreRepository(db_path)
    registry_repo = ModelRegistryRepository(db_path)
    search_repo = FusionPipelineSearchRepository(tmp_path / "search_reports")
    quote_repo = QuoteRepository(tmp_path / "quotes", database_path=db_path)

    # 写入 20 个交易日 m15 K 线
    sh = ZoneInfo("Asia/Shanghai")
    cur_day = datetime(2026, 7, 1, 10, 0, tzinfo=sh).date()
    written_days = 0
    bars: list[KLineBar] = []
    quotes: list[QuoteRaw] = []
    while written_days < 20:
        if cur_day.weekday() < 5:
            for b_idx in range(12):
                open_local = datetime(cur_day.year, cur_day.month, cur_day.day, 10, 0, tzinfo=sh) + timedelta(
                    minutes=15 * b_idx
                )
                open_utc = open_local.astimezone(UTC)
                avail_utc = open_utc + timedelta(minutes=15)
                px = 600.0 + written_days * 0.2 + b_idx * 0.05
                bars.append(
                    KLineBar(
                        product_code="WG-JDAU",
                        interval="m15",
                        bar_time=open_utc,
                        trade_date=cur_day.isoformat(),
                        open_price=round(px, 4),
                        high_price=round(px + 0.3, 4),
                        low_price=round(px - 0.3, 4),
                        close_price=round(px + 0.05, 4),
                        volume=100.0,
                        turnover=px * 100.0,
                        source="jd_sim_kline",
                        collected_at=avail_utc,
                        available_at=avail_utc,
                    )
                )
                quotes.append(
                    QuoteRaw(
                        quote_id=f"q_{written_days}_{b_idx}",
                        source_id="czbank_rfq",
                        product_code="CZBANK_GOLD",
                        bid_price=round(px - 0.1, 4),
                        ask_price=round(px + 0.1, 4),
                        quote_at=avail_utc + timedelta(seconds=60),
                        received_at=avail_utc + timedelta(seconds=60),
                        available_at=avail_utc + timedelta(seconds=60),
                        is_tradable=True,
                        is_synthetic=False,
                        quality_state=DataQualityState.NORMAL,
                    )
                )
            # 补充当日强平退出窗口内（[force_exit_at, boundary_at]）的可执行真实双边报价
            force_exit_utc = datetime(cur_day.year, cur_day.month, cur_day.day, 15, 46, tzinfo=UTC)
            quotes.append(
                QuoteRaw(
                    quote_id=f"q_{written_days}_force_exit",
                    source_id="czbank_rfq",
                    product_code="CZBANK_GOLD",
                    bid_price=round(600.0 + written_days * 0.2, 4),
                    ask_price=round(600.2 + written_days * 0.2, 4),
                    quote_at=force_exit_utc,
                    received_at=force_exit_utc,
                    available_at=force_exit_utc,
                    is_tradable=True,
                    is_synthetic=False,
                    quality_state=DataQualityState.NORMAL,
                )
            )
            written_days += 1
        cur_day = cur_day + timedelta(days=1)
    market_bars.save_klines(bars)
    for q in quotes:
        quote_repo.save_quote(q)
    as_of = max(b.available_at or b.bar_time for b in bars)

    from src.contracts.schemas.fusion import AuthorizedSnapshotDeclaration

    decl = AuthorizedSnapshotDeclaration(
        snapshot_id="snap_v1_replay_01",
        instrument_id="CZBANK_GOLD",
        currency="CNY",
        unit="g",
        allow_short=False,
        kline_product="WG-JDAU",
        kline_source="jd_sim_kline",
        kline_interval="m15",
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
    )
    (tmp_path / "snapshot_manifest.json").write_text(decl.model_dump_json(indent=2), encoding="utf-8")

    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)
    snap = evaluator.load_strict_snapshot(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of,
        spread_pct=0.002,
    )
    filtered_q = IntradayReplayEngine.filter_v1_quotes(
        quotes, product_code="CZBANK_GOLD", source_id="czbank_rfq", as_of=as_of
    )
    q_hash = IntradayReplayEngine.compute_quotes_hash(filtered_q)

    # 构造一份绑定特定自定义留出切分（fit_end=120, test_start=140, test_end=200）的原研究报告
    base_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of,
        horizons=[HoldingPeriod.H1],
        intraday_mode=True,
        execution_mode="bank_quote_v1",
        enable_base_models=False,
        quote_product_code="CZBANK_GOLD",
        quote_source_id="czbank_rfq",
        num_boost_round=12,
    )
    orig_report = FullPipelineSearchReport(
        run_id="fsearch_intraday_bound_1",
        status="recommended",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-JDAU",
        kline_interval="m15",
        kline_source="jd_sim_kline",
        as_of=as_of,
        data_evidence=snap.evidence,
        baseline_params=base_req,
        selected_candidate_id="cand_01",
        recommended_params=base_req,
        holdout=FullPipelineHoldoutResult(
            fit_end=120,
            test_start=140,
            test_end=200,
            candidate_id="cand_01",
            holdout_start_date="2026-07-15",
            holdout_end_date="2026-07-24",
            passed=True,
        ),
        intraday_mode=True,
        execution_mode="bank_quote_v1",
        intraday_evidence=IntradayExecutionEvidence(
            execution_mode="bank_quote_v1",
            evidence_level="bank_quote_verified",
            snapshot_id=decl.snapshot_id,
            authorized_mapping_digest=decl.mapping_digest(),
            quote_product_code="CZBANK_GOLD",
            quote_source_id="czbank_rfq",
            quote_count=len(filtered_q),
            quote_hash=q_hash,
            calendar_version=snap.calendar_version,
            trading_days_count=20,
        ),
        request_fingerprint="fp_bound",
        executed_at=as_of,
    )
    search_repo.save(orig_report)

    exp_svc = FullPipelineExperimentService(
        market_bars=market_bars,
        products=products,
        fusion_training=FusionTrainingService(
            factor_store=factor_store,
            registry=registry_repo,
            models_root=tmp_path / "models",
        ),
        model_registry_repo=registry_repo,
        model_registry_service=ModelRegistryService(registry_repo),
        evaluator=evaluator,
        search_repo=search_repo,
        quote_repo=quote_repo,
    )

    # 1. 正常绑定复盘应严格使用原报告留出切分（test_bars == 60）
    replay_rep = exp_svc.run_full_pipeline(base_req.model_copy(update={"preset_run_id": "fsearch_intraday_bound_1"}))
    assert replay_rep.test_bars == 60
    assert replay_rep.train_bars == 120

    # 1b. 显式传入与原报告冲突的切分索引 -> 必须拒绝（禁止静默覆盖原报告切分）
    with pytest.raises(ValueError, match="冲突，禁止篡改切分复盘"):
        exp_svc.run_full_pipeline(
            base_req.model_copy(
                update={
                    "preset_run_id": "fsearch_intraday_bound_1",
                    "frozen_fit_end": 100,
                    "frozen_test_start": 110,
                    "frozen_test_end": 180,
                }
            )
        )

    # 1c. 绑定启用了冻结底座的原报告时，关闭 enable_base_models 或切换消融组别均必须拒绝
    from src.contracts.schemas.fusion import FrozenBaseModelEvidence

    base_enabled_report = orig_report.model_copy(
        update={
            "run_id": "fsearch_intraday_bound_base",
            "recommended_params": base_req.model_copy(
                update={"enable_base_models": True, "base_factor_group": "both_bases"}
            ),
            "frozen_base_models": FrozenBaseModelEvidence(
                timesfm_model_id="tfm_bound",
                kronos_model_id="kr_bound",
                forecast_steps=4,
                timesfm_context_length=32,
                kronos_context_length=32,
                kronos_sample_count=4,
                base_factor_stride=1,
            ),
            "request_fingerprint": "fp_bound_base",
        }
    )
    search_repo.save(base_enabled_report)
    with pytest.raises(ValueError, match="禁止关闭 enable_base_models"):
        exp_svc.run_full_pipeline(
            base_req.model_copy(
                update={
                    "preset_run_id": "fsearch_intraday_bound_base",
                    "enable_base_models": False,
                    "base_factor_group": "tabular_only",
                }
            )
        )
    with pytest.raises(ValueError, match="底座消融组别不符"):
        exp_svc.run_full_pipeline(
            base_req.model_copy(
                update={
                    "preset_run_id": "fsearch_intraday_bound_base",
                    "enable_base_models": True,
                    "base_factor_group": "timesfm_only",
                }
            )
        )

    # 1d. 变更执行延迟（execution_delay_seconds）-> 绑定复盘必须拒绝（禁止篡改成交口径）
    with pytest.raises(ValueError, match="执行延迟不符"):
        exp_svc.run_full_pipeline(
            base_req.model_copy(
                update={
                    "preset_run_id": "fsearch_intraday_bound_1",
                    "execution_delay_seconds": 120.0,
                }
            )
        )

    # 1e. 含报告级 frozen_base_models 但选定候选为纯表格（tabular_only）胜出时，按纯表格复盘必须成功，开启底座被拒
    tabular_winner_report = base_enabled_report.model_copy(
        update={
            "run_id": "fsearch_intraday_tabular_winner",
            "recommended_params": base_req.model_copy(
                update={"enable_base_models": False, "base_factor_group": "tabular_only"}
            ),
            "request_fingerprint": "fp_tabular_winner",
        }
    )
    search_repo.save(tabular_winner_report)
    tab_replay = exp_svc.run_full_pipeline(
        base_req.model_copy(
            update={
                "preset_run_id": "fsearch_intraday_tabular_winner",
                "enable_base_models": False,
                "base_factor_group": "tabular_only",
            }
        )
    )
    assert tab_replay.test_bars == 60
    with pytest.raises(ValueError, match="禁止开启 enable_base_models"):
        exp_svc.run_full_pipeline(
            base_req.model_copy(
                update={
                    "preset_run_id": "fsearch_intraday_tabular_winner",
                    "enable_base_models": True,
                    "base_factor_group": "tabular_only",
                }
            )
        )

    # 1f. 通过正常 RuntimeDependencies 入口按 run_id 复盘默认目录与自定义目录生成的 V1 日内报告（无需手工注入仓储）
    from src.configs.settings import Settings
    from src.runtime.dependencies import RuntimeDependencies

    intraday_dir = tmp_path / "fusion_pipeline_search" / "intraday"
    custom_out_dir = tmp_path / "custom_intraday_out"
    default_cli_repo = FusionPipelineSearchRepository(intraday_dir, registry_dir=intraday_dir)
    custom_cli_repo = FusionPipelineSearchRepository(custom_out_dir, registry_dir=intraday_dir)
    rep_default = orig_report.model_copy(
        update={"run_id": "fsearch_cli_default_v1", "request_fingerprint": "fp_cli_def"}
    )
    rep_custom = orig_report.model_copy(
        update={"run_id": "fsearch_cli_custom_v1", "request_fingerprint": "fp_cli_cust"}
    )
    default_cli_repo.save(rep_default)
    custom_cli_repo.save(rep_custom)

    # 确保数据库位于 tmp_path/quant-agentic.sqlite3 供 RuntimeDependencies 使用
    import shutil

    runtime_db = tmp_path / "quant-agentic.sqlite3"
    shutil.copy2(db_path, runtime_db)
    deps = RuntimeDependencies(
        Settings(
            data_dir=str(tmp_path),
            timesfm_enabled=False,
            kronos_enabled=False,
            news_enabled=False,
            live_quotes_enabled=False,
            market_bars_enabled=False,
            jd_holdings_sync_enabled=False,
            news_sync_enabled=False,
        )
    )
    replayed_default = deps.full_pipeline_experiment.run_full_pipeline(
        base_req.model_copy(update={"preset_run_id": "fsearch_cli_default_v1"})
    )
    replayed_custom = deps.full_pipeline_experiment.run_full_pipeline(
        base_req.model_copy(update={"preset_run_id": "fsearch_cli_custom_v1"})
    )
    assert replayed_default.test_bars == 60
    assert replayed_custom.test_bars == 60

    # 2. 篡改原报告 quote_hash -> 明确报 V1 报价哈希不符不可复盘
    assert orig_report.intraday_evidence is not None
    bad_q_report = orig_report.model_copy(
        update={
            "run_id": "fsearch_intraday_bad_qhash",
            "intraday_evidence": orig_report.intraday_evidence.model_copy(update={"quote_hash": "deadbeef" * 8}),
        }
    )
    search_repo.save(bad_q_report)
    with pytest.raises(ValueError, match="银行双边报价哈希不符"):
        exp_svc.run_full_pipeline(base_req.model_copy(update={"preset_run_id": "fsearch_intraday_bad_qhash"}))

    # 3. 篡改原报告 data_hash -> 明确报行情快照哈希不符不可复盘
    bad_d_report = orig_report.model_copy(
        update={
            "run_id": "fsearch_intraday_bad_dhash",
            "data_evidence": snap.evidence.model_copy(update={"data_hash": "0" * 64}),
        }
    )
    search_repo.save(bad_d_report)
    with pytest.raises(ValueError, match="行情快照哈希不符"):
        exp_svc.run_full_pipeline(base_req.model_copy(update={"preset_run_id": "fsearch_intraday_bad_dhash"}))
