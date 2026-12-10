"""RSI 留用扩展因子、严格 PIT 防泄漏、跨边界隔离与扣费消融链路测试。"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.contracts.domains.market_bar import XAUUSD_PRODUCT, KLineBar
from src.contracts.domains.timesfm_multifactor import TimesFMForecastDistribution
from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation, SessionMode
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService
from src.services.prediction.fusion_factors import FusionFactorBuilder


def _make_daily_bars(*, start_utc: datetime, count: int, base_price: float = 2600.0) -> list[KLineBar]:
    """构造带显式 available_at 的日线 K 线序列。"""
    bars: list[KLineBar] = []
    price = base_price
    for i in range(count):
        ts = start_utc + timedelta(days=i)
        drift = 0.004 * math.sin(i * 0.35) + 0.0015 * math.cos(i * 0.13) + 0.0005
        o = price
        c = round(max(100.0, o * (1.0 + drift)), 4)
        h = round(max(o, c) * 1.005, 4)
        lo = round(min(o, c) * 0.995, 4)
        avail = ts + timedelta(hours=22)
        bars.append(
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="day",
                source="dukascopy_bid",
                bar_time=ts,
                trade_date=ts.date().isoformat(),
                open_price=o,
                high_price=h,
                low_price=lo,
                close_price=c,
                collected_at=avail,
                available_at=avail,
            )
        )
        price = c
    return bars


def test_rsi_ohlcv_factors_strict_pit_prefix_and_future_mutation_invariance() -> None:
    """RSI 留用 OHLCV 因子必须满足 PIT 前缀不变性、未来篡改不变性与单点/序列完全一致。"""
    bars_full = _make_daily_bars(start_utc=datetime(2025, 1, 1, 0, 0, tzinfo=UTC), count=50)
    cut = 35
    rsi_names = ["ret_skew_20d", "mom_align_3_10_21d"]

    prefix_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full[:cut],
        spread_pct=0.002,
        include_swing_factors=True,
        extra_factor_names=rsi_names,
    )
    full_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full,
        spread_pct=0.002,
        include_swing_factors=True,
        extra_factor_names=rsi_names,
    )

    # 篡改 cut 之后的未来行情，验证 cut-1 之前的结果纹丝不动
    mutated = list(bars_full)
    for j in range(cut, len(mutated)):
        mutated[j] = mutated[j].model_copy(
            update={"open_price": 9999.0, "high_price": 10500.0, "low_price": 10.0, "close_price": 8888.0}
        )
    mutated_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        mutated,
        spread_pct=0.002,
        include_swing_factors=True,
        extra_factor_names=rsi_names,
    )

    for idx in range(cut):
        for fname in rsi_names:
            assert prefix_rows[idx][fname] == full_rows[idx][fname]
            assert prefix_rows[idx][fname] == mutated_rows[idx][fname]

    # 在 idx=cut-1 处验证已产出有限数值且与单点接口完全一致
    target_idx = cut - 1
    skew_val = prefix_rows[target_idx]["ret_skew_20d"]
    assert skew_val is not None
    assert -5.0 <= skew_val <= 5.0
    align_val = prefix_rows[target_idx]["mom_align_3_10_21d"]
    assert align_val is not None
    assert -1.0 <= align_val <= 1.0

    point_row = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars_full[:cut]],
        prices=[b.close_price for b in bars_full[:cut]],
        opens=[b.open_price for b in bars_full[:cut]],
        highs=[b.high_price for b in bars_full[:cut]],
        lows=[b.low_price for b in bars_full[:cut]],
        spread_pct=0.002,
        bar_interval="day",
        include_swing_factors=True,
        extra_factor_names=rsi_names,
    )
    for fname in rsi_names:
        assert point_row[fname] == prefix_rows[target_idx][fname]


def test_rsi_timesfm_derived_factors_exact_values_and_missing_safety() -> None:
    """TimesFM 信噪比与尾部偏度派生因子必须精确计算且对缺失值安全兜底。"""
    bars = _make_daily_bars(start_utc=datetime(2025, 1, 1, 0, 0, tzinfo=UTC), count=5)
    dist = TimesFMForecastDistribution(
        point_return=0.012,
        iqr_return=0.006,
        q10_return=0.004,
        q90_return=0.028,
        skew=0.33,
        path_min_return=-0.002,
        path_mean_return=0.010,
    )
    point = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars],
        prices=[b.close_price for b in bars],
        spread_pct=0.002,
        timesfm_dist=dist,
        extra_factor_names=["timesfm_snr", "timesfm_tail_asym"],
    )
    # snr = 0.012 / 0.006 = 2.0
    assert point["timesfm_snr"] == pytest.approx(2.0, abs=1e-6)
    # up_wing = 0.028 - 0.012 = 0.016, dn_wing = 0.012 - 0.004 = 0.008 -> (0.016 - 0.008) / 0.024 = 1/3
    assert point["timesfm_tail_asym"] == pytest.approx(1.0 / 3.0, abs=1e-5)

    # 缺失 TimesFM 分布时优雅返回 None
    missing_point = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars],
        prices=[b.close_price for b in bars],
        spread_pct=0.002,
        timesfm_dist=None,
        extra_factor_names=["timesfm_snr", "timesfm_tail_asym"],
    )
    assert missing_point["timesfm_snr"] is None
    assert missing_point["timesfm_tail_asym"] is None


def test_macro_gold_silver_ratio_m15_five_day_alignment() -> None:
    """m15 周期下的金银比 5 日变化必须按 5*96 根 K 线对齐，而非错误回望 5 根 15 分钟线。"""
    start = datetime(2025, 2, 1, 0, 0, tzinfo=UTC)
    n_bars = 500
    bars: list[KLineBar] = []
    for i in range(n_bars):
        ts = start + timedelta(minutes=15 * i)
        # 前 480 根价格为 2000，之后跳涨至 2200（+10%），用于验证 5 日回望准确命中 idx - 480
        px = 2000.0 if i < 480 else 2200.0
        avail = ts + timedelta(minutes=15)
        bars.append(
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="m15",
                source="dukascopy_bid",
                bar_time=ts,
                trade_date=ts.date().isoformat(),
                open_price=px,
                high_price=px,
                low_price=px,
                close_price=px,
                collected_at=avail,
                available_at=avail,
            )
        )
    feats: list[dict[str, float | None]] = [{} for _ in range(n_bars)]
    # 白银日线恒定 20.0，因此金银比 5 日变化在 idx=490 处应精确等于 +10%（0.10）
    xag_pts = [(start + timedelta(days=d), 20.0) for d in range(-10, 10)]
    FullPipelineEvaluator._attach_causal_macro_cross_factors(bars, feats, {"WG-XAGUSD": xag_pts})
    assert feats[490]["gold_silver_ratio_ret_5d"] == pytest.approx(0.10, abs=1e-6)


def test_evaluator_extra_and_excluded_factors_and_embargo_enforcement(tmp_path: Path) -> None:
    """集成验证 FullPipelineEvaluator 支持分盘扩展因子、留一法剔除与跨折隔离期强制校验。"""
    db_path = tmp_path / "test_rsi.sqlite3"
    market_bars = MarketBarRepository(db_path)
    products = ProductRepository(database_path=db_path)
    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    bars = _make_daily_bars(start_utc=datetime(2025, 1, 1, 0, 0, tzinfo=UTC), count=120)
    base_req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product=XAUUSD_PRODUCT,
        kline_interval="day",
        kline_source="dukascopy_bid",
        as_of=bars[-1].available_at,
        horizons=[HoldingPeriod.D3],
        enable_hmm=False,
        enable_base_models=False,
        base_factor_group="tabular_only",
        session_mode=SessionMode.US,
        session_ablation=SessionFactorAblation.US_FACTORS,
        num_boost_round=15,
    )

    # 1. 隔离期不足（test_start - fit_end < 3）必须严格抛出异常
    with pytest.raises(ValueError, match="隔离期不足"):
        evaluator.evaluate_fold_with_diagnostics(
            bars,
            base_req,
            fit_end=80,
            test_start=81,
            test_end=115,
            ablation_codes=["E11"],
        )

    # 2. 启用 extra_factor_names 与 excluded_factor_names 须独立走缓存并完整跑通扣费回放
    pred_cache: dict[tuple[object, ...], object] = {}
    rsi_req = base_req.model_copy(
        update={
            "extra_factor_names": ["ret_skew_20d", "mom_align_3_10_21d"],
            "excluded_factor_names": ["gap_ret_1d"],
        }
    )
    base_sink: list[object] = []
    rsi_sink: list[object] = []
    rows_base, deg_base, _ = evaluator.evaluate_fold_with_diagnostics(
        bars,
        base_req,
        fit_end=75,
        test_start=80,
        test_end=115,
        prediction_cache=pred_cache,  # type: ignore[arg-type]
        cache_entry_sink=base_sink,  # type: ignore[arg-type]
        ablation_codes=["E11"],
    )
    rows_rsi, deg_rsi, _ = evaluator.evaluate_fold_with_diagnostics(
        bars,
        rsi_req,
        fit_end=75,
        test_start=80,
        test_end=115,
        prediction_cache=pred_cache,  # type: ignore[arg-type]
        cache_entry_sink=rsi_sink,  # type: ignore[arg-type]
        ablation_codes=["E11"],
    )
    assert len(rows_base) == 1
    assert len(rows_rsi) == 1
    assert isinstance(deg_base, bool)
    assert isinstance(deg_rsi, bool)
    base_keys = set(base_sink[0].base_feats[-1].keys())  # type: ignore[attr-defined]
    rsi_keys = set(rsi_sink[0].base_feats[-1].keys())  # type: ignore[attr-defined]
    assert "ret_skew_20d" not in base_keys
    assert "ret_skew_20d" in rsi_keys
    assert "mom_align_3_10_21d" in rsi_keys
    # 两个不同因子配置的预测缓存键必须隔离（不会互相覆盖命中）
    assert len(pred_cache) >= 2


def test_compute_regime_balanced_score_rewards_bear_defense_over_single_bull_outlier() -> None:
    """体制平衡评分必须抑制单边牛市折掩盖熊市暴跌，优先选出熊市回撤受控的防御方案。"""
    # 激进牛市方案：3 个牛/震荡折大赚，但熊市折亏 -5% 且回撤 9.5%
    bull_skewed = FullPipelineSearchService.compute_regime_balanced_score(
        per_fold_returns_pct=[1.0, 4.0, 12.0, -5.0],
        per_fold_max_drawdowns_pct=[2.0, 3.0, 5.0, 9.5],
        per_fold_trading_days=[30, 29, 30, 32],
    )
    # 体制平衡防御方案：牛市折少赚一半，但熊市折近乎零回撤保本
    defensive = FullPipelineSearchService.compute_regime_balanced_score(
        per_fold_returns_pct=[1.0, 2.5, 5.5, 0.2],
        per_fold_max_drawdowns_pct=[1.5, 2.0, 4.0, 0.5],
        per_fold_trading_days=[30, 29, 30, 32],
    )
    assert defensive > bull_skewed
    assert FullPipelineSearchService.compute_regime_balanced_score(
        per_fold_returns_pct=[],
        per_fold_max_drawdowns_pct=[],
    ) == pytest.approx(-1e18)
