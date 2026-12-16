"""全球黄金市场真实感升级（结构化因子、CPCV/DSR/PBO、CRPS、CQR/ACI 与非对称 Last-Look）单元测试。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import numpy as np

from src.clients.macro_bars import MacroBarClient
from src.contracts.domains.execution import RFQRequest
from src.contracts.domains.market_bar import (
    MACRO_BREAKEVEN10Y_PRODUCT,
    MACRO_COT_GOLD_MM_PRODUCT,
    MACRO_US10Y_REAL_PRODUCT,
    KLineBar,
)
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod, TradeDirection
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.gold_unified.evaluator import GoldUnifiedEvaluator
from src.services.gold_unified.joint_trainer import GoldUnifiedJointTrainer
from src.services.gold_unified.snapshot_builder import GoldUnifiedSnapshotBuilder


def _make_daily_bars(
    product_code: str,
    source: str,
    prices: list[float],
    start: datetime,
) -> list[KLineBar]:
    bars: list[KLineBar] = []
    for idx, price in enumerate(prices):
        bar_time = start + timedelta(days=idx)
        avail = bar_time + timedelta(days=1)
        bars.append(
            KLineBar(
                product_code=product_code,
                interval="day",
                source=source,  # type: ignore[arg-type]
                bar_time=bar_time,
                trade_date=bar_time.date().isoformat(),
                open_price=price,
                high_price=price * 1.005,
                low_price=price * 0.995,
                close_price=price,
                collected_at=avail,
                available_at=avail,
            )
        )
    return bars


def test_macro_pit_availability_for_tips_breakeven_and_cot() -> None:
    """验证 10Y 实际利率、盈亏平衡通胀与 CFTC COT 持仓严格遵循真实发布日 PIT。"""
    # 周五观测的 TIPS / T10YIE 经 H.15 顺延至下周一可用
    friday = date(2026, 6, 5)
    assert MacroBarClient._available_date(friday, MACRO_US10Y_REAL_PRODUCT) == date(2026, 6, 8)
    assert MacroBarClient._available_date(friday, MACRO_BREAKEVEN10Y_PRODUCT) == date(2026, 6, 8)
    # 周二统计的 CFTC COT 持仓固定于当周五发布，不得提前在周二可见
    tuesday = date(2026, 6, 2)
    assert MacroBarClient._available_date(tuesday, MACRO_COT_GOLD_MM_PRODUCT) == date(2026, 6, 5)


def test_snapshot_builder_global_structural_gold_features_and_fixing() -> None:
    """验证全球黄金结构化特征（HAR 波动、定盘价窗口、EFP、金银比、上海金溢价、实际利率）严格 PIT 输出。"""
    start = datetime(2026, 1, 1, 10, 30, tzinfo=UTC)  # 冬季伦敦时间 10:30，精准命中 LBMA AM 定盘窗口
    n = 35
    xau_px = [2600.0 + i * 3.0 for i in range(n)]
    gc_px = [p * (1.004 + 0.0002 * (i % 5)) for i, p in enumerate(xau_px)]
    xag_px = [30.0 + i * 0.05 for i in range(n)]
    fx_px = [7.20 + 0.002 * (i % 4) for i in range(n)]
    us10y_real_px = [2.10 - 0.01 * i for i in range(n)]
    us10y_nom_px = [4.40 - 0.005 * i for i in range(n)]
    sge_px = [xau_px[i] * fx_px[i] / 31.1034768 * (1.006 + 0.001 * (i % 3)) for i in range(n)]

    target_bars = _make_daily_bars("SGE-Au99.99", "sge_daily", sge_px, start)
    aux: dict[str, Sequence[KLineBar]] = {
        "xauusd": _make_daily_bars("WG-XAUUSD", "fx678_gold", xau_px, start),
        "comex_gc": _make_daily_bars("COMEX-GC", "fx678_gold", gc_px, start),
        "xagusd": _make_daily_bars("WG-XAGUSD", "fx678_gold", xag_px, start),
        "usdcny": _make_daily_bars("MACRO-USDCNY", "macro_daily", fx_px, start),
        "us10y_real": _make_daily_bars(MACRO_US10Y_REAL_PRODUCT, "macro_daily", us10y_real_px, start),
        "us10y": _make_daily_bars("MACRO-US10Y", "macro_daily", us10y_nom_px, start),
    }

    snaps, _ = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="SGE_AU9999",
        target_bars=target_bars,
        auxiliary_series=aux,
        horizons=(HoldingPeriod.D3,),
    )
    assert snaps
    last_f = snaps[-1].features
    assert last_f["target_vol_5"] is not None
    assert last_f["target_vol_ratio_5_20"] is not None
    assert last_f["fixing_lbma_am_dist_min"] == 0.0
    assert last_f["fixing_in_window"] == 1.0
    assert last_f["efp_pct"] is not None
    assert last_f["efp_pct"] > 0.0
    assert last_f["efp_zscore_20"] is not None
    assert last_f["gsr_level"] is not None
    assert last_f["gsr_level"] > 50.0
    assert last_f["gsr_ret_5"] is not None
    assert last_f["sge_premium_pct"] is not None
    assert last_f["sge_premium_pct"] > 0.0
    assert last_f["sge_premium_zscore_20"] is not None
    assert last_f["real_yield_10y"] is not None
    assert last_f["breakeven_10y"] is not None
    assert last_f["breakeven_10y"] > 0.0
    assert last_f["real_yield_diff_5"] is not None


def test_cqr_aci_calibration_metadata() -> None:
    """验证联合训练器校准产出 CQR 半径与 99 分位非一致性得分网格。"""
    rng = np.random.default_rng(42)
    n = 80
    pred_m = rng.normal(0.0, 0.01, size=n)
    y_true = pred_m + rng.normal(0.0, 0.008, size=n)
    cal = GoldUnifiedJointTrainer._fit_calibration(
        y_true,
        pred_m,
        pred_m - 0.005,
        pred_m + 0.005,
        min_samples=20,
    )
    assert cal["calibrated"] is True
    assert cal["calibration_method"] == "cqr_aci"
    assert isinstance(cal["cqr_radius"], float)
    assert len(cal["cqr_score_percentiles"]) == 99


def test_cpcv_purging_embargo_dsr_pbo_and_crps() -> None:
    """验证 CPCV 清洗与禁运、DSR 多重检验惩罚、CSCV PBO 与 CRPS 计算正确性。"""
    base = datetime(2026, 1, 1, tzinfo=UTC)
    dec_times = [base + timedelta(days=i) for i in range(60)]
    mat_times = [dt + timedelta(days=5) for dt in dec_times]
    splits = GoldUnifiedEvaluator.generate_purged_embargoed_splits(
        dec_times,
        mat_times,
        n_groups=6,
        n_test_groups=2,
        embargo_delta=timedelta(days=3),
    )
    assert len(splits) == 15
    for sp in splits:
        assert sp.purged_count > 0
        for tr_i in sp.train_indices:
            for te_i in sp.test_indices:
                assert not (dec_times[tr_i] <= mat_times[te_i] and mat_times[tr_i] >= dec_times[te_i])

    # 试验次数越多，同等夏普的 DSR 置信概率越低
    dsr_1 = GoldUnifiedEvaluator.compute_deflated_sharpe_ratio(1.5, n_samples=250, n_trials=1)
    dsr_50 = GoldUnifiedEvaluator.compute_deflated_sharpe_ratio(1.5, n_samples=250, n_trials=50, trial_sharpe_std=0.5)
    assert dsr_1 > dsr_50

    # 一致信号列的 PBO 应显著低于随机噪声矩阵
    rng = np.random.default_rng(7)
    noise_mat = rng.normal(0.0, 0.01, size=(120, 8))
    signal_mat = rng.normal(0.0, 0.01, size=(120, 8))
    signal_mat[:, 0] += 0.02
    pbo_noise = GoldUnifiedEvaluator.compute_pbo_cscv(noise_mat, n_slices=6)
    pbo_signal = GoldUnifiedEvaluator.compute_pbo_cscv(signal_mat, n_slices=6)
    assert pbo_signal < pbo_noise

    # 精准预测分布的 CRPS 严格小于偏移分布
    y = [0.01, -0.01, 0.02, -0.005]
    crps_good = GoldUnifiedEvaluator.compute_crps_from_quantiles(y, [v - 0.005 for v in y], y, [v + 0.005 for v in y])
    crps_bad = GoldUnifiedEvaluator.compute_crps_from_quantiles(
        y, [v + 0.05 for v in y], [v + 0.06 for v in y], [v + 0.07 for v in y]
    )
    assert crps_good < crps_bad


def test_rfq_asymmetric_last_look_and_vol_spread_widening() -> None:
    """验证 OTC RFQ 非对称 Last-Look 拒单（仅对客户有利漂移拒单）与高波动点差扩张滑点。"""
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    quote = QuoteRaw(
        quote_id="q1",
        source_id="test_bank",
        product_code="CMBC-JCJ",
        bid_price=600.0,
        ask_price=601.2,
        quote_at=t0,
        received_at=t0,
        available_at=t0,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )
    engine = RFQExecutionEngine(
        last_look_threshold_pct=0.0008,
        last_look_penalty=0.55,
        vol_spread_widening_beta=0.5,
    )
    buy_req = RFQRequest(
        request_id="r_buy",
        direction=TradeDirection.BUY,
        grams=10.0,
        decision_time=t0,
        eligible_at=t0,
        is_programmatic=True,
    )
    # 国际金价上涨 15bp（对买单客户有利、对做市商不利）-> 触发 Last-Look 拒单
    res_rej = engine.simulate_execution(buy_req, [quote], external_ref_drift_pct=0.0015)
    assert res_rej.is_filled is False
    assert res_rej.rejection_reason is not None
    assert "LOW_ACCEPTANCE_PROBABILITY" in res_rej.rejection_reason

    # 国际金价下跌 15bp（对买单客户不利、对做市商有利）-> 正常成交
    res_fill_norm = engine.simulate_execution(buy_req, [quote], external_ref_drift_pct=-0.0015, realized_vol_ratio=1.0)
    res_fill_high_vol = engine.simulate_execution(
        buy_req, [quote], external_ref_drift_pct=-0.0015, realized_vol_ratio=2.5
    )
    assert res_fill_norm.is_filled is True
    assert res_fill_high_vol.is_filled is True
    assert res_fill_high_vol.slippage_cny > res_fill_norm.slippage_cny

    # 卖单方向对称检验：国际金价下跌 15bp（对卖单客户有利）-> 触发 Last-Look 拒单
    sell_req = RFQRequest(
        request_id="r_sell",
        direction=TradeDirection.SELL,
        grams=10.0,
        decision_time=t0,
        eligible_at=t0,
        is_programmatic=True,
    )
    res_sell_rej = engine.simulate_execution(sell_req, [quote], external_ref_drift_pct=-0.0015)
    assert res_sell_rej.is_filled is False
    res_sell_ok = engine.simulate_execution(sell_req, [quote], external_ref_drift_pct=0.0015)
    assert res_sell_ok.is_filled is True
