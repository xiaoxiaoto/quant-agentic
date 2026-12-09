"""第三轮策略升级单元测试。

覆盖：
1. FullPipelineSearchRequest / _build_baseline_params / CLI 透传单底座 base_factor_group；
2. 因果日级 ATR 序列计算与波段追踪止损（严格防未来函数，避免分钟级噪音误触发）；
3. 牛熊拐点因果滚动回撤门控（严格防未来函数，仅屏蔽新开多仓、不阻断平仓）。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.apps.clis.fusion_pipeline_search import FusionPipelineSearchCommand
from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.market_bar import KLineBar, KLineSource
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod, SessionMode
from src.contracts.schemas.fusion import FullPipelineExperimentRequest, FullPipelineSearchRequest
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.full_pipeline_search import FullPipelineSearchService


def _make_bar(
    ts: datetime,
    close: float,
    *,
    open_price: float | None = None,
    high_price: float | None = None,
    low_price: float | None = None,
    interval: str = "m60",
    source: KLineSource = "dukascopy_bid",
) -> KLineBar:
    """构造带严格可用时间（PIT）的测试 K 线。"""
    op = close if open_price is None else open_price
    hi = max(op, close) * 1.002 if high_price is None else high_price
    lo = min(op, close) * 0.998 if low_price is None else low_price
    step = timedelta(minutes=15) if interval == "m15" else timedelta(hours=1)
    avail = ts + step
    return KLineBar(
        product_code="WG-XAUUSD",
        interval=interval,
        source=source,
        bar_time=ts,
        trade_date=ts.date().isoformat(),
        available_at=avail,
        collected_at=avail,
        open_price=op,
        high_price=hi,
        low_price=lo,
        close_price=close,
        volume=100.0,
        turnover=close * 100.0,
    )


def _make_pred(exp_ret: float, horizon: HoldingPeriod = HoldingPeriod.D1) -> ModelPrediction:
    """构造测试用单周期模型预测。"""
    return ModelPrediction(
        horizon=horizon,
        expected_net_return=exp_ret,
        net_return_lcb=exp_ret,
        win_probability=0.6 if exp_ret > 0 else 0.4,
        uncertainty=0.001,
    )


def test_search_request_and_baseline_params_propagate_single_base_factor_group() -> None:
    """搜索请求应支持按盘型透传 timesfm_only / kronos_only / tabular_only 并参与去重指纹。"""
    as_of = datetime(2026, 10, 19, 0, 0, tzinfo=UTC)
    req_tfm = FullPipelineSearchRequest(
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=as_of,
        session_mode=SessionMode.FUSED,
        enable_base_models=True,
        base_factor_group="timesfm_only",
        trailing_stop_vol_scale="daily_atr",
    )
    req_kr = req_tfm.model_copy(update={"base_factor_group": "kronos_only", "session_mode": SessionMode.ASIA})
    req_tab = req_tfm.model_copy(update={"base_factor_group": "tabular_only"})

    p_tfm = FullPipelineSearchService._build_baseline_params(req_tfm, kline_product="WG-XAUUSD", as_of_utc=as_of)
    p_kr = FullPipelineSearchService._build_baseline_params(req_kr, kline_product="WG-XAUUSD", as_of_utc=as_of)
    p_tab = FullPipelineSearchService._build_baseline_params(req_tab, kline_product="WG-XAUUSD", as_of_utc=as_of)

    assert p_tfm.enable_base_models is True
    assert p_tfm.base_factor_group == "timesfm_only"
    assert p_tfm.trailing_stop_vol_scale == "daily_atr"
    assert p_kr.enable_base_models is True
    assert p_kr.base_factor_group == "kronos_only"
    assert p_tab.enable_base_models is False
    assert p_tab.base_factor_group == "tabular_only"
    assert FullPipelineSearchService._param_fingerprint(p_tfm) != FullPipelineSearchService._param_fingerprint(p_kr)

    # 校验 CLI 解析器支持新参数
    parser = FusionPipelineSearchCommand.build_parser()
    parsed = parser.parse_args(
        [
            "--kline-source",
            "dukascopy_bid",
            "--as-of",
            "2026-10-19T00:00:00Z",
            "--enable-base-models",
            "--base-factor-group",
            "kronos_only",
            "--trailing-stop-vol-scale",
            "daily_atr",
        ]
    )
    assert parsed.base_factor_group == "kronos_only"
    assert parsed.trailing_stop_vol_scale == "daily_atr"


def test_causal_daily_atr_series_strict_pit_and_swing_scale() -> None:
    """日级 ATR 序列必须严格因果（篡改未来 K 线不影响历史值）且在多日分钟线上体现日级波幅尺度。"""
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    # 构造 6 个交易日、每日 8 根小时线，日内单向波动约 2.0%，但单柱波幅仅约 0.3%
    for day in range(6):
        day_start = start + timedelta(days=day)
        base_p = 600.0 + day * 3.0
        for h in range(8):
            c = base_p + (h - 3.5) * 1.8
            bars.append(
                _make_bar(
                    day_start + timedelta(hours=h),
                    c,
                    open_price=c,
                    high_price=c * 1.0015,
                    low_price=c * 0.9985,
                )
            )

    atr_orig = FullPipelineEvaluator._compute_causal_daily_atr_series(bars, lookback_days=14)
    cutoff = 30
    bars_tampered = list(bars)
    for i in range(cutoff + 1, len(bars_tampered)):
        b = bars_tampered[i]
        bars_tampered[i] = b.model_copy(
            update={
                "open_price": b.open_price * 2.5,
                "high_price": b.high_price * 3.0,
                "low_price": b.low_price * 0.5,
                "close_price": b.close_price * 2.5,
            }
        )
    atr_tampered = FullPipelineEvaluator._compute_causal_daily_atr_series(bars_tampered, lookback_days=14)

    # 严格 PIT：idx <= cutoff 完全一致
    assert atr_orig[: cutoff + 1] == atr_tampered[: cutoff + 1]
    # 第 3 日以后日级 ATR 应显著高于单柱波幅
    bar_vol = FullPipelineEvaluator._compute_causal_bar_vol(bars, cutoff)
    assert atr_orig[cutoff] > bar_vol * 2.0


def test_causal_rolling_drawdown_gate_strict_pit_and_blocks_entry_only() -> None:
    """滚动回撤门控必须严格因果，在标的深度回撤时仅屏蔽新开多仓而不阻断已有持仓平仓。"""
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    # 前 10 根维持高位 700，第 10 根起急跌至 650（回撤 7.14% > 4%）
    prices = [700.0] * 10 + [650.0] * 10
    bars = [_make_bar(start + timedelta(hours=i), p) for i, p in enumerate(prices)]

    dd_orig = FullPipelineEvaluator._compute_causal_rolling_drawdown_series(bars, lookback_calendar_days=28)
    bars_tampered = list(bars)
    for i in range(12, len(bars_tampered)):
        bars_tampered[i] = bars_tampered[i].model_copy(update={"close_price": 1200.0})
    dd_tampered = FullPipelineEvaluator._compute_causal_rolling_drawdown_series(
        bars_tampered,
        lookback_calendar_days=28,
    )
    assert dd_orig[:12] == dd_tampered[:12]
    assert dd_orig[9] == 0.0
    assert dd_orig[10] > 0.07

    # 验证 evaluate_ablation_signals：急跌区有正向预测时，gate=0.04 屏蔽开多，gate=0.0 允许开多
    base_feats: list[dict[str, float | None]] = [
        {"return_1d": 0.001, "return_3d": 0.002, "realized_volatility": 0.1} for _ in range(20)
    ]
    preds = [{HoldingPeriod.D1: _make_pred(0.01)} for _ in range(10)]
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)
    req_open = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=start + timedelta(hours=25),
        horizons=[HoldingPeriod.D1],
        spread_pct=0.002,
        enable_hmm=False,
        enable_base_models=False,
        entry_threshold=0.0,
        exit_threshold=-0.004,
        regime_drawdown_gate_pct=0.0,
    )
    req_gated = req_open.model_copy(update={"regime_drawdown_gate_pct": 0.04})

    log_open: dict[str, list[dict[str, object]]] = {"E11": []}
    log_gated: dict[str, list[dict[str, object]]] = {"E11": []}
    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=req_open,
        fee_rule=fee_rule,
        test_start=10,
        test_end=20,
        ablation_codes=("E11",),
        execution_logs=log_open,
    )
    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=req_gated,
        fee_rule=fee_rule,
        test_start=10,
        test_end=20,
        ablation_codes=("E11",),
        execution_logs=log_gated,
    )
    assert any(ev["action"] == "BUY" for ev in log_open["E11"])
    assert not any(ev["action"] == "BUY" for ev in log_gated["E11"])
