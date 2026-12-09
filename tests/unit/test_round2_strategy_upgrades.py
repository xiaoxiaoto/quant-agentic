"""第二轮策略与模型升级单元测试。

覆盖：
1. 波动率状态自适应进出场阈值（严格因果、默认值 0 完全向后兼容）；
2. 动态追踪止损与动态止盈（simulate_strategy 与 IntradayReplayEngine，严格次柱执行）；
3. 严格 PIT 上金所 SGE-Au99.99 基差加载与 dukascopy_bid/dukascopy_ask 历史点差诊断；
4. 多非重叠按时间顺序留出子窗口分体制（牛/震荡/熊）单次冻结验收。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.contracts.domains.feature import ModelPrediction
from src.contracts.domains.market_bar import KLineBar, KLineSource
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.enums.trading import HoldingPeriod, SessionMode, TradeDirection
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.services.execution.intraday_replay import (
    IntradayIntent,
    IntradayReplayConfig,
    IntradayReplayEngine,
)
from src.services.prediction.full_pipeline_evaluator import (
    FoldPredictionCacheEntry,
    FullPipelineEvaluator,
)
from src.services.prediction.full_pipeline_search import FullPipelineSearchService


def _make_bar(
    ts: datetime,
    close: float,
    *,
    open_price: float | None = None,
    high_price: float | None = None,
    low_price: float | None = None,
    product_code: str = "WG-XAUUSD",
    interval: str = "m60",
    source: KLineSource = "dukascopy_bid",
    available_at: datetime | None = None,
) -> KLineBar:
    """构造带严格可用时间（PIT）的测试 K 线。"""
    op = close if open_price is None else open_price
    hi = max(op, close) * 1.003 if high_price is None else high_price
    lo = min(op, close) * 0.997 if low_price is None else low_price
    avail = available_at or (ts + timedelta(hours=1 if interval == "m60" else 0))
    return KLineBar(
        product_code=product_code,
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


def test_vol_adaptive_threshold_strictly_causal_and_raises_hurdle_in_high_vol() -> None:
    """高波状态下自适应阈值应提高开仓门槛并收紧平仓门槛，且为 0 时完全向后兼容。"""
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    bars = [_make_bar(start + timedelta(hours=i), 600.0 + i * 0.2) for i in range(40)]
    # 前 25 根低波动（0.08），第 25 根起突变为高波动（0.24，约中位数 3 倍）
    base_feats: list[dict[str, float | None]] = []
    for i in range(40):
        vol = 0.08 if i < 25 else 0.24
        base_feats.append({"return_1d": 0.001, "return_3d": 0.002, "realized_volatility": vol})

    # 中等正向预测（+0.005），在常规波动率下满足 entry_threshold=0.0，但在高波自适应缩放下被过滤
    preds = [{HoldingPeriod.D1: _make_pred(0.005)} for _ in range(15)]
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)

    req_disabled = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=start + timedelta(hours=45),
        horizons=[HoldingPeriod.D1],
        spread_pct=0.002,
        enable_hmm=False,
        enable_base_models=False,
        entry_threshold=0.0,
        exit_threshold=-0.004,
        vol_adaptive_threshold_scale=0.0,
    )
    req_adaptive = req_disabled.model_copy(update={"vol_adaptive_threshold_scale": 1.0})

    log_disabled: dict[str, list[dict[str, object]]] = {"E11": []}
    log_adaptive: dict[str, list[dict[str, object]]] = {"E11": []}

    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=req_disabled,
        fee_rule=fee_rule,
        test_start=25,
        test_end=40,
        ablation_codes=("E11",),
        execution_logs=log_disabled,
    )
    FullPipelineEvaluator.evaluate_ablation_signals(
        bars=bars,
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        request=req_adaptive,
        fee_rule=fee_rule,
        test_start=25,
        test_end=40,
        ablation_codes=("E11",),
        execution_logs=log_adaptive,
    )

    assert any(ev["action"] == "BUY" for ev in log_disabled["E11"])
    assert not any(ev["action"] == "BUY" for ev in log_adaptive["E11"])


def test_simulate_strategy_dynamic_trailing_stop_and_take_profit_causal() -> None:
    """动态追踪止损与动态止盈仅在柱末收盘触发并预约次柱开盘成交。"""
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    # 构造先冲高后回落的价格路径用于触发追踪止损
    prices_stop = [600.0, 602.0, 610.0, 620.0, 608.0, 600.0, 595.0, 590.0]
    bars_stop = [
        _make_bar(
            start + timedelta(hours=i),
            p,
            open_price=p,
            high_price=p * 1.005,
            low_price=p * 0.995,
        )
        for i, p in enumerate(prices_stop)
    ]
    signals = [1] + [0] * (len(bars_stop) - 1)
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)

    exec_log_stop: list[dict[str, object]] = []
    FullPipelineEvaluator.simulate_strategy(
        bars=bars_stop,
        start_idx=0,
        signals=signals,
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        execution_log=exec_log_stop,
        trailing_stop_vol_mult=1.5,
        take_profit_vol_mult=0.0,
    )
    sell_events = [e for e in exec_log_stop if e["action"] == "SELL"]
    assert len(sell_events) == 1
    assert sell_events[0]["reason"] == "TRAILING_STOP"
    # 严格次柱执行：exec_idx 必须大于触发信号柱 signal_idx
    assert int(sell_events[0]["exec_idx"]) > int(sell_events[0]["signal_idx"])  # type: ignore[arg-type]

    # 构造稳步拉升价格路径用于触发动态止盈（留出次柱成交空间）
    prices_tp = [600.0, 602.0, 606.0, 612.0, 620.0, 632.0, 642.0, 645.0]
    bars_tp = [
        _make_bar(
            start + timedelta(hours=i),
            p,
            open_price=p,
            high_price=p * 1.004,
            low_price=p * 0.996,
        )
        for i, p in enumerate(prices_tp)
    ]
    exec_log_tp: list[dict[str, object]] = []
    FullPipelineEvaluator.simulate_strategy(
        bars=bars_tp,
        start_idx=0,
        signals=[1] + [0] * (len(bars_tp) - 1),
        fee_rule=fee_rule,
        spread_pct=0.002,
        use_state_machine=True,
        use_portfolio_gate=True,
        max_gold_exposure_pct=0.6,
        instrument_id="CZBANK_GOLD",
        execution_log=exec_log_tp,
        trailing_stop_vol_mult=0.0,
        take_profit_vol_mult=2.0,
    )
    tp_sells = [e for e in exec_log_tp if e["action"] == "SELL"]
    assert len(tp_sells) == 1
    assert tp_sells[0]["reason"] == "TAKE_PROFIT"
    assert int(tp_sells[0]["exec_idx"]) > int(tp_sells[0]["signal_idx"])  # type: ignore[arg-type]


def test_intraday_replay_trailing_stop_respects_causal_execution() -> None:
    """日内回放引擎启用动态追踪止损时，应在回撤触及阈值后在次柱执行卖出。"""
    # 上海时间 2025-01-06 10:00 起（UTC 02:00），处于银行日内可交易窗口内
    start = datetime(2025, 1, 6, 2, 0, tzinfo=UTC)
    prices = [600.0, 601.0, 610.0, 618.0, 604.0, 598.0, 596.0]
    bars = [
        _make_bar(
            start + timedelta(minutes=15 * i),
            p,
            open_price=p,
            high_price=p * 1.003,
            low_price=p * 0.997,
            interval="m15",
            available_at=start + timedelta(minutes=15 * (i + 1)),
        )
        for i, p in enumerate(prices)
    ]
    intents = [
        IntradayIntent(
            signal_idx=0,
            signal_time=bars[0].bar_time,
            signal_available_at=bars[0].available_at or bars[0].bar_time,
            direction=TradeDirection.BUY,
            proposed_position_pct=0.5,
        )
    ]
    cfg = IntradayReplayConfig(
        instrument_id="CZBANK_GOLD",
        execution_mode="proxy_v0",
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        trade_rule=TradeRule(),
        session_config=SessionConfig(),
        spread_pct=0.002,
        execution_delay_seconds=60.0,
        bar_interval_seconds=900,
        trailing_stop_vol_mult=1.5,
        take_profit_vol_mult=0.0,
    )
    res = IntradayReplayEngine(cfg).replay(bars=bars, intents=intents)
    sell_fills = [f for f in res.fills if f.action == "SELL"]
    assert any(f.reason == "TRAILING_STOP" for f in sell_fills)


def test_load_basis_reference_bars_enforces_sge_close_pit_and_diagnostics_bid_ask(tmp_path: Path) -> None:
    """SGE 日线基差加载强制不早于上海 15:30 收盘可见；历史买卖 K 线点差诊断不伪造 execution_verified。"""
    db_path = tmp_path / "research_basis.sqlite3"
    market_bars = MarketBarRepository(db_path)
    products = ProductRepository(database_path=db_path)

    # 写入一条 available_at 偏早（早于上海 15:30 收盘）的 SGE 日线，检验强制抬升至 07:30 UTC
    sge_bar = KLineBar(
        product_code="SGE-Au99.99",
        interval="day",
        source="sge_daily",
        bar_time=datetime(2025, 1, 5, 16, 0, tzinfo=UTC),
        trade_date="2025-01-06",
        available_at=datetime(2025, 1, 6, 1, 0, tzinfo=UTC),
        collected_at=datetime(2025, 1, 6, 1, 0, tzinfo=UTC),
        open_price=618.0,
        high_price=622.0,
        low_price=616.0,
        close_price=620.5,
        volume=1000.0,
        turnover=620500.0,
    )
    market_bars.save_klines([sge_bar])

    # 写入同期 dukascopy_bid 与 dukascopy_ask m60 K 线
    t0 = datetime(2025, 1, 6, 2, 0, tzinfo=UTC)
    bid_bars = [_make_bar(t0 + timedelta(hours=i), 2650.0, source="dukascopy_bid") for i in range(6)]
    ask_bars = [_make_bar(t0 + timedelta(hours=i), 2651.0, source="dukascopy_ask") for i in range(6)]
    market_bars.save_klines(bid_bars + ask_bars)

    evaluator = FullPipelineEvaluator(market_bars=market_bars, products=products)

    # 07:00 UTC（上海 15:00 收盘前）不可见 SGE 日线
    refs_before_close = evaluator.load_basis_reference_bars(as_of=datetime(2025, 1, 6, 7, 0, tzinfo=UTC))
    assert refs_before_close == []

    # 08:00 UTC（上海 16:00 收盘后）可见 SGE 日线，且 available_at 强制 >= 07:30 UTC，缺失汇率时 fx_usdcny=None
    refs_after_close = evaluator.load_basis_reference_bars(as_of=datetime(2025, 1, 6, 8, 0, tzinfo=UTC))
    assert len(refs_after_close) == 1
    assert refs_after_close[0].available_at == datetime(2025, 1, 6, 7, 30, tzinfo=UTC)
    assert refs_after_close[0].price_cny_per_g == pytest.approx(620.5)
    assert refs_after_close[0].fx_usdcny is None

    # 加载伴生 ask K 线并验证历史点差诊断，同时保持 execution_verified=False
    loaded_ask = evaluator.load_companion_ask_bars(
        product="WG-XAUUSD",
        interval="m60",
        kline_source="dukascopy_bid",
        as_of=t0 + timedelta(hours=10),
    )
    assert len(loaded_ask) == 6
    diag = FullPipelineEvaluator.compute_session_diagnostics(
        bars=bid_bars,
        session_mode=SessionMode.ASIA,
        spread_pct=0.002,
        execution_mode="proxy_v0",
        quotes=None,
        ask_bars=loaded_ask,
    )
    assert diag.execution_verified is False
    assert diag.observed_bid_ask_coverage == pytest.approx(1.0)
    assert diag.observed_bid_ask_spread_pct is not None
    assert diag.observed_bid_ask_spread_pct == pytest.approx(1.0 / 2650.5, rel=1e-3)


def test_multi_window_holdout_regime_breakdown_and_param_fingerprint(tmp_path: Path) -> None:
    """多非重叠留出子窗口分体制验收应严格按时间顺序切分、识别牛/震荡/熊并拒绝重叠窗口。"""
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    # 构造 50 根 fit + 10 根 purge + 30 根留出（10 根牛市 + 10 根震荡 + 10 根熊市）
    prices = [600.0] * 60
    # 窗口 1（60..70）：牛市 +10%
    prices.extend([600.0 + i * 6.5 for i in range(10)])
    # 窗口 2（70..80）：震荡 ~0%
    prices.extend([660.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(10)])
    # 窗口 3（80..90）：熊市 -10%
    prices.extend([660.0 - i * 7.0 for i in range(10)])
    bars = [_make_bar(start + timedelta(hours=i), p, open_price=p) for i, p in enumerate(prices)]

    base_feats: list[dict[str, float | None]] = [
        {"return_1d": 0.0, "return_3d": 0.0, "realized_volatility": 0.1} for _ in bars
    ]
    preds = [{HoldingPeriod.D1: _make_pred(-0.001)} for _ in range(30)]
    fake_entry = FoldPredictionCacheEntry(
        base_feats=base_feats,
        hmm_test_states=None,
        predictions_by_offset=preds,
        degradation_ok=True,
        factor_coverage={},
    )

    class _StubEvaluator(FullPipelineEvaluator):
        def evaluate_fold_with_diagnostics(
            self,
            *args: object,
            **kwargs: object,
        ) -> tuple[list[Any], bool, dict[str, float]]:
            sink = kwargs.get("cache_entry_sink")
            if isinstance(sink, list):
                sink.append(fake_entry)
            return [], True, {}

    db_path = tmp_path / "stub.sqlite3"
    evaluator = _StubEvaluator(
        market_bars=MarketBarRepository(db_path),
        products=ProductRepository(database_path=db_path),
    )
    service = FullPipelineSearchService(evaluator=evaluator)

    frozen_params = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="CZBANK_GOLD",
        kline_product="WG-XAUUSD",
        kline_interval="m60",
        kline_source="dukascopy_bid",
        as_of=start + timedelta(hours=100),
        horizons=[HoldingPeriod.D1],
        enable_hmm=False,
        enable_base_models=False,
        vol_adaptive_threshold_scale=0.5,
        trailing_stop_vol_mult=2.5,
        take_profit_vol_mult=4.0,
    )
    baseline_params = frozen_params.model_copy(
        update={
            "vol_adaptive_threshold_scale": 0.0,
            "trailing_stop_vol_mult": 0.0,
            "take_profit_vol_mult": 0.0,
        }
    )

    # 参数指纹必须区分新增的 Round-2 波动率/止盈止损参数
    assert service._param_fingerprint(frozen_params) != service._param_fingerprint(baseline_params)

    report = service.evaluate_frozen_multi_window_holdout(
        frozen_params=frozen_params,
        baseline_params=baseline_params,
        bars=bars,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
        fit_end=50,
        test_start=60,
        test_end=90,
        candidate_id="cand_round2",
        num_windows=3,
    )
    assert len(report.windows) == 3
    assert [w.regime for w in report.windows] == ["bull", "sideways", "bear"]
    assert set(report.regime_summary.keys()) == {"bull", "sideways", "bear"}
    # 熊市空仓相对买入持有（默认 50% 仓位）具备显著正超额收益
    assert report.windows[2].excess_vs_buy_hold_pct > 3.0

    # 重叠留出子窗口必须被严格拒绝
    with pytest.raises(ValueError, match="非重叠留出子窗口非法"):
        service.evaluate_frozen_multi_window_holdout(
            frozen_params=frozen_params,
            bars=bars,
            fee_rule=FeeRule(),
            fit_end=50,
            test_start=60,
            test_end=90,
            custom_windows=[("w1", 60, 75), ("w2", 70, 90)],
        )
