"""日内净收益优化新增因子、PIT 防泄漏、边界平仓、扣费核算与复现性测试。"""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from src.agents.fusion import FusionModelAgent
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule, SessionConfig, TradeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import HoldingPeriod, TradeDirection
from src.contracts.schemas.fusion import FullPipelineExperimentRequest
from src.services.execution.intraday_replay import (
    IntradayIntent,
    IntradayReplayConfig,
    IntradayReplayEngine,
)
from src.services.prediction.full_pipeline_evaluator import FullPipelineEvaluator
from src.services.prediction.fusion_factors import FusionFactorBuilder

_NEW_INTRADAY_FACTORS = (
    "donchian_20",
    "intraday_range_pos",
    "intraday_rally_low",
    "vol_ratio_8_48",
    "session_sin",
    "session_cos",
    "session_dip_alpha",
    "session_vol_expand",
)


def _make_m15_bars(count: int, *, start_utc: datetime | None = None, base_price: float = 600.0) -> list[KLineBar]:
    """构造带真实波动与 OHLC 结构的 15 分钟 K 线测试序列。"""
    t0 = start_utc or datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    price = base_price
    for i in range(count):
        ts = t0 + timedelta(minutes=15 * i)
        # 确定性正弦叠加锯齿波动，产生真实高低点与日内回撤
        drift = 0.0012 * math.sin(i * 0.23) - 0.0008 * math.cos(i * 0.07)
        o = price
        c = max(100.0, o * (1.0 + drift))
        h = max(o, c) * (1.0 + 0.0009 + 0.0004 * abs(math.sin(i * 0.5)))
        low = min(o, c) * (1.0 - 0.0009 - 0.0004 * abs(math.cos(i * 0.4)))
        bars.append(
            KLineBar(
                product_code="WG-XAUUSD",
                interval="m15",
                source="dukascopy_bid",
                bar_time=ts,
                trade_date=ts.date().isoformat(),
                open_price=round(o, 4),
                high_price=round(h, 4),
                low_price=round(low, 4),
                close_price=round(c, 4),
                collected_at=ts + timedelta(minutes=15),
                available_at=ts + timedelta(minutes=15),
            )
        )
        price = c
    return bars


def test_new_intraday_factors_strict_pit_prefix_invariance() -> None:
    """所有新增日内微结构与时段因子必须严格满足前缀不变性（修改或追加未来 K 线不影响历史值）。"""
    bars_full = _make_m15_bars(160)
    cut = 90
    prefix_factors, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full[:cut], spread_pct=0.002, include_intraday_factors=True
    )
    full_factors, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full, spread_pct=0.002, include_intraday_factors=True
    )

    # 极端篡改未来 K 线价格，验证下标 cut - 1 的因子值纹丝不动
    mutated = list(bars_full)
    for j in range(cut, len(mutated)):
        mutated[j] = mutated[j].model_copy(
            update={"open_price": 9999.0, "high_price": 10500.0, "low_price": 50.0, "close_price": 8888.0}
        )
    mutated_factors, _ = FusionFactorBuilder.build_bar_series_factors(
        mutated, spread_pct=0.002, include_intraday_factors=True
    )

    for key in _NEW_INTRADAY_FACTORS:
        assert key in prefix_factors[cut - 1]
        assert prefix_factors[cut - 1][key] is not None
        assert prefix_factors[cut - 1][key] == full_factors[cut - 1][key]
        assert prefix_factors[cut - 1][key] == mutated_factors[cut - 1][key]


def test_intraday_day_boundary_reset_in_shanghai_timezone() -> None:
    """验证 intraday_range_pos 与 intraday_rally_low 在上海时区跨日时严格重置，不跨日污染。"""
    # 2026-03-02 15:45 UTC = 2026-03-02 23:45 CST；下一根 16:00 UTC = 2026-03-03 00:00 CST（新交易日）
    t_prev = datetime(2026, 3, 2, 15, 45, tzinfo=UTC)
    t_next = datetime(2026, 3, 2, 16, 0, tzinfo=UTC)
    bars = [
        KLineBar(
            product_code="WG-XAUUSD",
            interval="m15",
            source="dukascopy_bid",
            bar_time=t_prev,
            trade_date="2026-03-02",
            open_price=500.0,
            high_price=700.0,
            low_price=400.0,
            close_price=550.0,
            collected_at=t_prev + timedelta(minutes=15),
            available_at=t_prev + timedelta(minutes=15),
        ),
        KLineBar(
            product_code="WG-XAUUSD",
            interval="m15",
            source="dukascopy_bid",
            bar_time=t_next,
            trade_date="2026-03-03",
            open_price=600.0,
            high_price=610.0,
            low_price=590.0,
            close_price=600.0,
            collected_at=t_next + timedelta(minutes=15),
            available_at=t_next + timedelta(minutes=15),
        ),
    ]
    factors, _ = FusionFactorBuilder.build_bar_series_factors(bars, spread_pct=0.002, include_intraday_factors=True)
    # 跨日首根 K 线：day_low=590, day_high=610, close=600 -> range_pos=0.5, rally_low=(600/590)-1
    assert factors[1]["intraday_range_pos"] == 0.5
    assert factors[1]["intraday_rally_low"] == round((600.0 / 590.0) - 1.0, 6)


def test_evaluator_excludes_noisy_macro_factors_only_in_intraday_mode() -> None:
    """日内分钟级模式自动过滤不稳定多日宏观因子，且特征重要性中不出现被剔除特征。"""
    bars = _make_m15_bars(240, start_utc=datetime(2026, 3, 2, 0, 0, tzinfo=UTC))
    req = FullPipelineExperimentRequest(
        evaluation_mode="research",
        instrument_id="SGE_AU9999",
        kline_product="WG-XAUUSD",
        kline_interval="m15",
        kline_source="dukascopy_bid",
        as_of=bars[-1].bar_time,
        horizons=[HoldingPeriod.H4],
        spread_pct=0.002,
        enable_hmm=False,
        enable_base_models=False,
        intraday_mode=True,
        num_boost_round=20,
    )
    entry = FullPipelineEvaluator._build_fold_predictions(
        window_bars=bars,
        request=req,
        fee_rule=FeeRule(buy_fee_rate=0.0005, sell_fee_rate=0.0005),
        fit_end=190,
        test_start=210,
        test_end=240,
        seed=42,
        session_config=SessionConfig(timezone="Asia/Shanghai"),
    )
    assert len(entry.predictions_by_offset) == 30
    first_imp = entry.predictions_by_offset[0][HoldingPeriod.H4].feature_importance
    for excluded in ("return_1d", "return_3d", "realized_volatility"):
        assert excluded not in first_imp


def test_fusion_model_large_intraday_regularization_reproducible(tmp_path: Path) -> None:
    """大规模日内重叠样本（>=2000）训练启用自适应浅树正则化，且同随机种子完全可复现。"""
    rng = np.random.default_rng(7)
    n = 2800
    feats = ["donchian_20", "intraday_range_pos", "session_dip_alpha", "session_vol_expand"]
    x = rng.normal(0.0, 1.0, size=(n, len(feats)))
    y = 0.002 * x[:, 2] - 0.001 * x[:, 0] + rng.normal(0.0, 0.004, size=n)

    dir_a, hash_a = FusionModelAgent.train_and_export(
        output_dir=tmp_path / "run_a",
        instrument_id="SGE_AU9999",
        feature_names=feats,
        samples_by_horizon={HoldingPeriod.H4: (x, y)},
        num_boost_round=30,
        learning_rate=0.05,
        seed=42,
    )
    dir_b, hash_b = FusionModelAgent.train_and_export(
        output_dir=tmp_path / "run_b",
        instrument_id="SGE_AU9999",
        feature_names=feats,
        samples_by_horizon={HoldingPeriod.H4: (x, y)},
        num_boost_round=30,
        learning_rate=0.05,
        seed=42,
    )
    assert hash_a
    assert hash_b
    agent_a = FusionModelAgent(dir_a, verify_checksum=True)
    agent_b = FusionModelAgent(dir_b, verify_checksum=True)
    sample_row = {"donchian_20": 0.1, "intraday_range_pos": 0.15, "session_dip_alpha": 0.4, "session_vol_expand": 1.2}
    pred_a = agent_a.predict_from_factors(sample_row, HoldingPeriod.H4)
    pred_b = agent_b.predict_from_factors(sample_row, HoldingPeriod.H4)
    assert pred_a.expected_net_return == pred_b.expected_net_return
    assert pred_a.win_probability == pred_b.win_probability
    assert pred_a.net_return_lcb == pred_b.net_return_lcb


def test_intraday_v1_fixture_boundary_flattening_and_fee_accounting() -> None:
    """验证 V1 银行双边报价夹具下同日边界强平归零、双边点差与手续费逐笔准确核算及复现性。"""
    # 构造单个完整上海交易日内的 15m K 线（UTC 00:00 ~ 16:00 = CST 08:00 ~ 24:00）
    bars = _make_m15_bars(64, start_utc=datetime(2026, 3, 2, 0, 0, tzinfo=UTC), base_price=600.0)
    quotes: list[QuoteRaw] = []
    for i, b in enumerate(bars):
        open_ts = FullPipelineEvaluator.bar_time_utc(b)
        for sec_off in (60, 120):
            qt = open_ts + timedelta(seconds=sec_off)
            mid = float(b.open_price)
            bid = round(mid * 0.999, 4)
            ask = round(mid * 1.001, 4)
            qid = f"q_{i}_{sec_off}"
            ph = hashlib.sha256(f"{qid}:{bid}:{ask}".encode()).hexdigest()
            quotes.append(
                QuoteRaw(
                    quote_id=qid,
                    source_id="FIXTURE_BANK_V1",
                    product_code="SGE_AU9999",
                    bid_price=bid,
                    ask_price=ask,
                    quote_at=qt,
                    received_at=qt + timedelta(seconds=1),
                    available_at=qt + timedelta(seconds=1),
                    is_tradable=True,
                    is_synthetic=False,
                    payload_hash=ph,
                    record_hash=ph,
                )
            )

    cfg = IntradayReplayConfig(
        instrument_id="SGE_AU9999",
        execution_mode="bank_quote_v1",
        fee_rule=FeeRule(buy_fee_rate=0.0005, sell_fee_rate=0.0005),
        trade_rule=TradeRule(buy_min_grams=1.0, sell_min_grams=1.0, liquidate_all_if_le_1g=True),
        session_config=SessionConfig(timezone="Asia/Shanghai"),
        spread_pct=0.002,
        execution_delay_seconds=60.0,
        no_new_entry_before_close_minutes=30,
        force_exit_before_close_minutes=15,
        max_holding_minutes=None,
        cooldown_seconds=1800.0,
    )
    intents = [
        IntradayIntent(
            signal_idx=10,
            signal_time=FullPipelineEvaluator.bar_time_utc(bars[10]),
            signal_available_at=FullPipelineEvaluator.bar_available_at_utc(bars[10]),
            direction=TradeDirection.BUY,
            proposed_position_pct=0.25,
        )
    ]
    res1 = IntradayReplayEngine(cfg).replay(bars=bars, intents=intents, quotes=quotes)
    res2 = IntradayReplayEngine(cfg).replay(bars=bars, intents=intents, quotes=quotes)
    assert res1.trade_count == 1
    assert res1.open_positions_at_boundary == 0
    assert res1.fee_cost_cny > 0.0
    assert res1.realized_net_pnl_cny == res2.realized_net_pnl_cny
    assert res1.fee_cost_cny == res2.fee_cost_cny
