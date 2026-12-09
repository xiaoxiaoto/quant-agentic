"""严格因果（PIT）多盘段、跨盘联动、境内外基差因子与高频波段缩放单元测试。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.agents.fusion import FusionModelAgent
from src.contracts.domains.feature import FeatureSet, ModelPrediction
from src.contracts.domains.market_bar import XAUUSD_PRODUCT, KLineBar
from src.contracts.domains.model_registry import FusionBarFeatureSource
from src.contracts.domains.session import BasisReferenceBar
from src.contracts.enums.trading import HoldingPeriod, SessionFactorAblation, SessionMode
from src.repositories.market_bar import MarketBarRepository
from src.services.prediction.bar_aligned_fusion import BarAlignedFusionModel
from src.services.prediction.fusion_factors import FusionFactorBuilder


def _make_m60_xauusd_bars(
    *,
    start_utc: datetime,
    count: int,
    base_price: float = 2600.0,
    avail_delay_minutes: int = 60,
) -> list[KLineBar]:
    """构造连续 m60 国际黄金 K 线序列（带显式 available_at）。"""
    bars: list[KLineBar] = []
    price = base_price
    for i in range(count):
        ts = start_utc + timedelta(hours=i)
        drift = 0.0012 * math.sin(i * 0.25) + 0.0003 * math.cos(i * 0.11)
        o = price
        c = round(max(100.0, o * (1.0 + drift)), 4)
        h = round(max(o, c) * 1.002, 4)
        lo = round(min(o, c) * 0.998, 4)
        avail = ts + timedelta(minutes=avail_delay_minutes)
        bars.append(
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="m60",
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


def test_session_factors_strict_pit_prefix_invariance_and_point_parity() -> None:
    """多盘段与跨盘因子必须严格满足 PIT 前缀不变性、未来篡改不变性与逐点逐位一致。"""
    # 2025-01-06（周一）起覆盖 5 天 120 根小时线（冬令时）
    bars_full = _make_m60_xauusd_bars(start_utc=datetime(2025, 1, 6, 0, 0, tzinfo=UTC), count=120)
    cut = 88

    prefix_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full[:cut],
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )
    full_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )

    mutated = list(bars_full)
    for j in range(cut, len(mutated)):
        mutated[j] = mutated[j].model_copy(
            update={"open_price": 9999.0, "high_price": 10500.0, "low_price": 10.0, "close_price": 8888.0}
        )
    mutated_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        mutated,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )

    point_at_cut = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars_full[:cut]],
        available_at=[b.available_at for b in bars_full[:cut]],
        prices=[b.close_price for b in bars_full[:cut]],
        opens=[b.open_price for b in bars_full[:cut]],
        highs=[b.high_price for b in bars_full[:cut]],
        lows=[b.low_price for b in bars_full[:cut]],
        spread_pct=0.001,
        product_code=XAUUSD_PRODUCT,
        bar_interval="m60",
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )

    for key in FusionFactorBuilder.SESSION_FACTOR_NAMES:
        val = prefix_rows[cut - 1][key]
        assert val == full_rows[cut - 1][key], f"{key} 破坏前缀不变性"
        assert val == mutated_rows[cut - 1][key], f"{key} 受未来篡改影响"
        assert val == point_at_cut[key], f"{key} 序列与逐点构建不一致"


def test_completed_session_visibility_and_in_session_coverage_rules() -> None:
    """已完结盘段统计仅在窗口关闭且所有组成 K 线可见后生效；盘中统计仅用已可见 K 线并记录覆盖率。"""
    # 2025-01-06（周一，冬令时）：亚盘 00:00-08:00 UTC（8 根 m60 K 线），欧盘 08:00-16:30 UTC
    bars = _make_m60_xauusd_bars(
        start_utc=datetime(2025, 1, 6, 0, 0, tzinfo=UTC),
        count=16,
        base_price=2600.0,
        avail_delay_minutes=60,
    )
    rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )

    # idx=6: bar_time=06:00 UTC, available_at=07:00 UTC -> 仍处于亚盘盘中，当日亚盘尚未关闭
    mid_asia = rows[6]
    assert mid_asia["session_is_asia"] == 1.0
    assert mid_asia["asia_prev_ret"] is None
    assert mid_asia["asia_prev_missing"] == 1.0
    assert mid_asia["asia_prev_coverage"] == 0.0
    assert mid_asia["asia_live_ret"] is not None
    assert mid_asia["asia_live_missing"] == 0.0
    assert mid_asia["asia_live_coverage"] == round(7 / 8, 6)

    # idx=7: bar_time=07:00 UTC, available_at=08:00 UTC -> 亚盘恰好在 08:00 UTC 关闭，且 8 根 K 线全部可见
    after_asia = rows[7]
    assert after_asia["session_is_asia"] == 0.0
    assert after_asia["session_is_europe"] == 1.0
    assert after_asia["asia_prev_missing"] == 0.0
    assert after_asia["asia_prev_coverage"] == 1.0
    expected_ret = round((bars[7].close_price - bars[0].open_price) / bars[0].open_price, 6)
    assert after_asia["asia_prev_ret"] == expected_ret

    # 模拟延迟到达场景：若 06:00 UTC 的 K 线延迟到 08:15 UTC 才可见，此时 07:00 UTC 仍未到达，亚盘不可提前完结
    delayed_bars = list(bars[:7])
    delayed_bars[6] = delayed_bars[6].model_copy(update={"available_at": datetime(2025, 1, 6, 8, 15, tzinfo=UTC)})
    delayed_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        delayed_bars,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )
    assert delayed_rows[6]["asia_prev_ret"] is None
    assert delayed_rows[6]["asia_prev_missing"] == 1.0


def test_cross_session_continuation_and_reversal_signs() -> None:
    """验证跨盘延续为正、跨盘反转为负（亚盘方向 vs 欧盘已发生走势）。"""
    # 构造 2025-01-06 00:00..15:00 UTC（8 根亚盘上涨 + 8 根欧盘先涨后跌）
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    bars_cont: list[KLineBar] = []
    bars_rev: list[KLineBar] = []
    p_cont = 2600.0
    p_rev = 2600.0
    for i in range(12):
        ts = start + timedelta(hours=i)
        avail = ts + timedelta(hours=1)
        # 亚盘（0..7）统一上涨
        step_cont = 5.0 if i < 8 else 4.0
        step_rev = 5.0 if i < 8 else -4.0
        for bucket, p_cur, step in ((bars_cont, p_cont, step_cont), (bars_rev, p_rev, step_rev)):
            o = p_cur
            c = p_cur + step
            bucket.append(
                KLineBar(
                    product_code=XAUUSD_PRODUCT,
                    interval="m60",
                    source="dukascopy_bid",
                    bar_time=ts,
                    trade_date=ts.date().isoformat(),
                    open_price=o,
                    high_price=max(o, c) + 1.0,
                    low_price=min(o, c) - 1.0,
                    close_price=c,
                    collected_at=avail,
                    available_at=avail,
                )
            )
        p_cont += step_cont
        p_rev += step_rev

    rows_cont, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_cont, spread_pct=0.001, include_session_factors=True, session_mode=SessionMode.FUSED
    )
    rows_rev, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_rev, spread_pct=0.001, include_session_factors=True, session_mode=SessionMode.FUSED
    )
    # idx=10（10:00 UTC, available_at=11:00 UTC，欧盘进行中）
    cont_val = rows_cont[10]["cross_asia_to_eu_cont"]
    rev_val = rows_rev[10]["cross_asia_to_eu_cont"]
    assert cont_val is not None
    assert cont_val > 0.0
    assert rev_val is not None
    assert rev_val < 0.0


def test_basis_factors_strict_pit_unit_alignment_and_graceful_missingness() -> None:
    """境内外基差仅在同期、单位/汇率对齐且 available_at <= decision_at 时输出，否则优雅记缺。"""
    start = datetime(2025, 1, 6, 8, 0, tzinfo=UTC)
    bars = _make_m60_xauusd_bars(start_utc=start, count=4, base_price=2600.0, avail_delay_minutes=60)

    # 1. 无参考基差数据时：优雅记录 missing=1, coverage=0
    no_basis_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_mode=SessionMode.FUSED
    )
    assert no_basis_rows[-1]["basis_cny_per_g_spread"] is None
    assert no_basis_rows[-1]["basis_cny_per_g_diff"] is None
    assert no_basis_rows[-1]["basis_coverage"] == 0.0
    assert no_basis_rows[-1]["basis_missing"] == 1.0

    # 2. 同期对齐的 SGE 参考行情，但 available_at 仅对第 2 根及之后可见；另加一根缺少 fx 的记录测试拦截
    basis_bars = [
        BasisReferenceBar(
            bar_time=datetime(2025, 1, 6, 9, 30, tzinfo=UTC),
            available_at=datetime(2025, 1, 6, 10, 0, tzinfo=UTC),
            price_cny_per_g=620.0,
            fx_usdcny=7.25,
            source="sge_au9999",
        ),
        # 未来记录（available_at > 全部 bar 的 decision_at），绝不可泄漏
        BasisReferenceBar(
            bar_time=datetime(2025, 1, 6, 11, 30, tzinfo=UTC),
            available_at=datetime(2025, 1, 6, 15, 0, tzinfo=UTC),
            price_cny_per_g=999.0,
            fx_usdcny=7.25,
            source="sge_au9999",
        ),
    ]
    rows_with_basis, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
        basis_bars=basis_bars,
    )
    # idx=0: decision_at=09:00 UTC < 10:00 UTC -> 不可见
    assert rows_with_basis[0]["basis_coverage"] == 0.0
    assert rows_with_basis[0]["basis_missing"] == 1.0
    # idx=1: decision_at=10:00 UTC == 10:00 UTC -> 可见并精确计算基差
    intl_cny = bars[1].close_price * 7.25 / 31.1034768
    expected_diff = round(620.0 - intl_cny, 6)
    expected_spread = round((620.0 - intl_cny) / intl_cny, 6)
    assert rows_with_basis[1]["basis_coverage"] == 1.0
    assert rows_with_basis[1]["basis_missing"] == 0.0
    assert rows_with_basis[1]["basis_cny_per_g_diff"] == expected_diff
    assert rows_with_basis[1]["basis_cny_per_g_spread"] == expected_spread

    # 3. 缺少汇率导致无法与 XAUUSD 单位对齐 -> 优雅记缺
    unaligned_basis = [
        BasisReferenceBar(
            bar_time=datetime(2025, 1, 6, 9, 30, tzinfo=UTC),
            available_at=datetime(2025, 1, 6, 10, 0, tzinfo=UTC),
            price_cny_per_g=620.0,
            fx_usdcny=None,
            source="sge_au9999",
        )
    ]
    rows_unaligned, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
        basis_bars=unaligned_basis,
    )
    assert rows_unaligned[1]["basis_coverage"] == 0.0
    assert rows_unaligned[1]["basis_missing"] == 1.0


def test_session_factor_ablation_masks_hold_timestamps_fixed() -> None:
    """消融掩码应精确切换因子列集合，同时保持决策时点与基线列完全不变。"""
    bars = _make_m60_xauusd_bars(start_utc=datetime(2025, 1, 6, 0, 0, tzinfo=UTC), count=40)

    baseline_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_ablation=SessionFactorAblation.BASELINE
    )
    tags_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_ablation=SessionFactorAblation.SESSION_TAGS
    )
    asia_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_ablation=SessionFactorAblation.ASIA_FACTORS
    )
    drop_asia_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_ablation=SessionFactorAblation.DROP_ASIA
    )
    drop_eu_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_ablation=SessionFactorAblation.DROP_EUROPE
    )
    drop_us_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars, spread_pct=0.001, include_session_factors=True, session_ablation=SessionFactorAblation.DROP_US
    )

    assert len(baseline_rows) == len(tags_rows) == len(asia_rows) == len(drop_asia_rows) == len(bars)
    assert not any(k in baseline_rows[-1] for k in FusionFactorBuilder.SESSION_FACTOR_NAMES)
    assert all(k in tags_rows[-1] for k in FusionFactorBuilder.SESSION_TAG_NAMES)
    assert "asia_prev_ret" not in tags_rows[-1]
    assert "asia_prev_ret" in asia_rows[-1]
    assert "europe_prev_ret" not in asia_rows[-1]
    assert "asia_prev_ret" not in drop_asia_rows[-1]
    assert "cross_asia_to_eu_cont" not in drop_asia_rows[-1]
    assert "europe_prev_ret" in drop_asia_rows[-1]
    assert "europe_prev_ret" not in drop_eu_rows[-1]
    assert "us_prev_ret" not in drop_us_rows[-1]


def test_swing_factors_scale_with_bar_frequency_on_m60_and_match_point_factors() -> None:
    """高频 m60 K 线上的波段因子必须按每日 K 线根数（24）缩放窗口，并与逐点构建逐位一致。"""
    # 构造 70 天（1680 根 m60）以覆盖 60d Donchian 窗口
    bars = _make_m60_xauusd_bars(start_utc=datetime(2025, 1, 6, 0, 0, tzinfo=UTC), count=1680)
    rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_swing_factors=True,
    )
    # 第 21 根（< 1 天 = 24 根）不应产生 gap_ret_1d 或 return_1m
    assert rows[21]["gap_ret_1d"] is None
    assert rows[21]["return_1m"] is None
    # 第 24 根（满 1 天）应产生 gap_ret_1d，但仍未满 21 天（504 根）
    assert rows[24]["gap_ret_1d"] == round(bars[24].open_price / bars[0].close_price - 1.0, 6)
    assert rows[24]["return_1m"] is None
    # 第 504 根（满 21 天）应产生精确 21 天收益
    assert rows[504]["return_1m"] == round(bars[504].close_price / bars[0].close_price - 1.0, 6)
    # 第 1500 根（> 60 天 = 1440 根）全部 7 项波段因子均非空且与逐点构建一致
    cut = 1500
    point = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars[: cut + 1]],
        prices=[b.close_price for b in bars[: cut + 1]],
        opens=[b.open_price for b in bars[: cut + 1]],
        highs=[b.high_price for b in bars[: cut + 1]],
        lows=[b.low_price for b in bars[: cut + 1]],
        spread_pct=0.001,
        bar_interval="m60",
        include_swing_factors=True,
    )
    for key in FusionFactorBuilder.SWING_FACTOR_NAMES:
        assert rows[cut][key] is not None
        assert math.isfinite(rows[cut][key] or 0.0)
        assert rows[cut][key] == point[key]


def test_bar_aligned_fusion_model_session_factor_parity(tmp_path: Path) -> None:
    """BarAlignedFusionModel 应按 FusionBarFeatureSource 配置与模型特征自动透传一致的盘段因子。"""
    db_path = tmp_path / "bar_aligned_session.sqlite3"
    mb = MarketBarRepository(db_path)
    bars = _make_m60_xauusd_bars(start_utc=datetime(2025, 1, 6, 0, 0, tzinfo=UTC), count=48)
    mb.save_klines(bars)

    captured: list[dict[str, float | None]] = []

    class _StubFusionModel(FusionModelAgent):
        """记录输入因子字典的桩融合模型。"""

        def __init__(self) -> None:
            pass

        def get_model_info(self) -> dict[str, object]:
            return {"features": ["return_1d", "session_is_asia", "asia_prev_ret", "cross_asia_to_eu_cont"]}

        def predict_from_factors(
            self,
            factors: Mapping[str, float | None],
            horizon: HoldingPeriod,
            *,
            as_of: datetime | None = None,
            strict_calibration_gate: bool | None = None,
        ) -> ModelPrediction:
            del as_of, strict_calibration_gate
            captured.append(dict(factors))
            return ModelPrediction(
                model_version="stub_fusion",
                horizon=horizon,
                expected_net_return=0.001,
                net_return_lcb=0.0005,
                win_probability=0.6,
            )

    source = FusionBarFeatureSource(
        product_code=XAUUSD_PRODUCT,
        interval="m60",
        source="dukascopy_bid",
        first_bar_time=bars[0].bar_time,
        spread_pct=0.001,
        session_mode=SessionMode.FUSED,
        session_ablation=SessionFactorAblation.CROSS_SESSION_FACTORS,
    )
    aligned = BarAlignedFusionModel(
        model=_StubFusionModel(),
        market_bars=mb,
        source=source,
        hmm=None,
    )
    query_as_of = bars[30].available_at
    assert query_as_of is not None
    aligned.predict(
        FeatureSet(
            quote_id="q-session-test",
            as_of=query_as_of,
            spread_pct=0.001,
        ),
        HoldingPeriod.D1,
    )

    expected_series, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
        session_ablation=SessionFactorAblation.CROSS_SESSION_FACTORS,
    )
    assert len(captured) == 1
    assert captured[0] == expected_series[30]


def test_m15_swing_factors_scale_96_bars_per_day_and_match_point_factors() -> None:
    """高频 m15 K 线上的波段因子必须按每日 96 根缩放窗口（1m=2016 根），且与逐点构建逐位一致。"""
    start = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    count = 2100  # 超过 21 天 * 96 根 = 2016 根
    bars: list[KLineBar] = []
    price = 2600.0
    for i in range(count):
        ts = start + timedelta(minutes=15 * i)
        drift = 0.0004 * math.sin(i * 0.07) + 0.0001 * math.cos(i * 0.03)
        o = price
        c = round(max(100.0, o * (1.0 + drift)), 4)
        h = round(max(o, c) * 1.001, 4)
        lo = round(min(o, c) * 0.999, 4)
        avail = ts + timedelta(minutes=15)
        bars.append(
            KLineBar(
                product_code=XAUUSD_PRODUCT,
                interval="m15",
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

    rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_swing_factors=True,
    )
    # 满 1 天（96 根）前无 gap_ret_1d；满 21 天（2016 根）前无 return_1m
    assert rows[95]["gap_ret_1d"] is None
    assert rows[96]["gap_ret_1d"] == round(bars[96].open_price / bars[0].close_price - 1.0, 6)
    assert rows[2015]["return_1m"] is None
    assert rows[2016]["return_1m"] == round(bars[2016].close_price / bars[0].close_price - 1.0, 6)

    cut = 2050
    point = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in bars[: cut + 1]],
        prices=[b.close_price for b in bars[: cut + 1]],
        opens=[b.open_price for b in bars[: cut + 1]],
        highs=[b.high_price for b in bars[: cut + 1]],
        lows=[b.low_price for b in bars[: cut + 1]],
        spread_pct=0.001,
        bar_interval="m15",
        include_swing_factors=True,
    )
    for key in ("return_1m", "gap_ret_1d", "drawdown_20", "efficiency_ratio_10", "clv_ma5", "rsi_14"):
        assert rows[cut][key] is not None
        assert rows[cut][key] == point[key]


def test_session_factors_cross_dst_boundary_pit_invariance() -> None:
    """跨越美国夏令时切换日（2025-03-09）时，盘段因子仍保持严格 PIT 前缀不变性与抗未来篡改性。"""
    # 从 2025-03-07 00:00 UTC 连续跨越周末与 2025-03-09 纽约夏令时切换至 2025-03-11
    bars_full = _make_m60_xauusd_bars(start_utc=datetime(2025, 3, 7, 0, 0, tzinfo=UTC), count=120)
    cut = 92  # 2025-03-10 19:00 UTC（夏令时生效后的美盘时段）

    prefix_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars_full[:cut],
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )
    mutated = list(bars_full)
    for j in range(cut, len(mutated)):
        mutated[j] = mutated[j].model_copy(
            update={"open_price": 9999.0, "high_price": 10500.0, "low_price": 10.0, "close_price": 8888.0}
        )
    mutated_rows, _ = FusionFactorBuilder.build_bar_series_factors(
        mutated,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )
    for key in FusionFactorBuilder.SESSION_FACTOR_NAMES:
        assert prefix_rows[cut - 1][key] == mutated_rows[cut - 1][key], f"跨夏令时 {key} 发生未来泄漏"


def test_intraday_live_stats_exclude_future_available_at_bars() -> None:
    """盘中实时统计必须仅使用 available_at <= decision_at 的已可见 K 线，延迟到达的 K 线不可提前计入。"""
    # 2025-01-06 00:00..04:00 UTC（亚盘前 5 根 m60）
    bars = _make_m60_xauusd_bars(
        start_utc=datetime(2025, 1, 6, 0, 0, tzinfo=UTC),
        count=5,
        base_price=2600.0,
        avail_delay_minutes=60,
    )
    # 令第 2 根（02:00 UTC）延迟至 06:00 UTC 才可见，并赋予极端收盘价，验证 03:00/04:00 决策时完全不可见
    delayed = list(bars)
    delayed[2] = delayed[2].model_copy(
        update={
            "close_price": 9999.0,
            "high_price": 9999.0,
            "available_at": datetime(2025, 1, 6, 6, 0, tzinfo=UTC),
        }
    )
    # 使用逐点接口在 decision_at = 04:00 UTC（第 3 根 available_at）检验
    point = FusionFactorBuilder.build_point_factors(
        timestamps=[b.bar_time for b in delayed[:4]],
        available_at=[b.available_at for b in delayed[:4]],
        prices=[b.close_price for b in delayed[:4]],
        opens=[b.open_price for b in delayed[:4]],
        highs=[b.high_price for b in delayed[:4]],
        lows=[b.low_price for b in delayed[:4]],
        spread_pct=0.001,
        product_code=XAUUSD_PRODUCT,
        bar_interval="m60",
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
    )
    # 第 2 根延迟至 06:00 > 04:00，因此 04:00 决策时仅 3 根可见（覆盖率 3/8），且绝不受 9999.0 污染
    assert point["asia_live_coverage"] == round(3 / 8, 6)
    assert point["asia_live_ret"] is not None
    assert abs(point["asia_live_ret"]) < 0.1


def test_basis_staleness_cutoff_and_usd_oz_conversion() -> None:
    """基差参考行情超过最大陈旧阈值时应记缺，且美元盎司+汇率口径可精确换算为人民币每克。"""
    ref_usd = BasisReferenceBar(
        bar_time=datetime(2025, 1, 6, 9, 0, tzinfo=UTC),
        available_at=datetime(2025, 1, 6, 9, 5, tzinfo=UTC),
        price_usd_per_oz=2650.0,
        fx_usdcny=7.25,
        source="xauusd_ref",
    )
    expected_cny = 2650.0 * 7.25 / 31.1034768
    resolved = ref_usd.resolved_cny_per_g()
    assert resolved is not None
    assert abs(resolved - expected_cny) < 1e-6

    # 构造 2 天前的陈旧基差记录（滞后 > 86400 秒），应优雅记缺
    bars = _make_m60_xauusd_bars(start_utc=datetime(2025, 1, 8, 8, 0, tzinfo=UTC), count=2, avail_delay_minutes=60)
    stale_basis = [
        BasisReferenceBar(
            bar_time=datetime(2025, 1, 5, 8, 0, tzinfo=UTC),
            available_at=datetime(2025, 1, 5, 8, 5, tzinfo=UTC),
            price_cny_per_g=620.0,
            fx_usdcny=7.25,
            source="sge_au9999",
        )
    ]
    rows, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.001,
        include_session_factors=True,
        session_mode=SessionMode.FUSED,
        basis_bars=stale_basis,
    )
    assert rows[-1]["basis_coverage"] == 0.0
    assert rows[-1]["basis_missing"] == 1.0
    assert rows[-1]["basis_cny_per_g_spread"] is None
