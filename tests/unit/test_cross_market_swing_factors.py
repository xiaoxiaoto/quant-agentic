"""跨市场基差与分数阶差分中短线因子的 PIT 防泄漏、陈旧度容错与融合构建单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.contracts.domains.market_bar import KLineBar
from src.services.prediction.cross_market_factors import CrossMarketSwingFactorEngine
from src.services.prediction.fusion_factors import FusionFactorBuilder


def _make_sample_bars(count: int = 80) -> list[KLineBar]:
    base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    for idx in range(count):
        bt = base + timedelta(days=idx)
        avail = bt + timedelta(hours=15, minutes=30)
        price = 500.0 + idx * 0.8 + (idx % 5) * 0.3
        bars.append(
            KLineBar(
                product_code="SGE-Au99.99",
                interval="day",
                source="fx678_gold",
                bar_time=bt,
                trade_date=bt.strftime("%Y-%m-%d"),
                available_at=avail,
                collected_at=avail,
                open_price=price - 0.5,
                high_price=price + 1.0,
                low_price=price - 1.0,
                close_price=price,
                volume=1000.0,
            )
        )
    return bars


def _make_aux_series(count: int = 80) -> dict[str, list[tuple[datetime, float]]]:
    base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    out: dict[str, list[tuple[datetime, float]]] = {
        "WG-XAUUSD": [],
        "COMEX-GC": [],
        "SHFE-AU0": [],
        "SGE-Au(T+D)": [],
        "MACRO-USDCNY": [],
        "MACRO-US10Y": [],
        "MACRO-DXY": [],
    }
    for idx in range(count):
        avail_dom = base + timedelta(days=idx, hours=15, minutes=30)
        avail_intl = base + timedelta(days=idx, hours=12)
        out["WG-XAUUSD"].append((avail_intl, 2100.0 + idx * 2.5))
        out["COMEX-GC"].append((avail_intl, 2112.0 + idx * 2.55))
        out["SHFE-AU0"].append((avail_dom, 502.0 + idx * 0.82))
        out["SGE-Au(T+D)"].append((avail_dom, 500.5 + idx * 0.805))
        out["MACRO-USDCNY"].append((avail_intl, 7.15 + idx * 0.001))
        out["MACRO-US10Y"].append((avail_intl, 4.10 + (idx % 7) * 0.03))
        out["MACRO-DXY"].append((avail_intl, 103.0 + (idx % 9) * 0.15))
    return out


def test_cross_market_factors_strict_pit_no_future_leakage() -> None:
    """修改未来辅助序列（available_at > decision_at）不得影响当前及此前任意因子值。"""
    bars = _make_sample_bars(80)
    aux_orig = _make_aux_series(80)
    aux_mutated = {k: list(v) for k, v in aux_orig.items()}

    cutoff_idx = 65
    for key in aux_mutated:
        aux_mutated[key] = [(ts, val * 10.0 if i > cutoff_idx else val) for i, (ts, val) in enumerate(aux_mutated[key])]

    feats_orig, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.002,
        include_swing_factors=True,
        include_cross_market_factors=True,
        cross_market_series=aux_orig,
    )
    feats_mut, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.002,
        include_swing_factors=True,
        include_cross_market_factors=True,
        cross_market_series=aux_mutated,
    )

    for idx in range(cutoff_idx + 1):
        for name in CrossMarketSwingFactorEngine.FACTOR_NAMES:
            assert feats_orig[idx][name] == feats_mut[idx][name], f"PIT 泄漏：{name} at idx={idx}"

    # 窗口预热后 8 维因子均应产出有限数值
    for name in CrossMarketSwingFactorEngine.FACTOR_NAMES:
        assert feats_orig[cutoff_idx][name] is not None


def test_cross_market_factors_staleness_and_missing_fallback() -> None:
    """辅助序列缺失或超过陈旧度上限时仅对应因子退化为 None，不影响其他因子与默认关闭行为。"""
    bars = _make_sample_bars(70)
    aux = _make_aux_series(70)
    # 模拟 MACRO-DXY 彻底缺失、COMEX-GC 停更超过 7 天
    aux.pop("MACRO-DXY")
    aux["COMEX-GC"] = aux["COMEX-GC"][:10]

    rows = CrossMarketSwingFactorEngine.build_series_factors(
        timestamps=[b.bar_time for b in bars],
        available_at=[b.available_at for b in bars],
        closes=[float(b.close_price) for b in bars],
        cross_market_series=aux,
    )
    last = rows[-1]
    assert last["dxy_fd"] is None
    assert last["efp_pct"] is None
    assert last["td_spot_basis"] is not None
    assert last["us10y_fd"] is not None

    # 默认关闭开关时不得注入跨市场因子键
    default_feats, _ = FusionFactorBuilder.build_bar_series_factors(
        bars,
        spread_pct=0.002,
        include_swing_factors=True,
    )
    for name in CrossMarketSwingFactorEngine.FACTOR_NAMES:
        assert name not in default_feats[-1]
