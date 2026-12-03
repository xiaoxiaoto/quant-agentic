"""Stage 1 黄金联合预测模型 PIT 防泄漏、物理独立标签与采样配额单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.contracts.domains.gold_unified import SeriesCoverageItem
from src.contracts.domains.market_bar import KLineBar
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.gold_unified import GoldUnifiedRepository
from src.services.gold_unified.snapshot_builder import GoldUnifiedSnapshotBuilder


def _make_bar(
    *,
    bar_time: datetime,
    close: float,
    interval: str = "m60",
    source: str = "dukascopy_bid",
    product_code: str = "WG-XAUUSD",
    available_at: datetime | None = None,
) -> KLineBar:
    return KLineBar(
        product_code=product_code,
        interval=interval,
        source=source,  # type: ignore[arg-type]
        bar_time=bar_time,
        trade_date=bar_time.strftime("%Y-%m-%d"),
        open_price=close * 0.999,
        high_price=close * 1.002,
        low_price=close * 0.997,
        close_price=close,
        collected_at=bar_time + timedelta(hours=1),
        available_at=available_at,
    )


def test_pit_filter_blocks_future_unclosed_and_posthoc_revised_bars() -> None:
    """严格拦截未来柱、未收盘柱（bar_time <= decision_at < bar_end_at）与事后修订柱。"""
    decision_at = datetime(2026, 6, 1, 10, 30, tzinfo=UTC)
    closed_bar = _make_bar(bar_time=datetime(2026, 6, 1, 9, 0, tzinfo=UTC), close=2400.0, interval="m60")
    unclosed_bar = _make_bar(bar_time=datetime(2026, 6, 1, 10, 0, tzinfo=UTC), close=2405.0, interval="m60")
    future_bar = _make_bar(bar_time=datetime(2026, 6, 1, 11, 0, tzinfo=UTC), close=2410.0, interval="m60")
    revised_bar = _make_bar(
        bar_time=datetime(2026, 6, 1, 8, 0, tzinfo=UTC),
        close=2395.0,
        interval="m60",
        available_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
    )

    visible = GoldUnifiedSnapshotBuilder.filter_pit_visible(
        [closed_bar, unclosed_bar, future_bar, revised_bar],
        decision_at,
    )
    assert [bar.bar_time for bar in visible] == [closed_bar.bar_time]


def test_source_priority_dedupe_records_selected_source() -> None:
    """同一时刻多来源按明确优先级去重并记录选中来源。"""
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    bar_low = _make_bar(bar_time=t0, close=2401.0, source="histdata_bid")
    bar_high = _make_bar(bar_time=t0, close=2400.0, source="dukascopy_bid")

    deduped, selected = GoldUnifiedSnapshotBuilder.dedupe_by_source_priority([bar_low, bar_high])
    assert len(deduped) == 1
    assert deduped[0].source == "dukascopy_bid"
    assert selected[t0] == "dukascopy_bid"


def test_five_freq_sampling_plan_caps_high_freq_and_sets_stride() -> None:
    """五周期采样配额对 m1/m5 施加单周期上限与步长去重叠，防止淹没低频。"""
    items = [
        SeriesCoverageItem(
            instrument_id="XAUUSD",
            product_code="WG-XAUUSD",
            interval="m1",
            source="dukascopy_bid",
            raw_count=1_000_000,
            clean_count=1_000_000,
            included=True,
        ),
        SeriesCoverageItem(
            instrument_id="XAUUSD",
            product_code="WG-XAUUSD",
            interval="m5",
            source="dukascopy_bid",
            raw_count=200_000,
            clean_count=200_000,
            included=True,
        ),
        SeriesCoverageItem(
            instrument_id="XAUUSD",
            product_code="WG-XAUUSD",
            interval="m15",
            source="dukascopy_bid",
            raw_count=67_000,
            clean_count=67_000,
            included=True,
        ),
        SeriesCoverageItem(
            instrument_id="XAUUSD",
            product_code="WG-XAUUSD",
            interval="m60",
            source="dukascopy_bid",
            raw_count=16_000,
            clean_count=16_000,
            included=True,
        ),
        SeriesCoverageItem(
            instrument_id="SGE_AU9999",
            product_code="SGE-Au99.99",
            interval="day",
            source="sge_daily",
            raw_count=2_394,
            clean_count=2_394,
            included=True,
        ),
    ]
    planned = GoldUnifiedSnapshotBuilder.compute_sampling_plan(items, max_freq_share=0.35)
    by_freq = {item.interval: item for item in planned}
    assert by_freq["m1"].stride >= 30
    assert by_freq["m5"].stride >= 6
    assert by_freq["m1"].sampling_weight <= 0.350001
    assert by_freq["day"].sampling_weight > 0.05
    assert abs(sum(item.sampling_weight for item in planned) - 1.0) < 1e-4


def test_physically_separated_features_and_labels_with_purge_query(tmp_path: Path) -> None:
    """验证特征快照不含标签、标签独立落库并严格按 label_mature_at 过滤跨边界样本。"""
    base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    bid_bars = [_make_bar(bar_time=base + timedelta(hours=i), close=2400.0 + i * 0.5) for i in range(60)]
    ask_bars = [
        _make_bar(bar_time=base + timedelta(hours=i), close=2400.5 + i * 0.5, source="dukascopy_ask") for i in range(60)
    ]
    features, labels = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bid_bars,
        ask_bars=ask_bars,
        horizons=(HoldingPeriod.H1, HoldingPeriod.D1),
        fee_rule=FeeRule(buy_fee_rate=0.0002, sell_fee_rate=0.0002),
        min_warmup=20,
    )
    assert features
    assert labels
    assert "label_net_return" not in features[0].model_dump()
    assert all(lbl.label_kind == "executable_net_return" for lbl in labels)
    assert all(lbl.label_mature_at > lbl.decision_at for lbl in labels)

    repo = GoldUnifiedRepository(tmp_path / "stage1.sqlite3")
    written = repo.save_labels(labels)
    assert written == len(labels)

    cutoff = base + timedelta(hours=35)
    matured = repo.query_matured_labels(
        instrument_id="XAUUSD",
        horizon=HoldingPeriod.H1,
        label_version="gold_label_v1",
        cutoff_at=cutoff,
    )
    assert matured
    assert all(item.label_mature_at <= cutoff for item in matured)

    coverage = GoldUnifiedSnapshotBuilder.build_coverage_matrix(
        {("XAUUSD", "WG-XAUUSD", "m60", "dukascopy_bid"): bid_bars},
        as_of_cutoff=base + timedelta(hours=65),
        executable_coverage_by_instrument={"XAUUSD": 1.0},
    )
    manifest = GoldUnifiedSnapshotBuilder.save_snapshot_atomic(
        tmp_path / "snapshots" / coverage.snapshot_id,
        coverage=coverage,
        features=features,
        labels=labels,
    )
    assert manifest.feature_count == len(features)
    assert manifest.label_count == len(labels)
    assert (tmp_path / "snapshots" / coverage.snapshot_id / "features.jsonl").is_file()
    assert (tmp_path / "snapshots" / coverage.snapshot_id / "labels.jsonl").is_file()


def test_late_high_priority_target_and_aux_do_not_mutate_prior_pit_snapshot() -> None:
    """迟到的高优先级目标柱与辅助柱不得挤掉决策时刻已可见的低优先级版本。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    target_bars = [
        _make_bar(
            bar_time=base + timedelta(days=i),
            close=2400.0 + i * 2.0,
            interval="day",
            source="histdata_bid",
            available_at=base + timedelta(days=i + 1),
        )
        for i in range(25)
    ]
    aux_bars = [
        _make_bar(
            bar_time=base + timedelta(days=i),
            close=100.0 + i * 0.5,
            interval="day",
            source="histdata_bid",
            product_code="SGE-Au99.99",
            available_at=base + timedelta(days=i + 1),
        )
        for i in range(25)
    ]

    snaps_before, _ = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=target_bars,
        auxiliary_series={"sge": aux_bars},
        horizons=(HoldingPeriod.D1,),
        min_warmup=20,
    )
    target_decision = base + timedelta(days=23)
    snap_before = next(s for s in snaps_before if s.decision_at == target_decision)

    # 为第 22 根目标柱与辅助柱注入 3 天后才可见的高优先级修订版
    late_target = _make_bar(
        bar_time=base + timedelta(days=22),
        close=2600.0,
        interval="day",
        source="dukascopy_bid",
        available_at=base + timedelta(days=26),
    )
    late_aux = _make_bar(
        bar_time=base + timedelta(days=22),
        close=150.0,
        interval="day",
        source="dukascopy_bid",
        product_code="SGE-Au99.99",
        available_at=base + timedelta(days=26),
    )
    snaps_after, _ = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=[*target_bars, late_target],
        auxiliary_series={"sge": [*aux_bars, late_aux]},
        horizons=(HoldingPeriod.D1,),
        min_warmup=20,
    )
    snap_after = next(s for s in snaps_after if s.decision_at == target_decision)

    assert snap_after.selected_sources["target"] == "histdata_bid"
    assert snap_after.selected_sources["sge"] == "histdata_bid"
    assert snap_after.features == snap_before.features
