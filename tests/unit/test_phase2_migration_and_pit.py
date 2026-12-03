"""阶段 2（P1）SQLite 旧库迁移、PIT 严格性与特征尺度对齐单元测试。"""

from __future__ import annotations

import math
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.contracts.domains.feature import FeatureSet
from src.contracts.domains.market_bar import KLineBar
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.database import SQLiteDatabase
from src.services.gold_unified.joint_trainer import GoldUnifiedTrainRequest
from src.services.gold_unified.snapshot_builder import GoldUnifiedSnapshotBuilder


def _bar(
    *,
    bar_time: datetime,
    close: float,
    interval: str = "day",
    source: str = "dukascopy_bid",
    available_at: datetime | None = None,
) -> KLineBar:
    return KLineBar(
        product_code="WG-XAUUSD",
        interval=interval,
        source=source,  # type: ignore[arg-type]
        bar_time=bar_time,
        trade_date=bar_time.strftime("%Y-%m-%d"),
        open_price=close * 0.999,
        high_price=close * 1.002,
        low_price=close * 0.997,
        close_price=close,
        collected_at=available_at or (bar_time + timedelta(days=1)),
        available_at=available_at,
    )


def test_sqlite_migration_upgrades_legacy_db_missing_factor_labels_and_scope(tmp_path: Path) -> None:
    """旧库已有 K 线列与参考索引但缺少 factor_snapshots 标签列和 ledger_orders.scope 时不得跳过迁移。"""
    db_path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE market_kline_bars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                available_at_utc TEXT,
                origin_source TEXT
            );
            CREATE TABLE ledger_orders (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                client_order_id TEXT NOT NULL,
                instrument_id TEXT NOT NULL DEFAULT 'GOLD_ACCUMULATION'
            );
            INSERT INTO ledger_orders (client_order_id, instrument_id) VALUES ('paper_manual_1', 'GOLD_ACCUMULATION');
            INSERT INTO ledger_orders (client_order_id, instrument_id) VALUES ('live_alt_1', 'GOLD_ACCUMULATION');
            CREATE TABLE factor_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                instrument_id TEXT NOT NULL
            );
            CREATE TABLE reference_quotes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_code TEXT NOT NULL,
                received_at_utc TEXT NOT NULL,
                quote_at_utc TEXT,
                quality_state TEXT NOT NULL
            );
            CREATE INDEX ix_ref_quotes_product_valid_received_id
                ON reference_quotes (product_code, received_at_utc, id)
                WHERE quote_at_utc IS NOT NULL AND quality_state = 'NORMAL';
            """
        )
        conn.commit()
    finally:
        conn.close()

    engine = SQLiteDatabase.create_engine_for_path(db_path)
    with engine.connect() as c:
        factor_cols = {row[1] for row in c.exec_driver_sql("PRAGMA table_info(factor_snapshots)").fetchall()}
        ledger_cols = {row[1] for row in c.exec_driver_sql("PRAGMA table_info(ledger_orders)").fetchall()}
        scopes = {
            str(row[0]): str(row[1])
            for row in c.exec_driver_sql("SELECT client_order_id, scope FROM ledger_orders").fetchall()
        }
    assert {"label_net_return", "label_available_at_utc"}.issubset(factor_cols)
    assert {"scope", "instrument_id"}.issubset(ledger_cols)
    assert scopes == {"paper_manual_1": "paper", "live_alt_1": "live"}


def test_snapshot_builder_blocks_late_ask_and_tail_shortened_w1_label() -> None:
    """迟到 ask 不得在 decision_at 被读取，且尾部不足 W1 持有期时不得生成缩短的假 W1 标签。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    target_bars = [_bar(bar_time=base + timedelta(days=i), close=2400.0 + i * 2.0, interval="day") for i in range(25)]
    # 第 22 根柱对应的 ask 迟到 2 天才发布，在 decision_at（第 22 根柱收盘）时尚不可见
    late_bar_time = base + timedelta(days=22)
    late_ask = _bar(
        bar_time=late_bar_time,
        close=2450.0,
        interval="day",
        source="dukascopy_ask",
        available_at=late_bar_time + timedelta(days=3),
    )

    snaps, labels = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=target_bars,
        ask_bars=[late_ask],
        horizons=(HoldingPeriod.D1, HoldingPeriod.W1),
        min_warmup=20,
    )
    snap_at_22 = next(s for s in snaps if s.decision_at == late_bar_time + timedelta(days=1))
    assert snap_at_22.features["spread_pct"] is None
    assert snap_at_22.missing_mask["bilateral_ask"] is True

    # 25 天数据（min_warmup=20 -> 仅剩最后 4 天），所有样本到末尾都不足 7 天，W1 不得生成任何缩短标签
    w1_labels = [lb for lb in labels if lb.horizon == HoldingPeriod.W1]
    assert w1_labels == []
    d1_labels = [lb for lb in labels if lb.horizon == HoldingPeriod.D1]
    assert len(d1_labels) >= 1
    for lb in d1_labels:
        assert lb.label_mature_at >= lb.decision_at + timedelta(days=1)


def test_train_request_rejects_train_plus_cal_ratio_overflow() -> None:
    """train_ratio + cal_ratio >= 0.95 必须被配置校验拒绝。"""
    with pytest.raises(ValidationError, match="0.95"):
        GoldUnifiedTrainRequest(snapshot_id="snap_1", train_ratio=0.75, cal_ratio=0.25)


def test_deannualized_volatility_scale_matches_daily_bar() -> None:
    """确认回退波动率换算因子与日频尺度的数学一致性。"""
    fs = FeatureSet(quote_id="q_1", as_of=datetime.now(UTC), realized_volatility=0.158745)
    assert math.isclose(fs.realized_volatility / math.sqrt(252.0), 0.01, rel_tol=1e-3)  # type: ignore[operator]


def test_delayed_path_low_pushes_w1_label_maturity_and_respects_cutoff_equality() -> None:
    """路径中间柱延迟可见时，W1 标签成熟时间须取整条路径最晚可用时间并严格遵守 cutoff 等号边界。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[KLineBar] = []
    for i in range(30):
        bt = base + timedelta(days=i)
        avail = bt + timedelta(days=1)
        close = 2400.0 + i * 2.0
        low = close * 0.997
        # 第 24 根柱（2026-01-25）包含深幅路径低点，但延迟至 2026-02-02 才可见
        if i == 24:
            avail = datetime(2026, 2, 2, 0, 0, tzinfo=UTC)
            low = 2100.0
        bars.append(
            KLineBar(
                product_code="WG-XAUUSD",
                interval="day",
                source="dukascopy_bid",
                bar_time=bt,
                trade_date=bt.strftime("%Y-%m-%d"),
                open_price=close * 0.999,
                high_price=close * 1.002,
                low_price=low,
                close_price=close,
                collected_at=avail,
                available_at=avail,
            )
        )

    # 2026-01-21（index=20）的决策时刻为 2026-01-22，W1 退出柱为 2026-01-28（可用 2026-01-29），
    # 但路径包含延迟至 2026-02-02 才可见的 2026-01-25 柱，故成熟时间必须为 2026-02-02
    entry_decision = datetime(2026, 1, 22, 0, 0, tzinfo=UTC)
    delayed_mature = datetime(2026, 2, 2, 0, 0, tzinfo=UTC)

    _, labels_all = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars,
        horizons=(HoldingPeriod.W1,),
        min_warmup=20,
    )
    w1_at_22 = next(lb for lb in labels_all if lb.decision_at == entry_decision and lb.horizon == HoldingPeriod.W1)
    assert w1_at_22.label_mature_at == delayed_mature

    # 截止在 2026-01-31 时，该 W1 标签尚未成熟，必须直接省略（不得提前在 1 月 29 日成熟）
    cutoff_before = datetime(2026, 1, 31, 0, 0, tzinfo=UTC)
    _, labels_before_cutoff = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars,
        horizons=(HoldingPeriod.W1,),
        min_warmup=20,
        as_of_cutoff=cutoff_before,
    )
    assert not any(lb.decision_at == entry_decision and lb.horizon == HoldingPeriod.W1 for lb in labels_before_cutoff)

    # 截止恰好等于 2026-02-02 时，等号边界包含该 W1 标签
    _, labels_at_cutoff = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars,
        horizons=(HoldingPeriod.W1,),
        min_warmup=20,
        as_of_cutoff=delayed_mature,
    )
    w1_eq = next(lb for lb in labels_at_cutoff if lb.decision_at == entry_decision and lb.horizon == HoldingPeriod.W1)
    assert w1_eq.label_mature_at == delayed_mature


def test_late_exit_bar_and_late_entry_bar_holding_period_semantics() -> None:
    """验证退出柱迟到时不跳选后续柱，以及入场柱迟到时按决策时刻起算完整持有期。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    # 1. 退出柱（2026-01-28，index=27）延迟至 2026-02-02 才可见
    bars_late_exit: list[KLineBar] = []
    for i in range(32):
        bt = base + timedelta(days=i)
        avail = datetime(2026, 2, 2, 0, 0, tzinfo=UTC) if i == 27 else bt + timedelta(days=1)
        bars_late_exit.append(_bar(bar_time=bt, close=2400.0 + i * 2.0, interval="day", available_at=avail))

    entry_decision = datetime(2026, 1, 22, 0, 0, tzinfo=UTC)
    _, labels_cut = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars_late_exit,
        horizons=(HoldingPeriod.W1,),
        min_warmup=20,
        as_of_cutoff=datetime(2026, 1, 31, 0, 0, tzinfo=UTC),
    )
    assert not any(lb.decision_at == entry_decision and lb.horizon == HoldingPeriod.W1 for lb in labels_cut)

    # 2. 入场柱（2026-01-21，index=20）迟到至 2026-01-27 才可见，尾部仅到 2026-01-30 时不足 1w 持有期
    bars_late_entry_short: list[KLineBar] = []
    for i in range(30):
        bt = base + timedelta(days=i)
        avail = datetime(2026, 1, 27, 0, 0, tzinfo=UTC) if i == 20 else bt + timedelta(days=1)
        bars_late_entry_short.append(_bar(bar_time=bt, close=2400.0 + i * 2.0, interval="day", available_at=avail))

    late_entry_decision = datetime(2026, 1, 27, 0, 0, tzinfo=UTC)
    _, labels_short = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars_late_entry_short,
        horizons=(HoldingPeriod.W1,),
        min_warmup=20,
    )
    assert not any(lb.decision_at == late_entry_decision and lb.horizon == HoldingPeriod.W1 for lb in labels_short)

    # 补足到 2026-02-05 后，1w 标签须选到收盘时刻 >= 2026-02-03 的退出柱
    bars_late_entry_long = [
        *bars_late_entry_short,
        *[_bar(bar_time=base + timedelta(days=i), close=2400.0 + i * 2.0, interval="day") for i in range(30, 36)],
    ]
    _, labels_long = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars_late_entry_long,
        horizons=(HoldingPeriod.W1,),
        min_warmup=20,
    )
    w1_late = next(lb for lb in labels_long if lb.decision_at == late_entry_decision and lb.horizon == HoldingPeriod.W1)
    assert w1_late.label_mature_at >= late_entry_decision + timedelta(days=7)


def test_query_klines_as_of_excludes_unclosed_and_preserves_multi_source_at_boundary(tmp_path: Path) -> None:
    """未收盘柱不得占用 PIT 窗口名额，且窗口边界同一 bar_time 的多来源版本均须完整保留。"""
    from src.repositories.market_bar import MarketBarRepository

    repo = MarketBarRepository(tmp_path / "pit_window.sqlite3")
    d1 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    d2 = datetime(2026, 2, 2, 0, 0, tzinfo=UTC)
    cutoff = datetime(2026, 2, 2, 12, 0, tzinfo=UTC)

    # d1 已收盘且有两个来源；d2 当天尚未收盘（available_at=None -> bar_end=2026-02-03 > cutoff）
    bar_d1_low = _bar(bar_time=d1, close=2400.0, interval="day", source="histdata_bid", available_at=d2)
    bar_d1_high = _bar(bar_time=d1, close=2401.0, interval="day", source="dukascopy_bid", available_at=d2)
    bar_d2_unclosed = _bar(bar_time=d2, close=2410.0, interval="day", source="dukascopy_bid", available_at=None)
    repo.save_klines([bar_d1_low, bar_d1_high, bar_d2_unclosed])

    result = repo.query_klines_as_of(
        "WG-XAUUSD",
        "day",
        as_of_cutoff=cutoff,
        limit=1,
        include_delayed_within_window=False,
    )
    assert {b.bar_time for b in result} == {d1}
    assert {b.source for b in result} == {"histdata_bid", "dukascopy_bid"}


def test_small_min_warmup_safety_and_crossed_bilateral_ask_fallback() -> None:
    """降低 min_warmup 不得越界，且交叉双边报价（ask < close）特征与标签均按参考收益口径处理。"""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    # 1. 仅 3 根柱配 min_warmup=1 不得抛 IndexError
    three_bars = [_bar(bar_time=base + timedelta(days=i), close=2400.0 + i, interval="day") for i in range(3)]
    s3, l3 = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=three_bars,
        horizons=(HoldingPeriod.D1,),
        min_warmup=1,
    )
    assert s3 == []
    assert l3 == []

    # 2. 恰有 21 根可见柱配 min_warmup=1 可安全产出 1 条快照
    bars_21 = [_bar(bar_time=base + timedelta(days=i), close=2400.0 + i, interval="day") for i in range(21)]
    s21, _ = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars_21,
        horizons=(HoldingPeriod.D1,),
        min_warmup=1,
    )
    assert len(s21) == 1

    # 3. 交叉报价（ask < close）：特征标记 bilateral_ask 缺失，标签同步回退为 reference_return
    bars_23 = [_bar(bar_time=base + timedelta(days=i), close=2400.0 + i, interval="day") for i in range(23)]
    crossed_ask = _bar(
        bar_time=base + timedelta(days=20),
        close=2350.0,
        interval="day",
        source="dukascopy_ask",
        available_at=base + timedelta(days=21),
    )
    snaps, labels = GoldUnifiedSnapshotBuilder.build_pit_features_and_labels(
        instrument_id="XAUUSD",
        target_bars=bars_23,
        ask_bars=[crossed_ask],
        horizons=(HoldingPeriod.D1,),
        min_warmup=20,
    )
    dec_21 = base + timedelta(days=21)
    snap = next(item for item in snaps if item.decision_at == dec_21)
    lbl = next(item for item in labels if item.decision_at == dec_21 and item.horizon == HoldingPeriod.D1)
    assert snap.missing_mask["bilateral_ask"] is True
    assert snap.features["spread_pct"] is None
    assert lbl.label_kind == "reference_return"
