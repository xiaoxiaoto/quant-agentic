"""影子账本核心业务逻辑测试。"""

import sqlite3
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from src.contracts.domains.account import OrderEvent
from src.contracts.domains.product import FeeRule
from src.contracts.enums.trading import OrderState, TradeDirection
from src.repositories.database import SQLiteDatabase
from src.repositories.runtime_state import RuntimeStateRepository
from src.services.execution.shadow_ledger import ShadowLedger


def test_shadow_ledger_initial_state() -> None:
    ledger = ShadowLedger(initial_cash=50000.0)
    snap = ledger.take_snapshot()
    assert snap.cash_available == 50000.0
    assert snap.gold_total_g == 0.0
    assert snap.cost_basis_per_g is None
    assert snap.realized_pnl == 0.0
    assert snap.unrealized_pnl == 0.0


def test_shadow_ledger_buy_success() -> None:
    # 买入 10g，价格 600 元/g，买入手续费率为 0%
    ledger = ShadowLedger(initial_cash=50000.0, fee_rule=FeeRule(buy_fee_rate=0.0))
    event = ledger.record_buy(
        client_order_id="order_buy_1",
        grams=10.0,
        price=600.0,
    )
    assert event.state == OrderState.FILLED
    assert event.direction == TradeDirection.BUY
    assert event.filled_grams == 10.0

    snap = ledger.take_snapshot()
    assert snap.gold_total_g == 10.0
    assert snap.gold_available_g == 10.0
    assert snap.cash_available == 50000.0 - 6000.0
    assert snap.cost_basis_per_g == 600.0


def test_shadow_ledger_buy_insufficient_cash() -> None:
    ledger = ShadowLedger(initial_cash=1000.0)
    with pytest.raises(ValueError, match="可用资金不足"):
        ledger.record_buy(
            client_order_id="order_fail",
            grams=10.0,
            price=600.0,
        )


def test_shadow_ledger_cost_basis_dilution() -> None:
    # 两次买入不同价格，验证加权平均持仓成本
    ledger = ShadowLedger(initial_cash=50000.0)
    ledger.record_buy("b1", grams=10.0, price=600.0)  # 6000 元
    ledger.record_buy("b2", grams=10.0, price=620.0)  # 6200 元
    snap = ledger.take_snapshot()
    assert snap.gold_total_g == 20.0
    # 加权成本 = (6000 + 6200) / 20 = 610.0
    assert snap.cost_basis_per_g == 610.0


def test_shadow_ledger_sell_success_and_realized_pnl() -> None:
    # 买入 10g @ 600，卖出 5g @ 620，卖出手续费 0.4%
    ledger = ShadowLedger(
        initial_cash=50000.0,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
    )
    ledger.record_buy("b1", grams=10.0, price=600.0)

    # 卖出 5g @ 620，毛收入 3100，手续费 3100 * 0.004 = 12.4，净收入 3087.6
    # 成本 5 * 600 = 3000，已实现盈亏 = 3087.6 - 3000 = 87.6
    event = ledger.record_sell("s1", grams=5.0, price=620.0)
    assert event.state == OrderState.FILLED
    assert event.direction == TradeDirection.SELL

    snap = ledger.take_snapshot()
    assert snap.gold_total_g == 5.0
    assert snap.cost_basis_per_g == 600.0  # 剩余部分成本单价保持 600
    assert round(snap.realized_pnl, 2) == 87.60
    assert round(snap.cash_available, 2) == 50000.0 - 6000.0 + 3087.60


def test_shadow_ledger_sell_insufficient_gold() -> None:
    ledger = ShadowLedger(initial_cash=50000.0)
    ledger.record_buy("b1", grams=5.0, price=600.0)
    with pytest.raises(ValueError, match="可用黄金克重不足"):
        ledger.record_sell("s1", grams=10.0, price=610.0)


def test_shadow_ledger_mark_to_market() -> None:
    # 持仓 10g @ 600，当前买价 610，卖出手续费 0.4%
    ledger = ShadowLedger(
        initial_cash=50000.0,
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
    )
    ledger.record_buy("b1", grams=10.0, price=600.0)

    # 重估浮盈：10 * 610 * (1 - 0.004) - 6000 = 6075.6 - 6000 = 75.60
    unrealized = ledger.mark_to_market(current_bid_price=610.0)
    assert float(unrealized) == 75.60

    total_eq = ledger.get_total_equity(current_bid_price=610.0)
    # 总资产 = 现金 44000 + 黄金市值 10 * 610 = 50100.0
    assert total_eq == 50100.0


def test_ledger_replay_validation_and_buy_fee_cost() -> None:
    ledger = ShadowLedger(initial_cash=1000.0, fee_rule=FeeRule(buy_fee_rate=0.01, sell_fee_rate=0))
    ledger.record_buy("buy", 1, 100)
    ledger.record_buy("buy", 1, 100)
    assert ledger.take_snapshot().gold_total_g == 1
    with pytest.raises(ValueError):
        ledger.record_buy("negative", -1, 100)
    with pytest.raises(ValueError):
        ledger.record_buy("buy", 2, 100)
    ledger.record_sell("sell", 1, 100)
    assert ledger.take_snapshot().realized_pnl == -1


@pytest.mark.parametrize("grams", [0.00001, 1.00001])
def test_ledger_rejects_unsupported_gold_precision(grams: float) -> None:
    ledger = ShadowLedger()
    with pytest.raises(ValueError):
        ledger.record_buy("tiny", grams, 1000)
    assert ledger.take_snapshot().gold_total_g == 0


def test_concurrent_ledger_replay_books_once() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from threading import Barrier, BrokenBarrierError
    from unittest.mock import patch

    ledger = ShadowLedger()
    barrier = Barrier(2)
    original = ledger._existing_trade

    def synchronized_lookup(
        client_order_id: str,
        direction: TradeDirection,
        grams: float,
        price: float,
        fee: Decimal,
    ) -> object:
        result = original(client_order_id, direction, grams, price, fee)
        try:
            barrier.wait(timeout=0.1)
        except BrokenBarrierError:
            pass
        return result

    with patch.object(ledger, "_existing_trade", side_effect=synchronized_lookup):
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda _: ledger.record_buy("same", 1, 100), range(2)))
    assert ledger.take_snapshot().gold_total_g == 1
    assert len(ledger.get_order_history()) == 1


def test_reset_and_seed_holdings(tmp_path: object) -> None:
    from pathlib import Path

    from src.repositories.runtime_state import RuntimeStateRepository

    db_path = Path(str(tmp_path)) / "quant-agentic.sqlite3"
    store = RuntimeStateRepository(db_path)
    ledger = ShadowLedger(initial_cash=50000.0, state_store=store)

    # 先产生一笔旧买入流水
    ledger.record_buy("old_buy_1", 2.0, 500.0)
    assert ledger.take_snapshot().gold_total_g == 2.0

    # 按京东持仓重置并初始化：CMBC 10g @ 600, ICBC 5g @ 620
    # 总成本 = 6000 + 3100 = 9100
    # 可用现金 = 100000 - 9100 = 90900
    snap = ledger.reset_and_seed_holdings(
        initial_cash=100000.0,
        holdings=[("CMBC", 10.0, 600.0), ("ICBC", 5.0, 620.0)],
    )
    assert snap.gold_total_g == 15.0
    assert snap.gold_available_g == 15.0
    assert snap.cash_available == 90900.0
    assert snap.cost_basis_per_g is not None
    assert round(snap.cost_basis_per_g, 2) == round(9100.0 / 15.0, 2)
    assert len(ledger.get_order_history()) == 2

    # 重启影子账本恢复验证：旧数据已被清空，仅保留种子持仓
    reloaded = ShadowLedger(initial_cash=100000.0, state_store=RuntimeStateRepository(db_path))
    reloaded_snap = reloaded.take_snapshot()
    assert reloaded_snap.gold_total_g == 15.0
    assert reloaded_snap.cash_available == 90900.0

    # 成本超过总资金时抛出异常
    with pytest.raises(ValueError, match="超过初始资金"):
        ledger.reset_and_seed_holdings(
            initial_cash=5000.0,
            holdings=[("CMBC", 10.0, 600.0)],
        )


def test_compute_fifo_lots() -> None:
    ledger = ShadowLedger(initial_cash=100000.0)
    # 批次 1: 买入 10g @ 500
    ledger.record_buy("buy_1", 10.0, 500.0)
    # 批次 2: 买入 5g @ 600
    ledger.record_buy("buy_2", 5.0, 600.0)
    # 批次 3: 卖出 12g @ 700 (应撮合掉全部 buy_1 的 10g，以及 buy_2 的 2g)
    ledger.record_sell("sell_1", 12.0, 700.0)

    # 重估金价 750
    res = ledger.compute_fifo_lots(reference_price=750.0)
    assert res.total_orders == 3
    assert res.open_lot_count == 1
    assert res.open_grams == 3.0
    # 剩余 3g buy_2，买入价 600，在持成本 = 1800.0
    assert res.open_position_cost == 1800.0

    items = res.items
    # 倒序排列，第一个是 sell_1
    assert items[0].client_order_id == "sell_1"
    assert items[0].lot_status == "SELL"

    # 第二个是 buy_2，状态 PARTIAL，剩余 3g，浮盈 (750 - 600) * 3 = 450.0
    assert items[1].client_order_id == "buy_2"
    assert items[1].lot_status == "PARTIAL"
    assert items[1].remaining_grams == 3.0
    assert items[1].lot_pnl == 450.0

    # 第三个是 buy_1，状态 CLOSED，剩余 0g
    assert items[2].client_order_id == "buy_1"
    assert items[2].lot_status == "CLOSED"
    assert items[2].remaining_grams == 0.0

    # 仅查看在持批次
    only_open_res = ledger.compute_fifo_lots(reference_price=750.0, only_open=True)
    assert len(only_open_res.items) == 1
    assert only_open_res.items[0].client_order_id == "buy_2"


def test_compute_fifo_lots_fee_allocation_and_pagination_bounds() -> None:
    """验证 FIFO 批次按剩余比例分摊买入手续费，并严格校验分页边界。"""
    ledger = ShadowLedger(initial_cash=100000.0, fee_rule=FeeRule(buy_fee_rate=0.01, sell_fee_rate=0.0))
    # 买入 10g @ 500，买入手续费 50.0
    ledger.record_buy("buy_fee", 10.0, 500.0)
    # 卖出 4g @ 600，剩余 6g 应分摊 30.0 手续费，在持成本 = 3000 + 30 = 3030.0
    ledger.record_sell("sell_part", 4.0, 600.0)

    res = ledger.compute_fifo_lots(reference_price=600.0, only_open=True)
    assert res.open_grams == 6.0
    assert res.open_position_cost == 3030.0
    assert res.items[0].lot_pnl == 570.0  # 6 * 600 - 3030

    # limit == 0 必须返回空列表
    assert ledger.compute_fifo_lots(limit=0).items == []

    # 负 offset / 负 limit 抛 ValueError
    with pytest.raises(ValueError, match="offset"):
        ledger.compute_fifo_lots(offset=-1)
    with pytest.raises(ValueError, match="limit"):
        ledger.compute_fifo_lots(limit=-1)


def test_reset_and_replay_orders_persists_interest_and_cost_anchor(tmp_path: Path) -> None:
    """验证重放初始化时同步生息克重与银行成本均价锚点，并在重启恢复后保持一致。"""
    repo = RuntimeStateRepository(tmp_path / "state.sqlite3")
    ledger = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    now = datetime(2026, 12, 14, 1, 0, tzinfo=UTC)
    orders = [
        OrderEvent(
            client_order_id="jd_1001",
            bank_order_id="b_1001",
            order_type="GOLD_PAY_BUY",
            direction=TradeDirection.BUY,
            requested_grams=16.0412,
            filled_grams=16.0412,
            execution_price=859.95,
            fee=0.0,
            state=OrderState.FILLED,
            bank_event_at=now,
            received_at=now,
        )
    ]

    snap = ledger.reset_and_replay_orders(
        initial_cash=100000.0,
        orders=orders,
        target_gold_g=16.0422,
        target_cost_basis=859.91,
    )
    assert snap.gold_total_g == pytest.approx(16.0422)
    assert snap.interest_credited_g == pytest.approx(0.0010)
    assert snap.cost_basis_per_g == pytest.approx(859.91)

    # 模拟进程重启，从 SQLite 恢复账本后克重、生息与成本锚点应完全一致
    restored = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    restored_snap = restored.take_snapshot()
    assert restored_snap.gold_total_g == pytest.approx(16.0422)
    assert restored_snap.interest_credited_g == pytest.approx(0.0010)
    assert restored_snap.cost_basis_per_g == pytest.approx(859.91)


def test_sync_interest_and_cost_basis_incremental_and_persisted(tmp_path: Path) -> None:
    """验证日常对账时增量同步定期生息克重与小幅成本均价尾差，且重启不丢失。"""
    repo = RuntimeStateRepository(tmp_path / "state.sqlite3")
    ledger = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    now = datetime(2026, 12, 14, 1, 0, tzinfo=UTC)
    ledger.reset_and_replay_orders(
        initial_cash=100000.0,
        orders=[
            OrderEvent(
                client_order_id="jd_2001",
                bank_order_id="b_2001",
                order_type="GOLD_PAY_BUY",
                direction=TradeDirection.BUY,
                requested_grams=16.0412,
                filled_grams=16.0412,
                execution_price=859.95,
                fee=0.0,
                state=OrderState.FILLED,
                bank_event_at=now,
                received_at=now,
            )
        ],
        target_gold_g=16.0422,
    )

    # 模拟后续定期生息增加 0.0005g，且京东均价微调至 859.88
    synced_g, cost_aligned = ledger.sync_interest_and_cost_basis(
        target_gold_g=16.0427,
        target_cost_basis=859.88,
    )
    assert synced_g == Decimal("0.0005")
    assert cost_aligned is True
    snap = ledger.take_snapshot()
    assert snap.gold_total_g == pytest.approx(16.0427)
    assert snap.interest_credited_g == pytest.approx(0.0015)
    assert snap.cost_basis_per_g == pytest.approx(859.88)

    # 重启恢复后增量生息与最新成本锚点均应保留
    restored = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    restored_snap = restored.take_snapshot()
    assert restored_snap.gold_total_g == pytest.approx(16.0427)
    assert restored_snap.interest_credited_g == pytest.approx(0.0015)
    assert restored_snap.cost_basis_per_g == pytest.approx(859.88)


def test_sync_interest_and_cost_basis_guardrails_reject_large_discrepancy() -> None:
    """验证超过安全护栏的负向克重差、大额克重差或大额均价漂移不会被静默抹平。"""
    ledger = ShadowLedger(initial_cash=100000.0)
    ledger.record_buy(client_order_id="jd_3001", grams=10.0, price=800.0, fee=0.0)

    # 负向克重差（实盘少于本地）不静默同步
    synced_g, aligned = ledger.sync_interest_and_cost_basis(target_gold_g=9.999, target_cost_basis=800.0)
    assert synced_g == Decimal("0.0")
    assert aligned is False
    assert ledger.take_snapshot().gold_total_g == pytest.approx(10.0)

    # 超出默认生息上限（0.05g）的大额增重不静默同步
    synced_g, aligned = ledger.sync_interest_and_cost_basis(target_gold_g=10.5, target_cost_basis=800.0)
    assert synced_g == Decimal("0.0")
    assert aligned is False
    assert ledger.take_snapshot().gold_total_g == pytest.approx(10.0)

    # 克重一致但均价漂移超过 1.0 元/克，不静默覆盖成本
    synced_g, aligned = ledger.sync_interest_and_cost_basis(target_gold_g=10.0, target_cost_basis=820.0)
    assert synced_g == Decimal("0.0")
    assert aligned is False
    assert ledger.take_snapshot().cost_basis_per_g == pytest.approx(800.0)


def test_restore_applies_cost_anchor_at_order_watermark_after_jd_and_local_orders(tmp_path: Path) -> None:
    """验证 jd_* 历史后叠加非 jd_* 订单再对齐成本锚点时，重启恢复不会重复加权。"""
    repo = RuntimeStateRepository(tmp_path / "state.sqlite3")
    ledger = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    now = datetime(2026, 12, 14, 1, 0, tzinfo=UTC)
    ledger.reset_and_replay_orders(
        initial_cash=100000.0,
        orders=[
            OrderEvent(
                client_order_id="jd_4001",
                bank_order_id="b_4001",
                order_type="GOLD_PAY_BUY",
                direction=TradeDirection.BUY,
                requested_grams=10.0,
                filled_grams=10.0,
                execution_price=800.0,
                fee=0.0,
                state=OrderState.FILLED,
                bank_event_at=now,
                received_at=now,
            )
        ],
        target_gold_g=10.001,
        target_cost_basis=800.1,
    )
    # 新增一笔非 jd_* 本地买入，再同步生息与成本锚点（水位应推进至 local_buy_1）
    ledger.record_buy(client_order_id="local_buy_1", grams=5.0, price=900.0, fee=0.0, timestamp=now)
    expected_before_sync = ledger.take_snapshot().cost_basis_per_g
    assert expected_before_sync is not None
    aligned_cost = round(expected_before_sync + 0.15, 4)
    synced_g, cost_aligned = ledger.sync_interest_and_cost_basis(
        target_gold_g=15.0015,
        target_cost_basis=aligned_cost,
    )
    assert synced_g == Decimal("0.0005")
    assert cost_aligned is True
    snap_before = ledger.take_snapshot()

    restored = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    snap_after = restored.take_snapshot()
    assert snap_after.gold_total_g == pytest.approx(snap_before.gold_total_g)
    assert snap_after.interest_credited_g == pytest.approx(snap_before.interest_credited_g)
    assert snap_after.cost_basis_per_g == pytest.approx(snap_before.cost_basis_per_g)


def test_restore_does_not_overwrite_subsequent_buy_or_reentry_cost_with_stale_anchor(tmp_path: Path) -> None:
    """验证无 jd_* 前缀时，对齐锚点后新增买入以及清仓再买入的成本重启后不被旧锚点抹平。"""
    repo = RuntimeStateRepository(tmp_path / "state.sqlite3")
    ledger = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    now = datetime(2026, 12, 14, 2, 0, tzinfo=UTC)

    ledger.record_buy(client_order_id="local_1", grams=10.0, price=800.0, fee=0.0, timestamp=now)
    _, aligned = ledger.sync_interest_and_cost_basis(target_gold_g=10.0, target_cost_basis=800.5)
    assert aligned is True

    # 对齐之后继续买入，重启后成本应基于 800.5 与新买入价加权，而非被 800.5 覆盖
    ledger.record_buy(client_order_id="local_2", grams=10.0, price=900.0, fee=0.0, timestamp=now)
    snap_after_add = ledger.take_snapshot()
    assert snap_after_add.cost_basis_per_g == pytest.approx(850.25)

    restored_after_add = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    assert restored_after_add.take_snapshot().cost_basis_per_g == pytest.approx(850.25)

    # 全部清仓后重新建仓，重启后持仓成本应为新建仓价 950.0，且已实现盈亏一致
    ledger.record_sell(client_order_id="local_sell_all", grams=20.0, price=860.0, fee=0.0, timestamp=now)
    assert ledger._cost_basis_anchor is None
    ledger.record_buy(client_order_id="local_reentry", grams=5.0, price=950.0, fee=0.0, timestamp=now)
    snap_reentry = ledger.take_snapshot()
    assert snap_reentry.cost_basis_per_g == pytest.approx(950.0)

    restored_reentry = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    restored_snap = restored_reentry.take_snapshot()
    assert restored_snap.cost_basis_per_g == pytest.approx(950.0)
    assert restored_snap.realized_pnl == pytest.approx(snap_reentry.realized_pnl)


def test_sync_interest_without_cost_alignment_preserves_dilution_across_restart(tmp_path: Path) -> None:
    """验证同步生息稀释成本但未对齐银行均价时，重启后保留稀释结果而不还原旧锚点。"""
    repo = RuntimeStateRepository(tmp_path / "state.sqlite3")
    ledger = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    now = datetime(2026, 12, 14, 3, 0, tzinfo=UTC)

    ledger.record_buy(client_order_id="local_1", grams=10.0, price=800.0, fee=0.0, timestamp=now)
    _, aligned = ledger.sync_interest_and_cost_basis(target_gold_g=10.0, target_cost_basis=800.5)
    assert aligned is True

    # 仅同步生息（target_cost_basis=None），成本应从 800.5 稀释至 10 * 800.5 / 10.005
    synced_g, cost_aligned = ledger.sync_interest_and_cost_basis(target_gold_g=10.005, target_cost_basis=None)
    assert synced_g == Decimal("0.0050")
    assert cost_aligned is False
    expected_diluted = 10.0 * 800.5 / 10.005
    assert ledger.take_snapshot().cost_basis_per_g == pytest.approx(expected_diluted)

    restored = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    restored_snap = restored.take_snapshot()
    assert restored_snap.gold_total_g == pytest.approx(10.005)
    assert restored_snap.cost_basis_per_g == pytest.approx(expected_diluted)


def test_legacy_ledger_meta_table_migration_reads_and_persists_cost_basis_anchor(tmp_path: Path) -> None:
    """验证旧版缺少 cost_basis_anchor 列的 ledger_meta 表经自动迁移后可正常读写并恢复成本锚点。"""
    db_path = tmp_path / "legacy_state.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE ledger_meta (
                scope TEXT PRIMARY KEY,
                initial_cash TEXT NOT NULL,
                interest_adjust_g TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO ledger_meta (scope, initial_cash, interest_adjust_g, updated_at)
            VALUES ('live', '100000.0', '0.0010', '2026-12-14T00:00:00.000000Z')
            """
        )
        conn.execute("PRAGMA user_version = 1")
        conn.commit()

    # 打开旧库时自动升级 schema 至最新版本，补齐 cost_basis_anchor 与 anchor_order_id 列
    repo = RuntimeStateRepository(db_path)
    assert SQLiteDatabase.get_schema_version(repo._engine) == 3

    loaded_meta = repo.load_ledger_meta(scope="live")
    assert loaded_meta == (Decimal("100000.0"), Decimal("0.0010"), None, None)

    # 迁移后的账本应保留旧生息克重，并可正常写入与重启恢复 cost_basis_anchor
    now = datetime(2026, 12, 14, 4, 0, tzinfo=UTC)
    ledger = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    assert ledger.take_snapshot().interest_credited_g == pytest.approx(0.0010)

    ledger.record_buy(client_order_id="jd_legacy_1", grams=10.0, price=800.0, fee=0.0, timestamp=now)
    synced_g, cost_aligned = ledger.sync_interest_and_cost_basis(
        target_gold_g=10.0015,
        target_cost_basis=800.12,
    )
    assert synced_g == Decimal("0.0005")
    assert cost_aligned is True

    updated_meta = repo.load_ledger_meta(scope="live")
    assert updated_meta == (Decimal("100000.0"), Decimal("0.0015"), Decimal("800.12"), "jd_legacy_1")

    restored = ShadowLedger(initial_cash=100000.0, state_store=repo, scope="live")
    restored_snap = restored.take_snapshot()
    assert restored_snap.gold_total_g == pytest.approx(10.0015)
    assert restored_snap.interest_credited_g == pytest.approx(0.0015)
    assert restored_snap.cost_basis_per_g == pytest.approx(800.12)
