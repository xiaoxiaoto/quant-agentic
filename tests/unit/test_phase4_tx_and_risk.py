"""阶段 4（P1）事务一致性、模拟盘请求幂等与组合敞口风控接入单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.configs.settings import Settings
from src.contracts.domains.alert import AlertPayload
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import (
    DataQualityState,
    DecisionAction,
    HoldingPeriod,
    PositionState,
    RiskState,
    TradeDirection,
)
from src.repositories.runtime_state import RuntimeStateRepository
from src.runtime.dependencies import RuntimeDependencies
from src.services.decision.position_state_machine import PositionStateMachine


def test_position_state_machine_does_not_mutate_memory_when_db_write_fails() -> None:
    """数据库持久化失败时，持仓状态机不得提前修改内存状态。"""
    failing_store = MagicMock()
    failing_store.list_position_states.return_value = []
    failing_store.upsert_position_state.side_effect = RuntimeError("disk full")

    sm = PositionStateMachine(state_store=failing_store)
    with pytest.raises(RuntimeError, match="disk full"):
        sm.get_state("CZBANK_GOLD")
    assert "CZBANK_GOLD" not in sm._states


def test_paper_submit_local_order_is_idempotent_with_client_order_id(tmp_path: Path) -> None:
    """相同 client_order_id 重试本地模拟盘下单时必须幂等返回且不得重复记账。"""
    now = datetime.now(UTC)
    settings = Settings(
        data_dir=str(tmp_path),
        predictor_backend="heuristic",
        timesfm_enabled=False,
        news_enabled=False,
    )
    rt = RuntimeDependencies(settings)
    quote = QuoteRaw(
        quote_id="q_paper_1",
        source_id="TEST",
        product_code="GOLD_ACCUMULATION",
        bid_price=799.0,
        ask_price=801.0,
        quote_at=now,
        received_at=now,
        available_at=now,
        is_tradable=True,
        is_synthetic=False,
        quality_state=DataQualityState.NORMAL,
    )

    order1, fill1 = rt.paper.submit_local_order(
        direction=TradeDirection.BUY,
        grams=2.0,
        product_code="GOLD_ACCUMULATION",
        quote=quote,
        as_of=now,
        client_order_id="req_idem_001",
    )
    assert fill1.is_filled is True

    order2, fill2 = rt.paper.submit_local_order(
        direction=TradeDirection.BUY,
        grams=2.0,
        product_code="GOLD_ACCUMULATION",
        quote=quote,
        as_of=now + timedelta(seconds=1),
        client_order_id="req_idem_001",
    )
    assert order2.client_order_id == order1.client_order_id
    assert fill2.filled_grams == pytest.approx(2.0)
    assert len(rt.paper_ledger.get_order_history()) == 1
    assert rt.paper_ledger.take_snapshot(now + timedelta(seconds=2)).gold_total_g == pytest.approx(2.0)


def test_atomic_alert_and_control_state_persists_both_in_single_transaction(tmp_path: Path) -> None:
    """提醒与冷却时间在同一事务中原子落盘，重启后可同时恢复。"""
    now = datetime.now(UTC)
    store = RuntimeStateRepository(tmp_path / "state.sqlite3")
    alert = AlertPayload(
        alert_id="alt_atomic_1",
        decision_id="dec_atomic_1",
        created_at=now,
        expires_at=now + timedelta(minutes=15),
        action=DecisionAction.BUY,
        suggested_grams=1.0,
        current_bid_price=799.0,
        current_ask_price=801.0,
        spread=2.0,
        break_even_price=803.0,
        net_exit_loss_cny=4.0,
        horizon_primary=HoldingPeriod.W1,
    )
    store.save_alert_and_control_state(
        alert,
        RiskState.NORMAL,
        False,
        last_signal_at=now,
    )
    loaded_alerts = store.load_alerts(limit=10)
    assert [a.alert_id for a in loaded_alerts] == ["alt_atomic_1"]
    assert store.load_last_signal_at() == now


def test_position_state_machine_normal_transition_persists_to_sqlite(tmp_path: Path) -> None:
    """正常状态流转落盘后重启可完整恢复。"""
    store = RuntimeStateRepository(tmp_path / "sm.sqlite3")
    sm1 = PositionStateMachine(state_store=store)
    sm1.begin_entry("CZBANK_GOLD", source_freq="m60", entry_horizon=HoldingPeriod.W1)
    sm1.confirm_entry_filled("CZBANK_GOLD")

    sm2 = PositionStateMachine(state_store=store)
    assert sm2.get_state("CZBANK_GOLD").state == PositionState.LONG
