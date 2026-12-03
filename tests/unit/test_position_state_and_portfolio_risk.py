"""统一持仓状态机防并发重复下单、重启恢复、多周期仲裁与组合黄金敞口风控测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.contracts.domains.feature import ModelPrediction
from src.contracts.enums.trading import HoldingPeriod, PositionState
from src.repositories.runtime_state import RuntimeStateRepository
from src.services.decision.position_state_machine import PositionStateMachine
from src.services.prediction.multi_window import MultiWindowFusion
from src.services.risk.risk_engine import RiskEngine


def test_position_state_machine_prevents_duplicate_entry_and_persists(tmp_path: Path) -> None:
    store = RuntimeStateRepository(tmp_path / "state.sqlite3")
    sm = PositionStateMachine(state_store=store, cooldown_seconds=300.0)
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)

    ok, _ = sm.can_open_position("CZBANK_GOLD", as_of=t0)
    assert ok is True
    sm.begin_entry("CZBANK_GOLD", source_freq="60m", entry_horizon=HoldingPeriod.D1, as_of=t0)

    # 另一个周期并发请求开仓必须被阻断
    ok2, reason = sm.can_open_position("CZBANK_GOLD", as_of=t0)
    assert ok2 is False
    assert "ENTRY_PENDING" in reason
    with pytest.raises(ValueError, match="禁止发起新开仓"):
        sm.begin_entry("CZBANK_GOLD", source_freq="15m", entry_horizon=HoldingPeriod.H4, as_of=t0)

    sm.confirm_entry_filled("CZBANK_GOLD", as_of=t0 + timedelta(seconds=5))

    # 模拟服务重启，从 SQLite 恢复状态仍为 LONG
    restarted = PositionStateMachine(state_store=store, cooldown_seconds=300.0)
    assert restarted.get_state("CZBANK_GOLD", as_of=t0 + timedelta(minutes=1)).state == PositionState.LONG

    restarted.begin_exit("CZBANK_GOLD", as_of=t0 + timedelta(minutes=10))
    after_exit = restarted.confirm_exit_filled("CZBANK_GOLD", remaining_grams=0.0, as_of=t0 + timedelta(minutes=11))
    assert after_exit.state == PositionState.COOLDOWN

    # 冷却期满后自动流转回 FLAT
    after_cool = restarted.get_state("CZBANK_GOLD", as_of=t0 + timedelta(minutes=17))
    assert after_cool.state == PositionState.FLAT


def test_multi_window_arbitration_and_portfolio_exposure_gate() -> None:
    fusion = MultiWindowFusion(is_enabled=True)
    preds = {
        HoldingPeriod.D1: ModelPrediction(
            horizon=HoldingPeriod.D1,
            expected_net_return=0.008,
            net_return_lcb=0.002,
            win_probability=0.62,
            uncertainty=0.004,
        ),
        HoldingPeriod.W1: ModelPrediction(
            horizon=HoldingPeriod.W1,
            expected_net_return=0.012,
            net_return_lcb=0.007,
            win_probability=0.70,
            uncertainty=0.003,
        ),
    }
    best_h, _, score = fusion.arbitrate_candidates(preds)
    assert best_h == HoldingPeriod.W1
    assert score > 0.0

    # 组合总黄金敞口：已有 50,000 CNY + 拟新增 15,000 CNY / 总权益 100,000 CNY = 65% > 60% -> 拒单
    allowed, ratio, reason = RiskEngine.check_portfolio_exposure(
        instrument_exposures_cny={"CZBANK_GOLD": 30000.0, "SGE_AU9999": 20000.0},
        proposed_delta_cny=15000.0,
        total_equity_cny=100000.0,
        max_gold_exposure_pct=0.60,
    )
    assert allowed is False
    assert ratio == 0.65
    assert reason == "PORTFOLIO_GOLD_EXPOSURE_LIMIT_BREACHED"
