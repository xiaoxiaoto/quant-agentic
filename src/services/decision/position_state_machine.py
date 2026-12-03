"""按标的持久化的统一持仓状态机服务，防止多周期并发重复下单。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from threading import RLock

from src.commons.logging import LogManager
from src.contracts.domains.position_state import PositionStateRecord
from src.contracts.enums.trading import HoldingPeriod, PositionState
from src.repositories.runtime_state import RuntimeStateRepository

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class PositionStateMachine:
    """管理每个标的唯一持仓生命周期与重启恢复状态。"""

    def __init__(
        self,
        *,
        state_store: RuntimeStateRepository | None = None,
        cooldown_seconds: float = 0.0,
    ) -> None:
        self._state_store = state_store
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._lock = RLock()
        self._states: dict[str, PositionStateRecord] = {}
        if self._state_store is not None:
            for item in self._state_store.list_position_states():
                self._states[item.instrument_id] = item

    @staticmethod
    def _now(as_of: datetime | None = None) -> datetime:
        if as_of is None:
            return datetime.now(UTC)
        return as_of.astimezone(UTC) if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)

    def _save(self, record: PositionStateRecord) -> PositionStateRecord:
        if self._state_store is not None:
            self._state_store.upsert_position_state(record)
        self._states[record.instrument_id] = record
        return record.model_copy(deep=True)

    def get_state(self, instrument_id: str, *, as_of: datetime | None = None) -> PositionStateRecord:
        """获取指定标的当前持仓状态；冷却期到期时自动流转回 FLAT。"""
        now = self._now(as_of)
        with self._lock:
            record = self._states.get(instrument_id)
            if record is None:
                record = PositionStateRecord(instrument_id=instrument_id, state=PositionState.FLAT, updated_at=now)
                return self._save(record)
            if (
                record.state == PositionState.COOLDOWN
                and record.cooldown_until is not None
                and now >= self._now(record.cooldown_until)
            ):
                record = PositionStateRecord(
                    instrument_id=instrument_id,
                    state=PositionState.FLAT,
                    entry_reason="COOLDOWN_EXPIRED",
                    updated_at=now,
                )
                return self._save(record)
            return record.model_copy(deep=True)

    def can_open_position(self, instrument_id: str, *, as_of: datetime | None = None) -> tuple[bool, str]:
        """判断当前状态是否允许发起新开仓（仅 FLAT 允许，严格阻断多周期并发重复下单）。"""
        rec = self.get_state(instrument_id, as_of=as_of)
        if rec.state == PositionState.FLAT:
            return True, "OK"
        return False, f"POSITION_STATE_BLOCKS_ENTRY_{rec.state.value}"

    def begin_entry(
        self,
        instrument_id: str,
        *,
        source_freq: str,
        entry_horizon: HoldingPeriod,
        reason: str = "",
        as_of: datetime | None = None,
    ) -> PositionStateRecord:
        """原子占用开仓在途状态（FLAT -> ENTRY_PENDING），防止并发重复提交。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            if current.state != PositionState.FLAT:
                raise ValueError(f"标的 {instrument_id} 当前状态为 {current.state.value}，禁止发起新开仓")
            return self._save(
                PositionStateRecord(
                    instrument_id=instrument_id,
                    state=PositionState.ENTRY_PENDING,
                    source_freq=source_freq,
                    entry_horizon=entry_horizon,
                    entry_reason=reason,
                    updated_at=now,
                )
            )

    def confirm_entry_filled(self, instrument_id: str, *, as_of: datetime | None = None) -> PositionStateRecord:
        """确认开仓成交（ENTRY_PENDING -> LONG）。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            if current.state != PositionState.ENTRY_PENDING:
                raise ValueError(f"标的 {instrument_id} 当前状态为 {current.state.value}，无法确认开仓成交")
            return self._save(current.model_copy(update={"state": PositionState.LONG, "updated_at": now}))

    def abort_entry(
        self,
        instrument_id: str,
        *,
        reason: str = "ENTRY_ABORTED",
        as_of: datetime | None = None,
    ) -> PositionStateRecord:
        """开仓撤单或拒单回退至空仓（ENTRY_PENDING -> FLAT）。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            if current.state != PositionState.ENTRY_PENDING:
                raise ValueError(f"标的 {instrument_id} 当前状态为 {current.state.value}，无法回退开仓")
            return self._save(
                PositionStateRecord(
                    instrument_id=instrument_id,
                    state=PositionState.FLAT,
                    entry_reason=reason,
                    updated_at=now,
                )
            )

    def begin_exit(
        self,
        instrument_id: str,
        *,
        reason: str = "EXIT_SIGNAL",
        as_of: datetime | None = None,
    ) -> PositionStateRecord:
        """发起平仓或减仓（LONG / HALTED -> EXIT_PENDING）。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            if current.state not in (PositionState.LONG, PositionState.HALTED):
                raise ValueError(f"标的 {instrument_id} 当前状态为 {current.state.value}，无法发起平仓")
            return self._save(
                current.model_copy(
                    update={"state": PositionState.EXIT_PENDING, "entry_reason": reason, "updated_at": now}
                )
            )

    def confirm_exit_filled(
        self,
        instrument_id: str,
        *,
        remaining_grams: float = 0.0,
        as_of: datetime | None = None,
    ) -> PositionStateRecord:
        """确认平仓回报：仍有余仓回 LONG，全部平仓则按冷却配置流转至 COOLDOWN 或 FLAT。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            if current.state != PositionState.EXIT_PENDING:
                raise ValueError(f"标的 {instrument_id} 当前状态为 {current.state.value}，无法确认平仓成交")
            if remaining_grams > 1e-8:
                return self._save(current.model_copy(update={"state": PositionState.LONG, "updated_at": now}))
            if self._cooldown_seconds > 0.0:
                return self._save(
                    PositionStateRecord(
                        instrument_id=instrument_id,
                        state=PositionState.COOLDOWN,
                        entry_reason="FULL_EXIT_COOLDOWN",
                        cooldown_until=now + timedelta(seconds=self._cooldown_seconds),
                        updated_at=now,
                    )
                )
            return self._save(
                PositionStateRecord(
                    instrument_id=instrument_id,
                    state=PositionState.FLAT,
                    entry_reason="FULL_EXIT_FLAT",
                    updated_at=now,
                )
            )

    def halt(
        self, instrument_id: str, *, reason: str = "CIRCUIT_BREAKER", as_of: datetime | None = None
    ) -> PositionStateRecord:
        """熔断暂停指定标的（允许后续风险强平退出，禁止新开仓）。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            return self._save(
                current.model_copy(update={"state": PositionState.HALTED, "entry_reason": reason, "updated_at": now})
            )

    def resume_to_flat(
        self, instrument_id: str, *, has_position: bool = False, as_of: datetime | None = None
    ) -> PositionStateRecord:
        """人工复核后解除熔断状态（仅无持仓时允许恢复至 FLAT，有持仓恢复至 LONG）。"""
        now = self._now(as_of)
        with self._lock:
            current = self.get_state(instrument_id, as_of=now)
            target = PositionState.LONG if has_position else PositionState.FLAT
            return self._save(
                current.model_copy(update={"state": target, "entry_reason": "MANUAL_RESUME", "updated_at": now})
            )
