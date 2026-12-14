"""架构优化客观验收测试：共享 SQLite 引擎、版本化迁移、原子模型热切换、子容器与回测-模拟一致性。"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.configs.settings import Settings
from src.contracts.domains.execution import RFQRequest
from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState, HoldingPeriod, TradeDirection
from src.repositories.database import SQLiteDatabase
from src.repositories.market_bar import MarketBarRepository
from src.repositories.product import ProductRepository
from src.repositories.quote import QuoteRepository
from src.repositories.runtime_state import RuntimeStateRepository
from src.runtime.dependencies import RuntimeDependencies
from src.runtime.model_serving import ModelServingRouter
from src.services.execution.rfq_execution import RFQExecutionEngine
from src.services.execution.shadow_ledger import ShadowLedger
from src.services.market.cost_calculator import CostCalculator


class _StubModel:
    """用于并发快照一致性测试的轻量桩模型。"""

    def __init__(self, version: str) -> None:
        self.version = version

    def predict(self, _features: Any, _horizon: HoldingPeriod) -> float:
        return 0.01

    def predict_quantile(self, _features: Any, _horizon: HoldingPeriod, _quantile: float) -> float:
        return 0.01

    def get_model_info(self) -> dict[str, object]:
        return {"model_version": self.version}


class _StubHMM:
    """用于 HMM 热切换快照测试的轻量桩代理。"""

    def __init__(self, tag: str) -> None:
        self.tag = tag


def test_shared_sqlite_engine_per_path_and_inode_invalidation(tmp_path: Path) -> None:
    """同一 SQLite 文件被多个仓储打开时必须复用同一共享 Engine，文件重建后自动失效缓存。"""
    db_path = tmp_path / "shared.sqlite3"
    state_repo = RuntimeStateRepository(db_path)
    product_repo = ProductRepository(database_path=db_path)
    quote_repo = QuoteRepository(storage_dir=tmp_path, database_path=db_path)
    bar_repo = MarketBarRepository(db_path)

    engine = state_repo._engine
    assert product_repo._engine is engine
    assert quote_repo._engine is engine
    assert bar_repo._engine is engine
    assert SQLiteDatabase.get_schema_version(engine) == 3

    # 删除并重建同名数据库文件，应检测到 inode 变化并重建新 Engine
    db_path.unlink()
    rebuilt_engine = SQLiteDatabase.create_engine_for_path(db_path)
    assert rebuilt_engine is not engine
    assert SQLiteDatabase.get_schema_version(rebuilt_engine) == 3


def test_runtime_dependencies_subcontainers_share_single_engine_and_guard_paths(tmp_path: Path) -> None:
    """RuntimeDependencies 通过 CoreDataContainer 共享单 Engine，并通过 RuntimePathGuard 拦截路径穿越。"""
    settings = Settings.model_construct(data_dir=str(tmp_path), timesfm_enabled=False, news_enabled=False)
    runtime = RuntimeDependencies(settings)

    engines = {
        id(runtime.data.state_store._engine),
        id(runtime.data.products._engine),
        id(runtime.data.factor_store._engine),
        id(runtime.data.model_registry_repo._engine),
        id(runtime.data.quotes._engine),
        id(runtime.data.reference_quotes._engine),
        id(runtime.data.market_bars._engine),
        id(runtime.data.jd_collection._engine),
        id(runtime.data.gold_unified_repo._engine),
    }
    assert len(engines) == 1
    assert runtime.serving_snapshot().generation >= 0

    with pytest.raises(ValueError, match="数据目录"):
        runtime.resolve_data_path("../../etc/passwd")


def test_model_serving_router_atomic_snapshots_under_concurrent_swaps() -> None:
    """并发热切换与回滚期间，无锁读取的 ModelServingSnapshot 保持不可变、代次单调且无撕裂。"""
    initial = _StubModel("v0")
    router = ModelServingRouter(
        primary_instrument_id="GOLD_ACCUMULATION",
        primary_model=initial,  # type: ignore[arg-type]
        primary_hmm=None,
        instrument_models={"GOLD_ACCUMULATION": initial},  # type: ignore[dict-item]
    )
    stop = threading.Event()
    errors: list[str] = []

    def _reader() -> None:
        last_gen = -1
        while not stop.is_set():
            snap = router.snapshot()
            if snap.generation < last_gen:
                errors.append(f"generation regressed: {snap.generation} < {last_gen}")
                return
            last_gen = snap.generation
            if snap.primary_model is not snap.get_predictor("GOLD_ACCUMULATION"):
                errors.append("primary_model and instrument_models['GOLD_ACCUMULATION'] torn")
                return
            with pytest.raises(TypeError):
                snap.instrument_models["MUTATE"] = initial  # type: ignore[index, assignment]

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    try:
        base_snap = router.snapshot()
        for idx in range(1, 201):
            m = _StubModel(f"v{idx}")
            s1 = router.swap_predictor("GOLD_ACCUMULATION", m)  # type: ignore[arg-type]
            assert s1.primary_model is m
            assert s1.get_predictor("GOLD_ACCUMULATION") is m
            if idx % 20 == 0:
                s2 = router.restore(base_snap)
                assert s2.primary_model is initial
                assert s2.generation > s1.generation
    finally:
        stop.set()
        reader.join(timeout=2.0)

    assert not errors


def test_model_serving_router_swap_hmm_lifecycle() -> None:
    """验证 ModelServingRouter.swap_hmm 的切换、重置默认非空 HMM 清空 model_id、置空与回滚行为。"""
    initial_model = _StubModel("v0")
    default_hmm = _StubHMM("default")
    trained_hmm = _StubHMM("trained-v1")
    secondary_hmm = _StubHMM("xau-v1")
    router = ModelServingRouter(
        primary_instrument_id="GOLD_ACCUMULATION",
        primary_model=initial_model,  # type: ignore[arg-type]
        primary_hmm=default_hmm,  # type: ignore[arg-type]
        instrument_models={"GOLD_ACCUMULATION": initial_model},  # type: ignore[dict-item]
        instrument_hmms={"GOLD_ACCUMULATION": default_hmm},  # type: ignore[dict-item]
    )

    # 1. 主标的切换到已训练 HMM 并绑定 model_id
    snap_trained = router.swap_hmm(
        "GOLD_ACCUMULATION",
        trained_hmm,  # type: ignore[arg-type]
        model_id="hmm-gold-v1",
    )
    assert snap_trained.generation == 1
    assert snap_trained.primary_hmm is trained_hmm
    assert snap_trained.get_hmm("GOLD_ACCUMULATION") is trained_hmm
    assert snap_trained.get_hmm_id("GOLD_ACCUMULATION") == "hmm-gold-v1"
    with pytest.raises(TypeError):
        snap_trained.instrument_hmms["MUTATE"] = default_hmm  # type: ignore[index, assignment]
    with pytest.raises(TypeError):
        snap_trained.instrument_hmm_ids["MUTATE"] = "bad"  # type: ignore[index, assignment]

    # 2. 非主标的切换 HMM 不应覆盖主标的 primary_hmm
    snap_secondary = router.swap_hmm(
        "XAU_USD",
        secondary_hmm,  # type: ignore[arg-type]
        model_id="hmm-xau-v1",
    )
    assert snap_secondary.generation == 2
    assert snap_secondary.primary_hmm is trained_hmm
    assert snap_secondary.get_hmm("XAU_USD") is secondary_hmm
    assert snap_secondary.get_hmm_id("XAU_USD") == "hmm-xau-v1"

    # 3. 主标的重置为默认非空 HMM 且 model_id=None，必须清空旧的 model_id
    snap_reset_default = router.swap_hmm(
        "GOLD_ACCUMULATION",
        default_hmm,  # type: ignore[arg-type]
        model_id=None,
    )
    assert snap_reset_default.generation == 3
    assert snap_reset_default.primary_hmm is default_hmm
    assert snap_reset_default.get_hmm("GOLD_ACCUMULATION") is default_hmm
    assert snap_reset_default.get_hmm_id("GOLD_ACCUMULATION") is None
    assert snap_reset_default.get_hmm("XAU_USD") is secondary_hmm
    assert snap_reset_default.get_hmm_id("XAU_USD") == "hmm-xau-v1"

    # 4. 置空主标的 HMM，primary_hmm 与路由项均应清空
    snap_cleared_primary = router.swap_hmm("GOLD_ACCUMULATION", None, model_id=None)
    assert snap_cleared_primary.generation == 4
    assert snap_cleared_primary.primary_hmm is None
    assert snap_cleared_primary.get_hmm("GOLD_ACCUMULATION") is None
    assert snap_cleared_primary.get_hmm_id("GOLD_ACCUMULATION") is None

    # 5. 置空非主标的 HMM，同时清除其 model_id
    snap_cleared_secondary = router.swap_hmm("XAU_USD", None)
    assert snap_cleared_secondary.generation == 5
    assert snap_cleared_secondary.get_hmm("XAU_USD") is None
    assert snap_cleared_secondary.get_hmm_id("XAU_USD") is None
    assert snap_cleared_secondary.primary_hmm is None

    # 6. 回滚到已训练快照，代次继续递增且主标的 HMM 与 model_id 恢复一致
    snap_restored = router.restore(snap_trained)
    assert snap_restored.generation == 6
    assert snap_restored.primary_hmm is trained_hmm
    assert snap_restored.get_hmm("GOLD_ACCUMULATION") is trained_hmm
    assert snap_restored.get_hmm_id("GOLD_ACCUMULATION") == "hmm-gold-v1"
    assert snap_restored.get_hmm("XAU_USD") is None


def test_backtest_and_paper_ledger_execution_parity(tmp_path: Path) -> None:
    """同一报价与买卖信号经由 RFQExecutionEngine + ShadowLedger 执行，与 CostCalculator 净值口径零偏差。"""
    fee_rule = FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004)
    calc = CostCalculator(fee_rule)
    rfq = RFQExecutionEngine(fee_rule=fee_rule)

    state_store = RuntimeStateRepository(tmp_path / "parity.sqlite3")
    backtest_ledger = ShadowLedger(initial_cash=100_000.0, fee_rule=fee_rule)
    paper_ledger = ShadowLedger(initial_cash=100_000.0, fee_rule=fee_rule, state_store=state_store, scope="paper")

    t0 = datetime(2026, 11, 18, 2, 0, tzinfo=UTC)
    q_buy = QuoteRaw(
        quote_id="q-buy",
        source_id="parity",
        product_code="CMBC-JCJ",
        bid_price=600.0,
        ask_price=600.8,
        quote_at=t0,
        received_at=t0,
        available_at=t0,
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )
    q_sell = QuoteRaw(
        quote_id="q-sell",
        source_id="parity",
        product_code="CMBC-JCJ",
        bid_price=608.5,
        ask_price=609.3,
        quote_at=t0 + timedelta(days=1),
        received_at=t0 + timedelta(days=1),
        available_at=t0 + timedelta(days=1),
        is_tradable=True,
        quality_state=DataQualityState.NORMAL,
    )

    buy_req = RFQRequest(
        request_id="req-buy",
        direction=TradeDirection.BUY,
        grams=10.0,
        decision_time=t0,
        eligible_at=t0,
    )
    sell_req = RFQRequest(
        request_id="req-sell",
        direction=TradeDirection.SELL,
        grams=10.0,
        decision_time=q_sell.quote_at,
        eligible_at=q_sell.quote_at,
    )
    buy_fill = rfq.simulate_execution(buy_req, [q_buy])
    sell_fill = rfq.simulate_execution(sell_req, [q_sell])
    assert buy_fill.filled_price is not None
    assert buy_fill.filled_at is not None
    assert sell_fill.filled_price is not None
    assert sell_fill.filled_at is not None

    for ledger in (backtest_ledger, paper_ledger):
        ledger.record_buy("parity-buy-1", buy_fill.filled_grams, buy_fill.filled_price, timestamp=buy_fill.filled_at)
        ledger.record_sell(
            "parity-sell-1", sell_fill.filled_grams, sell_fill.filled_price, timestamp=sell_fill.filled_at
        )

    bt_snap = backtest_ledger.take_snapshot(as_of=q_sell.quote_at)
    pp_snap = paper_ledger.take_snapshot(as_of=q_sell.quote_at)
    bt_equity = backtest_ledger.get_net_realizable_equity(q_sell.bid_price)
    pp_equity = paper_ledger.get_net_realizable_equity(q_sell.bid_price)

    expected_buy_out, _ = calc.entry_cash_out_exact(10.0, buy_fill.filled_price)
    expected_sell_in, _ = calc.exit_cash_in_exact(10.0, sell_fill.filled_price)
    expected_cash = calc.round_cash(100_000.0 - expected_buy_out + expected_sell_in)

    assert bt_snap.cash_available == pp_snap.cash_available == expected_cash
    assert bt_snap.gold_total_g == pp_snap.gold_total_g == 0.0
    assert bt_equity == pp_equity == expected_cash
    assert bt_snap.realized_pnl == pp_snap.realized_pnl == calc.round_cash(expected_sell_in - expected_buy_out)
