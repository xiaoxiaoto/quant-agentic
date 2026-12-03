"""纯 SQLite PIT 因子仓储防泄漏与多标的注册测试。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.contracts.domains.feature import FactorSnapshot
from src.contracts.enums.trading import HoldingPeriod
from src.repositories.factor_store import FactorStoreRepository
from src.repositories.product import ProductRepository


def test_factor_store_strict_pit_filtering(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    store = FactorStoreRepository(db_path)
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)
    t2 = t0 + timedelta(hours=2)

    s_past = FactorSnapshot(
        instrument_id="CZBANK_GOLD",
        bar_freq="60m",
        as_of=t0,
        available_at=t0,
        horizon=HoldingPeriod.D1,
        model_version="fusion_v1",
        is_oof=False,
        factors={"timesfm_ret": 0.004, "kronos_mfe": 0.008},
    )
    # 业务时间为 t1，但实际可用时间延迟到 t2（未来到达），在 t1 时刻不得被查到
    s_delayed = FactorSnapshot(
        instrument_id="CZBANK_GOLD",
        bar_freq="60m",
        as_of=t1,
        available_at=t2,
        horizon=HoldingPeriod.D1,
        model_version="fusion_v1",
        is_oof=False,
        factors={"timesfm_ret": 0.099, "kronos_mfe": 0.12},
    )
    assert store.upsert_batch([s_past, s_delayed]) == 2

    at_t1 = store.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=t1,
        bar_freq="60m",
        horizon=HoldingPeriod.D1,
        model_version="fusion_v1",
        is_oof=False,
    )
    assert at_t1 is not None
    assert at_t1.as_of == t0
    assert at_t1.factors["timesfm_ret"] == 0.004

    at_t2 = store.get_latest_as_of(
        instrument_id="CZBANK_GOLD",
        as_of=t2,
        bar_freq="60m",
        horizon=HoldingPeriod.D1,
        model_version="fusion_v1",
        is_oof=False,
    )
    assert at_t2 is not None
    assert at_t2.as_of == t1
    assert at_t2.factors["timesfm_ret"] == 0.099


def test_product_repository_multi_instrument_and_sqlite_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "products.sqlite3"
    repo = ProductRepository(database_path=db_path)
    products = set(repo.list_products())
    assert {"GOLD_ACCUMULATION", "CZBANK_GOLD", "SGE_AU9999", "XAUUSD"}.issubset(products)
    assert repo.resolve_canonical_id("GOLD_ACCUMULATION") == "CZBANK_GOLD"

    cz = repo.get_product_config("CZBANK_GOLD")
    assert cz is not None
    assert cz.fee_rule.sell_fee_rate == 0.004
    assert cz.execution_enabled is False

    updated = cz.model_copy(update={"config_version": "v4.2_custom", "verified_with_bank": True})
    repo.register_product_config(updated)

    reloaded = ProductRepository(database_path=db_path)
    loaded_cz = reloaded.get_product_config("CZBANK_GOLD")
    assert loaded_cz is not None
    assert loaded_cz.config_version == "v4.2_custom"
    assert loaded_cz.verified_with_bank is True
