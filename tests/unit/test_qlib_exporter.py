"""Qlib 本地 SQLite 数据导出与外部目录校验单元测试。"""

import gc
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from src.contracts.domains.product import FeeRule
from src.contracts.domains.quote import QuoteRaw
from src.contracts.enums.trading import DataQualityState
from src.contracts.exceptions import QlibDatasetError
from src.contracts.schemas.qlib import QlibExportRequest
from src.repositories.quote import QuoteRepository
from src.services.market.session_calendar import SessionCalendar
from src.services.qlib.dataset_builder import QlibDatasetBuilder


def _make_quote(idx: int, dt: datetime, price: float) -> QuoteRaw:
    return QuoteRaw(
        quote_id=f"q_{idx}",
        source_id="CMBC",
        product_code="GOLD_ACCUMULATION",
        bid_price=round(price - 0.5, 4),
        ask_price=round(price + 0.5, 4),
        quote_at=dt,
        received_at=dt,
        available_at=dt,
        is_tradable=True,
        is_synthetic=False,
        payload_hash=f"hash_{idx}",
        quality_state=DataQualityState.NORMAL,
    )


def test_export_quotes_to_qlib_bin_and_filter_weekend(tmp_path: Path) -> None:
    """双边报价导出应生成标准小端 float32 bin 文件，并在 1h 频过滤周末休市柱。"""
    repo = QuoteRepository(storage_dir=tmp_path / "quotes", database_path=tmp_path / "test.sqlite3")
    # 2026-11-23 为周一 UTC 02:00（北京时间 10:00，交易时段）
    monday = datetime(2026, 11, 23, 2, 0, tzinfo=UTC)
    # 2026-11-22 为周日 UTC 02:00（北京时间 10:00，休市时段）
    sunday = datetime(2026, 11, 22, 2, 0, tzinfo=UTC)

    repo.save_quote(_make_quote(0, sunday, 600.0))
    for i in range(5):
        repo.save_quote(_make_quote(i + 1, monday + timedelta(hours=i), 610.0 + i * 2.0))

    exporter = QlibDatasetBuilder(
        quotes=repo,
        calendar=SessionCalendar(),
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
    )
    out_dir = tmp_path / "qlib_out"
    report = exporter.export_local_dataset(
        QlibExportRequest(source_mode="quotes", instruments=["GOLD_ACCUMULATION"], freq="1h"),
        target_dir=out_dir,
    )

    assert report.manifest.calendar_count == 5
    assert report.manifest.instruments == ["GOLD_ACCUMULATION"]
    assert "bid" in report.manifest.fields
    assert "ask" in report.manifest.fields
    assert (out_dir / "calendars" / "60min.txt").exists()
    assert (out_dir / "instruments" / "all.txt").exists()

    close_bin = out_dir / "features" / "gold_accumulation" / "close.60min.bin"
    arr = np.fromfile(close_bin, dtype="<f")
    assert arr[0] == pytest.approx(0.0)
    assert len(arr) == 6
    assert arr[1] == pytest.approx(610.0, rel=1e-4)
    assert arr[-1] == pytest.approx(618.0, rel=1e-4)

    inspected = exporter.inspect_dataset(out_dir, source_type="local_sqlite")
    assert inspected is not None
    assert inspected.calendar_count == 5


def test_inspect_external_qlib_directory(tmp_path: Path) -> None:
    """外部标准 Qlib 目录无 dataset_manifest.json 时仍应能正确解析日历、标的与字段。"""
    ext_dir = tmp_path / "cn_data"
    (ext_dir / "calendars").mkdir(parents=True)
    (ext_dir / "instruments").mkdir(parents=True)
    (ext_dir / "features" / "sh518880").mkdir(parents=True)
    (ext_dir / "calendars" / "day.txt").write_text("2026-01-02\n2026-01-03\n", encoding="utf-8")
    (ext_dir / "instruments" / "all.txt").write_text("SH518880\t2026-01-02\t2026-01-03\n", encoding="utf-8")
    np.array([0.0, 5.1, 5.2], dtype="<f").tofile(ext_dir / "features" / "sh518880" / "close.day.bin")

    repo = QuoteRepository(storage_dir=tmp_path / "quotes", database_path=tmp_path / "test.sqlite3")
    exporter = QlibDatasetBuilder(quotes=repo, calendar=SessionCalendar())
    manifest = exporter.inspect_dataset(ext_dir, source_type="external_qlib")

    assert manifest is not None
    assert manifest.source_type == "external_qlib"
    assert manifest.freq == "day"
    assert manifest.instruments == ["SH518880"]
    assert "close" in manifest.fields
    assert manifest.calendar_count == 2


def test_export_empty_quotes_raises_dataset_error(tmp_path: Path) -> None:
    """无有效历史数据时应抛出 QlibDatasetError。"""
    repo = QuoteRepository(storage_dir=tmp_path / "quotes", database_path=tmp_path / "test.sqlite3")
    exporter = QlibDatasetBuilder(quotes=repo, calendar=SessionCalendar())
    with pytest.raises(QlibDatasetError):
        exporter.export_local_dataset(
            QlibExportRequest(source_mode="quotes", instruments=["GOLD_ACCUMULATION"], freq="1h"),
            target_dir=tmp_path / "qlib_empty",
        )


def test_concurrent_export_and_inspect_no_race_or_leftover_backup(tmp_path: Path) -> None:
    """并发覆盖导出与并发 inspect_dataset 应由目录互斥锁串行化切换，不触发空窗异常或备份残留。"""
    repo = QuoteRepository(storage_dir=tmp_path / "quotes", database_path=tmp_path / "test.sqlite3")
    monday = datetime(2026, 11, 23, 2, 0, tzinfo=UTC)
    for i in range(6):
        repo.save_quote(_make_quote(i + 1, monday + timedelta(hours=i), 610.0 + i * 2.0))

    exporter = QlibDatasetBuilder(
        quotes=repo,
        calendar=SessionCalendar(),
        fee_rule=FeeRule(buy_fee_rate=0.0, sell_fee_rate=0.004),
    )
    out_dir = tmp_path / "qlib_concurrent"
    req = QlibExportRequest(source_mode="quotes", instruments=["GOLD_ACCUMULATION"], freq="1h")
    exporter.export_local_dataset(req, target_dir=out_dir)

    stop_reading = Event()
    read_errors: list[Exception] = []
    none_reads: list[int] = []

    def _reader() -> None:
        while not stop_reading.is_set():
            try:
                manifest = exporter.inspect_dataset(out_dir, source_type="local_sqlite")
                if manifest is None:
                    none_reads.append(1)
            except Exception as exc:  # pragma: no cover - 失败路径断言
                read_errors.append(exc)

    def _writer() -> int:
        report = exporter.export_local_dataset(req, target_dir=out_dir)
        return report.manifest.calendar_count

    with ThreadPoolExecutor(max_workers=6) as pool:
        reader_futures = [pool.submit(_reader) for _ in range(2)]
        writer_futures = [pool.submit(_writer) for _ in range(12)]
        counts = [future.result() for future in writer_futures]
        stop_reading.set()
        for future in reader_futures:
            future.result()

    assert counts == [6] * 12
    assert read_errors == []
    assert none_reads == []
    leftovers = [p.name for p in tmp_path.iterdir() if ".bak_" in p.name or ".tmp_" in p.name]
    assert leftovers == []
    final_manifest = exporter.inspect_dataset(out_dir, source_type="local_sqlite")
    assert final_manifest is not None
    assert final_manifest.calendar_count == 6


def test_target_lock_reentrant_and_evicted_when_unused(tmp_path: Path) -> None:
    """目录锁在持有期间应复用同一实例并支持重入，全部释放后应自动从弱引用缓存回收。"""
    active_dir = tmp_path / "active_dir"
    lock_a = QlibDatasetBuilder.get_target_lock(active_dir)
    lock_b = QlibDatasetBuilder.get_target_lock(active_dir)
    assert lock_a is lock_b
    with lock_a, lock_b:
        assert active_dir.resolve() in QlibDatasetBuilder._TARGET_LOCKS

    dynamic_dirs = [tmp_path / f"batch_{idx}" for idx in range(32)]
    for path in dynamic_dirs:
        with QlibDatasetBuilder.get_target_lock(path):
            assert path.resolve() in QlibDatasetBuilder._TARGET_LOCKS

    del lock_a, lock_b
    gc.collect()

    assert active_dir.resolve() not in QlibDatasetBuilder._TARGET_LOCKS
    assert all(path.resolve() not in QlibDatasetBuilder._TARGET_LOCKS for path in dynamic_dirs)
