"""Kronos 多周期 K 线实验记录与资产元数据的并发安全本地持久化仓储。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from threading import Lock

from src.commons.logging import LogManager
from src.contracts.domains.kronos import KronosActiveAssets, KronosExperimentRecord

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class KronosExperimentRepository:
    """负责 Kronos 实验元数据 JSONL 文件的追加写入、按 run_id 去重查询与活动资产登记。"""

    def __init__(self, experiment_dir: str | Path) -> None:
        self._experiment_dir = Path(experiment_dir)
        self._file_path = self._experiment_dir / "experiments.jsonl"
        self._assets_path = self._experiment_dir / "active_assets.json"
        self._lock = Lock()
        self._cache_stat: tuple[int, int] | None = None
        self._cache_records: list[KronosExperimentRecord] = []

    def _load_deduped_locked(self) -> list[KronosExperimentRecord]:
        """在持锁状态下按文件 (mtime_ns, size) 缓存并倒序去重加载全部实验记录。"""
        if not self._file_path.exists():
            self._cache_stat = None
            self._cache_records = []
            return []
        stat = self._file_path.stat()
        sig = (stat.st_mtime_ns, stat.st_size)
        if self._cache_stat == sig:
            return self._cache_records
        lines = self._file_path.read_text(encoding="utf-8").splitlines()
        records: list[KronosExperimentRecord] = []
        seen: set[str] = set()
        for line_no in range(len(lines), 0, -1):
            clean = lines[line_no - 1].strip()
            if not clean:
                continue
            try:
                record = KronosExperimentRecord.model_validate_json(clean)
            except ValueError:
                logger.warning("跳过损坏的 Kronos 实验记录行：%s:%d", self._file_path, line_no)
                continue
            if record.run_id in seen:
                continue
            seen.add(record.run_id)
            records.append(record)
        self._cache_stat = sig
        self._cache_records = records
        return records

    def _load_deduped(self, *, limit: int | None = None) -> list[KronosExperimentRecord]:
        """倒序返回按 run_id 去重的实验记录切片。"""
        with self._lock:
            records = self._load_deduped_locked()
            return list(records[:limit]) if limit is not None else list(records)

    @property
    def upstream_source_dir(self) -> Path:
        """返回本地缓存的 Kronos 上游源码目录。"""
        return self._experiment_dir / ".upstream"

    def append(self, record: KronosExperimentRecord) -> None:
        """以线程安全方式追加保存一条实验记录。"""
        with self._lock:
            self._experiment_dir.mkdir(parents=True, exist_ok=True)
            with self._file_path.open("a", encoding="utf-8") as stream:
                stream.write(record.model_dump_json() + "\n")
            self._cache_stat = None

    def list_recent(self, *, limit: int = 50) -> list[KronosExperimentRecord]:
        """按创建时间倒序读取最近登记的去重实验记录。"""
        if limit < 0:
            raise ValueError("limit 不能为负数")
        if limit == 0:
            return []
        return self._load_deduped(limit=limit)

    def get_by_run_id(self, run_id: str) -> KronosExperimentRecord | None:
        """按运行标识倒序返回最新一条匹配记录，未找到返回 None。"""
        with self._lock:
            for record in self._load_deduped_locked():
                if record.run_id == run_id:
                    return record
        return None

    def count(self) -> int:
        """返回按 run_id 去重后的有效实验总数。"""
        with self._lock:
            return len(self._load_deduped_locked())

    def save_active_assets(self, assets: KronosActiveAssets) -> None:
        """以原子替换方式持久化登记已通过 bootstrap 下载的预训练权重与分词器路径。"""
        payload = assets.model_dump_json(indent=2)
        with self._lock:
            self._experiment_dir.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self._experiment_dir,
                    prefix=f".{self._assets_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as stream:
                    tmp_path = Path(stream.name)
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(tmp_path, self._assets_path)
            except Exception:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise

    def get_active_assets(self) -> KronosActiveAssets | None:
        """读取已登记的预训练权重与分词器路径，未初始化或内容损坏时返回 None。"""
        with self._lock:
            if not self._assets_path.is_file():
                return None
            try:
                return KronosActiveAssets.model_validate_json(self._assets_path.read_text(encoding="utf-8"))
            except ValueError:
                logger.warning("跳过损坏的 Kronos 资产登记文件：%s", self._assets_path)
                return None
