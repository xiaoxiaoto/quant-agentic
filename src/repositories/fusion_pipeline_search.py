"""全流程参数搜索报告的原子文件持久化与安全读取仓储。"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from threading import Lock
from typing import ClassVar

from src.commons.logging import LogManager
from src.contracts.schemas.fusion import FullPipelineSearchReport

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class FusionPipelineSearchRepository:
    """将主流程参数搜索报告按服务端生成的 run_id 原子写入 DATA_DIR/fusion_pipeline_search/。"""

    _SAFE_RUN_ID_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

    def __init__(self, storage_dir: str | Path) -> None:
        self._storage_dir = Path(storage_dir).resolve()
        self._lock = Lock()

    def _resolve_report_path(self, run_id: str) -> Path:
        """校验 run_id 合法性并解析位于存储根目录内的报告路径。"""
        cleaned = run_id.strip()
        if not cleaned or not self._SAFE_RUN_ID_PATTERN.fullmatch(cleaned):
            raise ValueError(f"非法搜索报告 ID：{run_id!r}")
        target = (self._storage_dir / f"{cleaned}.json").resolve()
        if not target.is_relative_to(self._storage_dir) or target.parent != self._storage_dir:
            raise ValueError(f"搜索报告路径超出允许存储目录：{run_id!r}")
        return target

    def save(self, report: FullPipelineSearchReport) -> Path:
        """原子写入搜索报告并通过回读校验完整性。"""
        target = self._resolve_report_path(report.run_id)
        payload = report.model_dump_json(indent=2)
        with self._lock:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{report.run_id}.", suffix=".tmp", dir=str(self._storage_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                # 落盘替换前先回读反序列化校验
                verified = FullPipelineSearchReport.model_validate_json(tmp_path.read_text(encoding="utf-8"))
                if verified.run_id != report.run_id:
                    raise ValueError("搜索报告回读校验失败：run_id 不一致")
                os.replace(tmp_path, target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        return target

    def load(self, run_id: str) -> FullPipelineSearchReport:
        """按 run_id 安全读取并校验搜索报告，缺失或损坏时抛出 ValueError。"""
        target = self._resolve_report_path(run_id)
        if not target.is_file():
            raise ValueError(f"未找到搜索报告文件：{run_id}")
        raw = target.read_text(encoding="utf-8")
        report = FullPipelineSearchReport.model_validate_json(raw)
        if report.run_id != run_id.strip():
            raise ValueError(f"搜索报告内容 run_id={report.run_id!r} 与文件名 {run_id!r} 不一致")
        return report

    def exists(self, run_id: str) -> bool:
        """检查指定 run_id 的报告文件是否存在。"""
        try:
            target = self._resolve_report_path(run_id)
        except ValueError:
            return False
        return target.is_file()

    def list_run_ids(self) -> list[str]:
        """按修改时间倒序列出存储目录中的合法报告 ID。"""
        if not self._storage_dir.is_dir():
            return []
        files = [p for p in self._storage_dir.glob("*.json") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        return [p.stem for p in files if self._SAFE_RUN_ID_PATTERN.fullmatch(p.stem)]
