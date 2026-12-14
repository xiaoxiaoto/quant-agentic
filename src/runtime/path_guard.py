"""运行期路径安全边界校验与跨进程任务文件锁。"""

from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from typing import Literal
from uuid import uuid4

from src.configs.settings import Settings


class RuntimePathGuard:
    """集中管理 HTTP 与 CLI 路径沙箱边界校验、默认产物目录生成与任务文件锁。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def resolve_data_path(self, raw_path: str) -> Path:
        """将接口传入的文件或目录路径约束在 DATA_DIR 内，防止路径穿越。"""
        root = self._settings.resolved_data_dir.resolve()
        candidate = Path(raw_path)
        resolved = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("路径必须位于配置的数据目录内")
        return resolved

    def resolve_output_subdir(self, raw_path: str) -> Path:
        """将输出或导出目录约束为 DATA_DIR 下的非保留子目录，禁止写入数据根目录或内部运行目录。"""
        root = self._settings.resolved_data_dir.resolve()
        resolved = self.resolve_data_path(raw_path)
        if resolved == root:
            raise ValueError("输出目录不得指向数据根目录，请指定子目录")
        reserved = (
            (root / "jd-browser-profile").resolve(),
            (root / "references").resolve(),
            self._settings.resolved_qlib_experiment_dir.resolve(),
            self._settings.resolved_timesfm_experiment_dir.resolve(),
            self._settings.resolved_kronos_experiment_dir.resolve(),
        )
        for protected in reserved:
            if resolved == protected or resolved.is_relative_to(protected):
                raise ValueError("输出目录不得指向系统保留运行目录")
        return resolved

    def resolve_qlib_provider_path(self, raw_path: str, *, source_type: str) -> Path:
        """校验接口覆盖的 Qlib 数据目录路径，防止越权访问任意目录。"""
        if source_type == "external_qlib":
            ext_root = self._settings.resolved_qlib_external_provider_uri
            if ext_root is None:
                raise ValueError("未配置允许访问的外部 Qlib 数据根目录（QLIB_EXTERNAL_PROVIDER_URI）")
            allowed_root = ext_root.resolve()
            candidate = Path(raw_path)
            resolved = (allowed_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
            if not resolved.is_relative_to(allowed_root):
                raise ValueError("外部 Qlib 数据路径必须位于 QLIB_EXTERNAL_PROVIDER_URI 目录内")
            return resolved
        return self.resolve_data_path(raw_path)

    def resolve_export_path(self, raw_path: str) -> Path:
        """校验样本导出路径：必须位于 DATA_DIR 内、以 .jsonl 结尾且不得覆盖已有文件或运行期关键文件。"""
        resolved = self.resolve_data_path(raw_path)
        if resolved.suffix.lower() != ".jsonl":
            raise ValueError("样本导出路径必须以 .jsonl 结尾")
        db_path = self._settings.database_path.resolve()
        forbidden = {
            db_path,
            Path(f"{db_path}-wal"),
            Path(f"{db_path}-shm"),
            (self._settings.resolved_data_dir.resolve() / ".jd-collection.lock"),
        }
        if resolved in forbidden:
            raise ValueError("样本导出路径不得指向数据库或锁文件")
        if resolved.exists():
            raise ValueError("样本导出目标文件已存在，请更换新文件名")
        return resolved

    def resolve_samples_input_path(self, raw_path: str) -> Path:
        """校验上游 PIT 样本输入路径：必须位于 DATA_DIR 内且以 .jsonl 结尾。"""
        resolved = self.resolve_data_path(raw_path)
        if resolved.suffix.lower() != ".jsonl":
            raise ValueError("PIT 样本路径必须以 .jsonl 结尾")
        return resolved

    def default_lightgbm_samples_export_path(self) -> Path:
        """生成位于 DATA_DIR/exports 下的唯一默认 PIT 样本导出路径。"""
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        return self.resolve_export_path(f"exports/lightgbm_samples_{stamp}_{uuid4().hex[:6]}.jsonl")

    def default_model_output_dir(self, family: Literal["lightgbm", "qlib", "timesfm", "kronos"]) -> Path:
        """生成位于 DATA_DIR/models/<family> 下的唯一默认带版本号模型导出目录。"""
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        return self.resolve_output_subdir(f"models/{family}/v{stamp}_{uuid4().hex[:6]}")

    @contextmanager
    def kronos_file_lock(self, name: str) -> Generator[None]:
        """获取 Kronos 跨进程任务互斥文件锁，进程退出后由操作系统释放。"""
        lock_dir = self._settings.resolved_data_dir / "kronos"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with (lock_dir / f"{name}.lock").open("ab") as handle:
            flock(handle, LOCK_EX | LOCK_NB)
            yield
