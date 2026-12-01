"""原生科学计算运行时环境引导工具。"""

from __future__ import annotations

import importlib
import os
import sys


class RuntimeBootstrap:
    """统一管理跨平台原生依赖预加载与线程环境变量引导。"""

    @staticmethod
    def prepare_native_runtime() -> None:
        """在 macOS 下限制单线程 OpenMP 并先于 LightGBM 加载 PyTorch，避免双 libomp 运行时冲突。"""
        if sys.platform != "darwin":
            return
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            importlib.import_module("torch")
        except ImportError:
            pass
