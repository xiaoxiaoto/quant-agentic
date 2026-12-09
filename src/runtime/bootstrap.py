"""原生科学计算运行时环境引导工具。"""

from __future__ import annotations

import importlib
import os
import sys

from src.commons.logging import LogManager

logger = LogManager.get_logger(__name__)


@LogManager.trace_class
class RuntimeBootstrap:
    """统一管理跨平台原生依赖预加载与线程环境变量引导。"""

    @staticmethod
    def prepare_native_runtime() -> None:
        """在 macOS 下限制单线程 OpenMP 并先于 LightGBM 加载 PyTorch，避免双 libomp 运行时冲突。"""
        if sys.platform != "darwin":
            return
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            importlib.import_module("torch")
            logger.debug("已完成 macOS 原生运行时引导（OMP_NUM_THREADS=1，PyTorch 预加载成功）")
        except ImportError:
            logger.debug("已完成 macOS 原生运行时引导（未安装 PyTorch，跳过预加载）")
