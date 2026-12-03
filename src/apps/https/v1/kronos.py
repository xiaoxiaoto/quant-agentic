"""Kronos 多周期 K 线研究、严格样本外回测、导出与直接预测 REST API 路由。"""

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from src.apps.https.dependencies import from_request
from src.commons.logging import LogManager
from src.contracts.exceptions import KronosDatasetError, KronosTrainingError
from src.contracts.schemas import (
    KronosBacktestReport,
    KronosBacktestRequest,
    KronosExperimentListResponse,
    KronosExportReport,
    KronosExportRequest,
    KronosForecastRequest,
    KronosForecastResponse,
    KronosFullPipelineReport,
    KronosFullPipelineRequest,
    KronosPrepareReport,
    KronosPrepareRequest,
    KronosStatusResponse,
    KronosTrainReport,
    KronosTrainRequest,
)
from src.runtime.dependencies import RuntimeDependencies

logger = LogManager.get_logger(__name__)

router = APIRouter(prefix="/kronos", tags=["kronos"])
_LOGGER = logger
_STORAGE_ERROR_DETAIL = "Kronos 文件读写失败，请检查服务端存储状态"

Runtime = Annotated[RuntimeDependencies, Depends(from_request)]


def _safe(runtime: RuntimeDependencies, raw: str | None) -> str | None:
    """将读取路径约束在 DATA_DIR 内，越界抛出 ValueError。"""
    return None if raw is None else str(runtime.resolve_data_path(raw))


def _safe_output(runtime: RuntimeDependencies, raw: str | None) -> str | None:
    """将输出/导出路径约束为 DATA_DIR 内的非保留子目录，越界或指向系统保留运行目录抛出 ValueError。"""
    return None if raw is None else str(runtime.resolve_output_subdir(raw))


def _map_kronos_errors[T](action: Callable[[], T]) -> T:
    """执行 Kronos 动作并将领域异常与存储异常统一映射为 HTTP 状态码。"""
    try:
        return action()
    except BlockingIOError:
        raise HTTPException(status_code=409, detail="当前已有 Kronos 任务正在执行") from None
    except (KronosDatasetError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except KronosTrainingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except OSError as exc:
        _LOGGER.warning("Kronos 文件读写失败：%s (errno=%s)", type(exc).__name__, exc.errno)
        raise HTTPException(status_code=500, detail=_STORAGE_ERROR_DETAIL) from None


def _run_locked[T](runtime: RuntimeDependencies, action: Callable[[], T]) -> T:
    """获取 Kronos 研究任务锁后执行动作，并将领域异常与存储异常映射为 HTTP 状态码。"""
    if not runtime.kronos_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="当前已有 Kronos 任务正在执行")
    try:

        def locked_action() -> T:
            with runtime.kronos_file_lock("research"):
                return action()

        return _map_kronos_errors(locked_action)
    finally:
        runtime.kronos_lock.release()


@router.get("/status", response_model=KronosStatusResponse)
@LogManager.trace_call(level="INFO")
def get_kronos_status(runtime: Runtime) -> KronosStatusResponse:
    """查询 Kronos 多周期研究运行时、最近数据集与实验统计。"""
    return runtime.kronos_pipeline.get_status()


@router.get("/experiments", response_model=KronosExperimentListResponse)
@LogManager.trace_call(level="INFO")
def list_kronos_experiments(
    runtime: Runtime,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> KronosExperimentListResponse:
    """按创建时间倒序查询 Kronos 实验记录。"""
    return KronosExperimentListResponse(
        experiments=runtime.kronos_pipeline.list_experiments(limit=limit),
        total=runtime.kronos_pipeline.count_experiments(),
    )


@router.post("/prepare", response_model=KronosPrepareReport)
@LogManager.trace_call(level="INFO")
def prepare_kronos_dataset(payload: KronosPrepareRequest, runtime: Runtime) -> KronosPrepareReport:
    """按 PIT 构造 Kronos 多周期 K 线数据集。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.prepare_dataset(
            payload.model_copy(update={"output_dir": _safe_output(runtime, payload.output_dir)})
        ),
    )


@router.post("/train", response_model=KronosTrainReport)
@LogManager.trace_call(level="INFO")
def train_kronos_model(payload: KronosTrainRequest, runtime: Runtime) -> KronosTrainReport:
    """执行 Kronos Walk-Forward 滚动验证、可选主干微调与收益校准。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.train_and_record(
            payload.model_copy(
                update={
                    "dataset_dir": _safe(runtime, payload.dataset_dir),
                    "output_model_dir": _safe_output(runtime, payload.output_model_dir),
                }
            )
        ),
    )


@router.post("/backtest", response_model=KronosBacktestReport)
@LogManager.trace_call(level="INFO")
def backtest_kronos_model(payload: KronosBacktestRequest, runtime: Runtime) -> KronosBacktestReport:
    """执行 Kronos 严格样本外 PIT 回测（预测层指标与主流程交易层影子仿真）。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.run_backtest(
            payload.model_copy(
                update={
                    "dataset_dir": _safe(runtime, payload.dataset_dir),
                    "model_dir": _safe(runtime, payload.model_dir),
                }
            )
        ),
    )


@router.post("/export", response_model=KronosExportReport)
@LogManager.trace_call(level="INFO")
def export_kronos_model(payload: KronosExportRequest, runtime: Runtime) -> KronosExportReport:
    """导出不可变 Kronos 模型包并写入 SHA-256 校验。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.export_model(
            payload.model_copy(
                update={
                    "output_model_dir": (
                        _safe_output(runtime, payload.output_model_dir)
                        if payload.output_model_dir is not None
                        else str(runtime.default_model_output_dir("kronos"))
                    )
                }
            )
        ),
    )


@router.post("/pipeline", response_model=KronosFullPipelineReport)
@LogManager.trace_call(level="INFO")
def run_kronos_pipeline(payload: KronosFullPipelineRequest, runtime: Runtime) -> KronosFullPipelineReport:
    """一键串联数据准备、训练、样本外回测与可选导出。"""

    def action() -> KronosFullPipelineReport:
        safe = payload.model_copy(
            update={
                "prepare": payload.prepare.model_copy(
                    update={"output_dir": _safe_output(runtime, payload.prepare.output_dir)}
                ),
                "train": payload.train.model_copy(update={"output_model_dir": None, "dataset_dir": None}),
                "backtest": payload.backtest.model_copy(update={"model_dir": None, "dataset_dir": None}),
                "output_model_dir": _safe_output(runtime, payload.output_model_dir),
            }
        )
        return runtime.kronos_pipeline.run_full_pipeline(safe)

    return _run_locked(runtime, action)


@router.post("/forecast", response_model=KronosForecastResponse)
@LogManager.trace_call(level="INFO")
def forecast_kronos_klines(payload: KronosForecastRequest, runtime: Runtime) -> KronosForecastResponse:
    """对指定标的与周期的本地 K 线执行多步完整 OHLC 预测。"""
    return _map_kronos_errors(
        lambda: runtime.kronos_pipeline.forecast_klines(
            payload.model_copy(update={"model_dir": _safe(runtime, payload.model_dir)})
        )
    )
