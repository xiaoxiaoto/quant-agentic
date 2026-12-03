"""Qlib 离线量化研究、数据导出、表达式因子评估、模型训练、回测与信号 REST API 路由。"""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from src.apps.https.dependencies import from_request
from src.commons.logging import LogManager
from src.contracts.exceptions import QlibDatasetError, QlibUnavailableError
from src.contracts.schemas import (
    QlibBacktestReport,
    QlibBacktestRequest,
    QlibExperimentListResponse,
    QlibExportReport,
    QlibExportRequest,
    QlibFactorEvaluateReport,
    QlibFactorEvaluateRequest,
    QlibSignalRequest,
    QlibSignalResponse,
    QlibStatusResponse,
    QlibTrainReport,
    QlibTrainRequest,
)
from src.runtime.dependencies import RuntimeDependencies

logger = LogManager.get_logger(__name__)

router = APIRouter(prefix="/qlib", tags=["qlib"])

Runtime = Annotated[RuntimeDependencies, Depends(from_request)]


def _safe(runtime: RuntimeDependencies, raw: str | None) -> Path | None:
    """将读取路径约束在 DATA_DIR 内，越界抛出 ValueError。"""
    return None if raw is None else runtime.resolve_data_path(raw)


def _safe_output(runtime: RuntimeDependencies, raw: str | None) -> Path | None:
    """将输出/导出路径约束为 DATA_DIR 内的非保留子目录，越界或指向根目录抛出 ValueError。"""
    return None if raw is None else runtime.resolve_output_subdir(raw)


def _safe_provider(
    runtime: RuntimeDependencies,
    raw: str | None,
    *,
    source_type: Literal["local_sqlite", "external_qlib"],
) -> Path | None:
    """按来源类型校验 Qlib 数据目录路径。"""
    return None if raw is None else runtime.resolve_qlib_provider_path(raw, source_type=source_type)


def _run_locked[T](runtime: RuntimeDependencies, action: Callable[[], T]) -> T:
    """获取 Qlib 任务锁后执行动作，并将领域异常映射为 HTTP 状态码。"""
    if not runtime.qlib_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="当前已有 Qlib 研究、导出或训练任务正在运行，请稍后重试")
    try:
        return action()
    except QlibUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except (QlibDatasetError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    finally:
        runtime.qlib_lock.release()


@router.get("/status", response_model=QlibStatusResponse)
@LogManager.trace_call(level="INFO")
def get_qlib_status(runtime: Runtime) -> QlibStatusResponse:
    """查询 pyqlib 可用性、版本、本地/外部数据集清单及实验统计。"""
    return runtime.qlib_research.get_status()


@router.post("/export", response_model=QlibExportReport)
@LogManager.trace_call(level="INFO")
def export_qlib_dataset(payload: QlibExportRequest, runtime: Runtime) -> QlibExportReport:
    """将本地 SQLite 历史行情（双边报价/参考行情/K 线）按 PIT 导出为 Qlib 二进制目录。"""
    return _run_locked(
        runtime,
        lambda: runtime.qlib_research.export_dataset(payload, target_dir=_safe_output(runtime, payload.output_dir)),
    )


@router.post("/factors/evaluate", response_model=QlibFactorEvaluateReport)
@LogManager.trace_call(level="INFO")
def evaluate_qlib_factors(payload: QlibFactorEvaluateRequest, runtime: Runtime) -> QlibFactorEvaluateReport:
    """调用 Qlib 表达式引擎评估因子预设或自定义表达式对扣费净收益的 IC / RankIC。"""
    return _run_locked(
        runtime,
        lambda: runtime.qlib_research.evaluate_factors(
            payload,
            provider_uri_override=_safe_provider(runtime, payload.provider_uri, source_type=payload.source_type),
        ),
    )


@router.post("/train", response_model=QlibTrainReport)
@LogManager.trace_call(level="INFO")
def train_qlib_model(payload: QlibTrainRequest, runtime: Runtime) -> QlibTrainReport:
    """执行 Qlib 特征提取、Purged Walk-Forward 评估、实验登记并可选导出 QlibAgent 产物。"""
    return _run_locked(
        runtime,
        lambda: runtime.qlib_research.train_and_record(
            payload,
            provider_uri_override=_safe_provider(runtime, payload.provider_uri, source_type=payload.source_type),
            output_model_dir_override=(
                _safe_output(runtime, payload.output_model_dir)
                if payload.output_model_dir is not None
                else runtime.default_model_output_dir("qlib")
            ),
        ),
    )


@router.post("/backtest", response_model=QlibBacktestReport)
@LogManager.trace_call(level="INFO")
def run_qlib_backtest(payload: QlibBacktestRequest, runtime: Runtime) -> QlibBacktestReport:
    """运行单标的 Au99.99 滚动样本外阈值择时回测并与买入持有基准对比。"""
    return _run_locked(
        runtime,
        lambda: runtime.qlib_backtest.run_backtest(
            payload,
            provider_uri_override=_safe_provider(runtime, payload.provider_uri, source_type=payload.source_type),
        ),
    )


@router.post("/signal", response_model=QlibSignalResponse)
@LogManager.trace_call(level="INFO")
def generate_qlib_signal(payload: QlibSignalRequest, runtime: Runtime) -> QlibSignalResponse:
    """基于已训练 Qlib 模型生成单标的盘前择时信号，可选写入人工复核提醒队列。"""
    return _run_locked(
        runtime,
        lambda: runtime.qlib_signal.generate_signal(
            payload,
            provider_uri_override=_safe_provider(runtime, payload.provider_uri, source_type=payload.source_type),
            model_dir_override=_safe(runtime, payload.model_dir),
        ),
    )


@router.get("/experiments", response_model=QlibExperimentListResponse)
@LogManager.trace_call(level="INFO")
def list_qlib_experiments(
    runtime: Runtime,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> QlibExperimentListResponse:
    """按创建时间倒序查询本地登记的 Qlib 实验记录。"""
    records = runtime.qlib_research.list_experiments(limit=limit)
    return QlibExperimentListResponse(total=runtime.qlib_research.count_experiments(), experiments=records)
