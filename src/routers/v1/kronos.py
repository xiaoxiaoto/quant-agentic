"""Kronos 日频研究、严格样本外回测、导出、影子运行与人工实盘 REST API 路由。"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query

from src.contracts.schemas import (
    KronosBacktestReport,
    KronosBacktestRequest,
    KronosExperimentListResponse,
    KronosExportReport,
    KronosExportRequest,
    KronosFullPipelineReport,
    KronosFullPipelineRequest,
    KronosLiveFillRequest,
    KronosLiveReconcileRequest,
    KronosPrepareReport,
    KronosPrepareRequest,
    KronosStatusResponse,
    KronosTrainReport,
    KronosTrainRequest,
)
from src.runtime.dependencies import RuntimeDependencies

router = APIRouter(prefix="/kronos", tags=["kronos"])

Runtime = Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)]


def _safe(runtime: RuntimeDependencies, raw: str | None) -> str | None:
    """将读取路径约束在 DATA_DIR 内，越界抛出 ValueError。"""
    return None if raw is None else str(runtime.resolve_data_path(raw))


def _safe_output(runtime: RuntimeDependencies, raw: str | None) -> str | None:
    """将输出/导出路径约束为 DATA_DIR 内的非保留子目录，越界或位于 Kronos 状态目录抛出 ValueError。"""
    if raw is None:
        return None
    path = runtime.resolve_output_subdir(raw)
    state = runtime.kronos_pipeline.state.root.resolve()
    if path.is_relative_to(state):
        raise ValueError("Kronos 输出目录不得位于系统保留运行目录")
    return str(path)


def _run_locked[T](
    runtime: RuntimeDependencies,
    action: Callable[[], T],
    *,
    research: bool = True,
) -> T:
    """按需获取 Kronos 研究任务锁执行动作，并将领域异常映射为 HTTP 状态码。"""
    try:
        if research:
            with runtime.kronos_pipeline.state.locked("research"):
                return action()
        return action()
    except BlockingIOError:
        raise HTTPException(status_code=409, detail="当前已有 Kronos 任务正在执行") from None
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except (ImportError, RuntimeError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@router.get("/status", response_model=KronosStatusResponse)
def get_kronos_status(runtime: Runtime) -> KronosStatusResponse:
    """查询 Kronos 日频研究运行时、最近数据集与实验统计。"""
    return _run_locked(runtime, runtime.kronos_pipeline.get_status, research=False)


@router.get("/experiments", response_model=KronosExperimentListResponse)
def list_kronos_experiments(
    runtime: Runtime,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> KronosExperimentListResponse:
    """按创建时间倒序查询 Kronos 实验记录。"""
    return _run_locked(
        runtime,
        lambda: KronosExperimentListResponse(
            experiments=runtime.kronos_pipeline.list_experiments(limit=limit),
            total=runtime.kronos_pipeline.count_experiments(),
        ),
        research=False,
    )


@router.post("/prepare", response_model=KronosPrepareReport)
def prepare_kronos_dataset(payload: KronosPrepareRequest, runtime: Runtime) -> KronosPrepareReport:
    """按 PIT 冻结 Kronos 日频数据集。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.prepare_dataset(
            payload.model_copy(update={"output_dir": _safe_output(runtime, payload.output_dir)})
        ),
    )


@router.post("/train", response_model=KronosTrainReport)
def train_kronos_model(payload: KronosTrainRequest, runtime: Runtime) -> KronosTrainReport:
    """执行 Kronos Walk-Forward 滚动验证、可选主干微调与收益校准。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.train_and_record(
            payload.model_copy(update={"dataset_dir": _safe(runtime, payload.dataset_dir)})
        ),
    )


@router.post("/backtest", response_model=KronosBacktestReport)
def backtest_kronos_model(payload: KronosBacktestRequest, runtime: Runtime) -> KronosBacktestReport:
    """执行 Kronos 严格样本外 PIT 回测（预测层与交易层）。"""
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
def export_kronos_model(payload: KronosExportRequest, runtime: Runtime) -> KronosExportReport:
    """导出不可变 Kronos 模型包并写入 SHA-256 校验。"""
    return _run_locked(
        runtime,
        lambda: runtime.kronos_pipeline.export_model(
            payload.model_copy(update={"output_model_dir": _safe_output(runtime, payload.output_model_dir)})
        ),
    )


@router.post("/pipeline", response_model=KronosFullPipelineReport)
def run_kronos_pipeline(payload: KronosFullPipelineRequest, runtime: Runtime) -> KronosFullPipelineReport:
    """一键串联数据准备、训练、样本外回测与导出。"""

    def action() -> KronosFullPipelineReport:
        safe = payload.model_copy(
            update={
                "prepare": payload.prepare.model_copy(
                    update={"output_dir": _safe_output(runtime, payload.prepare.output_dir)}
                ),
                "output_model_dir": _safe_output(runtime, payload.output_model_dir),
            }
        )
        return runtime.kronos_pipeline.run_full_pipeline(safe)

    return _run_locked(runtime, action)


@router.post("/shadow-step")
def run_kronos_shadow_step(runtime: Runtime) -> dict[str, Any]:
    """触发一次 Kronos 日频影子执行与日终对账步骤。"""
    return _run_locked(runtime, lambda: runtime.kronos_trading.step(datetime.now(UTC)), research=False)


@router.get("/reconciliation")
def list_kronos_reconciliations(
    runtime: Runtime,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """查询 Kronos 影子与实盘对账报告。"""
    return _run_locked(runtime, lambda: runtime.kronos_trading.reports(limit), research=False)


@router.post("/live/fills")
def record_kronos_live_fill(payload: KronosLiveFillRequest, runtime: Runtime) -> dict[str, Any]:
    """录入用户在官方渠道完成的真实成交记录。"""
    return _run_locked(runtime, lambda: runtime.kronos_trading.record_live_fill(payload), research=False)


@router.post("/live/reconciliation")
def reconcile_kronos_live(payload: KronosLiveReconcileRequest, runtime: Runtime) -> dict[str, Any]:
    """提交官方银行流水与账户快照执行实盘对账。"""
    return _run_locked(runtime, lambda: runtime.kronos_trading.reconcile_live(payload), research=False)
