"""模型状态查询与新闻大模型提取入口。"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.agents.news import NewsAgentError
from src.apps.https.dependencies import from_request
from src.clients.jd_gold import JDGoldError
from src.commons.logging import LogManager
from src.contracts.domains.event import MacroCalendarEvent
from src.contracts.domains.gold_unified import GoldUnifiedTrainRequest, TrainingJobEntry
from src.contracts.domains.model_registry import ExperimentRunEntry, ModelRegistryEntry
from src.contracts.enums.trading import SessionMode
from src.contracts.exceptions import ActiveTrainingJobConflictError, StorageError
from src.contracts.schemas import (
    LightGBMSamplesReport,
    LightGBMSamplesRequest,
    LightGBMTrainReport,
    LightGBMTrainRequest,
    LightGBMValidateReport,
    LightGBMValidateRequest,
    MacroEventCreateRequest,
    NewsExtractRequest,
    NewsExtractResponse,
    NewsOverviewResponse,
    NewsSyncReport,
    TrainingPipelineReport,
    TrainingPipelineRequest,
)
from src.contracts.schemas.fusion import (
    FullPipelineDefaultsResponse,
    FullPipelineExperimentReport,
    FullPipelineExperimentRequest,
)
from src.contracts.schemas.model import ActiveVersionVerificationResponse, GoldUnifiedStatusResponse
from src.runtime.dependencies import RuntimeDependencies

logger = LogManager.get_logger(__name__)

router = APIRouter(prefix="/models", tags=["models"])
_LOGGER = logger
_STORAGE_ERROR_DETAIL = "模型文件读写失败，请检查服务端存储状态"


@router.get("/status")
@LogManager.trace_call(level="INFO")
def model_status(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> dict[str, object]:
    """返回实际模型来源，不回传密钥或服务地址。"""
    snap = runtime.serving_snapshot()
    return {
        "predictor": snap.primary_model.get_model_info()
        if snap.primary_model
        else {
            "model_version": "heuristic_v1",
            "is_calibrated": False,
        },
        "instrument_predictors": {inst_id: model.get_model_info() for inst_id, model in snap.instrument_models.items()},
        "timesfm": runtime.timesfm.get_model_info(),
        "kronos": runtime.kronos.get_model_info(),
        "news_llm": {
            "enabled": runtime.news_agent is not None,
            "model": runtime.settings.openai_model,
            "framework": "pydantic-ai",
        },
        "news_sync": runtime.news_sync.status(),
        "qlib": runtime.qlib_research.get_status().model_dump(mode="json"),
        "timesfm_pipeline": runtime.timesfm_pipeline.get_status().model_dump(mode="json"),
        "kronos_pipeline": runtime.kronos_pipeline.get_status().model_dump(mode="json"),
    }


@router.get("/news/overview", response_model=NewsOverviewResponse)
@LogManager.trace_call(level="INFO")
def get_news_overview(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> NewsOverviewResponse:
    """查询消息面态势总览：结构化新闻事件、宏观日程及当前生效的新闻风控标志。"""
    now = datetime.now(UTC)
    locked, reason, flags, news, macro = runtime.news.stored_overview(now, limit)
    return NewsOverviewResponse(
        event_locked=locked,
        lock_reason=reason,
        active_risk_flags=flags,
        news_events=news,
        jd_articles=runtime.news_sync.list_articles(limit=limit),
        macro_events=macro,
    )


@router.post("/news/macro-events", response_model=MacroCalendarEvent)
@LogManager.trace_call(level="INFO")
def register_macro_event(
    payload: MacroEventCreateRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> MacroCalendarEvent:
    """登记重大宏观经济日程（如 CPI / 非农 / 美联储议息），进入窗口自动阻断开仓。"""
    event = MacroCalendarEvent(
        event_id=payload.event_id or f"macro_{uuid4().hex[:10]}",
        event_name=payload.event_name,
        scheduled_at=payload.scheduled_at,
        lock_window_hours_before=payload.lock_window_hours_before,
        lock_window_hours_after=payload.lock_window_hours_after,
    )
    runtime.news.register_macro_event(event)
    return event


@router.post("/news/sync", response_model=NewsSyncReport)
@LogManager.trace_call(level="INFO")
async def sync_jd_news_flash(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    page_size: Annotated[int | None, Query(ge=1, le=50)] = None,
) -> NewsSyncReport:
    """手动触发一次京东黄金快讯拉取、大模型风险提取与风控引擎入库。"""
    if runtime.news_agent is None:
        raise HTTPException(status_code=503, detail="News LLM 尚未启用，无法同步快讯风险")
    try:
        return await runtime.news_sync.sync_once(page_size=page_size)
    except JDGoldError as exc:
        raise HTTPException(status_code=502, detail=f"京东快讯上游拉取失败：{exc.code}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/news/extract", response_model=NewsExtractResponse)
@LogManager.trace_call(level="INFO")
async def extract_news(
    payload: NewsExtractRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> NewsExtractResponse:
    """从原始新闻提取风险并录入与决策共享的事件服务。"""
    if runtime.news_agent is None:
        raise HTTPException(status_code=503, detail="News LLM 尚未启用")
    if payload.published_at > datetime.now(UTC):
        raise HTTPException(status_code=422, detail="新闻发布时间不能晚于当前时间")
    try:
        event = await runtime.news_agent.extract(**payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NewsAgentError as exc:
        raise HTTPException(status_code=502, detail="新闻模型提取失败，未录入风险结果") from exc
    try:
        flags = await asyncio.to_thread(runtime.news.ingest_news, event)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="新闻标识已存在且内容冲突，请使用新标识") from exc
    return NewsExtractResponse(event=event, risk_flags=flags)


def _run_training_locked[T](
    runtime: RuntimeDependencies,
    action_label: str,
    action: Callable[[], T],
    *,
    job_type: str = "training_job",
    request_json: str = "{}",
) -> T:
    """在统一持久化训练任务表与单并发配额下执行训练动作，并映射统一 HTTP 错误。"""
    if not runtime.training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="当前已有模型训练任务正在运行，请稍后重试")
    try:
        return runtime.gold_unified_pipeline.execute_tracked_job(
            job_type=job_type,
            request_json=request_json,
            action=action,
        )
    except ActiveTrainingJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except StorageError as exc:
        _LOGGER.warning("%s任务状态落盘失败：%s", action_label, exc)
        raise HTTPException(status_code=503, detail=_STORAGE_ERROR_DETAIL) from None
    except OSError as exc:
        _LOGGER.warning("%s文件读写失败：%s (errno=%s)", action_label, type(exc).__name__, exc.errno)
        raise HTTPException(status_code=500, detail=_STORAGE_ERROR_DETAIL) from None
    finally:
        runtime.training_lock.release()


@router.post("/train", response_model=TrainingPipelineReport)
@LogManager.trace_call(level="INFO")
def run_training_pipeline(
    payload: TrainingPipelineRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> TrainingPipelineReport:
    """从 SQLite 历史行情自动生成 PIT 样本、执行 Walk-Forward 样本外验证并可选训练 LightGBM 产物。"""

    def action() -> TrainingPipelineReport:
        export_path = (
            str(runtime.resolve_export_path(payload.export_samples_path))
            if payload.export_samples_path is not None
            else None
        )
        model_dir = str(
            runtime.resolve_output_subdir(payload.output_model_dir)
            if payload.output_model_dir is not None
            else runtime.default_model_output_dir("lightgbm")
        )
        return runtime.training_pipeline.run_pipeline(
            payload.model_copy(
                update={
                    "export_samples_path": export_path,
                    "output_model_dir": model_dir,
                }
            )
        )

    return _run_training_locked(
        runtime,
        "模型训练流水线",
        action,
        job_type="lightgbm_pipeline",
        request_json=payload.model_dump_json(),
    )


@router.post("/lightgbm/samples", response_model=LightGBMSamplesReport)
@LogManager.trace_call(level="INFO")
def build_lightgbm_samples(
    payload: LightGBMSamplesRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> LightGBMSamplesReport:
    """LightGBM 工作流节点 1：构建 PIT 训练样本并导出为 JSONL 文件。"""

    def action() -> LightGBMSamplesReport:
        export_path = str(
            runtime.resolve_export_path(payload.export_samples_path)
            if payload.export_samples_path is not None
            else runtime.default_lightgbm_samples_export_path()
        )
        return runtime.training_pipeline.build_and_export_samples(
            payload.model_copy(update={"export_samples_path": export_path})
        )

    return _run_training_locked(
        runtime,
        "LightGBM 样本导出",
        action,
        job_type="lightgbm_samples",
        request_json=payload.model_dump_json(),
    )


@router.post("/lightgbm/validate", response_model=LightGBMValidateReport)
@LogManager.trace_call(level="INFO")
def validate_lightgbm_samples(
    payload: LightGBMValidateRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> LightGBMValidateReport:
    """LightGBM 工作流节点 2：对 PIT 样本执行 Walk-Forward 样本外滚动验证。"""

    def action() -> LightGBMValidateReport:
        samples_path = (
            str(runtime.resolve_samples_input_path(payload.samples_path)) if payload.samples_path is not None else None
        )
        return runtime.training_pipeline.validate_samples(payload.model_copy(update={"samples_path": samples_path}))

    return _run_training_locked(
        runtime,
        "LightGBM 样本验证",
        action,
        job_type="lightgbm_validate",
        request_json=payload.model_dump_json(),
    )


@router.post("/lightgbm/train", response_model=LightGBMTrainReport)
@LogManager.trace_call(level="INFO")
def train_lightgbm_model(
    payload: LightGBMTrainRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> LightGBMTrainReport:
    """LightGBM 工作流节点 3：训练最终 LightGBM 模型、时间校准并落盘产物。"""

    def action() -> LightGBMTrainReport:
        samples_path = (
            str(runtime.resolve_samples_input_path(payload.samples_path)) if payload.samples_path is not None else None
        )
        model_dir = str(
            runtime.resolve_output_subdir(payload.output_model_dir)
            if payload.output_model_dir is not None
            else runtime.default_model_output_dir("lightgbm")
        )
        return runtime.training_pipeline.train_model(
            payload.model_copy(
                update={
                    "samples_path": samples_path,
                    "output_model_dir": model_dir,
                }
            )
        )

    return _run_training_locked(
        runtime,
        "LightGBM 模型训练",
        action,
        job_type="lightgbm_train",
        request_json=payload.model_dump_json(),
    )


class ModelPromoteRequest(BaseModel):
    """将指定模型版本校验并热切换为 Champion 的请求体。"""

    model_id: str = Field(min_length=1, description="SQLite 模型注册表中的唯一 model_id")


class ModelRollbackRequest(BaseModel):
    """按家族与标的回滚至前任 Rollback 版本的请求体。"""

    family: Literal["timesfm", "kronos", "hmm", "fusion_lgb", "qlib", "lightgbm", "gold_unified"] = "fusion_lgb"
    instrument_id: str = Field(default="CZBANK_GOLD", min_length=1)


@router.get("/registry", response_model=list[ModelRegistryEntry])
@LogManager.trace_call(level="INFO")
def list_registered_models(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    family: Literal["timesfm", "kronos", "hmm", "fusion_lgb", "qlib", "lightgbm", "gold_unified"] | None = None,
    instrument_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ModelRegistryEntry]:
    """查询 SQLite 模型注册表中的全部版本、底座血缘与 Champion 状态。"""
    return runtime.model_registry.list_models(family=family, instrument_id=instrument_id, limit=limit)


@router.post("/promote")
@LogManager.trace_call(level="INFO")
def promote_registered_model(
    payload: ModelPromoteRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> dict[str, object]:
    """校验 SHA256 与底座血缘，热切换运行期模型并将目标版本晋升为 Champion。"""
    try:
        return runtime.model_registry.promote(payload.model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.post("/rollback")
@LogManager.trace_call(level="INFO")
def rollback_registered_model(
    payload: ModelRollbackRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> dict[str, object]:
    """一键将前任 Rollback 模型恢复加载为线上 Champion。"""
    try:
        return runtime.model_registry.rollback(family=payload.family, instrument_id=payload.instrument_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/experiments", response_model=list[ExperimentRunEntry])
@LogManager.trace_call(level="INFO")
def list_ablation_experiments(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    instrument_id: str | None = None,
    experiment_code: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ExperimentRunEntry]:
    """查询 SQLite 中记录的 E00-E11 消融与滚动验证实验结果。"""
    return runtime.model_registry.list_experiments(
        instrument_id=instrument_id,
        experiment_code=experiment_code,
        limit=limit,
    )


@router.get("/fusion/pipeline/defaults", response_model=FullPipelineDefaultsResponse)
@LogManager.trace_call(level="INFO")
def get_fusion_pipeline_defaults(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    instrument_id: Annotated[
        str,
        Query(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
    ] = "CZBANK_GOLD",
    kline_interval: Annotated[Literal["day", "m60", "m15"], Query()] = "day",
    kline_product: Annotated[str | None, Query(max_length=64)] = None,
    session_mode: Annotated[SessionMode | None, Query()] = None,
) -> FullPipelineDefaultsResponse:
    """按标的、K 线口径与盘型返回全流程实验的推荐默认参数与验收摘要。"""
    if ".." in instrument_id:
        raise HTTPException(status_code=422, detail="标的编码不得包含 '..' 路径片段")
    return runtime.full_pipeline_experiment.get_defaults(
        instrument_id=instrument_id,
        kline_interval=kline_interval,
        kline_product=kline_product,
        session_mode=session_mode,
    )


@router.post("/fusion/pipeline", response_model=FullPipelineExperimentReport)
@LogManager.trace_call(level="INFO")
def run_full_fusion_pipeline_experiment(
    payload: FullPipelineExperimentRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> FullPipelineExperimentReport:
    """运行覆盖完整主流程的端到端实验：Stage A OOF+HMM → Stage B 融合训练 → E00-E11 样本外消融回测。"""

    def action() -> FullPipelineExperimentReport:
        return runtime.full_pipeline_experiment.run_full_pipeline(payload)

    return _run_training_locked(
        runtime,
        "全流程融合实验",
        action,
        job_type="fusion_pipeline",
        request_json=payload.model_dump_json(),
    )


@router.get("/gold-unified/status", response_model=GoldUnifiedStatusResponse)
@LogManager.trace_call(level="INFO")
def get_gold_unified_status(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> GoldUnifiedStatusResponse:
    """查询黄金联合模型生效版本核对、Shadow Challenger 旁路对照记录与单并发研究任务列表。"""
    verification = ActiveVersionVerificationResponse.model_validate(
        runtime.model_registry.verify_active_version(
            family="gold_unified",
            instrument_id="ALL",
        )
    )
    return GoldUnifiedStatusResponse(
        version_verification=verification,
        active_model_info=runtime.predictor.get_model_info(),
        shadow_challenger_info=runtime.predictor.get_shadow_challenger_info(),
        shadow_records=runtime.predictor.get_shadow_records(limit=limit),
        jobs=runtime.gold_unified_pipeline.list_jobs(limit=limit),
    )


@router.post("/gold-unified/jobs", response_model=TrainingJobEntry)
@LogManager.trace_call(level="INFO")
def submit_gold_unified_job(
    payload: GoldUnifiedTrainRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> TrainingJobEntry:
    """提交黄金联合预测模型（路径 A）单并发研究训练任务并入队等待后台消费者领取。"""
    try:
        return runtime.gold_unified_pipeline.submit_training_job(payload)
    except ActiveTrainingJobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except StorageError as exc:
        _LOGGER.warning("提交黄金联合训练任务时存储写入失败：%s", exc)
        raise HTTPException(status_code=503, detail=_STORAGE_ERROR_DETAIL) from None


@router.get("/gold-unified/jobs/{job_id}", response_model=TrainingJobEntry)
@LogManager.trace_call(level="INFO")
def get_gold_unified_job(
    job_id: str,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> TrainingJobEntry:
    """按任务 ID 查询黄金联合研究任务执行状态、进度与产物目录。"""
    job = runtime.gold_unified_pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"未找到训练任务：{job_id}")
    return job


@router.get("/training-jobs", response_model=list[TrainingJobEntry])
@LogManager.trace_call(level="INFO")
def list_all_training_jobs(
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[TrainingJobEntry]:
    """统一列出所有模型（LightGBM、TimesFM、融合实验、黄金联合）的持久化训练任务状态。"""
    return runtime.gold_unified_pipeline.list_jobs(limit=limit)


@router.get("/training-jobs/{job_id}", response_model=TrainingJobEntry)
@LogManager.trace_call(level="INFO")
def get_training_job(
    job_id: str,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> TrainingJobEntry:
    """按任务 ID 统一查询任意模型训练任务的持久化状态、进度与结果。"""
    job = runtime.gold_unified_pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"未找到训练任务：{job_id}")
    return job
