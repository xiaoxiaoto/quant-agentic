"""模型状态查询与新闻大模型提取入口。"""

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query

from src.agents.news import NewsAgentError
from src.clients.jd_gold import JDGoldError
from src.contracts.domains.event import MacroCalendarEvent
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
from src.runtime.dependencies import RuntimeDependencies

router = APIRouter(prefix="/models", tags=["models"])
_LOGGER = logging.getLogger(__name__)
_STORAGE_ERROR_DETAIL = "模型文件读写失败，请检查服务端存储状态"


@router.get("/status")
def model_status(
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
) -> dict[str, object]:
    """返回实际模型来源，不回传密钥或服务地址。"""
    return {
        "predictor": runtime.model.get_model_info()
        if runtime.model
        else {
            "model_version": "heuristic_v1",
            "is_calibrated": False,
        },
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
def get_news_overview(
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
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
def register_macro_event(
    payload: MacroEventCreateRequest,
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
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
async def sync_jd_news_flash(
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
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
async def extract_news(
    payload: NewsExtractRequest,
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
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
) -> T:
    """获取模型训练锁后执行动作，并将参数校验与文件读写异常映射为统一 HTTP 错误。"""
    if not runtime.training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="当前已有模型训练任务正在运行，请稍后重试")
    try:
        return action()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except OSError as exc:
        _LOGGER.warning("%s文件读写失败：%s (errno=%s)", action_label, type(exc).__name__, exc.errno)
        raise HTTPException(status_code=500, detail=_STORAGE_ERROR_DETAIL) from None
    finally:
        runtime.training_lock.release()


@router.post("/train", response_model=TrainingPipelineReport)
def run_training_pipeline(
    payload: TrainingPipelineRequest,
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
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
            product_code=payload.product_code,
            reference_product_code=payload.reference_product_code,
            spread_pct=payload.spread_pct,
            horizons=payload.horizons,
            n_splits=payload.n_splits,
            num_boost_round=payload.num_boost_round,
            learning_rate=payload.learning_rate,
            max_depth=payload.max_depth,
            num_leaves=payload.num_leaves,
            min_data_in_leaf=payload.min_data_in_leaf,
            reg_alpha=payload.reg_alpha,
            reg_lambda=payload.reg_lambda,
            feature_fraction=payload.feature_fraction,
            bagging_fraction=payload.bagging_fraction,
            confidence_level=payload.confidence_level,
            export_samples_path=export_path,
            output_model_dir=model_dir,
            exclude_synthetic=payload.exclude_synthetic,
        )

    return _run_training_locked(runtime, "模型训练流水线", action)


@router.post("/lightgbm/samples", response_model=LightGBMSamplesReport)
def build_lightgbm_samples(
    payload: LightGBMSamplesRequest,
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
) -> LightGBMSamplesReport:
    """LightGBM 工作流节点 1：构建 PIT 训练样本并导出为 JSONL 文件。"""

    def action() -> LightGBMSamplesReport:
        export_path = str(
            runtime.resolve_export_path(payload.export_samples_path)
            if payload.export_samples_path is not None
            else runtime.default_lightgbm_samples_export_path()
        )
        return runtime.training_pipeline.build_and_export_samples(
            product_code=payload.product_code,
            reference_product_code=payload.reference_product_code,
            spread_pct=payload.spread_pct,
            horizons=payload.horizons,
            export_samples_path=export_path,
            exclude_synthetic=payload.exclude_synthetic,
        )

    return _run_training_locked(runtime, "LightGBM 样本导出", action)


@router.post("/lightgbm/validate", response_model=LightGBMValidateReport)
def validate_lightgbm_samples(
    payload: LightGBMValidateRequest,
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
) -> LightGBMValidateReport:
    """LightGBM 工作流节点 2：对 PIT 样本执行 Walk-Forward 样本外滚动验证。"""

    def action() -> LightGBMValidateReport:
        samples_path = (
            str(runtime.resolve_samples_input_path(payload.samples_path)) if payload.samples_path is not None else None
        )
        return runtime.training_pipeline.validate_samples(
            samples_path=samples_path,
            product_code=payload.product_code,
            reference_product_code=payload.reference_product_code,
            spread_pct=payload.spread_pct,
            horizons=payload.horizons,
            n_splits=payload.n_splits,
            num_boost_round=payload.num_boost_round,
            learning_rate=payload.learning_rate,
            max_depth=payload.max_depth,
            num_leaves=payload.num_leaves,
            min_data_in_leaf=payload.min_data_in_leaf,
            reg_alpha=payload.reg_alpha,
            reg_lambda=payload.reg_lambda,
            feature_fraction=payload.feature_fraction,
            bagging_fraction=payload.bagging_fraction,
            confidence_level=payload.confidence_level,
            exclude_synthetic=payload.exclude_synthetic,
        )

    return _run_training_locked(runtime, "LightGBM 样本验证", action)


@router.post("/lightgbm/train", response_model=LightGBMTrainReport)
def train_lightgbm_model(
    payload: LightGBMTrainRequest,
    runtime: Annotated[RuntimeDependencies, Depends(RuntimeDependencies.from_request)],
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
            samples_path=samples_path,
            product_code=payload.product_code,
            reference_product_code=payload.reference_product_code,
            spread_pct=payload.spread_pct,
            horizons=payload.horizons,
            num_boost_round=payload.num_boost_round,
            learning_rate=payload.learning_rate,
            max_depth=payload.max_depth,
            num_leaves=payload.num_leaves,
            min_data_in_leaf=payload.min_data_in_leaf,
            reg_alpha=payload.reg_alpha,
            reg_lambda=payload.reg_lambda,
            feature_fraction=payload.feature_fraction,
            bagging_fraction=payload.bagging_fraction,
            confidence_level=payload.confidence_level,
            output_model_dir=model_dir,
            exclude_synthetic=payload.exclude_synthetic,
        )

    return _run_training_locked(runtime, "LightGBM 模型训练", action)
