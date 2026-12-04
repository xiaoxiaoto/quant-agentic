"""决策与风控评估 RESTful 接口路由。

触发全流水线元决策评估并输出决策指令。
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from src.apps.https.dependencies import from_request
from src.commons.logging import LogManager
from src.contracts.schemas import (
    DecisionEvaluateRequest,
    DecisionEvaluateResponse,
)
from src.runtime.dependencies import RuntimeDependencies

logger = LogManager.get_logger(__name__)

router = APIRouter(prefix="/decisions", tags=["decisions"])


@router.post("/evaluate", response_model=DecisionEvaluateResponse)
@LogManager.trace_call(level="INFO")
def evaluate_decision(
    payload: DecisionEvaluateRequest, runtime: Annotated[RuntimeDependencies, Depends(from_request)]
) -> DecisionEvaluateResponse:
    """对输入行情执行全流程特征工程、模型预测、元决策与风控核验。"""
    # 1. 提取特征
    now = datetime.now(UTC)
    if (
        max(payload.quote.quote_at, payload.quote.received_at, payload.quote.available_at or payload.quote.received_at)
        > now
    ):
        raise HTTPException(status_code=422, detail="决策报价的时间与可用时间不能晚于当前时点")
    history = runtime.quotes.query_pit_series(
        start_time=payload.quote.quote_at - timedelta(hours=max(720, runtime.settings.timesfm_context_length + 1)),
        end_time=payload.quote.quote_at,
        as_of=now,
        product_code=payload.quote.product_code,
    )
    history = [q for q in history if q.source_id == payload.quote.source_id and q.quote_id != payload.quote.quote_id]
    history.append(payload.quote)
    # 1. 提取多期限特征与基准参考价
    basis_ref_cny: float | None = None
    try:
        ref = runtime.live_quotes.latest(runtime.settings.basis_reference_product)
    except ValueError:
        ref = None
    if ref is not None and ref.unit == "CNY/g" and ref.price > 0:
        ref_vis = ref.available_at or ref.received_at
        ref_vis_utc = ref_vis.astimezone(UTC) if ref_vis.tzinfo is not None else ref_vis.replace(tzinfo=UTC)
        if ref_vis_utc <= now:
            basis_ref_cny = ref.price

    try:
        features_by_horizon = runtime.strategy_eval.extract_features_for_horizons(
            quote=payload.quote,
            history=history,
            as_of=now,
            basis_ref_cny=basis_ref_cny,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="TimesFM 未生成有效特征，请检查模型状态与连续小时行情") from exc
    if runtime.settings.timesfm_enabled and any(
        feats.timesfm_forecast_return is None for feats in features_by_horizon.values()
    ):
        raise HTTPException(status_code=503, detail="TimesFM 未生成有效特征，请检查模型状态与连续小时行情")

    # 2-4. 预测、决策与独立风控（与实盘路径对齐：透传当前风控状态、冷却与日/周已实现及浮动损益）
    snap = runtime.ledger.take_snapshot(now)
    current_risk_state, _ = runtime.state_store.load_control_state()
    last_signal_at = runtime.state_store.load_last_signal_at()
    daily_pnl, weekly_pnl = runtime.ledger.compute_period_pnl(now, payload.quote.bid_price)
    try:
        eval_res = runtime.strategy_eval.evaluate_from_features(
            quote=payload.quote,
            features_by_horizon=features_by_horizon,
            account=snap,
            target_buy_grams=payload.target_buy_grams,
            as_of=now,
            last_signal_at=last_signal_at,
            risk_state=current_risk_state,
            daily_pnl=daily_pnl,
            weekly_pnl=weekly_pnl,
            apply_portfolio_exposure_gate=True,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="已配置预测模型不可用，未生成交易建议") from exc
    if eval_res.primary_prediction is None:
        raise HTTPException(status_code=503, detail="已配置预测模型不可用，未生成交易建议")

    return DecisionEvaluateResponse(
        raw_decision=eval_res.raw_decision,
        approved_decision=eval_res.approved_decision,
        risk_violations=eval_res.risk_violations,
        prediction=eval_res.primary_prediction,
    )
