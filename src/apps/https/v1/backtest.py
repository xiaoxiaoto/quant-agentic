"""历史回测与经济可行性分析 RESTful 接口路由。"""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from src.apps.https.dependencies import from_request
from src.commons.logging import LogManager
from src.contracts.domains.benchmark import BacktestSummary
from src.contracts.domains.product import FeeRule, ProductConfig
from src.contracts.schemas import (
    BacktestRunRequest,
    FeasibilityReportResponse,
    FeasibilityRequest,
    FeasibilityRowResponse,
)
from src.runtime.dependencies import RuntimeDependencies
from src.services.decision.feasibility import FeasibilityAnalyzer

logger = LogManager.get_logger(__name__)

router = APIRouter(prefix="/backtest", tags=["backtest"])
_LOGGER = logger
_STORAGE_ERROR_DETAIL = "回测文件读写失败，请检查服务端存储状态"


def _safe_quotes_label(quotes_file: Path, data_dir: Path) -> str:
    """返回不暴露宿主机数据目录前缀的安全行情文件标识。"""
    return "." if quotes_file == data_dir.resolve() else quotes_file.name


def _sanitize_quotes_error(detail: str, quotes_file: Path | None, data_dir: Path) -> str:
    """剥离异常消息中的宿主机数据目录绝对路径，仅保留安全文件名或相对标识。"""
    sanitized = detail
    resolved_root = data_dir.resolve()
    if quotes_file is not None:
        sanitized = sanitized.replace(str(quotes_file), _safe_quotes_label(quotes_file, data_dir))
    for root in dict.fromkeys((resolved_root, data_dir)):
        if not root.is_absolute() or len(root.parts) <= 1:
            continue
        root_str = str(root)
        sanitized = sanitized.replace(f"{root_str}/", "").replace(f"{root_str}\\", "").replace(root_str, ".")
    return sanitized


@router.post("/run", response_model=BacktestSummary)
@LogManager.trace_call(level="INFO")
def run_backtest(
    payload: BacktestRunRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> BacktestSummary:
    """运行历史 PIT 回测并与被动基准策略进行横向对比。"""
    settings = runtime.settings
    if not runtime.backtest_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="当前已有回测任务正在运行，请稍后重试")
    quotes_file: Path | None = None
    try:
        quotes_file = runtime.resolve_data_path(payload.quotes_file) if payload.quotes_file is not None else None
        predictor = runtime.build_lightgbm_predictor(payload.model_dir) if payload.model_dir is not None else None
        return runtime.backtest.run(
            product_code=payload.product_code,
            start_time=payload.start_time,
            end_time=payload.end_time,
            quotes_file=quotes_file,
            initial_cash=payload.initial_cash or settings.default_initial_cash,
            trade_grams_per_order=payload.trade_grams or settings.default_trade_grams,
            dca_step_interval=payload.dca_step_interval,
            predictor=predictor,
            allow_cross_source=payload.allow_cross_source,
            edge_threshold=payload.edge_threshold,
            use_lcb_gate=payload.use_lcb_gate,
            apply_news_risk=payload.apply_news_risk,
        )
    except FileNotFoundError:
        detail = (
            f"未找到回测行情文件：{_safe_quotes_label(quotes_file, settings.resolved_data_dir)}"
            if quotes_file is not None
            else "未找到所需的回测文件"
        )
        raise HTTPException(status_code=404, detail=detail) from None
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=_sanitize_quotes_error(str(exc), quotes_file, settings.resolved_data_dir),
        ) from None
    except OSError as exc:
        _LOGGER.warning("回测文件读写失败：%s (errno=%s)", type(exc).__name__, exc.errno)
        raise HTTPException(status_code=500, detail=_STORAGE_ERROR_DETAIL) from None
    finally:
        runtime.backtest_lock.release()


@router.post("/feasibility", response_model=FeasibilityReportResponse)
@LogManager.trace_call(level="INFO")
def run_feasibility(
    payload: FeasibilityRequest,
    runtime: Annotated[RuntimeDependencies, Depends(from_request)],
) -> FeasibilityReportResponse:
    """按当前配置费率与指定波动率/点差情景运行经济可行性测算。"""
    fee_rule = FeeRule(
        buy_fee_rate=runtime.settings.buy_fee_rate,
        sell_fee_rate=runtime.settings.sell_fee_rate,
    )
    analyzer = FeasibilityAnalyzer(product_config=ProductConfig(fee_rule=fee_rule))
    report = analyzer.analyze(
        annual_volatility=payload.annual_volatility,
        spread_scenarios=tuple(payload.spread_scenarios),
    )
    return FeasibilityReportResponse(
        annual_volatility=report.annual_volatility,
        trading_hours_per_year=report.trading_hours_per_year,
        buy_fee_rate=report.buy_fee_rate,
        sell_fee_rate=report.sell_fee_rate,
        spread_scenarios=report.spread_scenarios,
        has_viable_period=report.has_viable_period(),
        rows=[
            FeasibilityRowResponse(
                holding_period=row.holding_period,
                trading_hours=row.trading_hours,
                sigma_h=row.sigma_h,
                typical_move_m=row.typical_move_m,
                spread_pct=row.spread_pct,
                total_cost_pct=row.total_cost_pct,
                required_accuracy=row.required_accuracy,
                assessment=row.assessment,
            )
            for row in report.rows
        ],
    )
