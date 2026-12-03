"""健康检查路由。"""

from fastapi import APIRouter

from src.commons.logging import LogManager

logger = LogManager.get_logger(__name__)

router = APIRouter()


@router.get("/health")
@LogManager.trace_call(level="INFO")
def health() -> dict[str, str]:
    """返回服务存活状态。"""
    return {"status": "ok"}
