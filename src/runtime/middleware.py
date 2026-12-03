"""HTTP 请求追踪标识绑定与访问日志中间件。"""

from __future__ import annotations

import time
from uuid import uuid4

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from src.commons.logging import LogContext, LogManager

logger = LogManager.get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """为每个 HTTP 请求绑定 trace_id 并记录进入、完成与异常耗时日志。"""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """拦截 HTTP 请求，注入追踪上下文并记录关键生命周期节点。"""
        incoming_trace = (request.headers.get("x-trace-id") or request.headers.get("x-request-id") or "").strip()
        trace_id = incoming_trace or uuid4().hex[:12]
        method = request.method
        path = request.url.path
        start = time.perf_counter()

        with LogContext.bind(trace_id):
            logger.info("HTTP 请求开始 method=%s path=%s", method, path)
            try:
                response = await call_next(request)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                logger.exception(
                    "HTTP 请求异常 method=%s path=%s 耗时=%.2fms error_type=%s",
                    method,
                    path,
                    elapsed_ms,
                    type(exc).__name__,
                )
                raise
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            response.headers.setdefault("X-Trace-Id", trace_id)
            logger.info(
                "HTTP 请求完成 method=%s path=%s status=%d 耗时=%.2fms",
                method,
                path,
                response.status_code,
                elapsed_ms,
            )
            return response
