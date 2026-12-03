"""HTTP 入口层 FastAPI 依赖、访问安全校验与校验异常处理器。"""

from __future__ import annotations

import hmac
from math import isfinite
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.commons.logging import LogManager
from src.runtime.dependencies import RuntimeDependencies

logger = LogManager.get_logger(__name__)


def from_request(request: Request) -> RuntimeDependencies:
    """读取当前应用已装配的依赖容器；容器未就绪时显式返回 503。"""
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="应用运行时容器尚未就绪")
    return runtime


def verify_cross_site_write(request: Request, allowed_origins: tuple[str, ...] = ()) -> None:
    """拦截并拒绝未在白名单中的跨站写入请求（POST/PUT/PATCH/DELETE）。"""
    if request.method.upper() not in {"POST", "PUT", "PATCH", "DELETE"}:
        return

    allowed = {item.strip().rstrip("/").lower() for item in allowed_origins if item.strip()}
    if "*" in allowed:
        return

    def normalize_host(host_str: str, scheme: str) -> str:
        normalized = host_str.strip().lower()
        if scheme == "http" and normalized.endswith(":80"):
            return normalized[:-3]
        if scheme == "https" and normalized.endswith(":443"):
            return normalized[:-4]
        return normalized

    # 收集受信任的服务端自身访问来源（兼顾直连与多跳反向代理环境）
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    request_scheme = (forwarded_proto or request.url.scheme or "http").lower()

    forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip().lower()
    direct_host = (request.headers.get("host") or request.url.netloc or "").strip().lower()

    valid_hosts = set()
    for raw_h in (forwarded_host, direct_host):
        if raw_h:
            valid_hosts.add(raw_h)
            valid_hosts.add(normalize_host(raw_h, request_scheme))

    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    raw_origin = request.headers.get("origin", "").strip()
    raw_referer = request.headers.get("referer", "").strip()

    # 1. 优先校验 Origin 标头
    if raw_origin:
        normalized_origin = raw_origin.rstrip("/").lower()
        if normalized_origin in allowed:
            return
        if normalized_origin == "null":
            logger.warning("拒绝跨站写入请求 method=%s path=%s reason=null_origin", request.method, request.url.path)
            raise HTTPException(status_code=403, detail="拒绝跨站写入请求")
        parsed_origin = urlparse(raw_origin)
        origin_scheme = (parsed_origin.scheme or "").lower()
        origin_host = normalize_host(parsed_origin.netloc or "", origin_scheme)
        if sec_fetch_site == "cross-site":
            logger.warning(
                "拒绝跨站写入请求 method=%s path=%s reason=sec_fetch_cross_site", request.method, request.url.path
            )
            raise HTTPException(status_code=403, detail="拒绝跨站写入请求")
        if not origin_host or origin_host not in valid_hosts or origin_scheme != request_scheme:
            logger.warning(
                "拒绝跨站写入请求 method=%s path=%s reason=origin_mismatch", request.method, request.url.path
            )
            raise HTTPException(status_code=403, detail="拒绝跨站写入请求")
        return

    # 2. 缺失 Origin 时回退校验 Referer 标头
    if raw_referer:
        parsed_ref = urlparse(raw_referer)
        ref_scheme = (parsed_ref.scheme or "").lower()
        ref_netloc = (parsed_ref.netloc or "").lower()
        ref_host = normalize_host(ref_netloc, ref_scheme)
        ref_origin = f"{ref_scheme}://{ref_netloc}".rstrip("/").lower() if ref_scheme and ref_netloc else ""
        if ref_origin and ref_origin in allowed:
            return
        if sec_fetch_site == "cross-site":
            raise HTTPException(status_code=403, detail="拒绝跨站写入请求")
        if not ref_host or ref_host not in valid_hosts or ref_scheme != request_scheme:
            raise HTTPException(status_code=403, detail="拒绝跨站写入请求")
        return

    # 3. 若无 Origin 亦无 Referer，但浏览器明确声明 Sec-Fetch-Site: cross-site，则坚决拦截
    if sec_fetch_site == "cross-site":
        raise HTTPException(status_code=403, detail="拒绝跨站写入请求")


def verify_api_access(request: Request, runtime: RuntimeDependencies | None = None) -> None:
    """校验 API 访问令牌及浏览器写请求同源约束，防止未授权访问与跨站请求伪造。"""
    effective_runtime = runtime if runtime is not None else from_request(request)

    # 1. 优先校验跨站写入约束（POST/PUT/PATCH/DELETE）
    verify_cross_site_write(request, effective_runtime.settings.allowed_origins)

    # 2. 校验 API 访问令牌（若配置）
    expected = effective_runtime.settings.api_auth_token.get_secret_value().strip()
    if expected:
        auth_header = request.headers.get("authorization", "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        api_key = request.headers.get("x-api-key", "").strip()
        provided = bearer or api_key
        if not provided or not hmac.compare_digest(provided, expected):
            logger.warning("拒绝未授权 API 请求 method=%s path=%s", request.method, request.url.path)
            raise HTTPException(status_code=401, detail="缺少或无效的 API 访问令牌")


async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """避免无穷大等原始输入使校验错误响应序列化失败。"""
    logger.warning(
        "HTTP 请求参数校验失败 method=%s path=%s error_count=%d",
        _request.method,
        _request.url.path,
        len(exc.errors()),
    )
    detail = jsonable_encoder(
        exc.errors(), custom_encoder={float: lambda value: value if isfinite(value) else str(value)}
    )
    return JSONResponse(status_code=422, content={"detail": detail})
