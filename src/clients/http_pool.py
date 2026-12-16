"""防泄漏异步 HTTP 代理连接池与客户端工厂。"""

from contextlib import suppress

import httpcore
import httpx
from httpcore._async.http_proxy import AsyncTunnelHTTPConnection
from httpcore._async.interfaces import AsyncConnectionInterface


class _SafeAsyncTunnelHTTPConnection(AsyncTunnelHTTPConnection):
    """在 HTTPS 代理隧道握手失败或取消时主动关闭底层连接，避免连接池槽位永久泄漏。"""

    async def handle_async_request(self, request: httpcore.Request) -> httpcore.Response:
        """代理隧道尚未就绪时捕获异常并关闭底层连接，确保连接池可立即回收槽位。"""
        if self._connected:
            return await super().handle_async_request(request)
        try:
            return await super().handle_async_request(request)
        except BaseException:
            if not self._connected:
                with suppress(BaseException):
                    await self._connection.aclose()
            raise


class _SafeAsyncHTTPProxy(httpcore.AsyncHTTPProxy):
    """使用防泄漏 HTTPS 隧道连接的异步 HTTP 代理连接池。"""

    def create_connection(self, origin: httpcore.Origin) -> AsyncConnectionInterface:
        """为 HTTPS 目标返回具备握手失败清理能力的隧道连接，HTTP 目标沿用默认行为。"""
        if origin.scheme == b"http":
            return super().create_connection(origin)
        return _SafeAsyncTunnelHTTPConnection(
            proxy_origin=self._proxy_url.origin,
            proxy_headers=self._proxy_headers,
            remote_origin=origin,
            ssl_context=self._ssl_context,
            proxy_ssl_context=self._proxy_ssl_context,
            keepalive_expiry=self._keepalive_expiry,
            http1=self._http1,
            http2=self._http2,
            network_backend=self._network_backend,
        )


class SafeAsyncHTTPClientFactory:
    """构建修复代理隧道连接泄漏问题的 httpx.AsyncClient。"""

    @classmethod
    def _patch_transport(cls, transport: object) -> None:
        """将传输层中原生 AsyncHTTPProxy 连接池替换为防泄漏版本。"""
        if not isinstance(transport, httpx.AsyncHTTPTransport):
            return
        pool = getattr(transport, "_pool", None)
        if not isinstance(pool, httpcore.AsyncHTTPProxy) or isinstance(pool, _SafeAsyncHTTPProxy):
            return
        transport._pool = _SafeAsyncHTTPProxy(
            proxy_url=pool._proxy_url,
            proxy_headers=pool._proxy_headers,
            ssl_context=pool._ssl_context,
            proxy_ssl_context=pool._proxy_ssl_context,
            max_connections=pool._max_connections,
            max_keepalive_connections=pool._max_keepalive_connections,
            keepalive_expiry=pool._keepalive_expiry,
            http1=pool._http1,
            http2=pool._http2,
            network_backend=pool._network_backend,
        )

    @classmethod
    def create(
        cls,
        *,
        timeout: httpx.Timeout | float | None = None,
        limits: httpx.Limits | None = None,
        proxy: httpx.URL | str | httpx.Proxy | None = None,
        trust_env: bool = True,
    ) -> httpx.AsyncClient:
        """创建具备防代理隧道连接泄漏能力的共享异步 HTTP 客户端。"""
        resolved_limits = (
            limits if limits is not None else httpx.Limits(max_connections=16, max_keepalive_connections=8)
        )
        client = httpx.AsyncClient(
            timeout=timeout,
            limits=resolved_limits,
            proxy=proxy,
            trust_env=trust_env,
        )
        cls._patch_transport(getattr(client, "_transport", None))
        mounts = getattr(client, "_mounts", None)
        if isinstance(mounts, dict):
            for transport in mounts.values():
                cls._patch_transport(transport)
        return client
