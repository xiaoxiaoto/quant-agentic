"""验证 HTTPS 代理隧道握手失败时不会泄漏连接池槽位并触发 PoolTimeout。"""

import asyncio

import httpx
import pytest

from src.clients.http_pool import SafeAsyncHTTPClientFactory


def test_proxy_tunnel_tls_failure_does_not_leak_pool_slots() -> None:
    """代理返回 CONNECT 200 后 TLS 握手失败时，连接槽必须立即回收而不触发 PoolTimeout。"""

    async def _run() -> None:
        async def fake_proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                # 写入非法 TLS 载荷触发客户端 start_tls 失败，模拟代理中断或网络异常。
                writer.write(b"NOT_A_VALID_TLS_RECORD\r\n")
                await writer.drain()
                await asyncio.sleep(0.05)
            finally:
                writer.close()

        server = await asyncio.start_server(fake_proxy, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async with server:
            client = SafeAsyncHTTPClientFactory.create(
                timeout=httpx.Timeout(connect=1.0, read=1.0, write=1.0, pool=0.5),
                limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
                proxy=f"http://127.0.0.1:{port}",
                trust_env=False,
            )
            try:
                # 连续触发 5 次超过 max_connections=2 的 TLS 失败，绝不应出现 PoolTimeout。
                for _ in range(5):
                    with pytest.raises(httpx.HTTPError) as exc_info:
                        await client.get("https://example.test/")
                    assert not isinstance(exc_info.value, httpx.PoolTimeout)

                transport = client._transport
                assert isinstance(transport, httpx.AsyncHTTPTransport)
                pool = transport._pool
                assert len(pool.connections) == 0  # type: ignore[attr-defined]
            finally:
                await client.aclose()

    asyncio.run(_run())


def test_safe_factory_works_without_proxy() -> None:
    """无代理配置下工厂应正常创建标准异步客户端。"""

    async def _run() -> None:
        client = SafeAsyncHTTPClientFactory.create(timeout=5.0, trust_env=False)
        try:
            assert isinstance(client, httpx.AsyncClient)
        finally:
            await client.aclose()

    asyncio.run(_run())
