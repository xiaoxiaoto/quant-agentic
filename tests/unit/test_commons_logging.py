"""公共日志基础组件（src.commons.logging）单元测试。"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from pathlib import Path

import pytest

from src.commons.logging import JsonLogFormatter, LogContext, LogManager, SensitiveDataFilter


def test_log_context_bind_and_nested_restore() -> None:
    """绑定与嵌套绑定 trace_id 后，退出作用域应自动恢复。"""
    assert LogContext.get_trace_id() == "-"
    with LogContext.bind("req-001") as outer:
        assert outer == "req-001"
        assert LogContext.get_trace_id() == "req-001"
        with LogContext.bind("req-002") as inner:
            assert inner == "req-002"
            assert LogContext.get_trace_id() == "req-002"
        assert LogContext.get_trace_id() == "req-001"
    assert LogContext.get_trace_id() == "-"


def test_sensitive_data_filter_redacts_secrets_and_injects_trace_id() -> None:
    """脱敏过滤器应屏蔽 Bearer/token/password/cookie 且保留正常文本。"""
    flt = SensitiveDataFilter()
    with LogContext.bind("trace-abc"):
        record = logging.LogRecord(
            name="test.security",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="auth=%s password=%s cookie=%s api_key=%s",
            args=("Bearer sk-secret123456", "myPass999", "pt_key=xyz123", "ak_live_9876"),
            exc_info=None,
        )
        assert flt.filter(record) is True
        assert getattr(record, "trace_id", None) == "trace-abc"
        rendered = record.getMessage()
        assert "sk-secret123456" not in rendered
        assert "myPass999" not in rendered
        assert "pt_key=xyz123" not in rendered
        assert "ak_live_9876" not in rendered
        assert "Bearer ***" in rendered
        assert "password=***" in rendered
        assert "cookie=***" in rendered
        assert "api_key=***" in rendered


def test_json_log_formatter_outputs_structured_line() -> None:
    """JSON 格式化器应输出包含 timestamp、level、logger、trace_id 与 message 的单行 JSON。"""
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="quant.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=10,
        msg="hello %s",
        args=("gold",),
        exc_info=None,
    )
    record.trace_id = "t-42"
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "WARNING"
    assert parsed["logger"] == "quant.test"
    assert parsed["trace_id"] == "t-42"
    assert parsed["message"] == "hello gold"
    assert "timestamp" in parsed


def test_log_manager_configure_file_and_idempotency(tmp_path: Path) -> None:
    """LogManager 应支持文本/JSON 文件轮转输出，且重复调用不重复挂载处理器。"""
    log_file = tmp_path / "logs" / "app.log"
    LogManager.configure(level="INFO", json_format=True, log_file=log_file, force=True)
    managed_count_first = sum(
        1 for handler in logging.getLogger().handlers if getattr(handler, "_quant_agentic_managed", False)
    )
    assert managed_count_first == 2

    # 非 force 重复调用保持幂等，不增加新处理器
    LogManager.configure(level="DEBUG", json_format=False, log_file=log_file, force=False)
    managed_count_second = sum(
        1 for handler in logging.getLogger().handlers if getattr(handler, "_quant_agentic_managed", False)
    )
    assert managed_count_second == 2

    logger = LogManager.get_logger("test.commons.file")
    with LogContext.bind("job-77"):
        logger.info("token=super_secret_token status=ok")

    for handler in logging.getLogger().handlers:
        handler.flush()

    lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    entry = json.loads(lines[-1])
    assert entry["trace_id"] == "job-77"
    assert entry["logger"] == "test.commons.file"
    assert "super_secret_token" not in entry["message"]
    assert "token=***" in entry["message"]

    # 恢复默认控制台配置，避免影响后续测试
    LogManager.configure(level="INFO", json_format=False, force=True)


def test_mask_secret_helper() -> None:
    """mask_secret 应对长短敏感字符串做合理脱敏。"""
    assert LogManager.mask_secret("") == ""
    assert LogManager.mask_secret("abcd") == "***"
    assert LogManager.mask_secret("abcdef1234") == "ab***34"


def test_trace_class_logs_sync_async_and_redacts_args(caplog) -> None:
    """trace_class 应统一记录同步/异步公开方法进出耗时，并脱敏敏感参数。"""

    @LogManager.trace_class(level="INFO")
    class DemoService:
        def _helper(self) -> int:
            return 1

        def compute(self, symbol: str, api_key: str) -> str:
            return f"{symbol}:{len(api_key)}"

        @classmethod
        def class_action(cls, count: int) -> int:
            return count * 2

        @staticmethod
        def static_fail(token: str) -> None:
            raise ValueError("boom")

        async def fetch(self, code: str) -> dict[str, str]:
            return {"code": code}

    svc = DemoService()
    with caplog.at_level(logging.INFO, logger=DemoService.__module__):
        assert svc._helper() == 1
        assert svc.compute("AU9999", "super-secret-key") == "AU9999:16"
        assert DemoService.class_action(3) == 6
        assert asyncio.run(svc.fetch("CMBC-JCJ")) == {"code": "CMBC-JCJ"}
        with pytest.raises(ValueError, match="boom"):
            DemoService.static_fail("secret-token")

    messages = [record.getMessage() for record in caplog.records]
    assert not any("_helper" in msg for msg in messages)
    assert any("开始调用" in msg and "compute" in msg and "api_key=***" in msg for msg in messages)
    assert not any("super-secret-key" in msg for msg in messages)
    assert any("完成调用" in msg and "compute" in msg and "耗时=" in msg for msg in messages)
    assert any("开始调用" in msg and "class_action" in msg for msg in messages)
    assert any("完成调用" in msg and "fetch" in msg and "dict(len=1)" in msg for msg in messages)
    assert any("调用异常" in msg and "static_fail" in msg and "ValueError: boom" in msg for msg in messages)
    assert not any("secret-token" in msg for msg in messages)


def test_trace_call_preserves_signature_and_idempotency(caplog) -> None:
    """trace_call 应保留函数签名并支持重复装饰幂等。"""

    @LogManager.trace_call(level="INFO")
    def greet(name: str, retries: int = 1) -> str:
        return f"hi {name} x{retries}"

    wrapped_again = LogManager.trace_call(greet, level="INFO")
    assert wrapped_again is greet
    assert list(inspect.signature(greet).parameters.keys()) == ["name", "retries"]

    with caplog.at_level(logging.INFO, logger=greet.__module__):
        assert greet("gold", retries=2) == "hi gold x2"

    messages = [record.getMessage() for record in caplog.records]
    assert sum("开始调用" in msg and "greet" in msg for msg in messages) == 1
    assert sum("完成调用" in msg and "greet" in msg for msg in messages) == 1
