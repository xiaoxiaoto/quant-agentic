"""公共日志处理基础组件。

提供全项目可复用的日志上下文、敏感信息脱敏过滤器、格式化器以及统一日志管理器，
位于最底层 `commons`，不依赖任何业务或配置层模块。
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import re
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from enum import Enum
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, ClassVar, ParamSpec, TypeVar, overload

_P = ParamSpec("_P")
_R = TypeVar("_R")
_ClsT = TypeVar("_ClsT", bound=type)


class LogContext:
    """基于 ContextVar 的请求/任务级日志上下文（如 trace_id）。"""

    _TRACE_ID: ClassVar[ContextVar[str]] = ContextVar("quant_agentic_trace_id", default="-")

    @classmethod
    def get_trace_id(cls) -> str:
        """获取当前上下文的追踪标识，未绑定时返回 ``-``。"""
        return cls._TRACE_ID.get()

    @classmethod
    def set_trace_id(cls, trace_id: str) -> Token[str]:
        """在当前上下文写入追踪标识并返回用于恢复的令牌。"""
        cleaned = trace_id.strip() or "-"
        return cls._TRACE_ID.set(cleaned)

    @classmethod
    def reset_trace_id(cls, token: Token[str]) -> None:
        """根据令牌恢复上一层上下文的追踪标识。"""
        cls._TRACE_ID.reset(token)

    @classmethod
    @contextmanager
    def bind(cls, trace_id: str) -> Generator[str, None, None]:
        """在上下文作用域内绑定 trace_id，退出时自动还原。"""
        cleaned = trace_id.strip() or "-"
        token = cls._TRACE_ID.set(cleaned)
        try:
            yield cleaned
        finally:
            cls._TRACE_ID.reset(token)


class SensitiveDataFilter(logging.Filter):
    """日志脱敏与上下文注入过滤器，防止凭据、令牌或 Cookie 写入日志。"""

    _BEARER_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"(?i)(Bearer\s+)([A-Za-z0-9._~+/=-]{4,})",
    )
    _KEY_VALUE_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"(?i)((?:api[_-]?key|token|password|passwd|secret|cookie|authorization)\s*[:=]\s*['\"]?)([^'\"\s,;]+)",
    )

    @classmethod
    def _redact_text(cls, text: str) -> str:
        """对文本中的常见敏感凭据片段执行脱敏替换。"""
        redacted = cls._BEARER_PATTERN.sub(r"\1***", text) if "bearer" in text.lower() else text
        if ":" in redacted or "=" in redacted:
            return cls._KEY_VALUE_PATTERN.sub(r"\1***", redacted)
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        """注入 trace_id 并对日志最终渲染消息执行脱敏。"""
        record.trace_id = LogContext.get_trace_id()
        if isinstance(record.msg, str):
            rendered = record.getMessage() if record.args else record.msg
            if ":" in rendered or "=" in rendered or "bearer" in rendered.lower():
                sanitized = self._redact_text(rendered)
                if sanitized != rendered:
                    record.msg = sanitized
                    record.args = None
        return True


class JsonLogFormatter(logging.Formatter):
    """结构化单行 JSON 日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        """将日志记录序列化为包含 UTC 时间戳与追踪标识的 JSON 字符串。"""
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": getattr(record, "trace_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class LogManager:
    """应用统一日志配置与获取入口。"""

    _DEFAULT_FORMAT: ClassVar[str] = "%(asctime)s | %(levelname)-8s | %(trace_id)s | %(name)s | %(message)s"
    _DEFAULT_DATEFMT: ClassVar[str] = "%Y-%m-%d %H:%M:%S"
    _HANDLER_TAG: ClassVar[str] = "_quant_agentic_managed"
    _TRACED_ATTR: ClassVar[str] = "_quant_agentic_traced"
    _MAX_VALUE_PREVIEW: ClassVar[int] = 80
    _SENSITIVE_ARG_KEYWORDS: ClassVar[tuple[str, ...]] = (
        "password",
        "passwd",
        "secret",
        "token",
        "cookie",
        "api_key",
        "apikey",
        "authorization",
        "credential",
        "headers",
    )
    _configured: ClassVar[bool] = False

    @classmethod
    def _resolve_level(cls, level: str | int) -> int:
        """解析日志级别字符串或整型值，非法值回退为 INFO。"""
        if isinstance(level, int):
            return level
        normalized = level.strip().upper()
        resolved = logging.getLevelName(normalized)
        return resolved if isinstance(resolved, int) else logging.INFO

    @classmethod
    def _build_formatter(cls, *, json_format: bool) -> logging.Formatter:
        """按配置构造文本或 JSON 格式化器。"""
        if json_format:
            return JsonLogFormatter()
        return logging.Formatter(fmt=cls._DEFAULT_FORMAT, datefmt=cls._DEFAULT_DATEFMT)

    @classmethod
    def _clear_managed_handlers(cls, root_logger: logging.Logger) -> None:
        """仅清理本管理器挂载的处理器，避免破坏测试框架的 caplog 处理器。"""
        for handler in list(root_logger.handlers):
            if getattr(handler, cls._HANDLER_TAG, False):
                root_logger.removeHandler(handler)
                handler.close()

    @classmethod
    def _is_sensitive_arg(cls, name: str) -> bool:
        """判断参数名是否包含敏感凭据关键字。"""
        lowered = name.lower()
        return any(keyword in lowered for keyword in cls._SENSITIVE_ARG_KEYWORDS)

    @classmethod
    def _summarize_value(cls, value: object) -> str:
        """生成紧凑、安全的参数或返回值摘要，避免大对象序列化拖慢热路径。"""
        if value is None or isinstance(value, (bool, int, float)):
            return repr(value)
        if isinstance(value, Enum):
            return repr(value.value)
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, str):
            cleaned = value.replace("\n", "\\n")
            if len(cleaned) > cls._MAX_VALUE_PREVIEW:
                return f"{cleaned[: cls._MAX_VALUE_PREVIEW]!r}...(len={len(value)})"
            return repr(cleaned)
        if isinstance(value, (bytes, bytearray)):
            return f"bytes(len={len(value)})"
        if isinstance(value, dict):
            return f"dict(len={len(value)})"
        if isinstance(value, (list, tuple, set, frozenset)):
            return f"{type(value).__name__}(len={len(value)})"
        shape = getattr(value, "shape", None)
        if shape is not None:
            return f"{type(value).__name__}(shape={shape})"
        return type(value).__name__

    @classmethod
    def _extract_param_meta(
        cls,
        func: Callable[..., Any],
        *,
        skip_first: bool,
    ) -> tuple[tuple[str, ...], tuple[bool, ...]]:
        """在装饰阶段一次性解析参数名与敏感标记，避免每次调用重复反射签名。"""
        try:
            signature = inspect.signature(func)
            param_names = tuple(signature.parameters.keys())
        except (TypeError, ValueError):
            param_names = ()
        effective_names = param_names[1:] if skip_first and param_names else param_names
        effective_sensitive = tuple(cls._is_sensitive_arg(name) for name in effective_names)
        return effective_names, effective_sensitive

    @classmethod
    def _format_call_args(
        cls,
        effective_names: tuple[str, ...],
        effective_sensitive: tuple[bool, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        skip_first: bool,
    ) -> str:
        """格式化函数调用入参摘要，对敏感参数自动脱敏并限制展示数量。"""
        effective_args = args[1:] if skip_first and args else args
        name_count = len(effective_names)

        parts: list[str] = []
        for idx, value in enumerate(effective_args):
            if len(parts) >= 6:
                parts.append("...")
                break
            if idx < name_count:
                name = effective_names[idx]
                is_sensitive = effective_sensitive[idx]
            else:
                name = f"arg{idx}"
                is_sensitive = False
            if is_sensitive:
                parts.append(f"{name}=***")
            else:
                parts.append(f"{name}={cls._summarize_value(value)}")

        if len(parts) < 6 and kwargs:
            for key, value in kwargs.items():
                if len(parts) >= 6:
                    parts.append("...")
                    break
                if cls._is_sensitive_arg(key):
                    parts.append(f"{key}=***")
                else:
                    parts.append(f"{key}={cls._summarize_value(value)}")

        return ", ".join(parts)

    @classmethod
    def _wrap_callable(
        cls,
        func: Callable[..., Any],
        *,
        logger_name: str | None,
        level: int,
        error_level: int,
        skip_first: bool,
    ) -> Callable[..., Any]:
        """为同步或异步可调用对象包装调用前后与异常日志。"""
        if getattr(func, cls._TRACED_ATTR, False):
            return func
        if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            return func

        resolved_logger_name = logger_name or getattr(func, "__module__", __name__)
        qualname = getattr(func, "__qualname__", getattr(func, "__name__", "<callable>"))
        target_logger = logging.getLogger(resolved_logger_name)
        effective_names, effective_sensitive = cls._extract_param_meta(func, skip_first=skip_first)
        is_enabled_for = target_logger.isEnabledFor
        log_record = target_logger.log
        perf_counter = time.perf_counter

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                enabled = is_enabled_for(level)
                start = perf_counter()
                if enabled:
                    arg_summary = cls._format_call_args(
                        effective_names, effective_sensitive, args, kwargs, skip_first=skip_first
                    )
                    log_record(level, "开始调用 %s(%s)", qualname, arg_summary)
                try:
                    result = await func(*args, **kwargs)
                except Exception as exc:
                    if is_enabled_for(error_level):
                        elapsed_ms = (perf_counter() - start) * 1000.0
                        log_record(
                            error_level,
                            "调用异常 %s 耗时=%.2fms error=%s: %s",
                            qualname,
                            elapsed_ms,
                            type(exc).__name__,
                            exc,
                        )
                    raise
                if enabled:
                    elapsed_ms = (perf_counter() - start) * 1000.0
                    log_record(
                        level,
                        "完成调用 %s 耗时=%.2fms result=%s",
                        qualname,
                        elapsed_ms,
                        cls._summarize_value(result),
                    )
                return result

            setattr(async_wrapper, cls._TRACED_ATTR, True)
            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            enabled = is_enabled_for(level)
            start = perf_counter()
            if enabled:
                arg_summary = cls._format_call_args(
                    effective_names, effective_sensitive, args, kwargs, skip_first=skip_first
                )
                log_record(level, "开始调用 %s(%s)", qualname, arg_summary)
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                if is_enabled_for(error_level):
                    elapsed_ms = (perf_counter() - start) * 1000.0
                    log_record(
                        error_level,
                        "调用异常 %s 耗时=%.2fms error=%s: %s",
                        qualname,
                        elapsed_ms,
                        type(exc).__name__,
                        exc,
                    )
                raise
            if enabled:
                elapsed_ms = (perf_counter() - start) * 1000.0
                log_record(
                    level,
                    "完成调用 %s 耗时=%.2fms result=%s",
                    qualname,
                    elapsed_ms,
                    cls._summarize_value(result),
                )
            return result

        setattr(sync_wrapper, cls._TRACED_ATTR, True)
        return sync_wrapper

    @classmethod
    def configure(
        cls,
        *,
        level: str | int = "INFO",
        json_format: bool = False,
        log_file: Path | str | None = None,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
        force: bool = False,
    ) -> None:
        """初始化根日志器处理器、格式与脱敏过滤器；默认幂等执行。"""
        if cls._configured and not force:
            return

        root_logger = logging.getLogger()
        cls._clear_managed_handlers(root_logger)

        resolved_level = cls._resolve_level(level)
        formatter = cls._build_formatter(json_format=json_format)
        sensitive_filter = SensitiveDataFilter()

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(sensitive_filter)
        setattr(stream_handler, cls._HANDLER_TAG, True)
        root_logger.addHandler(stream_handler)

        if log_file is not None:
            file_path = Path(log_file)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(sensitive_filter)
            setattr(file_handler, cls._HANDLER_TAG, True)
            root_logger.addHandler(file_handler)

        root_logger.setLevel(resolved_level)
        cls._configured = True

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """按模块名称获取标准日志器实例。"""
        return logging.getLogger(name)

    @classmethod
    def mask_secret(cls, value: str, *, visible_prefix: int = 2, visible_suffix: int = 2) -> str:
        """对敏感字符串做前后保留脱敏，短字符串全部替换为星号。"""
        text = value.strip()
        if not text:
            return ""
        if len(text) <= visible_prefix + visible_suffix:
            return "***"
        return f"{text[:visible_prefix]}***{text[-visible_suffix:]}"

    @overload
    @classmethod
    def trace_call(
        cls,
        func: Callable[_P, _R],
        *,
        level: str | int = ...,
        error_level: str | int | None = ...,
        logger_name: str | None = ...,
        skip_first: bool = ...,
    ) -> Callable[_P, _R]: ...

    @overload
    @classmethod
    def trace_call(
        cls,
        func: None = None,
        *,
        level: str | int = ...,
        error_level: str | int | None = ...,
        logger_name: str | None = ...,
        skip_first: bool = ...,
    ) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...

    @classmethod
    def trace_call(
        cls,
        func: Callable[_P, _R] | None = None,
        *,
        level: str | int = logging.DEBUG,
        error_level: str | int | None = None,
        logger_name: str | None = None,
        skip_first: bool = False,
    ) -> Callable[_P, _R] | Callable[[Callable[_P, _R]], Callable[_P, _R]]:
        """函数/方法调用前后日志装饰器，自动记录入参摘要、耗时、返回值与异常。"""
        resolved_level = cls._resolve_level(level)
        resolved_error_level = (
            cls._resolve_level(error_level)
            if error_level is not None
            else (logging.WARNING if resolved_level >= logging.INFO else logging.DEBUG)
        )

        def decorator(target: Callable[_P, _R]) -> Callable[_P, _R]:
            return cls._wrap_callable(
                target,
                logger_name=logger_name,
                level=resolved_level,
                error_level=resolved_error_level,
                skip_first=skip_first,
            )

        if func is not None:
            return decorator(func)
        return decorator

    @overload
    @classmethod
    def trace_class(
        cls,
        target_cls: _ClsT,
        *,
        level: str | int = ...,
        error_level: str | int | None = ...,
        logger_name: str | None = ...,
        include_private: bool = ...,
        exclude: Iterable[str] = ...,
    ) -> _ClsT: ...

    @overload
    @classmethod
    def trace_class(
        cls,
        target_cls: None = None,
        *,
        level: str | int = ...,
        error_level: str | int | None = ...,
        logger_name: str | None = ...,
        include_private: bool = ...,
        exclude: Iterable[str] = ...,
    ) -> Callable[[_ClsT], _ClsT]: ...

    @classmethod
    def trace_class(
        cls,
        target_cls: _ClsT | None = None,
        *,
        level: str | int = logging.DEBUG,
        error_level: str | int | None = None,
        logger_name: str | None = None,
        include_private: bool = False,
        exclude: Iterable[str] = (),
    ) -> _ClsT | Callable[[_ClsT], _ClsT]:
        """类装饰器：为类自身定义的公开同步/异步方法统一织入调用前后日志。"""
        resolved_level = cls._resolve_level(level)
        resolved_error_level = (
            cls._resolve_level(error_level)
            if error_level is not None
            else (logging.WARNING if resolved_level >= logging.INFO else logging.DEBUG)
        )
        excluded_names = set(exclude)

        def decorator(klass: _ClsT) -> _ClsT:
            resolved_logger = logger_name or klass.__module__
            for attr_name, attr_value in list(klass.__dict__.items()):
                if attr_name in excluded_names:
                    continue
                if attr_name.startswith("__") and attr_name.endswith("__"):
                    continue
                if not include_private and attr_name.startswith("_"):
                    continue

                if isinstance(attr_value, staticmethod):
                    wrapped_func = cls._wrap_callable(
                        attr_value.__func__,
                        logger_name=resolved_logger,
                        level=resolved_level,
                        error_level=resolved_error_level,
                        skip_first=False,
                    )
                    setattr(klass, attr_name, staticmethod(wrapped_func))
                elif isinstance(attr_value, classmethod):
                    wrapped_func = cls._wrap_callable(
                        attr_value.__func__,
                        logger_name=resolved_logger,
                        level=resolved_level,
                        error_level=resolved_error_level,
                        skip_first=True,
                    )
                    setattr(klass, attr_name, classmethod(wrapped_func))
                elif inspect.isfunction(attr_value) and not getattr(attr_value, "__isabstractmethod__", False):
                    wrapped_func = cls._wrap_callable(
                        attr_value,
                        logger_name=resolved_logger,
                        level=resolved_level,
                        error_level=resolved_error_level,
                        skip_first=True,
                    )
                    setattr(klass, attr_name, wrapped_func)
            return klass

        if target_cls is not None:
            return decorator(target_cls)
        return decorator
