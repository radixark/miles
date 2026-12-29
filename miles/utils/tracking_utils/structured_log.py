import asyncio
import functools
import inspect
import json
import logging
import re
import time
import types
from collections.abc import Callable
from typing import Any

_PRUNE_CAP = 160
_NEEDS_QUOTE_RE = re.compile(r'[ ="\\\n\r\t]')
_LEVEL_BY_METHOD = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "warn": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
    "exception": logging.ERROR,
}


def _is_enabled(log_fn: Callable[..., None]) -> bool:
    if not isinstance(log_fn, types.MethodType):
        return True
    owner = log_fn.__self__
    if not isinstance(owner, (logging.Logger, logging.LoggerAdapter)):
        return True
    level = _LEVEL_BY_METHOD.get(log_fn.__func__.__name__)
    return level is None or owner.isEnabledFor(level)


def log_structured(log_fn: Callable[..., None], *, tag: str = "", exc_info: bool = False, **fields: Any) -> None:
    if not _is_enabled(log_fn):
        return
    message = _to_logfmt(fields)
    log_fn(f"{tag} {message}" if tag else message, stacklevel=2, exc_info=exc_info)


def with_logs(func: Callable[..., Any]) -> Callable[..., Any]:
    fn_name = func.__name__
    method_logger = logging.getLogger(func.__module__)

    def log_start(args: tuple[Any, ...]) -> tuple[str, float]:
        cls = type(args[0]).__name__ if args else ""
        log_structured(method_logger.info, tag="actor", cls=cls, fn=fn_name, phase="start")
        return cls, time.monotonic()

    def log_end(cls: str, start: float) -> None:
        log_structured(
            method_logger.info, tag="actor", cls=cls, fn=fn_name, phase="end", ok=True, elapsed_s=_elapsed(start)
        )

    def log_fail(cls: str, start: float) -> None:
        log_structured(
            method_logger.error,
            tag="actor",
            cls=cls,
            fn=fn_name,
            phase="end",
            ok=False,
            elapsed_s=_elapsed(start),
            exc_info=True,
        )

    def log_cancelled(cls: str, start: float) -> None:
        log_structured(
            method_logger.info,
            tag="actor",
            cls=cls,
            fn=fn_name,
            phase="end",
            ok=False,
            elapsed_s=_elapsed(start),
            cancelled=True,
        )

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            cls, start = log_start(args)
            try:
                result = await func(*args, **kwargs)
            except asyncio.CancelledError:
                log_cancelled(cls, start)
                raise
            except BaseException:
                log_fail(cls, start)
                raise
            log_end(cls, start)
            return result

        return async_wrapper

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        cls, start = log_start(args)
        try:
            result = func(*args, **kwargs)
        except BaseException:
            log_fail(cls, start)
            raise
        log_end(cls, start)
        return result

    return wrapper


def _elapsed(start: float) -> float:
    return round(time.monotonic() - start, 1)


def _to_logfmt(fields: dict[str, Any]) -> str:
    return " ".join(f"{key}={_format_value(value)}" for key, value in fields.items())


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return _maybe_quote(",".join(_format_scalar(item) for item in value))
    if isinstance(value, dict):
        return _quote(json.dumps(value, separators=(",", ":"), default=str))
    return _maybe_quote(str(value))


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _maybe_quote(text: str) -> str:
    if text and _NEEDS_QUOTE_RE.search(text):
        return _quote(text)
    return text


def _quote(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    )
    return f'"{escaped}"'


def prune_for_log(value: Any, cap: int = _PRUNE_CAP) -> Any:
    if len(_compact_json(value)) <= cap:
        return value
    if isinstance(value, dict):
        return {key: prune_for_log(item, cap) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return f"<list len={len(value)}>"
    if isinstance(value, str):
        return f"<str {len(value)} chars>"
    return f"<{type(value).__name__}>"


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)
