import logging
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

MOONCAKE_MASTER_PORT = 50051
MOONCAKE_MASTER_ADDRESS_KEY = "master_server_address"
MOONCAKE_MASTER_ENV_VAR = "MOONCAKE_MASTER"

# Mooncake 0.3.13 SocketHandShakePlugin defaults to listen(fd, 128) and a 5 s connect timeout,
# which overflows at large trainer scale (e.g. 96 ranks x 8 IB HCAs = 768 simultaneous handshakes).
MOONCAKE_HANDSHAKE_DEFAULTS: dict[str, str] = {
    "MC_HANDSHAKE_LISTEN_BACKLOG": "4096",
    "MC_HANDSHAKE_CONNECT_TIMEOUT": "30",
}


def compute_mooncake_handshake_env_vars() -> dict[str, str]:
    """For an SGLang engine, which runs no Miles code; Miles' own processes call apply_mooncake_handshake_defaults."""
    return {key: os.environ.get(key, default) for key, default in MOONCAKE_HANDSHAKE_DEFAULTS.items()}


def apply_mooncake_handshake_defaults() -> None:
    """Call before importing Mooncake: 0.3.13 and older read these variables at import."""
    for key, default in MOONCAKE_HANDSHAKE_DEFAULTS.items():
        os.environ.setdefault(key, default)


_GLOBAL_SEGMENT_SIZE_KEY = "global_segment_size"
_MISSING = object()
_MOONCAKE_BIND_RETRY_ATTEMPTS = 8
_MOONCAKE_BIND_RETRY_MIN_DELAY = 0.05
_MOONCAKE_BIND_RETRY_MAX_DELAY = 0.25


class ObjectStoreBackend(Enum):
    RAY = "ray"
    MOONCAKE = "mooncake"


def compute_mooncake_init_kwargs_vanilla(*, host: str = "127.0.0.1", master_port: int = MOONCAKE_MASTER_PORT) -> dict:
    return {
        "protocol": "tcp",
        MOONCAKE_MASTER_ADDRESS_KEY: f"{host}:{master_port}",
        "global_segment_size": "2gb",
        "local_buffer_size": "2gb",
    }


def compute_mooncake_init_kwargs_from_env() -> dict:
    defaulted_init_kwargs = compute_mooncake_init_kwargs_vanilla()
    return {
        field.init_kwarg: value
        for field in _MOONCAKE_STORE_FIELDS
        if field.init_kwarg in defaulted_init_kwargs and (value := os.environ.get(field.env_var)) is not None
    }


def compute_mooncake_store_config(init_kwargs: dict[str, Any], *, contribute_segment: bool) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for field in _MOONCAKE_STORE_FIELDS:
        if field.config_key == _GLOBAL_SEGMENT_SIZE_KEY and not contribute_segment:
            config[field.config_key] = 0
        else:
            config[field.config_key] = field.parse(_resolve_field(field, init_kwargs=init_kwargs))
    return config


def _is_mooncake_bind_conflict(error: Exception) -> bool:
    return isinstance(error, RuntimeError) and "address already in use" in str(error).lower()


# FIXME: Remove this retry once all supported builds include https://github.com/kvcache-ai/Mooncake/pull/6209
# and concurrent Mooncake startup succeeds without it.
def retry_on_mooncake_bind_conflict(fn: Callable[[], _T], *, max_attempts: int = _MOONCAKE_BIND_RETRY_ATTEMPTS) -> _T:
    """Retry a Mooncake TCP setup that raced on a random port in Mooncake's 15000-17000 pool.

    Mooncake's TransferEngine draws both its P2P handshake RPC port and its TcpTransport listen port
    from the same 15000-17000 range without retrying bind failures, so concurrent sibling ranks on one
    host or a single client's two sockets can collide with ``RuntimeError: bind: Address already in use``.
    Each attempt must construct a fresh Mooncake client/engine so no half-bound socket is reused.
    """
    assert max_attempts >= 1
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as error:
            if attempt >= max_attempts or not _is_mooncake_bind_conflict(error):
                raise
            delay = random.uniform(_MOONCAKE_BIND_RETRY_MIN_DELAY, _MOONCAKE_BIND_RETRY_MAX_DELAY)
            logger.warning(
                "Mooncake bind conflict on attempt %d/%d; retrying in %.2fs: %s",
                attempt,
                max_attempts,
                delay,
                error,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class _MooncakeStoreField:
    init_kwarg: str
    config_key: str
    env_var: str
    parse: Callable[[Any], Any]
    default: Any = None
    default_factory: Callable[[], Any] | None = None
    treats_falsy_as_unset: bool = True


def _resolve_field(field: _MooncakeStoreField, *, init_kwargs: dict[str, Any]) -> Any:
    for value in (init_kwargs.get(field.init_kwarg, _MISSING), os.environ.get(field.env_var, _MISSING)):
        if value is not _MISSING and (value or not field.treats_falsy_as_unset):
            return value
    if (default_factory := field.default_factory) is not None:
        return default_factory()
    return field.default


def _parse_size(value: Any) -> int:
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    units = {"kb": 1024, "mb": 1024**2, "gb": 1024**3, "k": 1024, "m": 1024**2, "g": 1024**3}
    for suffix, multiplier in units.items():
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * multiplier)
    return int(text)


def _local_hostname() -> str:
    import ray

    return ray.util.get_node_ip_address()


_MOONCAKE_STORE_FIELDS: tuple[_MooncakeStoreField, ...] = (
    _MooncakeStoreField(
        init_kwarg="local_hostname",
        config_key="local_hostname",
        env_var="MOONCAKE_LOCAL_HOSTNAME",
        parse=str,
        default_factory=lambda: _local_hostname(),
    ),
    _MooncakeStoreField(
        init_kwarg="metadata_server",
        config_key="metadata_server",
        env_var="MOONCAKE_TE_META_DATA_SERVER",
        parse=str,
        default="P2PHANDSHAKE",
    ),
    _MooncakeStoreField(
        init_kwarg="local_buffer_size",
        config_key="local_buffer_size",
        env_var="MOONCAKE_LOCAL_BUFFER_SIZE",
        parse=_parse_size,
        default=32 * 1024**3,
        treats_falsy_as_unset=False,
    ),
    _MooncakeStoreField(
        init_kwarg="protocol",
        config_key="protocol",
        env_var="MOONCAKE_PROTOCOL",
        parse=str,
        default="rdma",
    ),
    _MooncakeStoreField(
        init_kwarg="device_name",
        config_key="rdma_devices",
        env_var="MOONCAKE_DEVICE",
        parse=str,
        default="",
    ),
    _MooncakeStoreField(
        init_kwarg=MOONCAKE_MASTER_ADDRESS_KEY,
        config_key="master_server_addr",
        env_var=MOONCAKE_MASTER_ENV_VAR,
        parse=str,
        default="",
    ),
    _MooncakeStoreField(
        init_kwarg=_GLOBAL_SEGMENT_SIZE_KEY,
        config_key=_GLOBAL_SEGMENT_SIZE_KEY,
        env_var="MOONCAKE_GLOBAL_SEGMENT_SIZE",
        parse=_parse_size,
        default=8 * 1024**3,
        treats_falsy_as_unset=False,
    ),
)
