"""Token resolution and request-header checks for authenticated session servers."""

import functools
import hmac
import os
from collections.abc import Mapping
from pathlib import Path

SESSION_AUTH_TOKEN_ENV = "MILES_SESSION_SERVER_AUTH_TOKEN"
SESSION_AUTH_TOKEN_FILE_ENV = "MILES_SESSION_SERVER_AUTH_TOKEN_FILE"

_AUTH_HEADERS = frozenset({"authorization", "x-api-key"})


def _validate_token(raw: str, *, source: str) -> str:
    token = raw.strip()
    if not token:
        raise ValueError(f"{source} is empty; provide a non-empty session server control token")
    if "\r" in token or "\n" in token:
        raise ValueError(f"{source} must be a single line without CR/LF characters")
    if not token.isascii():
        raise ValueError(f"{source} must contain only ASCII characters")
    return token


def _read_token_file(path_str: str, *, source: str) -> str:
    path = Path(path_str).expanduser()
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{source} ({path}) could not be read: {exc}") from exc
    return _validate_token(raw, source=f"{source} ({path})")


def session_server_auth_enabled(args) -> bool:
    return bool(args.session_server_auth or args.session_server_auth_token_file)


def resolve_control_token(token_file: str | None = None) -> str:
    """Resolve the shared session-server control token from file or process env.

    Precedence: explicit *token_file*, then ``MILES_SESSION_SERVER_AUTH_TOKEN``,
    then ``MILES_SESSION_SERVER_AUTH_TOKEN_FILE``.
    """
    return _resolve_control_token_from_inputs(
        token_file,
        os.environ.get(SESSION_AUTH_TOKEN_ENV, ""),
        os.environ.get(SESSION_AUTH_TOKEN_FILE_ENV, ""),
    )


def _resolve_control_token_from_inputs(token_file: str | None, env_token: str, env_file: str) -> str:
    if token_file:
        return _read_token_file(token_file, source="--session-server-auth-token-file")
    if stripped_token := env_token.strip():
        return _validate_token(stripped_token, source=SESSION_AUTH_TOKEN_ENV)
    if stripped_file := env_file.strip():
        return _read_token_file(stripped_file, source=SESSION_AUTH_TOKEN_FILE_ENV)
    raise ValueError(
        "session server authentication is enabled, but no control token was found; "
        f"pass --session-server-auth-token-file or set {SESSION_AUTH_TOKEN_ENV} / {SESSION_AUTH_TOKEN_FILE_ENV}"
    )


# avoid per-sample disk I/O on the rollout event loop without placing the secret on args
@functools.lru_cache(maxsize=16)
def _resolve_control_token_cached(token_file: str | None, env_token: str, env_file: str) -> str:
    return _resolve_control_token_from_inputs(token_file, env_token, env_file)


def resolve_control_token_cached(token_file: str | None = None) -> str:
    """Resolve and cache the control token per process so rollout loops avoid per-sample file reads."""
    return _resolve_control_token_cached(
        token_file,
        os.environ.get(SESSION_AUTH_TOKEN_ENV, ""),
        os.environ.get(SESSION_AUTH_TOKEN_FILE_ENV, ""),
    )


def bearer_auth_headers(token: str | None) -> dict[str, str] | None:
    if token is None:
        return None
    return {"Authorization": f"Bearer {token}"}


def extract_request_token(headers: Mapping[str, str]) -> str | None:
    """Read a credential from ``Authorization: Bearer ...`` or ``x-api-key``.

    Returns ``None`` when neither header carries a token or when both headers
    disagree.
    """
    authorization = None
    api_key = None
    for key, value in headers.items():
        lowered = key.lower()
        if lowered == "authorization":
            authorization = value
        elif lowered == "x-api-key":
            api_key = value

    bearer_token = None
    if authorization:
        scheme, sep, credentials = authorization.strip().partition(" ")
        if sep and scheme.lower() == "bearer":
            bearer_token = credentials.strip() or None

    api_key_token = api_key.strip() or None if api_key else None
    if bearer_token is not None and api_key_token is not None:
        return (
            bearer_token if hmac.compare_digest(bearer_token.encode("utf-8"), api_key_token.encode("utf-8")) else None
        )
    return bearer_token or api_key_token


def tokens_match(presented: str | None, expected: str) -> bool:
    return presented is not None and hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def strip_auth_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Drop session-server credential headers before forwarding to the inference backend."""
    return {k: v for k, v in headers.items() if k.lower() not in _AUTH_HEADERS}
