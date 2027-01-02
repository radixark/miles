import hashlib
import json
import re
import shlex
from collections.abc import Callable
from typing import Any

from miles.utils.workers.argv_utils import CONFIG_JSON_FLAG, ORCHESTRATOR_CONFIG_FLAG
from miles.utils.workers.env_vars import HOSTED_LAYOUT_ENV_VAR, WORKER_METADATA_ENV_VAR

_SECRET_ENV_VAR_PATTERN = re.compile(
    r"(^|_)(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|DATABASE_URL)$", re.IGNORECASE
)
_SGLANG_SECRET_ARG_BASE_NAMES = frozenset({"api_key", "admin_api_key", "ssl_keyfile_password"})
_SECRET_ARG_NAMES = frozenset(
    {
        "wandb_key",
        "router_api_key",
        "router_oracle_password",
        "router_control_plane_api_keys",
        "oracle_password",
        "control_plane_api_keys",
        *(f"{prefix}{name}" for prefix in ("sglang_", "eval_sglang_") for name in _SGLANG_SECRET_ARG_BASE_NAMES),
    }
)
_ENV_VAR_ARG_NAMES = frozenset({"train_env_vars"})
_URL_ARG_NAMES = frozenset({"http_proxy"})
_REDACTED_PREFIX = "redacted-sha256:"
_REDACTED_HASH_CHARS = 16


def redact_env_vars(env_vars: dict[str, Any]) -> dict[str, Any]:
    redacted = {}
    for name, value in sorted(env_vars.items()):
        if name in (WORKER_METADATA_ENV_VAR, HOSTED_LAYOUT_ENV_VAR):
            value = _redact_config_json(str(value))
        elif _SECRET_ENV_VAR_PATTERN.search(name):
            value = _redact_secret_value(value)
        redacted[name] = value
    return redacted


def redact_argv(argv: list[str]) -> list[str]:
    redacted: list[str] = []
    redact_value: Callable[[str], str] | None = None
    for item in argv:
        if redact_value is not None and not item.startswith("-"):
            redacted.append(redact_value(item))
            continue

        redact_value = None
        flag, separator, value = item.partition("=")
        if (rewrite := _ARGV_VALUE_REDACTORS.get(flag)) is None:
            redacted.append(item)
            continue

        redacted.append(f"{flag}={rewrite(value)}" if separator else item)
        redact_value = None if separator else rewrite

    return redacted


def redact_command(command: str) -> str:
    """``redact_argv`` for a shell command held as one string: the values it hides change, the rest stays as it is."""

    def hide_values(flag: re.Match[str]) -> str:
        rewrite = _ARGV_VALUE_REDACTORS[flag["flag"]]
        values = _SHELL_WORD.sub(lambda word: shlex.quote(rewrite(*shlex.split(word[0]))), flag["values"][1:])
        return flag["flag"] + flag["values"][0] + values

    return _REDACTED_FLAG_VALUES.sub(hide_values, command)


def redact_server_info(server_info: dict[str, Any]) -> dict[str, Any]:
    redacted = _redact_server_args(server_info)

    if isinstance(internal_states := redacted.get("internal_states"), list):
        redacted["internal_states"] = [_redact_internal_state(state) for state in internal_states]

    return redacted


def redact_arg(name: str, value: Any) -> Any:
    if name in _ENV_VAR_ARG_NAMES and isinstance(value, dict):
        return redact_env_vars({key: str(item) for key, item in value.items()})
    if name in _URL_ARG_NAMES and isinstance(value, str):
        return _redact_url_userinfo(value)
    if name not in _SECRET_ARG_NAMES:
        return value
    return _redact_secret_value(value)


def redact_config_values(value: Any) -> Any:
    if isinstance(value, list):
        return [redact_config_values(item) for item in value]
    if not isinstance(value, dict):
        return value

    return {
        name: redact_config_values(
            redact_env_vars(item)
            if name in {"env", "env_vars", "train_env_vars"} and isinstance(item, dict)
            else redact_arg(name, item)
        )
        for name, item in redact_server_info(value).items()
    }


def _redact(value: str) -> str:
    digest = hashlib.sha256(value.encode()).hexdigest()[:_REDACTED_HASH_CHARS]
    return f"{_REDACTED_PREFIX}{digest}"


def _argv_value_redactors() -> dict[str, Callable[[str], str]]:
    def flag(name: str) -> str:
        return f"--{name.replace('_', '-')}"

    return {
        "--config": _redact_config_json,
        CONFIG_JSON_FLAG: _redact_config_json,
        ORCHESTRATOR_CONFIG_FLAG: _redact_config_json,
        "--runtime-env-json": _redact_config_json,
        **{flag(name): _redact for name in _SECRET_ARG_NAMES},
        **{flag(name): _redact_env_var_json for name in _ENV_VAR_ARG_NAMES},
        **{flag(name): _redact_url_userinfo for name in _URL_ARG_NAMES},
    }


def _redact_config_json(value: str) -> str:
    try:
        config = json.loads(value)
    except json.JSONDecodeError:
        return _redact(value)
    if not isinstance(config, dict):
        return _redact(value)

    return json.dumps(redact_config_values(config))


def _redact_url_userinfo(value: str) -> str:
    scheme, separator, rest = value.partition("://")
    if not separator:
        return value

    userinfo, at_sign, host = rest.rpartition("@")
    if not at_sign:
        return value
    return f"{scheme}://{_redact(userinfo)}@{host}"


def _redact_env_var_json(value: str) -> str:
    try:
        env_vars = json.loads(value)
    except json.JSONDecodeError:
        return _redact(value)
    if not isinstance(env_vars, dict):
        return _redact(value)
    return json.dumps(redact_env_vars({name: str(item) for name, item in env_vars.items()}))


def _redact_internal_state(state: Any) -> Any:
    if not isinstance(state, dict):
        return state

    redacted = _redact_server_args(state)
    if isinstance(env_vars := redacted.get("env_vars"), dict):
        redacted["env_vars"] = redact_env_vars({name: str(value) for name, value in env_vars.items()})
    return redacted


def _redact_server_args(values: dict[str, Any]) -> dict[str, Any]:
    return {
        name: _redact_secret_value(value) if name in _SGLANG_SECRET_ARG_BASE_NAMES else value
        for name, value in values.items()
    }


def _redact_secret_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact(value)
    if isinstance(value, list):
        return [_redact(item) if isinstance(item, str) else item for item in value]
    return value


_ARGV_VALUE_REDACTORS = _argv_value_redactors()
# One shell word: quoted, escaped and bare pieces written with nothing between them are a single value.
_SHELL_WORD_PATTERN = r"""(?:'[^']*'|"(?:[^"\\]|\\.)*"|\\.|[^\s'";&|()<>\\])+"""
_SHELL_WORD = re.compile(_SHELL_WORD_PATTERN, re.DOTALL)
# A word on the flag's line is one of its values unless it starts another flag or a redirection such as 2>&1.
_FOLLOWING_VALUE_PATTERN = rf"[^\S\n]+(?!-|\d+[<>]){_SHELL_WORD_PATTERN}"
_REDACTED_FLAGS = "|".join(re.escape(flag) for flag in sorted(_ARGV_VALUE_REDACTORS, key=len, reverse=True))
_REDACTED_FLAG_VALUES = re.compile(
    rf"(?<![\w-])(?P<flag>{_REDACTED_FLAGS})(?P<values>={_SHELL_WORD_PATTERN}|(?:{_FOLLOWING_VALUE_PATTERN})+)",
    re.DOTALL,
)
