from collections.abc import Mapping, Sequence

from miles.router.dynamo.config import Address, DynamoConfig, EtcdDiscovery, FileDiscovery, LaunchOptions


def frontend_launch(
    config: DynamoConfig,
    *,
    address: Address,
    interpreter_prefix: Sequence[str],
) -> list[str]:
    if not interpreter_prefix:
        raise ValueError("frontend requires a Python interpreter")
    managed = {
        "--http-host": address.host,
        "--http-port": str(address.port),
        "--namespace": config.namespace,
        # Frontend startup must not depend on worker discovery or initial weight sync.
        "--router-min-initial-workers": "0",
        "--discovery-backend": config.discovery.backend,
        "--request-plane": config.request_plane,
        "--response-plane": config.response_plane,
        "--event-plane": config.event_plane,
    }
    if config.frontend.router_mode is not None:
        managed["--router-mode"] = config.frontend.router_mode
    argv = [*interpreter_prefix, "-m", "dynamo.frontend"]
    argv.extend(launch_args(config.frontend, managed=managed, reserved=("--namespace-prefix", "--interactive")))
    return argv


def frontend_command(config: DynamoConfig, *, address: Address, interpreter_prefix: Sequence[str]) -> list[str]:
    removals = [arg for key, value in _frontend_env_overrides(config).items() if value is None for arg in ("-u", key)]
    return ["env", *removals, *frontend_launch(config, address=address, interpreter_prefix=interpreter_prefix)]


def frontend_env(config: DynamoConfig) -> dict[str, str]:
    return {key: value for key, value in _frontend_env_overrides(config).items() if value is not None}


def _frontend_env_overrides(config: DynamoConfig) -> dict[str, str | None]:
    managed = {
        # Listener addresses arrive via argv after worker port allocation.
        "DYN_HTTP_HOST": None,
        "DYN_HTTP_PORT": None,
        "DYN_ROUTER_MIN_INITIAL_WORKERS": "0",
        "DYN_SGLANG_ENABLE_GENERATE": "1",
        "DYN_HTTP_SVC_SGLANG_GENERATE_PATH": "/generate",
        "DYN_INTERACTIVE": "false",
    }
    if config.frontend.router_mode is not None:
        managed["DYN_ROUTER_MODE"] = config.frontend.router_mode
    return runtime_env_overrides(config, options=config.frontend, managed_env=managed)


def runtime_env(
    config: DynamoConfig,
    *,
    inherited_env: Mapping[str, str],
    options: LaunchOptions | None = None,
    managed_env: Mapping[str, str | None] | None = None,
) -> dict[str, str]:
    overrides = runtime_env_overrides(config, options=options, managed_env=managed_env)
    env = dict(inherited_env)
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def runtime_env_overrides(
    config: DynamoConfig,
    *,
    options: LaunchOptions | None = None,
    managed_env: Mapping[str, str | None] | None = None,
) -> dict[str, str | None]:
    """Render launch-owned updates; None explicitly removes an inherited variable."""
    managed = dict(
        DYN_NAMESPACE=config.namespace,
        DYN_DISCOVERY_BACKEND=config.discovery.backend,
        DYN_REQUEST_PLANE=config.request_plane,
        DYN_RESPONSE_PLANE=config.response_plane,
        DYN_EVENT_PLANE=config.event_plane,
        NATS_SERVER=config.nats_server,
        DYN_NAMESPACE_PREFIX=None,
        DYN_NAMESPACE_WORKER_SUFFIX=None,
        ETCD_ENDPOINTS=None,
        DYN_FILE_KV=None,
    )
    match config.discovery:
        case EtcdDiscovery(endpoints=endpoints):
            managed["ETCD_ENDPOINTS"] = ",".join(address.url for address in endpoints)
        case FileDiscovery(root=root):
            managed["DYN_FILE_KV"] = str(root)
    managed.update(managed_env or {})
    explicit = {**config.env, **(options.env if options is not None else {})}
    for key, value in explicit.items():
        if key in managed and value != managed[key]:
            raise ValueError(f"{key} conflicts with the resolved Dynamo launch configuration")
    # Run-owned identity/protocol values win; unrelated explicit options remain available.
    return {**explicit, **managed}


def launch_args(
    options: LaunchOptions, *, managed: Mapping[str, str | None], reserved: Sequence[str] = ()
) -> list[str]:
    """Keep native flags extensible without allowing a second source for owned settings."""
    protected = {*managed, *reserved, "--help", "--version"}
    for token in options.extra_args:
        flag = token.partition("=")[0]
        canonical = "--" + flag[5:] if flag.startswith("--no-") else flag
        if flag in ("--", "-h", "-i") or (
            flag.startswith("--") and any(name.startswith(canonical) for name in protected)
        ):
            raise ValueError(f"{flag} is managed by Miles; use its configuration field instead")
    argv = []
    for flag, value in managed.items():
        argv.append(flag)
        if value is not None:
            argv.append(value)
    return [*argv, *options.extra_args]
