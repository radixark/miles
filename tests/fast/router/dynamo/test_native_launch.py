import json
import os
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tests.fast.backends.sglang_utils.conftest import make_engine_args
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from tests.fast.fixtures.rollout_args_fixtures import make_args

from miles.backends.sglang_utils.server_args_utils import parse_server_args_argv
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import ServerGroupConfig
from miles.backends.sglang_utils.sglang_engine import compute_engine_launch_cmd
from miles.ray.specs.inference import InferenceEngineSpec, RouterSpec
from miles.router.backend import make_router_backend
from miles.router.dynamo.config import DynamoConfig, SidecarConfig
from miles.router.dynamo.sidecar import sidecar_command, sidecar_env, sidecar_overrides, sidecar_ports
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.workers.launch_gate import GATE_PORT_NAME
from miles.utils.workers.worker_spec import HostAndPort, LaunchCommandContext, WorkerLaunchContext


@pytest.fixture
def config():
    return DynamoConfig(
        namespace="test-run",
        discovery={"backend": "etcd", "endpoints": [{"host": "localhost", "port": 2379}]},
        pins={"dynamo": "a" * 40, "sglang": "b" * 40},
    )


def _engine_context(args, spec):
    scaling = ScalingConfig.model_validate({name: getattr(args, name) for name in ScalingConfig.model_fields})
    return LaunchCommandContext(
        args=args,
        scaling=scaling,
        cell_index=0,
        cell_index_in_command="0",
        worker_in_cell_index=0,
        num_workers_per_cell=1,
        gpu_ids=[4, 5],
        local_gpu_ids=[4, 5],
        pool_addrs={},
        reachable_host="127.0.0.2",
        self_addrs={
            port.name: HostAndPort(host="127.0.0.1", port=20000 + index) for index, port in enumerate(spec.port_infos)
        },
    )


def test_dynamo_pd_launch_leaves_bootstrap_to_sglang(config, tmp_path, monkeypatch):
    monkeypatch.setenv("MC_HANDSHAKE_LISTEN_BACKLOG", "1024")
    env = {"SGLANG_RUST_SERVER": "1", "MC_HANDSHAKE_LISTEN_BACKLOG": "8192"}
    config = config.model_copy(update={"sidecar": SidecarConfig(env=env)})
    path = tmp_path / "dynamo.json"
    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    path.write_text(config.model_dump_json())
    args = parse_fsdp_test_config(
        "--router",
        "dynamo",
        "--dynamo-config",
        str(path),
        "--rollout-num-gpus",
        "4",
        "--rollout-num-gpus-per-engine",
        "2",
        "--hf-checkpoint",
        str(tmp_path),
        "--prefill-num-servers",
        "1",
        "--pause-generation-mode",
        "in_place",
        "--sglang-disaggregation-transfer-backend",
        "mooncake",
    )
    prefill, decode = InferenceEngineSpec.create(args)
    ctx = _engine_context(args, prefill)
    argv = make_router_backend(args).launch_argv(ctx, model_cfg=args.sglang.models[0], interpreter_prefix=["python"])
    assert "dynamo.frontend" in argv
    assert "--enforce-disagg" not in argv

    assert "disaggregation_bootstrap" not in ctx.self_addrs
    for spec, role in [(prefill, "prefill"), (decode, "decode")]:
        engine_ctx = _engine_context(args, spec)
        command = shlex.split(spec.launch_command(engine_ctx))
        assert env.items() <= spec.env_var(engine_ctx).items()
        assert command[command.index("--disaggregation-mode") + 1] == role
        assert "--disaggregation-bootstrap-port" not in command


def test_miles_allocates_and_launches_sidecar_with_engine(config, monkeypatch):
    captured = {}

    def launch(**kwargs):
        captured.update(kwargs)
        return "python -m sglang.launch_server"

    monkeypatch.setattr("miles.ray.specs.inference.compute_engine_launch_cmd", launch)
    args = make_args(dynamo_config=config, sglang_api_key="test-key", rollout_num_gpus_per_engine=2)
    spec = InferenceEngineSpec.create(args)[0]
    ctx = _engine_context(args, spec)
    command = shlex.split(spec.launch_command(ctx))
    assert command[0] == "env"
    assert "sglang.launch_server" in command
    overrides = captured["sglang_overrides"]
    assert overrides["sidecar"] == "dynamo.sglang.sidecar"
    assert overrides["grpc_port"] == ctx.self_addrs["dynamo_grpc"].port
    assert overrides["incremental_streaming_output"] is True
    assert "--controller-managed" in overrides["sidecar_args"]
    assert captured["gated_launch_port"] == ctx.self_addrs[GATE_PORT_NAME].port
    assert captured["reachable_host"] == ctx.reachable_host
    assert spec.env_var(ctx)["DYN_SGLANG_API_KEY"] == "test-key"
    assert spec.category == "inference_engine"
    assert spec.scheduling(ctx.scaling).pg_name == "rollout"


@pytest.mark.parametrize("api_key", [None, "group-key"])
def test_engine_env_uses_effective_credentials_before_ports_are_allocated(config, monkeypatch, api_key):
    monkeypatch.setenv("DYN_SGLANG_API_KEY", "inherited-key")
    args = make_args(dynamo_config=config, sglang_api_key="base-key")
    model = args.sglang.models[0]
    group = model.server_groups[0]
    group = group.model_copy(update={"overrides": {**group.overrides, "api_key": api_key}})
    args.sglang = args.sglang.model_copy(update={"models": [model.model_copy(update={"server_groups": [group]})]})
    spec = InferenceEngineSpec.create(args)[0]
    ctx = WorkerLaunchContext(args=args, cell_index=0, worker_in_cell_index=0, num_workers_per_cell=1, gpu_ids=[0])

    env = spec.env_var(ctx)

    assert env.get("DYN_SGLANG_API_KEY") == api_key
    assert "DYN_SYSTEM_HOST" not in env
    assert "DYN_SYSTEM_PORT" not in env


def test_sidecar_does_not_accept_conflicting_admission_env(config):
    config = config.model_copy(
        update={"sidecar": config.sidecar.model_copy(update={"env": {"DYN_SGLANG_CONTROLLER_MANAGED": "false"}})}
    )
    with pytest.raises(ValueError, match="CONTROLLER_MANAGED"):
        sidecar_env(config, api_key=None)


@pytest.mark.parametrize("api_key", [None, "test-key"])
def test_sidecar_env_uses_engine_credentials(config, monkeypatch, api_key):
    monkeypatch.setenv("DYN_SGLANG_API_KEY", "inherited-key")
    env = sidecar_env(config, api_key=api_key)
    assert env.get("DYN_SGLANG_API_KEY") == api_key


def test_allocated_listener_replaces_inherited_address_without_changing_engine_argv(config, monkeypatch):
    monkeypatch.setenv("DYN_SYSTEM_HOST", "old-host")
    monkeypatch.setenv("DYN_SYSTEM_PORT", "9999")
    env = sidecar_env(config, api_key=None)
    assert "DYN_SYSTEM_HOST" not in env
    assert "DYN_SYSTEM_PORT" not in env

    ctx = SimpleNamespace(self_addrs={"dynamo_system": HostAndPort(host="[::1]", port=18003)})
    engine_argv = ["python", "-m", "sglang.launch_server", "--model-path", "/models/a b;$HOME"]
    command = sidecar_command(shlex.join(engine_argv), ctx=ctx, config=config, api_key=None)
    argv = shlex.split(command)
    assert argv[0] == "env"
    assert "DYN_SYSTEM_PORT=18003" in argv
    assert "DYN_SYSTEM_HOST=::1" in argv
    assert argv[-len(engine_argv) :] == engine_argv
    assert argv[argv.index("DYN_SGLANG_API_KEY") - 1] == "-u"


@pytest.mark.parametrize("api_key", [None, "engine-key"])
def test_sidecar_env_is_a_delta_and_cleanup_runs_on_engine_node(config, monkeypatch, api_key):
    driver_keys = (
        "PATH",
        "LD_LIBRARY_PATH",
        "HOSTNAME",
        "NCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
        "CUDA_VISIBLE_DEVICES",
    )
    for key in (*driver_keys, "MILES_DRIVER_ONLY"):
        monkeypatch.setenv(key, "driver-value")
    config = config.model_copy(update={"env": {"MILES_EXPLICIT_SETTING": "enabled"}})
    args = make_args(dynamo_config=config, sglang_api_key=api_key)
    spec = InferenceEngineSpec.create(args)[0]
    ctx = WorkerLaunchContext(args=args, cell_index=0, worker_in_cell_index=0, num_workers_per_cell=1, gpu_ids=[0])
    delta = spec.env_var(ctx)
    assert not set((*driver_keys, "MILES_DRIVER_ONLY")) & delta.keys()
    assert delta["MILES_EXPLICIT_SETTING"] == "enabled"

    worker_env = {key: "engine-value" for key in driver_keys}
    worker_env.update(
        PATH=f"/engine/bin:{os.defpath}",
        MILES_ENGINE_ONLY="worker-owned",
        DYN_SGLANG_API_KEY="stale-worker-key",
        DYN_SYSTEM_HOST="old-host",
        DYN_SYSTEM_PORT="9999",
        DYN_NAMESPACE_PREFIX="old-prefix",
        NATS_SERVER="nats://old-server:4222",
        DYN_FILE_KV="/old-discovery",
    )
    names = [*worker_env, "MILES_DRIVER_ONLY", "MILES_EXPLICIT_SETTING"]
    code = f"import json, os; print(json.dumps({{key: os.environ.get(key) for key in {names!r}}}))"
    launch_ctx = SimpleNamespace(self_addrs={"dynamo_system": HostAndPort(host="[::1]", port=18003)})
    command = sidecar_command(shlex.join([sys.executable, "-c", code]), ctx=launch_ctx, config=config, api_key=api_key)
    result = subprocess.run(shlex.split(command), env=worker_env | delta, capture_output=True, text=True, check=True)
    actual = json.loads(result.stdout)

    for key in driver_keys:
        assert actual[key] == worker_env[key]
    assert actual["MILES_ENGINE_ONLY"] == "worker-owned"
    assert actual["MILES_DRIVER_ONLY"] is None
    assert actual["MILES_EXPLICIT_SETTING"] == "enabled"
    assert actual["DYN_SGLANG_API_KEY"] == api_key
    assert actual["DYN_SYSTEM_HOST"] == "::1"
    assert actual["DYN_SYSTEM_PORT"] == "18003"
    for key in ("DYN_NAMESPACE_PREFIX", "NATS_SERVER", "DYN_FILE_KV"):
        assert actual[key] is None


@pytest.mark.parametrize("api_key", [None, "test-key"])
def test_native_sidecar_arguments_preserve_api_key(config, api_key, sidecar_ctx, group):
    ctx = sidecar_ctx
    args = make_engine_args(sglang_api_key=api_key)
    overrides = sidecar_overrides(config, sglang=args.sglang, group=group, ctx=ctx)
    command = compute_engine_launch_cmd(
        args,
        interpreter_prefix=["python"],
        node_rank=0,
        worker_type=WorkerType.REGULAR,
        base_gpu_id=0,
        sglang_overrides=overrides,
        num_gpus_per_engine=2,
        tp_size=2,
        pp_size=1,
        dist_init_addr="127.0.0.1:18003",
        nccl_port=18004,
        host="127.0.0.1",
        reachable_host="127.0.0.1",
        port=18000,
        disaggregation_bootstrap_port=None,
        engine_info_bootstrap_port=18005,
        gated_launch_port=18006,
        random_seed=42,
    )
    parsed = parse_server_args_argv(shlex.split(command)[3:])
    assert parsed.sidecar == "dynamo.sglang.sidecar"
    assert parsed.sidecar_args == overrides["sidecar_args"]
    assert parsed.grpc_port == 18001
    assert parsed.api_key == api_key
    assert parsed.tp_size == 2


@pytest.fixture
def sidecar_ctx():
    return SimpleNamespace(
        self_addrs={
            "primary": HostAndPort(host="127.0.0.1", port=18000),
            "dynamo_grpc": HostAndPort(host="127.0.0.1", port=18001),
            "dynamo_kv": HostAndPort(host="127.0.0.1", port=18002),
        }
    )


@pytest.mark.parametrize("scope", ["base", "group"])
@pytest.mark.parametrize(
    "name,value",
    [
        ("grpc_mode", True),
        ("sidecar", "other.sidecar"),
        ("grpc_port", 9999),
        ("kv_events_config", '{"publisher": "other"}'),
        ("sidecar_args", ["--namespace", "other"]),
    ],
)
def test_sidecar_rejects_conflicting_effective_settings(config, sidecar_ctx, scope, name, value, group):
    args = make_engine_args(**{f"sglang_{name}": value}) if scope == "base" else make_engine_args()
    if scope == "group":
        group = group.model_copy(update={"overrides": {**group.overrides, name: value}})
    with pytest.raises(ValueError, match="legacy gRPC mode" if name == "grpc_mode" else name):
        sidecar_overrides(config, sglang=args.sglang, group=group, ctx=sidecar_ctx)


def test_sidecar_uses_group_precedence_without_mutating_config(config, sidecar_ctx, group):
    args = make_engine_args(sglang_grpc_mode=True, sglang_sidecar="other.sidecar")
    group = group.model_copy(
        update={"overrides": {**group.overrides, "grpc_mode": False, "sidecar": "dynamo.sglang.sidecar"}}
    )
    overrides = sidecar_overrides(config, sglang=args.sglang, group=group, ctx=sidecar_ctx)
    assert overrides["sidecar"] == "dynamo.sglang.sidecar"
    assert args.sglang.base_args["grpc_mode"] is True
    assert "grpc_port" not in group.overrides


def test_sidecar_rejects_group_streaming_opt_out(config, sidecar_ctx, group):
    args = make_engine_args()
    group = group.model_copy(update={"overrides": {"incremental_streaming_output": False}})
    with pytest.raises(ValueError, match="incremental_streaming_output"):
        sidecar_overrides(config, sglang=args.sglang, group=group, ctx=sidecar_ctx)


@pytest.fixture
def group():
    return ServerGroupConfig(worker_type=WorkerType.REGULAR, num_gpus_per_engine=2, pp_size=1, needs_offload=False)


@pytest.mark.parametrize("dp_size", [1, 2, 4])
def test_kv_event_ports_reserve_every_dp_rank(dp_size):
    ports = {port.name: port for port in sidecar_ports(dp_size=dp_size)}
    kv = ports["dynamo_kv"]
    assert kv.allow_dynamic
    assert kv.num_consecutive == dp_size
    first = kv.effective_static_port(worker_in_pod_index=0)
    second = kv.effective_static_port(worker_in_pod_index=1)
    assert first + dp_size <= second
    assert ports["dynamo_grpc"].num_consecutive == 1
    assert ports["dynamo_system"].num_consecutive == 1


@pytest.mark.parametrize("scope", ["base", "group"])
@pytest.mark.parametrize("dp_size,attn_dp_size", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_engine_spec_reserves_effective_dp_ports(config, scope, dp_size, attn_dp_size):
    args = make_args(
        dynamo_config=config,
        sglang_dp_size=dp_size if scope == "base" else 1,
        sglang_attn_dp_size=attn_dp_size if scope == "base" else 1,
    )
    if scope == "group":
        model = args.sglang.models[0]
        group = model.server_groups[0]
        group = group.model_copy(
            update={"overrides": {**group.overrides, "dp_size": dp_size, "attn_dp_size": attn_dp_size}}
        )
        args.sglang = args.sglang.model_copy(update={"models": [model.model_copy(update={"server_groups": [group]})]})
    spec = InferenceEngineSpec.create(args)[0]
    ports = {port.name: port for port in spec.port_infos}
    assert ports["dynamo_kv"].num_consecutive == dp_size * attn_dp_size
    assert ports["dist_init"].num_consecutive == 30 + dp_size * attn_dp_size


def test_frontend_uses_shared_router_spec_and_allocated_listener(config, monkeypatch):

    monkeypatch.setenv("DYN_HTTP_PORT", "9999")
    monkeypatch.setenv("RAY_JOB_ID", "driver-job")
    monkeypatch.setenv("LAUNCHER_ONLY", "driver-value")
    args = make_args(router="dynamo", dynamo_config=config)
    (spec,) = RouterSpec.create(args)
    early = WorkerLaunchContext(args=args, cell_index=0, worker_in_cell_index=0, num_workers_per_cell=1, gpu_ids=[])
    env = spec.env_var(early)
    assert not ({"DYN_HTTP_PORT", "RAY_JOB_ID", "LAUNCHER_ONLY"} & env.keys())
    assert env["DYN_ROUTER_MIN_INITIAL_WORKERS"] == "0"
    assert env["DYN_SGLANG_ENABLE_GENERATE"] == "1"
    scaling = ScalingConfig.model_validate({name: getattr(args, name) for name in ScalingConfig.model_fields})
    ctx = LaunchCommandContext(
        args=args,
        scaling=scaling,
        cell_index=0,
        cell_index_in_command="0",
        worker_in_cell_index=0,
        num_workers_per_cell=1,
        gpu_ids=[],
        local_gpu_ids=[],
        pool_addrs={},
        reachable_host="127.0.0.2",
        self_addrs={"primary": HostAndPort(host="127.0.0.2", port=18001)},
    )
    argv = shlex.split(spec.launch_command(ctx))
    assert argv[argv.index("-m") + 1] == "dynamo.frontend"
    assert argv[argv.index("--http-port") + 1] == "18001"
    assert argv[argv.index("--router-min-initial-workers") + 1] == "0"
    assert spec.scheduling(scaling).num_gpus_per_worker == 0
    assert make_router_backend(args).routing_headers("request-key", args.sglang.models) == {}
