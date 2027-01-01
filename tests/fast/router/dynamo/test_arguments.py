from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from tests.fast.fixtures.rollout_args_fixtures import make_args

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.router.dynamo.arguments import validate_frontend_args, validate_rollout_args
from miles.router.dynamo.config import DynamoConfig
from miles.utils.args.runtime import InferenceControllerConfig


@pytest.fixture(autouse=True)
def standard_rollout(monkeypatch):
    monkeypatch.delenv("MILES_USE_LEGACY_ROLLOUT_V1", raising=False)


def _args(**overrides):
    return make_args(**({"dynamo_config": object(), "eval_datasets": []} | overrides))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"use_session_server": "v1"}, "use-session-server"),
        ({"use_session_server": "v2"}, "use-session-server"),
        ({"eval_num_gpus": 1}, "evaluation engines"),
        ({"eval_uses_snapshots": True}, "evaluation snapshots"),
        ({"recompute_logprobs_via_prefill": True}, "recompute-logprobs-via-prefill"),
        ({"use_opd": True, "opd_type": "sglang", "opd_log_prob_top_k": 8}, "top-k OPD"),
    ],
)
def test_dynamo_rejects_paths_that_bypass_the_generation_adapter(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_rollout_args(_args(**overrides))


def test_dynamo_rejects_legacy_rollout(monkeypatch):
    monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
    with pytest.raises(ValueError, match="standard rollout"):
        validate_rollout_args(_args())


@pytest.mark.parametrize("source", ["default", "eval", "dataset"])
def test_dynamo_rejects_agentic_generation_from_every_configuration_source(source, tmp_path):
    path = "miles.rollout.generate_hub.agentic_tool_call.generate"
    args = _args()
    if source == "default":
        args.custom_generate_function_path = SimpleNamespace(path=path)
    elif source == "eval":
        args.eval_datasets = [SimpleNamespace(custom_generate_function_path=SimpleNamespace(path=path))]
    else:
        config = tmp_path / "datasets.yaml"
        config.write_text(
            "datasets:\n  agent:\n    path: data.jsonl\n    samples_per_step: 1\n    custom_generate_function_path: "
            + path
        )
        args.rollout_data_yaml_config = str(config)
    with pytest.raises(ValueError, match="agentic_tool_call"):
        validate_rollout_args(args)


@pytest.mark.parametrize("opd_type", ["sglang", "megatron"])
def test_dynamo_allows_opd_without_unsupported_student_scoring(opd_type):
    validate_rollout_args(_args(use_opd=True, opd_type=opd_type, opd_log_prob_top_k=0))


def test_ordinary_miles_keeps_its_existing_capabilities(monkeypatch):
    monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
    validate_rollout_args(make_args(dynamo_config=None, use_session_server="v1", eval_num_gpus=8))


def test_dynamo_capability_check_runs_at_the_real_parse_boundary(monkeypatch):

    monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
    with pytest.raises(ValueError, match="Dynamo requires the standard rollout"):
        parse_fsdp_test_config("--dynamo-config", "unused-deployment.yaml")


@pytest.fixture
def frontend_args(tmp_path):

    config = DynamoConfig(
        namespace="test-run",
        discovery={"backend": "etcd", "endpoints": [{"host": "localhost", "port": 2379}]},
        pins={"dynamo": "a" * 40, "sglang": "b" * 40},
    )
    path = tmp_path / "dynamo.json"
    path.write_text(config.model_dump_json())
    return make_args(router="dynamo", dynamo_config=str(path))


def test_frontend_configuration_survives_real_argument_parsing(frontend_args):

    parsed = parse_fsdp_test_config(
        "--router", "dynamo", "--dynamo-config", frontend_args.dynamo_config, "--rollout-num-gpus", "1"
    )
    restored = InferenceControllerConfig.model_validate_json(
        InferenceControllerConfig.slice_from(parsed).model_dump_json()
    )
    assert restored.dynamo_config.namespace == "test-run"
    assert restored.router == "dynamo"


@pytest.mark.parametrize("router,configured", [("dynamo", False), ("sglang", True), ("miles", True)])
def test_router_and_dynamo_configuration_must_agree(frontend_args, router, configured):

    frontend_args.router = router
    if not configured:
        frontend_args.dynamo_config = None
    with pytest.raises(ValueError, match="requires"):
        validate_frontend_args(frontend_args, sglang=frontend_args.sglang)


@pytest.mark.parametrize(
    "override",
    [
        {"rollout_external": True},
        {"fully_async": True, "colocate": True},
        {"colocate": True, "update_weights_interval": 2},
        {"sglang_router_policy": "manual"},
        {"debug_skip_weight_update": True},
    ],
)
def test_frontend_rejects_unsupported_launch_combinations(frontend_args, override):

    vars(frontend_args).update(override)
    with pytest.raises(ValueError):
        validate_frontend_args(frontend_args, sglang=frontend_args.sglang)


def test_frontend_requires_one_model(frontend_args):
    model = frontend_args.sglang.models[0]
    config = frontend_args.sglang.model_copy(update={"models": [model, model.model_copy(update={"name": "other"})]})
    with pytest.raises(ValueError, match="one model"):
        validate_frontend_args(frontend_args, sglang=config)


def _with_roles(sglang, *roles):
    model = sglang.models[0]
    pools = [model.server_groups[0].model_copy(update={"worker_type": role}) for role in roles]
    return sglang.model_copy(update={"models": [model.model_copy(update={"server_groups": pools})]})


@pytest.mark.parametrize(
    "roles",
    [
        [WorkerType.PREFILL],
        [WorkerType.DECODE],
        [WorkerType.PREFILL, WorkerType.DECODE, WorkerType.REGULAR],
        [WorkerType.PREFILL, WorkerType.PREFILL, WorkerType.DECODE],
    ],
)
def test_frontend_rejects_incomplete_or_mixed_pd_topologies(frontend_args, roles):
    config = _with_roles(frontend_args.sglang, *roles)
    with pytest.raises(ValueError, match="one prefill pool and one decode pool"):
        validate_frontend_args(frontend_args, sglang=config)


def test_pd_requires_explicit_rust_server(frontend_args):
    config = _with_roles(frontend_args.sglang, WorkerType.PREFILL, WorkerType.DECODE)
    with pytest.raises(ValueError, match="SGLANG_RUST_SERVER=1"):
        validate_frontend_args(frontend_args, sglang=config)


@pytest.mark.parametrize("mode", ["fully_async", "colocate"])
def test_pd_requires_sync_and_dedicated_gpus(frontend_args, mode):
    setattr(frontend_args, mode, True)
    config = _with_roles(frontend_args.sglang, WorkerType.PREFILL, WorkerType.DECODE)
    with pytest.raises(ValueError, match="synchronous training with dedicated"):
        validate_frontend_args(frontend_args, sglang=config)


@pytest.mark.parametrize("name,value", [("grpc_mode", True), ("sidecar", "other.provider")])
@pytest.mark.parametrize("scope", ["base", "group"])
def test_frontend_rejects_conflicting_engine_transport(frontend_args, name, value, scope):
    config = frontend_args.sglang
    if scope == "base":
        config = config.model_copy(update={"base_args": config.base_args | {name: value}})
    else:
        model = config.models[0]
        group = model.server_groups[0]
        group = group.model_copy(update={"overrides": group.overrides | {name: value}})
        model = model.model_copy(update={"server_groups": [group]})
        config = config.model_copy(update={"models": [model]})
    with pytest.raises(ValueError, match="owns"):
        validate_frontend_args(frontend_args, sglang=config)


@pytest.mark.parametrize("second_sidecar", ["dynamo.sglang.sidecar", "other.provider"])
def test_frontend_validates_each_groups_effective_transport(frontend_args, second_sidecar):
    model = frontend_args.sglang.models[0]
    first = model.server_groups[0]
    second = first.model_copy(update={"overrides": first.overrides | {"sidecar": second_sidecar}})
    config = frontend_args.sglang.model_copy(
        update={"models": [model.model_copy(update={"server_groups": [first, second]})]}
    )
    if second_sidecar == "other.provider":
        with pytest.raises(ValueError, match="owns the SGLang sidecar"):
            validate_frontend_args(frontend_args, sglang=config)
    else:
        validate_frontend_args(frontend_args, sglang=config)
