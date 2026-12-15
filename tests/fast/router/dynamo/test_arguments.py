from types import SimpleNamespace

import pytest
from tests.fast.fixtures.rollout_args_fixtures import make_args

from miles.router.dynamo.arguments import validate_rollout_args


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
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
    with pytest.raises(ValueError, match="Dynamo requires the standard rollout"):
        parse_fsdp_test_config("--dynamo-config", "unused-deployment.yaml")
