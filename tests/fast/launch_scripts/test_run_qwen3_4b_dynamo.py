import shlex
from unittest.mock import Mock

import pytest
from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

from miles.router.dynamo.config import load_dynamo_config
from miles.utils.external_utils.command_utils.base_backend import BaseCommandBackend

_SCRIPT = REPO_ROOT / "scripts/run_qwen3_4b_dynamo.py"


@pytest.mark.parametrize("layout, gpus", [("dedicated", "4"), ("pd", "4"), ("colocate", "8")])
@pytest.mark.parametrize("enable_mis", [False, True])
def test_dynamo_example_launches_managed_engines(monkeypatch, tmp_path, layout, gpus, enable_mis):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    module = import_launch_script(_SCRIPT)
    call_entrypoint(module, "execute", {"layout": layout, "enable_mis": enable_mis}, sandbox=tmp_path)
    command = next(command for command in recording.commands if "ray job submit" in command)
    argv = shlex.split(command)
    assert argv[argv.index("--router") + 1] == "dynamo"
    assert argv[argv.index("--dynamo-config") + 1].endswith("/examples/dynamo_sidecar/dynamo.json")
    assert ("--use-tis" in argv) is enable_mis
    assert ("--use-rs" in argv) is enable_mis
    assert argv[argv.index("--ref-load") + 1].endswith("/Qwen3-4B_torch_dist")
    assert argv[argv.index("--load") + 1] == argv[argv.index("--save") + 1]
    assert argv[argv.index("--load") + 1] != argv[argv.index("--ref-load") + 1]
    assert ("--colocate" in argv) == (layout == "colocate")
    for flag, value in {
        "--prefill-num-servers": "1",
        "--sglang-disaggregation-transfer-backend": "mooncake",
        "--pause-generation-mode": "in_place",
    }.items():
        if layout == "pd":
            assert argv[argv.index(flag) + 1] == value
        else:
            assert flag not in argv
    for flag, value in {
        "--actor-num-gpus-per-node": gpus,
        "--rollout-num-gpus": gpus,
        "--rollout-num-gpus-per-engine": "2",
        "--global-batch-size": "16",
        "--seed": "42",
    }.items():
        assert argv[argv.index(flag) + 1] == value


@pytest.mark.parametrize("backend", ["ray", "kubernetes"])
def test_launcher_passes_the_recipe_through_either_backend(monkeypatch, backend):
    module = import_launch_script(_SCRIPT)
    monkeypatch.setenv("MILES_SCRIPT_CLUSTER_BACKEND", backend)
    submit = Mock()
    monkeypatch.setattr(BaseCommandBackend, "execute_train", submit)
    args = module.ScriptArgs.from_env(hardware="H200", model_dir="/mounted/models")
    module.execute(args)
    assert args.cluster_backend.value == backend
    assert submit.call_args.kwargs["num_gpus_per_node"] == 8
    assert "--hf-checkpoint /mounted/models/Qwen3-4B" in submit.call_args.kwargs["train_args"]


@pytest.mark.parametrize("overrides", [{"num_nodes": 2}, {"num_gpus_per_node": 4}])
def test_example_rejects_a_different_gpu_layout(overrides):
    module = import_launch_script(_SCRIPT)
    with pytest.raises(ValueError, match="one eight-GPU node"):
        module.ScriptArgs.from_env(**overrides)


def test_example_manifest_uses_the_existing_dynamo_config():
    config = load_dynamo_config(REPO_ROOT / "examples/dynamo_sidecar/dynamo.json")
    assert config.frontend.router_mode == "kv"
    assert config.sidecar.env["SGLANG_RUST_SERVER"] == "1"
    assert config.pins.sglang_branch == "sglang-miles"
