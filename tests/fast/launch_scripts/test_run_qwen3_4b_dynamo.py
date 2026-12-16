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


@pytest.mark.parametrize("enable_mis", [False, True])
def test_router_comparison_submits_the_same_training_recipe(monkeypatch, tmp_path, enable_mis):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    module = import_launch_script(_SCRIPT)
    runs = []
    for router in ("dynamo", "cache_aware"):
        recording.commands.clear()
        call_entrypoint(module, "execute", {"router": router, "enable_mis": enable_mis}, sandbox=tmp_path)
        command = next(command for command in recording.commands if "ray job submit" in command)
        argv = shlex.split(command)
        assert argv[argv.index("--router") + 1] == ("dynamo" if router == "dynamo" else "sglang")
        assert ("--dynamo-config" in argv) is (router == "dynamo")
        assert ("--sglang-router-policy" in argv) is (router == "cache_aware")
        assert ("--use-tis" in argv) is enable_mis
        assert ("--use-rs" in argv) is enable_mis
        assert argv[argv.index("--ref-load") + 1].endswith("/Qwen3-4B_torch_dist")
        assert argv[argv.index("--load") + 1] == argv[argv.index("--save") + 1]
        assert argv[argv.index("--load") + 1] != argv[argv.index("--ref-load") + 1]
        for flag, value in {
            "--actor-num-gpus-per-node": "4",
            "--rollout-num-gpus": "4",
            "--rollout-num-gpus-per-engine": "2",
            "--global-batch-size": "16",
            "--seed": "42",
        }.items():
            assert argv[argv.index(flag) + 1] == value
        for flag in ("--router", "--dynamo-config", "--sglang-router-policy"):
            if flag in argv:
                index = argv.index(flag)
                del argv[index : index + 2]
        runs.append(argv)
    assert runs[0] == runs[1]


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
def test_comparison_rejects_a_different_gpu_layout(overrides):
    module = import_launch_script(_SCRIPT)
    with pytest.raises(ValueError, match="one eight-GPU node"):
        module.ScriptArgs.from_env(**overrides)


def test_example_manifest_uses_the_existing_dynamo_config():
    config = load_dynamo_config(REPO_ROOT / "examples/dynamo_sidecar/dynamo.json")
    assert config.frontend.router_mode == "kv"
    assert config.pins.sglang_branch == "sglang-miles"
