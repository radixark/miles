from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

_SCRIPT = REPO_ROOT / "examples/experimental/tau2-bench/run_glm_loop_754b_lora_tau2.py"


def _commands(monkeypatch, tmp_path, entrypoint, overrides):
    freeze_environment(monkeypatch, hardware="H200")
    recording = install_command_recorder(monkeypatch)
    call_entrypoint(import_launch_script(_SCRIPT), entrypoint, overrides, sandbox=tmp_path)
    return recording.commands


def test_prepare_writes_tau2_data(monkeypatch, tmp_path):
    commands = "\n".join(
        _commands(monkeypatch, tmp_path, "prepare", {"data_dir": "/tmp/tau2", "model_dir": str(tmp_path)})
    )

    assert "make_tau2_data.py --output-dir /tmp/tau2" in commands


def test_train_defaults_wire_w8a16_lora_and_score_centering(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {})[-1]

    assert "--hf-checkpoint /root/models/GLM-5.4-FP8 " in train
    assert "--titan-train-hf-checkpoint" not in train
    assert "--lora-base-cpu-backup " in train
    assert "--check-lora-weight-equal" not in train
    assert "mlp.experts.gate_up_proj" in train
    assert "mlp.experts.down_proj" in train
    assert "--loss-type score_centering " in train
    assert "--use-dynamic-batch-size " in train
    assert "--max-tokens-per-gpu 12288 " in train
    assert "--log-probs-chunk-size 1024 " in train
    assert "--skip-actor-forward-only " in train
    assert "PYTORCH_CUDA_ALLOC_CONF" in train
    assert "expandable_segments:True" in train
    assert "NCCL_PXN_DISABLE" in train
    assert "--sglang-speculative-algorithm EAGLE " in train
    assert "--sglang-speculative-num-steps 3 " in train
    assert "--sglang-speculative-eagle-topk 1 " in train
    assert "--sglang-speculative-num-draft-tokens 4 " in train
    assert "--tito-model glm53 " in train
    assert "--eval-interval 10 " in train
    assert "--save-interval 20 " in train


def test_train_opt_in_lora_check_multistep_and_single_node_env(monkeypatch, tmp_path):
    train = _commands(
        monkeypatch,
        tmp_path,
        "train",
        {
            "model_name": "GLM-5.4-15layer-16experts-bf16",
            "check_lora_weight_equal": True,
            "global_batch_size": 32,
        },
    )[-1]

    assert "--check-lora-weight-equal " in train
    assert "--skip-actor-forward-only" not in train
    assert "PYTORCH_CUDA_ALLOC_CONF" in train
    assert "expandable_segments:True" in train
    assert "NCCL_PXN_DISABLE" not in train


def test_train_disables_eval_and_saving_and_supports_debug_rollout_only(monkeypatch, tmp_path):
    train = _commands(
        monkeypatch,
        tmp_path,
        "train",
        {"eval_interval": 0, "skip_saving": True, "mode": "debug_rollout_only"},
    )[-1]

    assert "--eval-interval" not in train
    assert "--save " not in train
    assert "--debug-rollout-only " in train
