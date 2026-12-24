from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)

_SCRIPT = REPO_ROOT / "examples/geo3k_vlm/run_glm_loop_754b_lora_geo3k.py"


def _commands(monkeypatch, tmp_path, entrypoint, overrides):
    freeze_environment(monkeypatch, hardware="H200")
    recording = install_command_recorder(monkeypatch)
    call_entrypoint(import_launch_script(_SCRIPT), entrypoint, overrides, sandbox=tmp_path)
    return recording.commands


def test_prepare_downloads_geo3k_imgurl(monkeypatch, tmp_path):
    commands = "\n".join(
        _commands(monkeypatch, tmp_path, "prepare", {"data_dir": "/tmp/vlm_data", "model_dir": str(tmp_path)})
    )

    assert "chenhegu/geo3k_imgurl" in commands
    assert "/tmp/vlm_data" in commands


def test_train_defaults_wire_token_space_vlm_w8a16_lora_and_vram_caps(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {})[-1]

    assert "--hf-checkpoint /root/models/GLM-5.4-FP8 " in train
    assert "--titan-train-hf-checkpoint" not in train
    assert "--train-backend torchtitan " in train
    assert "--titan-model-name glm_loop " in train
    assert "--multimodal-token-space-processing " in train
    assert "--sglang-enable-token-space-processor " in train
    assert "--sglang-mm-enable-dp-encoder " in train
    assert "--sglang-mm-attention-backend" not in train
    assert "--shared-media-dir /root/datasets/geo3k_imgurl/media " in train
    assert "--apply-chat-template " in train
    assert "enable_thinking" not in train
    assert "--rm-type math " in train
    assert "--rollout-top-p 1.0 " in train
    assert "--rollout-top-k -1 " in train
    assert "--loss-type score_centering " in train
    assert "--score-centering-is tis " in train
    assert "--rollout-top-logprobs-num 128 " in train
    assert "--use-rollout-logprobs " in train
    assert "--disable-grpo-std-normalization " in train
    assert "--rollout-max-response-len 1024 " in train
    assert "--eval-max-response-len 1024 " in train
    assert "--length-penalty-coeff 0.1 " in train
    assert "--length-penalty-min-tokens 128 " in train
    assert "--lr 5e-05 " in train
    assert "--lora-base-cpu-backup " in train
    assert "--check-lora-weight-equal" not in train
    assert "mlp.experts.gate_up_proj" in train
    assert "mlp.experts.down_proj" in train
    assert "--use-dynamic-batch-size " in train
    assert "--max-tokens-per-gpu 12288 " in train
    assert "--log-probs-chunk-size 512 " in train
    assert "--skip-actor-forward-only " in train
    assert "PYTORCH_CUDA_ALLOC_CONF" in train
    assert "expandable_segments:True" in train
    assert "NCCL_PXN_DISABLE" in train
    assert "--sglang-speculative-algorithm EAGLE " in train
    assert "--use-rollout-routing-replay " in train
    assert "--use-output-store" not in train


def test_train_15layer_single_node_opt_in_check_and_multistep(monkeypatch, tmp_path):
    train = _commands(
        monkeypatch,
        tmp_path,
        "train",
        {
            "model_name": "GLM-5.4-15layer-16experts-bf16",
            "check_lora_weight_equal": True,
            "global_batch_size": 128,
            "length_penalty_coeff": 0.3,
            "length_penalty_min_tokens": 64,
            "eval_interval": 0,
            "skip_saving": True,
            "mode": "debug_rollout_only",
        },
    )[-1]

    assert "--actor-num-nodes 1 " in train
    assert "--expert-model-parallel-size 8 " in train
    assert "--check-lora-weight-equal " in train
    assert "--length-penalty-coeff 0.3 " in train
    assert "--length-penalty-min-tokens 64 " in train
    assert "--skip-actor-forward-only" not in train
    assert "NCCL_PXN_DISABLE" not in train
    assert "--eval-interval" not in train
    assert "--save " not in train
    assert "--debug-rollout-only " in train


def test_train_can_disable_length_penalty(monkeypatch, tmp_path):
    train = _commands(monkeypatch, tmp_path, "train", {"length_penalty_coeff": 0.0})[-1]

    assert "--length-penalty-coeff" not in train
    assert "--length-penalty-min-tokens" not in train
