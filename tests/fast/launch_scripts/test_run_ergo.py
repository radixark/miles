import pytest

from tests.fast.launch_scripts.py_harness import (
    REPO_ROOT,
    call_entrypoint,
    freeze_environment,
    import_launch_script,
    install_command_recorder,
)


def _train_command(monkeypatch, tmp_path, overrides):
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    module = import_launch_script(REPO_ROOT / "scripts/run_ergo.py")
    call_entrypoint(module, "train", overrides, sandbox=tmp_path)
    return recording.commands[-1]


def test_blackwell_defaults_stay_on_online_mxfp8_deep_gemm_and_gpu_peak(monkeypatch, tmp_path):
    """GB300 keeps DeepGEMM/trtllm_mha/mxfp8, 4-layer torch_dist ref-load, and GPU colocate peak."""
    four_layer = _train_command(monkeypatch, tmp_path, {"hardware": "GB300", "num_nodes": 1, "num_gpus_per_node": 4})
    assert "--sglang-moe-runner-backend deep_gemm" in four_layer
    assert "--sglang-attention-backend trtllm_mha" in four_layer
    assert "--sglang-quantization mxfp8" in four_layer
    assert "--ref-load /root/models/Ergo-4layer_torch_dist" in four_layer

    full_model = _train_command(
        monkeypatch,
        tmp_path,
        {"hardware": "GB300", "model_name": "Ergo", "recipe": "dapo-math-lora", "num_nodes": 4},
    )
    assert "--colocate-memory-peak-device gpu" in full_model
    assert "--target-modules all-linear" in full_model


def test_h200_defaults_switch_to_mxfp4_marlin_fa3_and_cpu_peak(monkeypatch, tmp_path):
    """H200 uses Marlin/FA3/MXFP4 with direct HF ref-load and host-side colocate handoff."""
    four_layer = _train_command(monkeypatch, tmp_path, {"hardware": "H200"})
    assert "--sglang-moe-runner-backend marlin" in four_layer
    assert "--sglang-attention-backend fa3" in four_layer
    assert "--sglang-quantization mxfp4" in four_layer
    assert "--ref-load /root/models/Ergo-4layer " in four_layer

    full_model = _train_command(
        monkeypatch,
        tmp_path,
        {"hardware": "H200", "model_name": "Ergo", "num_nodes": 2, "num_gpus_per_node": 8},
    )
    assert "--colocate-memory-peak-device cpu" in full_model


def test_h200_rollout_bf16_keeps_deep_gemm_and_torch_dist_while_using_fa3_and_cpu_peak(monkeypatch, tmp_path):
    four_layer = _train_command(monkeypatch, tmp_path, {"hardware": "H200", "rollout_bf16": True})
    assert "--sglang-moe-runner-backend deep_gemm" in four_layer
    assert "--sglang-attention-backend fa3" in four_layer
    assert "--sglang-quantization" not in four_layer
    assert "--ref-load /root/models/Ergo-4layer_torch_dist" in four_layer

    full_model = _train_command(
        monkeypatch,
        tmp_path,
        {"hardware": "H200", "model_name": "Ergo", "rollout_bf16": True, "num_nodes": 2, "num_gpus_per_node": 8},
    )
    assert "--colocate-memory-peak-device cpu" in full_model


def test_h200_mxfp4_rejects_routed_expert_lora_and_allows_supported_alternatives(monkeypatch, tmp_path):
    """MarlinLoraRunnerCore rejects Ergo's non-gated experts, so H200 MXFP4 routed-expert LoRA fails at launch."""
    with pytest.raises(ValueError, match="routed-expert LoRA"):
        _train_command(monkeypatch, tmp_path, {"hardware": "H200", "train_mode": "lora"})

    # Attention + shared-expert LoRA, train-only LoRA, and BF16 rollout remain valid on H200.
    attn_only = _train_command(
        monkeypatch, tmp_path, {"hardware": "H200", "train_mode": "lora", "lora_routed_experts": False}
    )
    assert "--target-modules attn," in attn_only
    _train_command(monkeypatch, tmp_path, {"hardware": "H200", "train_mode": "lora", "lora_train_only": True})
    _train_command(monkeypatch, tmp_path, {"hardware": "H200", "train_mode": "lora", "rollout_bf16": True})


def test_h200_prepare_commands_accept_the_lora_recipe_while_train_rejects_it(monkeypatch, tmp_path):
    """Dataset/checkpoint preparation does not serve Marlin LoRA, so only `train` rejects H200 routed-expert LoRA."""
    freeze_environment(monkeypatch)
    recording = install_command_recorder(monkeypatch)
    module = import_launch_script(REPO_ROOT / "scripts/run_ergo.py")
    overrides = {"hardware": "H200", "model_name": "Ergo", "recipe": "dapo-math-lora", "num_nodes": 2}

    call_entrypoint(module, "prepare_download", overrides, sandbox=tmp_path)
    call_entrypoint(module, "prepare_data", overrides, sandbox=tmp_path)
    assert any("dapo-math-17k" in cmd for cmd in recording.commands)

    with pytest.raises(ValueError, match="routed-expert LoRA"):
        call_entrypoint(module, "train", overrides, sandbox=tmp_path)
