from __future__ import annotations

import pytest
from scripts import run_kimi_k3


def _full(**kwargs):
    return run_kimi_k3.ScriptArgs(model_name="Kimi-K3", hardware="GB300", num_nodes=16, num_gpus_per_node=4, **kwargs)


def _four_layer(**kwargs):
    kwargs.setdefault("num_nodes", 1)
    return run_kimi_k3.ScriptArgs(model_name="Kimi-K3-4layer", hardware="H200", **kwargs)


# (pipeline, context, expected tp, expected ep) for every layout run in production.
@pytest.mark.parametrize(
    "pipeline_parallel_size,context_parallel_size,expected_tp,expected_ep",
    [(1, 1, 32, 64), (8, 1, 8, 8), (8, 2, 4, 8)],
)
def test_full_model_parallel_derivation(pipeline_parallel_size, context_parallel_size, expected_tp, expected_ep):
    args = _full(pipeline_parallel_size=pipeline_parallel_size, context_parallel_size=context_parallel_size)
    assert args.tensor_parallel_size == expected_tp
    assert args.expert_parallel_size == expected_ep


def test_derived_ep_saturates_the_bound_post_init_validates():
    """EP must fill the non-PP ranks of one stage; TP alone under-uses it whenever CP > 1."""
    args = _full(pipeline_parallel_size=8, context_parallel_size=2)
    model_parallel = args.tensor_parallel_size * args.context_parallel_size * args.pipeline_parallel_size
    data_parallel = 64 // model_parallel
    assert args.expert_parallel_size == args.tensor_parallel_size * args.context_parallel_size * data_parallel


def test_ep_override_wins_over_derivation():
    args = _full(pipeline_parallel_size=8, context_parallel_size=2, ep_size_override=4)
    assert args.expert_parallel_size == 4


def test_tp_override_wins_and_feeds_the_ep_derivation():
    args = _full(pipeline_parallel_size=4, context_parallel_size=1, tp_size_override=8)
    assert args.tensor_parallel_size == 8
    # DP is 2 here, so the stage still holds 16 non-PP ranks.
    assert args.expert_parallel_size == 16


def test_full_model_off_the_validated_gpu_count_needs_an_explicit_layout():
    """The 64-GPU derivation would silently produce a layout nobody has run."""
    with pytest.raises(ValueError, match="tp-size-override"):
        run_kimi_k3.ScriptArgs(model_name="Kimi-K3", hardware="H200", num_nodes=4, num_gpus_per_node=8)


@pytest.mark.parametrize("num_gpus_per_node,expected_tp", [(8, 8), (4, 4)], ids=["8-gpu-node", "4-gpu-node"])
def test_four_layer_layout_follows_the_gpu_count(num_gpus_per_node, expected_tp):
    """The rollout serves the experts replicated (EP1): Marlin is the only MXFP4 MoE runner with a LoRA path."""
    args = _four_layer(num_gpus_per_node=num_gpus_per_node)
    assert args.tensor_parallel_size == expected_tp
    assert args.expert_parallel_size == expected_tp
    assert args.rollout_tp_size == expected_tp
    assert args.rollout_ep_size == 1


@pytest.mark.parametrize("pipeline_parallel_size,context_parallel_size", [(2, 1), (1, 2)])
def test_four_layer_pp_or_cp_splits_the_node(pipeline_parallel_size, context_parallel_size):
    """PP/CP shrink TP so one 8-GPU node still holds the whole layout; EP stays at TP."""
    args = _four_layer(
        num_gpus_per_node=8, pipeline_parallel_size=pipeline_parallel_size, context_parallel_size=context_parallel_size
    )
    assert args.tensor_parallel_size == 4
    assert args.expert_parallel_size == 4
    assert args.pipeline_layer_split == ((2, 2) if pipeline_parallel_size == 2 else (4, 4))


def test_four_layer_rollout_tp_can_span_nodes():
    """TP16 pads the Marlin MoE intermediate, the layout the padding fix is only decidable on."""
    args = _four_layer(num_nodes=2, num_gpus_per_node=8, rollout_tp_size=16, rollout_ep_size=1)
    assert args.tensor_parallel_size == 8
    assert args.rollout_tp_size == 16
    assert args.rollout_ep_size == 1


def test_checkpoint_paths_derive_from_the_model_name():
    """Derive all checkpoint paths from the configured model name."""
    args = _four_layer(model_dir="/m")
    assert args.hf_checkpoint == "/m/Kimi-K3-4layer"
    assert args.bf16_checkpoint == "/m/Kimi-K3-4layer-bf16"
    assert args.ref_load == "/m/Kimi-K3-4layer-bf16_torch_dist"


def test_four_layer_pp_times_cp_above_eight_floors_tp_at_one():
    """PP*CP > 8 must derive TP=1 rather than 0 (which would raise ZeroDivisionError)."""
    args = _four_layer(num_nodes=2, num_gpus_per_node=8, pipeline_parallel_size=2, context_parallel_size=8)
    assert args.tensor_parallel_size == 1
    assert args.expert_parallel_size == 1

    with pytest.raises(ValueError, match="must divide the 8 training GPUs"):
        _four_layer(num_nodes=1, num_gpus_per_node=8, pipeline_parallel_size=2, context_parallel_size=8)


def test_k31_partial_defaults_to_radixark_hub_and_custom_hf_checkpoint_skips_download(tmp_path, monkeypatch):
    """Kimi-K3.1-4layer-64experts defaults to RadixArk on HF; an explicit --hf-checkpoint skips hf download."""
    cmds: list[str] = []

    class _FakeBackend:
        def exec_command_cpu(self, cmd: str) -> None:
            cmds.append(cmd)

    monkeypatch.setattr(run_kimi_k3, "_download_dataset", lambda _a: cmds.append("download_dataset"))

    default_args = run_kimi_k3.ScriptArgs(
        model_name="Kimi-K3.1-4layer-64experts",
        model_dir=str(tmp_path),
        hardware="H200",
        num_nodes=1,
        num_gpus_per_node=8,
    )
    assert default_args.model_org == "RadixArk"
    monkeypatch.setattr(default_args, "create_backend", lambda: _FakeBackend())
    run_kimi_k3._prepare_download(default_args)
    assert any("hf download RadixArk/Kimi-K3.1-4layer-64experts" in cmd for cmd in cmds)
    assert "download_dataset" in cmds

    cmds.clear()
    custom_args = run_kimi_k3.ScriptArgs(
        model_name="Kimi-K3.1-4layer-64experts",
        hf_checkpoint=str(tmp_path / "local-export"),
        model_dir=str(tmp_path),
        hardware="H200",
        num_nodes=1,
        num_gpus_per_node=8,
    )
    monkeypatch.setattr(custom_args, "create_backend", lambda: _FakeBackend())
    run_kimi_k3._prepare_download(custom_args)
    assert not any("hf download" in cmd for cmd in cmds)
    assert "download_dataset" in cmds


def test_attn_dp_decode_graph_bs_stays_non_empty_for_small_concurrency(monkeypatch):
    """Low --rollout-max-concurrency under attn DP must still capture at least the single attn_tp batch size."""
    from types import SimpleNamespace

    captured = {}

    def _capture_execute_train(**kwargs):
        captured["train_args"] = kwargs["train_args"]

    monkeypatch.setattr(
        run_kimi_k3.ScriptArgs,
        "create_backend",
        lambda self: SimpleNamespace(execute_train=_capture_execute_train),
    )
    args = run_kimi_k3.ScriptArgs(
        model_name="Kimi-K3.1",
        hardware="H200",
        num_nodes=4,
        num_gpus_per_node=8,
        pipeline_parallel_size=8,
        context_parallel_size=2,
        tp_size_override=2,
        ep_size_override=4,
        rollout_tp_size=32,
        rollout_ep_size=32,
        rollout_attn_dp_size=4,
        rollout_max_concurrency=16,
        skip_saving=True,
    )
    run_kimi_k3._train(args)
    assert "--sglang-cuda-graph-bs-decode 8 " in captured["train_args"]


def test_w4a16_lora_launchers_handle_concurrency_1_and_reject_rollout_bf16(monkeypatch):
    """Both W4A16 launchers reserve 1 request of KV at concurrency 1, respect late run_id freeze, and reject bf16."""
    from scripts.kimi_k31_w4a16_lora_common import train_w4a16_lora
    from scripts.run_kimi_k31_w4a16_lora_16xb300 import ScriptArgs as B300Args
    from scripts.run_kimi_k31_w4a16_lora_32xh200 import ScriptArgs as H200Args

    import miles.utils.external_utils.command_utils as U

    monkeypatch.setattr(U, "create_run_id", lambda: "frozen-run-id")
    for cls in (H200Args, B300Args):
        args = cls(rollout_max_concurrency=1, skip_saving=True)
        assert args.sglang_max_total_tokens == args.rollout_max_response_len + 1024
        assert args.run_id == "frozen-run-id"
        assert args.save_dir == f"{args.output_dir}/checkpoints"
        with pytest.raises(ValueError, match="--rollout-bf16"):
            cls(rollout_bf16=True, skip_saving=True)

    # JSON --extra-env-vars must survive intact alongside the recipe's NCCL_RAS_ENABLE=0 dict entry.
    from types import SimpleNamespace

    from miles.utils.external_utils.command_utils.base_backend import resolve_extra_env_vars

    captured: dict = {}
    monkeypatch.setattr(
        H200Args,
        "create_backend",
        lambda self: SimpleNamespace(execute_train=lambda **kwargs: captured.update(kwargs)),
    )
    train_w4a16_lora(H200Args(extra_env_vars='{"NCCL_DEBUG": "INFO", "NCCL_RAS_ENABLE": "1"}', skip_saving=True))
    merged = resolve_extra_env_vars(captured["extra_env_vars"], captured["config"])
    assert merged["NCCL_DEBUG"] == "INFO"
    assert merged["NCCL_RAS_ENABLE"] == "1"
    assert captured["extra_env_vars"]["NCCL_RAS_ENABLE"] == "0"

    # Spaces in --output-dir must survive shell tokenization of --save.
    import shlex

    captured.clear()
    train_w4a16_lora(H200Args(output_dir="/mnt/shared runs", run_id="check"))
    tokens = shlex.split(captured["train_args"])
    assert tokens[tokens.index("--save") + 1] == "/mnt/shared runs/checkpoints/check"


def test_full_kimi_k3_without_attn_dp_keeps_the_miles_router_and_its_decode_shape(monkeypatch):
    """Attention DP brings its own router, concurrency and graph sizes; a plain K3 run keeps the validated ones."""
    from types import SimpleNamespace

    captured = {}
    monkeypatch.setattr(
        run_kimi_k3.ScriptArgs,
        "create_backend",
        lambda self: SimpleNamespace(execute_train=lambda **kwargs: captured.update(kwargs)),
    )
    args = run_kimi_k3.ScriptArgs(
        model_name="Kimi-K3", hardware="GB300", num_nodes=16, num_gpus_per_node=4, skip_saving=True
    )
    run_kimi_k3._train(args)
    train_args = captured["train_args"]
    assert "--use-miles-router " in train_args
    assert "--sglang-server-concurrency 16 " in train_args
    assert "--sglang-cuda-graph-bs-decode 1 2 4 8 16 32 " in train_args
