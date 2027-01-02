import importlib.util
import json
import re
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import safetensors.torch
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from miles import platforms
from miles.backends.torchtitan_utils import arguments
from miles.backends.torchtitan_utils import hf_weight_iterator as titan_weight_iterator
from miles.backends.torchtitan_utils import parallel as tp
from miles.backends.torchtitan_utils.args_namespace import TorchtitanArgsNamespace
from miles.backends.torchtitan_utils.arguments import validate_torchtitan_args
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement, checkpoint_towers
from miles.platforms.xpu import XpuPlatform
from miles.utils.arguments import parse_args_and_get_parser
from miles.utils.hf_utils.weight_mapping import HfWeightMapping
from miles.utils.lora import arguments as lora_arguments

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])


def _args(**overrides) -> Namespace:
    base = dict(
        titan_model_name="qwen3",
        seq_length=8192,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        max_tokens_per_gpu=None,
        log_probs_backend="torch",
        colocate=False,
        update_weight_transfer_mode="broadcast",
        titan_fsdp_gather_once=False,
        titan_moe_capacity_factor=None,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        actor_num_nodes=1,
        actor_num_gpus_per_node=4,
        dp_replicate_size=1,
        max_seq_len=8192,
        rollout_max_response_len=4096,
        ref_update_interval=None,
        async_save=False,
        ci_test=False,
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        optimizer_cpu_offload=False,
        stream_optimizer_state_to_disk=False,
        stream_optimizer_state_moment_dtype="fp32",
        fp16=False,
        lr_decay_style="constant",
        lr_warmup_fraction=None,
        lr_wsd_decay_iters=None,
        lr_decay_iters=None,
        lora_rank=0,
        lora_type="lora",
        lora_A_init_method="kaiming",
        lora_dropout=0.0,
        lora_adapter_path=None,
        lora_train_only=False,
        colocate_memory_peak_device="cpu",
        titan_fsdp_reduce_dtype="float32",
        titan_fp8_recipe=None,
        titan_fp8_filter_fqns=[],
        titan_params_on_device=False,
        # read by the padded-rows loss layout's startup check on a static-shape platform
        train_backend="torchtitan",
        loss_type="policy_loss",
        qkv_format="thd",
        advantage_estimator="grpo",
        entropy_coef=0.0,
        tensor_model_parallel_size=1,
        true_on_policy_mode=False,
        allgather_cp=False,
        use_sampling_support_replay=False,
        use_opsm=False,
        use_tis=False,
        custom_tis_function_path=None,
        get_mismatch_metrics=False,
        use_opd=False,
        custom_pg_loss_reducer_function_path=None,
        dump_details=None,
        multi_lora=False,
        multimodal_keys=None,
    )
    return Namespace(**{**base, **overrides})


def test_the_backend_needs_torch_214(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.13.0")
    with pytest.raises(ValueError, match="torch>=2.14"):
        validate_torchtitan_args(_args())
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(_args())


def test_the_sequence_must_cover_the_rotary_tables(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="seq-length"):
        validate_torchtitan_args(_args(seq_length=8192, max_seq_len=16384))
    with pytest.raises(ValueError, match="no room for a prompt"):
        validate_torchtitan_args(_args(seq_length=8192, max_seq_len=None, rollout_max_response_len=8192))
    validate_torchtitan_args(_args(seq_length=16384, max_seq_len=None, rollout_max_response_len=8192))


def test_an_async_save_of_lora_adapters_is_refused(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="drop --async-save"):
        validate_torchtitan_args(_args(async_save=True, lora_rank=8))
    validate_torchtitan_args(_args(async_save=True))


_PLATFORM_FACTS = (
    "dynamic_shapes",
    "compile_backend",
    "triton_kernels",
    "flex_attention",
    "trains_multimodal_encoders",
    "rooted_reduce",
    "premul_sum_reduce",
    "weight_transfer_modes",
    "titan_fp8_rowwise",
    "titan_params_on_device",
    "titan_auto_skip_actor_forward_only",
)


@pytest.fixture
def on_tpu(monkeypatch):
    """The process platform takes TpuPlatform's facts, read from its module loaded against a stub torch_tpu."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location("_test_tpu_platform", Path(platforms.__file__).with_name("tpu.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fact in _PLATFORM_FACTS:
        monkeypatch.setattr(platforms.current_platform, fact, getattr(module.TpuPlatform, fact))
    # the inner-attention swap still picks the TPU kernels by IS_TPU
    monkeypatch.setattr(platforms, "IS_TPU", True)


def _tpu_args(**overrides) -> Namespace:
    return _args(update_weight_transfer_mode="disk-delta", **overrides)


def test_a_tpu_microbatch_cannot_outgrow_the_largest_length_bucket(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="max-tokens-per-gpu 16384 exceeds"):
        validate_torchtitan_args(_tpu_args(use_dynamic_batch_size=True, max_tokens_per_gpu=16384))
    validate_torchtitan_args(_tpu_args(use_dynamic_batch_size=True, max_tokens_per_gpu=8192))
    # fixed-size microbatches pack micro_batch_size samples, each up to --seq-length
    with pytest.raises(ValueError, match="micro-batch-size 2"):
        validate_torchtitan_args(_tpu_args(micro_batch_size=2))
    validate_torchtitan_args(_tpu_args(micro_batch_size=1))


def test_tpu_sequence_length_is_a_whole_number_of_attention_blocks(monkeypatch, on_tpu):
    """Every microbatch pads to --seq-length, which the TPU attention kernel reshapes into 1024-token blocks."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="seq-length 3000 must be a multiple of 1024"):
        validate_torchtitan_args(_tpu_args(seq_length=3000, max_seq_len=None, rollout_max_response_len=2048))
    validate_torchtitan_args(_tpu_args(seq_length=8192))


def test_tpu_context_parallelism_needs_a_sequence_length_that_shards_evenly(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(_tpu_args(context_parallel_size=2))
    validate_torchtitan_args(_tpu_args(context_parallel_size=3, seq_length=3072, max_seq_len=3072))
    with pytest.raises(ValueError, match="context-parallel-size 3 does not divide --seq-length 4096"):
        validate_torchtitan_args(_tpu_args(context_parallel_size=3, seq_length=4096, max_seq_len=4096))


def test_true_on_policy_refuses_lora_fp8_routing_replay_and_losses_off_the_padded_rows(monkeypatch, on_tpu):
    """Only the padded-row losses score with the engine's log-prob kernel, the installed forward skips adapters and
    FP8, and the MoE value routes on current weights, never replayed ids."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(platforms.current_platform, "device_type", "tpu")
    mode = dict(true_on_policy_mode=True, rollout_num_gpus_per_engine=1, rollout_top_p=1.0, rollout_top_k=-1)
    validate_torchtitan_args(_tpu_args(**mode))
    with pytest.raises(ValueError, match="padded-row losses"):
        validate_torchtitan_args(_tpu_args(**mode, loss_type="sft_loss"))
    with pytest.raises(ValueError, match="LoRA"):
        validate_torchtitan_args(_tpu_args(**mode, lora_rank=8))
    with pytest.raises(ValueError, match="titan-fp8-recipe"):
        validate_torchtitan_args(_tpu_args(**mode, titan_fp8_recipe="rowwise_with_gw_hp"))
    with pytest.raises(ValueError, match="routing replay"):
        validate_torchtitan_args(_tpu_args(**mode, use_routing_replay=True, use_rollout_routing_replay=True))
    with pytest.raises(ValueError, match="routing replay"):
        validate_torchtitan_args(_tpu_args(**mode, use_routing_replay=True))
    # the engine-side MoE value runs every expert on each rank
    with pytest.raises(ValueError, match="expert-model-parallel-size 4"):
        validate_torchtitan_args(_tpu_args(**mode, expert_model_parallel_size=4))


def test_tpu_expert_parallelism_spans_every_trainer_rank(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(_tpu_args(expert_model_parallel_size=4))
    with pytest.raises(ValueError, match=r"expert-model-parallel-size 2 must be 1 or 4 \(the trainer's 4 ranks / "):
        validate_torchtitan_args(_tpu_args(expert_model_parallel_size=2))
    # a platform whose routed experts run on its own MoE kernels (neuron) takes every expert on each rank
    monkeypatch.setattr(platforms.current_platform, "grouped_mm", False)
    with pytest.raises(NotImplementedError, match="own MoE kernels"):
        validate_torchtitan_args(_tpu_args(expert_model_parallel_size=4))


def test_moe_capacity_factor_needs_the_static_shape_ep_dispatcher(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(_tpu_args(expert_model_parallel_size=4, titan_moe_capacity_factor=2.0))
    for bad in (0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="expected a finite value > 0"):
            validate_torchtitan_args(_tpu_args(expert_model_parallel_size=4, titan_moe_capacity_factor=bad))
    with pytest.raises(ValueError, match="static-shape EP dispatcher"):
        validate_torchtitan_args(_tpu_args(titan_moe_capacity_factor=2.0))
    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", True)
    with pytest.raises(ValueError, match="static-shape EP dispatcher"):
        validate_torchtitan_args(_tpu_args(expert_model_parallel_size=4, titan_moe_capacity_factor=2.0))


@pytest.mark.parametrize(
    ("trainer_ranks", "dp_replicate", "accepted", "refused"),
    [
        # HSDP 2 x 4: EP over one replica's 4 ranks holds EP shard i % 4 whole on rank i
        (8, 2, [1, 4], [2, 8]),
        (16, 4, [1, 4], [2, 8, 16]),
        (16, 2, [1, 8], [2, 4, 16]),
    ],
)
def test_tpu_expert_parallelism_spans_one_hsdp_replica(
    monkeypatch, on_tpu, trainer_ranks, dp_replicate, accepted, refused
):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    replica = trainer_ranks // dp_replicate
    hsdp = dict(actor_num_gpus_per_node=trainer_ranks, dp_replicate_size=dp_replicate)
    for ep in accepted:
        validate_torchtitan_args(_tpu_args(**hsdp, expert_model_parallel_size=ep))
    for ep in refused:
        message = (
            rf"expert-model-parallel-size {ep} must be 1 or {replica} \(the trainer's {trainer_ranks} ranks / "
            rf"--dp-replicate-size {dp_replicate}\) .* smaller than one replica's ranks"
        )
        with pytest.raises(ValueError, match=message):
            validate_torchtitan_args(_tpu_args(**hsdp, expert_model_parallel_size=ep))


def test_the_triton_log_prob_kernel_is_refused_on_tpu(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="Triton"):
        validate_torchtitan_args(_tpu_args(log_probs_backend="fused"))


def test_tpu_weights_reach_disaggregated_engines_over_supported_modes(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    for unsupported in (dict(update_weight_transfer_mode="broadcast"), dict(colocate=True)):
        with pytest.raises(ValueError, match="update-weight-transfer-mode custom or disk-delta"):
            validate_torchtitan_args(_args(**{"update_weight_transfer_mode": "disk-delta", **unsupported}))
    validate_torchtitan_args(_tpu_args())
    validate_torchtitan_args(_args(update_weight_transfer_mode="custom"))


@pytest.fixture
def on_xpu(monkeypatch):
    """The process platform takes XpuPlatform's facts."""
    for fact in _PLATFORM_FACTS:
        monkeypatch.setattr(platforms.current_platform, fact, getattr(XpuPlatform, fact))


def test_the_triton_log_prob_kernel_is_refused_on_xpu(monkeypatch, on_xpu):
    """miles.kernels' Triton kernels are CUDA Triton; XPU fails at startup, not at the first loss."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="Triton"):
        validate_torchtitan_args(_args(log_probs_backend="fused"))
    validate_torchtitan_args(_args(log_probs_backend="torch"))


@pytest.mark.parametrize(
    "unsupported",
    [
        dict(update_weight_transfer_mode="p2p"),
        dict(update_weight_transfer_mode="disk-delta"),
        dict(colocate=True),
    ],
)
def test_xpu_weights_reach_disaggregated_engines_by_broadcast_or_http_lora_only(monkeypatch, on_xpu, unsupported):
    """Every other mode has a CUDA call on its path: a CUDA replica, a CUDA stream, CUDA IPC."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="update-weight-transfer-mode broadcast or http-lora"):
        validate_torchtitan_args(_args(**unsupported))
    validate_torchtitan_args(_args(update_weight_transfer_mode="broadcast"))
    validate_torchtitan_args(_args(update_weight_transfer_mode="http-lora"))


def test_xpu_validation_ignores_the_static_shape_limits(monkeypatch, on_xpu):
    """XPU compiles dynamic shapes as CUDA does, so no microbatch pads to --seq-length."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(
        _args(
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=16384,
            seq_length=3000,
            max_seq_len=None,
            rollout_max_response_len=2048,
            expert_model_parallel_size=2,
        )
    )


def test_gpu_validation_ignores_the_tpu_limits(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(
        _args(use_dynamic_batch_size=True, max_tokens_per_gpu=16384, log_probs_backend="fused", colocate=True)
    )


@pytest.mark.parametrize("n_tokens", [1, 1024, 5000, 8192])
def test_a_static_shape_platform_pads_each_microbatch_to_the_sequence_length(monkeypatch, n_tokens):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    trainer = SimpleNamespace(
        parallelism=SimpleNamespace(pp_enabled=False, cp_enabled=False),
        config=SimpleNamespace(training=SimpleNamespace(max_context_length=8192)),
    )
    assert TitanTrainer.padded_length(trainer, n_tokens) == n_tokens, "a dynamic-shape platform keeps the length"
    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    assert TitanTrainer.padded_length(trainer, n_tokens) == 8192
    with pytest.raises(ValueError, match="the fixed shape every microbatch pads to"):
        TitanTrainer.padded_length(trainer, 8193)


def test_compiled_blocks_share_one_graph_across_layers():
    """Each block's forward is compiled in place; a graph per layer would multiply the recompile budget."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.trainer import _compile_blocks

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)

        def forward(self, x):
            return torch.relu(self.linear(x)) + x

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleDict({str(i): Block() for i in range(3)})
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    _compile_blocks([model], backend="eager")
    x = torch.randn(4, 8)
    for block in model.layers.values():
        torch.testing.assert_close(block(x), Block.forward(block, x))
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1


def test_a_static_shape_platform_compiles_static_graphs_for_every_pass_and_bucket(monkeypatch):
    """Each pass with its own guards compiles once per bucket, and none may turn dynamic, which TPU rejects."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import TpuFlashInnerAttention
    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    trainer = SimpleNamespace(
        config=SimpleNamespace(training=SimpleNamespace(max_context_length=8192), true_on_policy=False),
        parallelism=SimpleNamespace(ep_enabled=False),
        model_parts=[],
    )

    def configure_fixed_shape_compile(*, num_passes):
        TitanTrainer.configure_fixed_shape_compile(trainer, num_passes=num_passes)

    # dynamo's own patch: monkeypatch's undo deletes a config key, which hides it from every later compile
    with torch._dynamo.config.patch(
        recompile_limit=1, automatic_dynamic_shapes=True, skip_fwd_side_effects_in_bwd_under_checkpoint=False
    ):
        configure_fixed_shape_compile(num_passes=3)
        assert torch._dynamo.config.recompile_limit == 1, "a dynamic-shape platform compiles one graph per pass"
        assert torch._dynamo.config.automatic_dynamic_shapes

        monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
        configure_fixed_shape_compile(num_passes=2)
        # one shape, and two block variants (dense and MoE) per class
        assert torch._dynamo.config.recompile_limit == 2 * 2
        assert not torch._dynamo.config.automatic_dynamic_shapes
        configure_fixed_shape_compile(num_passes=3)
        assert torch._dynamo.config.recompile_limit == 2 * 3
        # true on-policy blocks share one forward over three graphs: the first block, gated delta net, attention
        trainer.config.true_on_policy = True
        configure_fixed_shape_compile(num_passes=3)
        assert torch._dynamo.config.recompile_limit == 3 * 3
        # a sliding-window layer runs another kernel than a full-attention one in the same forward
        attentions = [object.__new__(TpuFlashInnerAttention) for _ in range(3)]
        for attention, window_size in zip(attentions, (None, 128, 128), strict=True):
            torch.nn.Module.__init__(attention)
            attention.window_size = window_size
        trainer.model_parts = [torch.nn.Sequential(*attentions)]
        configure_fixed_shape_compile(num_passes=3)
        assert torch._dynamo.config.recompile_limit == 3 * 2 * 3
        assert not torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint
        # RoutedExperts pushes the EP mesh inside the compiled checkpointed block
        trainer.parallelism.ep_enabled = True
        configure_fixed_shape_compile(num_passes=3)
        assert torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint


def test_context_parallelism_is_rejected_for_qwen3_5(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="context parallelism"):
        validate_torchtitan_args(_args(titan_model_name="qwen3_5", context_parallel_size=2))


def test_unsupported_flags_are_rejected_rather_than_ignored(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="ref-update-interval"):
        validate_torchtitan_args(_args(ref_update_interval=4))


def test_the_replay_checker_is_refused_where_blocks_compile_fullgraph(monkeypatch):
    """The checker syncs to the host from inside a block; a static-shape platform compiles blocks fullgraph."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(arguments.current_platform, "dynamic_shapes", False)
    rollout_replay = dict(use_routing_replay=True, use_rollout_routing_replay=True)
    validate_torchtitan_args(_args(**rollout_replay))
    with pytest.raises(ValueError, match="ci-test"):
        validate_torchtitan_args(_args(ci_test=True, **rollout_replay))
    monkeypatch.setattr(arguments.current_platform, "dynamic_shapes", True)
    validate_torchtitan_args(_args(ci_test=True, **rollout_replay))


def test_recording_routes_in_a_compiled_block_is_refused_without_dynamic_shapes(monkeypatch):
    """Recording appends to the queue inside the block, so every microbatch recompiles on a static-shape platform."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(arguments.current_platform, "dynamic_shapes", False)
    with pytest.raises(ValueError, match="use-rollout-routing-replay"):
        validate_torchtitan_args(_args(use_routing_replay=True))
    monkeypatch.setattr(arguments.current_platform, "dynamic_shapes", True)
    validate_torchtitan_args(_args(use_routing_replay=True))


def test_lora_flags_torchtitan_cannot_honor_are_rejected(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    validate_torchtitan_args(_args(lora_rank=8))
    with pytest.raises(ValueError, match="qwen3 only"):
        validate_torchtitan_args(_args(lora_rank=8, titan_model_name="glm5_next"))
    with pytest.raises(ValueError, match="--lora-type lora"):
        validate_torchtitan_args(_args(lora_rank=8, lora_type="canonical_lora"))
    with pytest.raises(ValueError, match="kaiming"):
        validate_torchtitan_args(_args(lora_rank=8, lora_A_init_method="xavier"))
    with pytest.raises(ValueError, match="no dropout"):
        validate_torchtitan_args(_args(lora_rank=8, lora_dropout=0.05))
    with pytest.raises(ValueError, match="grad buffers"):
        validate_torchtitan_args(_args(lora_rank=8, colocate_memory_peak_device="gpu"))
    validate_torchtitan_args(_args(lora_rank=8, colocate_memory_peak_device="gpu", lora_train_only=True))


def test_lora_defaults_are_the_values_torchtitan_honors(tmp_path, monkeypatch):
    """A torchtitan LoRA command without --lora-type or --lora-A-init-method must not hit the refusals.

    Parsed end to end: validate_torchtitan_args refuses any --lora-type but lora, so it only passes after
    miles_validate_args has resolved the default. torchtitan runs in the default raw mode, so a default
    keyed on raw mode alone would pick canonical_lora.
    """
    from transformers import Qwen3Config

    Qwen3Config(num_hidden_layers=1).save_pretrained(tmp_path)
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setattr(
        lora_arguments.HfWeightMapping,
        "from_config",
        lambda config: HfWeightMapping(frozenset({"model.layers.0.self_attn.q_proj.weight"})),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--train-backend",
            "torchtitan",
            "--hf-checkpoint",
            str(tmp_path),
            "--lora-rank",
            "8",
            "--target-modules",
            "q_proj",
            "--rollout-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--actor-num-gpus-per-node",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
        ],
    )

    args, _ = parse_args_and_get_parser()

    assert (args.lora_type, args.lora_A_init_method) == ("lora", "kaiming")


def test_adapter_splits_experts_per_rank():
    split_adapter = SimpleNamespace(
        from_hf_map={
            "model.layers.{}.mlp.experts.{}.gate_proj.weight": "layers.{}.feed_forward.routed_experts.w1_EFD",
            "model.layers.{}.mlp.experts.{}.down_proj.weight": "layers.{}.feed_forward.routed_experts.w2.weight",
        }
    )
    grouped_adapter = SimpleNamespace(
        from_hf_map={
            "model.language_model.layers.{}.mlp.experts.down_proj": "layers.{}.feed_forward.routed_experts.w2.weight",
        }
    )
    assert titan_weight_iterator.adapter_splits_experts_per_rank(split_adapter) is True
    assert titan_weight_iterator.adapter_splits_experts_per_rank(grouped_adapter) is False


def test_lora_targets_bypass_megatrons_native_spec(monkeypatch):
    """torchtitan runs in the default raw mode; megatron's native adapter spec must not vet its targets."""
    hf_config = SimpleNamespace(model_type="qwen3", to_dict=lambda: {"model_type": "qwen3"})
    monkeypatch.setattr(lora_arguments, "load_hf_config", lambda path: hf_config)
    monkeypatch.setattr(
        lora_arguments.HfWeightMapping,
        "from_config",
        lambda config: HfWeightMapping(frozenset({"model.layers.0.self_attn.q_proj.weight"})),
    )
    monkeypatch.setattr(
        lora_arguments,
        "resolve_adapter_targets",
        lambda *args, **kwargs: pytest.fail("torchtitan LoRA targets went through megatron's native spec"),
    )
    args = Namespace(
        train_backend="torchtitan",
        megatron_to_hf_mode="raw",
        hf_checkpoint="/hf",
        lora_rank=8,
        lora_alpha=None,
        lora_adapter_path=None,
        lora_adapter_convert_save=None,
        debug_rollout_only=False,
        lora_type="lora",
        target_modules="q_proj",
        exclude_modules=None,
        experts_shared_outer_loras=False,
        multi_lora_n_adapters=0,
    )
    lora_arguments.validate_lora_args(args)
    assert args.lora_adapter_targets == ["q_proj"]


def _config_args(
    *,
    update_weight_transfer_mode: str = "broadcast",
    custom_weight_transfer_protocol_path=None,
    colocate: bool = False,
    **overrides: object,
) -> Namespace:
    base = dict(
        optimizer="adam",
        titan_model_name="qwen3",
        titan_model_flavor="0.6B",
        seq_length=4096,
        dp_replicate_size=1,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        global_batch_size=8,
        micro_batch_size=1,
        clip_grad=1.0,
        lr=1e-6,
        min_lr=0.0,
        lr_warmup_iters=0,
        lr_decay_style="constant",
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_eps=1e-8,
        weight_decay=0.1,
        seed=1,
        gradient_checkpointing=False,
        optimizer_cpu_offload=False,
        titan_fsdp_gather_once=False,
        titan_moe_capacity_factor=None,
        titan_fsdp_reduce_dtype="float32",
        titan_fp8_recipe=None,
        titan_fp8_filter_fqns=[],
        titan_params_on_device=False,
        save=None,
        load=None,
        async_save=False,
    )
    return Namespace(
        backend=TorchtitanArgsNamespace(**{**base, **overrides}),
        true_on_policy_mode=False,
        colocate=colocate,
        update_weight_transfer_mode=update_weight_transfer_mode,
        custom_weight_transfer_protocol_path=custom_weight_transfer_protocol_path,
    )


def _checkpoint_dir(tmp_path, **config) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", **config}))
    return str(tmp_path)


@pytest.fixture
def single_gpu_dims(monkeypatch):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import config as titan_config

    monkeypatch.setattr(titan_config.dist, "get_world_size", lambda group=None: 1)


def test_a_tied_checkpoint_is_refused_under_pipeline_parallelism(tmp_path, single_gpu_dims):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import build_trainer_config

    hf = _checkpoint_dir(tmp_path, tie_word_embeddings=True)
    with pytest.raises(ValueError, match="pipeline"):
        build_trainer_config(
            _config_args(pipeline_model_parallel_size=2), hf_assets_path=hf, lr_total_steps=1, dump_subdir="x"
        )


def test_the_lr_schedule_follows_miles_flags_not_torchtitan_defaults(tmp_path, single_gpu_dims):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import build_trainer_config

    hf = _checkpoint_dir(tmp_path, tie_word_embeddings=False)
    constant = build_trainer_config(
        _config_args(lr_warmup_iters=3), hf_assets_path=hf, lr_total_steps=10, dump_subdir="x"
    )
    assert (constant.optim.lr_scheduler.warmup_steps, constant.optim.lr_scheduler.min_lr_factor) == (3, 1.0)
    cosine = build_trainer_config(
        _config_args(lr_decay_style="cosine", lr=1e-6, min_lr=1e-7),
        hf_assets_path=hf,
        lr_total_steps=10,
        dump_subdir="x",
    )
    assert cosine.optim.lr_scheduler.decay_type == "cosine"
    assert cosine.optim.lr_scheduler.min_lr_factor == pytest.approx(0.1)


def _layer_linears_accumulate_in_place(model) -> bool:
    from torchtitan.models.common.linear import Linear

    return any(
        linear.inplace_wgrad_accum for layer in model.layers for _, linear, _, _ in layer.traverse(Linear.Config)
    )


def test_a_static_shape_platform_always_compiles_its_blocks(tmp_path, single_gpu_dims, on_tpu):
    """Eager torch_tpu runs every op as its own program, so TPU compiles its blocks with no flag asking for it."""
    from miles.backends.torchtitan_utils.config import build_trainer_config

    config = build_trainer_config(
        _config_args(),
        hf_assets_path=_checkpoint_dir(tmp_path, tie_word_embeddings=False),
        lr_total_steps=1,
        dump_subdir="x",
    )
    assert config.compile_backend == "tpu"
    assert config.model.local_compile_regions == []
    assert not _layer_linears_accumulate_in_place(config.model), "a traced backward cannot add into .grad in place"


def test_gpu_runs_its_blocks_eager(tmp_path, single_gpu_dims):
    from miles.backends.torchtitan_utils.config import build_trainer_config

    hf = _checkpoint_dir(tmp_path, tie_word_embeddings=False)
    eager = build_trainer_config(_config_args(), hf_assets_path=hf, lr_total_steps=1, dump_subdir="x")
    assert eager.compile_backend is None and eager.model.local_compile_regions
    assert _layer_linears_accumulate_in_place(eager.model)


def test_a_platform_without_sparse_flex_attention_gets_tpu_flash_attention_in_every_layer(
    tmp_path, single_gpu_dims, on_tpu
):
    from miles.backends.torchtitan_utils.config import TpuFlashInnerAttention, build_trainer_config

    config = build_trainer_config(
        _config_args(),
        hf_assets_path=_checkpoint_dir(tmp_path, tie_word_embeddings=False),
        lr_total_steps=1,
        dump_subdir="x",
    )
    inner = {type(layer.attention.inner_attention) for layer in config.model.layers}
    assert inner == {TpuFlashInnerAttention.Config}


def test_tpu_attention_segments_restart_where_the_positions_do():
    """The kernel masks across segments, so a segment must start exactly where a packed sequence (or the pad) does."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import TpuFlashInnerAttention

    positions = torch.cat([torch.arange(n) for n in (700, 900, 1200, 1296)])
    segment_ids = TpuFlashInnerAttention.Config().build_attention_metadata(positions)
    assert segment_ids.dtype == torch.int32
    assert torch.all(segment_ids[1:] >= segment_ids[:-1]), "the kernel skips blocks assuming non-decreasing ids"
    starts = (positions == 0).cumsum(-1)
    assert torch.equal(segment_ids[1:] != segment_ids[:-1], starts[1:] != starts[:-1])


def test_mla_keeps_its_wrapper_and_runs_tpu_flash_attention_inside_it(on_tpu):
    """MLA wraps the flex kernel in its own inner attention; only the kernel has a TPU replacement."""
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.attention import MLAAttention

    from miles.backends.torchtitan_utils.config import TpuFlashInnerAttention, build_model_config

    model = build_model_config(
        _config_args(titan_model_name="glm4_moe_lite", titan_model_flavor="4layer"), parallelism=ParallelismConfig()
    )
    assert len(model.layers) == 4
    mla = [layer.attention.inner_attention for layer in model.layers]
    assert {type(wrapper) for wrapper in mla} == {MLAAttention.Config}
    assert {type(wrapper.inner_attention) for wrapper in mla} == {TpuFlashInnerAttention.Config}


def test_build_model_config_passes_moe_capacity_factor_to_allgather_dispatcher(on_tpu):
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.moe import RoutedExperts

    from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher
    from miles.backends.torchtitan_utils.config import build_model_config

    model = build_model_config(
        _config_args(titan_model_name="glm4_moe_lite", titan_model_flavor="4layer", titan_moe_capacity_factor=2.0),
        parallelism=ParallelismConfig(expert_parallel_degree=2),
    )
    dispatchers = [
        experts.token_dispatcher
        for layer in model.layers
        for _, experts, _, _ in layer.traverse(RoutedExperts.Config, recurse=True)
    ]
    assert dispatchers
    assert {type(d) for d in dispatchers} == {AllGatherTokenDispatcher.Config}
    assert {d.capacity_factor for d in dispatchers} == {2.0}


def test_gated_delta_layers_get_the_tpu_gated_delta_and_attention_layers_tpu_flash(on_tpu):
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import (
        TpuFlashInnerAttention,
        TpuGatedDeltaInnerAttention,
        build_model_config,
    )

    model = build_model_config(
        _config_args(titan_model_name="qwen3_5", titan_model_flavor="debugmodel"), parallelism=ParallelismConfig()
    )
    inner = [type(layer.attention.inner_attention) for layer in model.layers]
    assert set(inner) == {TpuGatedDeltaInnerAttention.Config, TpuFlashInnerAttention.Config}


@pytest.mark.parametrize("tpu", [True, False], ids=["tpu", "gpu"])
def test_gpt_oss_grouped_linears_use_static_bias_only_on_tpu(request, tpu):
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear

    from miles.backends.torchtitan_utils.config import build_model_config
    from miles.backends.torchtitan_utils.models.gpt_oss.gpt_oss_moe import TpuGptOssGroupedLinear

    if tpu:
        request.getfixturevalue("on_tpu")
    model = build_model_config(
        _config_args(titan_model_name="gpt_oss", titan_model_flavor="debugmodel"), parallelism=ParallelismConfig()
    )
    expected = TpuGptOssGroupedLinear if tpu else GptOssGroupedLinear
    with torch.device("meta"):
        for layer in model.layers:
            experts = layer.feed_forward.routed_experts
            for config in (experts.w13, experts.w2):
                linear = config.build()
                assert type(linear) is expected
                assert linear.bias.shape == linear.weight.shape[:-1]


@pytest.mark.parametrize("offsets, rows", [([2, 2, 5], 7), ([0, 0, 0], 4), ([1, 3, 5], 5)])
def test_gpt_oss_static_bias_matches_torchtitan_forward_and_backward(offsets, rows):
    pytest.importorskip("torchtitan")
    from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear

    from miles.backends.torchtitan_utils.models.gpt_oss.gpt_oss_moe import TpuGptOssGroupedLinear

    bias = torch.arange(12.0).reshape(3, 4).requires_grad_()
    ends = torch.tensor(offsets, dtype=torch.int32)
    expected = GptOssGroupedLinear._expand_grouped_bias(bias, ends, rows)
    actual = TpuGptOssGroupedLinear._expand_grouped_bias(bias, ends, rows)
    torch.testing.assert_close(actual, expected)
    grad = torch.arange(actual.numel()).reshape_as(actual).float()
    torch.testing.assert_close(torch.autograd.grad(actual, bias, grad), torch.autograd.grad(expected, bias, grad))


def test_gpt_oss_tpu_sinks_follow_the_local_query_heads(rank_1_of_4_mesh):
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.gpt_oss import build_model_config

    from miles.backends.torchtitan_utils.config import _local_attention_sinks

    attention = build_model_config("debugmodel", parallelism=ParallelismConfig()).layers[0].attention.build()
    heads = attention.sinks.numel()
    assert _local_attention_sinks(None, heads) is None
    assert _local_attention_sinks(attention._apply_sinks, heads) is attention.sinks

    local = torch.arange(heads // 4, dtype=torch.float32)
    attention.sinks = torch.nn.Parameter(DTensor.from_local(local, rank_1_of_4_mesh, [Shard(0)]))
    torch.testing.assert_close(_local_attention_sinks(attention._apply_sinks, heads // 4), local)
    with pytest.raises(AssertionError, match="one sink per local head"):
        _local_attention_sinks(attention._apply_sinks, heads)


def test_tpu_flash_rejects_a_different_transform_with_the_same_name():
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import _local_attention_sinks

    class GptOssAttention:
        def _apply_sinks(self, out, lse):
            return out

    with pytest.raises(NotImplementedError, match="out_transform"):
        _local_attention_sinks(GptOssAttention()._apply_sinks, 4)


def test_gpt_oss_refuses_ulysses_on_tpu(on_tpu):
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config

    with pytest.raises(NotImplementedError, match="sinks are not sharded over CP"):
        build_model_config(
            _config_args(titan_model_name="gpt_oss", titan_model_flavor="debugmodel"),
            parallelism=ParallelismConfig(context_parallel_degree=2),
        )


def test_sliding_window_layers_get_tpu_flash_attention_with_their_window(on_tpu):
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.config.transform.base import convert_config_type

    from miles.backends.torchtitan_utils.config import (
        TpuFlashInnerAttention,
        UlyssesTpuFlashInnerAttention,
        build_model_config,
    )

    # gpt-oss: sliding windows of 128 tokens on the even layers, full attention on the odd ones
    model = build_model_config(
        _config_args(titan_model_name="gpt_oss", titan_model_flavor="debugmodel"), parallelism=ParallelismConfig()
    )
    inner = [layer.attention.inner_attention for layer in model.layers]
    assert {type(config) for config in inner} == {TpuFlashInnerAttention.Config}
    assert [config.window_size for config in inner] == [128 if i % 2 == 0 else None for i in range(len(inner))]
    assert model.first_full_attention is model.layers[1].attention
    assert convert_config_type(inner[0], UlyssesTpuFlashInnerAttention).window_size == 128


@pytest.mark.parametrize("tpu", [True, False], ids=["tpu", "gpu"])
def test_tpu_trains_the_language_model_alone_but_reads_the_multimodal_checkpoint(
    request, tmp_path, single_gpu_dims, tpu
):
    """Built for the trained model alone, the adapter would read text-only HF names from the multimodal checkpoint,
    find none, and leave the language model at its random init."""
    from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter

    from miles.backends.torchtitan_utils.config import build_trainer_config

    if tpu:
        request.getfixturevalue("on_tpu")
    config = build_trainer_config(
        _config_args(titan_model_name="qwen3_5", titan_model_flavor="debugmodel"),
        hf_assets_path=_checkpoint_dir(tmp_path, tie_word_embeddings=False),
        lr_total_steps=1,
        dump_subdir="x",
    )
    assert (config.model.vision_encoder is None) == tpu
    assert Qwen35StateDictAdapter(config.checkpoint_model, None).hf_language_model_prefix == "model.language_model"


def test_the_engine_reads_the_checkpoint_through_an_adapter_for_its_layout(monkeypatch):
    """torchtitan builds the adapter from the trained model's config, which lacks the parts the trainer drops."""
    pytest.importorskip("torchtitan")
    from torchtitan.training_engine import TrainingEngine

    from miles.backends.torchtitan_utils.trainer import _TrainingEngine

    class _Adapter:
        def __init__(self, model_config, hf_assets_path):
            self.model = model_config

    def build_adapter(self, *, hf_assets_path, create_seed_checkpoint=False):
        self.state_dict_adapter = _Adapter(self.model_config, hf_assets_path)

    monkeypatch.setattr(TrainingEngine, "_initialize_model", build_adapter)
    engine = object.__new__(_TrainingEngine)
    engine.model_config, engine._checkpoint_model = "language model", "language model and encoders"
    engine._initialize_model(hf_assets_path="hf")
    assert engine.state_dict_adapter.model == "language model and encoders"


def test_tpu_gated_delta_layers_refuse_tensor_parallelism(on_tpu):
    """The TPU gated delta-net replacement runs unsharded, so TP would compute each layer on a share of its heads."""
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config

    args = _config_args(titan_model_name="qwen3_5", titan_model_flavor="debugmodel")
    with pytest.raises(ValueError, match="tensor-model-parallel-size 2"):
        build_model_config(args, parallelism=ParallelismConfig(tensor_parallel_degree=2))
    build_model_config(args, parallelism=ParallelismConfig())
    # a model with no gated delta-net layers keeps TP
    build_model_config(_config_args(), parallelism=ParallelismConfig(tensor_parallel_degree=2))


def test_tpu_refuses_multimodal_training(monkeypatch, on_tpu):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="multimodal training is not supported"):
        validate_torchtitan_args(_tpu_args(multimodal_keys={"image": "images"}))
    validate_torchtitan_args(_tpu_args())


def test_context_parallelism_swaps_in_the_all_gather_kv_attention(tmp_path, monkeypatch):
    """torchtitan refuses CP on a plain flex attention; the backend converts every layer's inner attention."""
    pytest.importorskip("torchtitan")
    from torchtitan.models.common.attention.cp_attention import AllGatherKVFlexInnerAttention

    from miles.backends.torchtitan_utils import config as titan_config

    monkeypatch.setattr(titan_config.dist, "get_world_size", lambda group=None: 2)
    config = titan_config.build_trainer_config(
        _config_args(context_parallel_size=2),
        hf_assets_path=_checkpoint_dir(tmp_path, tie_word_embeddings=False),
        lr_total_steps=10,
        dump_subdir="x",
    )
    assert config.parallelism.context_parallel_degree == 2
    assert config.parallelism.context_parallel_load_balancer is None
    inner = {type(layer.attention.inner_attention) for layer in config.model.layers}
    assert inner == {AllGatherKVFlexInnerAttention.Config}


def test_tpu_context_parallelism_shards_heads_around_the_flash_attention(on_tpu):
    """Without sparse flex attention, CP runs Ulysses around the TPU kernel, which then sees the whole sequence."""
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import UlyssesTpuFlashInnerAttention, build_model_config

    # qwen3 0.6B: 16 query heads, 8 key/value heads
    model = build_model_config(_config_args(), parallelism=ParallelismConfig(context_parallel_degree=8))
    assert {type(layer.attention.inner_attention) for layer in model.layers} == {UlyssesTpuFlashInnerAttention.Config}
    with pytest.raises(ValueError, match="16 query and 8 key/value heads do not divide by 16"):
        build_model_config(_config_args(), parallelism=ParallelismConfig(context_parallel_degree=16))
    # each rank holds a tensor-parallel share of the heads
    with pytest.raises(ValueError, match="2 TP x 8 CP ranks"):
        build_model_config(
            _config_args(), parallelism=ParallelismConfig(context_parallel_degree=8, tensor_parallel_degree=2)
        )


class _Mesh:
    def __init__(self, size: int):
        self._group = f"pg(size={size})"

    def get_group(self):
        return self._group


class _ParallelDims:
    def __init__(self, meshes: dict[str, int]):
        self._meshes = {name: _Mesh(size) for name, size in meshes.items()}

    def get_optional_mesh(self, name):
        return self._meshes.get(name)

    def get_mesh(self, name):
        return self._meshes[name]


@pytest.fixture
def dist_stub():
    sizes: dict = {}

    def get_world_size(group=None):
        return sizes.get(group, sizes.get("__world__", 1))

    with (
        patch.object(tp.dist, "get_rank", lambda group=None: 0),
        patch.object(tp.dist, "get_world_size", get_world_size),
        patch.object(
            tp.dist,
            "new_group",
            lambda ranks, backend=None: "self_group" if backend is None else f"gloo_sub{tuple(ranks)}",
        ),
        patch.object(tp.dist, "new_subgroups_by_enumeration", lambda ranks_per_subgroup_list: ("self_group", [])),
        patch.object(tp.dist, "get_process_group_ranks", lambda group: list(range(sizes.get(group, 1)))),
        patch.object(
            tp.dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out))
        ),
        patch.object(tp, "get_gloo_group", lambda: "gloo"),
    ):
        yield sizes


def _state(dist_stub, meshes: dict[str, int], world: int | None = None, **kwargs):
    for size in meshes.values():
        dist_stub[f"pg(size={size})"] = size
    world = world if world is not None else meshes.get("loss", 1)
    dist_stub["__world__"] = world
    dist_stub["gloo"] = world
    dist_stub["self_group"] = 1
    dp = meshes.get("dp", 1)
    dist_stub[f"gloo_sub{tuple(range(dp))}"] = dp
    return tp.create_titan_parallel_state(_ParallelDims(meshes), **kwargs)


def test_context_parallelism_stays_inside_the_trainer_and_absent_axes_are_trivial(dist_stub):
    state = _state(dist_stub, {"dp": 4, "loss": 8, "cp": 2})
    assert (state.intra_dp.size, state.intra_dp_cp.size, state.cp.size) == (4, 4, 1)
    assert state.backend_cp_rank == 0
    assert state.is_metrics_rank is True
    for axis in (state.tp, state.pp, state.ep, state.etp, state.indep_dp):
        assert (axis.size, axis.rank) == (1, 0)


@pytest.mark.parametrize("cp_rank", [0, 1], ids=["cp_rank0", "cp_rank1"])
def test_create_titan_parallel_state_records_backend_cp_rank_for_metrics_selection(dist_stub, cp_rank):
    """Non-zero backend CP peers share DP rank 0, so `is_metrics_rank` must exclude them."""
    with patch.object(tp.dist, "get_rank", lambda group=None: cp_rank if group == "pg(size=2)" else 0):
        state = _state(dist_stub, {"dp": 4, "loss": 8, "cp": 2})
    assert state.cp.rank == 0
    assert state.backend_cp_rank == cp_rank
    assert state.is_metrics_rank is (cp_rank == 0)


def test_every_absent_axis_shares_one_collectively_built_singleton_group(dist_stub):
    """tpu_dist needs every rank to create every subgroup in the same order; a per-rank new_group breaks that."""
    with patch.object(tp.dist, "new_group", side_effect=AssertionError("a singleton group from new_group")):
        state = _state(dist_stub, {"dp": 1, "loss": 1})
    absent_axes = (state.cp, state.tp, state.pp, state.ep, state.etp, state.indep_dp)
    assert {axis.group for axis in absent_axes} == {"self_group"}


def test_the_loss_adapter_undoes_the_summed_dp_and_cp_gradients():
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.loss import RLLossAdapter

    adapter = RLLossAdapter(RLLossAdapter.Config())
    adapter.set_gradient_scale(1.0 / 8)
    batch = {"tokens": torch.zeros(1)}
    adapter.arm([batch], lambda pred, b: (pred.sum(), {"seen": b is batch}), is_training=True)
    loss, _ = adapter(torch.full((2,), 4.0), torch.zeros(2, dtype=torch.long))
    assert loss.item() == pytest.approx(1.0)
    assert adapter.collect() == [{"seen": True}]


def test_under_cp_a_layout_that_scores_row_shards_gets_this_ranks_logits_and_the_cp_group():
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.loss import RLLossAdapter

    adapter = RLLossAdapter(RLLossAdapter.Config())
    adapter.set_context_parallel(SimpleNamespace(get_group=lambda: "cp-group"), gather_cp_logits=False)
    seen = {}

    def closure(pred, batch):
        seen.update(shape=tuple(pred.shape), group=batch["logit_row_group"])
        return pred.sum(), {}

    adapter.arm([{"tokens": torch.zeros(1)}], closure, is_training=True)
    adapter(torch.ones(3, 5), torch.zeros(3, dtype=torch.long))
    assert seen == {"shape": (1, 3, 5), "group": "cp-group"}


def test_resume_reads_from_load_and_writes_to_save(tmp_path, single_gpu_dims):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import build_trainer_config

    hf = _checkpoint_dir(tmp_path / "hf", tie_word_embeddings=False)
    load_root = tmp_path / "load"
    for step in (3, 12, 15):
        (load_root / "torchtitan" / "actor" / "checkpoint" / f"step-{step}").mkdir(parents=True)
    for step in (3, 12):  # step 15 is a half-written save without .metadata
        (load_root / "torchtitan" / "actor" / "checkpoint" / f"step-{step}" / ".metadata").touch()
    save_root = tmp_path / "save"

    config = build_trainer_config(
        _config_args(load=str(load_root), save=str(save_root)),
        hf_assets_path=hf,
        lr_total_steps=1,
        dump_subdir="actor",
    )
    assert config.output_dir == str(save_root / "torchtitan" / "actor")
    assert config.checkpointer.initial_load_path == str(load_root / "torchtitan" / "actor" / "checkpoint" / "step-12")
    assert (config.checkpointer.initial_load_model_only, config.checkpointer.initial_load_in_hf) == (False, False)
    assert config.checkpointer.last_save_model_only is False

    fresh = build_trainer_config(
        _config_args(load=str(tmp_path / "empty"), save=str(save_root)),
        hf_assets_path=hf,
        lr_total_steps=1,
        dump_subdir="actor",
    )
    assert fresh.checkpointer.initial_load_path is None
    assert (fresh.checkpointer.initial_load_model_only, fresh.checkpointer.initial_load_in_hf) == (True, True)


def test_routing_replay_hooks_the_router_where_it_picks_experts():
    """routing_replay swaps TokenChoiceTopKRouter._select_experts per router; that only replays the routing if the
    upstream forward still looks the method up on the instance and gathers its scores from the returned ids."""
    import inspect

    moe = pytest.importorskip("torchtitan.models.common.moe")

    forward = inspect.getsource(moe.TokenChoiceTopKRouter.forward)
    assert "self._select_experts," in forward
    assert "scores_TE.gather(dim=-1, index=topk_expert_ids_TK)" in forward
    assert list(inspect.signature(moe.TokenChoiceTopKRouter._select_experts).parameters) == [
        "self",
        "scores_TE",
        "expert_bias_E",
        "router_kwargs",
    ]


_GLM47_FLASH_HF_CONFIG = dict(
    hidden_size=2048,
    num_hidden_layers=47,
    num_attention_heads=20,
    q_lora_rank=768,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    intermediate_size=10240,
    moe_intermediate_size=1536,
    n_routed_experts=64,
    n_shared_experts=1,
    num_experts_per_tok=4,
    first_k_dense_replace=1,
    routed_scaling_factor=1.8,
    norm_topk_prob=True,
    rope_theta=1000000,
    rms_norm_eps=1e-5,
    vocab_size=154880,
)

_GLM47_FLASH_CHECKPOINT_KEYS = [
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.norm.weight",
    "model.layers.{}.input_layernorm.weight",
    "model.layers.{}.post_attention_layernorm.weight",
    "model.layers.{}.self_attn.q_a_proj.weight",
    "model.layers.{}.self_attn.q_a_layernorm.weight",
    "model.layers.{}.self_attn.q_b_proj.weight",
    "model.layers.{}.self_attn.kv_a_proj_with_mqa.weight",
    "model.layers.{}.self_attn.kv_a_layernorm.weight",
    "model.layers.{}.self_attn.kv_b_proj.weight",
    "model.layers.{}.self_attn.o_proj.weight",
    "model.layers.{}.mlp.gate_proj.weight",
    "model.layers.{}.mlp.up_proj.weight",
    "model.layers.{}.mlp.down_proj.weight",
    "model.layers.{}.mlp.gate.weight",
    "model.layers.{}.mlp.gate.e_score_correction_bias",
    "model.layers.{}.mlp.experts.{}.gate_proj.weight",
    "model.layers.{}.mlp.experts.{}.up_proj.weight",
    "model.layers.{}.mlp.experts.{}.down_proj.weight",
    "model.layers.{}.mlp.shared_experts.gate_proj.weight",
    "model.layers.{}.mlp.shared_experts.up_proj.weight",
    "model.layers.{}.mlp.shared_experts.down_proj.weight",
]


def test_unknown_model_names_name_both_package_roots():
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import build_model_config

    with pytest.raises(ValueError, match="miles.backends.torchtitan_utils.models.nope.*torchtitan.models.nope"):
        build_model_config(
            _config_args(titan_model_name="nope", titan_model_flavor="x"), parallelism=ParallelismConfig()
        )


def test_glm4_7_flash_flavor_matches_its_hf_config_and_its_checkpoint_keys():
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common import RMSNorm, Sigmoid
    from torchtitan.models.common.moe import MoE
    from torchtitan.models.deepseek_v3 import DeepSeekV3Model

    from miles.backends.torchtitan_utils.config import build_model_config

    model = build_model_config(
        _config_args(titan_model_name="glm4_moe_lite", titan_model_flavor="30B-A3B"), parallelism=ParallelismConfig()
    )
    hf = _GLM47_FLASH_HF_CONFIG
    assert (model.dim, model.vocab_size, len(model.layers)) == (
        hf["hidden_size"],
        hf["vocab_size"],
        hf["num_hidden_layers"],
    )
    attention = model.layers[0].attention
    assert attention.n_heads == hf["num_attention_heads"]
    assert (
        attention.q_lora_rank,
        attention.kv_lora_rank,
        attention.qk_nope_head_dim,
        attention.qk_rope_head_dim,
        attention.v_head_dim,
    ) == (hf["q_lora_rank"], hf["kv_lora_rank"], hf["qk_nope_head_dim"], hf["qk_rope_head_dim"], hf["v_head_dim"])
    assert attention.rope.theta == hf["rope_theta"] and attention.rope.scaling == "none"
    assert {norm.eps for _, norm, _, _ in model.traverse(RMSNorm.Config, recurse=True)} == {hf["rms_norm_eps"]}
    assert [isinstance(layer.feed_forward, MoE.Config) for layer in model.layers] == [
        i >= hf["first_k_dense_replace"] for i in range(47)
    ]
    assert model.layers[0].feed_forward.w2.in_features == hf["intermediate_size"]
    moe = model.layers[1].feed_forward
    assert moe.num_experts == hf["n_routed_experts"]
    assert moe.routed_experts.w2.in_features == hf["moe_intermediate_size"]
    assert moe.shared_experts.w2.in_features == hf["moe_intermediate_size"] * hf["n_shared_experts"]
    assert (moe.router.top_k, type(moe.router.score_func), moe.router.route_scale, moe.router.route_norm) == (
        hf["num_experts_per_tok"],
        Sigmoid.Config,
        hf["routed_scaling_factor"],
        hf["norm_topk_prob"],
    )
    assert (moe.router.aux_loss, moe.freeze_expert_bias) == (None, True)
    assert model.mtp_layers == []

    adapter = DeepSeekV3Model.state_dict_adapter_cls(model, None)
    assert set(_GLM47_FLASH_CHECKPOINT_KEYS) <= set(adapter.from_hf_map)


@pytest.mark.parametrize("gather_pp", [True, False])
def test_a_pipeline_stage_without_mla_layers_streams_past_the_q_lora_group(gather_pp):
    """A stage that streams only its own layers may hold none of a group's members (an all-KDA GLM-5.3 stage)."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.hf_weight_iterator import TitanHfWeightIterator
    from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import assemble_atomic_update_groups

    iterator = SimpleNamespace(
        placement=SimpleNamespace(gather_pp=gather_pp), model_name="glm5_next", _q_lora_rank=1536
    )
    groups = TitanHfWeightIterator._hf_atomic_update_groups(iterator)
    kda_only_stage = [[("model.language_model.layers.0.self_attn.q_proj.weight", torch.zeros(1))]]

    if gather_pp:
        with pytest.raises(AssertionError, match="matched no params"):
            list(assemble_atomic_update_groups(kda_only_stage, groups))
    else:
        assert list(assemble_atomic_update_groups(kda_only_stage, groups)) == kda_only_stage


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_sleep_and_wake_leave_cpu_offloaded_training_state_on_the_host(monkeypatch, cpu_offload):
    """Under --optimizer-cpu-offload the shards and moments already live on the host; moving them on wake would pull
    every one onto the GPU."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import actor as titan_actor
    from miles.backends.training_utils.torch_native import actor as native_actor

    moved: list[bool] = []
    monkeypatch.setattr(native_actor, "move_train_state", lambda *_args, to_host: moved.append(to_host))
    monkeypatch.setattr(titan_actor.dist, "barrier", lambda **_kwargs: None)
    for module in (titan_actor, native_actor):
        monkeypatch.setattr(module, "clear_memory", lambda: None)
        monkeypatch.setattr(module, "print_memory", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(module, "get_gloo_group", lambda: None)
    actor = titan_actor.TorchtitanTrainRayActor.__new__(titan_actor.TorchtitanTrainRayActor)
    actor.args = SimpleNamespace(offload_train=True, backend=SimpleNamespace(optimizer_cpu_offload=cpu_offload))
    actor.model_parts, actor.optimizers = [], []

    actor.sleep()
    actor.wake_up()

    assert moved == ([] if cpu_offload else [True, False])


class _SplittingExpertAdapter:
    """Converts grouped experts as DeepSeek-V3's adapter does: w13 is split into w1_EFD and w3_EFD before it records
    each one's local expert range."""

    from_hf_map = {"model.layers.{}.mlp.experts.{}.w1_EFD": "layers.{}.moe.routed_experts.w13.weight"}

    def __init__(self, start: int, end: int) -> None:
        self.local_experts_indices: dict[str, tuple[int, int]] = {}
        self._span = (start, end)

    def to_hf(self, state):
        (key, value), *_ = state.items()
        template = re.sub(r"(\d+)", "{}", key, count=1)
        hf = {}
        for name in ("w1_EFD", "w3_EFD"):
            self.local_experts_indices[template.replace("w13.weight", name)] = self._span
            hf[f"model.layers.1.mlp.experts.{self._span[0]}.{name}"] = value[0]
        return hf


def test_local_experts_find_their_range_under_the_names_the_adapter_converted_to(monkeypatch):
    """GLM-4.7-Flash's ICI export died on a KeyError: its adapter records w13's range as w1_EFD's and w3_EFD's."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import hf_weight_iterator

    monkeypatch.setattr(hf_weight_iterator.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(hf_weight_iterator.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(
        hf_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )
    key = "layers.1.feed_forward.routed_experts.w13.weight"
    state = {key: torch.zeros(16, 2, 3)}

    exported = dict(
        hf_weight_iterator._local_experts(_SplittingExpertAdapter(4, 8), state, [key], engine_size=4, engine_dtypes={})
    )
    assert set(exported) == {"model.layers.1.mlp.experts.4.w1_EFD", "model.layers.1.mlp.experts.4.w3_EFD"}

    with pytest.raises(AssertionError, match="not the engine's even split"):
        list(
            hf_weight_iterator._local_experts(
                _SplittingExpertAdapter(0, 4), state, [key], engine_size=4, engine_dtypes={}
            )
        )


def test_grouped_experts_go_out_per_expert_under_their_global_ids():
    """Qwen3.5-MoE's adapter keeps HF's grouped experts.gate_up_proj [E, 2F, D]; rank 1 of 4 holds experts 2-3 of 8."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import hf_weight_iterator

    prefix = "model.language_model.layers.5.mlp.experts"
    gate_up = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)  # 2 local experts, F=2, D=3
    exported = dict(hf_weight_iterator._per_expert(f"{prefix}.gate_up_proj", gate_up, first_expert=2))
    assert list(exported) == [
        f"{prefix}.2.gate_proj.weight",
        f"{prefix}.2.up_proj.weight",
        f"{prefix}.3.gate_proj.weight",
        f"{prefix}.3.up_proj.weight",
    ]
    assert torch.equal(exported[f"{prefix}.3.gate_proj.weight"], gate_up[1, :2])
    assert torch.equal(exported[f"{prefix}.3.up_proj.weight"], gate_up[1, 2:])

    down = torch.zeros(2, 3, 2)
    assert list(dict(hf_weight_iterator._per_expert(f"{prefix}.down_proj", down, first_expert=2))) == [
        f"{prefix}.2.down_proj.weight",
        f"{prefix}.3.down_proj.weight",
    ]


class _GroupedExpertAdapter:
    """Converts w13 [E, 2, F, D] to HF's grouped gate_up_proj as Qwen3.5's adapter does ([E, 2F, D]), or as gpt-oss's
    does ([E, D, 2F], gate and up interleaved); the rank's slice stays a DTensor."""

    def __init__(self, *, gpt_oss: bool = False) -> None:
        self._gpt_oss = gpt_oss
        self.calls = 0

    def to_hf(self, state):
        self.calls += 1
        hf = {}
        for key, weight in state.items():
            layer = re.search(r"\d+", key).group(0)
            prefix = f"model.language_model.layers.{layer}.mlp.experts"
            if key.endswith("w2.weight"):  # [E, D, F], already HF's down_proj layout
                hf[f"{prefix}.down_proj"] = weight
            elif self._gpt_oss:
                hf[f"{prefix}.gate_up_proj"] = weight.transpose(1, 2).flatten(1, 2).transpose(1, 2)
            else:
                hf[f"{prefix}.gate_up_proj"] = weight.flatten(1, 2)
        return hf


@pytest.fixture
def rank_1_of_4_mesh():
    dist.init_process_group("fake", rank=1, world_size=4, store=FakeStore())
    try:
        yield init_device_mesh("cpu", (4,))
    finally:
        dist.destroy_process_group()


def test_gpt_oss_exports_fused_local_expert_weights_and_biases(monkeypatch, rank_1_of_4_mesh):
    """The paired engine rank needs both projections and their biases in GPT-OSS checkpoint order."""
    pytest.importorskip("torchtitan")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.gpt_oss import build_model_config
    from torchtitan.models.gpt_oss.state_dict_adapter import GptOssStateDictAdapter

    monkeypatch.setattr(
        titan_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )
    adapter = GptOssStateDictAdapter(build_model_config("20b", parallelism=ParallelismConfig()), None)
    prefix = "layers.1.feed_forward.routed_experts"
    gate_up = torch.arange(24.0).reshape(2, 2, 2, 3)
    down = torch.arange(12.0).reshape(2, 3, 2)
    local = {
        f"{prefix}.w13.weight": gate_up,
        f"{prefix}.w13.bias": gate_up[..., 0].contiguous(),
        f"{prefix}.w2.weight": down,
        f"{prefix}.w2.bias": down[..., 0].contiguous(),
    }
    state = {key: DTensor.from_local(tensor, rank_1_of_4_mesh, [Shard(0)]) for key, tensor in local.items()}
    hf = "model.layers.1.mlp.experts"
    expected = {
        f"{hf}.gate_up_proj": gate_up.permute(0, 3, 2, 1).flatten(2),
        f"{hf}.gate_up_proj_bias": gate_up[..., 0].transpose(1, 2).flatten(1),
        f"{hf}.down_proj": down.transpose(1, 2),
        f"{hf}.down_proj_bias": down[..., 0],
    }
    dtypes = {key: torch.bfloat16 for key in expected}
    exported = dict(
        titan_weight_iterator._local_experts(adapter, state, list(state), engine_size=4, engine_dtypes=dtypes)
    )
    torch.testing.assert_close(exported, {key: tensor.bfloat16() for key, tensor in expected.items()})


def test_grouped_experts_go_out_only_under_an_even_split_in_torchtitans_layout(monkeypatch, rank_1_of_4_mesh):
    """The engine skips experts it does not own, so any other split of a grouped tensor would leave some stale; a
    transposed grouped layout would send the wrong rows as each expert's gate_proj and up_proj."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import hf_weight_iterator

    monkeypatch.setattr(
        hf_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )
    key = "layers.1.feed_forward.routed_experts.w13.weight"
    local = torch.zeros(2, 2, 2, 3)  # 2 local experts of w13 [2, F=2, D=3]

    def export(placement, num_experts, *, gpt_oss=False, mesh=rank_1_of_4_mesh, num_local=2):
        shape = (num_experts, 2, 2, 3)
        placements = placement if isinstance(placement, list) else [placement] * mesh.ndim
        w13 = DTensor.from_local(
            local[:1].expand(num_local, -1, -1, -1).contiguous(),
            mesh,
            placements,
            shape=shape,
            stride=torch.empty(shape).stride(),
            run_check=False,
        )
        return list(
            hf_weight_iterator._local_experts(
                _GroupedExpertAdapter(gpt_oss=gpt_oss), {key: w13}, [key], engine_size=4, engine_dtypes={}
            )
        )

    prefix = "model.language_model.layers.1.mlp.experts"
    assert [name for name, _ in export(Shard(0), num_experts=8)] == [
        f"{prefix}.2.gate_proj.weight",
        f"{prefix}.2.up_proj.weight",
        f"{prefix}.3.gate_proj.weight",
        f"{prefix}.3.up_proj.weight",
    ]
    # trainer EP over every rank: experts sharded over (edp_shard = 1, ep = 4)
    edp_ep_mesh = init_device_mesh("cpu", (1, 4), mesh_dim_names=("edp_shard", "ep"))
    assert [name for name, _ in export(Shard(0), num_experts=8, mesh=edp_ep_mesh)][0] == f"{prefix}.2.gate_proj.weight"
    # trainer EP 2 over 4 ranks: rank 1 holds experts [4, 8) replicated over edp_shard, not the engine's [2, 4)
    ep2_mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_shard", "ep"))
    with pytest.raises(AssertionError, match="not whole experts of an even split"):
        export([Replicate(), Shard(0)], num_experts=8, mesh=ep2_mesh, num_local=4)
    with pytest.raises(AssertionError, match="not whole experts of an even split"):
        export(Replicate(), num_experts=2)
    with pytest.raises(AssertionError, match="not whole experts of an even split"):
        export(Shard(0), num_experts=6)
    with pytest.raises(AssertionError, match="projections stacked as rows"):
        export(Shard(0), num_experts=8, gpt_oss=True)


def _hsdp_w13(mesh, placements, *, num_experts=32, num_local=4):
    """w13 [E, 2, F=2, D=3] as torchtitan's FSDP leaves it: this rank's ``num_local`` experts over ``mesh``."""
    local = torch.arange(num_local * 2 * 2 * 3, dtype=torch.float32).reshape(num_local, 2, 2, 3)
    shape = (num_experts, 2, 2, 3)
    return DTensor.from_local(
        local, mesh, placements, shape=shape, stride=torch.empty(shape).stride(), run_check=False
    )


@pytest.fixture
def fake_world(monkeypatch):
    from miles.backends.torchtitan_utils import hf_weight_iterator

    monkeypatch.setattr(
        hf_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )

    def init(rank, world):
        dist.init_process_group("fake", rank=rank, world_size=world, store=FakeStore())

    yield init
    if dist.is_initialized():
        dist.destroy_process_group()


def test_hsdp_experts_go_to_the_engine_rank_of_their_shard(fake_world):
    """HSDP 2 x 8 behind engines of 8: rank 9 is shard 1 of replica 1 and feeds EP rank 1 of engine 1, whose experts
    [4, 8) of 32 are exactly the shard's. A split over the 16-rank world would have refused it."""
    from miles.backends.torchtitan_utils import hf_weight_iterator

    fake_world(9, 16)
    key = "layers.1.feed_forward.routed_experts.w13.weight"
    prefix = "model.language_model.layers.1.mlp.experts"
    for mesh_shape, names, placements in [
        ((2, 8), ("dp_replicate", "dp_shard"), [Replicate(), Shard(0)]),
        # torchtitan may hand FSDP a (dp_replicate, dp_shard, cp, tp) mesh; cp = tp = 1 change nothing
        ((2, 8, 1, 1), ("dp_replicate", "dp_shard", "cp", "tp"), [Replicate(), Shard(0), Replicate(), Replicate()]),
        # trainer EP 8 = 16 ranks / --dp-replicate-size 2: torchtitan's sparse mesh keeps ep innermost, efsdp = 1
        ((2, 1, 8), ("dp_replicate", "efsdp", "ep"), [Replicate(), Shard(0), Shard(0)]),
    ]:
        mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=names)
        w13 = _hsdp_w13(mesh, placements)
        exported = dict(
            hf_weight_iterator._local_experts(
                _GroupedExpertAdapter(), {key: w13}, [key], engine_size=8, engine_dtypes={}
            )
        )
        assert list(exported) == [
            f"{prefix}.{expert}.{projection}.weight"
            for expert in range(4, 8)
            for projection in ("gate_proj", "up_proj")
        ]
        assert torch.equal(exported[f"{prefix}.7.up_proj.weight"], w13.to_local()[3, 1])


@pytest.mark.parametrize(
    ("rank", "world", "mesh_shape", "mesh_names", "submesh", "placements", "num_local", "engine_size"),
    [
        # HSDP 2 x 8 sharded along dp_replicate instead of dp_shard
        (9, 16, (2, 8), ("dp_replicate", "dp_shard"), None, [Shard(0), Replicate()], 16, 8),
        # plain FSDP over 16 ranks behind engines of 8
        (9, 16, (16,), ("dp_shard",), None, [Shard(0)], 2, 8),
        # HSDP 2 x 8 behind engines of 4
        (9, 16, (2, 8), ("dp_replicate", "dp_shard"), None, [Replicate(), Shard(0)], 4, 4),
        # PP 2 x FSDP 4: rank 5 holds stage 1's experts split over its stage's 4 ranks
        (5, 8, (2, 4), ("pp", "dp_shard"), "dp_shard", [Shard(0)], 8, 8),
    ],
)
def test_an_expert_split_other_than_one_engine_is_refused(
    fake_world, rank, world, mesh_shape, mesh_names, submesh, placements, num_local, engine_size
):
    """The engine rank drops every expert outside its EP shard, so a split that is not exactly one engine's would keep
    experts stale every step without an error."""
    from miles.backends.torchtitan_utils import hf_weight_iterator

    fake_world(rank, world)
    key = "layers.1.feed_forward.routed_experts.w13.weight"
    mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=mesh_names)
    w13 = _hsdp_w13(mesh[submesh] if submesh else mesh, placements, num_local=num_local)
    with pytest.raises(AssertionError, match="not whole experts of an even split"):
        list(
            hf_weight_iterator._local_experts(
                _GroupedExpertAdapter(), {key: w13}, [key], engine_size=engine_size, engine_dtypes={}
            )
        )


def test_split_experts_under_hsdp_find_the_shard_groups_range(fake_world):
    """An adapter that splits experts itself (GLM-4.7-Flash) is held to the engine rank's range too."""
    from miles.backends.torchtitan_utils import hf_weight_iterator

    fake_world(9, 16)
    key = "layers.1.feed_forward.routed_experts.w13.weight"
    state = {key: torch.zeros(16, 2, 3)}
    exported = dict(
        hf_weight_iterator._local_experts(_SplittingExpertAdapter(2, 4), state, [key], engine_size=8, engine_dtypes={})
    )
    assert set(exported) == {"model.layers.1.mlp.experts.2.w1_EFD", "model.layers.1.mlp.experts.2.w3_EFD"}
    # the world's split (rank 9 of 16) is not engine EP rank 1 of 8
    with pytest.raises(AssertionError, match="not the engine's even split"):
        list(
            hf_weight_iterator._local_experts(
                _SplittingExpertAdapter(9, 10), state, [key], engine_size=8, engine_dtypes={}
            )
        )


def test_grouped_experts_convert_once_per_layout_and_cast_once_to_the_engine_dtype(monkeypatch, rank_1_of_4_mesh):
    """The adapter's cost is per call, so the rank's expert layers convert in one call per torchtitan layout (w13, w2);
    each layer's local experts cast to the checkpoint's dtype once, and every per-expert tensor goes out in it."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import hf_weight_iterator

    monkeypatch.setattr(
        hf_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )
    layers = (1, 2)
    w13 = [f"layers.{layer}.moe.routed_experts.w13.weight" for layer in layers]
    w2 = [f"layers.{layer}.moe.routed_experts.w2.weight" for layer in layers]
    state = {key: _hsdp_w13(rank_1_of_4_mesh, [Shard(0)], num_experts=8, num_local=2) for key in w13}
    down_local = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)  # w2 [E, D=3, F=2]
    for key in w2:
        state[key] = DTensor.from_local(
            down_local, rank_1_of_4_mesh, [Shard(0)], shape=(8, 3, 2), stride=(6, 2, 1), run_check=False
        )
    engine_dtypes = {
        f"model.language_model.layers.{layer}.mlp.experts.{proj}": torch.bfloat16
        for layer in layers
        for proj in ("gate_up_proj", "down_proj")
    }
    adapter = _GroupedExpertAdapter()

    exported = dict(
        hf_weight_iterator._local_experts(adapter, state, list(state), engine_size=4, engine_dtypes=engine_dtypes)
    )

    assert adapter.calls == 2
    assert len(exported) == len(layers) * 2 * 3  # layers x this rank's experts x (gate_proj, up_proj, down_proj)
    assert {tensor.dtype for tensor in exported.values()} == {torch.bfloat16}
    prefix = "model.language_model.layers.2.mlp.experts.3"
    w13_local = state["layers.2.moe.routed_experts.w13.weight"].to_local()
    assert torch.equal(exported[f"{prefix}.up_proj.weight"], w13_local[1, 1].to(torch.bfloat16))
    assert torch.equal(exported[f"{prefix}.down_proj.weight"], down_local[1].to(torch.bfloat16))


def test_an_adapter_that_drops_grouped_experts_is_refused(monkeypatch, rank_1_of_4_mesh):
    """The engine keeps experts nobody sends, so an adapter that converts them to nothing must not pass silently."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import hf_weight_iterator

    monkeypatch.setattr(
        hf_weight_iterator, "current_platform", SimpleNamespace(current_device=lambda: torch.device("cpu"))
    )
    key = "layers.1.moe.routed_experts.w13.weight"
    state = {key: _hsdp_w13(rank_1_of_4_mesh, [Shard(0)], num_experts=8, num_local=2)}
    with pytest.raises(AssertionError, match="not grouped experts"):
        list(
            hf_weight_iterator._local_experts(
                SimpleNamespace(to_hf=lambda state: {}), state, [key], engine_size=4, engine_dtypes={}
            )
        )


def test_fsdp_gather_once_is_refused_under_pipeline_parallelism(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="gather-once"):
        validate_torchtitan_args(_args(titan_fsdp_gather_once=True, pipeline_model_parallel_size=2))
    validate_torchtitan_args(_args(titan_fsdp_gather_once=True))


@pytest.mark.parametrize("gather_once", [False, True])
def test_gather_once_reduces_gradients_on_the_last_microbatch_only(monkeypatch, gather_once):
    """One reduce-scatter per step: earlier microbatches keep params gathered and gradients local."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils import trainer as titan_trainer
    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    calls = []

    class Root(torch.nn.Module):
        def set_is_last_backward(self, value):
            calls.append(("is_last_backward", value))

        def set_reshard_after_backward(self, value):
            calls.append(("reshard_after_backward", value))

        def set_requires_gradient_sync(self, value):
            calls.append(("requires_gradient_sync", value))

        def reshard(self):
            calls.append(("reshard", None))

    monkeypatch.setattr(titan_trainer, "FSDPModule", Root)
    trainer = SimpleNamespace(
        model_parts=[Root()],
        config=SimpleNamespace(
            parallelism=SimpleNamespace(
                fsdp_defer_gradient_reduction=gather_once,
                fsdp_reshard_after_forward="never" if gather_once else "default",
            )
        ),
    )
    for is_last in (False, False, True):
        TitanTrainer._defer_gradient_reduction(trainer, is_last_microbatch=is_last)
    TitanTrainer._reshard_kept_params(trainer)
    if not gather_once:
        assert calls == []
        return
    per_microbatch = [
        [("is_last_backward", last), ("reshard_after_backward", last), ("requires_gradient_sync", last)]
        for last in (False, False, True)
    ]
    assert calls == [call for group in per_microbatch for call in group] + [("reshard", None)]


def test_the_fsdp_reduce_dtype_reaches_torchtitans_training_config(monkeypatch, tmp_path, single_gpu_dims):
    from miles.backends.torchtitan_utils.config import build_trainer_config

    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="fsdp-reduce-dtype"):
        validate_torchtitan_args(_args(titan_fsdp_reduce_dtype="float16"))
    with pytest.raises(ValueError, match="accumulate microbatch gradients"):
        validate_torchtitan_args(_args(titan_fsdp_reduce_dtype="bfloat16", titan_fsdp_gather_once=True))
    validate_torchtitan_args(_args(titan_fsdp_reduce_dtype="bfloat16"))
    config = build_trainer_config(
        _config_args(titan_fsdp_reduce_dtype="bfloat16"),
        hf_assets_path=_checkpoint_dir(tmp_path, tie_word_embeddings=False),
        lr_total_steps=1,
        dump_subdir="x",
    )
    assert config.training.mixed_precision_reduce == "bfloat16"


def test_titan_fp8_recipe_validates_choices_and_platform(monkeypatch, request):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="expected one of"):
        validate_torchtitan_args(_args(titan_fp8_recipe="blockwise"))
    with pytest.raises(ValueError, match="--titan-fp8-filter-fqns requires --titan-fp8-recipe"):
        validate_torchtitan_args(_args(titan_fp8_filter_fqns=["attention.wo"]))
    with pytest.raises(ValueError, match="not supported on cuda"):
        validate_torchtitan_args(_args(titan_fp8_recipe="rowwise"))

    request.getfixturevalue("on_tpu")
    validate_torchtitan_args(_tpu_args(titan_fp8_recipe="rowwise"))
    validate_torchtitan_args(_tpu_args(titan_fp8_recipe="rowwise_with_gw_hp", titan_fp8_filter_fqns=["attention.wo"]))
    with pytest.raises(ValueError, match="multiple of 16"):
        validate_torchtitan_args(
            _tpu_args(seq_length=1024, max_seq_len=1024, context_parallel_size=128, titan_fp8_recipe="rowwise")
        )


def test_torchtitan_parser_exposes_params_on_device():
    parser = arguments.build_torchtitan_parser()
    assert parser.parse_args(["--titan-params-on-device"]).titan_params_on_device is True
    assert parser.parse_args([]).titan_params_on_device is False


def test_titan_params_on_device_is_tpu_only_and_needs_the_host_optimizer_alone(monkeypatch, request):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    on = dict(
        titan_params_on_device=True, optimizer_cpu_offload=True, offload_train=False, kl_coef=0.0, use_kl_loss=False
    )
    with pytest.raises(ValueError, match="validated on TPU only; on cuda"):
        validate_torchtitan_args(_args(**on))

    request.getfixturevalue("on_tpu")
    validate_torchtitan_args(_tpu_args(**on))
    with pytest.raises(ValueError, match="needs --optimizer-cpu-offload"):
        validate_torchtitan_args(_tpu_args(**{**on, "optimizer_cpu_offload": False}))
    with pytest.raises(ValueError, match="--stream-optimizer-state-to-disk is unsupported"):
        validate_torchtitan_args(_tpu_args(**{**on, "stream_optimizer_state_to_disk": True}))
    with pytest.raises(ValueError, match="--offload-train is not implemented"):
        validate_torchtitan_args(_tpu_args(**{**on, "offload_train": True}))
    for kl in ({"kl_coef": 0.1}, {"use_kl_loss": True}):
        with pytest.raises(ValueError, match="no HBM for the reference model"):
            validate_torchtitan_args(_tpu_args(**{**on, **kl}))


def _make_tower_iterator(hf_checkpoint, *, gather_pp: bool):
    iterator = titan_weight_iterator.TitanHfWeightIterator.__new__(titan_weight_iterator.TitanHfWeightIterator)
    iterator.args = Namespace(hf_checkpoint=str(hf_checkpoint), update_weight_transfer_mode="disk_delta")
    iterator.model = object()
    iterator.placement = WeightUpdatePlacement(gather_pp=gather_pp)
    iterator._engine_dtypes = {}
    iterator._owned_towers = None
    return iterator


def test_titan_iterator_skips_locally_owned_checkpoint_towers(tmp_path):
    safetensors.torch.save_file(
        {"model.visual.merger.bias": torch.full((1,), 3.0), "audio.encoder.weight": torch.full((2,), 4.0)},
        tmp_path / "model.safetensors",
    )
    iterator = _make_tower_iterator(tmp_path, gather_pp=True)
    trained_visual = torch.full((1,), 9.0)

    with (
        patch.object(
            titan_weight_iterator, "hf_weights", return_value=iter([("model.visual.merger.bias", trained_visual)])
        ),
        patch.object(checkpoint_towers.current_platform, "current_device", return_value=torch.device("cpu")),
    ):
        emitted = [pair for unit in iterator._iter_hf_param_units(None, materialize=True) for pair in unit]

    assert [name for name, _ in emitted] == ["model.visual.merger.bias", "audio.encoder.weight"]
    assert torch.equal(dict(emitted)["model.visual.merger.bias"], trained_visual)


def test_titan_iterator_skips_checkpoint_towers_owned_by_other_pp_rank(tmp_path):
    safetensors.torch.save_file(
        {"model.visual.merger.bias": torch.full((1,), 3.0), "audio.encoder.weight": torch.full((2,), 4.0)},
        tmp_path / "model.safetensors",
    )
    iterator = _make_tower_iterator(tmp_path, gather_pp=False)

    with (
        patch.object(titan_weight_iterator, "hf_weights", side_effect=lambda *args, **kwargs: iter([])),
        patch.object(checkpoint_towers.current_platform, "current_device", return_value=torch.device("cpu")),
        patch.object(titan_weight_iterator.dist, "is_initialized", return_value=True),
        patch.object(titan_weight_iterator.dist, "get_world_size", return_value=2),
        patch.object(
            titan_weight_iterator.dist,
            "all_gather_object",
            side_effect=lambda out, local: out.__setitem__(slice(None), [local, {"model.visual.merger.bias"}]),
        ) as mock_all_gather,
    ):
        emitted_first = [pair for unit in iterator._iter_hf_param_units(None, materialize=True) for pair in unit]
        emitted_second = [pair for unit in iterator._iter_hf_param_units(None, materialize=True) for pair in unit]

    assert [name for name, _ in emitted_first] == ["audio.encoder.weight"]
    assert [name for name, _ in emitted_second] == ["audio.encoder.weight"]
    assert mock_all_gather.call_count == 1


def test_build_trainer_config_calls_protocol_validate_model_config(tmp_path, single_gpu_dims):
    """Startup delegates model compatibility validation to the active weight-transfer protocol."""
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import build_trainer_config
    from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
    from miles.utils.args.custom_function import CustomFunctionConfig
    from miles.utils.args.schema import A, Arg, BaseConfig
    from miles.utils.function_registry import function_registry

    seen = []

    class _Cfg(BaseConfig):
        custom_limit: A[int, Arg()] = 10

    class _CheckingProtocol(WeightTransferProtocol):
        config_class = _Cfg

        @classmethod
        def validate_model_config(cls, args, model_config):
            seen.append((type(model_config).__name__, args.custom_limit))
            if args.backend.titan_model_name == "glm4_moe_lite":
                raise ValueError("protocol rejected model")

        def connect(self, *args, **kwargs):
            raise NotImplementedError

        def send_bucket(self, bucket):
            raise NotImplementedError

    hf = _checkpoint_dir(tmp_path, tie_word_embeddings=False)
    plugin = CustomFunctionConfig(path="test_plugins.CheckingProtocol", config=_Cfg(custom_limit=7))
    with function_registry.temporary("test_plugins.CheckingProtocol", _CheckingProtocol):
        build_trainer_config(
            _config_args(
                update_weight_transfer_mode="custom",
                custom_weight_transfer_protocol_path=plugin,
                titan_model_name="qwen3",
                titan_model_flavor="0.6B",
            ),
            hf_assets_path=hf,
            lr_total_steps=1,
            dump_subdir="actor",
        )
        assert len(seen) == 1 and seen[0][1] == 7
        with pytest.raises(ValueError, match="protocol rejected model"):
            build_trainer_config(
                _config_args(
                    update_weight_transfer_mode="custom",
                    custom_weight_transfer_protocol_path=plugin,
                    titan_model_name="glm4_moe_lite",
                    titan_model_flavor="4layer",
                ),
                hf_assets_path=hf,
                lr_total_steps=1,
                dump_subdir="actor",
            )


def test_titan_iterator_checkpoint_tower_names_and_skip(tmp_path):
    safetensors.torch.save_file(
        {"model.visual.merger.bias": torch.full((1,), 3.0), "audio.encoder.weight": torch.full((2,), 4.0)},
        tmp_path / "model.safetensors",
    )
    iterator = _make_tower_iterator(tmp_path, gather_pp=True)
    with pytest.raises(AssertionError, match="requires at least one base-weight iteration"):
        _ = iterator.checkpoint_tower_names

    trained_visual = torch.full((1,), 9.0)
    with (
        patch.object(
            titan_weight_iterator, "hf_weights", return_value=iter([("model.visual.merger.bias", trained_visual)])
        ),
        patch.object(checkpoint_towers.current_platform, "current_device", return_value=torch.device("cpu")),
    ):
        skipped = [
            pair
            for unit in iterator._iter_hf_param_units(None, materialize=True, include_checkpoint_towers=False)
            for pair in unit
        ]
    assert [name for name, _ in skipped] == ["model.visual.merger.bias"]
    assert iterator.checkpoint_tower_names == frozenset({"audio.encoder.weight"})


def test_titan_iterator_gather_fsdp_false_yields_dtensors_and_checkpoint_towers(tmp_path, rank_1_of_4_mesh):
    """With gather_fsdp=False, TitanHfWeightIterator streams local DTensors and checkpoint towers on one path."""
    safetensors.torch.save_file(
        {
            "model.layers.0.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.gate_up_proj": torch.zeros(8, 4, 3, dtype=torch.bfloat16),
            "visual.blocks.0.norm.weight": torch.full((2,), 3.0, dtype=torch.bfloat16),
        },
        tmp_path / "model.safetensors",
    )

    dense_dt = DTensor.from_local(
        torch.ones(2, 16, dtype=torch.float32),
        rank_1_of_4_mesh,
        [Shard(0)],
        shape=(8, 16),
        stride=(16, 1),
        run_check=False,
    )
    expert_dt = DTensor.from_local(
        torch.ones(2, 2, 2, 3, dtype=torch.float32),
        rank_1_of_4_mesh,
        [Shard(0)],
        shape=(8, 2, 2, 3),
        stride=(12, 6, 3, 1),
        run_check=False,
    )

    class _FakePart(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1))

        def state_dict(self, *args, **kwargs):
            return {
                "layers.0.weight": dense_dt,
                "layers.0.feed_forward.routed_experts.w13.weight": expert_dt,
            }

    class _FakeAdapter:
        def to_hf(self, state):
            out = {}
            for k, v in state.items():
                if k == "layers.0.weight":
                    out["model.layers.0.weight"] = v
                elif k.endswith(".routed_experts.w13.weight"):
                    out["model.layers.0.mlp.experts.gate_up_proj"] = v.flatten(1, 2)
            return out

    fake_trainer = SimpleNamespace(
        config=SimpleNamespace(training=SimpleNamespace(enable_cpu_offload=False)),
        model_parts=[_FakePart()],
        parallelism=SimpleNamespace(get_optional_mesh=lambda axis: None),
        engine=SimpleNamespace(state_dict_adapter=_FakeAdapter()),
    )

    iterator = titan_weight_iterator.TitanHfWeightIterator.__new__(titan_weight_iterator.TitanHfWeightIterator)
    iterator.args = Namespace(
        hf_checkpoint=str(tmp_path),
        update_weight_transfer_mode="disk-delta",
        update_weight_buffer_size=1 << 30,
    )
    iterator.model = fake_trainer
    iterator.placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
    iterator.model_name = "qwen3_5"
    iterator._q_lora_rank = None
    iterator._engine_dtypes = titan_weight_iterator._checkpoint_dtypes(str(tmp_path))
    iterator._owned_towers = None

    with (
        patch.object(titan_weight_iterator.current_platform, "current_device", return_value=torch.device("cpu")),
        patch.object(checkpoint_towers.current_platform, "current_device", return_value=torch.device("cpu")),
        patch.object(titan_weight_iterator, "gather_full_param", side_effect=AssertionError("must not gather")),
        patch.object(
            titan_weight_iterator.dist,
            "all_gather_object",
            side_effect=lambda out, local: out.__setitem__(slice(None), [local] * len(out)),
        ),
    ):
        buckets = list(iterator.iter_hf_weights(None))

        emitted = dict(pair for bucket in buckets for pair in bucket)
        assert set(emitted) == {
            "model.layers.0.weight",
            "model.layers.0.mlp.experts.gate_up_proj",
            "visual.blocks.0.norm.weight",
        }
        assert isinstance(emitted["model.layers.0.weight"], DTensor)
        assert emitted["model.layers.0.weight"].dtype == torch.bfloat16
        assert emitted["model.layers.0.weight"].placements == (Shard(0),)
        assert isinstance(emitted["model.layers.0.mlp.experts.gate_up_proj"], DTensor)
        assert emitted["model.layers.0.mlp.experts.gate_up_proj"].dtype == torch.bfloat16
        assert tuple(emitted["model.layers.0.mlp.experts.gate_up_proj"].shape) == (8, 4, 3)
        assert not isinstance(emitted["visual.blocks.0.norm.weight"], DTensor)

        # PP mesh is refused when gather_fsdp=False.
        fake_trainer.parallelism = SimpleNamespace(get_optional_mesh=lambda axis: object() if axis == "pp" else None)
        with pytest.raises(NotImplementedError, match="does not support PP"):
            list(iterator.iter_hf_weights(None))


def test_titan_iterator_gather_fsdp_false_gathers_split_experts(tmp_path, rank_1_of_4_mesh):
    """Per-expert HF adapters must gather grouped experts under gather_fsdp=False so ranks emit identical keys."""
    safetensors.torch.save_file(
        {
            "model.layers.0.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
            **{
                f"model.layers.0.mlp.experts.{e}.down_proj.weight": torch.zeros(2, 3, dtype=torch.bfloat16)
                for e in range(4)
            },
        },
        tmp_path / "model.safetensors",
    )

    dense_dt = DTensor.from_local(
        torch.ones(2, 4, dtype=torch.float32),
        rank_1_of_4_mesh,
        [Shard(0)],
        shape=(8, 4),
        stride=(4, 1),
        run_check=False,
    )
    expert_dt = DTensor.from_local(
        torch.ones(1, 2, 3, dtype=torch.float32),
        rank_1_of_4_mesh,
        [Shard(0)],
        shape=(4, 2, 3),
        stride=(6, 3, 1),
        run_check=False,
    )
    gathered_full = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    gathered_calls = []

    class _FakePart(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1))

        def state_dict(self, *args, **kwargs):
            return {
                "layers.0.weight": dense_dt,
                "layers.0.feed_forward.routed_experts.w2.weight": expert_dt,
            }

    class _SplitAdapter:
        from_hf_map = {
            "model.layers.{}.mlp.experts.{}.down_proj.weight": "layers.{}.feed_forward.routed_experts.w2.weight",
        }

        def to_hf(self, state):
            out = {}
            for k, v in state.items():
                if k == "layers.0.weight":
                    out["model.layers.0.weight"] = v
                elif k.endswith(".routed_experts.w2.weight"):
                    for e in range(v.shape[0]):
                        out[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = v[e]
            return out

    def _fake_gather(param):
        gathered_calls.append(param)
        return gathered_full

    fake_trainer = SimpleNamespace(
        config=SimpleNamespace(training=SimpleNamespace(enable_cpu_offload=False)),
        model_parts=[_FakePart()],
        parallelism=SimpleNamespace(get_optional_mesh=lambda axis: None),
        engine=SimpleNamespace(state_dict_adapter=_SplitAdapter()),
    )

    iterator = titan_weight_iterator.TitanHfWeightIterator.__new__(titan_weight_iterator.TitanHfWeightIterator)
    iterator.args = Namespace(
        hf_checkpoint=str(tmp_path),
        update_weight_transfer_mode="disk-delta",
        update_weight_buffer_size=1 << 30,
    )
    iterator.model = fake_trainer
    iterator.placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
    iterator.model_name = "qwen3"
    iterator._q_lora_rank = None
    iterator._engine_dtypes = titan_weight_iterator._checkpoint_dtypes(str(tmp_path))
    iterator._owned_towers = None

    with (
        patch.object(titan_weight_iterator.current_platform, "current_device", return_value=torch.device("cpu")),
        patch.object(titan_weight_iterator, "gather_full_param", side_effect=_fake_gather),
    ):
        emitted = dict(pair for bucket in iterator.iter_hf_weights(None) for pair in bucket)

    assert len(gathered_calls) == 1 and gathered_calls[0] is expert_dt
    assert isinstance(emitted["model.layers.0.weight"], DTensor)
    assert set(emitted) == {
        "model.layers.0.weight",
        *(f"model.layers.0.mlp.experts.{e}.down_proj.weight" for e in range(4)),
    }
    for e in range(4):
        expert_weight = emitted[f"model.layers.0.mlp.experts.{e}.down_proj.weight"]
        assert not isinstance(expert_weight, DTensor)
        assert expert_weight.dtype == torch.bfloat16
        assert torch.equal(expert_weight, gathered_full[e].to(torch.bfloat16))


def _install_fake_simple_fsdp_deps(monkeypatch):
    from contextlib import contextmanager

    import torch.distributed.checkpoint as dcp_pkg

    calls = []
    disable_entered = []

    class _FakeParam:
        def __init__(self, fqn):
            self.param_fqn = fqn

        def __call__(self, tensor):
            return tensor + 1

    class _FakeLayer:
        def __init__(self, value, extra=0):
            self._parameters = {"weight": value, "bias": extra}
            self.inplace_wgrad_accum = True

        def modules(self):
            return [self]

    class _FakeDecoder:
        _apply_fsdp = None

        def init_states(self, *, buffer_device=None):
            calls.append(("init_states", buffer_device, list(disable_entered)))

    class _FakeReader:
        thread_count = 8

        def read_data(self, plan, planner):
            calls.append(("read_data", self.thread_count, plan, planner))
            if plan == "fail":
                raise RuntimeError("read boom")
            return "ok"

    class _FakeEngine:
        def __init__(self, model_parts=()):
            self.model_parts = list(model_parts)

        def _initialize_model(self):
            return None

        def load_checkpoint(self, path, *, fail=False):
            calls.append(("load_checkpoint", path, list(disable_entered)))
            if fail:
                raise RuntimeError("boom")
            return "loaded"

    @contextmanager
    def _disable():
        disable_entered.append(True)
        try:
            yield
        finally:
            disable_entered.pop()

    sfsdp_mod = ModuleType("torchtitan.experiments.graph_trainer.simple_fsdp")
    sfsdp_mod._register_parametrization = None
    sfsdp_mod.disable_active_parametrization = _disable

    common_utils_mod = ModuleType("torchtitan.experiments.graph_trainer.common_utils")
    common_utils_mod.apply_simple_fsdp = lambda mod, *, parallelism_context, training: calls.append(
        ("apply_simple_fsdp", mod.inplace_wgrad_accum, parallelism_context, training)
    )

    decoder_mod = ModuleType("torchtitan.models.common.decoder")
    decoder_mod.Decoder = _FakeDecoder

    engine_mod = ModuleType("torchtitan.training_engine")
    engine_mod.TrainingEngine = _FakeEngine

    hf_storage_mod = ModuleType("torch.distributed.checkpoint.hf_storage")
    hf_storage_mod.HuggingFaceStorageReader = _FakeReader

    tt_mod = ModuleType("torchtitan")
    exp_mod = ModuleType("torchtitan.experiments")
    gt_mod = ModuleType("torchtitan.experiments.graph_trainer")
    models_mod = ModuleType("torchtitan.models")
    common_mod = ModuleType("torchtitan.models.common")
    tt_mod.experiments = exp_mod
    exp_mod.graph_trainer = gt_mod
    gt_mod.simple_fsdp = sfsdp_mod
    gt_mod.common_utils = common_utils_mod
    tt_mod.models = models_mod
    models_mod.common = common_mod
    common_mod.decoder = decoder_mod
    tt_mod.training_engine = engine_mod

    for name, mod in {
        "torchtitan": tt_mod,
        "torchtitan.experiments": exp_mod,
        "torchtitan.experiments.graph_trainer": gt_mod,
        "torchtitan.experiments.graph_trainer.simple_fsdp": sfsdp_mod,
        "torchtitan.experiments.graph_trainer.common_utils": common_utils_mod,
        "torchtitan.models": models_mod,
        "torchtitan.models.common": common_mod,
        "torchtitan.models.common.decoder": decoder_mod,
        "torchtitan.training_engine": engine_mod,
        "torch.distributed.checkpoint.hf_storage": hf_storage_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    # Parent attribute must also be patched so `import torch.distributed.checkpoint.hf_storage`
    # does not resolve the already-imported real submodule.
    monkeypatch.setattr(dcp_pkg, "hf_storage", hf_storage_mod, raising=False)

    return SimpleNamespace(
        calls=calls,
        disable_entered=disable_entered,
        FakeParam=_FakeParam,
        FakeLayer=_FakeLayer,
        FakeDecoder=_FakeDecoder,
        FakeReader=_FakeReader,
        FakeEngine=_FakeEngine,
        sfsdp_mod=sfsdp_mod,
    )


def test_install_simple_fsdp_patches_and_caches_subclasses(monkeypatch, caplog):
    from miles.backends.torchtitan_utils import compat

    env = _install_fake_simple_fsdp_deps(monkeypatch)
    monkeypatch.setattr(compat, "_SIMPLE_FSDP_INSTALLED", False)
    compat.install_simple_fsdp()
    first_reg = env.sfsdp_mod._register_parametrization
    # Idempotent: second call must not double-wrap.
    compat.install_simple_fsdp()
    assert env.sfsdp_mod._register_parametrization is first_reg

    layer_empty = env.FakeLayer(5, 6)
    orig_empty_cls = type(layer_empty)
    env.sfsdp_mod._register_parametrization(layer_empty, [], lambda pn: env.FakeParam(pn))
    assert type(layer_empty) is orig_empty_cls

    layer_a, layer_b = env.FakeLayer(10, 1), env.FakeLayer(20, 2)
    layer_no_bias = env.FakeLayer(30, 3)
    created_classes = []
    try:
        env.sfsdp_mod._register_parametrization(
            layer_a, ["weight", "bias"], lambda pn: env.FakeParam(f"layers.0.{pn}")
        )
        created_classes.append(type(layer_a))
        env.sfsdp_mod._register_parametrization(
            layer_b, ["bias", "weight"], lambda pn: env.FakeParam(f"layers.1.{pn}")
        )
        env.sfsdp_mod._register_parametrization(layer_no_bias, ["weight"], lambda pn: env.FakeParam(f"layers.2.{pn}"))
        created_classes.append(type(layer_no_bias))
        assert type(layer_a) is type(layer_b)
        assert type(layer_no_bias) is not type(layer_a)
        for cls in created_classes:
            assert sys.modules[cls.__module__].__dict__[cls.__name__] is cls
        assert layer_a._sfsdp_params["weight"].param_fqn == "weight"
        assert layer_b._sfsdp_params["weight"].param_fqn == "weight"
        assert layer_a.weight == 11 and layer_b.weight == 21
        assert layer_a.bias == 2 and layer_b.bias == 3
        assert layer_no_bias.weight == 31 and not hasattr(layer_no_bias, "bias")
        assert layer_no_bias._parameters["bias"] == 3
    finally:
        for cls in created_classes:
            sys.modules[cls.__module__].__dict__.pop(cls.__name__, None)

    pc = SimpleNamespace(pp_enabled=False)
    tr = SimpleNamespace(
        enable_cpu_offload=False,
        mixed_precision_param="bfloat16",
        mixed_precision_reduce="float32",
    )
    par = SimpleNamespace(
        fsdp_defer_gradient_reduction=False,
        fsdp_reshard_after_forward="default",
        fsdp_symm_mem_scope=None,
    )
    with caplog.at_level("WARNING", logger=compat.logger.name):
        env.FakeDecoder._apply_fsdp(layer_a, parallelism_context=pc, training=tr, parallelism=par)
    assert "mixed_precision_reduce=float32 != mixed_precision_param=bfloat16" in caplog.text
    assert layer_a.inplace_wgrad_accum is False
    assert ("apply_simple_fsdp", False, pc, tr) in env.calls

    reader = env.FakeReader()
    assert reader.read_data("p", "pl") == "ok"
    assert reader.thread_count == 8
    assert ("read_data", 1, "p", "pl") in env.calls
    with pytest.raises(RuntimeError, match="read boom"):
        reader.read_data("fail", "pl")
    assert reader.thread_count == 8

    engine = env.FakeEngine()
    assert engine.load_checkpoint("/ckpt") == "loaded"
    assert ("load_checkpoint", "/ckpt", [True]) in env.calls
    with pytest.raises(RuntimeError, match="boom"):
        engine.load_checkpoint("/ckpt", fail=True)
    assert env.disable_entered == []

    decoder = env.FakeDecoder()
    decoder.init_states(buffer_device="cpu")
    assert ("init_states", "cpu", [True]) in env.calls


def test_install_simple_fsdp_gating_and_unsupported_configs(monkeypatch):
    from miles.backends.torchtitan_utils import compat

    env = _install_fake_simple_fsdp_deps(monkeypatch)
    monkeypatch.setattr(compat, "_SIMPLE_FSDP_INSTALLED", False)
    monkeypatch.setattr(compat, "_patch_fsdp2_grad_accumulation_attr_error", lambda: None)

    monkeypatch.delenv("MILES_TPU_SIMPLE_FSDP", raising=False)
    compat.install()
    assert compat._SIMPLE_FSDP_INSTALLED is False

    monkeypatch.setenv("MILES_TPU_SIMPLE_FSDP", "0")
    compat.install()
    assert compat._SIMPLE_FSDP_INSTALLED is False

    monkeypatch.setenv("MILES_TPU_SIMPLE_FSDP", "true")
    with pytest.raises(ValueError, match="must be '0', '1', or unset"):
        compat.install()
    assert compat._SIMPLE_FSDP_INSTALLED is False

    monkeypatch.setenv("MILES_TPU_SIMPLE_FSDP", "1")
    monkeypatch.setattr(platforms, "current_platform", SimpleNamespace(device_type="cuda"))
    with pytest.raises(ValueError, match="only supported on TPU"):
        compat.install()
    assert compat._SIMPLE_FSDP_INSTALLED is False

    monkeypatch.setattr(platforms, "current_platform", SimpleNamespace(device_type="tpu"))
    compat.install()
    assert compat._SIMPLE_FSDP_INSTALLED is True

    layer = env.FakeLayer(1)
    ok_pc = SimpleNamespace(pp_enabled=False)
    ok_tr = SimpleNamespace(
        enable_cpu_offload=False,
        mixed_precision_param="bfloat16",
        mixed_precision_reduce="bfloat16",
    )
    ok_par = SimpleNamespace(
        fsdp_defer_gradient_reduction=False,
        fsdp_reshard_after_forward="default",
        fsdp_symm_mem_scope=None,
    )
    for bad_pc, bad_tr, bad_par, pattern in [
        (ok_pc, SimpleNamespace(enable_cpu_offload=True), ok_par, "enable_cpu_offload"),
        (SimpleNamespace(pp_enabled=True), ok_tr, ok_par, "pipeline parallelism"),
        (
            ok_pc,
            ok_tr,
            SimpleNamespace(
                fsdp_defer_gradient_reduction=True,
                fsdp_reshard_after_forward="default",
                fsdp_symm_mem_scope=None,
            ),
            "titan-fsdp-gather-once",
        ),
        (
            ok_pc,
            ok_tr,
            SimpleNamespace(
                fsdp_defer_gradient_reduction=False,
                fsdp_reshard_after_forward="never",
                fsdp_symm_mem_scope=None,
            ),
            "fsdp_reshard_after_forward",
        ),
        (
            ok_pc,
            ok_tr,
            SimpleNamespace(
                fsdp_defer_gradient_reduction=False,
                fsdp_reshard_after_forward="default",
                fsdp_symm_mem_scope="all",
            ),
            "fsdp_symm_mem_scope",
        ),
    ]:
        with pytest.raises(ValueError, match=pattern):
            env.FakeDecoder._apply_fsdp(layer, parallelism_context=bad_pc, training=bad_tr, parallelism=bad_par)

    from torch.distributed.fsdp import FSDPModule

    class _FakeFSDPModule(FSDPModule):
        pass

    class _MixedLayer(env.FakeLayer):
        def modules(self):
            return [self, fsdp_child]

    # Use object.__new__ because FSDPModule.__new__ delegates to the next base class.
    fsdp_child = object.__new__(_FakeFSDPModule)
    assert isinstance(fsdp_child, FSDPModule)

    with pytest.raises(ValueError, match="already FSDP2-sharded"):
        env.FakeDecoder._apply_fsdp(_MixedLayer(1), parallelism_context=ok_pc, training=ok_tr, parallelism=ok_par)

    class _BypassModel(env.FakeLayer):
        def modules(self):
            return [self, fsdp_child]

    with pytest.raises(ValueError, match="applied FSDP2 instead of SimpleFSDP"):
        env.FakeEngine(model_parts=[_BypassModel(1)])._initialize_model()

    assert env.FakeEngine(model_parts=[layer])._initialize_model() is None
