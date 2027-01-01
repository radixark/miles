"""Routed native slots on real TP2/EP2/ETP1 and TP2/EP1/ETP1 MoEs, through DDP,
reduce_marked_lora_grads, finalize_model_grads, SlotOptimizer (with BF16 stochastic rounding),
recomputation, export, and NativeAdapterSlots.

    torchrun --nproc_per_node=2 tests/fast-gpu/test_lora_native_experts.py
"""

import os
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig, finalize_model_grads
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.ci.ci_register import register_cuda_ci
from tests.fast.backends.megatron_utils.lora.native.naming_stub import FixedPrefixNaming
from torch.utils.checkpoint import checkpoint

from miles.backends.megatron_utils.lora.native.checkpoint import NativeAdapterSlots
from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named
from miles.backends.megatron_utils.lora.native.modules.linear import (
    assert_every_adapter_slotted,
    iter_multi_lora_adapters,
    iter_slot_adapters,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.lora.native.spec.moe import ErgoExpertsSpec, PackedGroupedExpertsSpec
from miles.backends.megatron_utils.lora.optimizer import SlotOptimizer, step_slot_optimizers
from miles.backends.megatron_utils.lora.utils import (
    _marked_lora_grad_params_cache,
    freeze_router_expert_bias,
    reduce_marked_lora_grads,
)
from miles.utils.bf16_stochastic_rounding import BF16_STOCHASTIC_ROUNDING_FLAG, matches_master
from miles.utils.distributed_utils import init_gloo_group
from miles.utils.lora.hf_lora_targets import HfLoraTargets

register_cuda_ci(
    est_time=180,
    suite="stage-b-2-gpu-h200",
    num_gpus=2,
    labels=["lora", "megatron"],
    hardware=["hopper", "blackwell"],
)

_SLOT_RANKS = (8, 16, 32)
_SHARED_OUTER_NAMES = ("w1_A", "w3_A", "w2_B")


def _expected_unique_grad_norm(named_params, *, ep_size: int, gated: bool) -> float:
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    edp_rank = parallel_state.get_expert_data_parallel_rank()
    local_sq = torch.zeros((), device="cuda", dtype=torch.float64)
    for name, parameter in named_params:
        is_ep_replica = ep_size > 1 and gated and name in _SHARED_OUTER_NAMES
        if edp_rank == 0 and (not is_ep_replica or ep_rank == 0):
            local_sq += parameter.main_grad.double().pow(2).sum()
    dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
    return local_sq.sqrt().item()


def _assert_equal_across_ranks(tensor: torch.Tensor, *, msg: str) -> None:
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0, msg=msg)


def _moe_config(*, ep_size: int, gated: bool) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=64,
        tensor_model_parallel_size=2,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        num_moe_experts=4,
        moe_ffn_hidden_size=64,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=0.01,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=False,
        moe_shared_expert_overlap=False,
        add_bias_linear=False,
        gated_linear_unit=gated,
        bias_activation_fusion=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        perform_initialization=True,
        use_cpu_initialization=False,
    )


def _case(*, ep_size: int, gated: bool) -> None:
    torch.cuda.manual_seed(4321)
    model_parallel_cuda_manual_seed(1234)
    _marked_lora_grad_params_cache.clear()
    config = _moe_config(ep_size=ep_size, gated=gated)
    spec = get_moe_module_spec(use_te=True, num_experts=4, moe_grouped_gemm=True)
    mlp = spec(config=config, layer_number=1, pg_collection=ProcessGroupCollection.use_mpu_process_groups()).to(
        torch.bfloat16
    )
    for parameter in mlp.parameters():
        parameter.requires_grad = False
    prefix = "model.layers.0.mlp.experts." if gated else "model.layers.0.feed_forward.experts."
    context = AttachContext(
        lora=LoRAConfig(rank=32, alpha=32, dropout=0, target_modules=None, num_slots=3, seed=7),
        transformer_config=config,
        tp_size=2,
        tp_rank=parallel_state.get_tensor_model_parallel_rank(),
        naming=FixedPrefixNaming(prefix),
    )
    expert_spec = PackedGroupedExpertsSpec() if gated else ErgoExpertsSpec()
    assert expert_spec.attach(mlp, None, context) == 2
    assert_every_adapter_slotted([mlp])

    # Every expert LoRA param must inherit weight0.allreduce (False under EP > 1 or ETP != TP) so DDP
    # places it in expert_parallel_buffers and reduces grads across expt_dp (including TP=2, EP=1, ETP=1).
    for wrapper in iter_multi_lora_adapters([mlp]):
        for parameter in wrapper.parameters():
            assert parameter.allreduce is False

    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False, grad_reduce_in_fp32=True)
    model = DistributedDataParallel(config, ddp_config, mlp)
    freeze_router_expert_bias([model])

    targets = HfLoraTargets(
        attention=(),
        mlp=tuple(
            f"{prefix.replace('.0.', '.*.')}{leaf}"
            for leaf in (("gate_up_proj", "down_proj") if gated else ("up_proj", "down_proj"))
        ),
        unembed=("lm_head",),
    )
    slots = NativeAdapterSlots([model], None, targets, multi_lora=True)
    wrappers = list(iter_multi_lora_adapters([model]))
    counts = (4, 4, 4)
    for slot, rank in enumerate(_SLOT_RANKS):
        slots.init(slot, rank, 32.0, seed=10 + slot)
        with torch.no_grad():
            for wrapper in wrappers:
                for name, parameter in wrapper.adapters[slot].named_parameters():
                    if name.endswith("_B"):
                        gen = torch.Generator(device="cuda").manual_seed(100 + slot)
                        parameter.copy_(
                            torch.randn(parameter.shape, device="cuda", generator=gen).to(parameter.dtype) * 0.05
                        )
                        parameter[..., rank:].zero_()
    slots.route_tokens(counts)

    # Build one SlotOptimizer per slot over the real DDP-wrapped model.
    backend = SimpleNamespace(optimizer="adam", lr=1e-2, weight_decay=0.0, bf16=True, use_gloo_process_groups=False)
    slot_optimizers = {
        slot: SlotOptimizer(SimpleNamespace(backend=backend), [model], slot, slots.slot_parameters(slot))
        for slot in range(len(_SLOT_RANKS))
    }
    adam_params = {
        slot: {
            "learning_rate": 1e-2,
            "beta1": 0.9,
            "beta2": 0.999,
            "eps": 1e-8,
            "weight_decay": 0.0,
            "grad_clip_norm": 1.0,
        }
        for slot in range(len(_SLOT_RANKS))
    }

    local_rank = context.tp_rank
    # Distinct activations per rank so unreduced gradients across TP ranks (EP=1, ETP=1) immediately diverge.
    generator = torch.Generator(device="cuda").manual_seed(123 + local_rank)
    x = torch.randn(6, 1, 64, device="cuda", dtype=torch.bfloat16, generator=generator, requires_grad=True)

    pre_step = {
        (wrapper_idx, slot, name): parameter.detach().clone()
        for wrapper_idx, wrapper in enumerate(wrappers)
        for slot in range(len(_SLOT_RANKS))
        for name, parameter in wrapper.adapters[slot].named_parameters()
    }

    model.zero_grad_buffer()
    output = checkpoint(lambda inp: model(inp)[0], x, use_reentrant=False)
    output.float().square().sum().backward()
    assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
    assert wrappers[0].routing_plan is wrappers[1].routing_plan
    assert wrappers[0].routing_plan.get() is None

    # Populate router token counts and run the real gradient-finalization sequence.
    # Megatron promotes the router bias to FP32 on the first forward.
    before_bias = mlp.router.expert_bias.clone()
    mlp.router.local_tokens_per_expert.copy_(torch.arange(4, device="cuda"))
    reduce_marked_lora_grads([model])
    finalize_model_grads([model])
    torch.testing.assert_close(mlp.router.expert_bias, before_bias, rtol=0, atol=0)

    for wrapper in wrappers:
        for slot, rank in enumerate(_SLOT_RANKS):
            for name, parameter in wrapper.adapters[slot].named_parameters():
                assert parameter.main_grad is not None and torch.isfinite(parameter.main_grad).all()
                padded_grad = (
                    parameter.main_grad[..., rank:, :] if name.endswith("_A") else parameter.main_grad[..., rank:]
                )
                assert torch.count_nonzero(padded_grad) == 0
                if ep_size == 1 or (gated and name in _SHARED_OUTER_NAMES):
                    _assert_equal_across_ranks(
                        parameter.main_grad,
                        msg=f"ep={ep_size} gated={gated} slot={slot} {name} main_grad mismatch across ranks",
                    )

    expected_norms = {
        slot: _expected_unique_grad_norm(
            (
                (name, parameter)
                for wrapper in wrappers
                for name, parameter in wrapper.adapters[slot].named_parameters()
            ),
            ep_size=ep_size,
            gated=gated,
        )
        for slot in range(len(_SLOT_RANKS))
    }

    outcomes = step_slot_optimizers(slot_optimizers, adam_params)
    torch.cuda.synchronize()
    for slot, outcome in outcomes.items():
        assert "grad_norm" in outcome and outcome["grad_norm"] > 0, (slot, outcome)
        torch.testing.assert_close(
            outcome["grad_norm"],
            expected_norms[slot],
            rtol=1e-4,
            atol=1e-4,
            msg=lambda m, s=slot: f"ep={ep_size} gated={gated} slot={s} grad_norm mismatch: {m}",
        )

    for slot, slot_opt in slot_optimizers.items():
        for child in slot_opt.chained_optimizers:
            for model_group, main_group in zip(child.float16_groups, child.fp32_from_float16_groups, strict=True):
                for model_param, main_param in zip(model_group, main_group, strict=True):
                    assert matches_master(param=model_param, master=main_param), (ep_size, gated, slot)

    for wrapper_idx, wrapper in enumerate(wrappers):
        for slot, rank in enumerate(_SLOT_RANKS):
            for name, parameter in wrapper.adapters[slot].named_parameters():
                assert not torch.equal(
                    parameter, pre_step[(wrapper_idx, slot, name)]
                ), f"ep={ep_size} gated={gated} slot={slot} {name} did not move after SlotOptimizer step"
                padded = parameter[..., rank:, :] if name.endswith("_A") else parameter[..., rank:]
                assert torch.count_nonzero(padded) == 0
                if ep_size == 1 or (gated and name in _SHARED_OUTER_NAMES):
                    _assert_equal_across_ranks(
                        parameter,
                        msg=f"ep={ep_size} gated={gated} slot={slot} {name} weight diverged across ranks after step",
                    )

    # Slot isolation: mutating slot 0 affects only slot 0's global tokens [0, 4).
    with torch.no_grad():
        before = model(x)[0].clone()
        for wrapper in wrappers:
            for name, parameter in wrapper.adapters[0].named_parameters():
                if name.endswith("_B"):
                    parameter[..., : _SLOT_RANKS[0]].add_(0.05)
        after = model(x)[0]
    if local_rank == 1:
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    else:
        assert not torch.equal(after[:4], before[:4])
        torch.testing.assert_close(after[4:], before[4:], rtol=0, atol=0)

    # Collective HF export agrees across ranks.
    for slot in range(len(_SLOT_RANKS)):
        tensors = export_lora_hf_named(iter_slot_adapters([model], slot))
        for name, value in tensors:
            assert value.shape[0] in (1, 4), (name, value.shape)
            if not gated:
                assert value.shape[0] == 4, (name, value.shape)
            _assert_equal_across_ranks(value, msg=f"ep={ep_size} gated={gated} export {name}")

    # NativeAdapterSlots shard specs, rank slicing, and seeded clear lifecycle.
    for slot, rank in enumerate(_SLOT_RANKS):
        specs = slots.get_local_shard_specs(slot)
        pieces = slots.local_pieces(slot, slots.slot_parameters(slot))
        assert len(specs) == len(pieces) > 0
        for spec_entry, piece in zip(specs, pieces, strict=True):
            assert tuple(piece.shape) == spec_entry.local_shape
            rank_axis = -2 if spec_entry.key.endswith(".lora_A") else -1
            assert spec_entry.global_shape[rank_axis] == rank

    slots.clear(0)
    for wrapper in wrappers:
        for name, parameter in wrapper.adapters[0].named_parameters():
            if name.endswith("_B"):
                assert torch.count_nonzero(parameter) == 0
    dist.barrier()


def _check_single_lora_dist_opt_grad_norm(*, ep_size: int) -> None:
    torch.cuda.manual_seed(4321)
    model_parallel_cuda_manual_seed(1234)
    _marked_lora_grad_params_cache.clear()
    config = _moe_config(ep_size=ep_size, gated=True)
    spec = get_moe_module_spec(use_te=True, num_experts=4, moe_grouped_gemm=True)
    mlp = spec(config=config, layer_number=1, pg_collection=ProcessGroupCollection.use_mpu_process_groups()).to(
        torch.bfloat16
    )
    for parameter in mlp.parameters():
        parameter.requires_grad = False
    context = AttachContext(
        lora=LoRAConfig(rank=16, alpha=16, dropout=0, target_modules=None, num_slots=None, seed=7),
        transformer_config=config,
        tp_size=2,
        tp_rank=parallel_state.get_tensor_model_parallel_rank(),
        naming=FixedPrefixNaming("model.layers.0.mlp.experts."),
    )
    assert PackedGroupedExpertsSpec().attach(mlp, None, context) == 2
    with torch.no_grad():
        for adapter in (mlp.experts.lora_fc1_adapter, mlp.experts.lora_fc2_adapter):
            for name, parameter in adapter.named_parameters():
                if name.endswith("_B"):
                    gen = torch.Generator(device="cuda").manual_seed(77)
                    parameter.copy_(
                        torch.randn(parameter.shape, device="cuda", generator=gen).to(parameter.dtype) * 0.05
                    )

    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True)
    model = DistributedDataParallel(config, ddp_config, mlp)
    freeze_router_expert_bias([model])
    optimizer = get_megatron_optimizer(
        OptimizerConfig(optimizer="adam", lr=1e-2, weight_decay=0.0, bf16=True, use_distributed_optimizer=True),
        [model],
        use_gloo_process_groups=False,
    )
    generator = torch.Generator(device="cuda").manual_seed(123 + context.tp_rank)
    x = torch.randn(6, 1, 64, device="cuda", dtype=torch.bfloat16, generator=generator, requires_grad=True)

    model.zero_grad_buffer()
    output = model(x)[0]
    output.float().square().sum().backward()
    reduce_marked_lora_grads([model])
    # Clone before DistOpt's reduce-scatter overwrites non-owned slices of main_grad when edp_size > 1.
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    edp_group = parallel_state.get_expert_data_parallel_group()
    edp_rank = parallel_state.get_expert_data_parallel_rank()
    dp_cp_size = parallel_state.get_data_parallel_world_size(with_context_parallel=True)
    local_sq = torch.zeros((), device="cuda", dtype=torch.float64)
    for adapter in (mlp.experts.lora_fc1_adapter, mlp.experts.lora_fc2_adapter):
        for name, parameter in adapter.named_parameters():
            reduced = parameter.main_grad.detach().clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=edp_group)
            reduced.div_(dp_cp_size)
            is_ep_replica = ep_size > 1 and name in _SHARED_OUTER_NAMES
            if edp_rank == 0 and (not is_ep_replica or ep_rank == 0):
                local_sq += reduced.double().pow(2).sum()
    dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
    expected_norm = local_sq.sqrt().item()

    finalize_model_grads([model])
    _, grad_norm, _ = optimizer.step()
    torch.testing.assert_close(
        float(grad_norm),
        expected_norm,
        rtol=1e-4,
        atol=1e-4,
        msg=lambda m: f"single-LoRA DistributedOptimizer ep={ep_size} grad_norm mismatch: {m}",
    )
    dist.barrier()


if __name__ == "__main__":
    if "LOCAL_RANK" not in os.environ:
        os.execvp("torchrun", ["torchrun", "--standalone", "--nproc_per_node=2", __file__])
    os.environ[BF16_STOCHASTIC_ROUNDING_FLAG] = "1"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    init_gloo_group()
    for ep_size in (2, 1):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=2, expert_model_parallel_size=ep_size, expert_tensor_parallel_size=1
        )
        for gated in (True, False):
            _case(ep_size=ep_size, gated=gated)
        _check_single_lora_dist_opt_grad_norm(ep_size=ep_size)
        parallel_state.destroy_model_parallel()
    if dist.get_rank() == 0:
        print(
            "Native expert slots passed: TP2/EP2 & TP2/EP1, gated shared-outer & ungated per-expert, "
            "DDP + reduce_marked_lora_grads + finalize_model_grads + SlotOptimizer (BF16 SR), recompute, export"
        )
    dist.destroy_process_group()
