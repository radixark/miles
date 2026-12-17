"""On an 8-device TPU host: whole-block `spmd_safe` with `torch_remat` and FSDP2 matches the unwrapped compiled MoE
block in both forward outputs and gradients across all EP ranks.

Run on a 2x2x1 TPU host:

    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --standalone --nproc_per_node=8 tests/manual/tpu/test_tpu_spmd_safe_moe.py
"""

import math

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat
import torch_tpu  # noqa: F401
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from miles.platforms import current_platform


def _gather_copies(tokens_MD: torch.Tensor, token_indices_C: torch.Tensor) -> torch.Tensor:
    return tokens_MD.index_select(0, token_indices_C)


def _sum_copies(rows_CD: torch.Tensor, token_indices_C: torch.Tensor, num_tokens: int) -> torch.Tensor:
    sum_MD = rows_CD.new_zeros(num_tokens, rows_CD.shape[-1], dtype=torch.promote_types(rows_CD.dtype, torch.float32))
    return sum_MD.index_add_(0, token_indices_C, rows_CD.to(sum_MD.dtype)).to(rows_CD.dtype)


class _GatherCopies(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens_MD, token_indices_C):
        ctx.save_for_backward(token_indices_C)
        ctx.num_tokens = tokens_MD.shape[0]
        return _gather_copies(tokens_MD, token_indices_C)

    @staticmethod
    def backward(ctx, grad_CD):
        (token_indices_C,) = ctx.saved_tensors
        return _sum_copies(grad_CD, token_indices_C, ctx.num_tokens), None


class _SumCopies(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows_CD, token_indices_C, num_tokens):
        ctx.save_for_backward(token_indices_C)
        return _sum_copies(rows_CD, token_indices_C, num_tokens)

    @staticmethod
    def backward(ctx, grad_MD):
        (token_indices_C,) = ctx.saved_tensors
        return _gather_copies(grad_MD, token_indices_C), None, None


class _MoEBlock(nn.Module):
    def __init__(self, ep_mesh, dim: int, hidden: int, num_experts: int, top_k: int, capacity_factor: float = 2.0):
        super().__init__()
        self.ep_mesh = ep_mesh
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        num_local_experts = num_experts // ep_mesh.size()

        self.norm = nn.RMSNorm(dim)
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_local_experts, dim, hidden))
        self.w3 = nn.Parameter(torch.empty(num_local_experts, dim, hidden))
        self.w2 = nn.Parameter(torch.empty(num_local_experts, hidden, dim))
        self.shared_gate = nn.Linear(dim, 1, bias=False)
        self.shared_w1 = nn.Linear(dim, hidden, bias=False)
        self.shared_w3 = nn.Linear(dim, hidden, bias=False)
        self.shared_w2 = nn.Linear(hidden, dim, bias=False)

    def _capacity(self, tokens_per_rank: int, ep_size: int) -> int:
        routed_rows = tokens_per_rank * self.top_k
        return min(math.ceil(self.capacity_factor * routed_rows), ep_size * routed_rows)

    def _buffer_order(self, sort_ids_N, num_local_experts: int, tokens_per_rank: int, ep_size: int) -> torch.Tensor:
        num_rows = sort_ids_N.shape[0]
        rows_N = torch.arange(num_rows, dtype=torch.int32, device=sort_ids_N.device)
        rank_N, k_N = rows_N // (tokens_per_rank * self.top_k), rows_N % self.top_k
        token_N = rows_N // self.top_k % tokens_per_rank
        key_N = (token_N * ep_size + rank_N) * self.top_k + k_N
        key_N = torch.where(sort_ids_N == num_local_experts, key_N + num_rows, key_N)
        kept_C = torch.argsort(key_N)[: self._capacity(tokens_per_rank, ep_size)].to(torch.int32)
        return kept_C[torch.argsort(sort_ids_N[kept_C], stable=True)]

    def _dispatch(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        ep_mesh = self.ep_mesh
        num_local_experts = self.num_experts // ep_mesh.size()
        x_all_TD = funcol.all_gather_tensor_autograd(x_TD, 0, ep_mesh)
        scores_all_TK = funcol.all_gather_tensor_autograd(topk_scores_TK, 0, ep_mesh)
        expert_ids_all_N = funcol.all_gather_tensor(topk_expert_ids_TK.to(torch.int32), 0, ep_mesh).view(-1)

        local_ids_N = expert_ids_all_N - ep_mesh.get_local_rank() * num_local_experts
        is_local_unsorted_N = (local_ids_N >= 0) & (local_ids_N < num_local_experts)
        sort_ids_N = torch.where(is_local_unsorted_N, local_ids_N, num_local_experts)
        order_C = self._buffer_order(sort_ids_N, num_local_experts, x_TD.shape[0], ep_mesh.size())
        experts_e = torch.arange(num_local_experts, dtype=torch.int32, device=sort_ids_N.device)
        num_tokens_per_local_expert_e = (sort_ids_N[order_C].unsqueeze(1) == experts_e).sum(0, dtype=torch.int32)

        token_indices_C = order_C // self.top_k
        is_local_C = is_local_unsorted_N[order_C].unsqueeze(1)
        copies_CD = _GatherCopies.apply(x_all_TD, token_indices_C)
        routed_input_CD = torch.where(is_local_C, copies_CD, 0)
        return (
            routed_input_CD,
            num_tokens_per_local_expert_e,
            token_indices_C,
            scores_all_TK.view(-1)[order_C],
            is_local_C,
        )

    def _combine(self, routed_output_CD, scores_C, token_indices_C, is_local_C, num_tokens: int):
        routed_output_CD = torch.where(is_local_C, routed_output_CD, 0)
        weighted_CD = (routed_output_CD * scores_C.reshape(-1, 1).to(torch.float32)).to(routed_output_CD.dtype)
        out_all_TD = _SumCopies.apply(weighted_CD, token_indices_C, num_tokens)
        return funcol.reduce_scatter_tensor_autograd(out_all_TD, "sum", 0, self.ep_mesh)

    def forward(self, x_TD):
        h = self.norm(x_TD)
        probs = F.softmax(self.router(h).float(), dim=-1)
        topk_scores, topk_ids = torch.topk(probs, self.top_k, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)

        routed_in, counts, tok_idx, s_c, is_local = remat.region(self._dispatch, "dispatch", recompute=True)(
            h, topk_scores, topk_ids
        )
        remat.recompute_needs_tensor(counts)

        offs = counts.cumsum(0).to(torch.int32)
        h1 = torch._grouped_mm(routed_in, self.w1, offs=offs)
        h3 = torch._grouped_mm(routed_in, self.w3, offs=offs)
        routed_out = torch._grouped_mm(F.silu(h1) * h3, self.w2, offs=offs)

        moe_out = remat.region(self._combine, "combine", recompute=True)(
            routed_out, s_c, tok_idx, is_local, x_TD.shape[0] * self.ep_mesh.size()
        )
        shared = F.sigmoid(self.shared_gate(h)) * self.shared_w2(F.silu(self.shared_w1(h)) * self.shared_w3(h))
        return x_TD + moe_out + shared


def _init_weights(block: _MoEBlock, seed: int, rank: int) -> None:
    g_shared = torch.Generator().manual_seed(seed)
    g_local = torch.Generator().manual_seed(seed + 100 + rank)
    with torch.no_grad():
        block.norm.weight.fill_(1.0)
        for mod in (block.router, block.shared_gate, block.shared_w1, block.shared_w3, block.shared_w2):
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=g_shared) * 0.02)
        for p in (block.w1, block.w3, block.w2):
            p.copy_(torch.randn(p.shape, generator=g_local) * 0.02)


def _run_block(ep_mesh, fsdp_mesh, *, spmd_safe: bool, region_name: str):
    rank = dist.get_rank()
    device = torch.device("tpu", 0)
    # Large enough (T=5120, K=10) to cover the index scale where partial spmd_safe + remat miscompiled.
    tokens_per_rank, dim, hidden, num_experts, top_k = 5120, 512, 512, 128, 10

    block = _MoEBlock(ep_mesh, dim, hidden, num_experts, top_k).to(dtype=torch.bfloat16, device=device)
    _init_weights(block, seed=123, rank=rank)
    fully_shard(
        block, mesh=fsdp_mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    )

    # Match TitanTrainer: remat.checkpoint first, then spmd_safe + torch.compile on the whole block.
    block.forward = remat.checkpoint(region_name=region_name, preserve_rng_state=False)(block.forward)
    fn = current_platform.spmd_safe(block.forward) if spmd_safe else block.forward
    block.forward = torch.compile(fn, backend="tpu", fullgraph=True)

    g = torch.Generator().manual_seed(42 + rank)
    x = torch.randn(tokens_per_rank, dim, generator=g, dtype=torch.bfloat16).to(device).requires_grad_(True)
    grad_out = torch.randn(tokens_per_rank, dim, generator=g, dtype=torch.bfloat16).to(device)

    out = block(x)
    out.backward(grad_out)
    torch.accelerator.synchronize()

    grads = {"dx": x.grad.detach().float().cpu()}
    for name, p in block.named_parameters():
        if p.grad is not None:
            t = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            grads[name] = t.detach().float().cpu()
    return out.detach().float().cpu(), grads


def main() -> None:
    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ep_mesh = init_device_mesh("tpu", (world_size,), mesh_dim_names=("ep",))
    fsdp_mesh = init_device_mesh("tpu", (world_size,), mesh_dim_names=("fsdp",))

    ref_out, ref_grads = _run_block(ep_mesh, fsdp_mesh, spmd_safe=False, region_name="spmd_safe_test_baseline")
    got_out, got_grads = _run_block(ep_mesh, fsdp_mesh, spmd_safe=True, region_name="spmd_safe_test_whole_block")

    assert torch.isfinite(got_out).all(), f"rank {rank}: non-finite forward output"
    out_rel = (got_out - ref_out).norm().item() / (ref_out.norm().item() + 1e-12)
    assert out_rel < 1e-4, f"rank {rank}: forward output rel diff {out_rel:.2e} >= 1e-4"

    for name, ref in ref_grads.items():
        got = got_grads[name]
        assert torch.isfinite(got).all(), f"rank {rank}: non-finite grad for {name}"
        rel = (got - ref).norm().item() / (ref.norm().item() + 1e-12)
        assert rel < 1e-3, f"rank {rank}: grad {name} rel diff {rel:.2e} >= 1e-3"

    dist.barrier()
    if rank == 0:
        print(f"PASS: whole-block spmd_safe matched baseline on all {world_size} TPU ranks (out_rel={out_rel:.2e})")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
