"""Permutation-based EP=1 MoE token dispatcher for TPU (torch_tpu).

TorchTitan's default ``LocalTokenDispatcher`` reorders tokens with ``x[token_indices]`` and combines expert outputs
with ``deterministic_scatter_add`` using a 2D expanded index tensor ``[T*K, D]``. On TPU, the ``scatter_add`` lowers
to a slow atomic/SparseCore scatter in forward (and on ``x[token_indices]``'s backward), while ``scatter_add``'s
backward lowers to an elementwise gather over a materialized ``[T*K*D]`` index buffer (e.g. 1 GiB for ``T=16384,
K=8, D=2048``).

Because EP=1 maps every ``(token, slot)`` 1-to-1 to a row of the expert-sorted buffer, this dispatcher replaces both
scatter-adds and the 2D gather with 1D row ``index_select`` (using ``order`` and its inverse permutation) plus a
deterministic FP32 reduction over the ``top_k`` axis, matching the adjoint pattern of ``AllGatherTokenDispatcher``.
"""

from __future__ import annotations

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from torchtitan.models.common.moe.token_dispatcher import LocalDispatchMetadata, LocalTokenDispatcher


@dataclass(frozen=True, kw_only=True)
class PermuteLocalDispatchMetadata(LocalDispatchMetadata):
    inv_order_N: torch.Tensor  # noqa: N815


def _gather_rows(x_TD: torch.Tensor, token_indices_N: torch.Tensor) -> torch.Tensor:
    return x_TD.index_select(0, token_indices_N)


def _restore_and_sum(rows_ND: torch.Tensor, inv_order_N: torch.Tensor, num_tokens: int, top_k: int) -> torch.Tensor:
    accum_dtype = torch.promote_types(rows_ND.dtype, torch.float32)
    return (
        rows_ND.index_select(0, inv_order_N)
        .view(num_tokens, top_k, rows_ND.shape[-1])
        .sum(dim=1, dtype=accum_dtype)
        .to(rows_ND.dtype)
    )


class _PermuteDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_TD: torch.Tensor, token_indices_N: torch.Tensor, inv_order_N: torch.Tensor, top_k: int):
        ctx.save_for_backward(inv_order_N)
        ctx.num_tokens = x_TD.shape[0]
        ctx.top_k = top_k
        return _gather_rows(x_TD, token_indices_N)

    @staticmethod
    def backward(ctx, grad_ND: torch.Tensor):
        (inv_order_N,) = ctx.saved_tensors
        return _restore_and_sum(grad_ND, inv_order_N, ctx.num_tokens, ctx.top_k), None, None, None


class _PermuteCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        rows_ND: torch.Tensor,
        token_indices_N: torch.Tensor,
        inv_order_N: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ):
        ctx.save_for_backward(token_indices_N)
        return _restore_and_sum(rows_ND, inv_order_N, num_tokens, top_k)

    @staticmethod
    def backward(ctx, grad_TD: torch.Tensor):
        (token_indices_N,) = ctx.saved_tensors
        return _gather_rows(grad_TD, token_indices_N), None, None, None, None


class PermuteLocalTokenDispatcher(LocalTokenDispatcher):
    """Drop-in ``LocalTokenDispatcher`` using 1D row gathers and an inverse-permutation sum instead of scatter-add."""

    @dataclass(kw_only=True, slots=True)
    class Config(LocalTokenDispatcher.Config):
        pass

    def dispatch(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, PermuteLocalDispatchMetadata]:
        if spmd.is_type_checking():
            spmd.mutate_type(
                num_local_tokens_per_expert_E,
                src=spmd.P,
                dst={"dp": spmd.V, "cp": spmd.V, "tp": spmd.V},
            )
        order_N = torch.argsort(topk_expert_ids_TK.view(-1), stable=True).to(torch.int32)
        inv_order_N = torch.argsort(order_N).to(torch.int32)
        topk_scores_experts_sorted_N = topk_scores_TK.view(-1).index_select(0, order_N)
        token_indices_experts_sorted_N = order_N // self.top_k
        routed_input_ND = _PermuteDispatch.apply(x_TD, token_indices_experts_sorted_N, inv_order_N, self.top_k)
        metadata = PermuteLocalDispatchMetadata(
            token_indices_experts_sorted_N=token_indices_experts_sorted_N,
            topk_scores_experts_sorted_N=topk_scores_experts_sorted_N,
            inv_order_N=inv_order_N,
        )
        return routed_input_ND, num_local_tokens_per_expert_E, metadata

    def combine(
        self,
        routed_output_RD: torch.Tensor,
        metadata: PermuteLocalDispatchMetadata,
        x_TD: torch.Tensor,
    ) -> torch.Tensor:
        remat.recompute_needs_tensor(routed_output_RD)
        score_dtype = torch.promote_types(routed_output_RD.dtype, torch.float32)
        weighted_ND = (routed_output_RD * metadata.topk_scores_experts_sorted_N.reshape(-1, 1).to(score_dtype)).to(
            routed_output_RD.dtype
        )
        return _PermuteCombine.apply(
            weighted_ND,
            metadata.token_indices_experts_sorted_N,
            metadata.inv_order_N,
            x_TD.shape[0],
            self.top_k,
        )
