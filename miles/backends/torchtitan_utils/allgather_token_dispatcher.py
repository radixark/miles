from dataclasses import dataclass

import torch
import torch.distributed._functional_collectives as funcol
import torch_remat as remat
from torchtitan.models.common.moe.token_dispatcher import BaseEPTokenDispatcher, LocalDispatchMetadata


@dataclass(frozen=True, kw_only=True)
class AllGatherDispatchMetadata(LocalDispatchMetadata):
    is_local_N: torch.Tensor  # noqa: N815
    # sorted position of each token's k-th routed row, flat over (token, k)
    inverse_order_N: torch.Tensor  # noqa: N815


def _gather_copies(tokens_MD: torch.Tensor, token_indices_N: torch.Tensor) -> torch.Tensor:
    return tokens_MD.index_select(0, token_indices_N)


def _sum_copies(rows_ND: torch.Tensor, inverse_order_N: torch.Tensor, top_k: int) -> torch.Tensor:
    rows_MKD = rows_ND.index_select(0, inverse_order_N).view(-1, top_k, rows_ND.shape[-1])
    return rows_MKD.sum(1, dtype=torch.promote_types(rows_ND.dtype, torch.float32)).to(rows_ND.dtype)


class _GatherCopies(torch.autograd.Function):
    """Each token's K routed copies in sorted order; the backward sums them back with a row gather, not a scatter."""

    @staticmethod
    def forward(ctx, tokens_MD, token_indices_N, inverse_order_N, top_k):
        ctx.save_for_backward(inverse_order_N)
        ctx.top_k = top_k
        return _gather_copies(tokens_MD, token_indices_N)

    @staticmethod
    def backward(ctx, grad_ND):
        (inverse_order_N,) = ctx.saved_tensors
        return _sum_copies(grad_ND, inverse_order_N, ctx.top_k), None, None, None


class _SumCopies(torch.autograd.Function):
    """The adjoint of _GatherCopies: sorted rows summed per token, and each row's grad gathered from its token."""

    @staticmethod
    def forward(ctx, rows_ND, token_indices_N, inverse_order_N, top_k):
        ctx.save_for_backward(token_indices_N)
        return _sum_copies(rows_ND, inverse_order_N, top_k)

    @staticmethod
    def backward(ctx, grad_MD):
        (token_indices_N,) = ctx.saved_tensors
        return _gather_copies(grad_MD, token_indices_N), None, None, None


class AllGatherTokenDispatcher(BaseEPTokenDispatcher):
    """Expert parallelism whose shapes never depend on the routing, for fullgraph static-shape compiles (TPU).

    Dispatch all-gathers every EP rank's tokens and routing; each rank sorts all ep*T*K routed rows so the rows of
    its own experts come first, in expert order, and the rest trail. Combine sums the weighted rows back onto all
    ep*T tokens and reduce-scatters them home. The buffer holds the worst case (every row on one rank), so no token
    is dropped. All-gather and reduce-scatter are each other's backward, and so are the copy gather and its sum:
    both directions are row gathers through the sort permutation, since TPU scatters (and the element-wise gather a
    scatter-add's backward makes) cost several times a row gather over the ep*T*K rows.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseEPTokenDispatcher.Config):
        pass

    def dispatch(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, AllGatherDispatchMetadata]:
        del num_local_tokens_per_expert_E  # counted from the gathered routing instead
        routed_input_ND, num_tokens_per_local_expert_e, token_indices_N, scores_N, is_local_N, inverse_order_N = (
            remat.region(
                self._dispatch,
                self.remat_region_name("dispatch"),
                recompute=self.remat_should_recompute("dispatch"),
            )(x_TD, topk_scores_TK, topk_expert_ids_TK)
        )
        # RoutedExperts.forward reads the counts with bare ops
        remat.recompute_needs_tensor(num_tokens_per_local_expert_e)
        metadata = AllGatherDispatchMetadata(
            token_indices_experts_sorted_N=token_indices_N,
            topk_scores_experts_sorted_N=scores_N,
            is_local_N=is_local_N,
            inverse_order_N=inverse_order_N,
        )
        return routed_input_ND, num_tokens_per_local_expert_e, metadata

    def _dispatch(
        self, x_TD: torch.Tensor, topk_scores_TK: torch.Tensor, topk_expert_ids_TK: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        ep_mesh = self.ep_mesh
        num_local_experts = self.num_experts // ep_mesh.size()
        x_all_TD = funcol.all_gather_tensor_autograd(x_TD, 0, ep_mesh)
        scores_all_TK = funcol.all_gather_tensor_autograd(topk_scores_TK, 0, ep_mesh)
        expert_ids_all_N = funcol.all_gather_tensor(topk_expert_ids_TK.to(torch.int32), 0, ep_mesh).view(-1)

        # other ranks' experts sort after this rank's, as id num_local_experts
        local_ids_N = expert_ids_all_N - ep_mesh.get_local_rank() * num_local_experts
        is_local_unsorted_N = (local_ids_N >= 0) & (local_ids_N < num_local_experts)
        sort_ids_N = torch.where(is_local_unsorted_N, local_ids_N, num_local_experts)
        order_N = torch.argsort(sort_ids_N, stable=True)
        experts_e = torch.arange(num_local_experts, dtype=torch.int32, device=sort_ids_N.device)
        num_tokens_per_local_expert_e = (sort_ids_N.unsqueeze(1) == experts_e).sum(0, dtype=torch.int32)

        token_indices_N = order_N // self.top_k
        inverse_order_N = torch.argsort(order_N)
        is_local_N = is_local_unsorted_N[order_N].unsqueeze(1)
        copies_ND = _GatherCopies.apply(x_all_TD, token_indices_N, inverse_order_N, self.top_k)
        # torch_tpu's grouped GEMM leaves the rows past the last offset (and their input grads) unmasked
        routed_input_ND = torch.where(is_local_N, copies_ND, 0)
        return (
            routed_input_ND,
            num_tokens_per_local_expert_e,
            token_indices_N,
            scores_all_TK.view(-1)[order_N],
            is_local_N,
            inverse_order_N,
        )

    def combine(
        self, routed_output_ND: torch.Tensor, metadata: AllGatherDispatchMetadata, x_TD: torch.Tensor
    ) -> torch.Tensor:
        del x_TD  # the token count comes from the metadata
        return remat.region(
            self._combine,
            self.remat_region_name("combine"),
            recompute=self.remat_should_recompute("combine"),
        )(
            routed_output_ND,
            metadata.topk_scores_experts_sorted_N,
            metadata.token_indices_experts_sorted_N,
            metadata.is_local_N,
            metadata.inverse_order_N,
        )

    def _combine(
        self,
        routed_output_ND: torch.Tensor,
        scores_N: torch.Tensor,
        token_indices_N: torch.Tensor,
        is_local_N: torch.Tensor,
        inverse_order_N: torch.Tensor,
    ) -> torch.Tensor:
        # masked before the scores multiply, so the rows' unmasked NaNs reach no score gradient
        routed_output_ND = torch.where(is_local_N, routed_output_ND, 0)
        weighted_ND = (routed_output_ND * scores_N.reshape(-1, 1).to(torch.float32)).to(routed_output_ND.dtype)
        out_all_TD = _SumCopies.apply(weighted_ND, token_indices_N, inverse_order_N, self.top_k)
        return funcol.reduce_scatter_tensor_autograd(out_all_TD, "sum", 0, self.ep_mesh)
