import math
from dataclasses import dataclass

import torch
import torch.distributed._functional_collectives as funcol
import torch_remat as remat
from torchtitan.models.common.moe.token_dispatcher import BaseEPTokenDispatcher, LocalDispatchMetadata


@dataclass(frozen=True, kw_only=True)
class AllGatherDispatchMetadata(LocalDispatchMetadata):
    is_local_C: torch.Tensor  # noqa: N815


def _gather_copies(tokens_MD: torch.Tensor, token_indices_C: torch.Tensor) -> torch.Tensor:
    return tokens_MD.index_select(0, token_indices_C)


def _sum_copies(rows_CD: torch.Tensor, token_indices_C: torch.Tensor, num_tokens: int) -> torch.Tensor:
    sum_MD = rows_CD.new_zeros(num_tokens, rows_CD.shape[-1], dtype=torch.promote_types(rows_CD.dtype, torch.float32))
    return sum_MD.index_add_(0, token_indices_C, rows_CD.to(sum_MD.dtype)).to(rows_CD.dtype)


class _GatherCopies(torch.autograd.Function):
    """The buffer's routed copies of the tokens. The backward sums each token's copies in fp32, which autograd's own
    index_select backward (an index_add in the grad's dtype, bf16) would not."""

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
    """The adjoint of _GatherCopies: the buffer rows summed per token, and each row's grad gathered from its token."""

    @staticmethod
    def forward(ctx, rows_CD, token_indices_C, num_tokens):
        ctx.save_for_backward(token_indices_C)
        return _sum_copies(rows_CD, token_indices_C, num_tokens)

    @staticmethod
    def backward(ctx, grad_MD):
        (token_indices_C,) = ctx.saved_tensors
        return _gather_copies(grad_MD, token_indices_C), None, None


class AllGatherTokenDispatcher(BaseEPTokenDispatcher):
    """Expert parallelism whose shapes never depend on the routing, for fullgraph static-shape compiles (TPU).

    Dispatch all-gathers every EP rank's tokens and routing; each rank sorts all ep*T*K routed rows so the rows of
    its own experts come first, in expert order, and keeps the first C as its buffer. Combine scatter-adds the
    weighted buffer rows onto all ep*T tokens and reduce-scatters them home, so its cost follows C, not ep*T*K.
    All-gather and reduce-scatter are each other's backward, and so are the copy gather and the scatter-add.
    By default C = ep*T*K, the worst case (every row on one rank), and no token is dropped; capacity_factor caps C
    and drops the deepest rows of the most loaded experts (_buffer_order).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseEPTokenDispatcher.Config):
        # buffer rows per EP rank as a multiple of that rank's own T*K routed rows; None: every routed row of every rank
        capacity_factor: float | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.capacity_factor = config.capacity_factor

    def dispatch(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, AllGatherDispatchMetadata]:
        del num_local_tokens_per_expert_E  # counted from the gathered routing instead
        routed_input_CD, num_tokens_per_local_expert_e, token_indices_C, scores_C, is_local_C = remat.region(
            self._dispatch,
            self.remat_region_name("dispatch"),
            recompute=self.remat_should_recompute("dispatch"),
        )(x_TD, topk_scores_TK, topk_expert_ids_TK)
        # RoutedExperts.forward reads the counts with bare ops
        remat.recompute_needs_tensor(num_tokens_per_local_expert_e)
        metadata = AllGatherDispatchMetadata(
            token_indices_experts_sorted_N=token_indices_C,
            topk_scores_experts_sorted_N=scores_C,
            is_local_C=is_local_C,
        )
        return routed_input_CD, num_tokens_per_local_expert_e, metadata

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
        order_C = self._buffer_order(sort_ids_N, num_local_experts, x_TD.shape[0], ep_mesh.size())
        experts_e = torch.arange(num_local_experts, dtype=torch.int32, device=sort_ids_N.device)
        num_tokens_per_local_expert_e = (sort_ids_N[order_C].unsqueeze(1) == experts_e).sum(0, dtype=torch.int32)

        token_indices_C = order_C // self.top_k
        is_local_C = is_local_unsorted_N[order_C].unsqueeze(1)
        copies_CD = _GatherCopies.apply(x_all_TD, token_indices_C)
        # torch_tpu's grouped GEMM leaves the rows past the last offset (and their input grads) unmasked
        routed_input_CD = torch.where(is_local_C, copies_CD, 0)
        return (
            routed_input_CD,
            num_tokens_per_local_expert_e,
            token_indices_C,
            scores_all_TK.view(-1)[order_C],
            is_local_C,
        )

    def _buffer_order(
        self, sort_ids_N: torch.Tensor, num_local_experts: int, tokens_per_rank: int, ep_size: int
    ) -> torch.Tensor:
        """The routed rows kept in the buffer, in expert order. Within an expert, rows go by the token's position in
        its rank's microbatch, so the trailing padding comes last. Past the capacity, every expert keeps rows up to
        the same depth: the most loaded experts lose their deepest rows, padding first."""
        num_rows = sort_ids_N.shape[0]
        positions_N = torch.arange(num_rows, dtype=torch.int32, device=sort_ids_N.device)
        # flat (rank, token, k) indices ordered by (token, rank, k)
        by_position_N = positions_N.view(ep_size, tokens_per_rank, self.top_k).transpose(0, 1).reshape(-1)
        order_N = by_position_N[torch.argsort(sort_ids_N[by_position_N], stable=True)]
        capacity = self._capacity(tokens_per_rank, ep_size)
        if capacity == num_rows:
            return order_N

        sorted_ids_N = sort_ids_N[order_N]
        keys_k = torch.arange(num_local_experts + 1, dtype=torch.int32, device=sort_ids_N.device)
        rows_per_key_k = (sorted_ids_N.unsqueeze(1) == keys_k).sum(0, dtype=torch.int32)
        depth_N = positions_N - (rows_per_key_k.cumsum(0, dtype=torch.int32) - rows_per_key_k)[sorted_ids_N]
        # other ranks' rows go last; they are masked anyway
        depth_N = torch.where(sorted_ids_N < num_local_experts, depth_N, num_rows)
        kept_C = torch.argsort(depth_N, stable=True)[:capacity]
        return order_N[torch.sort(kept_C).values]

    def _capacity(self, tokens_per_rank: int, ep_size: int) -> int:
        routed_rows = tokens_per_rank * self.top_k
        if self.capacity_factor is None:
            return ep_size * routed_rows
        return min(math.ceil(self.capacity_factor * routed_rows), ep_size * routed_rows)

    def combine(
        self, routed_output_CD: torch.Tensor, metadata: AllGatherDispatchMetadata, x_TD: torch.Tensor
    ) -> torch.Tensor:
        return remat.region(
            self._combine,
            self.remat_region_name("combine"),
            recompute=self.remat_should_recompute("combine"),
        )(
            routed_output_CD,
            metadata.topk_scores_experts_sorted_N,
            metadata.token_indices_experts_sorted_N,
            metadata.is_local_C,
            x_TD.shape[0] * self.ep_mesh.size(),
        )

    def _combine(
        self,
        routed_output_CD: torch.Tensor,
        scores_C: torch.Tensor,
        token_indices_C: torch.Tensor,
        is_local_C: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        # masked before the scores multiply, so the rows' unmasked NaNs reach no score gradient
        routed_output_CD = torch.where(is_local_C, routed_output_CD, 0)
        weighted_CD = (routed_output_CD * scores_C.reshape(-1, 1).to(torch.float32)).to(routed_output_CD.dtype)
        out_all_TD = _SumCopies.apply(weighted_CD, token_indices_C, num_tokens)
        return funcol.reduce_scatter_tensor_autograd(out_all_TD, "sum", 0, self.ep_mesh)
