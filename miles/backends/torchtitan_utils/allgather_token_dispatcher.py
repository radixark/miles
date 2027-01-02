import contextlib
import math
from dataclasses import dataclass

import torch
import torch.distributed._functional_collectives as funcol
import torch_remat as remat
from torchtitan.models.common.moe.token_dispatcher import BaseEPTokenDispatcher, LocalDispatchMetadata

# Module-level (not an nn.Module attribute) so torch.compile lifts it as a graph input instead of baking a constant.
_valid_tokens_T: torch.Tensor | None = None


@contextlib.contextmanager
def valid_token_mask(mask_T: torch.Tensor | None):
    """Set the current microbatch's local valid-token mask (True for real tokens, False for trailing padding)."""
    global _valid_tokens_T
    previous = _valid_tokens_T
    _valid_tokens_T = mask_T
    try:
        yield
    finally:
        _valid_tokens_T = previous


@dataclass(frozen=True, kw_only=True)
class AllGatherDispatchMetadata(LocalDispatchMetadata):
    is_local_C: torch.Tensor  # noqa: N815


def _gather_copies(tokens_MD: torch.Tensor, token_indices_C: torch.Tensor) -> torch.Tensor:
    return tokens_MD.index_select(0, token_indices_C)


def _sum_copies(
    rows_CD: torch.Tensor, token_indices_C: torch.Tensor, num_tokens: int, *, covers_every_token: bool
) -> torch.Tensor:
    """The buffer rows summed per token, in fp32; a token without a buffer row sums to zero."""
    out_dtype = rows_CD.dtype
    rows_CD = rows_CD.to(torch.promote_types(out_dtype, torch.float32))
    if not covers_every_token:
        # a capped buffer misses most tokens: one zero row each, so the scatter-add writes every row of the sum
        every_token_M = torch.arange(num_tokens, dtype=token_indices_C.dtype, device=token_indices_C.device)
        token_indices_C = torch.cat([token_indices_C, every_token_M])
        rows_CD = torch.cat([rows_CD, rows_CD.new_zeros(num_tokens, rows_CD.shape[-1])])
    sum_MD = rows_CD.new_zeros(num_tokens, rows_CD.shape[-1])
    return sum_MD.index_add_(0, token_indices_C, rows_CD).to(out_dtype)


class _GatherCopies(torch.autograd.Function):
    """The buffer's routed copies of the tokens. The backward sums each token's copies in fp32, which autograd's own
    index_select backward (an index_add in the grad's dtype, bf16) would not."""

    @staticmethod
    def forward(ctx, tokens_MD, token_indices_C, covers_every_token):
        ctx.save_for_backward(token_indices_C)
        ctx.num_tokens = tokens_MD.shape[0]
        ctx.covers_every_token = covers_every_token
        return _gather_copies(tokens_MD, token_indices_C)

    @staticmethod
    def backward(ctx, grad_CD):
        (token_indices_C,) = ctx.saved_tensors
        summed = _sum_copies(grad_CD, token_indices_C, ctx.num_tokens, covers_every_token=ctx.covers_every_token)
        return summed, None, None


class _SumCopies(torch.autograd.Function):
    """The adjoint of _GatherCopies: the buffer rows summed per token, and each row's grad gathered from its token."""

    @staticmethod
    def forward(ctx, rows_CD, token_indices_C, num_tokens, covers_every_token):
        ctx.save_for_backward(token_indices_C)
        return _sum_copies(rows_CD, token_indices_C, num_tokens, covers_every_token=covers_every_token)

    @staticmethod
    def backward(ctx, grad_MD):
        (token_indices_C,) = ctx.saved_tensors
        return _gather_copies(grad_MD, token_indices_C), None, None, None


class AllGatherTokenDispatcher(BaseEPTokenDispatcher):
    """Expert parallelism whose shapes never depend on the routing, for fullgraph static-shape compiles (TPU).

    Dispatch all-gathers every EP rank's tokens and routing; each rank sorts all ep*T*K routed rows so the rows of
    its own experts come first, in expert order, and keeps the first C as its buffer. Combine scatter-adds the
    weighted buffer rows onto all ep*T tokens and reduce-scatters them home, so its cost follows C, not ep*T*K.
    All-gather and reduce-scatter are each other's backward, and so are the copy gather and the scatter-add.
    By default C = ep*T*K, the worst case (every row on one rank), and no token is dropped; capacity_factor caps C
    and drops the rows of the latest positions (_buffer_order).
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
        # Pass the mask into remat.region so backward recomputation reuses this microbatch's mask.
        routed_input_CD, num_tokens_per_local_expert_e, token_indices_C, scores_C, is_local_C = remat.region(
            self._dispatch,
            self.remat_region_name("dispatch"),
            recompute=self.remat_should_recompute("dispatch"),
        )(x_TD, topk_scores_TK, topk_expert_ids_TK, _valid_tokens_T)
        # RoutedExperts.forward reads the counts with bare ops
        remat.recompute_needs_tensor(num_tokens_per_local_expert_e)
        metadata = AllGatherDispatchMetadata(
            token_indices_experts_sorted_N=token_indices_C,
            topk_scores_experts_sorted_N=scores_C,
            is_local_C=is_local_C,
        )
        return routed_input_CD, num_tokens_per_local_expert_e, metadata

    def _dispatch(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        valid_tokens_T: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        ep_mesh = self.ep_mesh
        num_local_experts = self.num_experts // ep_mesh.size()
        x_all_TD = funcol.all_gather_tensor_autograd(x_TD, 0, ep_mesh)
        scores_all_TK = funcol.all_gather_tensor_autograd(topk_scores_TK, 0, ep_mesh)
        expert_ids_all_N = funcol.all_gather_tensor(topk_expert_ids_TK.to(torch.int32), 0, ep_mesh).view(-1)

        is_valid_N = None
        if valid_tokens_T is not None and self._capacity(x_TD.shape[0], ep_mesh.size()) < expert_ids_all_N.shape[0]:
            valid_all_T = funcol.all_gather_tensor(valid_tokens_T.to(torch.int32), 0, ep_mesh)
            is_valid_N = valid_all_T.unsqueeze(1).expand(-1, self.top_k).reshape(-1).to(torch.bool)

        # other ranks' experts sort after this rank's, as id num_local_experts
        local_ids_N = expert_ids_all_N - ep_mesh.get_local_rank() * num_local_experts
        is_local_unsorted_N = (local_ids_N >= 0) & (local_ids_N < num_local_experts)
        sort_ids_N = torch.where(is_local_unsorted_N, local_ids_N, num_local_experts)
        order_C = self._buffer_order(sort_ids_N, num_local_experts, x_TD.shape[0], ep_mesh.size(), is_valid_N)
        experts_e = torch.arange(num_local_experts, dtype=torch.int32, device=sort_ids_N.device)
        num_tokens_per_local_expert_e = (sort_ids_N[order_C].unsqueeze(1) == experts_e).sum(0, dtype=torch.int32)

        token_indices_C = order_C // self.top_k
        is_local_C = is_local_unsorted_N[order_C].unsqueeze(1)
        # an uncapped buffer holds every routed row, so every token has a row in it
        copies_CD = _GatherCopies.apply(x_all_TD, token_indices_C, order_C.shape[0] == expert_ids_all_N.shape[0])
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
        self,
        sort_ids_N: torch.Tensor,
        num_local_experts: int,
        tokens_per_rank: int,
        ep_size: int,
        is_valid_N: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The routed rows kept in the buffer, in expert order. Past the capacity the buffer keeps this rank's real
        rows of the earliest local positions per rank (ties by rank, then k), and ranks every rank's padding rows
        after every real row so a short rank's padding never evicts a long rank's real tokens."""
        num_rows = sort_ids_N.shape[0]
        capacity = self._capacity(tokens_per_rank, ep_size)
        if capacity == num_rows:
            return torch.argsort(sort_ids_N, stable=True).to(torch.int32)
        rows_N = torch.arange(num_rows, dtype=torch.int32, device=sort_ids_N.device)
        rank_N, k_N = rows_N // (tokens_per_rank * self.top_k), rows_N % self.top_k
        token_N = rows_N // self.top_k % tokens_per_rank
        # the (token, rank, k) position; pad rows after every real row across ranks; other ranks' rows last
        key_N = (token_N * ep_size + rank_N) * self.top_k + k_N
        if is_valid_N is not None:
            key_N = torch.where(is_valid_N, key_N, key_N + num_rows)
        key_N = torch.where(sort_ids_N == num_local_experts, key_N + 2 * num_rows, key_N)
        kept_C = torch.argsort(key_N)[:capacity].to(torch.int32)
        return kept_C[torch.argsort(sort_ids_N[kept_C], stable=True)]

    def _capacity(self, tokens_per_rank: int, ep_size: int) -> int:
        routed_rows = tokens_per_rank * self.top_k
        if self.capacity_factor is None or self.capacity_factor >= ep_size:
            return ep_size * routed_rows
        return math.ceil(self.capacity_factor * routed_rows)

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
        covers_every_token = token_indices_C.shape[0] == num_tokens * self.top_k
        out_all_TD = _SumCopies.apply(weighted_CD, token_indices_C, num_tokens, covers_every_token)
        return funcol.reduce_scatter_tensor_autograd(out_all_TD, "sum", 0, self.ep_mesh)
