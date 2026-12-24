"""DSA attention for GLM LoopLM slots.

Outside the later cycles a slot is a GLM-5 DSA layer: a "full" layer runs the indexer, a "shared"
layer reuses the top-k of the "full" layer before it (``reference.topk_sources``). A later-cycle slot runs no indexer and attends, in one
softmax, over two KV banks: the paired first-cycle slot's KV at the top-k that slot used, and its
own KV over the last ``loop_swa_window`` positions. A token inside both appears twice.
"""

import torch
from megatron.core import parallel_state
from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region

from miles.kernels.attention.dsa import sparse_attention
from miles_plugins.models.glm5.glm5 import _INDEXER_SUBMODULE_NAMES, DSAMLASelfAttention
from miles_plugins.models.glm_loop.loop_region import GlmLoopRegion, loop_state, window_indices


class GlmLoopDSASelfAttention(DSAMLASelfAttention):
    def __init__(self, *args, loop_region: GlmLoopRegion, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.index_share, "GLM LoopLM shares top-k through its loop state, not index_topk_freq"
        self.loop_region = loop_region
        self.index_topk = loop_region.index_topk
        # Only first-run layers are built, so the layer number is the slot.
        self.skip_topk = loop_region.indexer_types[self.layer_number - 1] == "shared"
        for name in _INDEXER_SUBMODULE_NAMES:
            if self.skip_topk:
                # "shared" layers carry no indexer weights in the checkpoint.
                delattr(self, name)
            else:
                # The indexer selects its top-k without a gradient and has no auxiliary loss, so nothing trains
                # it; frozen, it also stays out of DDP's buckets and the optimizer's weight decay.
                self.get_submodule(name).requires_grad_(False)

    def _topk_indices(self, index_query, index_key, head_weights, packed_seq_params):
        state = loop_state(packed_seq_params)
        offset = self.loop_region.later_cycle_offset(state.slot)
        if offset is not None:
            # A "full" layer's indexer projections were computed and are unused here; the top-k
            # scoring, which is the expensive part, is not run.
            return state.topk[self.loop_region.layout.first_cycle_start + offset]

        if self.skip_topk:
            topk_indices = state.topk[self.loop_region.topk_source_slots[state.slot]]
        else:
            topk_indices = self._select_topk(index_query, index_key, head_weights, packed_seq_params)
        # Kept per slot, not as "the latest": activation recompute reruns the slots in reverse order.
        state.topk[state.slot] = topk_indices
        return topk_indices

    def _sparse_attention(self, q, kv, topk_indices, packed_seq_params):
        state = loop_state(packed_seq_params)
        offset = self.loop_region.first_cycle_offset(state.slot)
        if offset is not None:
            # Attend over the published tensor: the later cycles' gradient reaches this layer through it.
            kv = state.carried.publish(("kv", offset), kv)

        offset = self.loop_region.later_cycle_offset(state.slot)
        if offset is None:
            return super()._sparse_attention(q, kv, topk_indices, packed_seq_params)

        # Two banks in one softmax: rows [0, tokens) are the first cycle's KV, rows
        # [tokens, 2 * tokens) this run's own. The KV is the whole sequence, gathered over CP; the
        # queries are this CP rank's rows, as in GLM-5's top-k selection.
        tokens = kv.shape[0]
        own_rows = scatter_to_sequence_parallel_region(
            window_indices(packed_seq_params.cu_seqlens_q, tokens, self.loop_region.swa_window),
            group=parallel_state.get_context_parallel_group(),
        )
        return sparse_attention(
            q.unsqueeze(0),
            torch.cat([state.carried.consume(("kv", offset)), kv], dim=0).unsqueeze(0),
            torch.cat([topk_indices, own_rows], dim=-1).unsqueeze(0),
            self.softmax_scale,
            d_v=self.config.kv_lora_rank,
        ).squeeze(0)
