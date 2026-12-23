"""DSA attention for the layers of GLM LoopLM on torchtitan. CUDA only: it runs miles' DSA kernels.

A layer run outside the later cycles is glm_moe_dsa's layer. A loop layer run again in a later cycle gets the
first cycle's latent KV of the same layer and attends, in one softmax, over two banks: that KV at the top-k the
first cycle used, and its own KV over the last ``swa_window`` positions. A token inside both appears twice.

Under context parallelism both banks are gathered inside the inner attention: the first cycle hands on its KV
token-sharded, as every layer hands on its output.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from torchtitan.models.common.linear import maybe_gather_tp_input

from miles.backends.torchtitan_utils.models.glm_moe_dsa.attention import DSAMetadata, DSAMLAAttention
from miles_plugins.models.glm_loop.loop_region import window_indices


class GlmLoopDSAAttention(DSAMLAAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(DSAMLAAttention.Config):
        # how many of its own latest positions a later cycle attends over
        swa_window: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.swa_window = config.swa_window

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: DSAMetadata,
        positions: torch.Tensor | None = None,
        first_cycle_kv_TD: torch.Tensor | None = None,
    ):
        """Returns the attention output and this run's latent KV, [tokens, kv_lora_rank + qk_rope_head_dim].

        ``first_cycle_kv_TD`` is that KV from the first cycle's run of this layer; passing it is what makes this
        run a later cycle's. The first run hands its KV on with its graph: the later cycles' gradient reaches
        the layer through it.
        """
        x = maybe_gather_tp_input(self, x)
        q, kv_c_normed, k_shared_TR, q_lora = self._latents(x, positions)
        # A later cycle finds the first cycle's top-k for this layer on the metadata, so its indexer does not run.
        topk_TK = self._topk(x, q_lora, positions, attention_metadata)
        # The concatenations below read the kv_norm and rope outputs with bare ops.
        remat.recompute_needs_tensor(kv_c_normed, k_shared_TR)
        kv_TD = torch.cat([kv_c_normed, k_shared_TR], dim=-1)
        if first_cycle_kv_TD is not None:
            # Two banks: rows [0, tokens) are the first cycle's KV, rows [tokens, 2 * tokens) this run's own.
            with spmd.no_typecheck():
                own_rows = window_indices(
                    attention_metadata.cu_seqlens, attention_metadata.num_tokens, self.swa_window
                ).squeeze(1)
                topk_TK = torch.cat([topk_TK, own_rows[attention_metadata.query_rows]], dim=-1)
        return (
            self._attend(q, kv_c_normed, k_shared_TR, topk_TK, attention_metadata, earlier_bank_TD=first_cycle_kv_TD),
            kv_TD,
        )
