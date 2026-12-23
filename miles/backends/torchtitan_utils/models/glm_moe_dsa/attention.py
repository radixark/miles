"""DeepSeek sparse attention for GLM-5.2 / GLM-5.3 on torchtitan's MLA. CUDA only: it runs miles' DSA kernels.

A computing layer runs the indexer, a skip layer attends with the top-k of the computing layer before it.
Each microbatch's top-k lives on its attention metadata, so a physical layer's top-k is computed at most once
per forward: the computing layer writes it, and skip layers and activation recompute read it back.

Under context parallelism a rank holds a contiguous slice of the packed microbatch. Its queries stay local;
the latent keys and the indexer's keys are gathered from every rank inside the attention, so a top-k row
index addresses the whole microbatch and what the layers hand each other stays token-sharded.
"""

from dataclasses import dataclass, field, replace
from typing import Literal

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_remat as remat
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed.context_parallel import cp_all_gather_tensors
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import InnerAttention, MLAAttention
from torchtitan.models.common.attention.attention import create_varlen_metadata_for_document
from torchtitan.models.common.attention.cp_attention import CPInnerAttention
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.models.common.rope import RoPE
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention

from miles.backends.torchtitan_utils.routing_replay import IndexerReplayStream
from miles.backends.torchtitan_utils.w8a16 import effective_weight
from miles.kernels.attention.dsa import causal_ranges, sparse_attention
from miles_plugins.models.glm5.ops.indexer_topk import select_topk_blocked


@dataclass
class DSAMetadata:
    """One packed microbatch's DSA metadata, shared by every layer of its forward and recompute.

    ``cu_seqlens`` and every top-k row index address the whole packed microbatch, also on a context-parallel
    rank that runs only the queries of ``query_rows``.
    """

    cu_seqlens: torch.Tensor
    # key rows of the packed microbatch
    num_tokens: int
    # topk_source layer number -> [queries, index_topk] int32 key rows
    topk: dict[int, torch.Tensor] = field(default_factory=dict)
    # the rows this rank runs as queries: all of them without context parallelism
    query_rows: slice = slice(None)
    # the ranks holding the other rows; None without context parallelism
    cp_group: dist.ProcessGroup | None = None


def _rows_of_every_rank(rows_TD: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Token-sharded rows from every rank of ``group``, in token order, without a graph."""
    gathered = rows_TD.new_empty((group.size() * rows_TD.shape[0], *rows_TD.shape[1:]))
    dist.all_gather_into_tensor(gathered, rows_TD.contiguous(), group=group)
    return gathered


class LightningIndexer(Module, IndexerReplayStream):
    """A computing layer's indexer: picks each query's top-k key rows, without gradients.

    Under indexer replay its one top-k call per microbatch returns the rollout's rows instead; skip layers and
    activation recompute read those back from the metadata like its own.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        n_heads: int
        head_dim: int
        rope_head_dim: int
        topk: int
        # this layer's stream of the rollout's indexer top-k: the engine captures one per layer, by layer index
        replay_stream: int
        wq_b: Linear.Config
        wk: Linear.Config
        k_norm: LayerNorm.Config
        weights_proj: Linear.Config
        # exact top-k, ties at the k-th score broken toward the smaller key, as in the rollout
        topk_backend: str = "canonical"

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.rope_head_dim = config.rope_head_dim
        self.topk = config.topk
        self.topk_backend = config.topk_backend
        self.indexer_replay_stream = config.replay_stream
        self.wq_b = config.wq_b.build()
        self.wk = config.wk.build()
        self.k_norm = config.k_norm.build()
        self.weights_proj = config.weights_proj.build()
        self.head_weight_scale = (config.n_heads**-0.5) * (config.head_dim**-0.5)

    @torch.no_grad()
    @spmd.no_typecheck()
    def forward(
        self,
        x_TD: torch.Tensor,
        q_lora_TR: torch.Tensor,
        positions: torch.Tensor | None,
        metadata: DSAMetadata,
        rope: RoPE,
    ) -> torch.Tensor:
        num_tokens = x_TD.shape[0]
        query = self.wq_b(q_lora_TR).view(num_tokens, self.n_heads, self.head_dim)
        key = F.layer_norm(
            self.wk(x_TD).float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(query.dtype)
        # the checkpoint's indexer rotates its first rope_head_dim channels, in adjacent pairs like the attention
        nope_head_dim = self.head_dim - self.rope_head_dim
        q_pe, q_nope = query.split([self.rope_head_dim, nope_head_dim], dim=-1)
        k_pe, k_nope = key.split([self.rope_head_dim, nope_head_dim], dim=-1)
        q_pe, k_pe = rope(q_pe, k_pe.unsqueeze(1), positions)
        query = torch.cat([q_pe, q_nope], dim=-1)
        key = torch.cat([k_pe.squeeze(1), k_nope], dim=-1)
        if metadata.cp_group is not None:
            key = _rows_of_every_rank(key, metadata.cp_group)
        head_weights = F.linear(x_TD.float(), self.weights_proj.weight.float()) * self.head_weight_scale
        starts, ends = causal_ranges(metadata.cu_seqlens)
        rows = metadata.query_rows
        return select_topk_blocked(query, key, head_weights, starts[rows], ends[rows], self.topk, self.topk_backend)


def _sparse_mla(
    query_THD: torch.Tensor, key_TD: torch.Tensor, topk_TK: torch.Tensor, scale: float, latent_dim: int
) -> torch.Tensor:
    return sparse_attention(
        query_THD.unsqueeze(0),
        key_TD.unsqueeze(1).unsqueeze(0),
        topk_TK.unsqueeze(1).unsqueeze(0),
        scale,
        d_v=latent_dim,
    ).squeeze(0)


class DSAInnerAttention(MLAAttention):
    """Absorbed sparse MLA over the selected key rows. Owns ``wkv_b`` like torchtitan's MLA inner attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(MLAAttention.Config):
        # the sparse kernel takes the latent keys directly; there is no materialized-K/V backend
        inner_attention: InnerAttention.Config | None = None

        @property
        def is_full_attention(self) -> bool:
            return False

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> DSAMetadata:
            varlen = create_varlen_metadata_for_document(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )
            return DSAMetadata(cu_seqlens=varlen.cu_seq_q, num_tokens=positions.shape[0])

    def __init__(self, config: Config) -> None:
        InnerAttention.__init__(self)
        self.wkv_b = config.wkv_b.build()
        self.packed_kv_head_dim = config.packed_kv_head_dim

    def rows_of_every_rank(self, *rows_TD: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Each of ``rows_TD`` as the key rows a top-k row index addresses: itself without context parallelism."""
        return rows_TD

    def forward(
        self,
        q_THK: torch.Tensor,
        kv_c_normed_TL: torch.Tensor,
        k_shared_TR: torch.Tensor,
        *,
        attention_metadata: DSAMetadata,
        scale: float,
        topk_TK: torch.Tensor,
        earlier_bank_TD: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``earlier_bank_TD`` is a second bank of latent keys, [tokens, latent + rope]: its rows come first, so
        ``topk_TK`` addresses it with [0, tokens) and this run's keys with [tokens, 2 * tokens)."""
        del attention_metadata
        num_heads = q_THK.shape[1]
        rope_dim = k_shared_TR.shape[-1]
        nope_dim = q_THK.shape[-1] - rope_dim
        latent_dim = kv_c_normed_TL.shape[-1]
        w_kc, w_vc = (
            effective_weight(self.wkv_b)
            .unflatten(0, (num_heads, self.packed_kv_head_dim))
            .split([nope_dim, self.packed_kv_head_dim - nope_dim], dim=1)
        )
        q_nope, q_pe = q_THK.split([nope_dim, rope_dim], dim=-1)
        query = torch.cat([torch.einsum("thn,hnl->thl", q_nope, w_kc), q_pe], dim=-1)
        key = torch.cat([kv_c_normed_TL, k_shared_TR], dim=-1)
        banks = self.rows_of_every_rank(*((key,) if earlier_bank_TD is None else (earlier_bank_TD, key)))
        key = banks[0]
        if len(banks) > 1:
            # The concatenation reads the banks with bare ops.
            remat.recompute_needs_tensor(*banks)
            key = torch.cat(banks, dim=0)
        out = remat.region(
            _sparse_mla,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(query, key, topk_TK, scale, latent_dim)
        # the value up-projection reads the attention output with bare ops
        remat.recompute_needs_tensor(out)
        return torch.einsum("thl,hvl->thv", out, w_vc)


class AllGatherKVDSAInnerAttention(CPInnerAttention[DSAMetadata, DSAMetadata], DSAInnerAttention):
    """DSAInnerAttention under context parallelism: this rank's queries over the latent keys of every rank."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config, DSAInnerAttention.Config):
        # dtype of the backward reduce-scatter of the gathered keys' gradient
        reduce_dtype: Literal["float32", "bfloat16"] = "float32"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.reduce_dtype = TORCH_DTYPE_MAP[config.reduce_dtype]

    @staticmethod
    def prepare_cp_metadata(attention_metadata: DSAMetadata, *, permutation: torch.Tensor | None) -> DSAMetadata:
        if permutation is not None:
            raise ValueError(
                "DSA under context parallelism takes contiguous shards: a top-k row index is a position in the "
                "packed microbatch. Leave context_parallel_load_balancer unset."
            )
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        if cp_group is None:
            raise RuntimeError("CP metadata preparation requires an active multi-rank CP mesh axis.")
        num_queries, remainder = divmod(attention_metadata.num_tokens, cp_group.size())
        if remainder:
            raise ValueError(
                f"a {attention_metadata.num_tokens}-token microbatch does not divide across {cp_group.size()} "
                "context-parallel ranks"
            )
        first_row = dist.get_rank(cp_group) * num_queries
        return replace(
            attention_metadata, topk={}, query_rows=slice(first_row, first_row + num_queries), cp_group=cp_group
        )

    def rows_of_every_rank(self, *rows_TD: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return remat.region(
            cp_all_gather_tensors,
            self.remat_region_name("cp_all_gather"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(rows_TD, reduce_dtype=self.reduce_dtype)


class DSAMLAAttention(DeepSeekMLAAttention):
    """DeepSeek-V3 MLA whose inner attention attends over the top-k of ``topk_source``."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekMLAAttention.Config):
        # 1-indexed layer number whose top-k this layer attends with; its own on a computing layer
        topk_source: int
        # computing layers only
        indexer: LightningIndexer.Config | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.topk_source = config.topk_source
        self.indexer = None if config.indexer is None else config.indexer.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: DSAMetadata,
        positions: torch.Tensor | None = None,
    ):
        x = maybe_gather_tp_input(self, x)
        q, kv_c_normed, k_shared_TR, q_lora = self._latents(x, positions)
        topk_TK = self._topk(x, q_lora, positions, attention_metadata)
        return self._attend(q, kv_c_normed, k_shared_TR, topk_TK, attention_metadata)

    def _latents(self, x: torch.Tensor, positions: torch.Tensor | None):
        """The absorbed queries, the latent keys (normed latent and rotated shared part), and the query latent."""
        num_tokens = x.shape[0]
        q_lora = self.wq_a(x)
        # q_norm reads the wq_a projection output with bare ops.
        remat.recompute_needs_tensor(q_lora)
        q_lora = self.q_norm(q_lora)
        q = self.wq_b(q_lora)
        with spmd.local():
            q = q.view(num_tokens, -1, self.qk_head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    q,
                    spmd.V,
                    spmd.PartitionSpec(("dp", "cp"), "tp", None),
                )

        kv = self.wkv_a(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # rope, the query concat, and kv_norm read the query and wkv_a projection outputs with bare ops.
        remat.recompute_needs_tensor(q, kv, k_pe)
        q, k_pe = self._apply_rope_to_q_and_k_pe(q, k_pe, positions)
        kv_c_normed = self.kv_norm(kv)
        with spmd.local():
            k_shared_TR = k_pe.squeeze(1)
        return q, kv_c_normed, k_shared_TR, q_lora

    def _attend(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_shared_TR: torch.Tensor,
        topk_TK: torch.Tensor,
        attention_metadata: DSAMetadata,
        earlier_bank_TD: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Each query over the key rows ``topk_TK`` names, projected out."""
        output = self.inner_attention(
            q,
            kv_c_normed,
            k_shared_TR,
            attention_metadata=attention_metadata,
            scale=self.softmax_scale,
            topk_TK=topk_TK,
            earlier_bank_TD=earlier_bank_TD,
        )
        # The copy below reads the MLA attention output with bare ops.
        remat.recompute_needs_tensor(output)
        return self.wo(output.contiguous().view(q.shape[0], -1))

    def _topk(
        self, x: torch.Tensor, q_lora: torch.Tensor, positions: torch.Tensor | None, metadata: DSAMetadata
    ) -> torch.Tensor:
        topk = metadata.topk.get(self.topk_source)
        if topk is None:
            if self.indexer is None:
                raise RuntimeError(
                    f"this layer attends with layer {self.topk_source}'s top-k, which has not run in this forward"
                )
            topk = self.indexer(x, q_lora, positions, metadata, self.rope)
            metadata.topk[self.topk_source] = topk
        return topk
