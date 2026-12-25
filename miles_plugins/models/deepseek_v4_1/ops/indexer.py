import functools
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_config import TransformerConfig

from miles.kernels.attention.dsa import indexer_logits_sbhd, score_rows
from miles.kernels.attention.dsa.topk import get_dsa_topk_fn, torch_dsa_topk
from miles.kernels.position.rope import apply_rotary_emb
from miles.kernels.quant.fake_quant import fake_quant_fp4
from miles.utils.replay_base import indexer_replay_manager
from miles_plugins.models.deepseek_v4.ops.norm import RMSNorm
from miles_plugins.models.deepseek_v4.ops.thd_utils import ThdLayout


def select_candidate_blocks(
    logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int, topk_fn=torch_dsa_topk
) -> torch.Tensor:
    """Return one flag per candidate block, including a possible partial last block."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = topk_fn(scores, min(topk_blocks, num_blocks))
    return torch.zeros_like(scores, dtype=torch.bool).scatter_add_(-1, top.clamp_min(0), top >= 0)


def _mask_candidate_blocks_(scores: torch.Tensor, keep: torch.Tensor, block_size: int) -> None:
    """Broadcast block flags over real keys without touching the scorer's row padding."""
    full, tail = divmod(scores.size(-1), block_size)
    if full:
        blocks = scores[..., : full * block_size].unflatten(-1, (full, block_size))
        blocks.masked_fill_(~keep[..., :full, None], -torch.inf)
    if tail:
        scores[..., -tail:].masked_fill_(~keep[..., full:], -torch.inf)


INDEXER_QUERY_CHUNK = int(os.environ.get("MILES_DSV41_INDEXER_QUERY_CHUNK", "8192"))

try:
    import deep_select
except ImportError:  # the torch path stays for images without it
    deep_select = None


@functools.lru_cache(maxsize=1)
def use_deep_select() -> bool:
    if deep_select is None or os.environ.get("MILES_DSV41_DEEP_SELECT", "1") != "1":
        return False
    # the package carries sm100a and sm103a cubins, so anything older keeps torch.topk
    return torch.cuda.get_device_capability()[0] >= 10


def indexer_select(
    q: torch.Tensor,
    index_k: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    candidates: torch.Tensor | None,
    *,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    topk: int,
    topk_fn,
    canonical_topk: bool,
    allow_deep_select: bool,
    query_chunk: int | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, seqlen = q.shape[:2]
    n_kv = index_k.size(1)
    k_t = index_k.transpose(0, 1).contiguous()
    deep_selecting = allow_deep_select and use_deep_select()
    clean_logits = not canonical_topk or deep_selecting or is_candidate_source
    if deep_selecting:
        # deep_select requires aligned score rows; the padded columns sit past every query's length
        align = deep_select.get_stride_requirement()[0] // 4
        pad_kv = -(-n_kv // align) * align - n_kv
        if pad_kv:
            k_t = torch.nn.functional.pad(k_t, (0, 0, 0, 0, 0, pad_kv))
    chunk = min(query_chunk, seqlen) if query_chunk else seqlen
    # Replay owns one tensor per layer-forward; only score computation is chunked.
    replay_idx = indexer_replay_manager.get_replay_indices(bsz * seqlen, topk)
    needs_topk = replay_idx is None or indexer_replay_manager.enable_check_replay_result
    idx_parts: list[torch.Tensor] = []
    cand_parts: list[torch.Tensor] = []
    for s in range(0, seqlen, chunk):
        e = min(s + chunk, seqlen)
        lens = compress_lens[s:e].to(torch.int32)
        row_starts = torch.zeros(e - s, dtype=torch.int32, device=q.device)
        scores = indexer_logits_sbhd(
            q[:, s:e].transpose(0, 1).contiguous(),
            k_t,
            weights[:, s:e].transpose(0, 1).float().contiguous(),
            row_starts,
            lens,
            clean_logits=clean_logits,
        )
        # with clean_logits, indexer_logits_sbhd wrote -inf outside [0, lens) for every query
        if is_candidate_source:
            cand = select_candidate_blocks(
                scores[..., :n_kv],
                lens.unsqueeze(-1),
                candidate_topk_blocks,
                candidate_block_size,
                # Canonical final selection needs aligned score rows and explicit row bounds.
                topk_fn=torch_dsa_topk if canonical_topk else topk_fn,
            )
            cand_parts.append(cand)
        elif uses_candidates:
            assert candidates is not None
            _mask_candidate_blocks_(scores[..., :n_kv], candidates[:, s:e], candidate_block_size)
        if not needs_topk:
            continue
        if deep_selecting:
            flat = score_rows(scores)
            row_end = lens.to(torch.int32).repeat(bsz)
            _, idx = deep_select.topk(
                flat,
                min(topk, n_kv),
                end=row_end,
                indices_type=torch.int64,
                return_value=False,
                idx_oob_fill_value=-1,
            )
            idx = idx.reshape(bsz, e - s, -1)
            if n_kv < topk:
                idx = torch.nn.functional.pad(idx, (0, topk - n_kv), value=-1)
            idx_parts.append(idx)
            continue
        if n_kv < topk:
            scores = torch.nn.functional.pad(scores, (0, topk - n_kv), value=-torch.inf)
        idx = topk_fn(score_rows(scores), topk, row_starts.repeat(bsz), lens.repeat(bsz))
        idx_parts.append(idx.reshape(bsz, e - s, topk))
    if needs_topk:
        idx = idx_parts[0] if len(idx_parts) == 1 else torch.cat(idx_parts, dim=1)
        idx = idx.reshape(bsz * seqlen, topk)
        indexer_replay_manager.record_indices(idx)
    if replay_idx is not None:
        if indexer_replay_manager.enable_check_replay_result:
            indexer_replay_manager.check_replay_indices(idx, replay_idx)
        idx = indexer_replay_manager.fill_replay_padding(replay_idx, max(n_kv, topk))
    idx = idx.reshape(bsz, seqlen, topk)
    # Replay fills all-padding rows with in-range ids; restore the compressed-key bounds.
    idx = torch.where(idx < compress_lens.unsqueeze(-1), idx, -1)
    if not canonical_topk:
        idx = idx.sort(dim=-1).values
    idx = idx.to(torch.int64)
    if is_candidate_source:
        candidates = cand_parts[0] if len(cand_parts) == 1 else torch.cat(cand_parts, dim=1)
    return idx, candidates


@dataclass(frozen=True)
class SegmentSpan:
    """One segment's share of this rank: its local rows and its sequence-major compressed keys."""

    row_start: int
    row_end: int
    key_start: int
    key_end: int


def segment_spans(thd: ThdLayout, *, ratio: int, seqlen_local: int) -> list[SegmentSpan]:
    """The segments this rank holds rows of, read off the host lengths so nothing syncs."""
    spans, start, key_start = [], 0, 0
    lo, hi = thd.global_start, thd.global_start + seqlen_local
    for n in thd.seq_lens:
        first, last = max(start, lo), min(start + n, hi)
        if first < last:
            spans.append(SegmentSpan(first - lo, last - lo, key_start, key_start + n // ratio))
        start += n
        key_start += n // ratio
    return spans


def indexer_select_segments(
    q: torch.Tensor,
    index_k: torch.Tensor,
    weights: torch.Tensor,
    compress_lens: torch.Tensor,
    candidates: torch.Tensor | None,
    spans: list[SegmentSpan],
    **select_kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``indexer_select`` over a THD-packed stream, one segment at a time.

    Each segment is scored against its own keys, as if it ran alone, so no pick lands in another
    sample and the candidate blocks start at the segment's first key. The picks come back as
    sequence-major key ids of the whole stream. Each mask column represents one block
    relative to the start of the segment, including its last partial block.

    Args:
        index_k: [b, n_kv, d] every compressed key of the stream, sequence-major
        compress_lens: [s] keys each row may see, counted from its segment's first key
    """
    bsz, seqlen = q.shape[:2]
    is_candidate_source = select_kwargs["is_candidate_source"]
    uses_candidates = select_kwargs["uses_candidates"]
    idx = torch.full((bsz, seqlen, select_kwargs["topk"]), -1, dtype=torch.int64, device=q.device)
    block_size = select_kwargs["candidate_block_size"]
    if is_candidate_source:
        max_keys = max(span.key_end - span.key_start for span in spans)
        width = (max_keys + block_size - 1) // block_size
        candidates = torch.zeros(bsz, seqlen, width, dtype=torch.bool, device=q.device)
    for span in spans:
        n_kv = span.key_end - span.key_start
        if n_kv == 0:
            continue  # shorter than the ratio: these rows keep the window alone
        rows = slice(span.row_start, span.row_end)
        blocks = (n_kv + block_size - 1) // block_size
        seg_idx, seg_candidates = indexer_select(
            q[:, rows],
            index_k[:, span.key_start : span.key_end],
            weights[:, rows],
            compress_lens[rows],
            candidates[:, rows, :blocks] if uses_candidates else None,
            **select_kwargs,
        )
        idx[:, rows] = torch.where(seg_idx >= 0, seg_idx + span.key_start, -1)
        if is_candidate_source:
            candidates[:, rows, :blocks] = seg_candidates
    return idx, candidates


def selection_spans(spans: list[SegmentSpan] | None) -> list[SegmentSpan] | None:
    """The segments a THD stream is selected over one at a time; None selects the whole stream at once.

    One indexer replay entry covers a micro-batch's rows, and hf_validate_args allows the replay under THD only at
    one sample per micro-batch, so its stream is that sample and the padding get_batch appends as a segment of its
    own. Selected as one stream the sample's rows pick the same keys: its segment starts at key 0, so its
    compressed lengths count from there either way.
    """
    if spans is None or not indexer_replay_manager.enabled or indexer_replay_manager.stage == "fallthrough":
        return spans
    if len(spans) > 2:
        raise NotImplementedError("DeepSeek-V4.1 indexer replay of a THD-packed stream: use --qkv-format bshd")
    return None


class DeepSeekV41Indexer(MegatronModule):
    def __init__(
        self,
        config: TransformerConfig,
        layer_id: int,
        head_dim: int,
        compress_ratio: int,
        owns_k: bool,
        is_candidate_source: bool,
        uses_candidates: bool,
    ):
        super().__init__(config=config)
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.owns_k = owns_k
        self.is_candidate_source = is_candidate_source
        self.uses_candidates = uses_candidates
        self.candidate_topk_blocks = config.v41_candidate_topk_blocks
        self.candidate_block_size = config.v41_candidate_block_size
        self.index_n_heads = config.dsa_indexer_n_heads
        self.index_head_dim = config.dsa_indexer_head_dim
        self.index_topk = config.dsa_indexer_topk
        self.topk_backend = config.miles_dsa_topk_backend
        self.rope_head_dim = config.qk_pos_emb_head_dim
        self.softmax_scale = self.index_head_dim**-0.5
        q_lora_rank = config.q_lora_rank if config.q_lora_rank is not None else config.hidden_size

        self.linear_wq_b = TELinear(
            q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.linear_weights_proj = TELinear(
            config.hidden_size,
            self.index_n_heads,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        if owns_k:
            self.linear_wk = nn.Linear(head_dim, self.index_head_dim, bias=False, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(self.index_head_dim, config.layernorm_epsilon)
            mark_keep_in_fp32(self.k_norm.weight)
        indexer_replay_manager.register_to_module(
            self, "indexer_replay", stream_idx=sorted(config.v41_index_source_layer_ids).index(layer_id)
        )

    @torch.no_grad()
    def index_keys(self, latent: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        k = self.k_norm(F.linear(latent, self.linear_wk.weight)).clone()
        apply_rotary_emb(k[..., -self.rope_head_dim :], freqs_cis)
        return fake_quant_fp4(k)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        index_k: torch.Tensor,
        freqs_cis: torch.Tensor,
        compress_lens: torch.Tensor,
        candidates: torch.Tensor | None,
        spans: list[SegmentSpan] | None = None,
    ):
        """``spans`` marks a THD-packed stream, scored one segment at a time; None for BSHD."""
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim
        q, _ = self.linear_wq_b(qr)
        q = q.view(bsz, seqlen, self.index_n_heads, self.index_head_dim).clone()
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        q = fake_quant_fp4(q)
        weights, _ = self.linear_weights_proj(x)
        weights = weights * (self.softmax_scale * self.index_n_heads**-0.5)

        options = dict(
            is_candidate_source=self.is_candidate_source,
            uses_candidates=self.uses_candidates,
            candidate_topk_blocks=self.candidate_topk_blocks,
            candidate_block_size=self.candidate_block_size,
            topk=self.index_topk,
            topk_fn=get_dsa_topk_fn(self.topk_backend),
            canonical_topk=self.topk_backend == "canonical",
            allow_deep_select=self.topk_backend == "torch"
            and (not indexer_replay_manager.enabled or indexer_replay_manager.stage == "fallthrough"),
            query_chunk=INDEXER_QUERY_CHUNK,
        )
        spans = selection_spans(spans)
        if spans is None:
            return indexer_select(q, index_k, weights, compress_lens, candidates, **options)
        return indexer_select_segments(q, index_k, weights, compress_lens, candidates, spans, **options)
