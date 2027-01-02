"""Qwen3.8-Next full-attention layer: QSA indexer + sparse attention.

Each full-attention layer keeps ``indexer_budget`` key tokens per query and attends
only those.
"""

from collections import deque

import torch
from megatron.core.parallel_state import get_tensor_model_parallel_group, get_tensor_model_parallel_world_size
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.tensor_parallel.random import is_checkpointing
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from miles.kernels.attention.qsa import qsa_block_sparse_attention, qsa_sparse_attention
from miles.kernels.quant.fake_quant import fake_quant_compressed_kv
from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import PackedBlockLayout, Qwen38NextQSAIndexer, packed_positions


class Qwen38NextQSACoreAttention(MegatronModule):
    """Core attention restricted to the indexer's selection."""

    def __init__(self, config, layer_number: int, owner):
        super().__init__(config)
        self.layer_number = layer_number
        object.__setattr__(self, "_owner", owner)
        self.softmax_scale = config.kv_channels**-0.5
        self.kv_fp4_quant = config.qwen3_8_next_kv_fp4_quant

    def forward(self, query: Tensor, key: Tensor, value: Tensor, attention_mask=None, **kwargs):
        if self.kv_fp4_quant:
            key = fake_quant_compressed_kv(key)
            value = fake_quant_compressed_kv(value)
        selection = getattr(
            self._owner, "_qsa_selection", None
        )  # config-access-exempt: the owner attaches sparse-attention state only during its forward
        if selection is None:
            raise RuntimeError(
                "QSA core attention ran with no selection published. "
                "Qwen38NextAttention.forward sets it before delegating; reaching here "
                "means core_attention was called out of band."
            )
        block_form = getattr(
            self._owner, "_qsa_block_form", None
        )  # config-access-exempt: the owner attaches sparse-attention state only during its forward
        if query.dim() == 3:
            if block_form is not None:
                sel_bitmap, lo, hi, blk_base, tok_base, block_first, block_last, blk = block_form
                return qsa_block_sparse_attention(
                    query,
                    key,
                    value,
                    sel_bitmap,
                    lo,
                    hi,
                    blk_base,
                    tok_base,
                    block_first,
                    block_last,
                    self.softmax_scale,
                    blk,
                ).reshape(query.shape[0], -1)
            return qsa_sparse_attention(query, key, value, selection, self.softmax_scale).reshape(query.shape[0], -1)

        if query.dim() != 4:
            raise RuntimeError(f"QSA core attention expected a 3D (thd) or 4D (sbhd) query, got {tuple(query.shape)}")

        s, b, hq, d = query.shape
        out = [
            qsa_sparse_attention(query[:, i], key[:, i], value[:, i], selection, self.softmax_scale) for i in range(b)
        ]
        return torch.stack(out, dim=1).reshape(s, b, hq * d)


class Qwen38NextAttention(SelfAttention):
    """Megatron self-attention whose key set is chosen by a QSA indexer."""

    def __init__(self, config, submodules, layer_number=1, *args, **kwargs):
        super().__init__(config, submodules, layer_number, *args, **kwargs)
        if self.checkpoint_core_attention:
            # the selection is cleared after forward, so a backward-time core_attn recompute would find none
            raise NotImplementedError(
                "Qwen3.8-Next QSA does not support selective core_attn recompute; "
                "use full recompute or drop core_attn from --recompute-modules"
            )
        if config.rotary_interleaved:
            raise NotImplementedError("the QSA indexer mirrors sglang's neox RoPE; rotary_interleaved is unsupported")
        self.indexer = Qwen38NextQSAIndexer(config, layer_number=layer_number)
        self.compress_ratio = config.qwen3_8_next_indexer_compress_ratio
        self.core_attention = Qwen38NextQSACoreAttention(config, layer_number, owner=self)
        self._qsa_selection = None
        self._qsa_block_form = None
        self._qsa_recompute_fifo: deque[tuple[Tensor, tuple]] = deque()

    def forward(self, hidden_states: Tensor, *args, **kwargs):
        packed = kwargs.get("packed_seq_params")
        ckpt = bool(is_checkpointing())
        is_recompute = ckpt and torch.is_grad_enabled()
        is_ckpt_orig = ckpt and not torch.is_grad_enabled()

        if is_recompute and self._qsa_recompute_fifo:
            self._qsa_selection, self._qsa_block_form = self._qsa_recompute_fifo.popleft()
            self._qsa_cu_seqlens = (
                getattr(
                    packed, "cu_seqlens_q", None
                )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
                if packed is not None
                else None
            )
            try:
                return super().forward(hidden_states, *args, **kwargs)
            finally:
                self._qsa_selection = None
                self._qsa_cu_seqlens = None
                self._qsa_block_form = None

        indexer_states = hidden_states
        if getattr(
            self.config, "sequence_parallel", False
        ):  # config-access-exempt: model configs may omit sequence_parallel
            if get_tensor_model_parallel_world_size() > 1:
                with torch.no_grad():
                    indexer_states = gather_from_sequence_parallel_region(
                        hidden_states,
                        tensor_parallel_output_grad=False,
                        group=get_tensor_model_parallel_group(),
                    )
        seq = indexer_states.shape[0]
        if packed is not None:
            cu = getattr(
                packed, "cu_seqlens_q", None
            )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
            if cu is None:
                raise NotImplementedError(
                    "packed_seq_params without cu_seqlens_q: QSA needs the sequence "
                    "boundaries to place positions and to keep attention inside a "
                    "document."
                )
            self._qsa_cu_seqlens = cu
            positions = packed_positions(cu, seq)
        else:
            self._qsa_cu_seqlens = None
            positions = torch.arange(seq, device=hidden_states.device)
        rotary_pos_emb = kwargs.get("rotary_pos_emb")
        if rotary_pos_emb is None:
            raise RuntimeError("the QSA indexer reuses the attention RoPE, but no rotary_pos_emb was passed")
        with torch.no_grad():
            selection = self.indexer(indexer_states[:, 0], positions, rotary_pos_emb, cu_seqlens=self._qsa_cu_seqlens)
            seq_start = torch.arange(seq, device=positions.device) - positions
            r = self.compress_ratio
            tail_in_seq = (positions + 1) // r * r
            offs = torch.arange(r, device=positions.device)
            tail_pos = tail_in_seq.unsqueeze(1) + offs.unsqueeze(0)  # in-seq
            tail_idx = seq_start.unsqueeze(1) + tail_pos  # pack index
            tail_idx = torch.where(
                tail_pos <= positions.unsqueeze(1),
                tail_idx,
                torch.full_like(tail_idx, -1),
            )
            merged = torch.cat([selection, tail_idx.to(selection.dtype)], dim=1)
            pack_pos = torch.arange(seq, device=positions.device).unsqueeze(1)
            seg_lo = seq_start.unsqueeze(1)
            ok = (merged >= seg_lo) & (merged <= pack_pos) & (merged >= 0)
            self._qsa_selection = torch.where(ok, merged, torch.full_like(merged, -1))
            self._qsa_block_form = self._publish_block_form(self._qsa_selection, positions, seq_start, seq)
            if is_ckpt_orig:
                self._qsa_recompute_fifo.append((self._qsa_selection, self._qsa_block_form))
        try:
            return super().forward(hidden_states, *args, **kwargs)
        finally:
            self._qsa_selection = None
            self._qsa_cu_seqlens = None
            self._qsa_block_form = None

    def _publish_block_form(self, selection: Tensor, positions: Tensor, seq_start: Tensor, seq: int):
        """Selection rows -> the block form the tensor-core kernel consumes.

        Block ids come from the indexer's per-sequence grid (``PackedBlockLayout``); a
        ceil(seq_start / ratio) base collides across sequences for some lengths.
        """
        ratio = self.compress_ratio
        cu = self._qsa_cu_seqlens
        if cu is None or cu.numel() <= 2:
            cu = torch.tensor([0, seq], device=selection.device)
        layout = PackedBlockLayout(cu, positions, ratio)
        blk_base = layout.token_block_start.to(torch.int32)
        tok_base = layout.token_start.to(torch.int32)
        num_blocks = layout.num_blocks

        sel_bitmap = torch.zeros(seq, num_blocks, dtype=torch.uint8, device=selection.device)
        valid = selection >= 0
        if bool(valid.any()):
            rows = torch.arange(seq, device=selection.device).unsqueeze(1).expand_as(selection)
            blk = blk_base.unsqueeze(1).long() + (selection - tok_base.unsqueeze(1)).div(ratio, rounding_mode="floor")
            sel_bitmap[rows[valid], blk[valid].long().clamp_(0, num_blocks - 1)] = 1
        lo = tok_base
        hi = (positions + seq_start).to(torch.int32)
        block_first = layout.block_first_token.to(torch.int32)
        block_last = layout.block_last_token.to(torch.int32)
        return sel_bitmap, lo, hi, blk_base, tok_base, block_first, block_last, ratio
