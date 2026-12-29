"""Trie-packed attention for the FSDP backend (CUDA only: it calls flash-attn).

A trie row stores the tokens that samples share once (``training_utils/data/trie_packing.py``). Each token's query
attends to its ancestors and itself. Full attention computes that in one FlashAttention 4 call over the row, keys in
place: its mask makes key ``p`` visible to query ``q`` iff ``p <= q < subtree_ends[p]``
(``TriePackedLayout.subtree_ends``), and lists of key tiles skip what the mask hides. The call runs over the row with
each chain moved to start on a key tile as its sample starts in standard packing (``AlignedRow``), so that FA4 sums
each query's keys in the tiles standard packing's call does. Sliding-window layers run
``flash_attn_varlen_func`` over the row cut into chains (``trie_chains``), each with the ancestor keys its window
reaches gathered ahead of its own, the causal diagonal aligned bottom-right (as it is for ``seqlen_q < seqlen_k``).
The function is registered with HF's ``AttentionInterface``, so it serves every architecture whose attention
dispatches through it; HF RoPE reads the row's logical ``position_ids``, so positions need nothing here.
"""

import dataclasses
import functools
import importlib
import itertools

import torch
from transformers import AttentionInterface, PretrainedConfig
from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

from miles.backends.fsdp_utils.adaptations.trie_gather import TrieChains, gather_rows, trie_chains
from miles.backends.fsdp_utils.adaptations.trie_linear_attention import TrieLinearSchedule
from miles.backends.training_utils.data.trie_packing import TriePackedLayout

TRIE_ATTENTION = "miles_trie"

# The --attn-implementation values trie attention runs on, and the module each takes flash_attn_varlen_func from for
# sliding-window layers. All three align the causal diagonal bottom-right and take FA2's keyword arguments. Full
# attention runs on FlashAttention 4 whichever is set: only it takes a mask function.
FLASH_ATTN_MODULES = {
    "flash_attention_2": "flash_attn",
    "flash_attention_3": "flash_attn_interface",
    "flash_attention_4": "flash_attn.cute",
}
_FLASH_ATTN_4 = FLASH_ATTN_MODULES["flash_attention_4"]
# FA4's tiles on H100 under block sparsity: 128 queries, and in the backward 128 keys up to head dim 128, 64 at head
# dim 256. These head dims are the ones its masked path was checked at against an fp64 reference; its backward is wrong
# at others, such as 16, 72 and 80 (flash_attn_4 4.0.0b37).
_QUERY_TILE = 128
_KEY_TILES = {32: 128, 64: 128, 96: 128, 128: 128, 256: 64}
# The forward's key tiles: the ones FA4's varlen forward takes on H100 at these head dims, and so standard packing's
# (80 at head dim 256), for the tiles of an AlignedRow to hold the keys standard packing's hold.
_FORWARD_KEY_TILES = {32: 128, 64: 128, 96: 128, 128: 128, 256: 80}
# Sliding layers attend over a window gather: only the ancestor keys the window reaches, far fewer than all of
# them under a long shared prefix. FA2 tiles each sequence's keys from its start (64 or 128 keys, by head dim),
# so starting each window gather on a logical position that is a multiple of 128 cuts the window into the same
# tiles as for an unpacked sample, and trie and standard packing round alike. FA3 and FA4 tile differently;
# there the extra keys are only masked out.
SLIDING_WINDOW_START_MULTIPLE = 128

# Layer types whose token mixing runs over a trie row; any other would mix across samples.
TRIE_LAYER_TYPES = frozenset(
    {
        "full_attention",
        "sliding_attention",
        "linear_attention",
    }
)
# Attention arguments trie attention does not pass on: attention sinks (gpt-oss) and logit soft-capping (Gemma 2).
_UNSUPPORTED_ATTENTION_KWARGS = ("s_aux", "softcap")


class TrieAttentionArgs:
    """One trie row's mask on the device, and the views of the row its layers' kernels build on first use, each once
    per row; passed to the model as ``miles_trie_attn_args``."""

    def __init__(self, layout: TriePackedLayout, device: torch.device) -> None:
        self.layout = layout
        self.device = device
        self.num_tokens = layout.num_tokens
        self._aligned: dict[int, AlignedRow] = {}
        self._windows: dict[int, TrieChains] = {}
        self._linear: TrieLinearSchedule | None = None

    def aligned(self, head_dim: int) -> "AlignedRow":
        """The row as full attention at ``head_dim`` runs it (``AlignedRow``), built once per head dim."""
        if head_dim not in self._aligned:
            self._aligned[head_dim] = _aligned_row(self.layout, head_dim, self.device)
        return self._aligned[head_dim]

    def window(self, window_left: int) -> TrieChains:
        """The row cut into chains for a sliding window reaching ``window_left`` keys back, each with the keys the
        window reaches (``trie_chains``), built once per window size."""
        if window_left not in self._windows:
            chains = trie_chains(self.layout.positions, window_left, SLIDING_WINDOW_START_MULTIPLE)
            self._windows[window_left] = chains.to(self.device)
        return self._windows[window_left]

    def linear(self) -> TrieLinearSchedule:
        """The convolution and recurrence schedule of the row's linear-attention layers, built on the first one's
        call."""
        if self._linear is None:
            self._linear = TrieLinearSchedule(self.layout, self.device)
        return self._linear


@dataclasses.dataclass(frozen=True)
class AlignedRow:
    """A trie row as full attention runs it. Each chain (a run of rows one position apart, as ``trie_chains`` cuts
    the row; one per leaf of the trie) is moved to start at a row offset congruent to its first position modulo the
    forward key tile, as every sample starts at position 0 in standard packing. Each query's keys then fill the tiles
    they fill there, so FA4 sums them alike but for the tile that straddles a fork, part in the parent's chain and part
    in the child's. Pad rows between chains are keys no other query sees, and their outputs are dropped: at most a
    tile per chain."""

    index: torch.Tensor  # each row's place in the aligned row
    subtree_ends: torch.Tensor  # the aligned row's mask (as TriePackedLayout.subtree_ends), padded by a key tile
    num_tokens: int
    forward_tiles: tuple  # FA4's block-sparse lists (_tile_lists) on the forward's key tile
    backward_tiles: tuple  # and on the backward's


def _aligned_row(layout: TriePackedLayout, head_dim: int, device: torch.device) -> AlignedRow:
    """``layout``'s ``AlignedRow`` for full attention at ``head_dim``."""
    positions = layout.positions
    rows, tile = positions.numel(), _FORWARD_KEY_TILES[head_dim]
    starts = [0, *((positions[1:] != positions[:-1] + 1).nonzero().squeeze(1) + 1).tolist(), rows]
    index = torch.empty(rows, dtype=torch.long)
    cursor = 0
    for start, end in itertools.pairwise(starts):  # each chain, after its pad rows
        cursor += (int(positions[start]) - cursor) % tile
        index[start:end] = torch.arange(cursor, cursor + end - start)
        cursor += end - start
    subtree_ends = torch.arange(1, cursor + 1, dtype=torch.int32)  # a pad key: seen by its own query alone
    subtree_ends[index] = (index[layout.subtree_ends.long() - 1] + 1).int()
    subtree_ends = subtree_ends.to(device)
    forward_tiles, _ = _tile_lists(subtree_ends, tile)
    _, backward_tiles = _tile_lists(subtree_ends, _KEY_TILES[head_dim])
    # the mask reads a key tile's tail past the row's last key
    padded = torch.nn.functional.pad(subtree_ends, (0, max(_FORWARD_KEY_TILES.values())))
    return AlignedRow(index.to(device), padded, cursor, forward_tiles, backward_tiles)


def _tile_lists(subtree_ends: torch.Tensor, key_tile: int) -> tuple:
    """FA4's block-sparse lists for the trie mask, forward and backward: per query tile, the key tiles it sees in full
    (no mask needed) and in part (masked); FA4 skips the rest.

    Key ``p`` sees the queries ``[p, subtree_ends[p])``, so a query tile ``[q0, q1)`` sees a key tile in part iff some
    key in it below ``q1`` reaches past ``q0``, and in full iff every key is at most ``q0`` and reaches ``q1``.
    """
    block_sparse_tensors = importlib.import_module("flash_attn.cute.block_sparsity").BlockSparseTensorsTorch
    num_tokens, device = subtree_ends.numel(), subtree_ends.device
    key_tile_count = -(-num_tokens // key_tile)
    padded = torch.full((key_tile_count * key_tile,), -1, dtype=torch.int64, device=device)
    padded[:num_tokens] = subtree_ends
    per_tile = padded.view(key_tile_count, key_tile)
    reach = per_tile.cummax(dim=1).values  # the furthest any key from the tile's first one up to this one reaches
    shortest = torch.where(per_tile >= 0, per_tile, num_tokens).min(dim=1).values
    query_starts = torch.arange(0, num_tokens, _QUERY_TILE, device=device)
    query_ends = (query_starts + _QUERY_TILE).clamp(max=num_tokens)
    key_starts = torch.arange(0, num_tokens, key_tile, device=device)
    key_ends = (key_starts + key_tile).clamp(max=num_tokens)
    last_key = (torch.minimum(key_ends[None, :], query_ends[:, None]) - 1 - key_starts[None, :]).clamp(min=0)
    seen = (key_starts[None, :] < query_ends[:, None]) & (reach.gather(1, last_key.T).T > query_starts[:, None])
    full = (key_ends[None, :] - 1 <= query_starts[:, None]) & (shortest[None, :] >= query_ends[:, None])

    def lists(tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per row of ``tiles``, the count of its true columns and those columns first, ascending."""
        order = torch.argsort((~tiles).to(torch.int8), dim=1, stable=True)
        return tiles.sum(dim=1, dtype=torch.int32)[None, None], order.to(torch.int32)[None, None].contiguous()

    tile_size = (_QUERY_TILE, key_tile)
    forward = block_sparse_tensors(*lists(seen & ~full), *lists(full), block_size=tile_size)
    backward = block_sparse_tensors(*lists((seen & ~full).T), *lists(full.T), block_size=tile_size)
    return forward, backward


@functools.cache
def _trie_mask():
    """FA4's mask function for a trie row: key ``p`` is visible to query ``q`` iff ``p <= q < subtree_ends[p]``,
    ``subtree_ends`` being its aux tensor."""
    cutlass = importlib.import_module("cutlass")
    cute = importlib.import_module("cutlass.cute")
    utils = importlib.import_module("flash_attn.cute.utils")

    @cute.jit
    def trie_mask(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        query, key = utils.ssa_to_scalar(q_idx), utils.ssa_to_scalar(kv_idx)
        return utils.scalar_to_ssa(key <= query and query < aux_tensors[0][key], cutlass.Boolean)

    return trie_mask


def _full_attention(query, key, value, trie: TrieAttentionArgs, scale: float | None) -> torch.Tensor:
    """One FA4 call over the row (``[T, H, D]`` tensors) laid out as its ``AlignedRow``, with the trie mask and its
    tile lists."""
    head_dim = query.size(-1)
    if head_dim not in _KEY_TILES:
        raise ValueError(f"trie-packed attention runs on head dims {sorted(_KEY_TILES)}, got {head_dim}")
    row = trie.aligned(head_dim)
    spread = [
        tensor.new_zeros(row.num_tokens, *tensor.shape[1:]).index_copy(0, row.index, tensor)
        for tensor in (query, key, value)
    ]
    output, _ = importlib.import_module(_FLASH_ATTN_4).flash_attn_func(
        *(tensor[None] for tensor in spread),
        softmax_scale=scale,
        mask_mod=_trie_mask(),
        aux_tensors=[row.subtree_ends],
        block_sparse_tensors=row.forward_tiles,
        block_sparse_tensors_bwd=row.backward_tiles,
    )
    return output[0].index_select(0, row.index)


def _layer_types(text_config: PretrainedConfig) -> tuple[str, ...]:
    return tuple(
        getattr(text_config, "layer_types", None) or ()
    )  # config-access-exempt: architectures without per-layer attention types omit layer_types


def validate_trie_model(text_config: PretrainedConfig) -> None:
    """Refuse, from its config, a model trie attention does not run over a trie row: a layer type other than full,
    sliding and GatedDeltaNet linear attention, hybrid/SSM architectures declared outside layer_types, or a sliding
    window no layer type names."""
    for field in ("layers_block_type", "hybrid_override_pattern", "mamba_num_heads", "ssm_state_size"):
        if getattr(
            text_config, field, None
        ):  # config-access-exempt: hybrid/SSM architectures declare non-attention layers via these fields
            raise ValueError(f"--trie-packing does not support hybrid/SSM models (config sets {field})")
    layer_types = _layer_types(text_config)
    if unsupported := sorted(set(layer_types) - TRIE_LAYER_TYPES):
        raise ValueError(f"--trie-packing does not implement layer types {unsupported}")
    window = getattr(
        text_config, "sliding_window", None
    )  # config-access-exempt: architectures without sliding-window attention omit sliding_window
    if window is not None and "sliding_attention" not in layer_types:
        # such models' layers pass it anyway (Mistral, Phi-3, StarCoder2), every layer then sliding: unverified
        raise ValueError(f"--trie-packing: sliding_window={window} is set, but no layer type is sliding_attention")
    if "linear_attention" in layer_types:
        _require_gated_deltanet(text_config)


def trie_attn_implementation(config: PretrainedConfig, tower_attn_implementation: str) -> str | dict[str, str]:
    """``attn_implementation`` for a trie-packed model: ``miles_trie`` for the language model, while other
    sub-models (a vision tower) keep ``tower_attn_implementation``, as their inputs are not the trie row."""
    towers = [key for key in config.sub_configs if key != "text_config"]
    if not towers:
        return TRIE_ATTENTION
    return {"": TRIE_ATTENTION, "text_config": TRIE_ATTENTION} | {key: tower_attn_implementation for key in towers}


def _require_gated_deltanet(text_config: PretrainedConfig) -> None:
    """Refuse linear attention other than GatedDeltaNet, the only one with a trie path."""
    size = getattr(
        text_config, "linear_conv_kernel_dim", None
    )  # config-access-exempt: only GatedDeltaNet configs name it
    if size is None:
        raise ValueError("--trie-packing has a trie path for GatedDeltaNet linear attention only")


def trie_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    flash_attn_module: str = FLASH_ATTN_MODULES["flash_attention_2"],
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """HF attention over one trie row: ``[1, H, T, D]`` inputs, ``[1, T, H, D]`` output; sliding-window layers on the
    ``flash_attn_varlen_func`` of ``flash_attn_module``."""
    trie: TrieAttentionArgs | None = kwargs.get("miles_trie_attn_args")
    # No fallback: attention over the row as one sequence would let samples attend to each other.
    if trie is None:
        raise ValueError(f"{TRIE_ATTENTION} attention needs the trie row passed as `miles_trie_attn_args`")
    if dropout:
        raise ValueError("trie-packed attention requires attention dropout 0")
    if unsupported := [name for name in _UNSUPPORTED_ATTENTION_KWARGS if kwargs.get(name) is not None]:
        raise ValueError(f"trie-packed attention does not implement {unsupported}")
    # flash-attn takes values of the queries' head dim: pad narrower ones (MLA) up to it and crop the output, as HF does
    value_head_dim = value.size(-1)
    if value_head_dim != query.size(-1):
        value = torch.nn.functional.pad(value, (0, query.size(-1) - value_head_dim))
    query, key, value = (tensor[0].transpose(0, 1) for tensor in (query, key, value))
    if sliding_window is None:
        output = _full_attention(query, key, value, trie, scaling)
    else:
        window = trie.window(sliding_window - 1)
        output = importlib.import_module(flash_attn_module).flash_attn_varlen_func(
            query,
            gather_rows(key, window.key_index),
            gather_rows(value, window.key_index),
            cu_seqlens_q=window.cu_seqlens_q,
            cu_seqlens_k=window.cu_seqlens_k,
            max_seqlen_q=window.max_seqlen_q,
            max_seqlen_k=window.max_seqlen_k,
            causal=True,
            window_size=(sliding_window - 1, 0),
            softmax_scale=scaling,
        )
        if isinstance(output, tuple):  # FA4 also returns the log-sum-exp
            output = output[0]
    return output[..., :value_head_dim].unsqueeze(0), None


def register_trie_attention(attn_implementation: str) -> None:
    """Make ``attn_implementation="miles_trie"`` resolve to ``trie_attention_forward`` on the flash-attn that
    ``attn_implementation`` names; registering again replaces it.

    Its mask is flash-attn's, which is no mask for an unpadded row: an implementation HF does not know
    would otherwise get a dense ``[T, T]`` mask built for every forward.
    """
    forward = functools.partial(trie_attention_forward, flash_attn_module=FLASH_ATTN_MODULES[attn_implementation])
    AttentionInterface.register(TRIE_ATTENTION, forward)
    AttentionMaskInterface.register(TRIE_ATTENTION, flash_attention_mask)
