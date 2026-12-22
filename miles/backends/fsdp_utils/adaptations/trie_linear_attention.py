"""Trie-packed GatedDeltaNet (Qwen3.5, Qwen3-Next) for the FSDP backend (CUDA only: it calls causal_conv1d and
fla's gated delta rule).

A recurrent layer's state at a token depends only on the tokens before it on its path, and a child segment
continues its parent's last token. So over a trie row:

- the short causal convolution is a sliding window: each chain of the row (``trie_chains``) gathers its last
  ``kernel_size - 1`` ancestor inputs ahead of its own, runs the convolution with a reset per chain, and keeps
  its own rows;
- the recurrence runs level by level through the tree of segments, the row cut where its state is handed on
  (``_segments``), one call per level; each segment's run starts from the final state of the run before it on
  its path, or from zero at the path's start. A shared state's gradient sums over its children through autograd.

The delta rule's forward matches standard packing's bit for bit when both run the same kernel configurations and
neither runs FlashQLA's intra-card context parallel (FlashQLA is fla's backend on SM90 and SM10x; the trie never runs
it, see ``_delta_rule_kernel``). fla autotunes its in-kernel L2 norm of q and k on each call's size, and some of its
configurations round differently, so the trie's calls and standard packing's can differ in the last bit. The
delta rule's kernels cut each sequence into chunks of ``DELTA_RULE_CHUNK`` tokens from its start, so a segment's run
starts on that grid of its path: its children recompute the parent's tokens after its last grid point (fewer than a
chunk), each from the same state.

transformers' GatedDeltaNet calls its kernels as module-level functions of its modeling module and hands them
the model's ``**kwargs``; ``install_trie_linear_attention`` wraps those names (``_GATED_DELTA_NET_KERNELS``) so a
call carrying ``miles_trie_attn_args`` takes this path and every other call runs the kernel it wrapped.
"""

import functools
import importlib
import itertools
import os
import sys
from dataclasses import dataclass

import torch

from miles.backends.fsdp_utils.adaptations.trie_gather import gather_rows, trie_chains
from miles.backends.training_utils.data.trie_packing import TriePackedLayout

# The chunk length of fla's chunk_gated_delta_rule, and of FlashQLA's on the SM90 and SM10x GPUs fla runs it on.
DELTA_RULE_CHUNK = 64


@dataclass(frozen=True)
class TrieLevel:
    """The runs of the segments at one depth of the segment tree, which run as one batch.

    A segment's run starts at the last multiple of ``DELTA_RULE_CHUNK`` at or before the segment's start on its
    path, and, if the segment has children, ends at the last multiple at or before its end: the children's runs
    compute the rest. A token computed by several runs takes its output from the first in depth-first order.
    """

    token_index: torch.Tensor  # the indices of these runs' tokens in the row, run by run
    cu_seqlens: torch.Tensor
    segments: tuple[int, ...]  # the segment of each run
    sources: tuple[int, ...]  # the segment whose run's final state starts each run, -1 for a zero state
    out_rows: torch.Tensor  # the rows of this level's output that are their token's output
    out_token_indices: torch.Tensor  # those rows' token indices


@dataclass(frozen=True)
class TrieConvGather:
    """A causal convolution's gather over a trie row: each chain of the row (``trie_chains``) gathers the ancestor
    inputs the convolution reaches ahead of its own."""

    index: torch.Tensor  # the row's token indices gathered, chain by chain
    seq_idx: torch.Tensor  # [1, gathered], the chain of each gathered row
    own_rows: torch.Tensor  # the gathered rows that are each chain's own tokens, in row order


class TrieLinearSchedule:
    """The recurrence levels of one trie row, and its convolution gather for each kernel size, built on first use, on
    the device."""

    def __init__(self, layout: TriePackedLayout, device: torch.device) -> None:
        self.layout = layout
        self.device = device
        parents, segment_bounds = _segments(layout.positions, layout.subtree_ends)
        self.levels = _levels(parents, segment_bounds, device, chunk=DELTA_RULE_CHUNK)
        self._conv_gathers: dict[int, TrieConvGather] = {}

    def conv_gather(self, window_left: int) -> TrieConvGather:
        """The gather for a convolution reaching ``window_left`` inputs back (its kernel size - 1)."""
        if window_left not in self._conv_gathers:
            self._conv_gathers[window_left] = _conv_gather(self.layout.positions, window_left, self.device)
        return self._conv_gathers[window_left]


def _conv_gather(positions: torch.Tensor, window_left: int, device: torch.device) -> TrieConvGather:
    chains = trie_chains(positions, window_left)
    q_bounds = chains.cu_seqlens_q.tolist()
    conv_bounds = chains.cu_seqlens_k.tolist()
    lengths = [end - start for start, end in itertools.pairwise(q_bounds)]
    conv_lengths = [end - start for start, end in itertools.pairwise(conv_bounds)]
    # a chain's gathered rows are its kept ancestors, then its own tokens
    own_rows = torch.cat(
        [torch.arange(conv_end - length, conv_end) for conv_end, length in zip(conv_bounds[1:], lengths, strict=True)]
    )
    seq_idx = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32), torch.tensor(conv_lengths))
    return TrieConvGather(
        index=chains.key_index.to(device), seq_idx=seq_idx.to(device).unsqueeze(0), own_rows=own_rows.to(device)
    )


def _segments(positions: torch.Tensor, subtree_ends: torch.Tensor) -> tuple[tuple[int, ...], list[int]]:
    """The row cut into segments, where the recurrence hands its state on: each segment's parent (``-1`` for a root)
    and the segments' bounds in the row.

    A segment ends where the next token is not its last token's only child: the next token starts a new branch (its
    position is not one more), or it is the first of several children (its subtree ends before its parent's). A
    segment's first token continues the last token of its parent, the latest segment before it to end one position
    back: depth-first order puts only the parent's subtree between the two.
    """
    new_branch = positions[1:] != positions[:-1] + 1
    fork = subtree_ends[1:] < subtree_ends[:-1]
    bounds = [0, *((new_branch | fork).nonzero().squeeze(1) + 1).tolist(), positions.numel()]
    parents, ending_at = [], {}  # ending_at[d]: the latest segment so far whose last token is at position d
    firsts = positions[bounds[:-1]].tolist()
    for segment, ((start, end), first) in enumerate(zip(itertools.pairwise(bounds), firsts, strict=True)):
        parents.append(ending_at[first - 1] if first else -1)
        ending_at[first + end - start - 1] = segment
    return tuple(parents), bounds


def _levels(
    parents: tuple[int, ...], q_bounds: list[int], device: torch.device, *, chunk: int
) -> tuple[TrieLevel, ...]:
    """Each segment's run, grouped by the segment's depth; depth-first order puts every parent before its children."""
    lengths = [end - start for start, end in itertools.pairwise(q_bounds)]
    starts, depths, has_children = [], [], [False] * len(parents)
    for parent in parents:
        starts.append(0 if parent < 0 else starts[parent] + lengths[parent])
        depths.append(0 if parent < 0 else depths[parent] + 1)
        if parent >= 0:
            has_children[parent] = True
    ends = [start + length for start, length in zip(starts, lengths, strict=True)]
    run_starts = [start // chunk * chunk for start in starts]
    run_ends = [end // chunk * chunk if children else end for end, children in zip(ends, has_children, strict=True)]
    runs = [segment for segment in range(len(parents)) if run_ends[segment] > run_starts[segment]]

    def source(segment: int) -> int:
        """The nearest ancestor with a run: its run ends where ``segment``'s starts."""
        ancestor = parents[segment]
        while ancestor >= 0 and run_ends[ancestor] <= run_starts[ancestor]:
            ancestor = parents[ancestor]
        return ancestor

    def token_indices(segment: int) -> torch.Tensor:
        """The token indices of ``segment``'s run: its ancestors' tokens back to the run's start, then its own."""
        head, ancestor, position = [], parents[segment], starts[segment]
        while position > run_starts[segment]:
            take = min(position - run_starts[segment], lengths[ancestor])
            head.insert(0, torch.arange(q_bounds[ancestor + 1] - take, q_bounds[ancestor + 1]))
            position -= take
            ancestor = parents[ancestor]
        return torch.cat(
            [*head, torch.arange(q_bounds[segment], q_bounds[segment] + run_ends[segment] - starts[segment])]
        )

    run_token_indices = {segment: token_indices(segment) for segment in runs}
    taken = torch.zeros(q_bounds[-1], dtype=torch.bool)
    out_rows = {}
    for segment in runs:  # depth-first, so a parent's last tokens go to its first child's run
        fresh = ~taken[run_token_indices[segment]]
        taken[run_token_indices[segment][fresh]] = True
        out_rows[segment] = fresh.nonzero().squeeze(1)
    assert taken.all(), "a trie row token is in no run"

    levels = []
    for depth in range(max(depths) + 1):
        level_runs = [segment for segment in runs if depths[segment] == depth]
        if not level_runs:
            continue
        offsets = [0, *itertools.accumulate(len(run_token_indices[segment]) for segment in level_runs)]
        token_index = torch.cat([run_token_indices[segment] for segment in level_runs])
        rows = torch.cat(
            [out_rows[segment] + offset for segment, offset in zip(level_runs, offsets[:-1], strict=True)]
        )
        levels.append(
            TrieLevel(
                token_index=token_index.to(device),
                cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
                segments=tuple(level_runs),
                sources=tuple(source(segment) for segment in level_runs),
                out_rows=rows.to(device),
                out_token_indices=token_index[rows].to(device),
            )
        )
    return tuple(levels)


def trie_causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    schedule: TrieLinearSchedule,
) -> torch.Tensor:
    """``[1, C, T]`` in and out: each segment convolved over its gathered ancestors, then its own rows kept."""
    from causal_conv1d import causal_conv1d_fn

    conv = schedule.conv_gather(weight.shape[-1] - 1)
    # channel-last, which causal_conv1d needs to reset at seq_idx boundaries
    gathered = gather_rows(hidden_states[0].transpose(0, 1), conv.index).transpose(0, 1).unsqueeze(0)
    out = causal_conv1d_fn(gathered, weight, bias, seq_idx=conv.seq_idx, activation=activation)
    return out.index_select(2, conv.own_rows)


def trie_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    schedule: TrieLinearSchedule,
    use_qk_l2norm_in_kernel: bool,
) -> torch.Tensor:
    """``[1, T, H, D]`` in and out: the gated delta rule over each root-to-leaf path, level by level."""
    kernel = _delta_rule_kernel(query, key, value, g, beta)
    out = torch.zeros_like(value)
    final_states: dict[int, torch.Tensor] = {}
    for level in schedule.levels:
        index = level.token_index
        level_out, level_states = kernel(
            gather_rows(query[0], index).unsqueeze(0),
            gather_rows(key[0], index).unsqueeze(0),
            gather_rows(value[0], index).unsqueeze(0),
            g=gather_rows(g[0], index).unsqueeze(0),
            beta=gather_rows(beta[0], index).unsqueeze(0),
            initial_state=_initial_state(level.sources, final_states),
            output_final_state=True,
            cu_seqlens=level.cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        out = out.index_copy(1, level.out_token_indices, level_out.index_select(1, level.out_rows).to(out.dtype))
        final_states.update(zip(level.segments, level_states, strict=True))
    return out


def _initial_state(sources: tuple[int, ...], final_states: dict[int, torch.Tensor]) -> torch.Tensor | None:
    """Each run's starting state: its source run's final state, or zeros (``None`` if every run starts at zero)."""
    if all(source < 0 for source in sources):
        return None
    zero = torch.zeros_like(next(final_states[source] for source in sources if source >= 0))
    return torch.stack([final_states[source] if source >= 0 else zero for source in sources])


def _delta_rule_kernel(query, key, value, g, beta):
    """fla's ``chunk_gated_delta_rule``, except where fla would hand the call to FlashQLA: then FlashQLA without its
    intra-card context parallel.

    That context parallel cuts a call whose tokens are mostly one sequence into pieces run side by side, and chains
    them through partial states kept in bf16. A trie row's shared prefix is such a call, where standard packing's
    calls, holding several sequences, mostly are not. The chain moves dk, dv, dg and dbeta 5-8% off fp64 on slowly
    decaying heads (0.6% without it), and makes the result depend on how a call is cut. fla's own verifier still
    decides whether FlashQLA serves the call.
    """
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1":  # fla's switch to bypass its backends
        return chunk_gated_delta_rule
    try:
        from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend
    except ImportError:  # an fla without the FlashQLA backend
        return chunk_gated_delta_rule
    backend = FlashQLABackend()
    serves, _ = backend.verify("chunk_gated_delta_rule", query, key, value, g, beta)
    if not (backend.is_available() and backend.is_enabled() and serves):
        return chunk_gated_delta_rule
    import flash_qla

    return functools.partial(flash_qla.chunk_gated_delta_rule, auto_cp=False)


def _wrap_conv(kernel):
    @functools.wraps(kernel)
    def call(hidden_states, weight, bias=None, activation=None, **kwargs):
        trie = kwargs.pop("miles_trie_attn_args", None)
        if trie is None:
            return kernel(hidden_states, weight, bias, activation=activation, **kwargs)
        return trie_causal_conv1d(hidden_states, weight, bias, activation, trie.linear())

    call.miles_trie_wrapped = True
    return call


def _wrap_delta_rule(kernel):
    @functools.wraps(kernel)
    def call(query, key, value, g, beta, *args, **kwargs):
        trie = kwargs.pop("miles_trie_attn_args", None)
        if trie is None:
            return kernel(query, key, value, g, beta, *args, **kwargs)
        if args or kwargs.get("cu_seqlens") is not None:
            raise ValueError(
                "trie-packed GatedDeltaNet takes its sequences from the trie row (no cu_seqlens), and the arguments "
                "after beta by keyword"
            )
        if kwargs.get("initial_state") is not None or kwargs.get("output_final_state"):
            raise ValueError("trie-packed GatedDeltaNet trains from a zero state and returns no final state")
        out = trie_chunk_gated_delta_rule(
            query, key, value, g, beta, trie.linear(), kwargs.get("use_qk_l2norm_in_kernel", False)
        )
        return out, None

    call.miles_trie_wrapped = True
    return call


# The module-level kernels GatedDeltaNet's forward calls, and their wrappers.
_GATED_DELTA_NET_KERNELS = {"causal_conv1d_fn": _wrap_conv, "torch_chunk_gated_delta_rule": _wrap_delta_rule}
# The modules the trie path imports itself.
_TRIE_PATH_MODULES = ("causal_conv1d", "fla.ops.gated_delta_rule")


def install_trie_linear_attention(model: torch.nn.Module) -> None:
    """Wrap the kernels every GatedDeltaNet of ``model`` calls, process-wide and idempotently: a call carrying the
    trie row takes the trie path, any other runs the kernel the modeling module bound (a Hub kernel, the kernel's
    package or transformers' torch fallback).

    Refuses, when the model is built, a linear-attention layer that is not a GatedDeltaNet (its kernel would run
    over the whole row, mixing the samples) and a missing module that the trie path imports.
    """
    mixers = [module for module in model.modules() if type(module).__name__.endswith("GatedDeltaNet")]
    layer_types = getattr(
        model.config.get_text_config(), "layer_types", None
    )  # config-access-exempt: architectures without per-layer attention types omit layer_types
    linear_layers = list(layer_types or ()).count("linear_attention")
    if len(mixers) != linear_layers:
        raise ValueError(
            f"--trie-packing has a trie path for GatedDeltaNet only, which {len(mixers)} of the model's "
            f"{linear_layers} linear-attention layers are"
        )
    for module_name in _TRIE_PATH_MODULES if mixers else ():
        importlib.import_module(module_name)
    for modeling in dict.fromkeys(sys.modules[type(mixer).__module__] for mixer in mixers):
        for name, wrap in _GATED_DELTA_NET_KERNELS.items():
            kernel = getattr(modeling, name)  # config-access-exempt: a mixer's modeling module names its kernels
            if not getattr(kernel, "miles_trie_wrapped", False):  # config-access-exempt: set by the wrappers above
                setattr(modeling, name, wrap(kernel))
