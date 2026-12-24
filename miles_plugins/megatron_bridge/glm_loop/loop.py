"""GLM LoopLM's loop on Megatron-Core's GPT decoder, after Z.ai's reference ``GlmLoopTextModel``.

Layers ``[P, P + L)`` run twice between the prelude ``[0, P)`` and the coda::

    for c in (0, 1):  beta_c = sigmoid(gate_c(rms_norm(x_c)));  x_{c+1} = x_c + beta_c * (loop_c(x_c) - x_c)

Cycle 0 is the plain DSA loop. Cycle 1 runs no indexer: each layer reuses the top-k its cycle-0 pass attended, and
attends one softmax over two banks, cycle 0's latent KV at that top-k plus its own KV within the last ``window``
positions. The loop layers' weights are shared by both cycles; each cycle's routers replay their own slot's routing. The two gates train like the model's other weights; under
sequence parallelism each tensor-parallel rank sees part of the tokens, so their gradients are summed over the TP group.

The decoder forward is replaced on the built model (:func:`install_loop`), and Megatron-Core's DSA is hooked
(:func:`install_dsa_hooks`): ``DSAttention.forward`` banks cycle 0's key and top-k and stacks them into cycle 1's
key, its shared top-k holders are kept per cycle, and ``_run_sparse_attention`` runs cycle 1's two-bank attention.
"""

from __future__ import annotations

import contextlib
import inspect
import types
from typing import Any

import torch
from megatron.core import tensor_parallel
from megatron.core.transformer.experimental_attention_variant import dsa, dsa_kernels, dsa_masking
from megatron.core.transformer.moe.moe_layer import MoELayer

from miles.utils.replay_base import routing_replay_manager
from miles_plugins.models.glm_loop.reference import damp_beta, damp_blend, own_bank_rows, window_positions

_CYCLE: list[int | None] = [None]
# Cycle 0 records {layer_number: (local pre-CP-gather key, top-k)} here; cycle 1 reads the same mapping back.
_BANK: list[dict | None] = [None]
_LAYER: list[Any] = [None]  # the loop DSAttention currently inside its sparse attention call
_TOPK: list[torch.Tensor | None] = [None]  # the top-k cycle 0's sparse attention call attended
# The dense fallback's fp32 score tensor past which the fused kernel is required; it is O(S^2) in memory.
DENSE_BANK_MAX_SCORE_BYTES = 1 << 30
_FP32_BYTES = 4
# SparseMLA takes top-k in multiples of this.
_SPARSE_TOPK_ALIGNMENT = 64


@contextlib.contextmanager
def _set(slot: list, value):
    previous, slot[0] = slot[0], value
    try:
        yield
    finally:
        slot[0] = previous


def loop_cycle(cycle: int | None):
    return _set(_CYCLE, cycle)


def loop_bank(bank: dict | None):
    """The ``{layer_number: (key, top-k)}`` mapping cycle 0 fills and cycle 1 reads, for the calls within."""
    return _set(_BANK, bank)


def _per_cycle(getter):
    """DSA keeps each forward's shared top-k by layer number, so cycle 1 would overwrite cycle 0's and cycle 0's
    recompute would read cycle 1's. One holder per cycle; the cycle is set inside the (re)computed layer call."""

    def holder(self, *args, **kwargs):
        base = getter(self, *args, **kwargs)
        cycle = _CYCLE[0]
        return base if cycle is None else base.setdefault(f"glm_loop_cycle_{cycle}", {})

    holder.glm_loop_per_cycle = True
    return holder


def _row_bounds(kw: dict, sq: int, skv: int, b: int, device):
    """Each query row's contiguous valid key-position range ``[start, end)`` as ``[b, sq]``, plus the keys' positions
    (None: key index == position)."""
    starts, ends, positions = dsa_masking.normalize_varlen_bounds(
        mask=kw.get("mask"),
        varlen_starts=kw.get("varlen_starts"),
        varlen_ends=kw.get("varlen_ends"),
        key_positions=kw.get("key_positions"),
        sk=skv,
        device=device,
    )
    explicit = kw.get("key_positions") is not None
    if starts is None:
        mask = kw.get("mask")
        if mask is None and skv != sq:
            # Gathered (context-parallel) keys outnumber the local queries, so row index is no longer position.
            raise RuntimeError(f"cycle-1 attention got {skv} keys for {sq} queries and no mask or varlen bounds")
        if mask is None:
            starts = torch.zeros(sq, dtype=torch.int64, device=device)
            ends = torch.arange(1, sq + 1, dtype=torch.int64, device=device).clamp_max(skv)
        else:  # [b or 1, 1, sq, skv] additive float mask
            valid = mask[:, 0] == 0
            ids = torch.arange(skv, device=device)
            ends = torch.where(valid, ids + 1, 0).amax(-1)
            starts = torch.where(valid, ids, skv).amin(-1).clamp_max(ends)
    if starts.ndim == 1:
        starts, ends = starts.unsqueeze(0), ends.unsqueeze(0)
    return starts.expand(b, sq), ends.expand(b, sq), positions if explicit else None


def _dense_bank_attention(query, key, indices, scale, v_channels):
    """Reference absorbed sparse attention over explicit indices (-1 skipped); output ``[sq, b, np, v]``."""
    sq, b, heads, _ = query.shape
    score_bytes = b * heads * sq * key.size(0) * _FP32_BYTES
    if score_bytes > DENSE_BANK_MAX_SCORE_BYTES:
        raise RuntimeError(
            f"cycle-1 dense reference attention would hold {score_bytes} score bytes; the fused DSA "
            "kernel declined these shapes (check dsa_kernel_backend)"
        )
    q = query.permute(1, 2, 0, 3).float()  # [b, np, sq, d]
    k = key[:, :, 0].permute(1, 0, 2).float()  # [b, skv, d]
    scores = torch.einsum("bhqd,bkd->bhqk", q, k) * scale
    keep = torch.zeros(b, sq, key.size(0) + 1, dtype=torch.bool, device=query.device)
    keep.scatter_(-1, torch.where(indices < 0, key.size(0), indices.long()), True)
    keep = keep[..., :-1].unsqueeze(1)
    probs = torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=-1)
    out = torch.einsum("bhqk,bkd->bhqd", probs.to(key.dtype), key[:, :, 0, :v_channels].permute(1, 0, 2))
    return out.permute(2, 0, 1, 3).contiguous()


def two_bank_attention(kw: dict, key0: torch.Tensor, topk0: torch.Tensor, window: int) -> torch.Tensor:
    """Cycle-1 sparse attention: one softmax over [cycle-0 key at its top-k] ++ [own key, last ``window``
    positions]."""
    config, query, key1 = kw["config"], kw["query"], kw["key"]
    if not kw["absorbed_mla"]:
        raise NotImplementedError("GLM LoopLM's cycle-1 attention runs on the absorbed MLA path only")
    sq, b = query.shape[:2]
    skv = key1.size(0)
    if key0.shape != key1.shape:
        raise RuntimeError(f"cycle-0 key {tuple(key0.shape)} != cycle-1 key {tuple(key1.shape)}")
    starts, ends, positions = _row_bounds(kw, sq, skv, b, query.device)
    topk0 = topk0.to(torch.int64)
    pos0 = topk0 if positions is None else positions[topk0.clamp_min(0)]
    topk0 = topk0.masked_fill((topk0 < 0) | (pos0 < starts.unsqueeze(-1)) | (pos0 >= ends.unsqueeze(-1)), -1)
    own = window_positions(starts, ends, window)
    if positions is not None:  # position -> key index (positions are unique)
        index_of = torch.full((int(positions.max()) + 1,), -1, dtype=torch.int64, device=positions.device)
        index_of[positions] = torch.arange(skv, device=positions.device)
        own = torch.where(own < 0, own, index_of[own.clamp_min(0)])
    indices = torch.cat([topk0, own_bank_rows(own, skv)], dim=-1).to(torch.int32).contiguous()
    pad = (-indices.size(-1)) % _SPARSE_TOPK_ALIGNMENT
    if pad:
        indices = torch.nn.functional.pad(indices, (0, pad), value=-1)
    key = torch.cat([key0, key1], dim=0)
    v_channels = int(config.kv_lora_rank)
    out = None
    if dsa_kernels.use_fused_dsa_kernels(config):
        out = dsa_kernels.run_fused_absorbed_sparse_attention(
            config, query, key, indices, kw["softmax_scale"], v_channels
        )
    if out is None:
        out = _dense_bank_attention(query, key, indices, kw["softmax_scale"], v_channels)
    if not kw.get("return_latent", False):
        out = torch.einsum("sbhc,hdc->sbhd", out, kw["up_v_weight"]).contiguous()
    return out.view(out.size(0), out.size(1), -1)


def stack_banks(key1: torch.Tensor, key0: torch.Tensor) -> torch.Tensor:
    """Cycle 1's own local key with cycle 0's along the batch dim, so DSA's CP gather and zigzag reorder move both."""
    as_sbhd = [key if key.ndim == 4 else key.unsqueeze(1) for key in (key1, key0)]
    return torch.cat(as_sbhd, dim=1)


def split_banks(stacked: torch.Tensor, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`stack_banks` undone after DSA's gather: (cycle-1 key, cycle-0 key)."""
    return stacked[:, :batch], stacked[:, batch:]


def _sparse_attention(original):
    def run(**kw):
        layer = _LAYER[0]
        if layer is None:
            return original(**kw)
        if _CYCLE[0] == 0:
            _TOPK[0] = kw["topk_indices"]
            return original(**kw)
        key1, key0 = split_banks(kw["key"], kw["query"].size(1))
        return two_bank_attention({**kw, "key": key1}, key0, _BANK[0][layer.layer_number][1], layer.glm_loop_window)

    run.glm_loop = True
    return run


def _loop_dsattention_forward(original):
    signature = inspect.signature(original)

    def forward(self, *args, **kwargs):
        cycle = _CYCLE[0]
        if cycle is None or not self.glm_loop_window:
            return original(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        if cycle == 0:
            # The local key is banked, not the CP-gathered one (a full sequence of keys per loop layer).
            with _set(_LAYER, self), _set(_TOPK, None):
                output = original(self, *args, **kwargs)
                if _TOPK[0] is None:
                    raise RuntimeError(
                        f"loop layer {self.layer_number}'s cycle 0 bypassed the sparse attention it banks"
                    )
                _BANK[0][self.layer_number] = (bound.arguments["key"], _TOPK[0])
            return output
        # Cycle 1: no indexer; the paired cycle-0 top-k stands in as this layer's shared source.
        key0, topk0 = _BANK[0][self.layer_number]
        holder = self._get_index_share_topk_holder(
            bound.arguments.get("packed_seq_params"), bound.arguments.get("attention_mask")
        )
        holder[self.layer_number] = topk0
        bound.arguments["key"] = stack_banks(bound.arguments["key"], key0)
        saved = self.skip_topk, self.source_layer, self.index_share
        self.skip_topk, self.source_layer, self.index_share = True, self.layer_number, True
        try:
            with _set(_LAYER, self):
                return original(*bound.args, **bound.kwargs)
        finally:
            self.skip_topk, self.source_layer, self.index_share = saved

    forward.glm_loop = True
    return forward


def _is_hooked(function, marker: str) -> bool:
    return getattr(function, marker, False)  # config-access-exempt: the hook marks the functions it installed


def install_dsa_hooks() -> None:
    """Idempotent. A DSAttention outside the loop (``glm_loop_window`` unset) and every call outside a loop cycle
    take the original path."""
    cls = dsa.DSAttention
    if "glm_loop_window" not in vars(cls):
        cls.glm_loop_window = None
    for name in ("_get_index_share_topk_holder", "_get_index_share_topk_length_holder"):
        if not _is_hooked(vars(cls)[name], "glm_loop_per_cycle"):
            setattr(cls, name, _per_cycle(vars(cls)[name]))
    if not _is_hooked(cls.forward, "glm_loop"):
        cls.forward = _loop_dsattention_forward(cls.forward)
    if not _is_hooked(dsa._run_sparse_attention, "glm_loop"):
        dsa._run_sparse_attention = _sparse_attention(dsa._run_sparse_attention)


def loop_decoder_forward(
    self,
    hidden_states,
    attention_mask,
    context=None,
    context_mask=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    rotary_pos_cos_sin=None,
    attention_bias=None,
    inference_context=None,
    packed_seq_params=None,
    sequence_len_offset=None,
    padding_mask=None,
    extract_layer_indices=None,
    input_ids=None,
    **_: Any,
):
    """``TransformerBlock.forward`` for the loop (training and eval; no inference cache, PP 1, no fp8 compute)."""
    if inference_context is not None or extract_layer_indices:
        raise NotImplementedError("GLM LoopLM's loop supports neither inference contexts nor feature extraction")
    if context is not None:
        raise NotImplementedError("GLM LoopLM's loop runs without cross-attention context")
    config = self.config
    prelude, span, gates = self.glm_loop_prelude, self.glm_loop_layers, self.glm_loop_gates
    recompute = config.recompute_granularity == "full" and self.training
    chunk = config.recompute_num_layers if recompute else 1
    is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
    rope_local, rope_global = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

    def numbers(start: int, end: int) -> list[int]:
        return [self.layers[index].layer_number for index in range(start, end)]

    def segment(start: int, end: int, cycle: int | None):
        """Layers ``[start, end)``. Cycle 0 also returns each layer's (key, top-k); cycle 1 takes them as inputs, so
        recompute keeps the cross-cycle edge in the graph."""
        owned = numbers(start, end)

        def run(hidden, mask, rl, rg, pad, *bank_in):
            rope = (rl, rg) if is_dual_rope else rg
            bank = {n: (bank_in[2 * i], bank_in[2 * i + 1]) for i, n in enumerate(owned)} if cycle == 1 else {}
            with loop_cycle(cycle), loop_bank(bank if cycle is not None else None):
                for index in range(start, end):
                    hidden, _ = self.layers[index](
                        hidden_states=hidden,
                        attention_mask=mask,
                        context=None,
                        context_mask=context_mask,
                        rotary_pos_emb=rope,
                        rotary_pos_cos=rotary_pos_cos,
                        rotary_pos_sin=rotary_pos_sin,
                        rotary_pos_cos_sin=rotary_pos_cos_sin,
                        attention_bias=attention_bias,
                        inference_context=None,
                        packed_seq_params=packed_seq_params,
                        sequence_len_offset=sequence_len_offset,
                        padding_mask=pad,
                        input_ids=input_ids,
                    )
            if cycle == 0:
                return (hidden, *(t for n in owned for t in bank[n]))
            return hidden

        return run

    def layers(start: int, end: int, hidden, cycle: int | None = None, bank: dict | None = None):
        for lo in range(start, end, chunk):
            hi = min(lo + chunk, end)
            run = segment(lo, hi, cycle)
            bank_in = [t for n in numbers(lo, hi) for t in bank[n]] if cycle == 1 else []
            args = (hidden, attention_mask, rope_local, rope_global, padding_mask, *bank_in)
            # The int top-k outputs rely on CheckpointFunction.backward dropping tensors that don't require grad.
            out = (
                tensor_parallel.checkpoint(run, config.distribute_saved_activations, *args)
                if recompute
                else run(*args)
            )
            if cycle == 0:
                hidden = out[0]
                for i, n in enumerate(numbers(lo, hi)):
                    bank[n] = (out[1 + 2 * i], out[2 + 2 * i])
            else:
                hidden = out
        return hidden

    hidden_states = self.preprocess_for_layer_schedule(hidden_states)
    rng = tensor_parallel.get_cuda_rng_tracker().fork() if config.sequence_parallel else contextlib.nullcontext()
    with rng:
        x = layers(0, prelude, hidden_states)
        bank: dict = {}
        for cycle in range(2):
            beta = damp_beta(gates[cycle], x)
            z = layers(prelude, prelude + span, x, cycle=cycle, bank=bank)
            x = damp_blend(x, beta, z)
        hidden_states = layers(prelude + span, len(self.layers), x)
    hidden_states, _ = self.postprocess_for_layer_schedule(
        hidden_states, extract_layer_indices=set(), return_mhc_multistream=True
    )
    return hidden_states


def build_loop_gates(
    hidden_size: int, cycles: int, *, dtype: torch.dtype, device: torch.device, sequence_parallel: bool
) -> torch.nn.ModuleList:
    """One ``Linear(hidden, 1)`` damp gate per cycle, trainable as in the reference. Each TP rank computes the same gate
    over its own tokens; under sequence parallelism those are a slice of the sequence, so the gradient is a partial
    sum that ``finalize_model_grads`` adds up over the TP group for parameters marked ``sequence_parallel``."""
    gates = torch.nn.ModuleList(
        torch.nn.Linear(hidden_size, 1, bias=True, dtype=dtype, device=device) for _ in range(cycles)
    )
    for parameter in gates.parameters():
        parameter.sequence_parallel = sequence_parallel
    return gates


def install_routing_replay(decoder: torch.nn.Module, *, streams_by_layer: list[tuple[int, ...]]) -> None:
    """Number each MoE router's routing replay by the rollout engine's slot, and give each loop router a second replay
    for cycle 1, as the spec plugin's alias layers do. ``streams_by_layer[i]`` are the engine slots that run layer
    ``i``, in run order. Both cycles run the same router while the engine routes them separately, and recompute
    revisits cycle 1 before cycle 0, so the two runs cannot share one queue."""
    for index, layer in enumerate(decoder.layers):
        if not isinstance(layer.mlp, MoELayer):
            continue
        router = layer.mlp.router
        cycle0_stream, *later_streams = streams_by_layer[index]
        router.routing_replay.stream_idx = cycle0_stream
        for stream in later_streams:  # install_loop accepts two cycles only, so one later stream
            cycle1_replay = routing_replay_manager.create_replay(stream_idx=stream)
            router.register_forward_pre_hook(_select_in_cycle1(cycle1_replay))


def _select_in_cycle1(replay):
    def select(*_):
        # Runs after the router's own pre-hook, which selected its cycle-0 replay; recompute sets the cycle again.
        if _CYCLE[0] == 1:
            routing_replay_manager.set_current(replay)

    return select


def install_loop(
    model: torch.nn.Module,
    *,
    prelude: int,
    span: int,
    cycles: int,
    hidden_size: int,
    window: int,
) -> None:
    """Give a freshly built GPTModel the loop: two damp gates (loaded by the bridge as ``loop_gates.{0,1}``), the loop
    layers' cycle-1 window, and the decoder forward above."""
    if cycles != 2:
        raise ValueError(f"GLM LoopLM's loop is wired for 2 cycles, got {cycles}")
    decoder = model.decoder
    if prelude + span > len(decoder.layers):
        raise ValueError(f"loop [{prelude}, {prelude + span}) exceeds the decoder's {len(decoder.layers)} layers")
    model.loop_gates = build_loop_gates(
        hidden_size,
        cycles,
        dtype=model.embedding.word_embeddings.weight.dtype,
        device=model.embedding.word_embeddings.weight.device,
        sequence_parallel=model.config.sequence_parallel,
    )
    install_dsa_hooks()
    for index in range(prelude, prelude + span):
        attention = decoder.layers[index].self_attention.core_attention
        if not isinstance(attention, dsa.DSAttention):
            raise TypeError(f"loop layer {index}'s core attention is {type(attention).__name__}, not DSAttention")
        attention.glm_loop_window = window
    decoder.glm_loop_prelude, decoder.glm_loop_layers = prelude, span
    # A plain attribute, not a submodule: the gates' parameters belong to the model (loop_gates.*), not the decoder.
    object.__setattr__(decoder, "glm_loop_gates", model.loop_gates)
    decoder.forward = types.MethodType(loop_decoder_forward, decoder)
