"""GPU-delta bindings for SGLang's Qwen4-Exp / Qwen4-MoE model implementation (CUDA receiver only).

Mirrors SGLang main's ``sglang/srt/models/qwen4_exp.py``: ``Qwen4ExpForConditionalGeneration.load_weights``,
its canonical-to-served name rewrites (``model.language_model.`` -> ``model.`` and dropping ``.self_attn.``),
its hyper-connections (``layers/hyperconnection.py``), its hybrid GatedDeltaNet + QSA full-attention layers
(``qwen3_5.py``, ``layers/attention/qsa/qsa_indexer.py``), its trainable PLE projections/norms/conv1d, and its
``Qwen2MoeSparseMoeBlock`` shared and routed experts:

- Hyper-connections (``GatedResidual``): ``hc_norm`` (``GroupedGemmaRMSNorm``), ``input_mix_weight_down``,
  ``block_inject_weight``, and ``input_mix_weight_up`` — when Blackwell split-K caches
  ``_mix_up_weight_padded``, the binding XORs both ``input_mix_weight_up.weight`` and the permuted rows of
  ``_mix_up_weight_padded`` in place through affine byte views, with zero pause-time allocations;
- GatedDeltaNet layers (``Qwen3_5GatedDeltaNet``): multi-segment ``in_proj_qkv`` (shards 0/1/2 of
  ``in_proj_qkvz``), ``in_proj_z`` (shard 3), ``in_proj_b``/``in_proj_a`` (shards 0/1 of ``in_proj_ba``),
  declared in one alias group over ``_fused_in_proj_weight`` when ``finalize_fused_in_proj`` merges them,
  multi-segment head-sharded ``conv1d`` (aliasing ``attn.conv_weights``), head-sharded ``A_log`` (widened
  losslessly BF16->FP32) and ``dt_bias``, ``norm``, and ``out_proj``;
- Full-attention layers (``Qwen4ExpAttentionDecoderLayer``): ``q_proj``/``k_proj``/``v_proj`` shards of
  ``qkv_proj`` (``QKVParallelLinear``, including output-gated Q and GQA KV replication), ``o_proj``,
  ``q_norm``/``k_norm`` and QSA indexer ``q_layernorm``/``k_layernorm`` (``GemmaRMSNorm``, whose
  non-persistent ``gemma_weight = weight + 1.0`` buffer refreshes via ``ComputedImage``), and
  ``indexer.index_qk_proj``;
- Trainable PLE parameters on PLE layers (``ple.{key_proj,value_proj,conv1d,norm_key,norm_query,norm_conv}``);
  the frozen n-gram table and vision tower are excluded by the shared static policy;
- Routed experts (either unfolded from 3D BF16 ``gate_up_proj``/``down_proj`` checkpoint tensors or
  per-expert ModelOpt NVFP4 W4A16 tensors) through ``kernel_backends/`` (Triton BF16, FlashInfer TRTLLM,
  CuTe DSL, or MegaMoE) and unquantized shared-expert/router weights.

Live classes match by exact type; SGLang is imported lazily. Admitted architectures are listed only in
``models/__init__.py``.
"""

from __future__ import annotations

import re
from functools import cache
from types import MappingProxyType
from typing import NamedTuple

import torch

from miles_gpu_delta.receiver.bindings import (
    ComputedImage,
    ConsumerSnapshot,
    ParameterBindings,
    TensorBinding,
    _bits,
    _full_slices,
    _require_canonical_dtype,
    _require_unquantized,
    _tensor_identity,
    merged_column_target,
    qkv_target,
)
from miles_gpu_delta.receiver.byte_views import DestinationSegment, _byte_view, _storage_key
from miles_gpu_delta.receiver.derived import _validate_checks

_LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)")
_ROUTED = re.compile(r"mlp\.experts\.\d+\.(?:gate|up|down)_proj\.(?:weight|weight_scale|weight_scale_2|input_scale)")
_STACKED_PARAMS = (
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)
_QKV_SHARDS = MappingProxyType({"q_proj": "q", "k_proj": "k", "v_proj": "v"})
_GDN_BA_SHARDS = MappingProxyType({"in_proj_b": 0, "in_proj_a": 1})

_MODEL_ROUTES = MappingProxyType(
    {
        "model.embed_tokens.weight": "plain",
        "lm_head.weight": "plain",
        "model.hyper_connection_mixer.hc_norm.weight": "plain",
        "model.hyper_connection_mixer.input_mix_weight_down.weight": "plain",
        "model.hyper_connection_mixer.input_mix_weight_up.weight": "hc_mix_up",
    }
)

_LAYER_ROUTES = MappingProxyType(
    {
        **{
            f"{part}_hyper_connection.{leaf}.weight": "hc_mix_up" if leaf == "input_mix_weight_up" else "plain"
            for part in ("attn", "mlp")
            for leaf in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
        },
        "ple.conv1d.weight": "ple",
        "ple.key_proj.weight": "ple",
        "ple.value_proj.weight": "ple",
        "ple.norm_conv.weight": "ple",
        "ple.norm_key.weight": "ple",
        "ple.norm_query.weight": "ple",
        "mlp.gate.weight": "plain",
        "mlp.shared_expert_gate.weight": "plain",
        "mlp.shared_expert.gate_proj.weight": "shared_gate_up",
        "mlp.shared_expert.up_proj.weight": "shared_gate_up",
        "mlp.shared_expert.down_proj.weight": "shared_down",
    }
)

_ATTENTION_ROUTES = MappingProxyType(
    {
        "linear_attention": MappingProxyType(
            {
                "linear_attn.in_proj_qkv.weight": "gdn_qkv",
                "linear_attn.in_proj_z.weight": "gdn_z",
                "linear_attn.in_proj_b.weight": "gdn_ba",
                "linear_attn.in_proj_a.weight": "gdn_ba",
                "linear_attn.conv1d.weight": "gdn_conv",
                "linear_attn.A_log": "gdn_head_vec",
                "linear_attn.dt_bias": "gdn_head_vec",
                "linear_attn.norm.weight": "plain",
                "linear_attn.out_proj.weight": "plain",
            }
        ),
        "full_attention": MappingProxyType(
            {
                "q_proj.weight": "qkv",
                "k_proj.weight": "qkv",
                "v_proj.weight": "qkv",
                "o_proj.weight": "plain",
                "q_norm.weight": "gemma_norm",
                "k_norm.weight": "gemma_norm",
                "indexer.index_qk_proj.weight": "indexer_plain",
                "indexer.q_layernorm.weight": "indexer_gemma_norm",
                "indexer.k_layernorm.weight": "indexer_gemma_norm",
            }
        ),
    }
)


def sglang_name(name: str) -> str:
    """The live parameter name ``Qwen4ExpForConditionalGeneration.load_weights`` gives a canonical name."""
    if "language_model" in name:
        name = name.replace("model.language_model.", "model.")
    if ".self_attn." in name:
        name = name.replace(".self_attn", "")
    return name


def _leaf(live: str) -> str:
    return live.rsplit(".", 2)[-2]


def route(live: str, attention: str | None) -> str:
    """How the mapping binds one canonical Qwen4 tensor, from its served name; raises for anything else.

    ``live`` is ``sglang_name``'s result. ``attention`` is ``"linear_attention"`` or ``"full_attention"``
    for decoder-layer tensors, and None outside the decoder layers. Pure.
    """
    match = _LAYER.fullmatch(live)
    if match is None:
        if attention is not None:
            raise ValueError(f"a Qwen4 tensor outside the decoder layers has no attention kind: {live}")
        kind = _MODEL_ROUTES.get(live)
    elif attention not in _ATTENTION_ROUTES:
        raise ValueError(f"unsupported Qwen4 attention kind {attention!r}: {live}")
    elif _ROUTED.fullmatch(match[2]):
        kind = "expert"
    elif match[2] in _LAYER_ROUTES:
        kind = _LAYER_ROUTES[match[2]]
    else:
        kind = _ATTENTION_ROUTES[attention].get(match[2])
    if kind is None:
        raise ValueError(f"unclassified Qwen4 canonical tensor: {live}")
    return kind


@cache
def _classes():
    """The SGLang classes the mapping admits, by exact type."""
    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
    from sglang.srt.layers.hyperconnection import GatedResidual
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.layers.linear import MergedColumnParallelLinear
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from sglang.srt.models.qwen4_exp import (
        Qwen4ExpAttentionDecoderLayer,
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpLinearDecoderLayer,
        Qwen4ExpPLELayer,
        Qwen4ExpVLModel,
    )

    return {
        cls.__name__: cls
        for cls in (
            GatedResidual,
            GemmaRMSNorm,
            MergedColumnParallelLinear,
            QSAIndexer,
            Qwen2MoeMLP,
            Qwen2MoeSparseMoeBlock,
            Qwen3_5GatedDeltaNet,
            Qwen4ExpAttentionDecoderLayer,
            Qwen4ExpForConditionalGeneration,
            Qwen4ExpLinearDecoderLayer,
            Qwen4ExpPLELayer,
            Qwen4ExpVLModel,
        )
    }


def _require_type(value, name: str, role: str) -> None:
    if type(value) is not _classes()[name]:
        raise ValueError(f"unsupported Qwen4 {role}: {type(value).__name__}")


def _require_qwen4_exp(model) -> None:
    from sglang.srt.runtime_context import get_platform

    _require_type(model, "Qwen4ExpForConditionalGeneration", "runtime class")
    if model.config.model_type not in ("qwen4_exp", "qwen4_exp_text"):
        raise ValueError(f"unsupported Qwen4ExpForConditionalGeneration model_type: {model.config.model_type!r}")
    if not get_platform().is_cuda:
        raise ValueError("GPU delta maps Qwen4-Exp only on CUDA")
    if model.config.tie_word_embeddings:
        raise ValueError("GPU delta does not admit tied embeddings for Qwen4-Exp")
    if model.model is None:
        raise ValueError("GPU delta requires the Qwen4-Exp language model; encoder-only serving has no text weights")
    _require_type(model.model, "Qwen4ExpVLModel", "language model")
    _require_type(model.model.hyper_connection_mixer, "GatedResidual", "hyper_connection_mixer")


class _Layer(NamedTuple):
    """One admitted decoder layer of the live Qwen4 model."""

    prefix: str
    attention: str  # "linear_attention" or "full_attention"
    layer: torch.nn.Module
    mlp: torch.nn.Module


def _hc_snapshot(hc_prefix: str, hc) -> ConsumerSnapshot:
    _require_type(hc, "GatedResidual", f"hyper-connection {hc_prefix}")
    if hc._mix_flydsl_weights is not None or hc._mix_flydsl_weight_key is not None:
        raise ValueError(f"GPU delta does not admit FlyDSL packed hyper-connection caches: {hc_prefix}")
    if hc._jit_mix_ok and hc._mix_up_weight_padded is None:
        raise ValueError(
            f"Qwen4 GatedResidual._mix_up_weight_padded must be warmed before GPU delta admission: {hc_prefix}"
        )

    def read():
        return (
            hc._jit_mix_ok,
            hc._mix_up_weight_padded,
            hc._mix_flydsl_weights,
            hc._mix_flydsl_weight_key,
        )

    return ConsumerSnapshot(read)


def _gdn_snapshot(prefix: str, attn) -> ConsumerSnapshot:
    from sglang.srt.distributed.utils import get_group_rank_size

    _require_type(attn, "Qwen3_5GatedDeltaNet", f"linear attention {prefix}")
    if (
        attn._fused_in_proj_scale is not None
        or attn._fused_in_proj_sources is not None
        or attn._derived_weight_cache_error is not None
    ):
        raise ValueError(f"unsupported Qwen4 GDN fused projection cache: {prefix}")
    qkvz, ba = attn.in_proj_qkvz, attn.in_proj_ba
    _require_type(qkvz, "MergedColumnParallelLinear", f"GDN in_proj_qkvz {prefix}")
    _require_type(ba, "MergedColumnParallelLinear", f"GDN in_proj_ba {prefix}")
    if qkvz.bias is not None or ba.bias is not None:
        raise ValueError(f"GPU delta does not admit biased Qwen4 GDN input projections: {prefix}")
    fused = attn._fused_in_proj_weight
    if fused is not None:
        width = attn._fused_in_proj_qkvz_width
        if (
            width != qkvz.weight.shape[0]
            or _tensor_identity(qkvz.weight) != _tensor_identity(fused[:width])
            or _tensor_identity(ba.weight) != _tensor_identity(fused[width:])
        ):
            raise ValueError(f"Qwen4 GDN must serve in_proj_qkvz and in_proj_ba as views of _fused_in_proj_weight: {prefix}")
    linear = attn.attn
    conv = attn.conv1d.weight
    if (
        linear.bias is not None
        or linear.A_log is not attn.A_log
        or linear.dt_bias is not attn.dt_bias
        or conv.ndim != 3
        or _tensor_identity(linear.conv_weights) != _tensor_identity(conv.view(conv.size(0), conv.size(2)))
    ):
        raise ValueError(f"Qwen4 GDN must read its unbiased conv1d, A_log and dt_bias in place: {prefix}")
    expected_group = (attn.attn_tp_rank, attn.attn_tp_size)
    if any(get_group_rank_size(m.tp_group) != expected_group for m in (qkvz, ba, attn.conv1d, attn.out_proj)):
        raise ValueError(f"Qwen4 GDN linear partition differs from its attention TP group: {prefix}")

    def read():
        return (
            attn._fused_in_proj_weight,
            attn._fused_in_proj_scale,
            attn._fused_in_proj_sources,
            attn._derived_weight_cache_error,
            linear.conv_weights,
            linear.A_log,
            linear.dt_bias,
            linear.bias,
        )

    return ConsumerSnapshot(read)


def _moe_snapshot(prefix: str, mlp) -> ConsumerSnapshot:
    _require_type(mlp, "Qwen2MoeSparseMoeBlock", f"MoE block {prefix}")
    if mlp.enable_shared_expert_fusion or mlp.num_fused_shared_experts != 0:
        raise ValueError(f"GPU delta does not admit Qwen4 shared-expert fusion: {prefix}")
    shared = mlp.shared_expert
    if shared is not None:
        _require_type(shared, "Qwen2MoeMLP", f"shared expert {prefix}")
        if shared._enable_silu_fp4_quant_fusion or shared._down_input_scale_inv_1d is not None:
            raise ValueError(f"GPU delta does not admit quantized Qwen4 shared-expert fusion: {prefix}")

    def read():
        return (
            mlp.enable_shared_expert_fusion,
            mlp.num_fused_shared_experts,
            mlp.shared_expert,
            None if mlp.shared_expert is None else mlp.shared_expert._down_input_scale_inv_1d,
        )

    return ConsumerSnapshot(read)


class Qwen4ExpMapping:
    """Qwen4-MoE / Qwen4-Exp hybrid GDN + QSA attention with hyper-connections and MoE."""

    def __init__(self, model, shadows):
        _require_qwen4_exp(model)
        self.parameters = ParameterBindings(model, _STACKED_PARAMS, shadows)
        self.consumers = []
        self.derived = []
        self._layers = {}  # layer index -> _Layer
        self._pinned_hc = set()  # GatedResidual module prefixes pinned via _hc_snapshot
        self._hc_mix_checks = []  # (name, src_view, dst_view, pad_tail)
        self._gemma_norms = {}  # norm module prefix -> GemmaRMSNorm

    def bind(self, name: str, meta: dict) -> TensorBinding | None:
        live = sglang_name(name)
        match = _LAYER.fullmatch(live)
        layer = None if match is None else self._layer(int(match[1]))
        kind = route(live, None if layer is None else layer.attention)
        if kind == "plain":
            return self.parameters.bind(name, meta, live)
        elif kind == "hc_mix_up":
            return self._bind_hc_mix_up(name, meta, live)
        elif kind == "ple":
            if layer.layer.ple is None:
                raise ValueError(f"unclassified Qwen4 PLE tensor on non-PLE layer: {name}")
            return self.parameters.bind(name, meta, live)
        elif kind == "shared_gate_up" or kind == "shared_down":
            if layer.mlp.shared_expert is None:
                raise ValueError(f"unclassified Qwen4 shared-expert tensor: {name}")
            return self.parameters.bind(name, meta, live)
        elif kind == "expert":
            return self.parameters.bind(name, meta, live)
        elif kind == "qkv":
            return self._bind_qkv(name, meta, live, layer)
        elif kind == "gemma_norm":
            return self._bind_gemma_norm(name, meta, live)
        elif kind == "indexer_plain":
            self._require_indexer(layer, name)
            return self.parameters.bind(name, meta, live)
        elif kind == "indexer_gemma_norm":
            self._require_indexer(layer, name)
            return self._bind_gemma_norm(name, meta, live)
        elif kind == "gdn_qkv":
            return self._bind_gdn_qkv(name, meta, live, layer)
        elif kind == "gdn_z":
            return self._bind_gdn_z(name, meta, live, layer)
        elif kind == "gdn_ba":
            return self._bind_gdn_ba(name, meta, live, layer)
        elif kind == "gdn_conv":
            return self._bind_gdn_conv(name, meta, live, layer)
        elif kind == "gdn_head_vec":
            return self._bind_gdn_head_vec(name, meta, live, layer)
        else:
            raise ValueError(f"unsupported Qwen4 route {kind}: {name}")

    def finish(self) -> None:
        if self._hc_mix_checks:
            checks = []
            for live, src_view, dst_view, pad_tail in self._hc_mix_checks:
                msg = (
                    f"Qwen4 GatedResidual._mix_up_weight_padded does not match {live}; "
                    "the engine must serve the immutable checkpoint"
                )
                checks.append((torch.eq(_bits(src_view), _bits(dst_view)).all(), msg))
                if pad_tail.numel():
                    checks.append((torch.eq(_bits(pad_tail), 0).all(), msg))
            _validate_checks(checks)
        for norm_prefix, norm in self._gemma_norms.items():
            self.derived.append(
                ComputedImage(
                    f"{norm_prefix}.gemma_weight",
                    (norm.weight,),
                    (norm.gemma_weight,),
                    lambda weight: (weight + 1.0,),
                )
            )

    def _layer(self, index: int) -> _Layer:
        if index not in self._layers:
            prefix = f"model.layers.{index}"
            layer = self.parameters.module(prefix)
            classes = _classes()
            if type(layer) is classes["Qwen4ExpLinearDecoderLayer"]:
                attention = "linear_attention"
                self.consumers.append(_gdn_snapshot(prefix, layer.linear_attn))
            elif type(layer) is classes["Qwen4ExpAttentionDecoderLayer"]:
                attention = "full_attention"
                if layer.is_qsa:
                    _require_type(layer.indexer, "QSAIndexer", f"QSA indexer {prefix}")
            else:
                raise ValueError(f"unsupported Qwen4 decoder layer: {type(layer).__name__}")
            if layer.ple is not None:
                _require_type(layer.ple, "Qwen4ExpPLELayer", f"PLE layer {prefix}")
            self._pin_hc(f"{prefix}.attn_hyper_connection", layer.attn_hyper_connection)
            self._pin_hc(f"{prefix}.mlp_hyper_connection", layer.mlp_hyper_connection)
            self.consumers.append(_moe_snapshot(prefix, layer.mlp))
            self._layers[index] = _Layer(prefix, attention, layer, layer.mlp)
        return self._layers[index]

    def _pin_hc(self, hc_prefix: str, hc) -> None:
        if hc_prefix not in self._pinned_hc:
            self.consumers.append(_hc_snapshot(hc_prefix, hc))
            self._pinned_hc.add(hc_prefix)

    def _require_indexer(self, layer: _Layer, name: str) -> None:
        if not layer.layer.is_qsa or layer.layer.indexer is None:
            raise ValueError(f"unclassified Qwen4 indexer tensor on non-QSA layer: {name}")

    def _bind_hc_mix_up(self, name: str, meta: dict, live: str) -> TensorBinding:
        hc_prefix = live.removesuffix(".input_mix_weight_up.weight")
        hc = self.parameters.module(hc_prefix)
        self._pin_hc(hc_prefix, hc)
        padded = hc._mix_up_weight_padded
        if padded is None:
            return self.parameters.bind(name, meta, live)
        _require_canonical_dtype(meta)
        _require_unquantized(name, hc.input_mix_weight_up)
        w_up = hc.input_mix_weight_up.weight
        if (
            w_up.ndim != 2
            or not w_up.is_contiguous()
            or list(w_up.shape) != list(meta["shape"])
            or w_up.shape[0] != hc.hc_count * hc.hidden_size
        ):
            raise ValueError(f"unsupported Qwen4 hyper-connection up-projection geometry: {name}")
        if (
            padded.ndim != 2
            or not padded.is_contiguous()
            or padded.dtype != w_up.dtype
            or padded.device != w_up.device
            or padded.shape[0] != w_up.shape[0]
            or padded.shape[1] < w_up.shape[1]
            or _storage_key(padded) == _storage_key(w_up)
        ):
            raise ValueError(f"unsupported Qwen4 hyper-connection _mix_up_weight_padded geometry: {name}")
        hc_count, hidden_size, lowrank = hc.hc_count, hc.hidden_size, w_up.shape[1]
        src_view = w_up.view(hc_count, hidden_size, lowrank)
        dst_view = padded[:, :lowrank].view(hidden_size, hc_count, lowrank).transpose(0, 1)
        self._hc_mix_checks.append((live, src_view, dst_view, padded[:, lowrank:]))
        segment = DestinationSegment(
            ((0, hc_count), (0, hidden_size), (0, lowrank)),
            (_byte_view(src_view), _byte_view(dst_view)),
            source_shape=(hc_count, hidden_size, lowrank),
        )
        return TensorBinding(
            name,
            meta["dtype"],
            tuple(meta["shape"]),
            _full_slices(meta["shape"]),
            (w_up, padded),
            encoding=meta["encoding"],
            segments=(segment,),
            live_name=None if live == name else live,
        )

    def _bind_gemma_norm(self, name: str, meta: dict, live: str) -> TensorBinding:
        norm_prefix = live.removesuffix(".weight")
        norm = self.parameters.module(norm_prefix)
        _require_type(norm, "GemmaRMSNorm", f"GemmaRMSNorm {norm_prefix}")
        if (
            norm.gemma_weight.shape != norm.weight.shape
            or norm.gemma_weight.dtype != norm.weight.dtype
            or norm.gemma_weight.device != norm.weight.device
            or _storage_key(norm.gemma_weight) == _storage_key(norm.weight)
        ):
            raise ValueError(f"unsupported Qwen4 GemmaRMSNorm gemma_weight geometry: {name}")
        if norm_prefix not in self._gemma_norms:
            self.consumers.append(ConsumerSnapshot(lambda norm=norm: (norm.gemma_weight,)))
            self._gemma_norms[norm_prefix] = norm
        return self.parameters.bind(name, meta, live)

    def _bind_qkv(self, name: str, meta: dict, live: str, layer: _Layer) -> TensorBinding:
        qkv = layer.layer.qkv_proj
        if qkv.bias is not None:
            raise ValueError(f"GPU delta does not admit biased Qwen4 QKV projections: {name}")
        view, slices = qkv_target(qkv.weight, qkv, _QKV_SHARDS[_leaf(live)], meta["shape"])
        binding = self.parameters.bind_view(name, meta, qkv, view, slices)
        self.parameters.aliases.declare(name, f"{layer.prefix}.qkv_proj.weight", binding, qkv.weight)
        return binding

    def _declare_gdn_in_proj_alias(self, name: str, binding: TensorBinding, layer: _Layer, module_name: str, param) -> None:
        fused = layer.layer.linear_attn._fused_in_proj_weight
        if fused is not None:
            group = f"{layer.prefix}.linear_attn._fused_in_proj_weight"
            buffer = fused
        else:
            group = f"{layer.prefix}.linear_attn.{module_name}.weight"
            buffer = param
        self.parameters.aliases.declare(name, group, binding, buffer)

    def _bind_gdn_qkv(self, name: str, meta: dict, live: str, layer: _Layer) -> TensorBinding:
        qkvz = layer.layer.linear_attn.in_proj_qkvz
        _require_canonical_dtype(meta)
        _require_unquantized(name, qkvz)
        sizes = list(qkvz.output_sizes)
        if len(sizes) != 4 or len(meta["shape"]) != 2 or meta["shape"][0] != sum(sizes[:3]):
            raise ValueError(f"unsupported Qwen4 GDN in_proj_qkv geometry: {name}")
        cols = meta["shape"][1]
        segments = []
        src_offset = 0
        for shard_id in (0, 1, 2):
            shard_rows = sizes[shard_id]
            view, shard_slices = merged_column_target(qkvz.weight, qkvz, shard_id, [shard_rows, cols])
            r0, r1 = shard_slices[0]
            segments.append(DestinationSegment(((src_offset + r0, src_offset + r1), (0, cols)), (_byte_view(view),)))
            src_offset += shard_rows
        binding = TensorBinding(
            name,
            meta["dtype"],
            tuple(meta["shape"]),
            _full_slices(meta["shape"]),
            (qkvz.weight,),
            encoding=meta["encoding"],
            segments=tuple(segments),
            live_name=live,
        )
        self._declare_gdn_in_proj_alias(name, binding, layer, "in_proj_qkvz", qkvz.weight)
        return binding

    def _bind_gdn_z(self, name: str, meta: dict, live: str, layer: _Layer) -> TensorBinding:
        qkvz = layer.layer.linear_attn.in_proj_qkvz
        view, slices = merged_column_target(qkvz.weight, qkvz, 3, meta["shape"])
        binding = self.parameters.bind_view(name, meta, qkvz, view, slices)
        self._declare_gdn_in_proj_alias(name, binding, layer, "in_proj_qkvz", qkvz.weight)
        return binding

    def _bind_gdn_ba(self, name: str, meta: dict, live: str, layer: _Layer) -> TensorBinding:
        ba = layer.layer.linear_attn.in_proj_ba
        view, slices = merged_column_target(ba.weight, ba, _GDN_BA_SHARDS[_leaf(live)], meta["shape"])
        binding = self.parameters.bind_view(name, meta, ba, view, slices)
        self._declare_gdn_in_proj_alias(name, binding, layer, "in_proj_ba", ba.weight)
        return binding

    def _bind_gdn_conv(self, name: str, meta: dict, live: str, layer: _Layer) -> TensorBinding:
        attn = layer.layer.linear_attn
        conv = attn.conv1d
        _require_canonical_dtype(meta)
        _require_unquantized(name, conv)
        tp_rank, tp_size = attn.attn_tp_rank, attn.attn_tp_size
        parts = (attn.key_dim, attn.key_dim, attn.value_dim)
        if any(part % tp_size for part in parts):
            raise ValueError(f"Qwen4 GDN conv1d dimensions must divide attention TP group: {name}")
        kernel_size = attn.conv_kernel_size
        if (
            list(meta["shape"]) != [sum(parts), 1, kernel_size]
            or tuple(conv.weight.shape) != (sum(parts) // tp_size, 1, kernel_size)
        ):
            raise ValueError(f"unsupported Qwen4 GDN conv1d geometry: {name}")
        segments = []
        src_offset = 0
        dst_offset = 0
        for part in parts:
            width = part // tp_size
            src_start = src_offset + tp_rank * width
            view = conv.weight.narrow(0, dst_offset, width)
            segments.append(
                DestinationSegment(
                    ((src_start, src_start + width), (0, 1), (0, kernel_size)),
                    (_byte_view(view),),
                )
            )
            src_offset += part
            dst_offset += width
        return TensorBinding(
            name,
            meta["dtype"],
            tuple(meta["shape"]),
            _full_slices(meta["shape"]),
            (conv.weight,),
            encoding=meta["encoding"],
            segments=tuple(segments),
            live_name=live,
        )

    def _bind_gdn_head_vec(self, name: str, meta: dict, live: str, layer: _Layer) -> TensorBinding:
        attn = layer.layer.linear_attn
        leaf = live.rsplit(".", 1)[-1]
        param = attn.A_log if leaf == "A_log" else attn.dt_bias
        tp_rank, tp_size = attn.attn_tp_rank, attn.attn_tp_size
        rows = param.shape[0]
        if param.ndim != 1 or [rows * tp_size] != list(meta["shape"]):
            raise ValueError(f"unsupported Qwen4 GDN head-vector geometry: {name}")
        return self.parameters.bind_view(name, meta, attn, param, [[tp_rank * rows, (tp_rank + 1) * rows]])
