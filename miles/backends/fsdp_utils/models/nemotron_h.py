"""Reset NemotronH Mamba2 (conv+SSM) and attention state at packed-document boundaries (FSDP packing).

Transformers 5.19 receives boundaries from the architecture adapter. Its torch reference kernels
ignore seq_idx, so run those mixers per document. Legacy mixers with cuda_kernels_forward instead
need the position_ids patch below.
"""

import functools
import inspect
import itertools
import logging
import sys

import torch

from miles.backends.fsdp_utils.adaptations.packing import HF_PACKING_KWARG_NAMES, packed_seq_context

logger = logging.getLogger(__name__)

# Set per attention-mixer instance by plugins/hf_kernels/binders.py; read per forward.
HUB_VARLEN_ATTR = "_hub_flash_attn_varlen_func"


def _has_packed_mamba_kernels():
    """Mirror HF 5.19's import and keyword filtering. Package metadata alone misses broken extensions."""
    try:
        from causal_conv1d import causal_conv1d_fn
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined

        kernels = (causal_conv1d_fn, mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined)
        return all("seq_idx" in inspect.signature(fn).parameters for fn in kernels)
    except Exception as exc:
        # Transformers also falls back on binary incompatibilities, including OSError and RuntimeError.
        logger.info("[fsdp] Cannot load native NemotronH packing kernels: %s", exc)
        return False


def isolate_torch_mamba_documents(model):
    """Keep the native fast path untouched when its kernels can consume document IDs."""
    if _has_packed_mamba_kernels():
        return

    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

    for mixer in model.modules():
        if isinstance(mixer, NemotronHMamba2Mixer) and not getattr(
            mixer.forward, "_splits_documents", False
        ):  # config-access-exempt: the per-instance wrapper marks itself for repeated setup
            mixer.forward = _split_mamba_documents(mixer.forward)


def _split_mamba_documents(forward):
    @functools.wraps(forward)
    def wrapped(hidden_states, cache_params=None, attention_mask=None, **kwargs):
        cu = kwargs.get("cu_seq_lens_q")
        if cu is None or cache_params is not None or kwargs.get("seq_idx") is None:
            return forward(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

        # HF's torch convolution and scan have no seq_idx argument. Start each with empty state
        # while keeping the rest of the model packed, including attention and the output head.
        extra = {k: v for k, v in kwargs.items() if k not in HF_PACKING_KWARG_NAMES}
        if cu.numel() == 2:
            return forward(hidden_states, attention_mask=attention_mask, **extra)
        if not cu.is_cpu:
            raise RuntimeError(
                "Packed NemotronH on an accelerator requires working causal-conv1d and mamba-ssm kernels "
                "with seq_idx support. Check that their extensions load in the training environment."
            )
        outputs = []
        for start, end in itertools.pairwise(cu.tolist()):
            mask = attention_mask[:, start:end] if attention_mask is not None else None
            outputs.append(forward(hidden_states[:, start:end].contiguous(), attention_mask=mask, **extra))
        return torch.cat(outputs, dim=1)

    wrapped._splits_documents = True
    return wrapped


def _inject_seq_idx(fn, seq_idx):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        kwargs["seq_idx"] = seq_idx
        return fn(*args, **kwargs)

    return wrapped


def _patch_mixer_forward(mixer_cls):
    orig = mixer_cls.cuda_kernels_forward
    if getattr(
        orig, "_nemotron_packing", False
    ):  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
        return

    @functools.wraps(orig)
    def cuda_kernels_forward(self, hidden_states, *args, **kwargs):
        seq_idx = getattr(
            self, "_packing_seq_idx", None
        )  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
        cache_params = args[0] if args else kwargs.get("cache_params")
        if seq_idx is None or cache_params is not None:
            return orig(self, hidden_states, *args, **kwargs)
        mod = sys.modules[mixer_cls.__module__]
        saved = {}
        for n in ("causal_conv1d_fn", "mamba_chunk_scan_combined"):
            fn = getattr(mod, n, None)  # config-access-exempt: attribute selected at runtime from n
            if fn is not None:
                saved[n] = fn
                setattr(mod, n, _inject_seq_idx(fn, seq_idx))
        was_training = self.training
        self.training = False  # force the un-fused branch (the fused kernel can't take seq_idx correctly)
        try:
            return orig(self, hidden_states, *args, **kwargs)
        finally:
            self.training = was_training
            for n, fn in saved.items():
                setattr(mod, n, fn)

    cuda_kernels_forward._nemotron_packing = True
    mixer_cls.cuda_kernels_forward = cuda_kernels_forward


def _patch_attn_forward(attn_cls):
    orig = attn_cls.forward
    if getattr(
        orig, "_nemotron_packing", False
    ):  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
        return

    try:
        from flash_attn import flash_attn_varlen_func as native_varlen_func
    except Exception:  # pragma: no cover
        native_varlen_func = None

    @functools.wraps(orig)
    def forward(self, hidden_states, *args, **kwargs):
        cu = getattr(
            self, "_packing_cu_seqlens", None
        )  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
        cache = kwargs.get("past_key_values", kwargs.get("cache_params"))
        # A hub kernel bound on the instance wins over the flash-attn wheel; without either,
        # the packed-document reset below cannot run and attention goes dense across documents.
        varlen_func = (
            getattr(self, HUB_VARLEN_ATTR, None) or native_varlen_func
        )  # config-access-exempt: optional hub kernel is attached to the attention instance at runtime
        if cu is None or cache is not None or varlen_func is None:
            return orig(self, hidden_states, *args, **kwargs)
        # Packed rows arrive as (1, total_tokens, hidden); flash varlen consumes flat
        # (tokens, heads, head_dim) and handles GQA natively, so K/V stay at kv-head count.
        b, q, _ = hidden_states.size()
        qf = self.q_proj(hidden_states).view(b * q, -1, self.head_dim)
        kf = self.k_proj(hidden_states).view(b * q, -1, self.head_dim)
        vf = self.v_proj(hidden_states).view(b * q, -1, self.head_dim)
        ml = self._packing_max_seqlen
        o = varlen_func(qf, kf, vf, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=ml, max_seqlen_k=ml, causal=True)
        return self.o_proj(o.reshape(b, q, -1)), None

    forward._nemotron_packing = True
    attn_cls.forward = forward


def _patch_causallm_forward(causallm_cls, mixer_cls, attn_cls):
    orig = causallm_cls.forward
    if getattr(
        orig, "_nemotron_packing", False
    ):  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
        return
    import inspect

    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def forward(self, *args, **kwargs):
        try:
            position_ids = sig.bind(self, *args, **kwargs).arguments.get("position_ids")
        except TypeError:
            position_ids = kwargs.get("position_ids")
        ctx = packed_seq_context(position_ids)
        cu = ctx.cu_seqlens if ctx is not None else None
        si = ctx.seq_idx if ctx is not None else None
        ml = ctx.max_seqlen if ctx is not None else None
        for mod in self.modules():
            if isinstance(mod, mixer_cls):
                mod._packing_seq_idx = si
            elif attn_cls is not None and isinstance(mod, attn_cls):
                mod._packing_cu_seqlens = cu
                mod._packing_max_seqlen = ml
        return orig(self, *args, **kwargs)

    forward._nemotron_packing = True
    causallm_cls.forward = forward


def apply_nemotron_h_sglang_match_patch(model):
    """Reset NemotronH Mamba2 conv+SSM state AND attention at packed-document boundaries. Idempotent;
    no-op for non-NemotronH models and for single-document (unpacked) forwards."""
    mixer_cls = attn_cls = None
    for mod in model.modules():
        cn = type(mod).__name__
        if (
            mixer_cls is None and cn.endswith("Mamba2Mixer") and hasattr(type(mod), "cuda_kernels_forward")
        ):  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
            mixer_cls = type(mod)
        if (
            attn_cls is None and getattr(mod, "block_type", None) == "attention" and hasattr(mod, "mixer")
        ):  # config-access-exempt: probe Nemotron patch markers and model-specific mixer state
            attn_cls = type(mod.mixer)
    if mixer_cls is None:
        return False
    _patch_mixer_forward(mixer_cls)
    if attn_cls is not None:
        _patch_attn_forward(attn_cls)
    _patch_causallm_forward(type(model), mixer_cls, attn_cls)
    logger.info(
        "[fsdp] NemotronH packed-doc reset applied (mamba seq_idx + attention varlen cu_seqlens); " "mixer=%s attn=%s",
        mixer_cls.__module__,
        attn_cls.__name__ if attn_cls else None,
    )
    return True
