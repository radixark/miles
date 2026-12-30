"""Unit tests for the experimental-FSDP HF-compat fixes (CPU-only, no GPU/sglang).

Covers:
  * F9 weight-sync: batched MoE expert params are unfused through transformers' own
    reverse conversion (``revert_weight_conversion``) into the per-expert names
    SGLang expects, with the correct gate/up row split, contiguous tensors, and
    only for the right model types. These tests pin the HF revert output to the
    on-disk dialect; any upstream drift in the qwen2_moe conversion family or in
    per-tensor revert semantics turns them red.
"""

import itertools
import sys
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils import hf_weight_iterator
from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.specs import _ADAPTERS, resolve_arch_adapter
from miles.backends.fsdp_utils.adaptations.weight_bridge import unfuse_batched_experts


def _adapter(model_type):
    return resolve_arch_adapter(SimpleNamespace(model_type=model_type))


def _packed_boundaries(*lengths, pad=0):
    """The boundary fields `get_batch` records for documents of these lengths, then its pad segment."""
    cu_seqlens_host = tuple(itertools.accumulate([*lengths, *([pad] if pad else [])], initial=0))
    return dict(
        cu_seqlens=torch.tensor(cu_seqlens_host, dtype=torch.int32),
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max(lengths + (pad,)),
        num_documents=len(lengths),
    )


@pytest.fixture(scope="module")
def tiny_qwen3_moe():
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe import Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=2,
        num_experts_per_tok=2,
        vocab_size=64,
        decoder_sparse_step=1,
        head_dim=4,
    )
    return Qwen3MoeForCausalLM(cfg)


def test_unfuse_gate_up_proj_rows_and_names(tiny_qwen3_moe):
    # [E=2, 2*inter=6, H=4]: fused rows are [gate(:3) | up(3:)]
    E, inter, H = 2, 3, 4
    full = torch.arange(E * 2 * inter * H, dtype=torch.float32).reshape(E, 2 * inter, H)
    out = dict(unfuse_batched_experts("model.layers.0.mlp.experts.gate_up_proj", full, tiny_qwen3_moe))

    assert set(out) == {
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
    }
    for e in range(E):
        g = out[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"]
        u = out[f"model.layers.0.mlp.experts.{e}.up_proj.weight"]
        assert g.shape == (inter, H) and u.shape == (inter, H)
        torch.testing.assert_close(g, full[e, :inter, :])
        torch.testing.assert_close(u, full[e, inter:, :])
        assert g.is_contiguous() and u.is_contiguous()


def test_unfuse_down_proj(tiny_qwen3_moe):
    E, H, inter = 2, 4, 3
    full = torch.arange(E * H * inter, dtype=torch.float32).reshape(E, H, inter)
    out = dict(unfuse_batched_experts("model.layers.5.mlp.experts.down_proj", full, tiny_qwen3_moe))
    assert set(out) == {
        "model.layers.5.mlp.experts.0.down_proj.weight",
        "model.layers.5.mlp.experts.1.down_proj.weight",
    }
    for e in range(E):
        d = out[f"model.layers.5.mlp.experts.{e}.down_proj.weight"]
        assert d.shape == (H, inter)
        torch.testing.assert_close(d, full[e])
        assert d.is_contiguous()


def test_unfuse_glm4_moe_lite_same_family():
    # glm4_moe_lite shares qwen3_moe's conversion family (qwen2_moe); its real batched
    # params must unfuse to the same per-expert dialect.
    from transformers import Glm4MoeLiteConfig
    from transformers.models.glm4_moe_lite import Glm4MoeLiteForCausalLM

    cfg = Glm4MoeLiteConfig(
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        n_routed_experts=2,
        num_experts_per_tok=2,
        vocab_size=64,
        first_k_dense_replace=1,
        n_shared_experts=1,
        head_dim=4,
    )
    model = Glm4MoeLiteForCausalLM(cfg)
    name = "model.layers.1.mlp.experts.gate_up_proj"
    full = model.state_dict()[name]
    E, two_inter = full.shape[0], full.shape[1]
    out = dict(unfuse_batched_experts(name, full, model))
    assert set(out) == {
        f"model.layers.1.mlp.experts.{e}.{proj}.weight" for e in range(E) for proj in ("gate_proj", "up_proj")
    }
    for e in range(E):
        torch.testing.assert_close(
            out[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"], full[e, : two_inter // 2, :]
        )
        torch.testing.assert_close(out[f"model.layers.1.mlp.experts.{e}.up_proj.weight"], full[e, two_inter // 2 :, :])


def test_param_transform_gating():
    def applies(name, param, model_type):
        return _adapter(model_type).param_transform(name, param) is not None

    gate_up = torch.zeros(2, 6, 4)
    name = "model.layers.0.mlp.experts.gate_up_proj"
    # only for model types whose SGLang loader expects per-expert weights
    assert applies(name, gate_up, "qwen3_moe")
    assert not applies(name, gate_up, "qwen3_5_moe")  # consumes batched directly
    assert not applies(name, gate_up, "qwen3")  # dense
    # non-expert params are never split
    assert not applies("model.layers.0.self_attn.q_proj.weight", torch.zeros(4, 4), "qwen3_moe")
    # 2D tensor named like an expert param is not the batched layout
    assert not applies(name, torch.zeros(6, 4), "qwen3_moe")


def test_the_iterator_streams_params_without_a_transform_unchanged():
    from types import SimpleNamespace
    from unittest.mock import patch

    embed = torch.zeros(4, 4)
    experts = torch.zeros(2, 6, 4)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe"),
        state_dict=lambda: {"model.embed_tokens.weight": embed, "model.layers.0.mlp.experts.gate_up_proj": experts},
    )
    iterator = object.__new__(hf_weight_iterator.FSDPHfWeightIterator)
    iterator.model = model
    iterator.args = SimpleNamespace(update_weight_buffer_size=1 << 30)
    iterator._sync_dtypes = {}
    iterator._arch_adapter = _adapter("qwen3_5_moe")
    with patch.object(hf_weight_iterator, "gather_full_param", lambda t, async_op=False: t):
        units = list(iterator._iter_hf_param_units(None, materialize=True))
    assert [[name for name, _ in unit] for unit in units] == [
        ["model.embed_tokens.weight"],
        ["model.layers.0.mlp.experts.gate_up_proj"],
    ]
    assert units[0][0][1] is embed and units[1][0][1] is experts


def test_every_model_type_has_one_adapter():
    model_types = [model_type for adapter in _ADAPTERS for model_type in adapter.model_types]
    assert len(model_types) == len(set(model_types))


def test_unknown_model_type_runs_the_stock_hf_path():
    adapter = _adapter("some_remote_lm")
    assert type(adapter) is ArchAdapter
    assert not adapter.verified and adapter.routing_replay is None


def test_qwen3_moe_class_patch_is_inert_outside_true_on_policy():
    # Batched experts need no off-mode patch under the pinned transformers version.
    _adapter("qwen3_moe").patch_classes(SimpleNamespace(true_on_policy_mode=False))


def test_validate_hf_config_rejects_fp8_checkpoints():
    from miles.backends.fsdp_utils.adaptations.config_checks import validate_hf_config

    cfg = SimpleNamespace(model_type="qwen3", quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="fp8-quantized checkpoint"):
        validate_hf_config(cfg, verified=True, rank=0)


@pytest.mark.parametrize("model_type", ["glm4_moe_lite", "nemotron_h", "qwen3", "qwen3_moe", "qwen3_vl"])
def test_verified_model_types_validate_silently(model_type, caplog):
    from miles.backends.fsdp_utils.adaptations.config_checks import validate_hf_config

    cfg = SimpleNamespace(model_type=model_type)
    validate_hf_config(cfg, verified=_adapter(model_type).verified, rank=0)

    assert not caplog.records


def test_verified_model_types_match_recorded_validation():
    verified = {model_type for adapter in _ADAPTERS if adapter.verified for model_type in adapter.model_types}
    assert verified == {"glm4_moe_lite", "nemotron_h", "qwen3", "qwen3_moe", "qwen3_vl"}


def test_unverified_model_type_warns_once_on_rank_zero(caplog):
    from miles.backends.fsdp_utils.adaptations.config_checks import validate_hf_config

    validate_hf_config(SimpleNamespace(model_type="qwen3_5_moe"), verified=False, rank=0)

    assert len(caplog.records) == 1
    assert "model_type='qwen3_5_moe' has no recorded FSDP validation" in caplog.text


def test_unverified_model_type_is_silent_on_nonzero_rank(caplog):
    from miles.backends.fsdp_utils.adaptations.config_checks import validate_hf_config

    validate_hf_config(SimpleNamespace(model_type="qwen3_5_moe"), verified=False, rank=1)

    assert not caplog.records


def test_packed_seq_context_boundaries():
    # The shared boundary derivation (formerly duplicated verbatim in nemotron_h.py + qwen3_5_moe.py).
    from miles.backends.fsdp_utils.adaptations.packing import packed_seq_context

    # single document / non-packed / wrong shape -> None (packing is a no-op)
    assert packed_seq_context(None) is None
    assert packed_seq_context(torch.arange(8).view(1, 8)) is None  # one doc, never resets to 0
    assert packed_seq_context(torch.arange(8)) is None  # not [1, T]
    assert packed_seq_context(torch.zeros(2, 4, dtype=torch.long)) is None  # batch > 1

    # three packed docs of length 3, 2, 4 -> position_ids reset to 0 at each start
    pos = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2, 3]])
    ctx = packed_seq_context(pos)
    assert ctx is not None
    assert ctx.cu_seqlens.tolist() == [0, 3, 5, 9]
    assert ctx.cu_seqlens.dtype == torch.int32
    assert ctx.seq_idx.tolist() == [[0, 0, 0, 1, 1, 2, 2, 2, 2]]
    assert ctx.seq_idx.dtype == torch.int32
    assert ctx.seq_idx.shape == (1, 9)
    assert ctx.max_seqlen == 4


def test_nemotron_attention_reuses_precomputed_max_seqlen(monkeypatch):
    from types import ModuleType, SimpleNamespace

    from miles.backends.fsdp_utils.models import nemotron_h

    flash_calls = {}
    flash_attn = ModuleType("flash_attn")

    def flash_attn_varlen_func(q, k, v, **kwargs):
        flash_calls.update(kwargs)
        return q

    flash_attn.flash_attn_varlen_func = flash_attn_varlen_func
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)

    class UnreadableCuSeqlens:
        def __getitem__(self, key):
            raise AssertionError("attention must not recompute max_seqlen from cu_seqlens")

    cu_seqlens = UnreadableCuSeqlens()
    ctx = SimpleNamespace(cu_seqlens=cu_seqlens, seq_idx=None, max_seqlen=3)
    monkeypatch.setattr(nemotron_h, "packed_seq_context", lambda position_ids: ctx)

    class DummyMixer(torch.nn.Module):
        pass

    class DummyAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 2
            self.q_proj = torch.nn.Identity()
            self.k_proj = torch.nn.Identity()
            self.v_proj = torch.nn.Identity()
            self.o_proj = torch.nn.Identity()

        def forward(self, hidden_states, *args, **kwargs):
            raise AssertionError("packed attention should use flash_attn_varlen_func")

    class DummyCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = DummyAttention()

        def forward(self, hidden_states, position_ids=None):
            return self.attn(hidden_states)

    nemotron_h._patch_attn_forward(DummyAttention)
    nemotron_h._patch_causallm_forward(DummyCausalLM, DummyMixer, DummyAttention)

    model = DummyCausalLM()
    output, _ = model(torch.ones(1, 3, 2), position_ids=torch.zeros(1, 3, dtype=torch.long))

    assert output.shape == (1, 3, 2)
    assert flash_calls["cu_seqlens_q"] is cu_seqlens
    assert flash_calls["max_seqlen_q"] == 3
    assert flash_calls["max_seqlen_k"] == 3


def test_nemotron_pattern_to_list_repair():
    # sglang's import monkeypatches NemotronHConfig._pattern_to_list to drop unmapped chars, deleting
    # every '-' (MLP) layer; the config-time repair must restore the full mapping, and must leave a
    # healthy implementation untouched.
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

    from miles.backends.fsdp_utils.adaptations.specs.nemotron_h import _repair_pattern_to_list

    original = NemotronHConfig.__dict__["_pattern_to_list"]
    healthy = staticmethod(
        lambda pattern: [{"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}[c] for c in pattern]
    )
    broken = staticmethod(
        lambda pattern: [{"M": "mamba", "E": "moe", "*": "attention"}[c] for c in pattern if c in "ME*"]
    )
    try:
        NemotronHConfig._pattern_to_list = healthy
        _repair_pattern_to_list()
        assert NemotronHConfig.__dict__["_pattern_to_list"] is healthy

        NemotronHConfig._pattern_to_list = broken
        _repair_pattern_to_list()
        assert NemotronHConfig._pattern_to_list("M-*E") == ["mamba", "mlp", "attention", "moe"]
    finally:
        NemotronHConfig._pattern_to_list = original


def test_hf_packing_kwargs_match_the_padding_free_collator():
    from transformers import DataCollatorWithFlattening

    from miles.backends.fsdp_utils.adaptations.packing import HF_PACKING_KWARG_NAMES, hf_packing_kwargs

    collator = DataCollatorWithFlattening(return_tensors="pt", return_flash_attn_kwargs=True, return_seq_idx=True)
    flattened = collator([{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}, {"input_ids": [6, 7, 8, 9]}])
    boundaries = _packed_boundaries(3, 2, 4)
    del boundaries["num_documents"]
    kwargs = hf_packing_kwargs(**boundaries)

    assert set(kwargs) == HF_PACKING_KWARG_NAMES
    for name, value in kwargs.items():
        expected = flattened[name]
        if isinstance(expected, torch.Tensor):
            assert value.dtype == expected.dtype and torch.equal(value, expected), name
        else:
            assert value == expected, name


@pytest.mark.parametrize("pad", [0, 1, 7])
def test_attention_boundaries_are_the_ones_hf_derives_from_position_ids(pad):
    """True-on-policy's bitwise match relies on HF's own boundaries; a max_length below a segment's length
    would leave its rows unwritten, as a 7-token pad tail kept as one segment would."""
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

    from miles.backends.fsdp_utils.adaptations.packing import hf_attention_packing_kwargs

    boundaries = _packed_boundaries(3, 2, pad=pad)
    del boundaries["max_seqlen"]
    kwargs = hf_attention_packing_kwargs(**boundaries)
    position_ids = torch.tensor([[0, 1, 2, 0, 1, *([0] * pad)]])
    (hf_cu_seqlens, _), (hf_max_length, _) = prepare_fa_kwargs_from_position_ids(position_ids)

    assert kwargs["cu_seq_lens_q"].tolist() == hf_cu_seqlens.tolist()
    assert type(kwargs["max_length_q"]) is int and kwargs["max_length_q"] == int(hf_max_length) == 3


def test_each_arch_passes_the_packing_kwargs_its_modeling_reads():
    boundaries = _packed_boundaries(2, 3)
    for model_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"):
        assert "seq_idx" in _adapter(model_type).packing_kwargs(**boundaries), model_type
    # stock HF attention: varlen boundaries, max_length an int
    for model_type in ("glm4_moe_lite", "qwen3", "qwen3_moe", "qwen3_vl"):
        kwargs = _adapter(model_type).packing_kwargs(**boundaries)
        assert set(kwargs) == {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"}, model_type
        assert type(kwargs["max_length_q"]) is int and kwargs["max_length_q"] == 3, model_type
    # NemotronH resets through its own patch; other archs (including remote code) keep their stock inputs.
    for model_type in ("nemotron_h", "some_remote_lm"):
        assert _adapter(model_type).packing_kwargs(**boundaries) == {}, model_type


def test_qwen3_attention_receives_the_packed_boundaries(monkeypatch):
    """Without them HF re-derives the boundaries per layer and hands FlashAttention-4 a tensor max_length."""
    from transformers import AttentionInterface, Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    seen = []

    def attention_stand_in(module, query, key, value, attention_mask, scaling=None, **kwargs):
        seen.append(kwargs)
        out = torch.nn.functional.scaled_dot_product_attention(query, key, value, scale=scaling, enable_gqa=True)
        return out.transpose(1, 2), None

    # not a "flash" name, which transformers would resolve to a real FlashAttention kernel
    monkeypatch.setitem(AttentionInterface._global_mapping, "attention_stand_in", attention_stand_in)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    cfg._attn_implementation = "attention_stand_in"
    model = Qwen3ForCausalLM(cfg).eval()

    with torch.no_grad():
        model(
            input_ids=torch.arange(5).view(1, 5),
            position_ids=torch.tensor([[0, 1, 2, 0, 1]]),
            **_adapter("qwen3").packing_kwargs(**_packed_boundaries(3, 2)),
        )

    assert len(seen) == cfg.num_hidden_layers
    for kwargs in seen:
        assert kwargs["cu_seq_lens_q"].tolist() == [0, 3, 5]
        assert type(kwargs["max_length_q"]) is int and kwargs["max_length_q"] == 3


def test_qwen3_vl_keeps_packing_kwargs_out_of_its_vision_tower():
    """The text rows' packing kwargs must not reach the vision tower."""
    calls = []

    class Tower(torch.nn.Module):
        def forward(self, pixels, **kwargs):
            calls.append(kwargs)

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.visual = Tower()
    adapter = _adapter("qwen3_vl")
    adapter.patch_model(model, None)
    wrapped = model.model.visual.forward
    adapter.patch_model(model, None)
    assert model.model.visual.forward is wrapped  # idempotent across the actor and ref model

    model.model.visual(None, grid_thw=1, **adapter.packing_kwargs(**_packed_boundaries(3, 2)))
    assert calls == [{"grid_thw": 1}]


_TINY_QWEN3_5_TEXT = dict(
    vocab_size=64,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    layer_types=["linear_attention", "full_attention"],
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=4,
    linear_value_head_dim=4,
)


def test_gated_deltanet_kernels_receive_packed_boundaries(monkeypatch):
    # HF's Qwen3.5 forwards the padding-free kwargs to its GatedDeltaNet kernels; no patch in between.
    import torch.nn.functional as F
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cfg = Qwen3_5TextConfig(**_TINY_QWEN3_5_TEXT)
    cfg._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(cfg).eval()
    _adapter("qwen3_5_text").patch_model(model, None)  # text-only: no vision tower to guard
    seen = {}

    def conv(x, weight, bias, activation=None, seq_idx=None, **kwargs):
        seen["seq_idx"] = seq_idx
        return F.silu(F.conv1d(F.pad(x, (weight.shape[-1] - 1, 0)), weight.unsqueeze(1), bias, groups=x.shape[1]))

    chunk = modeling_qwen3_5.torch_chunk_gated_delta_rule

    def chunk_rule(*args, cu_seqlens=None, **kwargs):
        seen["cu_seqlens"] = cu_seqlens
        return chunk(*args, **kwargs)

    # The GatedDeltaNet forward calls these module-level kernels, which transformers resolves at import.
    monkeypatch.setattr(modeling_qwen3_5, "causal_conv1d_fn", conv)
    monkeypatch.setattr(modeling_qwen3_5, "torch_chunk_gated_delta_rule", chunk_rule)

    packing_kwargs = _adapter("qwen3_5_text").packing_kwargs(**_packed_boundaries(3, 2))
    with torch.no_grad():
        model(input_ids=torch.arange(5).view(1, 5), position_ids=torch.tensor([[0, 1, 2, 0, 1]]), **packing_kwargs)

    assert seen["cu_seqlens"].tolist() == [0, 3, 5]
    assert seen["seq_idx"].tolist() == [[0, 0, 0, 1, 1]]


def test_qwen3_5_vision_tower_never_sees_language_model_packing_kwargs(monkeypatch):
    """HF hands the language model's kwargs to the vision tower. Its flash attention overrides the
    boundary kwargs with its own, but the rest (`seq_idx`) still arrives unless the guard drops it."""
    import torch.nn.functional as F
    from transformers import AttentionInterface, Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    vision_calls = []

    def flash_stand_in(module, query, key, value, attention_mask, scaling=None, cu_seq_lens_q=None, **kwargs):
        vision_calls.append({"cu_seq_lens_q": cu_seq_lens_q.tolist(), **kwargs})
        return F.scaled_dot_product_attention(query, key, value, scale=scaling).transpose(1, 2), None

    # a "flash" name sends the vision tower down its varlen branch without needing flash-attn on CPU
    monkeypatch.setitem(AttentionInterface._global_mapping, "flash_stand_in", flash_stand_in)
    cfg = Qwen3_5Config(
        text_config=_TINY_QWEN3_5_TEXT,
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            in_channels=3,
            out_hidden_size=16,
            num_position_embeddings=16,
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    model.config.text_config._attn_implementation = "eager"
    model.config.vision_config._attn_implementation = "flash_stand_in"

    # doc 0 is text; doc 1 holds one image whose 2x2 patch grid merges into one token
    adapter = _adapter("qwen3_5")
    inputs = dict(
        input_ids=torch.tensor([[1, 2, 3, 62, 60, 63, 4]]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 2, 3]]),
        pixel_values=torch.randn(4, 3 * 2 * 2 * 2),
        image_grid_thw=torch.tensor([[1, 2, 2]]),
        **adapter.packing_kwargs(**_packed_boundaries(3, 4)),
    )
    with torch.no_grad():
        model(**inputs)
        assert "seq_idx" in vision_calls.pop()  # unguarded, the text rows' document ids reach the tower

        adapter.patch_model(model, None)
        wrapped = model.model.visual.forward
        adapter.patch_model(model, None)
        assert model.model.visual.forward is wrapped  # idempotent across the actor and ref model
        model(**inputs)

    (call,) = vision_calls
    assert call["cu_seq_lens_q"] == [0, 4]  # the image's own patch boundaries, not the packed text rows
    assert "seq_idx" not in call


import transformers
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor


def _model_cls(**config_fields):
    actor = object.__new__(FSDPTrainRayActor)
    actor.hf_config = SimpleNamespace(**config_fields)
    return actor._get_model_cls()


def test_native_vlm_routes_to_image_text_to_text():
    # Qwen3-VL: multimodal, no auto_map, resolves through the transformers registry.
    assert _model_cls(model_type="qwen3_vl", vision_config={"depth": 24}) is AutoModelForImageTextToText


def test_remote_code_multimodal_without_i2t_in_auto_map_routes_to_causal_lm():
    # Kimi-K2.5 ships a vision_config but its remote code only maps AutoModelForCausalLM,
    # so asking for AutoModelForImageTextToText raises "Unrecognized configuration".
    cls = _model_cls(
        model_type="kimi_k25",
        vision_config={"init_pos_emb_height": 64},
        auto_map={
            "AutoConfig": "configuration_kimi.KimiK25Config",
            "AutoModel": "modeling_kimi.KimiK25Model",
            "AutoModelForCausalLM": "modeling_kimi.KimiK25ForCausalLM",
        },
    )
    assert cls is AutoModelForCausalLM


def test_remote_code_multimodal_declaring_i2t_routes_to_image_text_to_text():
    cls = _model_cls(
        model_type="some_remote_vlm",
        vision_config={"depth": 8},
        auto_map={"AutoModelForImageTextToText": "modeling_x.XForConditionalGeneration"},
    )
    assert cls is AutoModelForImageTextToText


def test_text_only_remote_code_routes_to_causal_lm():
    cls = _model_cls(model_type="some_remote_lm", auto_map={"AutoModelForCausalLM": "modeling_x.XForCausalLM"})
    assert cls is AutoModelForCausalLM


def test_native_causal_lm_resolves_concrete_class():
    assert _model_cls(model_type="qwen3") is transformers.Qwen3ForCausalLM


@pytest.mark.skip(reason="Snapshot testing is disabled by op48-277")
def test_first_training_snapshot_is_recorded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """FSDP records its trainer configuration only at the first training entry."""
    from miles.backends.fsdp_utils import actor as actor_module

    actor = object.__new__(FSDPTrainRayActor)
    actor.args = object()
    actor.role = "actor"
    actor._config_snapshot_train_recorded = False
    recorded = []
    monkeypatch.setattr(actor_module.ConfigSnapshotDumper, "dump", lambda **values: recorded.append(values))
    actor._before_train()
    actor._before_train()
    assert recorded == [{"stage": "train_first_step", "config": {"args": actor.args, "role": "actor"}}]


def test_a_model_on_sdpa_gets_no_varlen_kwargs_and_flash_still_does():
    """sdpa takes the boundaries from position_ids, so the varlen tensors would only add device ops."""
    boundaries = _packed_boundaries(3, 2)
    for model_type in ("glm4_moe_lite", "qwen3", "qwen3_moe", "qwen3_vl"):
        assert _adapter(model_type).packing_kwargs(**boundaries, attn_implementation="sdpa") == {}, model_type
        assert "cu_seq_lens_q" in _adapter(model_type).packing_kwargs(
            **boundaries, attn_implementation="flash_attention_2"
        ), model_type
    # GatedDeltaNet reads its kwargs for every attention implementation
    assert "seq_idx" in _adapter("qwen3_5").packing_kwargs(**boundaries, attn_implementation="sdpa")


def _tiny_qwen3_on_sdpa():
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).eval()


_DOCUMENTS = (3, 2)


def _packed_documents(position_ids=None):
    """Two documents packed as FSDP feeds them: positions restart at each document, no attention mask, no cache."""
    input_ids = torch.randint(0, 64, (1, sum(_DOCUMENTS)), generator=torch.Generator().manual_seed(1))
    if position_ids is None:
        position_ids = torch.cat([torch.arange(length) for length in _DOCUMENTS]).view(1, -1)
    return dict(input_ids=input_ids, position_ids=position_ids, attention_mask=None, use_cache=False)


def _each_document_alone(model, inputs):
    """The logits of every document run alone, in packed order."""
    documents = inputs["input_ids"].split(_DOCUMENTS, dim=1)
    return torch.cat(
        [
            model(input_ids=document, position_ids=torch.arange(document.size(1)).view(1, -1), use_cache=False).logits
            for document in documents
        ],
        dim=1,
    )


def test_qwen3_on_sdpa_gives_the_same_logits_without_the_varlen_kwargs():
    """HF's sdpa attention does not read the kwargs, and the packed run attends within each document."""
    model = _tiny_qwen3_on_sdpa()
    inputs = _packed_documents()
    with torch.no_grad():
        with_kwargs = model(**inputs, **_adapter("qwen3").packing_kwargs(**_packed_boundaries(*_DOCUMENTS))).logits
        without = model(**inputs).logits
        alone = _each_document_alone(model, inputs)
    torch.testing.assert_close(without, with_kwargs, rtol=0, atol=0)
    torch.testing.assert_close(without, alone, rtol=1e-5, atol=1e-6)


def test_qwen3_on_sdpa_attends_across_documents_whose_positions_do_not_restart():
    """The control of the test above: with positions that do not restart, the second document attends to the first."""
    model = _tiny_qwen3_on_sdpa()
    inputs = _packed_documents(position_ids=torch.arange(sum(_DOCUMENTS)).view(1, -1))
    with torch.no_grad():
        packed = model(**inputs).logits
        alone = _each_document_alone(model, inputs)
    first = _DOCUMENTS[0]
    torch.testing.assert_close(packed[:, :first], alone[:, :first], rtol=1e-5, atol=1e-6)  # causal: nothing before
    assert (packed[:, first:] - alone[:, first:]).abs().max() > 1e-2


def test_a_per_tower_attention_mapping_keeps_the_varlen_kwargs():
    """HF accepts {"text_config": ..., "vision_config": ...}; the text tower's choice is not judged here."""
    kwargs = _adapter("qwen3_vl").packing_kwargs(
        **_packed_boundaries(3, 2), attn_implementation={"text_config": "sdpa", "vision_config": "eager"}
    )
    assert "cu_seq_lens_q" in kwargs


def _tiny_model_on_sdpa(model_type):
    """A tiny random model for an adapter that passes no varlen kwargs on sdpa (Qwen3-VL: its text tower)."""
    torch.manual_seed(0)
    sizes = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    if model_type == "qwen3":
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

        cfg, cls = Qwen3Config(**sizes), Qwen3ForCausalLM
    elif model_type == "qwen3_moe":
        from transformers import Qwen3MoeConfig
        from transformers.models.qwen3_moe import Qwen3MoeForCausalLM

        moe = dict(moe_intermediate_size=8, num_experts=2, num_experts_per_tok=2, decoder_sparse_step=1)
        cfg, cls = Qwen3MoeConfig(**sizes, **moe), Qwen3MoeForCausalLM
    elif model_type == "glm4_moe_lite":
        from transformers import Glm4MoeLiteConfig
        from transformers.models.glm4_moe_lite import Glm4MoeLiteForCausalLM

        moe = dict(
            moe_intermediate_size=8,
            n_routed_experts=2,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            n_shared_experts=1,
        )
        # its attention has as many key-value heads as attention heads, and its own head sizes
        attention = dict(num_key_value_heads=4, qk_nope_head_dim=4, v_head_dim=8, kv_lora_rank=8)
        cfg, cls = Glm4MoeLiteConfig(**{**sizes, **moe, **attention}), Glm4MoeLiteForCausalLM
    else:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

        cfg, cls = Qwen3VLTextConfig(**sizes), Qwen3VLTextModel
    cfg._attn_implementation = "sdpa"
    return cls(cfg).eval()


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_moe", "glm4_moe_lite", "qwen3_vl"])
def test_each_adapter_without_varlen_kwargs_on_sdpa_gives_the_same_outputs_and_keeps_documents_apart(model_type):
    """Three packed documents and a pad tail, as the FSDP actor feeds them; the control: positions do not restart."""
    lengths, pad = (5, 3, 4), 4
    model = _tiny_model_on_sdpa(model_type)
    input_ids = torch.randint(0, 64, (1, sum(lengths) + pad), generator=torch.Generator().manual_seed(1))
    position_ids = torch.cat([*(torch.arange(n) for n in lengths), torch.zeros(pad, dtype=torch.long)]).view(1, -1)
    inputs = dict(input_ids=input_ids, position_ids=position_ids, attention_mask=None, use_cache=False)
    boundaries = _packed_boundaries(*lengths, pad=pad)
    adapter = _adapter(model_type)

    def outputs(**model_inputs):
        result = model(**model_inputs)
        return result.logits if hasattr(result, "logits") else result.last_hidden_state

    with torch.no_grad():
        before = outputs(**inputs, **adapter.packing_kwargs(**boundaries))
        on_sdpa = outputs(**inputs, **adapter.packing_kwargs(**boundaries, attn_implementation="sdpa"))
        alone = torch.cat(
            [
                outputs(input_ids=doc, position_ids=torch.arange(doc.size(1)).view(1, -1), use_cache=False)
                for doc in input_ids[:, : sum(lengths)].split(lengths, dim=1)
            ],
            dim=1,
        )
        one_document = outputs(**{**inputs, "position_ids": torch.arange(sum(lengths) + pad).view(1, -1)})
    assert "cu_seq_lens_q" in adapter.packing_kwargs(**boundaries)
    assert adapter.packing_kwargs(**boundaries, attn_implementation="sdpa") == {}
    torch.testing.assert_close(on_sdpa, before, rtol=0, atol=0)
    torch.testing.assert_close(on_sdpa[:, : sum(lengths)], alone, rtol=1e-5, atol=1e-6)
    first = lengths[0]
    torch.testing.assert_close(one_document[:, :first], alone[:, :first], rtol=1e-5, atol=1e-6)  # nothing before
    assert (one_document[:, first : sum(lengths)] - alone[:, first:]).abs().max() > 1e-2
