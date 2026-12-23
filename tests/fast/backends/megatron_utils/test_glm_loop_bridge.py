"""GLM LoopLM on the Megatron-Bridge path (miles_plugins/megatron_bridge/glm_loop), with Megatron stubbed.

The cycle-1 attention is checked against a dense build of Z.ai's reference rule: one softmax over [cycle-0 keys
under cycle 0's top-k] ++ [own keys within the sliding window], causal within each row. The bridge is checked for the
flat text config, the loop fields and checkpoint names it hands Megatron, and the layouts its provider refuses.
"""

import importlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from miles.utils.replay_base import indexer_replay_manager, routing_replay_manager
from miles_plugins.models.glm_loop.reference import window_positions

_PACKAGE = "miles_plugins.megatron_bridge.glm_loop"
S, HEADS, LATENT, ROPE, TOPK, WINDOW = 24, 2, 512, 64, 64, 5


def _is_skip_topk_layer(layer_number: int, skip_topk_offset: int, topk_freq: int) -> bool:
    """Megatron's DSA rule (dsa.py): a 1-indexed layer reuses an earlier top-k unless it starts a group."""
    return max(layer_number - max(skip_topk_offset, 1), 0) % topk_freq != 0


def _normalize_varlen_bounds(*, mask, varlen_starts, varlen_ends, key_positions, sk, device):
    if varlen_starts is None:
        return None, None, None
    positions = torch.arange(sk, device=device) if key_positions is None else key_positions.long()
    return varlen_starts.long(), varlen_ends.long(), positions


class _Mapping:
    def __init__(self, megatron_param, hf_param):
        self.megatron_param, self.hf_param = megatron_param, hf_param


class _Registry:
    def __init__(self, *mappings):
        self.mappings = list(mappings)


class _ModelBridge:
    @classmethod
    def register_bridge(cls, **kwargs):
        return lambda bridge: bridge


class _GLM5Bridge:
    """GLM-5's bridge as far as the loop bridge uses it: the provider fields and mappings it reads off the config."""

    def provider_bridge(self, hf_pretrained):
        config = hf_pretrained.config
        return SimpleNamespace(
            num_layers=config.num_hidden_layers,
            dsa_indexer_topk_freq=config.index_topk_freq,
            dsa_indexer_skip_topk_offset=config.index_skip_topk_offset,
            mtp_layers=config.num_nextn_predict_layers,
        )

    def mapping_registry(self):
        last = self.hf_config.num_hidden_layers + self.hf_config.num_nextn_predict_layers - 1
        return _Registry(
            _Mapping("embedding.word_embeddings.weight", "model.embed_tokens.weight"),
            _Mapping("output_layer.weight", "lm_head.weight"),
            _Mapping("decoder.layers.*.mlp.linear_fc1.weight", {"gate": "model.layers.*.mlp.gate_proj.weight"}),
            _Mapping("decoder.final_layernorm.weight", f"model.layers.{last}.norm.weight"),
        )


_STUBS = {
    "megatron.core": {},
    "megatron.core.tensor_parallel": {},
    "megatron.core.transformer.experimental_attention_variant": {},
    "megatron.core.transformer.experimental_attention_variant.dsa": {
        "DSAttention": type("DSAttention", (), {}),
        "is_dsa_skip_topk_layer": _is_skip_topk_layer,
        "source_dsa_compute_layer": lambda layer_number, skip_topk_offset, topk_freq: layer_number,
    },
    "megatron.core.models.gpt": {},
    "megatron.core.transformer.moe": {},
    "megatron.core.transformer.moe.moe_layer": {"MoELayer": type("MoELayer", (), {})},
    "megatron.core.models.gpt.experimental_attention_variant_module_specs": {
        "is_dsa_skip_topk_layer": _is_skip_topk_layer,
        "source_dsa_compute_layer": lambda layer_number, skip_topk_offset, topk_freq: layer_number,
    },
    "megatron.core.transformer.experimental_attention_variant.dsa_kernels": {
        "use_fused_dsa_kernels": lambda config: False
    },
    "megatron.core.transformer.experimental_attention_variant.dsa_masking": {
        "normalize_varlen_bounds": _normalize_varlen_bounds
    },
    "megatron.core.models.gpt.gpt_model": {"GPTModel": object},
    "megatron.bridge.models.conversion.mapping_registry": {"MegatronMappingRegistry": _Registry},
    "megatron.bridge.models.conversion.model_bridge": {"MegatronModelBridge": _ModelBridge},
    "megatron.bridge.models.conversion.param_mapping": {"ReplicatedMapping": _Mapping},
    "megatron.bridge.models.glm_moe_dsa.glm5_bridge": {"GLM5Bridge": _GLM5Bridge},
    "megatron.bridge.models.mla_provider": {"MLAModelProvider": type("MLAModelProvider", (), {})},
}


@pytest.fixture
def plugin(monkeypatch):
    """The plugin's modules over stubbed Megatron, without the sibling bridges ``miles_plugins.megatron_bridge``
    imports."""
    for name, attributes in _STUBS.items():
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(
        sys.modules["megatron.core"], "tensor_parallel", sys.modules["megatron.core.tensor_parallel"], raising=False
    )
    variant = sys.modules["megatron.core.transformer.experimental_attention_variant"]
    for leaf in ("dsa", "dsa_kernels", "dsa_masking"):
        monkeypatch.setattr(variant, leaf, sys.modules[f"{variant.__name__}.{leaf}"], raising=False)
    specs = "megatron.core.models.gpt.experimental_attention_variant_module_specs"
    monkeypatch.setattr(
        sys.modules["megatron.core.models.gpt"], specs.rsplit(".", 1)[1], sys.modules[specs], raising=False
    )
    parent = ModuleType("miles_plugins.megatron_bridge")
    parent.__path__ = [str(importlib.import_module("miles_plugins").__path__[0] + "/megatron_bridge")]
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    for name in [name for name in sys.modules if name.startswith(_PACKAGE)]:
        monkeypatch.delitem(sys.modules, name)
    yield SimpleNamespace(
        loop=importlib.import_module(f"{_PACKAGE}.loop"),
        bridge=importlib.import_module(f"{_PACKAGE}.bridge"),
        config=importlib.import_module(f"{_PACKAGE}.config"),
    )
    for name in [name for name in sys.modules if name.startswith(_PACKAGE)]:
        del sys.modules[name]


# ---- cycle-1 attention ----


def _reference(query, key0, key1, topk0, positions, scale):
    """Dense two-bank attention in key-position space; query row i sits at position i."""
    q = query[:, 0].float()  # [s, h, d]
    pos = positions.long()
    causal = pos.unsqueeze(0) <= torch.arange(S).unsqueeze(1)  # [s, k]
    pick = torch.zeros(S, S + 1, dtype=torch.bool).scatter_(1, torch.where(topk0[0] < 0, S, topk0[0]).long(), True)
    bank0 = pick[:, :S] & causal
    bank1 = causal & (torch.arange(S).unsqueeze(1) - pos.unsqueeze(0) < WINDOW)
    k = torch.cat([key0[:, 0, 0], key1[:, 0, 0]]).float()  # [2s, d]
    scores = torch.einsum("shd,kd->hsk", q, k) * scale
    keep = torch.cat([bank0, bank1], dim=1).unsqueeze(0)
    probs = torch.softmax(scores.masked_fill(~keep, float("-inf")), -1)
    return torch.einsum("hsk,kd->shd", probs, k[:, :LATENT])


def _identity_up_v():
    return torch.eye(LATENT).unsqueeze(0).expand(HEADS, -1, -1)  # compare in latent space


@pytest.mark.parametrize("permuted", [False, True], ids=["identity-keys", "permuted-keys"])
def test_cycle1_attention_is_one_softmax_over_both_banks(plugin, permuted):
    torch.manual_seed(0)
    perm = torch.randperm(S) if permuted else torch.arange(S)  # stored key j holds position perm[j]
    query = torch.randn(S, 1, HEADS, LATENT + ROPE)
    key0, key1 = (torch.randn(S, 1, 1, LATENT + ROPE) for _ in range(2))  # indexed by position
    # Cycle-0 top-k over stored keys: some past the causal edge (the indexer may return them) and -1 padding.
    topk0 = torch.randint(0, S, (1, S, TOPK))
    topk0[..., -8:] = -1
    kw = dict(
        config=SimpleNamespace(kv_lora_rank=LATENT),
        query=query,
        key=key1[perm],
        absorbed_mla=True,
        softmax_scale=0.1,
        up_v_weight=_identity_up_v(),
        mask=None,
        varlen_starts=torch.zeros(S, dtype=torch.long),
        varlen_ends=torch.arange(1, S + 1),
        key_positions=perm if permuted else None,
    )
    got = plugin.loop.two_bank_attention(kw, key0[perm], topk0, WINDOW).view(S, 1, HEADS, LATENT)[:, 0]
    stored_positions = torch.where(topk0 >= 0, perm[topk0.clamp_min(0)], -1)
    want = _reference(query, key0, key1, stored_positions, torch.arange(S), 0.1)
    torch.testing.assert_close(got.float(), want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_the_damp_gates_train_and_carry_the_sequence_parallel_flag(plugin, sequence_parallel):
    gates = plugin.loop.build_loop_gates(
        8, 2, dtype=torch.float32, device=torch.device("cpu"), sequence_parallel=sequence_parallel
    )
    assert [tuple(g.weight.shape) for g in gates] == [(1, 8), (1, 8)]
    assert all(p.requires_grad and p.sequence_parallel is sequence_parallel for p in gates.parameters())


def test_window_positions_stop_at_the_row_start():
    idx = window_positions(torch.tensor([[0, 3]]), torch.tensor([[2, 9]]), 4)
    assert idx.tolist() == [[[1, 0, -1, -1], [8, 7, 6, 5]]]


def test_damp_blend_matches_the_reference_formula(plugin):
    torch.manual_seed(0)
    gate = torch.nn.Linear(16, 1)
    x, z = torch.randn(3, 2, 16), torch.randn(3, 2, 16)
    beta = plugin.loop.damp_beta(gate, x)
    torch.testing.assert_close(beta, torch.sigmoid(gate(torch.nn.functional.rms_norm(x, (16,)))))
    torch.testing.assert_close(x + beta * (z - x), beta * z + (1 - beta) * x, atol=1e-6, rtol=1e-6)


def _bounds_kw(sq: int, skv: int) -> dict:
    return dict(
        config=SimpleNamespace(kv_lora_rank=LATENT),
        query=torch.randn(sq, 1, HEADS, LATENT + ROPE),
        key=torch.randn(skv, 1, 1, LATENT + ROPE),
        absorbed_mla=True,
        softmax_scale=0.1,
        up_v_weight=_identity_up_v(),
        mask=None,
        varlen_starts=None,
        varlen_ends=None,
        key_positions=None,
    )


def test_unbounded_rows_over_gathered_keys_are_refused(plugin):
    """Without a mask or varlen bounds, row index is position only while keys are not CP-gathered."""
    kw = _bounds_kw(S, 2 * S)
    with pytest.raises(RuntimeError, match="no mask or varlen bounds"):
        plugin.loop.two_bank_attention(kw, torch.randn_like(kw["key"]), torch.zeros(1, S, TOPK, dtype=torch.long), 5)


def test_the_dense_fallback_is_refused_past_its_score_budget(plugin, monkeypatch):
    monkeypatch.setattr(plugin.loop, "DENSE_BANK_MAX_SCORE_BYTES", 1)
    kw = _bounds_kw(S, S)
    with pytest.raises(RuntimeError, match="fused DSA kernel declined"):
        plugin.loop.two_bank_attention(kw, torch.randn_like(kw["key"]), torch.zeros(1, S, TOPK, dtype=torch.long), 5)


@pytest.mark.parametrize("shape", [(S, 2, 1, ROPE), (S, 1, ROPE)], ids=["sbhd", "packed-thd"])
def test_stacked_banks_split_back_into_both_keys(plugin, shape):
    key1, key0 = torch.randn(shape), torch.randn(shape)
    batch = 1 if len(shape) == 3 else shape[1]
    got1, got0 = plugin.loop.split_banks(plugin.loop.stack_banks(key1, key0), batch)
    as_sbhd = (lambda key: key) if len(shape) == 4 else (lambda key: key.unsqueeze(1))
    assert torch.equal(got1, as_sbhd(key1)) and torch.equal(got0, as_sbhd(key0))


# ---- DSA hooks ----

#: Stands in for DSA's CP all-gather plus zigzag reorder: local rows of two ranks, reordered by position.
_ZIGZAG = torch.tensor([0, 3, 1, 2])
_LAYER_NUMBER = 7
_TOPK0 = torch.tensor([[[0, 1]]])


def _gather_and_reorder(key: torch.Tensor) -> torch.Tensor:
    return torch.cat([key, -key]).index_select(0, _ZIGZAG)


@pytest.fixture
def hooked_attention(plugin, monkeypatch):
    """A fake loop-layer DSAttention under the loop's hooks, and what cycle-1 attention received."""
    loop = plugin.loop

    class FakeDSAttention:
        """Gathers the key as DSA does, then runs its sparse attention."""

        def __init__(self):
            self.layer_number, self.glm_loop_window = _LAYER_NUMBER, WINDOW
            self.skip_topk, self.source_layer, self.index_share = False, None, True
            self.holder: dict = {}

        def _get_index_share_topk_holder(self, packed_seq_params, attention_mask):
            return self.holder

        def _get_index_share_topk_length_holder(self, packed_seq_params, attention_mask):
            return {}

        def forward(self, query, key, packed_seq_params=None, attention_mask=None):
            key = _gather_and_reorder(key if key.ndim == 4 else key.unsqueeze(1))
            return loop.dsa._run_sparse_attention(query=query, key=key, topk_indices=_TOPK0)

    monkeypatch.setattr(loop.dsa, "DSAttention", FakeDSAttention)
    monkeypatch.setattr(loop.dsa, "_run_sparse_attention", lambda **kw: "plain", raising=False)
    received = {}
    monkeypatch.setattr(
        loop,
        "two_bank_attention",
        lambda kw, key0, topk0, window: received.update(key1=kw["key"], key0=key0, topk0=topk0),
    )
    loop.install_dsa_hooks()
    loop.install_dsa_hooks()  # idempotent
    return FakeDSAttention, received


def test_cycle0_banks_its_local_key_and_cycle1_gathers_it_as_its_own(plugin, hooked_attention):
    loop = plugin.loop
    attention_class, received = hooked_attention
    attention = attention_class()
    query = torch.randn(2, 1, HEADS, ROPE)
    key0, key1 = torch.randn(2, 1, 1, ROPE), torch.randn(2, 1, 1, ROPE)
    bank: dict = {}
    with loop.loop_bank(bank):
        with loop.loop_cycle(0):
            attention.forward(query, key0)
        with loop.loop_cycle(1):
            attention.forward(query, key1)
    assert bank[_LAYER_NUMBER][0] is key0 and bank[_LAYER_NUMBER][1] is _TOPK0
    assert torch.equal(received["key0"], _gather_and_reorder(key0))
    assert torch.equal(received["key1"], _gather_and_reorder(key1))
    assert received["topk0"] is _TOPK0
    assert (attention.skip_topk, attention.source_layer) == (False, None)


def test_the_shared_topk_holder_is_kept_per_cycle(plugin, hooked_attention):
    loop = plugin.loop
    attention = hooked_attention[0]()
    with loop.loop_cycle(0):
        attention._get_index_share_topk_holder(None, None)[3] = "cycle 0"
    with loop.loop_cycle(1):
        attention._get_index_share_topk_holder(None, None)[3] = "cycle 1"
    attention._get_index_share_topk_holder(None, None)[3] = "outside the loop"
    assert attention.holder == {
        "glm_loop_cycle_0": {3: "cycle 0"},
        "glm_loop_cycle_1": {3: "cycle 1"},
        3: "outside the loop",
    }


def test_a_layer_outside_the_loop_takes_the_plain_path(plugin, hooked_attention):
    loop = plugin.loop
    attention = hooked_attention[0]()
    attention.glm_loop_window = None
    with loop.loop_bank({}), loop.loop_cycle(1):
        assert attention.forward(torch.randn(2, 1, HEADS, ROPE), torch.randn(2, 1, 1, ROPE)) == "plain"


def test_a_cycle0_pass_that_bypasses_sparse_attention_is_refused(plugin, hooked_attention, monkeypatch):
    loop = plugin.loop
    attention_class = hooked_attention[0]
    monkeypatch.setattr(attention_class, "forward", loop._loop_dsattention_forward(lambda self, query, key: "fused"))
    attention = attention_class()
    with loop.loop_bank({}), loop.loop_cycle(0), pytest.raises(RuntimeError, match="bypassed the sparse attention"):
        attention.forward(torch.randn(2, 1, HEADS, ROPE), torch.randn(2, 1, 1, ROPE))


# ---- config and bridge ----

_LOOP = dict(loop_prelude_layers=2, loop_layers=4, loop_cycles=2, loop_coda_layers=2, loop_swa_window=128)
_INDEXER_TYPES = ["full", "full", "full", "shared", "shared", "shared", "full", "shared"]


def _checkpoint_config(**text) -> dict:
    """A glm_loop config.json: the decoder nested under text_config, as the checkpoint stores it."""
    text_config = dict(
        model_type="glm_loop_text",
        num_hidden_layers=8,
        hidden_size=64,
        first_k_dense_replace=1,
        num_nextn_predict_layers=1,
        moe_router_dtype="float32",
        indexer_types=_INDEXER_TYPES,
        layer_types=["indexed_attention"] * 8,
        rope_parameters={"rope_type": "default", "rope_theta": 8e6, "mrope_section": [8, 12, 12]},
        **_LOOP,
    )
    text_config.update(text)
    return dict(
        architectures=["GlmLoopForConditionalGeneration"],
        model_type="glm_loop",
        text_config=text_config,
        vision_config={"depth": 1},
    )


def test_the_text_config_is_flattened_for_glm5s_bridge(plugin):
    config = plugin.config.GlmLoopTextConfig(**_checkpoint_config())
    assert config.model_type == "glm_loop"
    assert (config.num_hidden_layers, config.hidden_size, config.first_k_dense_replace) == (8, 64, 1)
    assert {key: getattr(config, key) for key in _LOOP} == _LOOP
    assert "mrope_section" not in config.rope_parameters and config.rope_parameters["rope_theta"] == 8e6
    assert config.vision_config == {"depth": 1}
    assert config.architectures == ["GlmLoopForConditionalGeneration"]


def test_the_text_config_is_read_from_the_checkpoint_not_the_loaded_class(plugin, tmp_path):
    """Whatever class AutoConfig resolved (the rollout engine's reshapes per-layer fields), the raw file wins."""
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config()))
    loaded = SimpleNamespace(_name_or_path=str(tmp_path), num_hidden_layers=12, indexer_types=["full"] * 12)
    config = plugin.config.load_glm_loop_text_config(loaded)
    assert config.num_hidden_layers == 8 and config.indexer_types == _INDEXER_TYPES


def _bridge(plugin, **text):
    bridge = plugin.bridge.GlmLoopBridge()
    bridge.hf_config = plugin.config.GlmLoopTextConfig(**_checkpoint_config(**text))
    return bridge


def test_the_provider_carries_the_loop_and_the_reference_numerics(plugin):
    bridge = _bridge(plugin)
    provider = bridge.provider_bridge(SimpleNamespace(config=bridge.hf_config))
    assert (provider.num_layers, provider.mtp_layers) == (8, 0)
    assert provider.dsa_indexer_topk_freq > 1  # top-k sharing on; which layers share is glm_loop_topk_sources
    assert provider.glm_loop_topk_sources == [1, 2, 3, 3, 3, 3, 7, 7]
    assert (provider.glm_loop_prelude, provider.glm_loop_layers) == (2, 4)
    assert (provider.glm_loop_cycles, provider.glm_loop_window) == (2, 128)
    assert (provider.moe_router_dtype, provider.moe_router_use_torch_mm) == ("fp32", True)
    assert provider.dsa_indexer_weights_proj_output_dtype == "bf16"
    assert (provider.dsa_indexer_k_norm_fp32, provider.dsa_indexer_loss_coeff) == (True, 0.0)
    assert bridge.hf_config.num_nextn_predict_layers == 1  # the bridge's own config is not modified


@pytest.mark.parametrize(
    "indexer_types, prelude, span, sources",
    [
        # a 15-layer cut, which no top-k frequency and offset reproduces
        ("fffsssffsssfsss", 7, 4, [1, 2, 3, 3, 3, 3, 7, 8, 8, 8, 8, 12, 12, 12, 12]),
        ("fsssfsss", 4, 4, [1, 1, 1, 1, 5, 5, 5, 5]),
    ],
)
def test_each_layer_takes_its_topk_from_the_closest_full_layer_before_it(
    plugin, indexer_types, prelude, span, sources
):
    kinds = [{"f": "full", "s": "shared"}[kind] for kind in indexer_types]
    assert plugin.bridge.dsa_topk_sources(kinds, prelude=prelude, span=span) == sources


@pytest.mark.parametrize(
    "indexer_types, match",
    [
        (["shared", "full"], "first GLM LoopLM layer must run the indexer"),
        (["full", "shared", "full"], r"indexer_types\[1\].*in its region"),
        (["full", "full", "shared"], r"indexer_types\[2\].*in its region"),
    ],
    ids=["first-layer", "loop-starts-shared", "coda-starts-shared"],
)
def test_a_shared_layer_with_no_full_layer_before_it_in_its_region_is_refused(plugin, indexer_types, match):
    with pytest.raises(ValueError, match=match):
        plugin.bridge.dsa_topk_sources(indexer_types, prelude=1, span=1)


def test_the_model_is_built_with_megatrons_sharing_rule_reading_the_sources(plugin, monkeypatch):
    seen = {}
    model = torch.nn.Module()

    def build(self, *args, **kwargs):
        for name in (
            "megatron.core.transformer.experimental_attention_variant.dsa",
            "megatron.core.models.gpt.experimental_attention_variant_module_specs",
        ):
            module = sys.modules[name]
            seen[name] = [
                (module.is_dsa_skip_topk_layer(number, 0, 2), module.source_dsa_compute_layer(number, 0, 2))
                for number in (1, 2, 3)
            ]
        return model

    monkeypatch.setattr(
        sys.modules["megatron.bridge.models.mla_provider"].MLAModelProvider, "provide", build, raising=False
    )
    monkeypatch.setattr(plugin.bridge, "install_loop", lambda model, **kwargs: None)
    original = sys.modules["megatron.core.transformer.experimental_attention_variant.dsa"].is_dsa_skip_topk_layer
    provider = plugin.bridge.GlmLoopProvider()
    for field, value in dict(
        pipeline_model_parallel_size=1,
        mtp_num_layers=None,
        recompute_granularity=None,
        fp8=None,
        cpu_offloading=False,
        glm_loop_prelude=1,
        glm_loop_layers=1,
        glm_loop_cycles=2,
        hidden_size=64,
        glm_loop_window=128,
        glm_loop_topk_sources=[1, 2, 2],
    ).items():
        setattr(provider, field, value)
    assert provider.provide() is model
    assert set(map(tuple, seen.values())) == {((False, 1), (False, 2), (True, 2))}
    assert (
        sys.modules["megatron.core.transformer.experimental_attention_variant.dsa"].is_dsa_skip_topk_layer is original
    )


def test_only_the_indexers_are_frozen(plugin):
    indexer, projection = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    model = SimpleNamespace(
        named_parameters=lambda: [
            ("decoder.layers.0.self_attention.core_attention.indexer.linear_wk.weight", indexer),
            ("decoder.layers.0.self_attention.linear_proj.weight", projection),
        ]
    )
    plugin.bridge.freeze_indexers(model)
    assert (indexer.requires_grad, projection.requires_grad) == (False, True)


@pytest.mark.parametrize("enabled", [False, True], ids=["no-replay", "routing-replay"])
def test_only_a_routing_replay_run_reads_the_engine_layout(plugin, monkeypatch, enabled):
    model = torch.nn.Module()
    model.decoder = "decoder"
    monkeypatch.setattr(routing_replay_manager, "enabled", enabled)
    monkeypatch.setattr(
        sys.modules["megatron.bridge.models.mla_provider"].MLAModelProvider, "provide", lambda *_: model, raising=False
    )
    monkeypatch.setattr(plugin.bridge, "install_loop", lambda model, **kwargs: None)
    monkeypatch.setattr(plugin.bridge, "engine_slots_by_layer", lambda config: [(config,)])
    installed = []
    monkeypatch.setattr(
        plugin.bridge, "install_routing_replay", lambda *args, **kwargs: installed.append((args, kwargs))
    )
    provider = plugin.bridge.GlmLoopProvider()
    for field, value in dict(
        pipeline_model_parallel_size=1,
        mtp_num_layers=None,
        recompute_granularity=None,
        fp8=None,
        cpu_offloading=False,
        glm_loop_prelude=1,
        glm_loop_layers=1,
        glm_loop_cycles=2,
        hidden_size=64,
        glm_loop_window=128,
        glm_loop_topk_sources=[1, 2, 2],
        glm_loop_text_config="text config",
    ).items():
        setattr(provider, field, value)
    assert provider.provide() is model
    assert installed == ([(("decoder",), {"streams_by_layer": [("text config",)]})] if enabled else [])


def test_a_loop_that_does_not_cover_the_decoder_is_refused(plugin):
    bridge = _bridge(plugin, loop_coda_layers=1)
    with pytest.raises(ValueError, match="must add up to num_hidden_layers"):
        bridge.provider_bridge(SimpleNamespace(config=bridge.hf_config))


def test_mappings_take_the_language_model_prefix_and_add_the_gates(plugin):
    bridge = _bridge(plugin)
    mappings = {m.megatron_param: m.hf_param for m in bridge.mapping_registry().mappings}
    assert mappings == {
        "embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
        "output_layer.weight": "lm_head.weight",
        "decoder.layers.*.mlp.linear_fc1.weight": {"gate": "model.language_model.layers.*.mlp.gate_proj.weight"},
        # GLM-5's mappings are built without the MTP layer
        "decoder.final_layernorm.weight": "model.language_model.layers.7.norm.weight",
        "loop_gates.0.weight": "loop_region_gate_1_0.weight",
        "loop_gates.0.bias": "loop_region_gate_1_0.bias",
        "loop_gates.1.weight": "loop_region_gate_1_1.weight",
        "loop_gates.1.bias": "loop_region_gate_1_1.bias",
    }
    assert bridge.hf_config.num_nextn_predict_layers == 1


def _provider(**fields):
    layout = dict(
        pipeline_model_parallel_size=1,
        mtp_num_layers=None,
        recompute_granularity="full",
        recompute_method="uniform",
        fp8=None,
        cpu_offloading=False,
    )
    return SimpleNamespace(**(layout | fields))


@pytest.mark.parametrize(
    "fields,match",
    [
        pytest.param({"pipeline_model_parallel_size": 2}, "pipeline_model_parallel_size 1", id="pp"),
        pytest.param({"mtp_num_layers": 1}, "no MTP head", id="mtp"),
        pytest.param({"recompute_granularity": "selective"}, "whole layers only", id="selective-recompute"),
        pytest.param({"recompute_method": "block"}, "recompute-method uniform", id="block-recompute"),
        pytest.param({"fp8": "blockwise"}, "fp8 compute", id="fp8"),
        pytest.param({"cpu_offloading": True}, "does not offload activations", id="activation-offloading"),
    ],
)
def test_layouts_the_loop_does_not_run_are_refused(plugin, fields, match):
    with pytest.raises(ValueError, match=match):
        plugin.bridge.reject_unsupported_layout(_provider(**fields))


def test_indexer_replay_is_refused(plugin, monkeypatch):
    monkeypatch.setattr(indexer_replay_manager, "enabled", True)
    with pytest.raises(ValueError, match="routing replay only; indexer replay is not supported"):
        plugin.bridge.reject_unsupported_layout(_provider())


def test_routing_replay_passes(plugin, monkeypatch):
    monkeypatch.setattr(routing_replay_manager, "enabled", True)
    plugin.bridge.reject_unsupported_layout(_provider())


def test_each_layers_routing_streams_are_the_engine_slots_that_run_it(plugin):
    pytest.importorskip("sglang.srt.configs.glm_loop")
    # prelude 2, loop 4 run twice, coda 2: the engine's 12 effective slots
    streams = plugin.bridge.engine_slots_by_layer(_bridge(plugin).hf_config)
    assert streams == [(0,), (1,), (2, 6), (3, 7), (4, 8), (5, 9), (10,), (11,)]


def test_each_cycle_of_a_loop_router_reads_its_own_stream(plugin, monkeypatch):
    monkeypatch.setattr(routing_replay_manager, "enabled", True)
    monkeypatch.setattr(routing_replay_manager, "replays", [])
    monkeypatch.setattr(routing_replay_manager, "current", None)
    # Prelude 2 (layer 0 dense), loop 2, coda 1.
    layers, routers = [SimpleNamespace(mlp=torch.nn.Identity())], []
    for _ in range(4):
        router = torch.nn.Identity()
        routing_replay_manager.register_to_module(router, "routing_replay")
        moe = plugin.loop.MoELayer()
        moe.router = router
        layers.append(SimpleNamespace(mlp=moe))
        routers.append(router)

    streams_by_layer = [(0,), (1,), (2, 4), (3, 5), (6,)]
    plugin.loop.install_routing_replay(SimpleNamespace(layers=layers), streams_by_layer=streams_by_layer)

    def streams_read(cycle):
        read = []
        with plugin.loop.loop_cycle(cycle):
            for router in routers:
                router(torch.zeros(1))
                read.append(routing_replay_manager.get_current().stream_idx)
        return read

    assert sorted(replay.stream_idx for replay in routing_replay_manager.replays) == [1, 2, 3, 4, 5, 6]
    assert streams_read(None) == streams_read(0) == [1, 2, 3, 6]
    assert streams_read(1)[1:3] == [4, 5]


@pytest.mark.parametrize("granularity", ["full", None])
def test_supported_layouts_pass(plugin, granularity):
    plugin.bridge.reject_unsupported_layout(_provider(recompute_granularity=granularity))
