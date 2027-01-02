"""The FSDP actor's trie path must score every sample of a tiny HF model as if it ran alone.

Every kernel is replaced by a plain-PyTorch reference, so this checks everything around the kernels on CPU: the
registered attention and mask functions, the actor's model inputs, logical positions through HF RoPE, sliding
windows, and response-only logits. ``tests/fast-gpu/test_fsdp_trie_packing.py`` runs the kernels.
"""

import itertools
import random
import sys
import types
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tests.fast.backends.fsdp_utils.reference_flash_attn import flash_attn_varlen_func, use_reference_flash_attn_4
from tests.fast.backends.training_utils.data.test_trie_packing import _samples as _grpo_token_seqs
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import (
    Glm4MoeLiteConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3MoeConfig,
    Qwen3NextConfig,
    Qwen3VLConfig,
)
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from transformers.models.qwen3_next import modeling_qwen3_next
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.adaptations import routing_replay
from miles.backends.fsdp_utils.adaptations.packing import keep_packing_kwargs_out_of_vision
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.fsdp_utils.adaptations.trie import attention as trie_attention
from miles.backends.fsdp_utils.adaptations.trie import linear_attention as trie_linear_attention
from miles.backends.fsdp_utils.adaptations.trie.attention import register_trie_attention, trie_attn_implementation
from miles.backends.fsdp_utils.adaptations.trie.gather import trie_chains
from miles.backends.fsdp_utils.adaptations.trie.linear_attention import install_trie_linear_attention
from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.data import token_space_media_process
from miles.backends.training_utils.data.token_space_media_process import resolved_multimodal_train_inputs
from miles.backends.training_utils.data.trie.batch import trie_row_layout, trie_sample_fields
from miles.backends.training_utils.data.trie.layout import build_trie_layout
from miles.backends.training_utils.data.trie.media import MediaItem
from miles.backends.training_utils.replay import data as replay_data
from miles.utils.replay_base import routing_replay_manager
from miles.utils.trie.pack import pack_trie_bins

_VOCAB = 128
_WINDOW = 12


def _reference_causal_conv1d(x, weight, bias=None, seq_idx=None, activation=None):
    """causal_conv1d_fn's contract: a depthwise causal convolution that restarts at every seq_idx change."""
    ids, outs, start = seq_idx[0].tolist(), [], 0
    for end in range(1, len(ids) + 1):
        if end == len(ids) or ids[end] != ids[start]:
            piece = F.conv1d(
                x[:, :, start:end], weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.size(1)
            )
            outs.append(piece[:, :, : end - start])
            start = end
    out = torch.cat(outs, dim=2)
    return F.silu(out) if activation in ("silu", "swish") else out


# transformers binds these to the CUDA kernels when installed; the solo runs need its own torch versions, in each
# GatedDeltaNet model's modeling module
_TORCH_KERNELS = {
    modeling: (modeling.causal_conv1d_fn.__wrapped__, modeling.torch_chunk_gated_delta_rule.__wrapped__)
    for modeling in (modeling_qwen3_5, modeling_qwen3_5_moe, modeling_qwen3_next)
}
_RECURRENT_DELTA_RULE = modeling_qwen3_5.torch_recurrent_gated_delta_rule.__wrapped__


def _reference_chunk_gated_delta_rule(
    q, k, v, g, beta, initial_state=None, output_final_state=False, cu_seqlens=None, use_qk_l2norm_in_kernel=False
):
    """fla's varlen contract on HF's exact recurrent rule: one sequence per cu_seqlens span, each with its own
    initial state, returning every sequence's final state."""
    bounds, outs, states = cu_seqlens.tolist(), [], []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False)):
        out, state = _RECURRENT_DELTA_RULE(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=None if initial_state is None else initial_state[i : i + 1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        outs.append(out)
        states.append(state[0])
    return torch.cat(outs, dim=1), torch.stack(states)


@pytest.fixture
def cpu_trie(monkeypatch):
    state = SimpleNamespace(cp=SimpleNamespace(rank=0, size=1), tp=SimpleNamespace(rank=0, size=1))
    monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)
    monkeypatch.setattr(replay_data, "get_parallel_state", lambda: state)
    monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(flash_attn_varlen_func=flash_attn_varlen_func))
    use_reference_flash_attn_4(monkeypatch)
    # a key tile short enough that these prompts' window gathers drop ancestors
    monkeypatch.setattr(trie_attention, "SLIDING_WINDOW_START_MULTIPLE", 4)
    monkeypatch.setitem(sys.modules, "causal_conv1d", SimpleNamespace(causal_conv1d_fn=_reference_causal_conv1d))
    fla_ops = types.ModuleType("fla.ops.gated_delta_rule")
    fla_ops.chunk_gated_delta_rule = _reference_chunk_gated_delta_rule
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule", fla_ops)
    # a chunk short enough that these prompts' delta-rule runs start at many depths, and part-way into a parent
    monkeypatch.setattr(trie_linear_attention, "DELTA_RULE_CHUNK", 4)
    # the solo runs use transformers' torch kernels, which install_trie_linear_attention then wraps
    for modeling, (conv, chunk_delta_rule) in _TORCH_KERNELS.items():
        monkeypatch.setattr(modeling, "causal_conv1d_fn", conv)
        monkeypatch.setattr(modeling, "torch_chunk_gated_delta_rule", chunk_delta_rule)
    register_trie_attention("flash_attention_2")


def _actor_for(model, *, trie_packing: bool):
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = SimpleNamespace(trie_packing=trie_packing)
    actor.arch_adapter = resolve_arch_adapter(model.config)
    return actor


def _samples(seed: int) -> dict:
    """Two prompts of three samples sharing a system prompt longer than the window; two of each prompt's
    responses open alike, so they share rows too."""
    rng = random.Random(seed)
    system = [rng.randrange(1, _VOCAB) for _ in range(20)]
    tokens, total_lengths, response_lengths = [], [], []
    for _ in range(2):
        prompt = system + [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(4, 10))]
        opening = [rng.randrange(1, _VOCAB) for _ in range(2)]
        for sample in range(3):
            response = (opening if sample < 2 else []) + [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(3, 8))]
            tokens.append(torch.tensor(prompt + response))
            total_lengths.append(len(prompt) + len(response))
            response_lengths.append(len(response))
    return {
        "tokens": tokens,
        "loss_masks": [torch.ones(length, dtype=torch.int) for length in response_lengths],
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
    }


def _tiny_model(kind: str, sliding: bool):
    torch.manual_seed(0)
    common = dict(
        vocab_size=_VOCAB,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=_WINDOW if sliding else None,
        use_sliding_window=sliding,
        layer_types=["sliding_attention", "full_attention"] if sliding else ["full_attention"] * 2,
    )
    if kind == "qwen3":
        return Qwen3ForCausalLM._from_config(Qwen3Config(intermediate_size=128, **common), attn_implementation="sdpa")
    if kind in ("qwen3_5", "qwen3_5_moe", "qwen3_next"):
        # GatedDeltaNet hybrids; Qwen3.5-MoE and Qwen3-Next route every layer's MLP over experts
        hybrid = common | dict(
            layer_types=["linear_attention", "full_attention"],
            sliding_window=None,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
        )
        experts = dict(
            moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2
        )
        if kind == "qwen3_5":
            model_cls, config = Qwen3_5ForCausalLM, Qwen3_5TextConfig(intermediate_size=128, **hybrid)
        elif kind == "qwen3_5_moe":
            model_cls, config = Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig(**experts, **hybrid)
        else:
            model_cls, config = Qwen3NextForCausalLM, Qwen3NextConfig(intermediate_size=128, **experts, **hybrid)
        model = model_cls._from_config(config, attn_implementation="sdpa")
        install_trie_linear_attention(model)
        return model
    if kind == "glm4_moe_lite":
        # multi-head latent attention: values narrower than queries and keys
        config = Glm4MoeLiteConfig(
            vocab_size=_VOCAB,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            first_k_dense_replace=1,
            q_lora_rank=None,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=8,
        )
        return Glm4MoeLiteForCausalLM._from_config(config, attn_implementation="sdpa")
    config = Qwen3MoeConfig(moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, **common)
    return Qwen3MoeForCausalLM._from_config(config, attn_implementation="sdpa")


def _log_probs(logits, targets):
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


# Match the trie reference's unfused attention. CPU flash SDPA can round shared-prefix gradients differently.
@sdpa_kernel(SDPBackend.MATH)
def _solo(model, samples) -> torch.Tensor:
    model.set_attn_implementation("sdpa")
    out = []
    multimodal = samples.get("multimodal_train_inputs")
    media = [None] * len(samples["tokens"]) if multimodal is None else resolved_multimodal_train_inputs(multimodal)
    for index, total in enumerate(samples["total_lengths"]):
        tokens, response = samples["tokens"][index], samples["response_lengths"][index]
        positions = torch.arange(total)[None]
        logits = model(
            input_ids=tokens[None],
            position_ids=positions,
            use_cache=False,
            **(media[index] or {}),
        ).logits
        out.append(_log_probs(logits[0, total - response - 1 : total - 1], tokens[-response:]))
    return torch.cat(out)


def _trie_iterator(rollout, micro_batch_indices=None) -> data_utils.DataIterator:
    micro_batch_indices = micro_batch_indices or [list(range(len(rollout["tokens"])))]
    rollout.update(trie_sample_fields(rollout))  # as get_data_iterator does
    return data_utils.DataIterator(rollout, micro_batch_indices=micro_batch_indices)


def _trie(model, samples, iterator=None) -> torch.Tensor:
    model.set_attn_implementation(trie_attn_implementation(model.config, "sdpa"))
    keys = ["tokens", "loss_masks", "total_lengths", "response_lengths"]
    if "multimodal_train_inputs" in samples:
        keys.append("multimodal_train_inputs")
    batch = data_utils.get_batch(
        iterator or _trie_iterator(samples),
        keys,
        pad_multiplier=8,
        qkv_format="thd",
        trie_packing=True,
    )
    layout = batch["trie_layout"]
    assert layout.num_tokens < sum(samples["total_lengths"])
    model_args = _actor_for(model, trie_packing=True)._get_model_inputs_args(batch)
    text_config = model.config.get_text_config()
    if "sliding_attention" in (getattr(text_config, "layer_types", None) or ()):
        window = model_args["miles_trie_attn_args"].window(text_config.sliding_window - 1)
        all_keys = trie_chains(layout.positions).key_index.numel()
        assert window.key_index.numel() < all_keys, "no window gather dropped an ancestor"
    logits = model(**model_args).logits[0]
    targets = torch.cat(
        [sample[-length:] for sample, length in zip(batch["unconcat_tokens"], batch["response_lengths"], strict=True)]
    )
    return _log_probs(logits, targets)


@pytest.mark.parametrize(
    ("kind", "sliding"),
    [
        ("qwen3", False),
        ("qwen3", True),
        ("qwen3_moe", False),
        ("qwen3_moe", True),
        ("qwen3_5", False),
        ("qwen3_5_moe", False),
        ("qwen3_next", False),
        ("glm4_moe_lite", False),
    ],
    ids=[
        "qwen3-full",
        "qwen3-sliding",
        "qwen3_moe-full",
        "qwen3_moe-sliding",
        "qwen3_5-gated_deltanet",
        "qwen3_5_moe-gated_deltanet",
        "qwen3_next-gated_deltanet",
        "glm4_moe_lite-mla",
    ],
)
def test_trie_row_scores_and_trains_each_sample_as_if_alone(cpu_trie, kind, sliding):
    model = _tiny_model(kind, sliding)
    samples = _samples(0)

    model.zero_grad()
    solo = _solo(model, samples)
    solo.sum().backward()
    solo_grads = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
    }
    model.zero_grad()
    trie = _trie(model, samples)
    trie.sum().backward()

    torch.testing.assert_close(trie, solo, rtol=0, atol=1e-5)
    for name, parameter in model.named_parameters():
        if name in solo_grads:
            torch.testing.assert_close(parameter.grad, solo_grads[name], rtol=1e-4, atol=1e-6, msg=name)


def _run_paths(levels) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Each run's path positions (token indices, in path order) and the run whose output each token takes."""
    token_indices, owner = {}, {}
    for level in levels:
        bounds = level.cu_seqlens.tolist()
        index = level.token_index.tolist()
        for segment, start, end in zip(level.segments, bounds, bounds[1:], strict=False):
            token_indices[segment] = index[start:end]
        for row, token_index in zip(level.out_rows.tolist(), level.out_token_indices.tolist(), strict=True):
            assert token_index not in owner, f"token {token_index} is the output of two runs"
            owner[token_index] = next(
                segment
                for segment, (start, end) in zip(level.segments, itertools.pairwise(bounds), strict=True)
                if start <= row < end
            )
    return token_indices, owner


def test_delta_rule_runs_start_on_the_chunk_grid_and_cover_every_token_once():
    """Segments (depth-first): a root of 10 tokens; under it one of 1 (inside a chunk) with children of 5 and 6, and
    one of 7 with a child of 1; then a second root (padding) of 3. With chunks of 4, a run starts at the last
    multiple of 4 on its segment's path, and a parent with children stops at its last multiple."""
    parents = (-1, 0, 1, 1, 0, 4, -1)
    lengths = (10, 1, 5, 6, 7, 1, 3)
    q_bounds = [0, *itertools.accumulate(lengths)]
    levels = trie_linear_attention._levels(parents, q_bounds, torch.device("cpu"), chunk=4)
    token_indices, owner = _run_paths(levels)

    path_starts = (0, 10, 11, 11, 10, 17, 0)
    # segment 1 (path positions 10..10) has children and no grid point inside it: no run of its own
    assert set(token_indices) == {0, 2, 3, 4, 5, 6}
    for segment, indices in token_indices.items():
        recomputed = path_starts[segment] % 4
        own = list(range(q_bounds[segment], q_bounds[segment + 1]))
        assert indices[recomputed:] == own[: len(indices) - recomputed]
    # the children of segment 1 recompute segment 0's tokens after its last grid point, and segment 1's
    assert token_indices[2][:3] == token_indices[3][:3] == [8, 9, 10]
    assert token_indices[4][:2] == [8, 9]
    assert token_indices[5] == [28, 29]
    # every token is one run's output; a recomputed token is the first run's, depth-first
    assert sorted(owner) == list(range(q_bounds[-1]))
    assert owner[8] == owner[9] == owner[10] == 2
    # each run starts from the final state of the run that ends where it starts
    sources = {
        segment: source for level in levels for segment, source in zip(level.segments, level.sources, strict=True)
    }
    assert sources == {0: -1, 2: 0, 3: 0, 4: 0, 5: 4, 6: -1}


@pytest.mark.parametrize("seed", range(3))
def test_the_recurrence_hands_its_state_on_at_the_tries_segments(seed):
    """Cut from the row's positions and subtree ends, the segments are the trie's own, which fork or end at each
    one's end; the padding is a root of its own."""
    (packed,) = pack_trie_bins(_grpo_token_seqs(seed), max_bin_width=10_000)
    layout = build_trie_layout(packed, pad_multiple=64)
    segments = packed.trie.segments
    padding = layout.num_tokens - packed.trie.num_tokens
    assert padding
    parents, bounds = trie_linear_attention._segments(layout.positions, layout.subtree_ends)
    assert parents == (*(-1 if segment.parent_index is None else segment.parent_index for segment in segments), -1)
    assert bounds == [0, *itertools.accumulate([*(segment.length for segment in segments), padding])]


def test_a_linear_attention_layer_without_a_trie_path_is_refused():
    """Its mixer's own kernel would run over the whole trie row, mixing the samples."""
    model = torch.nn.Module()
    model.config = SimpleNamespace(
        get_text_config=lambda: SimpleNamespace(layer_types=["linear_attention", "full_attention"])
    )
    with pytest.raises(ValueError, match="GatedDeltaNet only, which 0 of the model's 1 linear-attention layers"):
        install_trie_linear_attention(model)


def test_a_missing_kernel_module_is_refused_when_the_model_is_built(monkeypatch):
    monkeypatch.setitem(sys.modules, "causal_conv1d", None)
    with pytest.raises(ImportError, match="causal_conv1d"):
        _tiny_model("qwen3_5", sliding=False)


def _rollout_routing(samples, num_layers: int, num_experts: int, top_k: int) -> list[torch.Tensor]:
    """``[T - 1, layers, top_k]`` routing per sample that is a function of each token's prefix, so samples
    sharing a prefix were routed alike on it, as when they hit one radix-cache entry."""
    routes = []
    for tokens in samples["tokens"]:
        ids = tokens.tolist()
        rows = [
            [
                random.Random(hash((layer, *ids[: position + 1]))).sample(range(num_experts), top_k)
                for layer in range(num_layers)
            ]
            for position in range(len(ids) - 1)
        ]
        routes.append(torch.tensor(rows))
    return routes


@pytest.fixture
def rollout_routing_replay(monkeypatch):
    # replay entries otherwise wait in pinned host memory, which needs a GPU
    monkeypatch.setattr(data_utils.current_platform, "dynamic_shapes", False)
    routing_replay.enable(SimpleNamespace(use_routing_replay=True, ci_test=False))
    yield
    routing_replay_manager.clear_all()
    routing_replay_manager.enabled = False
    routing_replay_manager.replays = []
    routing_replay_manager.current = None


def _routed_apart(routes, samples, num_experts: int) -> list[torch.Tensor]:
    """``routes`` with sample 4 routed apart from its prompt's other samples on a system-prompt token, and
    sample 1 from sample 0 on the response opening they share, as when siblings prefill on different engines
    or decode in different batches."""
    routes = [route.clone() for route in routes]
    opening = samples["total_lengths"][1] - samples["response_lengths"][1]
    for sample, position in ((4, 5), (1, opening)):
        routes[sample][position] = (routes[sample][position] + 1) % num_experts
    return routes


@pytest.mark.parametrize("routed_apart", [False, True], ids=["routed_alike", "routed_apart"])
@pytest.mark.parametrize("kind", ["qwen3_moe", "qwen3_5_moe"], ids=["attention", "gated_deltanet"])
def test_rollout_routing_replay_on_a_trie_row_matches_each_sample_alone(
    cpu_trie, rollout_routing_replay, kind, routed_apart
):
    """A trie token replays the routing its samples were given at its depth; padding and final tokens none.
    Two micro-batches, so each must replay its own rows. Where rollouts routed a shared token apart, the samples
    part there, so each still replays its own routing, in GatedDeltaNet layers' MoE MLPs too."""
    model = _tiny_model(kind, sliding=False)
    config = model.config
    routing_replay.install(model, resolve_arch_adapter(config).routing_replay)
    samples = _samples(3)
    routes = _rollout_routing(samples, config.num_hidden_layers, config.num_experts, config.num_experts_per_tok)
    if routed_apart:
        routes = _routed_apart(routes, samples, config.num_experts)

    def solo_replayed() -> torch.Tensor:
        routing_replay_manager.clear_all()
        for route in routes:
            route = torch.cat([route, route.new_full((1, *route.shape[1:]), -1)])
            for layer, replay in enumerate(routing_replay_manager.replays):
                replay.record(route[:, layer])
        with routing_replay.stage(routing_replay.REPLAY_FORWARD):
            return _solo(model, samples)

    unreplayed = _solo(model, samples).detach()
    model.zero_grad()
    solo = solo_replayed()
    solo.sum().backward()
    solo_grads = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
    }
    assert not torch.allclose(solo.detach(), unreplayed, atol=1e-3), "the replayed routing must change the scores"

    rollout_data = samples | {"rollout_routed_experts": routes}
    halves = [list(range(len(routes) // 2)), list(range(len(routes) // 2, len(routes)))]
    iterator = _trie_iterator(rollout_data, halves)
    args = SimpleNamespace(
        use_rollout_routing_replay=True,
        qkv_format="thd",
        allgather_cp=False,
        data_pad_size_multiplier=8,
        train_backend="fsdp",
        save_debug_train_data=None,
        trie_packing=True,
    )
    routing_replay.attach(args, [iterator], [len(halves)], rollout_data)
    model.zero_grad()
    with routing_replay.stage(routing_replay.REPLAY_FORWARD):
        trie = torch.cat([_trie(model, samples, iterator) for _ in halves])
    trie.sum().backward()

    torch.testing.assert_close(trie, solo, rtol=0, atol=1e-5)
    for name, parameter in model.named_parameters():
        if name in solo_grads:
            torch.testing.assert_close(parameter.grad, solo_grads[name], rtol=1e-4, atol=1e-6, msg=name)


_IMAGE, _VISION_START, _VISION_END, _VIDEO = _VOCAB - 1, _VOCAB - 2, _VOCAB - 3, _VOCAB - 4
_IMAGE_GRID = (1, 4, 4)  # 16 patch rows, 4 placeholder tokens after the 2x2 merge
_VIDEO_GRID = (2, 4, 4)  # two frames of 4 placeholder tokens


def _tiny_vl_model():
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=_VOCAB,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            # FA4's backward is wrong at head dim 16, which trie attention refuses (trie_attention._KEY_TILES)
            head_dim=32,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [8, 4, 4]},
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=64,
            deepstack_visual_indexes=[0],
        ),
        image_token_id=_IMAGE,
        video_token_id=_VIDEO,
        vision_start_token_id=_VISION_START,
        vision_end_token_id=_VISION_END,
    )
    model = Qwen3VLForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    keep_packing_kwargs_out_of_vision(model)
    return model


def _vl_samples(device: torch.device | str = "cpu") -> dict:
    """Prompts that differ only in their image must not share it, even where their images straddle the end of
    the prompt; two images are each shared, and an image and a video, whose frames text separates, sit in
    responses."""
    rng = random.Random(4)
    text = lambda length: [rng.randrange(1, _VOCAB - 8) for _ in range(length)]  # noqa: E731
    image = lambda: torch.randn(16, 3 * 2 * 4 * 4)  # noqa: E731
    shown, other, answered = image(), image(), image()
    placeholder = [_VISION_START] + [_IMAGE] * 4 + [_VISION_END]
    system, question = text(12), text(3)
    prompts = [
        (system + placeholder + question, [shown]),
        (system + placeholder + question, [shown]),
        (system + placeholder + question, [other]),
        (system + placeholder + question, [other]),
        (system + placeholder[:-2], [shown]),  # the prompt ends inside its image
        (system + placeholder[:-2], [other]),
    ]
    frame = [_VISION_START] + [_VIDEO] * 4 + [_VISION_END]
    tokens, total_lengths, response_lengths, multimodal = [], [], [], []
    for index, (prompt, images) in enumerate(prompts):
        response = text(3) + (placeholder + text(2) if index == 1 else text(2))
        if index == 3:
            response = text(2) + frame + text(1) + frame + text(2)
        if index >= 4:
            response = [_IMAGE, _VISION_END] + text(4)
        images = images + ([answered] if index == 1 else [])
        tokens.append(torch.tensor(prompt + response))
        total_lengths.append(len(prompt) + len(response))
        response_lengths.append(len(response))
        videos = [torch.randn(32, 96)] if index == 3 else []
        # on the device, as the token-space build moves them
        inputs = {name: value.to(device) for name, value in _merged(images, videos).items()}
        multimodal.append(_rebuilt(inputs, _media_items(tokens[-1], inputs, images, videos)))
    return {
        "tokens": tokens,
        "loss_masks": [torch.ones(length, dtype=torch.int) for length in response_lengths],
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "multimodal_train_inputs": multimodal,
    }


def _rebuilt(inputs: dict[str, torch.Tensor], items: list[MediaItem]) -> Future:
    """A sample's finished token-space build, as prepare_rollout_data leaves it in multimodal_train_inputs: its
    processor tensors, and its items for trie packing."""
    build = Future()
    build.set_result(token_space_media_process._SampleBuild(inputs, None, items))
    return build


def _merged(images: list[torch.Tensor], videos: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """A sample's processor tensors, its images' and videos' merged as a Qwen-VL processor merges them."""
    merged = {"pixel_values": torch.cat(images), "image_grid_thw": torch.tensor([_IMAGE_GRID] * len(images))}
    if videos:
        merged |= {
            "pixel_values_videos": torch.cat(videos),
            "video_grid_thw": torch.tensor([_VIDEO_GRID] * len(videos)),
        }
    return merged


def _media_items(
    tokens: torch.Tensor, inputs: dict[str, torch.Tensor], images: list[torch.Tensor], videos: list[torch.Tensor]
) -> list[MediaItem]:
    """The sample's items as the trainer's token-space processor builds them: each image and video takes the next
    run of its placeholders (4 and 8 here) and its rows of the sample's processor tensors ``inputs``."""
    items = []
    for placeholder, kind_items, keys in (
        (_IMAGE, images, ("pixel_values", "image_grid_thw")),
        (_VIDEO, videos, ("pixel_values_videos", "video_grid_thw")),
    ):
        if not kind_items:
            continue
        positions = (tokens == placeholder).nonzero().squeeze(1)
        start = 0
        for index, (item_positions, patches) in enumerate(
            zip(positions.split(len(positions) // len(kind_items)), kind_items, strict=True)
        ):
            rows = {keys[0]: (start, start + len(patches)), keys[1]: (index, index + 1)}
            items.append(MediaItem.from_rows(placeholder, _runs(item_positions), rows, inputs))
            start += len(patches)
    return items


def _runs(indices: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """The runs of consecutive ``indices``, half-open, as SGLang spans an item's placeholders."""
    breaks = [0, *((indices.diff() != 1).nonzero().squeeze(1) + 1).tolist(), len(indices)]
    return tuple(
        (int(indices[first]), int(indices[last - 1]) + 1) for first, last in zip(breaks[:-1], breaks[1:], strict=True)
    )


def test_images_merge_on_content_and_each_is_fed_once(cpu_trie):
    model = _tiny_vl_model()
    samples = _vl_samples()

    model.zero_grad()
    solo = _solo(model, samples)
    solo.sum().backward()
    solo_grads = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
    }
    model.zero_grad()
    trie = _trie(model, samples)
    trie.sum().backward()

    torch.testing.assert_close(trie, solo, rtol=0, atol=1e-5)
    for name, parameter in model.named_parameters():
        if name in solo_grads:
            torch.testing.assert_close(parameter.grad, solo_grads[name], rtol=1e-4, atol=1e-5, msg=name)


def test_routing_replay_lays_a_row_with_images_out_as_get_batch_does(cpu_trie, rollout_routing_replay, monkeypatch):
    """The replay fill lays out each micro-batch's row itself, ahead of get_batch: laid out either way, the row must
    hold the same media."""
    samples = _vl_samples()
    routes = [torch.zeros(len(tokens) - 1, 1, 1, dtype=torch.long) for tokens in samples["tokens"]]
    rollout_data = samples | {"rollout_routed_experts": routes}
    iterator = _trie_iterator(rollout_data)
    replayed = []

    def recorded_trie_row_layout(micro_batch, *, pad_multiple):
        replayed.append(trie_row_layout(micro_batch, pad_multiple=pad_multiple))
        return replayed[-1]

    monkeypatch.setattr(replay_data, "trie_row_layout", recorded_trie_row_layout)
    args = SimpleNamespace(
        use_rollout_routing_replay=True,
        qkv_format="thd",
        allgather_cp=False,
        data_pad_size_multiplier=8,
        train_backend="fsdp",
        save_debug_train_data=None,
        trie_packing=True,
    )
    routing_replay.attach(args, [iterator], [1], rollout_data)
    routing_replay_manager.wait_filled(0)
    batch = data_utils.get_batch(iterator, list(samples), pad_multiplier=8, qkv_format="thd", trie_packing=True)
    torch.testing.assert_close(replayed[0].tokens, batch["trie_layout"].tokens)
