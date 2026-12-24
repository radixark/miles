"""Routing and indexer replay on glm_moe_dsa's real blocks, with activation recompute on.

The top-k a DSA layer attends with lives on the microbatch's attention metadata, so the indexer runs once per
forward and the replay queue must advance once per microbatch, not once per forward-plus-recompute. A queue that
advanced twice would hand every later microbatch its neighbour's rows without failing.
"""

from tests.ci.ci_register import register_cuda_ci

# The DSA kernels are CUDA only.
register_cuda_ci(
    est_time=60, suite="stage-b-2-gpu-h200", labels=["torchtitan", "replay"], hardware=["hopper"], num_gpus=2
)

import json
from argparse import Namespace

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig

from miles.backends.torchtitan_utils import routing_replay
from miles.backends.torchtitan_utils.config import build_model_config
from miles.backends.training_utils.replay import routing_replay as shared_replay
from miles.utils.replay_base import all_replay_managers, indexer_replay_manager, routing_replay_manager

_TOPK = 64
_NUM_EXPERTS = 8
_EXPERTS_PER_TOKEN = 2
_VOCAB = 128
# 3 dense + 5 MoE layers. Layers 1-3 and 7 run the indexer; 4-6 attend with layer 3's top-k and 8 with layer 7's.
_COMPUTING_LAYERS = (1, 2, 3, 7)
_TOPK_SOURCE = (1, 2, 3, 3, 3, 3, 7, 7)
_MOE_LAYERS = (4, 5, 6, 7, 8)
# GLM-5.2's attention and indexer shapes, which the DSA kernels are built for; everything else is shrunk.
_HF_CONFIG = dict(
    model_type="glm_moe_dsa",
    hidden_size=64,
    num_hidden_layers=8,
    first_k_dense_replace=3,
    num_attention_heads=64,
    num_key_value_heads=64,
    q_lora_rank=32,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=_TOPK,
    index_topk_freq=4,
    index_skip_topk_offset=3,
    index_topk_pattern=None,
    indexer_rope_interleave=True,
    indexer_types=["full" if source == layer else "shared" for layer, source in enumerate(_TOPK_SOURCE, start=1)],
    mlp_layer_types=["dense"] * 3 + ["sparse"] * 5,
    intermediate_size=128,
    moe_intermediate_size=32,
    n_routed_experts=_NUM_EXPERTS,
    n_shared_experts=1,
    num_experts_per_tok=_EXPERTS_PER_TOKEN,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
    scoring_func="sigmoid",
    n_group=1,
    topk_group=1,
    rope_interleave=True,
    rope_parameters={"rope_theta": 10000, "rope_type": "default"},
    rms_norm_eps=1e-5,
    max_position_embeddings=1024,
    vocab_size=_VOCAB,
    attention_bias=False,
    hidden_act="silu",
)
# packed document lengths of each microbatch; every document is longer than _TOPK, so its later rows are sparse
_MICROBATCHES = ([100, 80], [120])
_SEQ_LEN = 256


@pytest.fixture
def model(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_HF_CONFIG))
    config = build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_moe_dsa", titan_model_flavor="tiny", seq_length=_SEQ_LEN)),
        parallelism=ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )
    torch.manual_seed(0)
    model = config.build()
    model.init_states()
    model = model.to("cuda", torch.bfloat16)
    FullActivationRematConfig().apply(model)
    return model


@pytest.fixture
def replaying(model):
    for manager in all_replay_managers:
        manager.enabled = True
        manager.enable_check_replay_result = False
        manager.replays = []
    routing_replay.install([model])
    yield model
    for manager in all_replay_managers:
        manager.enabled = False
        manager.replays = []
        manager.current = None
        manager.stage = shared_replay.FALLTHROUGH


def _microbatch(doc_lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, _VOCAB, (sum(doc_lengths),), generator=generator).cuda()
    positions = torch.cat([torch.arange(n) for n in doc_lengths]).cuda()
    return tokens, positions


def _oldest_keys(doc_lengths) -> torch.Tensor:
    """Each row's first _TOPK visible key rows of its own document, -1 padded: not what the indexer scores highest."""
    rows, start = [], 0
    for n in doc_lengths:
        for t in range(n):
            visible = list(range(start, start + min(t + 1, _TOPK)))
            rows.append(visible + [-1] * (_TOPK - len(visible)))
        start += n
    return torch.tensor(rows, dtype=torch.int32)


def _rotating_experts(num_tokens: int, layer: int) -> torch.Tensor:
    first = (torch.arange(num_tokens) + layer) % _NUM_EXPERTS
    return torch.stack([first, (first + 1) % _NUM_EXPERTS], dim=1)


def _forward_backward(model, tokens, positions):
    """One microbatch's train pass; returns the logits and what each layer attended and routed with, per call."""
    topk = {layer: [] for layer in range(1, len(_TOPK_SOURCE) + 1)}
    experts = {layer: [] for layer in _MOE_LAYERS}
    handles = []
    for name, block in model.layers.items():
        layer = int(name) + 1
        handles.append(
            block.attention.inner_attention.register_forward_pre_hook(
                lambda module, args, kwargs, layer=layer: topk[layer].append(kwargs["topk_TK"]), with_kwargs=True
            )
        )
        if layer in _MOE_LAYERS:
            handles.append(
                block.feed_forward.router.register_forward_hook(
                    lambda module, args, output, layer=layer: experts[layer].append(output[1])
                )
            )
    metadata = model._get_attention_metadata(
        positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
    )
    logits = model(tokens, positions, metadata)
    logits.float().square().mean().backward()
    for handle in handles:
        handle.remove()
    return logits.detach(), topk, experts


def _queue(picks_per_microbatch: list[dict]) -> None:
    """Fill every stream's queue with its microbatches' picks, as the per-rollout fill does."""
    for manager in all_replay_managers:
        for replay in manager.replays:
            for picks in picks_per_microbatch:
                replay.record(picks[manager][replay.stream_idx])


def _chosen_picks(doc_lengths) -> dict:
    num_tokens = sum(doc_lengths)
    return {
        indexer_replay_manager: {layer - 1: _oldest_keys(doc_lengths) for layer in _COMPUTING_LAYERS},
        routing_replay_manager: {layer - 1: _rotating_experts(num_tokens, layer) for layer in _MOE_LAYERS},
    }


def test_each_stream_is_the_engines_stream_of_that_layer(replaying):
    assert [replay.stream_idx for replay in indexer_replay_manager.replays] == [
        layer - 1 for layer in _COMPUTING_LAYERS
    ]
    assert [replay.stream_idx for replay in routing_replay_manager.replays] == [layer - 1 for layer in _MOE_LAYERS]


def test_every_layer_attends_and_routes_with_the_replayed_picks_and_each_stream_advances_once(replaying):
    model = replaying
    picks = [_chosen_picks(doc_lengths) for doc_lengths in _MICROBATCHES]
    _queue(picks)
    indexer_runs = []
    for name, block in model.layers.items():
        if block.attention.indexer is not None:
            block.attention.indexer.register_forward_hook(
                lambda module, args, output, layer=int(name) + 1: indexer_runs.append(layer)
            )

    with shared_replay.stage(shared_replay.REPLAY_BACKWARD), routing_replay.consumption_guard([model], 2):
        for index, doc_lengths in enumerate(_MICROBATCHES):
            _, topk, experts = _forward_backward(model, *_microbatch(doc_lengths, seed=index))
            for layer, source in enumerate(_TOPK_SOURCE, start=1):
                replayed = picks[index][indexer_replay_manager][source - 1].cuda()
                # the forward and the block's recompute in backward
                assert len(topk[layer]) == 2
                # a skip layer, and every recompute, get the tensor the computing layer's forward stored
                assert all(used is topk[source][0] for used in topk[layer])
                assert torch.equal(topk[layer][0], replayed)
            for layer in _MOE_LAYERS:
                # Routing replay returns the same picks in descending trainer-score order.
                expected = picks[index][routing_replay_manager][layer - 1].cuda()
                assert torch.equal(experts[layer][0].sort(dim=-1).values, expected.sort(dim=-1).values)

    # the indexer ran in each forward only, so its streams line up with the microbatches
    assert sorted(indexer_runs) == sorted(_COMPUTING_LAYERS * 2)
    for replay in indexer_replay_manager.replays:
        assert (replay.forward_index, replay.backward_index) == (2, 0)
    for replay in routing_replay_manager.replays:
        assert replay.forward_index == 2
    assert all(parameter.grad is not None for parameter in model.layers["7"].attention.wq_a.parameters())


def test_replaying_the_models_own_picks_reproduces_its_forward_and_other_picks_change_it(replaying):
    model = replaying
    doc_lengths = _MICROBATCHES[0]
    tokens, positions = _microbatch(doc_lengths, seed=0)

    native_logits, native_topk, native_experts = _forward_backward(model, tokens, positions)
    own = {
        indexer_replay_manager: {layer - 1: native_topk[layer][0].cpu() for layer in _COMPUTING_LAYERS},
        routing_replay_manager: {layer - 1: native_experts[layer][0].cpu() for layer in _MOE_LAYERS},
    }
    other = _chosen_picks(doc_lengths)
    assert not torch.equal(own[indexer_replay_manager][0], other[indexer_replay_manager][0])
    _queue([own, other])

    with shared_replay.stage(shared_replay.REPLAY_BACKWARD), routing_replay.consumption_guard([model], 2):
        own_logits, _, _ = _forward_backward(model, tokens, positions)
        other_logits, _, _ = _forward_backward(model, tokens, positions)
    assert torch.equal(own_logits, native_logits)
    assert not torch.equal(other_logits, native_logits)


def test_indexer_replay_on_a_model_without_an_indexer_stream_is_refused():
    indexer_replay_manager.enabled = True
    try:
        with pytest.raises(ValueError, match="no module that replays its indexer top-k"):
            routing_replay.install([torch.nn.Linear(2, 2)])
    finally:
        indexer_replay_manager.enabled = False


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
