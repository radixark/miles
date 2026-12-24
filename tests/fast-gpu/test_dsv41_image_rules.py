"""DeepSeek-V4.1 image tokens in Engram and MoE routing match DeepSeek's reference model and SGLang.

The reference is the inference code DeepSeek ships with the checkpoint, pinned to one revision. Its
image rules are what these tests hold miles to:

    tokens        t  t  I  I  I  t  t          (I = image_token_id, the whole image span)
    Engram hash   a look-back stops at an image, as at a sequence start: older slots are PAD
    Engram out    image rows keep x; text rows get x + gate * value
    MoE routing   image rows pick experts with bias_vl, text rows with bias; the weights come
                  from the unbiased scores either way

    test_engram_hash_matches_reference_and_sglang    hash ids, three ways, THD-packed segments
    test_engram_output_matches_reference             gate output, image rows exactly x
    test_router_matches_reference_gate               routing map and probs from one fp32 logits
    test_router_without_images_matches_topk_router   a text-only batch routes as before
    test_carry_keeps_ids_for_image_routing           pipeline stages past the last Engram layer get the ids
"""

from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper", "blackwell"], num_gpus=1
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.transformer.moe.router import TopKRouter  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

from miles_plugins.models.deepseek_v4.ops.thd_utils import get_q_positions_thd  # noqa: E402
from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import DeepSeekV41Router, V41CarryPlan  # noqa: E402
from miles_plugins.models.deepseek_v4_1.engram import DeepSeekV41Engram, compute_hash_multipliers  # noqa: E402

IMAGE = 50
NGRAM, HEADS, VOCAB = 4, 2, 1000
# Images at a segment start, back to back, in the middle and at the end, across THD segments.
SEGMENTS = (
    [IMAGE, IMAGE, 3, 4, 5, IMAGE, IMAGE, 6, 7],
    [8, 9, IMAGE, 10, IMAGE, IMAGE, IMAGE, 11, 12, 13],
    [14, 15, 16, IMAGE],
)


def _hash_tables():
    """One set of hash parameters in the reference and SGLang layout: [layers, ...] for two Engram layers."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    primes = torch.tensor([[[1009, 1013], [1019, 1021], [1031, 1033]], [[1039, 1049], [1051, 1061], [1063, 1069]]])
    offsets = torch.cat([torch.zeros(2, 1, dtype=torch.int64), primes.flatten(1).cumsum(1)[:, :-1]], dim=1)
    return SimpleNamespace(
        token_map=torch.randperm(VOCAB, generator=gen, device="cuda"),
        multipliers=compute_hash_multipliers([1, 14], NGRAM, VOCAB).cuda(),
        primes=primes.cuda(),
        offsets=offsets.cuda(),
        pad_id=7,
    )


def test_engram_hash_matches_reference_and_sglang(deepseek_v41_reference):
    """An image in a look-back window must cut it, or every n-gram around an image hashes to the wrong row."""
    from sglang.srt.layers.engram import EngramHasher

    tables = _hash_tables()
    ids = torch.tensor([sum(SEGMENTS, [])], device="cuda")
    lengths = torch.tensor([0, *torch.tensor([len(s) for s in SEGMENTS]).cumsum(0).tolist()], device="cuda")
    for layer in range(2):
        miles_layer = SimpleNamespace(
            token_map=tables.token_map,
            multipliers=tables.multipliers[layer],
            primes=tables.primes[layer],
            offsets=tables.offsets[layer],
            pad_id=tables.pad_id,
            max_ngram_size=NGRAM,
            image_token_id=IMAGE,
        )
        packed = DeepSeekV41Engram.hash_ids(miles_layer, ids, get_q_positions_thd(lengths.int(), ids.size(1)))[0]
        for start, end, segment in zip(lengths[:-1].tolist(), lengths[1:].tolist(), SEGMENTS, strict=True):
            seg = torch.tensor([segment], device="cuda")
            ref_state = SimpleNamespace(
                DEAD=deepseek_v41_reference.engram.NgramHashState.DEAD,
                token_map=tables.token_map,
                pad_id=tables.pad_id,
                layout=SimpleNamespace(max_ngram_size=NGRAM),
                multipliers=tables.multipliers,
                primes=tables.primes,
                offsets=tables.offsets,
                cache=torch.empty(1, len(segment), dtype=torch.int64, device="cuda"),
            )
            ref = deepseek_v41_reference.engram.NgramHashState.forward(ref_state, seg, 0, seg != IMAGE)[0, :, layer]

            shifts = torch.arange(NGRAM, device="cuda")
            positions = torch.arange(len(segment), device="cuda")
            windows = seg[0][(positions.unsqueeze(-1) - shifts).clamp_min(0)]
            hasher = SimpleNamespace(**vars(tables), image_token_id=IMAGE, _cpu_hash_params=None)
            sgl, _ = EngramHasher.hash_windows(hasher, windows, positions.unsqueeze(-1) < shifts)

            assert torch.equal(packed[start:end], ref), f"layer {layer} segment {segment}: miles != reference"
            assert torch.equal(sgl[:, layer], ref), f"layer {layer} segment {segment}: sglang != reference"


def test_engram_output_matches_reference(deepseek_v41_reference):
    """Image rows must leave Engram untouched; adding the all-PAD lookup to them shifts every image embedding."""
    hc, dim, cols = 4, 64, 6
    gen = torch.Generator(device="cuda").manual_seed(1)
    ids = torch.tensor([SEGMENTS[1], SEGMENTS[1][::-1]], device="cuda")  # [b, s]
    bsz, seqlen = ids.shape
    x = torch.randn(bsz, seqlen, hc, dim, generator=gen, device="cuda").bfloat16()
    # One projected key/value per row for both sides, so only the gate and its image mask are compared.
    kv = torch.randn(bsz, seqlen, dim * (hc + 1), generator=gen, device="cuda").bfloat16()
    q_weight = torch.rand(hc, dim, generator=gen, device="cuda") + 0.5
    k_weight = torch.rand(hc, dim, generator=gen, device="cuda") + 0.5

    ref_engram = SimpleNamespace(
        embed=lambda hash_ids: torch.zeros(bsz, seqlen, cols, 1),
        wkv=lambda flat: kv,
        hc_mult=hc,
        dim=dim,
        q_weight=q_weight,
        k_weight=k_weight,
        eps=1e-6,
        clamp_value=1e-6,
    )
    ref = deepseek_v41_reference.model.Engram.forward(ref_engram, x, None, ids != IMAGE)

    def miles_output(image_token_id):
        engram = SimpleNamespace(
            sequence_parallel=False,
            cp_size=1,
            hash_ids=lambda input_ids, seq_positions: torch.zeros(bsz, seqlen, cols, dtype=torch.int64),
            lookup=lambda hash_ids: torch.zeros(seqlen, bsz, cols, 1),
            linear_wkv=lambda flat: (kv.transpose(0, 1), None),
            hc_mult=hc,
            dim=dim,
            q_weight=q_weight,
            k_weight=k_weight,
            eps=1e-6,
            clamp_value=1e-6,
            image_token_id=image_token_id,
        )
        hidden = x.transpose(0, 1).reshape(seqlen, bsz, hc * dim)
        out = DeepSeekV41Engram.forward(engram, hidden, ids)
        return out.view(seqlen, bsz, hc, dim).transpose(0, 1)

    out = miles_output(IMAGE)
    image = ids == IMAGE
    assert torch.equal(out[image], x[image]), "image rows must keep x"
    assert torch.equal(out, ref), "miles Engram output != reference"
    assert torch.equal(out[~image], miles_output(None)[~image]), "text rows changed"


def _router(num_experts, topk, *, image_token_id):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=num_experts,
        moe_router_topk=topk,
        moe_router_score_function="sqrtsoftplus",
        moe_router_enable_expert_bias=True,
        moe_router_topk_scaling_factor=1.5,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="none",
    )
    config.v41_image_token_id = image_token_id
    cls = TopKRouter if image_token_id is None else DeepSeekV41Router
    router = cls(config=config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()).cuda()
    return router.eval()


@pytest.fixture
def model_parallel(nccl_world):
    from megatron.core import parallel_state

    parallel_state.initialize_model_parallel()
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()


def _logits_and_ids(num_experts, gen):
    ids = torch.tensor([SEGMENTS[0], SEGMENTS[0][::-1]], device="cuda")  # [b, s]
    bsz, seqlen = ids.shape
    x = torch.randn(seqlen * bsz, 64, generator=gen, device="cuda")
    weight = torch.randn(num_experts, 64, generator=gen, device="cuda")
    return ids, x, weight, torch.nn.functional.linear(x, weight).view(seqlen, bsz, num_experts)


def test_router_matches_reference_gate(deepseek_v41_reference, model_parallel):
    """Image rows routed with the text bias pick other experts than the model was trained to use."""
    num_experts, topk = 16, 4
    gen = torch.Generator(device="cuda").manual_seed(2)
    router = _router(num_experts, topk, image_token_id=IMAGE)
    assert "_vl_routing_bias" not in router.state_dict(), "frozen image routing bias must stay out of state_dict"
    router.expert_bias.copy_(torch.randn(num_experts, generator=gen, device="cuda"))
    router._vl_routing_bias.copy_(torch.randn(num_experts, generator=gen, device="cuda"))
    text_bias = router.expert_bias
    ids, x, weight, logits = _logits_and_ids(num_experts, gen)
    probs, routing_map = router.routing(logits, input_ids=ids)
    assert router.expert_bias is text_bias, "the text bias must be restored after the call"

    gate = SimpleNamespace(
        weight=weight,
        gate_temp=1.0,
        score_func="sqrtsoftplus",
        bias=router.expert_bias,
        bias_vl=router._vl_routing_bias,
        topk=topk,
        norm_topk_prob=True,
        route_scale=1.5,
    )
    is_image = (ids == IMAGE).T.reshape(-1)
    ref_weights, ref_indices = deepseek_v41_reference.model.Gate.forward(gate, x, is_image)
    ref_map = torch.zeros_like(routing_map).scatter(1, ref_indices, True)
    ref_probs = torch.zeros_like(probs).scatter(1, ref_indices, ref_weights)
    assert torch.equal(routing_map, ref_map), "selected experts differ from the reference"
    torch.testing.assert_close(probs, ref_probs, rtol=1e-6, atol=0)
    assert not torch.equal(routing_map[is_image], _text_bias_map(router, logits, ids)[is_image])


def _text_bias_map(router, logits, ids):
    """The routing image rows would get with the text bias, to show the test separates the two."""
    saved = router._vl_routing_bias.clone()
    router._vl_routing_bias.copy_(router.expert_bias)
    try:
        return router.routing(logits, input_ids=ids)[1]
    finally:
        router._vl_routing_bias.copy_(saved)


def test_router_without_images_matches_topk_router(model_parallel):
    """A vision checkpoint's text-only batch must route exactly as the plain Megatron router does."""
    num_experts, topk = 16, 4
    gen = torch.Generator(device="cuda").manual_seed(3)
    plain = _router(num_experts, topk, image_token_id=None)
    vision = _router(num_experts, topk, image_token_id=IMAGE)
    bias = torch.randn(num_experts, generator=gen, device="cuda")
    plain.expert_bias.copy_(bias)
    vision.expert_bias.copy_(bias)
    vision._vl_routing_bias.copy_(torch.randn(num_experts, generator=gen, device="cuda"))
    ids, _, _, logits = _logits_and_ids(num_experts, gen)
    ids = ids.masked_fill(ids == IMAGE, 0)
    expected = plain.routing(logits, input_ids=ids)
    got = vision.routing(logits, input_ids=ids)
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


def test_carry_keeps_ids_for_image_routing():
    """Under PP or full recompute, layers past the last Engram layer would route image tokens without their ids."""
    config = SimpleNamespace(
        num_layers=6,
        csa_compress_ratios=(0,) * 6,
        v41_kv_source_layer_ids=(),
        v41_index_source_layer_ids=(),
        v41_candidate_source_layer_id=-1,
        v41_candidate_block_size=0,
        v41_engram_layer_ids=(1, 2),
        v41_image_token_id=None,
    )
    assert [V41CarryPlan(config, layer).input_ids for layer in range(5)] == [True, True, False, False, False]
    config.v41_image_token_id = IMAGE
    assert all(V41CarryPlan(config, layer).input_ids for layer in range(5))
