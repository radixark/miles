"""GLM LoopLM on Megatron: the later-cycle slots are parameter-free aliases, and both runs train the loop weights.

Builds a tiny random model through the real launch path (model definition, spec, config loading)
and checks the structure the loop design rests on, including that activation recompute keeps the
gradients. Numerical agreement with the HF reference is a separate comparison.
"""

import contextlib
import importlib.util
import json
import pathlib
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.training import get_model
from safetensors.torch import save_file
from tests.ci.ci_register import register_cuda_ci
from tokenizers import Tokenizer, models
from tools.convert_hf_to_torch_dist import get_args
from transformers import PreTrainedTokenizerFast

from miles.backends.megatron_utils.checkpoint import create_mbridge_for_model
from miles.backends.megatron_utils.initialize import init
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named, load_lora_adapter_hf
from miles.backends.megatron_utils.lora.native.lora import wrap_model_provider_with_lora
from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters
from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf
from miles.backends.megatron_utils.model_provider import get_model_provider_func
from miles.backends.megatron_utils.named_weights import named_params_and_buffers
from miles.backends.training_utils.model_companion import ModelCompanionInstallationUtils
from miles.utils.external_utils.model_args_utils import load_model_args
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.lora.arguments import _hf_modules, _native_serving_targets, _resolve_lora_targets
from miles.utils.replay_base import all_replay_managers, indexer_replay_manager, routing_replay_manager
from miles_plugins.models.glm5 import glm5 as glm5_module
from miles_plugins.models.glm_loop import attention as loop_attention_module
from miles_plugins.models.glm_loop.layers import GlmLoopAliasLayer
from miles_plugins.models.glm_loop.loop_region import CarriedTensors, loop_state

_spec = importlib.util.spec_from_file_location(
    "dsa_reference", pathlib.Path(__file__).parent / "kernels/attention/dsa/dsa_reference.py"
)
dsa_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dsa_reference)

register_cuda_ci(est_time=600, suite="stage-b-2-gpu-h200", num_gpus=1, labels=["megatron"], hardware=["hopper"])

PRELUDE, LOOP, CYCLES, CODA = 4, 4, 2, 4
FIRST_CYCLE_SLOTS = range(PRELUDE, PRELUDE + LOOP)
LATER_CYCLE_SLOTS = range(PRELUDE + LOOP, PRELUDE + CYCLES * LOOP)
NUM_SLOTS = PRELUDE + CYCLES * LOOP + CODA
VOCAB_SIZE = 1024
INDEX_TOPK = 64
SWA_WINDOW = 16
SEQLENS = (200, 56, 131)  # longer than the top-k and the window, so both select a strict subset

# The checkpoint's own (physical) layout. The first coda layer is "shared" so the coda has to
# resume the first cycle's top-k chain, not the later cycle's.
TINY_HF_TEXT_CONFIG = dict(
    model_type="glm_loop_text",
    vocab_size=VOCAB_SIZE,
    hidden_size=256,
    intermediate_size=512,
    moe_intermediate_size=128,
    num_hidden_layers=PRELUDE + LOOP + CODA,
    num_attention_heads=8,
    num_key_value_heads=8,
    n_routed_experts=8,
    num_experts_per_tok=2,
    q_lora_rank=128,
    kv_lora_rank=512,
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=64,
    index_topk=INDEX_TOPK,
    index_head_dim=128,
    index_n_heads=8,
    indexer_types=["full", "shared", "full", "shared"]
    + ["full", "shared", "shared", "full"]
    + ["shared", "full", "shared", "shared"],
    mlp_layer_types=["dense"] * 2 + ["sparse"] * 10,
    loop_prelude_layers=PRELUDE,
    loop_layers=LOOP,
    loop_cycles=CYCLES,
    loop_coda_layers=CODA,
    loop_swa_window=SWA_WINDOW,
    loop_swa_sink=0,
    indexer_rope_interleave=True,
)
TINY_MODEL_SIZES = dict(
    prelude_layers=PRELUDE,
    loop_layers=LOOP,
    loop_cycles=CYCLES,
    coda_layers=CODA,
    n_dense_layers=2,
    hidden_size=256,
    ffn_hidden_size=512,
    num_attention_heads=8,
    num_experts=8,
    moe_router_topk=2,
    moe_ffn_hidden_size=128,
    q_lora_rank=128,
    qk_head_dim=64,
    v_head_dim=64,
    vocab_size=VOCAB_SIZE,
)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """One model and its launch args for the file: Megatron's parallel state and tokenizer are process globals."""
    tmp_path = tmp_path_factory.mktemp("glm_loop")
    checkpoint = tmp_path / "glm-loop-tiny"
    checkpoint.mkdir()
    hf_config = dict(model_type="glm_loop", architectures=["GlmLoopForConditionalGeneration"])
    (checkpoint / "config.json").write_text(json.dumps(hf_config | dict(text_config=TINY_HF_TEXT_CONFIG)))
    # Megatron's init builds the checkpoint's tokenizer.
    word_level = models.WordLevel({f"token{i}": i for i in range(VOCAB_SIZE)}, unk_token="token0")
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(word_level)).save_pretrained(checkpoint)

    argv = [
        "convert",
        *load_model_args("glm5.4-754B", rotary_base=1000000, **TINY_MODEL_SIZES).split(),
        "--hf-checkpoint",
        str(checkpoint),
        "--save",
        str(tmp_path / "torch_dist"),
        "--bf16",
        "--norm-epsilon",
        "1e-5",
        # As the launchers set them; with Megatron's default dropout two identical runs differ.
        "--attention-dropout",
        "0.0",
        "--hidden-dropout",
        "0.0",
    ]
    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setenv("CONVERT_KEEP_PP1", "1")
        args = get_args()
    with args.backend.mutable():
        args.backend.rank = 0
    with args.backend.force_all_mutable():
        # A training run's argument parsing derives this from the checkpoint config for DSA models;
        # the conversion tool's parser, used here, does not.
        args.backend.indexer_rope_interleave = TINY_HF_TEXT_CONFIG["indexer_rope_interleave"]
    init(args)
    # As a run with rollout replay enables them, before the model is built: modules register their
    # streams at construction. In the default stage a manager neither records nor replays.
    for manager in all_replay_managers:
        manager.enabled = True
    with args.backend.mutable():
        # Wrapped as in training: fused weight-gradient accumulation writes into DDP's main_grad.
        (ddp_model,) = get_model(get_model_provider_func(args), ModelType.encoder_or_decoder)
    try:
        yield ddp_model, args
    finally:
        for manager in all_replay_managers:
            manager.enabled = False
            manager.replays.clear()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.fixture
def tiny_model(tiny_run):
    return tiny_run[0]


def _batch():
    torch.manual_seed(0)
    total = sum(SEQLENS)
    tokens = torch.randint(0, VOCAB_SIZE, (1, total), device="cuda")
    cu_seqlens = torch.tensor([0, *torch.tensor(SEQLENS).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    packed_seq_params = PackedSeqParams(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max(SEQLENS),
        max_seqlen_kv=max(SEQLENS),
        qkv_format="thd",
        total_tokens=total,
    )
    return tokens, packed_seq_params


def _decoder(ddp_model):
    return ddp_model.module.module.decoder  # DDP -> Float16Module -> GPTModel


def _backward(ddp_model, tokens, packed_seq_params):
    """One forward and backward; the gradients land in each parameter's ``main_grad``."""
    ddp_model.zero_grad_buffer()
    logits = ddp_model(input_ids=tokens, position_ids=None, attention_mask=None, packed_seq_params=packed_seq_params)
    logits.float().logsumexp(-1).sum().backward()
    return logits


def test_later_cycle_slots_are_parameter_free_aliases(tiny_model):
    gpt_model = tiny_model.module.module
    layers = gpt_model.decoder.layers
    assert len(layers) == NUM_SLOTS
    for slot in LATER_CYCLE_SLOTS:
        assert isinstance(layers[slot], GlmLoopAliasLayer)
        assert not list(layers[slot].parameters()) and not list(layers[slot].children())
    state_dict_slots = {
        int(name.split(".")[2]) for name in gpt_model.state_dict() if name.startswith("decoder.layers.")
    }
    assert state_dict_slots == set(range(NUM_SLOTS)) - set(LATER_CYCLE_SLOTS)
    sharded_slots = {
        int(name.split(".")[2]) for name in gpt_model.sharded_state_dict() if name.startswith("decoder.layers.")
    }
    assert sharded_slots == state_dict_slots

    gate_names = [name for name, _ in gpt_model.named_parameters() if "loop_damp_gates" in name]
    assert gate_names == [
        f"decoder.layers.{PRELUDE}.loop_damp_gates.{cycle}.{kind}"
        for cycle in range(CYCLES)
        for kind in ("weight", "bias")
    ]


def test_each_run_of_a_router_replays_its_own_slots_stream(tiny_model):
    """The rollout engine numbers its routing streams by effective slot, and a loop router runs in two slots."""
    moe_layer_freq = tiny_model.module.module.config.moe_layer_freq
    streams = {
        slot: (layer.routing_replay if isinstance(layer, GlmLoopAliasLayer) else layer.mlp.router.routing_replay)
        for slot, layer in enumerate(_decoder(tiny_model).layers)
        if moe_layer_freq[slot]
    }
    assert {slot: replay.stream_idx for slot, replay in streams.items()} == {slot: slot for slot in streams}
    assert len(routing_replay_manager.replays) == len(streams)


INDEXER_LEAVES = (".wq_b.", ".wk.", ".k_norm.", ".weights_proj.")


def test_the_indexer_is_frozen(tiny_model):
    """The indexer selects its top-k without a gradient and has no auxiliary loss: DDP keeps no gradient for it."""
    indexer = {
        name: param for name, param in tiny_model.named_parameters() if any(leaf in name for leaf in INDEXER_LEAVES)
    }
    # module.module.decoder.layers.<slot>.self_attention.wk.weight
    assert {int(name.split(".")[4]) for name in indexer if name.endswith(".wk.weight")} == set(INDEXER_SLOTS)
    assert not [name for name, param in indexer.items() if param.requires_grad or hasattr(param, "main_grad")]


LOOP_LAYER_PREFIXES = tuple(f"module.module.decoder.layers.{slot}." for slot in FIRST_CYCLE_SLOTS)


def _gradients(ddp_model, tokens, packed_seq_params):
    """Every trained parameter's gradient after one forward and backward, and the logits."""
    logits = _backward(ddp_model, tokens, PackedSeqParams(**vars(packed_seq_params)))
    return _trained_gradients(ddp_model), logits.detach().float().clone()


def _trained_gradients(ddp_model):
    return {
        name: param.main_grad.float().clone() for name, param in ddp_model.named_parameters() if param.requires_grad
    }


@contextlib.contextmanager
def _activation_recompute(ddp_model, method: str, num_layers: int):
    """Megatron's full activation recompute, as the launchers enable it; the block reads it per forward."""
    config = _decoder(ddp_model).config
    saved = (config.recompute_granularity, config.recompute_method, config.recompute_num_layers)
    config.recompute_granularity, config.recompute_method, config.recompute_num_layers = "full", method, num_layers
    try:
        yield
    finally:
        config.recompute_granularity, config.recompute_method, config.recompute_num_layers = saved


def _worst_relative_difference(grads, reference, names=None):
    """(parameter name, relative difference) of the parameter that differs most; zero gradients must match exactly."""
    worst = ("", 0.0)
    for name in reference if names is None else names:
        norm = reference[name].norm()
        difference = (grads[name] - reference[name]).norm()
        relative = (difference / norm).item() if norm > 0 else float(difference > 0) * float("inf")
        worst = max(worst, (name, relative), key=lambda item: item[1])
    return worst


@pytest.fixture
def exact_sparse_attention(monkeypatch):
    """Swap the sparse-attention kernel for its autograd reference.

    The kernel's backward scatters into the KV with atomic adds, so two identical runs differ by about
    1e-2 on some gradients. With the reference a backward is reproducible bit for bit, which makes
    any error in how the loop carries gradients visible.
    """

    def reference(q, kv, indices, sm_scale, d_v=None):
        return dsa_reference.sparse_attention_ref(q, kv, indices, sm_scale, d_v).to(q.dtype)

    monkeypatch.setattr(glm5_module, "sparse_attention", reference)
    monkeypatch.setattr(loop_attention_module, "sparse_attention", reference)


def test_backward_reaches_the_loop_weights_and_gates(tiny_model):
    tokens, packed_seq_params = _batch()
    logits = _backward(tiny_model, tokens, packed_seq_params)
    assert logits.shape[-1] == VOCAB_SIZE and torch.isfinite(logits).all()
    assert loop_state(packed_seq_params).slot == NUM_SLOTS - 1

    missing = [
        name
        for name, param in tiny_model.named_parameters()
        if param.requires_grad
        # A routed expert that received no token legitimately has a zero gradient.
        and not (torch.isfinite(param.main_grad).all() and (param.main_grad.any() or ".mlp.experts." in name))
    ]
    assert not missing, f"no gradient on {missing}"


def test_a_backward_is_reproducible(tiny_model, exact_sparse_attention):
    """The exact comparisons below rest on this."""
    tokens, packed_seq_params = _batch()
    first, first_logits = _gradients(tiny_model, tokens, packed_seq_params)
    second, second_logits = _gradients(tiny_model, tokens, packed_seq_params)
    assert torch.equal(first_logits, second_logits)
    assert _worst_relative_difference(second, first)[1] == 0


def test_both_cycles_accumulate_on_the_first_microbatch(tiny_model, exact_sparse_attention):
    """A Transformer Engine module that believes it sees the first microbatch overwrites its weight
    gradient; on a loop layer that would erase the later cycle's share."""
    tokens, packed_seq_params = _batch()
    reference, _ = _gradients(tiny_model, tokens, packed_seq_params)
    flagged = [module for module in tiny_model.modules() if hasattr(module, "is_first_microbatch")]
    assert flagged
    for module in flagged:
        module.is_first_microbatch = True
    first_microbatch, _ = _gradients(tiny_model, tokens, packed_seq_params)
    assert _worst_relative_difference(first_microbatch, reference)[1] == 0


@pytest.mark.parametrize("recompute", [False, True], ids=["plain", "recompute"])
def test_the_later_cycle_trains_the_first_cycle_through_the_stand_ins(
    tiny_model, exact_sparse_attention, monkeypatch, recompute
):
    """Reading the carried tensors without stand-ins drops the later cycle's gradient into the first
    cycle, with the same logits: the comparisons in this file can tell."""
    tokens, packed_seq_params = _batch()
    with _activation_recompute(tiny_model, "uniform", 1) if recompute else contextlib.nullcontext():
        reference, reference_logits = _gradients(tiny_model, tokens, packed_seq_params)
        monkeypatch.setattr(CarriedTensors, "consume", lambda self, key: self._values[key].detach())
        cut, cut_logits = _gradients(tiny_model, tokens, packed_seq_params)
    assert torch.equal(cut_logits, reference_logits)
    for prefix in LOOP_LAYER_PREFIXES:
        name = f"{prefix}self_attention.linear_kv_down_proj.weight"
        relative = (cut[name] - reference[name]).norm() / reference[name].norm()
        assert relative > 0.1, f"{name}: cutting the stand-ins changed the gradient by only {relative:.2e}"


def test_the_stand_ins_give_the_gradient_of_one_shared_graph(tiny_model, exact_sparse_attention, monkeypatch):
    """Without recompute a consumer may also read the producer's tensor directly. That is the same
    gradient; in bf16 the two sum their contributions in a different order."""
    tokens, packed_seq_params = _batch()
    reference, _ = _gradients(tiny_model, tokens, packed_seq_params)
    monkeypatch.setattr(CarriedTensors, "consume", lambda self, key: self._values[key])
    shared_graph, _ = _gradients(tiny_model, tokens, packed_seq_params)
    name, difference = _worst_relative_difference(reference, shared_graph)
    assert difference < 2e-2, f"{name}: the stand-ins change the gradient by {difference:.2e}"


RECOMPUTE_CASES = pytest.mark.parametrize(
    "method,num_layers",
    [("uniform", 1), ("uniform", 3), ("block", 6)],
    ids=["every_layer", "chunks_across_region_boundaries", "first_layers_only"],
)


@RECOMPUTE_CASES
def test_activation_recompute_keeps_the_gradients(tiny_model, exact_sparse_attention, method, num_layers):
    """Recompute reruns each chunk of layers on its own, in reverse order; the loop's gradients must survive it."""
    tokens, packed_seq_params = _batch()
    reference, reference_logits = _gradients(tiny_model, tokens, packed_seq_params)
    with _activation_recompute(tiny_model, method, num_layers):
        recomputed, recomputed_logits = _gradients(tiny_model, tokens, packed_seq_params)

    assert torch.equal(recomputed_logits, reference_logits)
    once_used = [name for name in reference if not name.startswith(LOOP_LAYER_PREFIXES)]
    name, difference = _worst_relative_difference(recomputed, reference, once_used)
    assert difference == 0, f"{name}: recompute changes the gradient by {difference:.2e}"
    # A loop weight sums one gradient per cycle. Unless both runs go through fused accumulation,
    # plain autograd adds them in bf16 and recompute adds them in the gradient buffer.
    loop_weights = [name for name in reference if name.startswith(LOOP_LAYER_PREFIXES)]
    name, difference = _worst_relative_difference(recomputed, reference, loop_weights)
    assert difference < 1e-2, f"{name}: recompute changes the gradient by {difference:.2e}"


@RECOMPUTE_CASES
def test_activation_recompute_keeps_the_gradients_with_the_kernels(tiny_model, method, num_layers):
    """The same comparison through the real kernels, whose backward is not reproducible bit for bit."""
    tokens, packed_seq_params = _batch()
    reference, reference_logits = _gradients(tiny_model, tokens, packed_seq_params)
    with _activation_recompute(tiny_model, method, num_layers):
        recomputed, recomputed_logits = _gradients(tiny_model, tokens, packed_seq_params)
    assert torch.equal(recomputed_logits, reference_logits)
    name, difference = _worst_relative_difference(recomputed, reference)
    assert difference < 5e-2, f"{name}: recompute changes the gradient by {difference:.2e}"


MOE_SLOTS = [slot for slot in range(NUM_SLOTS) if slot >= 2]  # the first two physical layers are dense
INDEXER_SLOTS = [0, 2, 4, 7, 13]  # first-run slots whose physical layer is "full"


@contextlib.contextmanager
def _replay_stage(stage: str):
    for manager in all_replay_managers:
        manager.stage = stage
    try:
        yield
    finally:
        for manager in all_replay_managers:
            manager.stage = "fallthrough"


def _forward(ddp_model, tokens, packed_seq_params):
    return ddp_model(input_ids=tokens, position_ids=None, attention_mask=None, packed_seq_params=packed_seq_params)


@pytest.fixture
def recorded_selections(tiny_model):
    """Every replay stream holds the model's own selection for one forward of the batch."""
    for manager in all_replay_managers:
        manager.clear_all()
    with _replay_stage("record"), torch.no_grad():
        logits = _forward(tiny_model, *_batch())
    yield logits
    for manager in all_replay_managers:
        manager.clear_all()


def _routing_stream(ddp_model, slot: int):
    layer = _decoder(ddp_model).layers[slot]
    return layer.routing_replay if isinstance(layer, GlmLoopAliasLayer) else layer.mlp.router.routing_replay


def test_every_moe_slot_has_its_own_routing_stream_in_slot_order(tiny_model, recorded_selections):
    """The manager feeds its n-th stream the rollout's n-th MoE slot."""
    streams = [_routing_stream(tiny_model, slot) for slot in MOE_SLOTS]
    assert all(a is b for a, b in zip(routing_replay_manager.replays, streams, strict=True))
    assert [len(stream.top_indices_list) for stream in streams] == [1] * len(MOE_SLOTS)
    for first_slot, later_slot in zip(FIRST_CYCLE_SLOTS, LATER_CYCLE_SLOTS, strict=True):
        first = _routing_stream(tiny_model, first_slot).top_indices_list[0]
        later = _routing_stream(tiny_model, later_slot).top_indices_list[0]
        assert first.shape == later.shape and not torch.equal(first, later)


def test_the_indexer_runs_once_per_full_first_run_slot(tiny_model, recorded_selections):
    """Shared layers and the later cycle reuse a top-k, so they consume no stream."""
    recorded = {replay.stream_idx for replay in indexer_replay_manager.replays if replay.top_indices_list}
    assert recorded == set(INDEXER_SLOTS)
    assert all(len(replay.top_indices_list) <= 1 for replay in indexer_replay_manager.replays)


def test_replaying_the_recorded_selections_reproduces_the_forward(tiny_model, recorded_selections):
    tokens, packed_seq_params = _batch()
    with _replay_stage("replay_forward"), torch.no_grad():
        replayed = _forward(tiny_model, tokens, packed_seq_params)
    assert torch.equal(replayed, recorded_selections)

    # Each run of a loop router reads its own slot: with the two cycles' streams exchanged the output moves.
    first, later = (_routing_stream(tiny_model, slots[1]) for slots in (FIRST_CYCLE_SLOTS, LATER_CYCLE_SLOTS))
    first.top_indices_list, later.top_indices_list = later.top_indices_list, first.top_indices_list
    for manager in all_replay_managers:
        manager.clear_all_forward()
    with _replay_stage("replay_forward"), torch.no_grad():
        exchanged = _forward(tiny_model, tokens, packed_seq_params)
    assert not torch.equal(exchanged, recorded_selections)


def test_replay_under_activation_recompute_keeps_the_gradients(tiny_model, exact_sparse_attention):
    """Recompute reruns the slots in reverse order during backward, each reading its slot's stream again."""
    tokens, packed_seq_params = _batch()
    with _activation_recompute(tiny_model, "uniform", 1):
        reference, reference_logits = _gradients(tiny_model, tokens, packed_seq_params)
        for manager in all_replay_managers:
            manager.clear_all()
        try:
            with _replay_stage("record"), torch.no_grad():
                _forward(tiny_model, tokens, PackedSeqParams(**vars(packed_seq_params)))
            tiny_model.zero_grad_buffer()
            with _replay_stage("replay_forward"):
                logits = _forward(tiny_model, tokens, PackedSeqParams(**vars(packed_seq_params)))
            with _replay_stage("replay_backward"):
                logits.float().logsumexp(-1).sum().backward()
            consumed = [(replay.forward_index, replay.backward_index) for replay in routing_replay_manager.replays]
            replayed = _trained_gradients(tiny_model)
        finally:
            for manager in all_replay_managers:
                manager.clear_all()
    assert consumed == [(1, 1)] * len(MOE_SLOTS)
    assert torch.equal(logits.detach().float(), reference_logits)
    assert _worst_relative_difference(replayed, reference)[1] == 0


def _expected_checkpoint_names() -> set[str]:
    """The released checkpoint's tensor names for the tiny layout: physical layers, GLM-5 leaf names."""
    attention = [
        "q_a_proj.weight",
        "q_a_layernorm.weight",
        "q_b_proj.weight",
        "kv_a_proj_with_mqa.weight",
        "kv_a_layernorm.weight",
        "kv_b_proj.weight",
        "o_proj.weight",
    ]
    indexer = ["wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight"]
    projections = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]
    names = {"model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"}
    names |= {f"loop_region_gate_1_{cycle}.{kind}" for cycle in range(CYCLES) for kind in ("weight", "bias")}
    for layer, (indexer_type, mlp_type) in enumerate(
        zip(TINY_HF_TEXT_CONFIG["indexer_types"], TINY_HF_TEXT_CONFIG["mlp_layer_types"], strict=True)
    ):
        prefix = f"model.language_model.layers.{layer}."
        names |= {prefix + "input_layernorm.weight", prefix + "post_attention_layernorm.weight"}
        names |= {f"{prefix}self_attn.{leaf}" for leaf in attention}
        if indexer_type == "full":
            names |= {f"{prefix}self_attn.indexer.{leaf}" for leaf in indexer}
        if mlp_type == "dense":
            names |= {f"{prefix}mlp.{leaf}" for leaf in projections}
            continue
        names |= {prefix + "mlp.gate.weight", prefix + "mlp.gate.e_score_correction_bias"}
        names |= {f"{prefix}mlp.shared_experts.{leaf}" for leaf in projections}
        names |= {
            f"{prefix}mlp.experts.{expert}.{leaf}"
            for expert in range(TINY_HF_TEXT_CONFIG["n_routed_experts"])
            for leaf in projections
        }
    return names


def test_weights_round_trip_through_the_checkpoint_names(tiny_run, tmp_path):
    """Megatron -> checkpoint names -> Megatron: the two converters are inverses and name every tensor
    as the released checkpoint does, by physical layer."""
    ddp_model, args = tiny_run
    # What converter_model_name gives a training run without --model-name.
    model_name = type(load_hf_config(args.hf_checkpoint)).__name__.lower()
    weights = dict(named_params_and_buffers(args, [ddp_model]))

    exported = {}
    for name, tensor in weights.items():
        for hf_name, hf_tensor in convert_to_hf(args, model_name, name, tensor.detach()):
            assert hf_name not in exported, f"{hf_name} is exported twice"
            exported[hf_name] = hf_tensor.contiguous()
    assert set(exported) == _expected_checkpoint_names()

    checkpoint = tmp_path / "exported"
    checkpoint.mkdir()
    shutil.copy(pathlib.Path(args.hf_checkpoint) / "config.json", checkpoint)
    save_file(exported, checkpoint / "model.safetensors")

    original = {name: tensor.detach().clone() for name, tensor in weights.items()}
    with torch.no_grad():
        for tensor in weights.values():
            tensor.normal_()
    # As tools/convert_hf_to_torch_dist.py loads a checkpoint.
    bridge = create_mbridge_for_model([ddp_model], str(checkpoint))
    with ModelCompanionInstallationUtils.hide([ddp_model]):
        bridge.load_weights([ddp_model], str(checkpoint), memory_efficient=True)
    changed = [name for name, tensor in weights.items() if not torch.equal(tensor, original[name])]
    assert not changed, f"not restored bit for bit: {changed[:5]} ({len(changed)} of {len(weights)})"


LORA_RANK, LORA_ALPHA = 8, 16.0
# What native LoRA adapts in each physical layer: GLM-5's attention projections except kv_b_proj
# (the DSA attention absorbs its weight), and the dense or shared-expert MLP. Routed experts stay frozen.
LORA_ATTENTION_LEAVES = {"q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"}
LORA_MLP_LEAVES = {"gate_proj", "up_proj", "down_proj"}


class _LoraRunArgs:
    """The conversion tool's config plus the LoRA fields a training run's argument parsing adds."""

    def __init__(self, args, **lora_fields):
        self._args = args
        vars(self).update(lora_fields)

    def __getattr__(self, name):
        return getattr(self._args, name)


@pytest.fixture(scope="module")
def lora_model(tiny_run):
    """A second model of the same config with native LoRA attached, as a LoRA run builds it."""
    _, args = tiny_run
    hf_config = load_hf_config(args.hf_checkpoint)
    # Adapter naming checks its names against the checkpoint's tensor names; this directory holds no weights.
    index = {"weight_map": {name: "model.safetensors" for name in _expected_checkpoint_names()}}
    (pathlib.Path(args.hf_checkpoint) / "model.safetensors.index.json").write_text(json.dumps(index))

    launch = SimpleNamespace(
        target_modules="attn,mlp",
        exclude_modules="*.mlp.experts.*",
        multi_lora=False,
        lora_type="canonical_lora",
        experts_shared_outer_loras=False,
        megatron_to_hf_mode="raw",
        hf_checkpoint=args.hf_checkpoint,
    )
    hf_targets = _resolve_lora_targets(launch, hf_config)
    assert _native_serving_targets(launch, hf_config, hf_targets, _hf_modules(hf_config)) == hf_targets

    lora_args = _LoraRunArgs(
        args,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        hf_lora_targets=hf_targets,
        lora_A_init_method="xavier",
        multi_lora=False,
        model_name=None,
    )
    provider = wrap_model_provider_with_lora(get_model_provider_func(lora_args), lora_args)
    # Built without replay streams: the replay tests count the first model's.
    for manager in all_replay_managers:
        manager.enabled = False
    try:
        with lora_args.backend.mutable():
            (ddp_model,) = get_model(provider, ModelType.encoder_or_decoder)
    finally:
        for manager in all_replay_managers:
            manager.enabled = True
    # A fresh adapter has B = 0 and so no gradient on A.
    torch.manual_seed(1)
    with torch.no_grad():
        for param in ddp_model.parameters():
            if param.requires_grad:
                param.normal_(std=0.02)
    return ddp_model


def test_lora_adapters_are_named_by_physical_layer_and_shared_by_both_cycles(lora_model):
    adapters = list(iter_adapters([lora_model]))
    leaves_by_block = {}
    for adapter in adapters:
        for projection in adapter.projection_specs:
            leaves_by_block.setdefault(adapter.hf_prefix, set()).add(projection.hf_leaf)

    expected = {}
    for layer, mlp_type in enumerate(TINY_HF_TEXT_CONFIG["mlp_layer_types"]):
        prefix = f"model.language_model.layers.{layer}."
        expected[prefix + "self_attn."] = LORA_ATTENTION_LEAVES
        expected[prefix + ("mlp." if mlp_type == "dense" else "mlp.shared_experts.")] = LORA_MLP_LEAVES
    assert leaves_by_block == expected

    # The later-cycle slots hold no adapter of their own: they rerun the first cycle's adapted modules.
    layers = _decoder(lora_model).layers
    for slot in LATER_CYCLE_SLOTS:
        assert not list(layers[slot].parameters()) and not list(layers[slot].children())
    trainable = {name for name, param in lora_model.named_parameters() if param.requires_grad}
    assert trainable and all("lora" in name for name in trainable)


def _lora_gradients(ddp_model, tokens, packed_seq_params):
    _backward(ddp_model, tokens, PackedSeqParams(**vars(packed_seq_params)))
    return {
        name: param.main_grad.float().clone() for name, param in ddp_model.named_parameters() if param.requires_grad
    }


def test_lora_gradients_with_a_frozen_base_survive_activation_recompute(lora_model, exact_sparse_attention):
    """With the base frozen, the tensors the loop carries still hold the adapters' gradient."""
    tokens, packed_seq_params = _batch()
    reference = _lora_gradients(lora_model, tokens, packed_seq_params)
    assert all(torch.isfinite(grad).all() and grad.any() for grad in reference.values())
    with _activation_recompute(lora_model, "uniform", 1):
        recomputed = _lora_gradients(lora_model, tokens, packed_seq_params)

    loop_adapters = [name for name in reference if name.startswith(LOOP_LAYER_PREFIXES)]
    once_used = [name for name in reference if not name.startswith(LOOP_LAYER_PREFIXES)]
    assert loop_adapters and once_used
    assert _worst_relative_difference(recomputed, reference, once_used)[1] == 0
    # The two cycles' contributions are summed in bf16 without recompute and in fp32 with it.
    assert _worst_relative_difference(recomputed, reference, loop_adapters)[1] < 1e-2


def test_lora_adapter_round_trips_through_its_export(lora_model, tmp_path):
    exported = dict(export_lora_hf_named(iter_adapters([lora_model])))
    layers = {int(name.split(".")[3]) for name in exported}
    assert layers == set(range(PRELUDE + LOOP + CODA)), "adapters are exported by physical layer"
    save_file(exported, tmp_path / "adapter_model.safetensors")

    adapter_params = {name: param for name, param in lora_model.named_parameters() if param.requires_grad}
    original = {name: param.detach().clone() for name, param in adapter_params.items()}
    with torch.no_grad():
        for param in adapter_params.values():
            param.normal_()
    assert load_lora_adapter_hf([lora_model], str(tmp_path)) == len(exported)
    changed = [name for name, param in adapter_params.items() if not torch.equal(param, original[name])]
    assert not changed, f"not restored bit for bit: {changed[:5]} ({len(changed)} of {len(adapter_params)})"
