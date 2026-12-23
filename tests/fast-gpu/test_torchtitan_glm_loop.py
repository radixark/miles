"""GLM LoopLM's blocks on torchtitan: the loop layers run once per cycle on one set of weights.

Three gradient paths cross blocks: the first cycle's KV into the later cycles, each cycle's input into its damp
blend, and the damp gates' beta. Activation recompute reruns every block on its own, so a path that left the
block's explicit inputs and outputs would lose its gradient without changing the forward.
"""

from tests.ci.ci_register import register_cuda_ci

# The DSA kernels are CUDA only.
register_cuda_ci(est_time=60, suite="stage-b-2-gpu-h200", labels=["torchtitan"], hardware=["hopper"], num_gpus=2)

import json
from argparse import Namespace
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch_remat as remat
from tests.fast.dist_utils import init_gloo, run_multiprocess
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig

pytest.importorskip("sglang.srt.configs.glm_loop")

from torchtitan.models.common.linear import GroupedLinear, Linear

from miles.backends.torchtitan_utils import lora, routing_replay
from miles.backends.torchtitan_utils.config import build_model_config
from miles.backends.torchtitan_utils.lora_checkpoint import probe_torchtitan_row_mapping
from miles.backends.torchtitan_utils.lora_names import is_adapter_key, iter_hf_adapter_tensors
from miles.backends.training_utils.checkpoint.adapter.key_mapping import (
    map_named_tensors_to_hf_keys,
    map_peft_keys_to_hf_keys,
)
from miles.backends.training_utils.replay import routing_replay as shared_replay
from miles.utils.distributed_utils import init_gloo_group
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles.utils.replay_base import all_replay_managers, indexer_replay_manager, routing_replay_manager

_TOPK = 64
_WINDOW = 16
_VOCAB = 128
# 2 prelude + 2 loop + 2 coda checkpoint layers, the loop run twice.
_INDEXER_TYPES = ["full", "shared", "full", "shared", "shared", "full"]
_LOOP_LAYERS = (3, 4)
_NUM_EXPERTS = 8
_EXPERTS_PER_TOKEN = 2
# Effective slots: 0-1 prelude, 2-3 first cycle, 4-5 second cycle, 6-7 coda. Checkpoint layer 1 is dense.
_MOE_SLOTS = (1, 2, 3, 4, 5, 6, 7)
# slot -> the 1-indexed checkpoint layer it runs
_SLOT_LAYER = {1: 2, 2: 3, 3: 4, 4: 3, 5: 4, 6: 5, 7: 6}
_INDEXER_SLOTS = (0, 2, 7)
# GLM-5.2's attention and indexer shapes, which the DSA kernels are built for; everything else is shrunk.
_TEXT_CONFIG = dict(
    model_type="glm_loop_text",
    hidden_size=64,
    num_hidden_layers=6,
    loop_prelude_layers=2,
    loop_layers=2,
    loop_cycles=2,
    loop_coda_layers=2,
    loop_swa_window=_WINDOW,
    loop_swa_sink=0,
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
    indexer_rope_interleave=True,
    indexer_types=_INDEXER_TYPES,
    layer_types=["indexed_attention"] * 6,
    mlp_layer_types=["dense"] + ["sparse"] * 5,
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
# The recipe's LoRA targets: attention without kv_b_proj, the dense MLP and the shared expert.
_LORA_RANK = 4
_LORA_TARGETS = [
    f"model.language_model.layers.*.{module}"
    for module in (
        *(f"self_attn.{p}" for p in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")),
        *(f"mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")),
        *(f"mlp.shared_experts.{p}" for p in ("gate_proj", "up_proj", "down_proj")),
    )
]
# The routed experts, which a recipe may add: one adapter per expert, targeted for all experts of a layer together.
# torchtitan's grouped LoRA needs a rank that is a multiple of 8.
_EXPERT_LORA_RANK = 8
_EXPERT_LORA_TARGETS = [f"model.language_model.layers.*.mlp.experts.{p}" for p in ("gate_up_proj", "down_proj")]
# packed document lengths; every document is longer than _TOPK, so its later rows attend sparsely
_DOC_LENGTHS = [100, 80]
_SEQ_LEN = 256


_HF_CONFIG = dict(model_type="glm_loop", tie_word_embeddings=False, text_config=_TEXT_CONFIG)


def _model_config(tmp_path, *, with_lora: bool = False, with_expert_lora: bool = False):
    """``with_expert_lora``: the recipe's adapters and the routed experts', at the rank the grouped ones need."""
    config = _HF_CONFIG
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_config = build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_loop", titan_model_flavor="tiny", seq_length=_SEQ_LEN)),
        parallelism=ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )
    if with_expert_lora:
        return lora.convert_model_config(
            model_config, hf_targets=_LORA_TARGETS + _EXPERT_LORA_TARGETS, rank=_EXPERT_LORA_RANK, alpha=8
        )
    if with_lora:
        model_config = lora.convert_model_config(model_config, hf_targets=_LORA_TARGETS, rank=_LORA_RANK, alpha=8)
    return model_config


def _build(tmp_path, *, recompute: bool, with_lora: bool = False, with_expert_lora: bool = False):
    model_config = _model_config(tmp_path, with_lora=with_lora, with_expert_lora=with_expert_lora)
    torch.manual_seed(0)
    model = model_config.build()
    model.init_states()
    # the reference initialization leaves the gates' weights at zero, where beta ignores the cycle input
    for gate in model.loop_damp_gates:
        torch.nn.init.normal_(gate.weight, std=0.5)
    model = model.to("cuda", torch.bfloat16)
    if recompute:
        FullActivationRematConfig().apply(model)
    return model


def _forward_backward(model, cut_first_cycle_kv: bool = False):
    """One microbatch's train pass; returns each parameter's gradient and how the blocks and indexers ran."""
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, _VOCAB, (sum(_DOC_LENGTHS),), generator=generator).cuda()
    positions = torch.cat([torch.arange(n) for n in _DOC_LENGTHS]).cuda()
    runs = {"block": [], "later_cycle": [], "indexer": [], "indexer_in_recompute": 0, "keys": {}}
    handles = []
    for name, block in model.layers.items():
        layer = int(name) + 1

        def ran(module, args, output, layer=layer):
            if not remat.is_recomputing():
                runs["block"].append(layer)
                if len(args) > 3 and args[3] is not None:
                    runs["later_cycle"].append(layer)

        def attended(module, args, kwargs, layer=layer):
            # (key rows, key rows a query can pick from) of every run, recompute included
            earlier_bank = kwargs["earlier_bank_TD"]
            key_rows = args[1].shape[0] + (0 if earlier_bank is None else earlier_bank.shape[0])
            runs["keys"].setdefault(layer, []).append((key_rows, kwargs["topk_TK"].shape[1]))

        handles.append(block.register_forward_hook(ran))
        handles.append(block.attention.inner_attention.register_forward_pre_hook(attended, with_kwargs=True))
        if block.attention.indexer is not None:

            def indexed(module, args, output, layer=layer):
                if remat.is_recomputing():
                    runs["indexer_in_recompute"] += 1
                else:
                    runs["indexer"].append(layer)

            handles.append(block.attention.indexer.register_forward_hook(indexed))
        if cut_first_cycle_kv and layer in _LOOP_LAYERS:
            handles.append(block.register_forward_hook(lambda module, args, output: (output[0], output[1].detach())))
    metadata = model._get_attention_metadata(
        positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
    )
    model.zero_grad(set_to_none=True)
    logits = model(tokens, positions, metadata)
    logits.float().square().mean().backward()
    for handle in handles:
        handle.remove()
    grads = {name: p.grad.float() for name, p in model.named_parameters() if p.grad is not None}
    return grads, runs


def _max_relative_difference(actual: dict, reference: dict) -> float:
    assert actual.keys() == reference.keys()
    return max(
        float((actual[name] - reference[name]).norm() / reference[name].norm().clamp_min(1e-30)) for name in reference
    )


def test_a_loop_layer_runs_once_per_cycle_and_its_indexer_once(tmp_path):
    grads, runs = _forward_backward(_build(tmp_path, recompute=True))
    assert runs["block"] == [1, 2, 3, 4, 3, 4, 5, 6]
    assert runs["later_cycle"] == [3, 4]
    # a later cycle reads the first cycle's top-k back, so only the first run of a "full" layer scores
    assert runs["indexer"] == [1, 3, 6]
    assert runs["indexer_in_recompute"] == 0
    num_tokens = sum(_DOC_LENGTHS)
    # a later cycle attends over two banks of keys: the first cycle's at its top-k, its own in the window
    assert runs["keys"][3][:2] == [(num_tokens, _TOPK), (2 * num_tokens, _TOPK + _WINDOW)]
    assert runs["keys"][5][0] == (num_tokens, _TOPK)
    # the indexer only picks rows; both damp gates train
    assert not any(".indexer." in name for name in grads)
    gates = [grad for name, grad in grads.items() if name.startswith("loop_damp_gates.")]
    assert len(gates) == 4 and all(bool(grad.any()) for grad in gates)


def test_recompute_keeps_the_gradients_that_cross_blocks(tmp_path):
    plain, _ = _forward_backward(_build(tmp_path, recompute=False))
    recomputed, _ = _forward_backward(_build(tmp_path, recompute=True))
    # the sparse attention kernel's backward accumulates in a different order from run to run
    assert _max_relative_difference(recomputed, plain) < 2e-2
    # the comparison would see a lost path: without the first cycle's KV the gradients move far more than that
    cut, _ = _forward_backward(_build(tmp_path, recompute=False), cut_first_cycle_kv=True)
    assert _max_relative_difference(cut, plain) > 0.1


@pytest.fixture
def replaying(tmp_path):
    for manager in all_replay_managers:
        manager.enabled = True
        manager.enable_check_replay_result = False
        manager.replays = []
    model = _build(tmp_path, recompute=True)
    routing_replay.install([model])
    yield model
    for manager in all_replay_managers:
        manager.enabled = False
        manager.replays = []
        manager.current = None
        manager.stage = shared_replay.FALLTHROUGH


def _slot_experts(num_tokens: int, slot: int) -> torch.Tensor:
    """A different pair of experts per slot, so a run that read another slot's stream would show."""
    first = (torch.arange(num_tokens) + slot) % _NUM_EXPERTS
    return torch.stack([first, (first + 1) % _NUM_EXPERTS], dim=1)


def test_each_run_of_a_loop_router_replays_its_own_slot(replaying):
    model = replaying
    # the engine captures one stream per effective slot
    assert sorted(replay.stream_idx for replay in routing_replay_manager.replays) == list(_MOE_SLOTS)
    assert sorted(replay.stream_idx for replay in indexer_replay_manager.replays) == list(_INDEXER_SLOTS)

    num_tokens = sum(_DOC_LENGTHS)
    rows = torch.arange(num_tokens)[:, None].expand(num_tokens, _TOPK)
    starts = torch.cat([torch.full((n,), start) for n, start in zip(_DOC_LENGTHS, [0, _DOC_LENGTHS[0]], strict=True)])
    # each row's _TOPK oldest visible keys of its own document, -1 padded
    oldest = starts[:, None] + torch.arange(_TOPK)[None, :]
    oldest = torch.where(oldest <= rows, oldest, -1).to(torch.int32)
    num_microbatches = 2
    for replay in routing_replay_manager.replays:
        for _ in range(num_microbatches):
            replay.record(_slot_experts(num_tokens, replay.stream_idx))
    for replay in indexer_replay_manager.replays:
        for _ in range(num_microbatches):
            replay.record(oldest)

    routed = {layer: [] for layer in set(_SLOT_LAYER.values())}
    handles = [
        block.feed_forward.router.register_forward_hook(
            lambda module, args, output, layer=int(name) + 1: (
                None if remat.is_recomputing() else routed[layer].append(output[1].cpu())
            )
        )
        for name, block in model.layers.items()
        if int(name) + 1 in routed
    ]
    with shared_replay.stage(shared_replay.REPLAY_BACKWARD):
        # every stream advances once per microbatch, recompute included
        with routing_replay.consumption_guard([model], num_microbatches):
            for _ in range(num_microbatches):
                _forward_backward(model)
    for handle in handles:
        handle.remove()

    for layer, runs in routed.items():
        slots = [slot for slot, slot_layer in _SLOT_LAYER.items() if slot_layer == layer]
        # a loop layer's router ran once per cycle and per microbatch, each run with its slot's picks
        assert len(runs) == len(slots) * num_microbatches
        for run, slot in zip(runs, slots * num_microbatches, strict=True):
            # The trainer orders a row's experts by score. The slot determines their ids.
            assert torch.equal(run.sort(dim=-1).values, _slot_experts(num_tokens, slot).sort(dim=-1).values)


def test_lora_adapts_the_recipes_projections_of_each_checkpoint_layer_once(tmp_path):
    model_config = _model_config(tmp_path, with_lora=True)
    adapted = sorted(fqn for fqn, cfg, _, _ in model_config.traverse(Linear.Config) if getattr(cfg, "rank", 0))
    attention = [f"attention.{p}" for p in ("wkv_a", "wo", "wq_a", "wq_b")]
    # gate and up are one fused projection with one shared lora_A; layer 1 is dense, layers 2-6 are MoE
    expected = [f"layers.0.{p}" for p in (*attention, "feed_forward.w13", "feed_forward.w2")]
    for layer in range(1, 6):
        mlp = ("feed_forward.shared_experts.w13", "feed_forward.shared_experts.w2")
        expected += [f"layers.{layer}.{p}" for p in (*attention, *mlp)]
    # nothing on kv_b_proj (the absorbed attention reads its weight directly), the indexer, the router or the gates
    assert adapted == sorted(expected)

    with torch.device("meta"):
        model = model_config.build()
    sd_adapter = model_config._owner.state_dict_adapter_cls(model_config, None)
    exported = dict(iter_hf_adapter_tensors(sd_adapter, model.state_dict()))
    modules = {name.rsplit(".lora_", 1)[0] for name in exported}
    # one PEFT adapter per HF projection of a checkpoint layer: the loop layers appear once, not once per cycle
    assert len(modules) == 6 * 4 + 3 + 5 * 3
    assert all(name.startswith("model.language_model.layers.") for name in modules)
    assert len(exported) == 2 * len(modules)


def test_lora_adapts_every_routed_expert_of_each_moe_checkpoint_layer(tmp_path):
    model_config = _model_config(tmp_path, with_expert_lora=True)
    grouped = {fqn: cfg for fqn, cfg, _, _ in model_config.traverse(GroupedLinear.Config)}
    # gate and up of the routed experts are one grouped projection, down another; layer 1 is dense
    assert set(grouped) == {
        f"layers.{layer}.feed_forward.routed_experts.{p}" for layer in range(1, 6) for p in ("w13", "w2")
    }
    assert all(cfg.rank == _EXPERT_LORA_RANK for cfg in grouped.values())

    with torch.device("meta"):
        model = model_config.build()
    sd_adapter = model_config._owner.state_dict_adapter_cls(model_config, None)
    exported = dict(iter_hf_adapter_tensors(sd_adapter, model.state_dict()))
    experts = {name: tensor for name, tensor in exported.items() if ".mlp.experts." in name}
    # one tensor per checkpoint layer, projection and factor, with every expert in it
    assert sorted(experts) == sorted(
        f"model.language_model.layers.{layer}.mlp.experts.{leaf}.lora_{factor}.weight"
        for layer in range(1, 6)
        for leaf in ("gate_proj", "up_proj", "down_proj")
        for factor in "AB"
    )
    hidden, intermediate = _TEXT_CONFIG["hidden_size"], _TEXT_CONFIG["moe_intermediate_size"]
    shapes = {name.split(".mlp.experts.")[1]: tuple(tensor.shape) for name, tensor in experts.items()}
    assert shapes == {
        "gate_proj.lora_A.weight": (_NUM_EXPERTS, _EXPERT_LORA_RANK, hidden),
        "gate_proj.lora_B.weight": (_NUM_EXPERTS, intermediate, _EXPERT_LORA_RANK),
        "up_proj.lora_A.weight": (_NUM_EXPERTS, _EXPERT_LORA_RANK, hidden),
        "up_proj.lora_B.weight": (_NUM_EXPERTS, intermediate, _EXPERT_LORA_RANK),
        "down_proj.lora_A.weight": (_NUM_EXPERTS, _EXPERT_LORA_RANK, intermediate),
        "down_proj.lora_B.weight": (_NUM_EXPERTS, hidden, _EXPERT_LORA_RANK),
    }
    # the recipe's adapters are named as without the experts'
    assert len(exported) - len(experts) == 2 * (6 * 4 + 3 + 5 * 3)


def test_a_grouped_adapter_is_named_by_the_base_weights_own_split(tmp_path):
    """Expert e's lora_B rows are the rows of row e of the grouped lora_b, and which half of the fused projection is
    gate comes from the state-dict adapter's split of the base weight."""
    model_config = _model_config(tmp_path, with_expert_lora=True)
    sd_adapter = model_config._owner.state_dict_adapter_cls(model_config, None)
    hidden, intermediate, rank = _TEXT_CONFIG["hidden_size"], _TEXT_CONFIG["moe_intermediate_size"], _EXPERT_LORA_RANK
    generator = torch.Generator().manual_seed(3)
    projection = "layers.2.feed_forward.routed_experts.w13"
    lora_a = torch.randn(_NUM_EXPERTS, rank, hidden, generator=generator)
    lora_b = torch.randn(_NUM_EXPERTS, 2, intermediate, rank, generator=generator)
    exported = dict(
        iter_hf_adapter_tensors(
            sd_adapter, {f"{projection}.lora_a.weight": lora_a, f"{projection}.lora_b.weight": lora_b}
        )
    )

    base = torch.zeros(_NUM_EXPERTS, 2, intermediate, hidden)
    base[..., :rank] = lora_b
    base_split = sd_adapter.to_hf({f"{projection}.weight": base})
    experts = "model.language_model.layers.2.mlp.experts"
    for leaf in ("gate_proj", "up_proj"):
        # gate and up share the projection's lora_A, as a dense fused projection's HF projections do
        assert exported[f"{experts}.{leaf}.lora_A.weight"] is lora_a
        for expert in range(_NUM_EXPERTS):
            assert torch.equal(
                exported[f"{experts}.{leaf}.lora_B.weight"][expert],
                base_split[f"{experts}.{expert}.{leaf}.weight"][:, :rank],
            )


def _randomize_lora_b(model):
    generator = torch.Generator().manual_seed(2)
    for name, param in model.named_parameters():
        if name.endswith(".lora_b.weight"):
            param.data.copy_(torch.randn(param.shape, generator=generator).to(param) * 0.05)


@pytest.mark.parametrize("with_expert_lora", [False, True])
def test_recompute_keeps_the_adapter_gradients_with_a_frozen_base(tmp_path, with_expert_lora):
    grads = {}
    for recompute in (False, True):
        model = _build(tmp_path, recompute=recompute, with_lora=True, with_expert_lora=with_expert_lora)
        # lora_B starts at zero, where lora_A gets no gradient
        _randomize_lora_b(model)
        grads[recompute], runs = _forward_backward(model)
        assert runs["block"] == [1, 2, 3, 4, 3, 4, 5, 6]
    # only the adapters train, and every one of them does
    trained = set(grads[True])
    assert trained and all(".lora_a." in name or ".lora_b." in name for name in trained)
    adapters = {name for name, _ in model.named_parameters() if ".lora_a." in name or ".lora_b." in name}
    assert trained == adapters
    assert all(bool(grad.any()) for grad in grads[True].values())
    assert _max_relative_difference(grads[True], grads[False]) < 2e-2


def test_a_loop_layers_adapter_runs_in_every_cycle(tmp_path):
    model = _build(tmp_path, recompute=True, with_lora=True)
    runs = {}
    handles = [
        block.attention.wo.register_forward_hook(
            lambda module, args, output, layer=int(name) + 1: (
                None if remat.is_recomputing() else runs.__setitem__(layer, runs.get(layer, 0) + 1)
            )
        )
        for name, block in model.layers.items()
    ]
    _forward_backward(model)
    for handle in handles:
        handle.remove()
    # one adapter module per checkpoint layer; the loop runs it once per cycle
    assert runs == {1: 1, 2: 1, 3: 2, 4: 2, 5: 1, 6: 1}


def _adapter_dir_rows(rank, world_size, port, config_dir, with_expert_lora):
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    model_config = _model_config(config_dir, with_lora=True, with_expert_lora=with_expert_lora)
    model = model_config.build()
    sd_adapter = model_config._owner.state_dict_adapter_cls(model_config, None)
    generator = torch.Generator().manual_seed(0)
    params = {
        name: torch.randn(param.shape, generator=generator)
        for name, param in model.named_parameters()
        if is_adapter_key(name)
    }
    # an adapter dir stores each parameter element once, under the HF name the engine loads it by
    mapping = probe_torchtitan_row_mapping(params, sd_adapter)
    prefix = "model.language_model.layers"
    # gate and up share one lora_A: the dense MLP of layer 1, and the shared expert and (when adapted) the routed
    # experts of each MoE layer
    moe_mlps = ["mlp.shared_experts", *(["mlp.experts"] if with_expert_lora else [])]
    assert sorted(mapping.shared_lora_a_groups) == sorted(
        [(f"{prefix}.0.mlp.gate_proj", f"{prefix}.0.mlp.up_proj")]
        + [
            (f"{prefix}.{layer}.{mlp}.gate_proj", f"{prefix}.{layer}.{mlp}.up_proj")
            for layer in range(1, 6)
            for mlp in moe_mlps
        ]
    )
    expected, _ = map_named_tensors_to_hf_keys(
        iter_hf_adapter_tensors(sd_adapter, params), map_peft_keys_to_hf_keys, get_hf_lora_targets(_HF_CONFIG)
    )
    flat = torch.cat([param.reshape(-1) for param in params.values()])
    stored = 0
    for piece in mapping.pieces:
        box = tuple(slice(o, o + n) for o, n in zip(piece.offsets, piece.local_elements.shape, strict=True))
        assert torch.equal(flat[piece.local_elements], expected[piece.key][box]), piece.key
        stored += piece.local_elements.numel()
    # nothing is stored twice and nothing is left out
    assert stored == flat.numel()
    dist.destroy_process_group()


@pytest.mark.parametrize("with_expert_lora", [False, True])
def test_every_adapter_element_is_stored_once_under_its_checkpoint_layers_hf_name(tmp_path, with_expert_lora):
    run_multiprocess(partial(_adapter_dir_rows, config_dir=tmp_path, with_expert_lora=with_expert_lora), world_size=1)


def test_interleaved_mrope_runs_forward_backward_and_matches_1d_on_text_positions(tmp_path):
    text_cfg = {
        **_TEXT_CONFIG,
        "position_embedding_type": "mrope-interleave",
        "rope_parameters": {"rope_theta": 10000, "rope_type": "default", "mrope_section": [8, 12, 12]},
    }
    (tmp_path / "config.json").write_text(json.dumps({**_HF_CONFIG, "text_config": text_cfg}))
    model_config = build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_loop", titan_model_flavor="tiny", seq_length=_SEQ_LEN)),
        parallelism=ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )
    torch.manual_seed(0)
    model = model_config.build()
    model.init_states()
    for gate in model.loop_damp_gates:
        torch.nn.init.normal_(gate.weight, std=0.5)
    model = model.to("cuda", torch.bfloat16)
    FullActivationRematConfig().apply(model)

    generator = torch.Generator().manual_seed(7)
    tokens = torch.randint(0, _VOCAB, (sum(_DOC_LENGTHS),), generator=generator).cuda()
    positions = torch.cat([torch.arange(n) for n in _DOC_LENGTHS]).cuda()
    metadata = model._get_attention_metadata(
        positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
    )

    # 3D (p, p, p) positions must match 1D positions bit-for-bit on logits.
    with torch.no_grad():
        logits_1d = model(tokens, positions, metadata)
        metadata_text_3d = model._get_attention_metadata(
            positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
        )
        logits_text_3d = model(tokens, positions, metadata_text_3d, mrope_positions=positions[:, None].expand(-1, 3))
    torch.testing.assert_close(logits_text_3d, logits_1d, atol=0, rtol=0)

    # Distinct 3D (T, H, W) positions with repeated T=0 image patches preserve 1D document cu_seqlens and train cleanly.
    mrope_3d = positions[:, None].repeat(1, 3)
    mrope_3d[:16, 0] = 0
    mrope_3d[:16, 1] = torch.arange(16, device="cuda") // 4
    mrope_3d[:16, 2] = torch.arange(16, device="cuda") % 4
    metadata_3d = model._get_attention_metadata(
        positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
    )
    model.zero_grad(set_to_none=True)
    logits_3d = model(tokens, positions, metadata_3d, mrope_positions=mrope_3d)
    assert not torch.equal(logits_3d, logits_1d), "3D mRoPE must change logits when T/H/W diverge"
    logits_3d.float().square().mean().backward()
    assert any(p.grad is not None and bool(p.grad.any()) for p in model.parameters())


def test_frozen_vision_tower_runs_multimodal_lora_forward_backward_and_offloads_to_cpu(tmp_path):
    from safetensors.torch import save_file

    from miles.backends.torchtitan_utils.models.glm_loop.vision import GlmLoopVisionConfig, GlmLoopVisionModel

    vision_cfg = dict(
        model_type="glm5_next_vision",
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=_TEXT_CONFIG["hidden_size"],
        projection_intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        rms_norm_eps=1e-5,
        attention_bias=True,
    )
    text_cfg = {
        **_TEXT_CONFIG,
        "position_embedding_type": "mrope-interleave",
        "rope_parameters": {"rope_theta": 10000, "rope_type": "default", "mrope_section": [8, 12, 12]},
    }
    (tmp_path / "config.json").write_text(
        json.dumps({**_HF_CONFIG, "text_config": text_cfg, "vision_config": vision_cfg})
    )
    model_config = build_model_config(
        Namespace(backend=Namespace(titan_model_name="glm_loop", titan_model_flavor="tiny", seq_length=_SEQ_LEN)),
        parallelism=ParallelismConfig(),
        hf_assets_path=str(tmp_path),
    )
    model_config = lora.convert_model_config(model_config, hf_targets=_LORA_TARGETS, rank=_LORA_RANK, alpha=8)

    torch.manual_seed(0)
    ref_tower = GlmLoopVisionModel(GlmLoopVisionConfig.from_hf_config(vision_cfg)).to(dtype=torch.bfloat16)
    save_file(
        {f"model.visual.{k}": v.detach().cpu() for k, v in ref_tower.state_dict().items()},
        tmp_path / "model.safetensors",
    )

    model = model_config.build()
    model.init_states()
    for gate in model.loop_damp_gates:
        torch.nn.init.normal_(gate.weight, std=0.5)
    model = model.to("cuda", torch.bfloat16)
    FullActivationRematConfig().apply(model)
    model.load_frozen_towers(str(tmp_path))

    generator = torch.Generator().manual_seed(11)
    tokens = torch.randint(0, _VOCAB, (sum(_DOC_LENGTHS),), generator=generator).cuda()
    positions = torch.cat([torch.arange(n) for n in _DOC_LENGTHS]).cuda()
    mrope_3d = positions[:, None].repeat(1, 3)
    mrope_3d[4:16, 0] = 0
    mrope_3d[4:16, 1] = torch.arange(12, device="cuda") // 4
    mrope_3d[4:16, 2] = torch.arange(12, device="cuda") % 4

    patch_dim = vision_cfg["in_channels"] * vision_cfg["temporal_patch_size"] * vision_cfg["patch_size"] ** 2
    image_grid_thw = torch.tensor([[1, 4, 6], [1, 6, 4]], device="cuda", dtype=torch.long)
    pixel_values = torch.randn(int(image_grid_thw.prod(-1).sum()), patch_dim, device="cuda", dtype=torch.float32)
    mm_inputs = {
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "mm_image_positions": torch.arange(4, 16, device="cuda", dtype=torch.long),
    }

    with torch.no_grad():
        meta_noimg = model._get_attention_metadata(
            positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
        )
        logits_noimg = model(tokens, positions, meta_noimg, mrope_positions=mrope_3d)

    model.zero_grad(set_to_none=True)
    meta_mm = model._get_attention_metadata(
        positions=positions, padding_mask=None, max_num_documents=None, max_context_length=_SEQ_LEN
    )
    logits_mm = model(tokens, positions, meta_mm, mrope_positions=mrope_3d, multimodal_train_inputs=mm_inputs)
    assert not torch.equal(logits_mm, logits_noimg), "vision embeddings must affect model logits"
    logits_mm.float().square().mean().backward()

    adapter_grads = [p.grad for name, p in model.named_parameters() if is_adapter_key(name) and p.grad is not None]
    assert adapter_grads and any(bool(g.any()) for g in adapter_grads)
    tower = model.__dict__["_vision_tower"]
    assert all(p.grad is None and not p.requires_grad for p in tower.parameters())
    assert next(tower.parameters()).device.type == "cuda"

    model.release_frozen_towers()
    assert all(p.device.type == "cpu" for p in tower.parameters())
