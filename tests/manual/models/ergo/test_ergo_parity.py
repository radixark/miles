"""Ergo plugin vs the independent naive reference forward that ships with sglang's Ergo support.

Not in CI: the reference is not part of the miles image. Point ERGO_NAIVE_REFERENCE at sglang's
python/sglang/test/ergo_naive_reference.py. The op and weight-mapping tests run on CPU; the model test
needs one GPU with Megatron, Transformer Engine and mbridge (the miles image):

    ERGO_NAIVE_REFERENCE=<sglang>/python/sglang/test/ergo_naive_reference.py PYTHONPATH=/root/Megatron-LM:. \
        pytest -s tests/manual/models/ergo/test_ergo_parity.py

The model test loads a reference-format checkpoint of a shrunk 4-layer Ergo (dense layer 0, MoE layers 1-3,
layer 3 global) through the HF loader, feeds each Megatron module's own input to the reference module and
compares the outputs: attention, FFN, the norms and residual blends, and the head (expected: cosine >= 0.999
everywhere, bf16 kernels against an fp32-attention reference). It also prints the independently chained
forwards, backpropagates, and converts the loaded model back to checkpoint tensors (expected: bitwise equal).
"""

import importlib.util
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from miles_plugins.models.ergo import weight_mapping
from miles_plugins.models.ergo.ops import ErgoCastRMSNorm, ErgoExpertOutputNorm, ErgoResidualBlend, ErgoRMSNorm

TOY_CONFIG = {
    "model_type": "ergo",
    "hidden_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-12,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 8,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
    "intermediate_size": 256,
    "moe_intermediate_size": 256,
    "shared_intermediate_size": 512,
    "first_dense_intermediate_size": 1024,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_dense_blocks": 1,
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_routed_scaling_factor": 2.8284271247461903,
}
SHAPES = weight_mapping.ErgoShapes(
    num_attention_heads=TOY_CONFIG["num_attention_heads"],
    num_query_groups=TOY_CONFIG["num_key_value_heads"],
    head_dim=TOY_CONFIG["head_dim"],
    hidden_size=TOY_CONFIG["hidden_size"],
)
_REFERENCE_PATH = os.environ.get("ERGO_NAIVE_REFERENCE")
_HAS_GPU_STACK = torch.cuda.is_available() and importlib.util.find_spec("transformer_engine") is not None

requires_reference = pytest.mark.skipif(_REFERENCE_PATH is None, reason="ERGO_NAIVE_REFERENCE is not set")


@pytest.fixture(scope="module")
def naive():
    spec = importlib.util.spec_from_file_location("ergo_naive_reference", _REFERENCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_checkpoint(config: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights under the export's names, shapes and dtypes: fp32 embedding, norms, router bias and
    scales, bf16 matmuls and router."""
    generator = torch.Generator().manual_seed(seed)
    hidden, head_dim = config["hidden_size"], config["head_dim"]
    num_heads, num_kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    num_experts, inter = config["num_experts"], config["moe_intermediate_size"]

    def matmul(*shape, fan_in):
        return (torch.randn(*shape, generator=generator) / fan_in**0.5).bfloat16()

    def norm(*shape):
        return 1.0 + 0.1 * torch.randn(*shape, generator=generator)

    state = {
        "tok_embeddings.weight": torch.randn(config["vocab_size"], hidden, generator=generator),
        "norm.weight": norm(hidden),
        "output.weight": matmul(config["vocab_size"], hidden, fan_in=hidden),
    }
    for layer in range(config["num_hidden_layers"]):
        prefix = f"layers.{layer}."
        state |= {
            prefix + "attention_norm.weight": norm(hidden),
            prefix + "post_attention_norm.weight": norm(hidden),
            prefix + "ffn_norm.weight": norm(hidden),
            prefix + "post_ffn_norm.weight": norm(hidden),
            # both sides of the blend's s = 1 switch
            prefix + "post_attention_residual.scale": torch.empty(hidden).uniform_(-3, 3, generator=generator),
            prefix + "post_ffn_residual.scale": torch.empty(hidden).uniform_(-3, 3, generator=generator),
            prefix + "attention.wqkv.weight": matmul((num_heads + 2 * num_kv_heads) * head_dim, hidden, fan_in=hidden),
            prefix + "attention.wo.weight": matmul(hidden, num_heads * head_dim, fan_in=num_heads * head_dim),
            prefix + "attention.q_norm.weight": norm(head_dim),
            prefix + "attention.k_norm.weight": norm(head_dim),
        }
        if layer < config["num_dense_blocks"]:
            dense = config["first_dense_intermediate_size"]
            state[prefix + "feed_forward.up.weight"] = matmul(dense, hidden, fan_in=hidden)
            state[prefix + "feed_forward.down.weight"] = matmul(hidden, dense, fan_in=dense)
            continue
        shared = config["shared_intermediate_size"]
        state |= {
            prefix + "feed_forward.gate_kernel": matmul(hidden, num_experts, fan_in=hidden),
            prefix + "feed_forward.router_bias": 0.01 * torch.randn(num_experts, generator=generator),
            prefix + "feed_forward.up_proj": matmul(num_experts, hidden, inter, fan_in=hidden),
            prefix + "feed_forward.down_proj": matmul(num_experts, inter, hidden, fan_in=inter),
            prefix + "feed_forward.expert_output_norm.scale": norm(num_experts, hidden),
            prefix + "feed_forward.shared_up_proj": matmul(hidden, shared, fan_in=hidden),
            prefix + "feed_forward.shared_down_proj": matmul(shared, hidden, fan_in=shared),
            prefix + "feed_forward.shared_expert_output_norm.scale": norm(hidden),
        }
    return state


def _megatron_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    """Every Megatron parameter (and the expert-bias buffer) of the model, with its full shape."""
    hidden, head_dim = config["hidden_size"], config["head_dim"]
    num_heads, num_kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    num_experts, inter, shared = (
        config["num_experts"],
        config["moe_intermediate_size"],
        config["shared_intermediate_size"],
    )
    shapes = {
        "embedding.word_embeddings.weight": (config["vocab_size"], hidden),
        "decoder.final_layernorm.weight": (hidden,),
        "output_layer.weight": (config["vocab_size"], hidden),
    }
    for layer in range(config["num_hidden_layers"]):
        prefix = f"decoder.layers.{layer}."
        for name in (
            "input_layernorm.weight",
            "post_self_attn_layernorm.weight",
            "pre_mlp_layernorm.weight",
            "post_mlp_layernorm.weight",
            "post_attention_residual.scale",
            "post_ffn_residual.scale",
        ):
            shapes[prefix + name] = (hidden,)
        shapes |= {
            prefix + "self_attention.linear_qkv.weight": ((num_heads + 2 * num_kv_heads) * head_dim, hidden),
            prefix + "self_attention.linear_proj.weight": (hidden, num_heads * head_dim),
            prefix + "self_attention.q_layernorm.weight": (head_dim,),
            prefix + "self_attention.k_layernorm.weight": (head_dim,),
        }
        if layer < config["num_dense_blocks"]:
            dense = config["first_dense_intermediate_size"]
            shapes[prefix + "mlp.linear_fc1.weight"] = (dense, hidden)
            shapes[prefix + "mlp.linear_fc2.weight"] = (hidden, dense)
            continue
        shapes |= {
            prefix + "mlp.router.weight": (num_experts, hidden),
            prefix + "mlp.router.expert_bias": (num_experts,),
            prefix + "mlp.expert_output_norm.weight": (num_experts * hidden,),
            prefix + "mlp.shared_experts.linear_fc1.weight": (shared, hidden),
            prefix + "mlp.shared_experts.linear_fc2.weight": (hidden, shared),
            prefix + "mlp.shared_expert_output_norm.weight": (hidden,),
        }
        for expert in range(num_experts):
            shapes[prefix + f"mlp.experts.linear_fc1.weight{expert}"] = (inter, hidden)
            shapes[prefix + f"mlp.experts.linear_fc2.weight{expert}"] = (hidden, inter)
    return shapes


def _checkpoint_tensor(state: dict, megatron_name: str) -> torch.Tensor:
    stack, slab = weight_mapping.split_slab_name(weight_mapping.hf_name(megatron_name))
    return state[stack] if slab is None else state[stack][slab]


def test_weight_mapping_covers_and_inverts_the_checkpoint():
    state = _make_checkpoint(TOY_CONFIG)
    megatron_shapes = _megatron_shapes(TOY_CONFIG)

    reached = {weight_mapping.split_slab_name(weight_mapping.hf_name(name))[0] for name in megatron_shapes}
    assert reached == set(state)
    for name, shape in megatron_shapes.items():
        checkpoint_tensor = _checkpoint_tensor(state, name)
        megatron_tensor = weight_mapping.to_megatron(name, checkpoint_tensor, SHAPES)
        assert tuple(megatron_tensor.shape) == shape, name
        assert torch.equal(weight_mapping.to_hf(name, megatron_tensor, SHAPES), checkpoint_tensor), name

    # Megatron's linear_qkv holds, per KV group, that group's query heads and then its key and value head
    wqkv = state["layers.0.attention.wqkv.weight"]
    qkv = weight_mapping.to_megatron("decoder.layers.0.self_attention.linear_qkv.weight", wqkv, SHAPES)
    head_dim, group_size = SHAPES.head_dim, SHAPES.num_attention_heads // SHAPES.num_query_groups
    q_rows, kv_rows = SHAPES.num_attention_heads * head_dim, SHAPES.num_query_groups * head_dim
    for group, rows in enumerate(qkv.view(SHAPES.num_query_groups, -1, SHAPES.hidden_size)):
        q = wqkv[group * group_size * head_dim : (group + 1) * group_size * head_dim]
        k = wqkv[q_rows + group * head_dim : q_rows + (group + 1) * head_dim]
        v = wqkv[q_rows + kv_rows + group * head_dim : q_rows + kv_rows + (group + 1) * head_dim]
        assert torch.equal(rows, torch.cat([q, k, v]))


@requires_reference
def test_norms_and_blend_match_reference(naive):
    torch.manual_seed(0)
    eps = TOY_CONFIG["rms_norm_eps"]
    config = SimpleNamespace(hidden_size=64, sequence_parallel=False, params_dtype=torch.bfloat16)

    norm = ErgoRMSNorm(config, 64, eps)
    norm.weight.data.normal_(1.0, 0.1)
    residual = 4 * torch.randn(7, 64)
    assert torch.equal(norm(residual), naive._rms_norm(residual, norm.weight.data, eps))

    head_norm = ErgoCastRMSNorm(config, 64, eps)
    head_norm.weight.data.normal_(1.0, 0.1)
    heads = torch.randn(7, 3, 64).bfloat16()
    assert torch.equal(head_norm(heads), F.rms_norm(heads, (64,), head_norm.weight.data, eps))

    blend = ErgoResidualBlend(config)
    blend.scale.data = torch.linspace(-8, 8, 64)
    branch = torch.randn(7, 64)
    output = blend(branch, residual)
    assert torch.equal(output, naive._gated_residual(branch, residual, blend.scale.data))
    output.square().sum().backward()
    assert torch.isfinite(blend.scale.grad).all()


@requires_reference
def test_expert_output_norm_matches_reference(naive):
    torch.manual_seed(0)
    num_experts, hidden, eps = 8, 64, TOY_CONFIG["rms_norm_eps"]
    config = SimpleNamespace(
        num_moe_experts=num_experts, hidden_size=hidden, layernorm_epsilon=eps, sequence_parallel=False
    )
    expert_norm = ErgoExpertOutputNorm(config)
    expert_norm.weight.data.normal_(1.0, 0.1)
    scales = expert_norm.weight.data.view(num_experts, hidden)
    tokens_per_expert, local_experts = [3, 0, 5, 2], [4, 5, 6, 7]
    expert_output = torch.randn(sum(tokens_per_expert), hidden).bfloat16()

    expected = torch.cat(
        [
            F.rms_norm(rows, (hidden,), scales[expert], eps).float()
            for rows, expert in zip(expert_output.split(tokens_per_expert), local_experts, strict=True)
        ]
    )
    send_order = torch.tensor([3, 0, 1, 8, 4, 2, 9, 5, 6, 7])
    actual = expert_norm(expert_output, tokens_per_expert, local_experts, send_order)
    assert torch.equal(actual, expected[send_order])


def _reference_activations(naive, config, state: dict, input_ids: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    """naive_forward_logits' layer loop, keeping each sublayer's output."""
    eps, dtype = config.rms_norm_eps, config.compute_dtype
    freqs_cis = naive._precompute_freqs_cis(config.head_dim, config.max_position_embeddings, config.rope_theta)
    hidden = F.embedding(input_ids, state["tok_embeddings.weight"]).float()
    activations = []
    for layer in range(config.num_layers):

        def p(name, layer=layer):
            return state[f"layers.{layer}.{name}"]

        attention = naive._attention(
            naive._rms_norm(hidden, p("attention_norm.weight"), eps).to(dtype),
            config=config,
            layer=layer,
            wqkv=p("attention.wqkv.weight"),
            wo=p("attention.wo.weight"),
            q_norm=p("attention.q_norm.weight"),
            k_norm=p("attention.k_norm.weight"),
            freqs_cis=freqs_cis.to(hidden.device),
        )
        branch = naive._rms_norm(attention.float(), p("post_attention_norm.weight"), eps)
        hidden = naive._gated_residual(branch, hidden, p("post_attention_residual.scale"))
        ffn = naive._feed_forward(
            naive._rms_norm(hidden, p("ffn_norm.weight"), eps).to(dtype), config=config, layer=layer, p=p
        )
        branch = naive._rms_norm(ffn.float(), p("post_ffn_norm.weight"), eps)
        hidden = naive._gated_residual(branch, hidden, p("post_ffn_residual.scale"))
        activations.append({"attention": attention, "mlp": ffn, "layer": hidden})
    return activations


def _compare(name: str, actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.float().flatten(), expected.float().flatten()
    cosine = F.cosine_similarity(actual, expected, dim=0).item()
    relative = ((actual - expected).norm() / expected.norm()).item()
    print(f"{name:28s} cos={cosine:.6f} rel={relative:.3e} max_abs={(actual - expected).abs().max().item():.3e}")
    return cosine


def _compare_teacher_forced(naive, config, state: dict, inputs: dict, outputs: dict, logits) -> list[float]:
    """Each module of the reference fed the Megatron module's own input.

    A chained comparison is not a test of the modules: an upstream bf16 difference (flash attention against
    fp32 SDPA, ~5e-3 relative) flips a token's top-k where two experts' biased scores sit closer than that,
    and the flipped token then differs by O(1) in every later layer.
    """
    eps, dtype = config.rms_norm_eps, config.compute_dtype
    freqs_cis = naive._precompute_freqs_cis(config.head_dim, config.max_position_embeddings, config.rope_theta)
    cosines = []
    for layer in range(config.num_layers):

        def p(name, layer=layer):
            return state[f"layers.{layer}.{name}"]

        hidden = inputs[(layer, "layer")]
        attention_input = naive._rms_norm(hidden, p("attention_norm.weight"), eps).to(dtype)
        attention = naive._attention(
            inputs[(layer, "attention")],
            config=config,
            layer=layer,
            wqkv=p("attention.wqkv.weight"),
            wo=p("attention.wo.weight"),
            q_norm=p("attention.q_norm.weight"),
            k_norm=p("attention.k_norm.weight"),
            freqs_cis=freqs_cis.to(hidden.device),
        )
        branch = naive._rms_norm(outputs[(layer, "attention")].float(), p("post_attention_norm.weight"), eps)
        hidden = naive._gated_residual(branch, hidden, p("post_attention_residual.scale"))
        mlp_input = naive._rms_norm(hidden, p("ffn_norm.weight"), eps).to(dtype)
        mlp = naive._feed_forward(inputs[(layer, "mlp")], config=config, layer=layer, p=p)
        branch = naive._rms_norm(outputs[(layer, "mlp")].float(), p("post_ffn_norm.weight"), eps)
        hidden = naive._gated_residual(branch, hidden, p("post_ffn_residual.scale"))
        for key, actual, expected in (
            ("attention input", inputs[(layer, "attention")], attention_input),
            ("attention", outputs[(layer, "attention")], attention),
            ("mlp input", inputs[(layer, "mlp")], mlp_input),
            ("mlp", outputs[(layer, "mlp")], mlp),
            ("layer", outputs[(layer, "layer")], hidden),
        ):
            cosines.append(_compare(f"layer {layer} {key}", actual, expected))
    final = naive._rms_norm(outputs[(config.num_layers - 1, "layer")], state["norm.weight"], eps)
    head = F.linear(final.to(dtype).float(), state["output.weight"].float())
    cosines.append(_compare("logits", logits, head))
    return cosines


def _report_chained(naive, config, state: dict, input_ids: torch.Tensor, outputs: dict, logits) -> None:
    """The two forwards run independently, with the tokens whose top-k differs from the reference's."""
    print("chained (informational):")
    for layer_idx, activations in enumerate(_reference_activations(naive, config, state, input_ids.cuda())):
        for key in ("attention", "mlp", "layer"):
            _compare(f"  layer {layer_idx} {key}", outputs[(layer_idx, key)], activations[key])
    reference_logits = naive.naive_forward_logits(config, state, input_ids.tolist())
    _compare("  logits", logits, reference_logits)
    top1 = (logits.argmax(-1) == reference_logits.argmax(-1)).float().mean().item()
    print(f"  top-1 agreement {top1:.3f}")


def _toy_megatron_config():
    from megatron.core.activations import squared_relu
    from megatron.core.transformer.transformer_config import TransformerConfig

    # scripts/models/ergo.py's flags at the toy's widths
    return TransformerConfig(
        num_layers=TOY_CONFIG["num_hidden_layers"],
        hidden_size=TOY_CONFIG["hidden_size"],
        ffn_hidden_size=TOY_CONFIG["first_dense_intermediate_size"],
        activation_func=squared_relu,
        gated_linear_unit=False,
        add_bias_linear=False,
        num_attention_heads=TOY_CONFIG["num_attention_heads"],
        num_query_groups=TOY_CONFIG["num_key_value_heads"],
        kv_channels=TOY_CONFIG["head_dim"],
        normalization="RMSNorm",
        layernorm_epsilon=TOY_CONFIG["rms_norm_eps"],
        qk_layernorm=True,
        fp32_residual_connection=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=True,
        rotary_interleaved=True,
        apply_rope_fusion=True,
        no_rope_freq=TOY_CONFIG["global_attention_every_n_layers"],
        window_size=(TOY_CONFIG["local_attention_window"] - 1, 0),
        window_attn_skip_freq=TOY_CONFIG["global_attention_every_n_layers"],
        num_moe_experts=TOY_CONFIG["num_experts"],
        moe_layer_freq=[0, 1, 1, 1],
        moe_ffn_hidden_size=TOY_CONFIG["moe_intermediate_size"],
        moe_shared_expert_intermediate_size=TOY_CONFIG["shared_intermediate_size"],
        moe_router_topk=TOY_CONFIG["num_experts_per_tok"],
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_topk_scaling_factor=TOY_CONFIG["moe_routed_scaling_factor"],
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_bias_update_rate=0.0,
        moe_router_dtype="fp32",
        moe_router_use_torch_mm=True,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=True,
        moe_combine_in_fp32=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
    )


@pytest.fixture(scope="module")
def megatron_model():
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.module import Float16Module

    from miles.backends.megatron_utils.fp32_param_utils import enforce_marked_param_dtypes
    from miles_plugins.models.ergo.model import build_ergo_model

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29571")
    torch.cuda.set_device(0)
    torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(0)

    config = _toy_megatron_config()
    model = build_ergo_model(
        config,
        vocab_size=TOY_CONFIG["vocab_size"],
        max_sequence_length=TOY_CONFIG["max_position_embeddings"],
        rotary_base=TOY_CONFIG["rope_theta"],
    ).cuda()
    # as miles builds it: Float16Module casts everything to bf16, the marked norms go back to fp32
    model = Float16Module(config, model)
    enforce_marked_param_dtypes([model])
    yield model
    parallel_state.destroy_model_parallel()
    torch.distributed.destroy_process_group()


def _write_export(state: dict, directory) -> None:
    """The export's layout: one tensor per shard, expert stacks in slabs `<stack>[first:end]`, indexed by
    ergo_export_manifest.json."""
    pieces = []
    for name, tensor in state.items():
        if name.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            pieces += [
                (f"{name}[{first}:{first + 4}]", tensor[first : first + 4]) for first in range(0, len(tensor), 4)
            ]
        else:
            pieces.append((name, tensor))
    shards = []
    for index, (name, tensor) in enumerate(pieces):
        shard = f"shard-{index:05d}.safetensors"
        save_file({name: tensor.contiguous()}, os.path.join(directory, shard))
        shards.append({"tensor": name, "shard": shard})
    with open(os.path.join(directory, "ergo_export_manifest.json"), "w") as f:
        json.dump({"format": "test", "format_version": 1, "shards": shards}, f)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(TOY_CONFIG, f)


@requires_reference
@pytest.mark.skipif(not _HAS_GPU_STACK, reason="needs a GPU with Transformer Engine")
def test_megatron_model_matches_reference(naive, megatron_model, tmp_path):
    from transformers import PretrainedConfig

    from miles_plugins.mbridge.ergo import ErgoBridge

    state = _make_checkpoint(TOY_CONFIG)
    _write_export(state, tmp_path)
    bridge = ErgoBridge(PretrainedConfig(**{key: value for key, value in TOY_CONFIG.items() if key != "model_type"}))
    bridge.vocab_size = bridge.padded_vocab_size = TOY_CONFIG["vocab_size"]
    bridge.load_weights([megatron_model], str(tmp_path), memory_efficient=True)

    # loaded and converted back by the weight-sync mapping, every checkpoint tensor comes out unchanged
    megatron_tensors = dict(megatron_model.named_parameters()) | {
        name: buffer for name, buffer in megatron_model.named_buffers() if name.endswith("expert_bias")
    }
    megatron_tensors = {name.removeprefix("module."): tensor for name, tensor in megatron_tensors.items()}
    assert set(megatron_tensors) == set(_megatron_shapes(TOY_CONFIG))
    for name, tensor in megatron_tensors.items():
        expected = _checkpoint_tensor(state, name)
        assert torch.equal(
            weight_mapping.to_hf(name, tensor.detach().cpu(), SHAPES).to(expected.dtype), expected
        ), name

    seq_len = 40  # five local windows
    input_ids = torch.randint(0, TOY_CONFIG["vocab_size"], (seq_len,), generator=torch.Generator().manual_seed(1))
    inputs, outputs, hooks = {}, {}, []
    for layer_idx, layer in enumerate(megatron_model.module.decoder.layers):
        for key, module in (("attention", layer.self_attention), ("mlp", layer.mlp), ("layer", layer)):

            def capture_input(module, args, kwargs, key=key, layer_idx=layer_idx):
                inputs[(layer_idx, key)] = (args[0] if args else kwargs["hidden_states"]).detach().squeeze(1)

            def capture_output(module, args, output, key=key, layer_idx=layer_idx):
                outputs[(layer_idx, key)] = output[0].detach().squeeze(1)

            hooks.append(module.register_forward_pre_hook(capture_input, with_kwargs=True))
            hooks.append(module.register_forward_hook(capture_output))
    logits = megatron_model(
        input_ids.cuda()[None], torch.arange(seq_len, device="cuda")[None], attention_mask=None
    ).squeeze(0)
    for hook in hooks:
        hook.remove()

    reference_config = naive.NaiveErgoConfig(TOY_CONFIG)
    reference_state = {name: tensor.cuda() for name, tensor in state.items()}
    cosines = _compare_teacher_forced(naive, reference_config, reference_state, inputs, outputs, logits)
    _report_chained(naive, reference_config, reference_state, input_ids, outputs, logits)
    assert min(cosines) >= 0.999

    logits.float().square().mean().backward()
    for name, param in megatron_model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for name in (
        "post_attention_residual.scale",
        "mlp.expert_output_norm.weight",
        "mlp.shared_expert_output_norm.weight",
    ):
        assert megatron_model.module.decoder.layers[1].get_parameter(name).grad.abs().sum() > 0, name
