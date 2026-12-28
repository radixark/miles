import json
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
from scripts.tpu.run_pruned_torchtitan import PrunedArgs, _prepare
from scripts.tpu.torchtitan_launch import execute_train, serve_sglang

from miles.kernels.tpu.relative_attention import relative_attention


@pytest.mark.parametrize("window", [None, 2, 5])
@pytest.mark.parametrize("block_size", [1, 4, 128])
def test_relative_attention_matches_dense_packed_forward_and_backward(window, block_size):
    # A document crosses a tile, another starts in the middle of one, and the last tile is short.
    torch.manual_seed(308)
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 0])
    n = positions.numel()
    shapes = [(n, 4, 8), (n, 2, 8), (n, 2, 8), (n, 4, 2), (2, 3), (n, 4)]
    inputs = [torch.randn(shape, requires_grad=True) for shape in shapes]
    q, k, v, r, proj, sink = inputs
    got = relative_attention(*inputs, positions, window=window, block_size=block_size)
    k, v = (a.repeat_interleave(2, dim=1) for a in (k, v))
    scores = torch.einsum("thd,shd->ths", q, k) / 8**0.5
    steps = torch.arange(n)
    lag = steps[:, None] - steps
    bias = (r @ proj).gather(-1, lag.clamp(0, 2)[:, None].expand(-1, 4, -1))
    scores = scores + torch.where(lag[:, None] < 3, bias, 0)
    mask = (lag < 0) | (lag > positions[:, None])
    if window is not None:
        mask |= lag >= window
    scores = scores.masked_fill(mask[:, None], -torch.inf)
    probs = torch.cat((scores, sink[..., None]), -1).softmax(-1)
    expected = torch.einsum("ths,shd->thd", probs[..., :-1], v).flatten(1)
    torch.testing.assert_close(got, expected)
    grad = torch.randn_like(got)
    torch.testing.assert_close(torch.autograd.grad(got, inputs, grad), torch.autograd.grad(expected, inputs, grad))


@pytest.fixture
def policy(tmp_path):
    pytest.importorskip("torchtitan")
    config = pytest.importorskip("sglang.srt.configs.inkling2")
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import _model_package
    from miles.utils.hf_utils.config import load_hf_config

    hf = config.Inkling2MMConfig(
        text_config=dict(
            num_hidden_layers=3,
            local_layer_ids=[0, 2],
            n_layers_per_attn_res_block=2,
            vocab_size=122,
            padded_vocab_size=128,
            hidden_size=64,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            sliding_window_size=4,
            d_rel=8,
            rel_extent=6,
            log_scaling_n_floor=4,
        )
    )
    hf.save_pretrained(tmp_path)

    def build():
        return _model_package("inkling2").build_model_config(
            "small",
            parallelism=ParallelismConfig(),
            seq_len=16,
            attn_backend="flex",
            hf_config=load_hf_config(str(tmp_path)),
        )

    return build


def test_selection_bias_and_replay_gradients(policy, monkeypatch):
    from miles.backends.torchtitan_utils.routing_replay import install, router_top_k, routing_replay_manager

    model = policy().build()
    router = model.layers["1"].mlp.gate
    with torch.no_grad():
        router.weight.copy_(torch.eye(4, 64))
        router.bias.copy_(torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert not router.bias.requires_grad
    assert "bias" in dict(router.named_buffers())
    x = F.pad(torch.tensor([[2.0, -1.0, 1.0, 0.0]]), (0, 60)).requires_grad_()
    ids, weights = router(x)
    torch.testing.assert_close(ids, torch.tensor([[1, 0]]))
    scores = x[:, [1, 0]].sigmoid()
    torch.testing.assert_close(weights, scores / scores.sum() * 8)

    replay = routing_replay_manager
    monkeypatch.setattr(replay, "enabled", True)
    monkeypatch.setattr(replay, "replays", [])
    monkeypatch.setattr(replay, "current", None)
    assert install([model]) == 3
    assert router_top_k([model]) == 2
    assert [stream.stream_idx for stream in replay.replays] == [0, 1, 2]
    forced = torch.tensor([[3, 2]])
    monkeypatch.setattr(replay, "get_replay_indices", lambda rows, k: forced)
    ids, weights = router(x)
    # Miles reorders the replayed expert set by selection score.
    torch.testing.assert_close(ids, forced.flip(-1))
    logits = F.linear(x, router.weight)
    expected = F.logsigmoid(logits.gather(-1, ids)).softmax(-1) * 8
    torch.testing.assert_close(weights, expected)
    for_grads = (x, router.weight)
    torch.testing.assert_close(
        torch.autograd.grad(weights[0, 0], for_grads), torch.autograd.grad(expected[0, 0], for_grads)
    )

    # A stale policy can select experts whose current sigmoid scores both underflow in FP32.
    stale = F.pad(torch.tensor([[2.0, -1.0, -100.0, -101.0]]), (0, 60)).requires_grad_()
    ids, weights = router(stale)
    scores = stale.double().gather(-1, ids).sigmoid()
    expected = (scores / scores.sum(-1, keepdim=True) * 8).float()
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(torch.autograd.grad(weights[0, 0], stale), torch.autograd.grad(expected[0, 0], stale))


def test_full_policy_training_and_checkpoint(policy):
    torch.manual_seed(12)
    cfg = policy()
    model = cfg.build()
    with torch.no_grad():
        for key, param in model.named_parameters():
            if "norm" not in key and "scale" not in key:
                param.normal_(std=0.04)
    adapter = model.state_dict_adapter_cls(cfg, None)
    state = adapter.to_hf(model.state_dict())
    for leaf in ("w13_weight", "w2_weight"):
        name = "model.llm.layers.1.mlp.experts." + leaf
        assert adapter.to_hf(adapter.from_hf({name: state[name]}))[name] is state[name]
    assert state["model.llm.attn_res.attn_queries.0"].shape == (3, 64)
    assert state["model.llm.attn_res.attn_queries.1"].shape == (64,)
    assert state["model.llm.layers.0.mlp.gate.bias"].dtype == torch.float32
    assert state["model.llm.unembed.weight"].shape == (128, 64)
    copy = cfg.build()
    copy.load_state_dict(adapter.from_hf({**state, "model.visual.extra": torch.ones(2)}), strict=True)
    assert cfg.get_nparams_and_flops(copy, 16)[0] == sum(p.numel() for p in copy.parameters())
    tokens = torch.randint(122, (16,))
    positions = torch.cat([torch.arange(9), torch.arange(7)])
    model.bfloat16()
    copy.bfloat16()
    logits = model(tokens, positions)
    assert torch.all(logits[:, 122:] == torch.finfo(torch.float32).min)
    separate = torch.cat([copy(t, p) for t, p in zip(tokens.split([9, 7]), positions.split([9, 7]), strict=True)])
    torch.testing.assert_close(logits, separate)
    loss = F.cross_entropy(logits, tokens)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0, name


def test_cpu_offload_materializes_frozen_bias_on_compute_device(policy):
    model = policy().build()
    model.init_weights(buffer_device=torch.device("meta"))
    for layer in model.layers.values():
        assert layer.mlp.gate.bias.is_meta
        assert layer.mlp.gate.weight.device.type == "cpu"


def test_reject_looped_checkpoint(policy, tmp_path):
    path = tmp_path / "config.json"
    cfg = json.loads(path.read_text())
    cfg["text_config"]["loop_config"] = {"num_loops": 2}
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="loop"):
        policy()


def test_checkpoint_precision_manifest(policy, tmp_path):
    group = {"compute_dtype": "bfloat16", "tensors": ["model.llm.layers.1.mlp.experts.w13_weight"]}
    path = tmp_path / "hf_quant_config.json"
    for precision in ("bfloat16", "mxfp8", "nvfp4"):
        group["compute_dtype"] = precision
        path.write_text(json.dumps({"model": {"parameter_groups": [group]}}))
        if precision == "bfloat16":
            policy()
        else:
            with pytest.raises(ValueError, match="BF16"):
                policy()


@pytest.mark.parametrize("hosts", [{}, {"trainer_host": "10.0.0.1", "engine_host": "10.0.0.2"}])
def test_launch_bf16_with_routing_replay(hosts, monkeypatch):
    backend = MagicMock()
    monkeypatch.setattr(PrunedArgs, "create_backend", lambda self: backend)
    name = "Inkling2-8layer-64e-bf16"
    args = PrunedArgs(model_name=name, **hosts)
    _prepare(args)
    serve_sglang(args, args.model)
    execute_train(args, args.model, launcher_file=__file__)
    commands = [call.args[0] for call in backend.exec_command_cpu.call_args_list]
    engine = commands[-1]
    trainer = backend.execute_train.call_args.kwargs["train_args"]
    assert f"--model-path {args.model_dir}/{name} " in engine
    assert "--enable-return-routed-experts " in engine
    assert "--swa-full-tokens-ratio 1.0 " in engine
    for flag, value in (
        ("--max-running-requests", "4"),
        ("--torch-compile-max-bs", "4"),
        ("--context-length", "2048"),
    ):
        assert engine.split().count(flag) == 1
        assert f"{flag} {value} " in engine
    assert "--language-model-only" not in engine
    assert f"--ep-size {args.engine_devices} " in engine
    assert "--use-rollout-routing-replay " in trainer
    assert f"--hf-checkpoint {args.model_dir}/{name} " in trainer
    assert "--titan-model-name inkling2 " in trainer
    assert "--update-weight-transfer-mode ici " in trainer
    assert "--expert-model-parallel-size" not in trainer
    with pytest.raises(ValueError, match="BF16"):
        PrunedArgs(model_name=name, train_fp8=True, rollout_fp8=True)


def test_interleaved_expert_projection_and_gradient():
    from miles.kernels.tpu.moe import grouped_experts
    from miles_plugins.models.inkling2.ops import situ

    torch.manual_seed(11)
    ids = torch.tensor([[2, 0], [1, 2], [1, 0], [0, 1]])
    x, bank, down = [
        torch.randn(shape, dtype=torch.bfloat16, requires_grad=True) for shape in [(4, 64), (4, 128, 64), (4, 64, 64)]
    ]
    weights = torch.rand(4, 2, requires_grad=True)

    def activate(gate, up):
        return situ(gate.float(), up.float(), 4, 25).to(gate.dtype)

    output = grouped_experts(x, ids, weights, bank, down, activation=activate, interleaved=True)
    # Materialize all experts independently, including an empty fourth expert.
    gate = torch.einsum("td,efd->tef", x, bank[:, 0::2]).float()
    up = torch.einsum("td,efd->tef", x, bank[:, 1::2]).float()
    hidden = (4 * (gate / 4).tanh() * gate.sigmoid() * (25 * (up / 25).tanh())).to(x.dtype)
    values = torch.einsum("tef,edf->ted", hidden, down)
    rows = values[torch.arange(4)[:, None], ids]
    reference = (rows.float() * weights[..., None]).sum(1).to(x.dtype)
    torch.testing.assert_close(output, reference)
    grad = torch.randn_like(output)
    inputs = x, bank, down, weights
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, grad), torch.autograd.grad(reference, inputs, grad), atol=0.5, rtol=0.02
    )


def test_build_bf16_text_slice(tmp_path, monkeypatch):
    pytest.importorskip("torchtitan")
    pytest.importorskip("sglang.srt.configs.inkling2")
    from safetensors.torch import load_file, save_file
    from scripts.tpu.prepare_inkling2_bf16 import TOKENIZER_FILES, prepare, slice_config
    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.models import inkling2

    text = dict(
        num_hidden_layers=9,
        local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8],
        n_routed_experts=66,
        hidden_size=16,
        intermediate_size=16,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        d_rel=2,
        rel_extent=8,
        sliding_window_size=8,
    )
    config = {"model_type": "inkling2", "text_config": text, "vision_config": {}, "eos_token_id": 2}
    (tmp_path / "config.json").write_text(json.dumps(config))
    for filename in TOKENIZER_FILES:
        (tmp_path / filename).write_text("copied")
    cfg = slice_config(tmp_path)
    assert cfg.vision_config is None
    assert cfg.text_config.local_layer_ids == [0, 1, 2, 3, 4, 6, 7]
    spec = inkling2.build_model_config(
        "small", hf_config=cfg, parallelism=ParallelismConfig(), seq_len=32, attn_backend="flex"
    )
    state = inkling2.Inkling2Weights(spec, None).to_hf(spec.build().state_dict())
    key = "model.llm.layers.0.mlp.experts.w13_weight"
    state[key] = torch.full((66, 32, 8), 0xA2, dtype=torch.uint8)
    state[key + "_scale"] = torch.ones(66, 32, 1).to(torch.float8_e4m3fn)
    state[key + "_amax"] = torch.arange(1, 67, dtype=torch.float32)
    state[key + "_outer_scale_denominator"] = torch.tensor([2.0])
    state["model.llm.layers.0.mlp.gate.bias"] = torch.arange(66.0)
    shard = "source.safetensors"
    save_file(state, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(state, shard)}))
    dest = tmp_path / "slice"
    # Preparing from inside the source must not apply its quantization manifest to the BF16 target.
    group = {"compute_dtype": "nvfp4", "tensors": [key]}
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"model": {"parameter_groups": [group]}}))
    monkeypatch.chdir(tmp_path)
    prepare(tmp_path, dest)
    assert json.loads((dest / "config.json").read_text())["vision_config"] is None
    index = json.loads((dest / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any(k.endswith("_amax") for k in index)
    decoded = load_file(dest / index[key])[key]
    assert decoded.shape == (64, 32, 16) and decoded.dtype == torch.bfloat16
    torch.testing.assert_close(decoded[-1, 0, :2].float(), torch.tensor([32.0, -32.0]))
    bias = "model.llm.layers.0.mlp.gate.bias"
    torch.testing.assert_close(load_file(dest / index[bias])[bias], torch.arange(64.0))
    assert (dest / "chat_template.jinja").read_text() == "copied"
