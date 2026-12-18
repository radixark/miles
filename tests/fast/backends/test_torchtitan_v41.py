import pytest
import torch

from miles.kernels.tpu.sparse_attention import latent_attention

pytest.importorskip("torchtitan")

from miles.backends.torchtitan_utils.config import _model_package  # noqa: E402


def test_v41_compressed_kv_uses_one_fp8_scale_per_record():
    compress = _model_package("deepseek_v41_flash")._compressed_kv
    x = torch.linspace(-1, 1, 512, dtype=torch.bfloat16).repeat(3, 1)
    x[0, -1] = 96
    x[1].zero_()
    x[2].mul_(1e-6)
    x.requires_grad_()
    result = compress(x)
    expected = []
    for row in x.detach().float():
        scale = max(row.abs().max().item(), 1e-4) / torch.finfo(torch.float8_e4m3fn).max
        expected.append((row / scale).to(torch.float8_e4m3fn).float() * scale)
    torch.testing.assert_close(result, torch.stack(expected).to(x.dtype), rtol=0, atol=0)
    grad = torch.randn_like(result)
    torch.testing.assert_close(torch.autograd.grad(result, x, grad)[0], grad)


@pytest.mark.parametrize("ratio", [0, 2, 1])
def test_v41_tiles_match_packed_reference_and_sink_gradients(ratio):
    tiled = _model_package("deepseek_v41_flash")._tiled_attention
    generator = torch.Generator().manual_seed(173)
    # An odd document boundary changes pair parity. A full document crosses two tiles, leaving a one-row tail.
    positions = torch.cat([torch.arange(n) for n in (17, 512, 240)])
    t = torch.arange(len(positions))
    start = t - positions
    distance = t[:, None] - t
    causal = (start[:, None] == start) & (distance >= 0)
    mask = causal & (distance < 128)
    q, kv, sink = [
        torch.randn(*shape, generator=generator, requires_grad=True) for shape in [(len(t), 2, 16), (len(t), 16), (2,)]
    ]
    inputs = (q, kv, sink)
    compressed = None
    keys = kv
    if ratio:
        compressed = torch.randn(kv.shape, generator=generator, requires_grad=True)
        inputs += (compressed,)
        complete = (positions + 1) % ratio == 0
        mask = torch.cat((mask, causal & complete), dim=1)
        keys = torch.cat((kv, compressed))
    expected = latent_attention(q, keys, mask, 0.25, sink)
    result = tiled(q, kv, positions, 0.25, sink, compressed=compressed, pairs_only=ratio == 2)
    torch.testing.assert_close(result, expected)
    dy = torch.randn(q.shape, generator=generator)
    torch.testing.assert_close(torch.autograd.grad(result, inputs, dy), torch.autograd.grad(expected, inputs, dy))


def test_v41_long_pack_bounds_each_score_tile(monkeypatch):
    v41 = _model_package("deepseek_v41_flash")
    sizes = []

    def record(q, kv, visible, scale, sink):
        assert visible.shape == (q.size(0), kv.size(0))
        sizes.append(visible.shape)
        return q

    monkeypatch.setattr(v41, "latent_attention", record)
    positions = torch.arange(512).repeat(16)
    q = torch.empty(len(positions), 1, 8)
    kv = q[:, 0]
    v41._tiled_attention(q, kv, positions, 1.0, None, compressed=kv)
    assert sum(rows for rows, _ in sizes) == len(positions)
    assert all(rows <= 256 and cols <= rows + 127 + rows + 511 for rows, cols in sizes)


def test_only_split_padding_into_bounded_documents():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    model = SimpleNamespace(preprocess_inputs=lambda inputs, **kwargs: inputs)
    trainer = SimpleNamespace(
        parallelism=SimpleNamespace(pp_enabled=False, activate_spmd=nullcontext),
        config=SimpleNamespace(
            true_on_policy=False, parallelism=None, training=SimpleNamespace(max_context_length=1024)
        ),
        model_parts=[model],
        padded_length=lambda size: 1024,
        device="cpu",
    )
    batch = {"tokens": torch.arange(3), "position_ids": torch.tensor([0, 1, 0])}
    for limit in (None, _model_package("deepseek_v41_flash").V41Policy.padding_document_size):
        if limit is not None:
            model.padding_document_size = limit
        (result,) = TitanTrainer._microbatch_inputs(trainer, [batch])
        assert torch.equal(result["positions"][:3], batch["position_ids"])
        assert torch.equal(result["positions"][3:], torch.arange(1021) % (limit or 1024))


def test_v41_mix_preserves_a_suppressed_column_and_finite_gradients():
    from types import SimpleNamespace

    mix = _model_package("deepseek_v41_flash").mix_branches
    bias = torch.zeros(24)
    bias[11::4] = -100
    module = SimpleNamespace(
        hc_fn=torch.zeros(24, 4),
        hc_scale=torch.ones(3),
        hc_base=bias.requires_grad_(),
        norm_eps=1e-20,
        sinkhorn=SimpleNamespace(eps=1e-6, sinkhorn_iters=20),
    )
    pre, post, matrix = mix(module, torch.ones(1, 4, 1))
    torch.testing.assert_close(pre, torch.full_like(pre, 0.500001))
    torch.testing.assert_close(post, torch.ones_like(post))
    torch.testing.assert_close(matrix, torch.full_like(matrix, 0.25))
    assert torch.isfinite(torch.autograd.grad(matrix[0, 3, 3], bias)[0]).all()


@pytest.fixture
def v41_policy():
    from types import SimpleNamespace

    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import _prepare_blocks_for_compile

    v41 = _model_package("deepseek_v41_flash")
    text = SimpleNamespace(compress_ratios=[0, 2, 1, 1], index_topk=512, swiglu_limit=10.0)
    cfg = v41.build_model_config(
        "DeepSeek-V4.1-4layer",
        parallelism=ParallelismConfig(expert_parallel_degree=8),
        seq_len=1024,
        hf_config=SimpleNamespace(get_text_config=lambda: text, _name_or_path="unused"),
    )
    _prepare_blocks_for_compile(cfg)
    with torch.device("meta"):
        return cfg.build()


def test_v41_reserves_graphs_for_reference_scoring_actor_scoring_and_training(v41_policy, monkeypatch):
    from types import SimpleNamespace

    from miles import platforms
    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    trainer = SimpleNamespace(
        config=SimpleNamespace(true_on_policy=False),
        parallelism=SimpleNamespace(ep_enabled=False),
        model_parts=[v41_policy],
    )
    with torch._dynamo.config.patch(recompile_limit=8):
        TitanTrainer.configure_fixed_shape_compile(trainer, num_passes=3)
        assert torch._dynamo.config.recompile_limit == 3 * len(v41_policy.layers)


def test_v41_compiled_blocks_use_clamped_experts_and_out_of_place_gradients(v41_policy):
    v41 = _model_package("deepseek_v41_flash")
    for layer in v41_policy.layers.values():
        for experts in (layer.feed_forward.routed_experts, layer.feed_forward.shared_experts):
            gate_up = torch.tensor([[12.0], [-13.0]], requires_grad=True)
            value = experts.activation_fn(gate_up)
            torch.testing.assert_close(value, -10 * torch.nn.functional.silu(torch.tensor([10.0])))
            assert torch.equal(torch.autograd.grad(value, gate_up)[0], torch.zeros_like(gate_up))
        projections = [module for module in layer.modules() if isinstance(module, v41.Linear)]
        assert projections
        assert all(not module.inplace_wgrad_accum for module in projections)


def test_v41_orthogonal_engram_key_uses_the_clamped_magnitude():
    from types import SimpleNamespace

    block = _model_package("deepseek_v41_flash").V41Block
    engram = SimpleNamespace(wkv=torch.nn.Identity(), q_weight=torch.ones(4, 5120), k_weight=torch.ones(4, 5120))
    x = torch.zeros(1, 4, 5120)
    x[:, :, 0] = -0.5
    rows = torch.zeros(1, 25600)
    rows[:, 1:20480:5120] = 1
    rows[:, 20480] = 1
    result = block._lookup(SimpleNamespace(engram=engram), x, rows)
    torch.testing.assert_close(result[0, :, 0], torch.full((4,), torch.sigmoid(torch.tensor(0.001)) - 0.5))
