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


def test_v41_tiles_match_packed_reference_and_sink_gradients():
    local = _model_package("deepseek_v41_flash")._local_attention
    generator = torch.Generator().manual_seed(173)
    # A document crosses a tile boundary. The last tile has one token.
    positions = torch.cat([torch.arange(n) for n in (17, 263, 233)])
    t = torch.arange(len(positions))
    start = t - positions
    distance = t[:, None] - t
    mask = (start[:, None] == start) & (distance >= 0) & (distance < 128)
    q, kv, sink = [
        torch.randn(*shape, generator=generator, requires_grad=True) for shape in [(513, 2, 16), (513, 16), (2,)]
    ]
    expected = latent_attention(q, kv, mask, 0.25, sink)
    result = local(q, kv, positions, 0.25, sink)
    torch.testing.assert_close(result, expected)
    dy = torch.randn(q.shape, generator=generator)
    inputs = (q, kv, sink)
    torch.testing.assert_close(torch.autograd.grad(result, inputs, dy), torch.autograd.grad(expected, inputs, dy))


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


def test_v41_custom_projections_support_compiled_backward():
    from types import SimpleNamespace

    from torchtitan.config.parallelism import ParallelismConfig

    from miles.backends.torchtitan_utils.config import _prepare_blocks_for_compile

    v41 = _model_package("deepseek_v41_flash")
    text = SimpleNamespace(compress_ratios=[0, 2, 1, 1], index_topk=512)
    cfg = v41.build_model_config(
        "DeepSeek-V4.1-4layer",
        parallelism=ParallelismConfig(expert_parallel_degree=8),
        seq_len=1024,
        hf_config=SimpleNamespace(get_text_config=lambda: text, _name_or_path="unused"),
    )
    _prepare_blocks_for_compile(cfg)
    with torch.device("meta"):
        layers = [spec.build() for spec in cfg.layers]
    for layer in layers:
        projections = [module for module in layer.modules() if isinstance(module, v41.Linear)]
        assert projections
        assert all(not module.inplace_wgrad_accum for module in projections)
