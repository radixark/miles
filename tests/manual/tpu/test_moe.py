"""Run on TPU with SGLANG_TPU_ENABLE_TRUE_ON_POLICY=1. Only one MoE layer is allocated."""

import pytest
import torch

pytest.importorskip("torch_tpu")

from miles.backends.torchtitan_utils import config  # noqa: E402
from miles.backends.torchtitan_utils import true_on_policy as top  # noqa: E402
from miles.kernels.tpu.moe import bind_moe  # noqa: E402


@pytest.mark.parametrize("flavor", ["30B-A3B", "35B-A3B"])
def test_compiled_moe_tied_logits(flavor):
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.spmd_types import current_spmd_mesh
    from torchtitan.models import qwen3, qwen3_5

    current_spmd_mesh()  # initialize the thread-local mesh stack before tracing
    family = qwen3 if flavor == "30B-A3B" else qwen3_5
    model = family.build_model_config(flavor, parallelism=ParallelismConfig(), seq_len=128, attn_backend="flex")
    config._disable_load_balancing(model)
    config._prepare_blocks_for_compile(model)
    with torch.device("meta"):
        moe = model.layers[0].feed_forward.build()
    moe.bfloat16().to_empty(device="cpu")
    torch.manual_seed(42)
    for param in moe.parameters():
        torch.nn.init.normal_(param, std=0.02)
    torch.nn.init.zeros_(moe.router.gate.weight)
    moe.router.tokens_per_expert_E.zero_()
    moe.to("tpu")
    top._check_moe(moe)
    bind_moe(moe, matmul=top.ops.matmul, moe_experts=top.ops.moe_experts, shared_forward=top._engine_shared_expert)

    x = torch.randn(128, model.dim, dtype=torch.bfloat16).to("tpu").requires_grad_()
    k = moe.router.top_k
    routed = moe.routed_experts
    with torch.no_grad():
        # For a complete tie the engine must take ids 0 through k-1 with equal weights.
        expected = top.ops.moe_experts(
            x,
            routed.w13.weight.flatten(1, 2).mT,
            routed.w2.weight.mT,
            x.new_full((len(x), k), 1 / k),
            torch.arange(k, dtype=torch.int32).repeat(len(x), 1).to("tpu"),
        )
        if moe.shared_experts is not None:
            expected = expected + top._engine_shared_expert(moe.shared_experts, x)

    compiled = torch.compile(moe, backend="tpu", fullgraph=True, dynamic=False)
    out = compiled(x)
    assert torch.equal(out.detach().cpu().view(torch.uint8), expected.cpu().view(torch.uint8))
    out.backward(torch.randn_like(out))
    for param in (x, *moe.parameters()):
        grad = param.grad.cpu()
        assert grad.isfinite().all() and grad.count_nonzero()
        if param is routed.w13.weight or param is routed.w2.weight:
            active = grad.flatten(1).abs().amax(1).nonzero().flatten()
            torch.testing.assert_close(active, torch.arange(k))
