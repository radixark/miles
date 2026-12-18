"""The INT4 fake-quant CUDA kernels against a torch reference, over block shapes narrower and wider than a warp."""

import sys

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper", "blackwell"], num_gpus=1
)

fake_int4_quant_cuda = pytest.importorskip("fake_int4_quant_cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BLOCKS = [(1, 32), (32, 1), (2, 16), (4, 8), (64, 1), (1, 64), (1, 128), (2, 64), (4, 128), (2, 48), (32, 3), (4, 24)]


def _reference(x: torch.Tensor, block: tuple[int, int], sym: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block_m, block_n = block
    grid = (x.shape[0] // block_m, block_m, x.shape[1] // block_n, block_n)
    blocks = x.float().reshape(grid).transpose(1, 2).flatten(2)
    if sym:
        scale = (blocks.abs().amax(dim=2, keepdim=True) * (1 / 7)).clamp(min=1e-5)
        zero = torch.zeros_like(scale)
        codes = torch.round(blocks / scale)
    else:
        low, high = blocks.aminmax(dim=2, keepdim=True)
        low, high = low.clamp(max=0), high.clamp(min=0)
        scale = ((high - low) * (1 / 15)).clamp(min=1e-5)
        zero = (-torch.round(low / scale)).clamp(0, 15)
        codes = (torch.round(blocks / scale) + zero).clamp(0, 15)
    out = codes.unflatten(2, (block_m, block_n)).transpose(1, 2).reshape(x.shape)
    return out.to(x.dtype), scale.squeeze(2).to(x.dtype), zero.squeeze(2).to(x.dtype)


@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fake_int4_quant_matches_reference(block, sym, dtype):
    torch.manual_seed(0)
    rows, cols = 3 * block[0], 11 * block[1]
    x = torch.randn(rows, cols, device="cuda", dtype=dtype) * torch.logspace(-3, 3, cols, device="cuda").to(dtype)
    x[: block[0], : block[1]] = 0
    single_signed = torch.linspace(1, 2, block[0] * block[1], device="cuda").reshape(block)
    x[: block[0], block[1] : 2 * block[1]], x[: block[0], 2 * block[1] : 3 * block[1]] = single_signed, -single_signed
    # max == -min here puts max / scale and the zero point both at 7.5, which round up to 8 each
    x[-1, -1], x[-block[0], -block[1]] = 10240, -10240
    out, scale, zero = fake_int4_quant_cuda.fake_int4_quant_cuda(x, block, sym)
    want_out, want_scale, want_zero = _reference(x, block, sym)
    torch.testing.assert_close(out, want_out, rtol=0, atol=0)
    torch.testing.assert_close(scale, want_scale, rtol=0, atol=0)
    if not sym:  # the kernel leaves the zero point unwritten when symmetric
        torch.testing.assert_close(zero, want_zero, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
