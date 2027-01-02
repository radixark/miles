import pytest
import torch

from miles.utils.nvfp4 import nvfp4_quantize_1d

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _unpack(qweight: torch.Tensor) -> torch.Tensor:
    codes = torch.stack((qweight & 0x0F, qweight >> 4), dim=-1).flatten(1).long()
    return _E2M1[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_every_weight_gets_the_nearest_code_without_a_blackwell_gpu(dtype: torch.dtype) -> None:
    weight = torch.randn(8, 64, generator=torch.Generator().manual_seed(0)).to(dtype)
    weight[0, :16] = 0

    qweight, block_scale, global_scale = nvfp4_quantize_1d(weight)

    assert (qweight.shape, block_scale.shape, block_scale.dtype) == ((8, 32), (8, 4), torch.float8_e4m3fn)
    scale = (block_scale.float() * global_scale).repeat_interleave(16, dim=1)
    grid = torch.cat((-_E2M1.flip(0), _E2M1))
    nearest = (weight.float().unsqueeze(-1) - scale.unsqueeze(-1) * grid).abs().amin(-1)
    torch.testing.assert_close((weight.float() - scale * _unpack(qweight)).abs(), nearest)
    # the largest weight maps to the largest code of a block at the largest scale
    assert block_scale.float().max() == 448
    assert not ((qweight & 0x0F) == 0x08).any() and not ((qweight & 0xF0) == 0x80).any()


def test_ties_go_to_the_even_code() -> None:
    row = [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0]

    qweight, _, _ = nvfp4_quantize_1d(torch.tensor([row]))

    assert _unpack(qweight).tolist() == [[6, 0, 1, 1, 2, 2, 4, 4, 0, -1, -1, -2, -2, -4, -4, 0]]


def test_4over6_is_refused_without_a_blackwell_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignoring it would encode the weights differently from what the run asked for."""
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")

    with pytest.raises(NotImplementedError, match="4OVER6"):
        nvfp4_quantize_1d(torch.ones(1, 16))
