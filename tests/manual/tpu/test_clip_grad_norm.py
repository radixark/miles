"""Exercise the TPU image's TorchTitan patch on CPU without allocating GiBs of gradients."""

from unittest.mock import patch

import pytest
import torch

from miles.backends import torchtitan_utils  # noqa: F401  # Backport torch APIs before importing TorchTitan.

pytest.importorskip("torchtitan")
from torchtitan.distributed import utils  # noqa: E402


@pytest.mark.parametrize("foreach", [True, False, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_clip_batches_share_one_norm(monkeypatch, foreach, dtype):
    params = [torch.nn.Parameter(torch.zeros(n, dtype=dtype)) for n in (3, 2, 1, 5, 2)]
    for i, param in enumerate(params):
        if i != 1:
            param.grad = torch.full_like(param, i + 1)
    # The first two gradients exactly fit. The next one exceeds the budget by itself.
    monkeypatch.setattr(utils, "_CLIP_FOREACH_BYTES", 4 * params[0].element_size())
    expected = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for p, ref in zip(params, expected, strict=True):
        ref.grad = None if p.grad is None else p.grad.clone()
    reference = torch.nn.utils.clip_grad_norm_(expected, 1.0, foreach=foreach)

    with patch.object(torch.nn.utils, "clip_grads_with_norm_", wraps=torch.nn.utils.clip_grads_with_norm_) as clip:
        norm = utils.clip_grad_norm_(iter(params), 1.0, foreach=foreach)

    batches = [[p.numel() for p in call.args[0]] for call in clip.call_args_list]
    assert batches == ([[3, 1], [5], [2]] if foreach is not False else [[3, 1, 5, 2]])
    torch.testing.assert_close(norm, reference, rtol=0, atol=0)
    for p, ref in zip(params, expected, strict=True):
        torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)
