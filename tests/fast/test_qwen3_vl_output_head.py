import copy

import torch

from miles_plugins.models.qwen3_vl import _add_tiled_output_head_delta


class _Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_in = torch.nn.Linear(4, 2, bias=False)
        self.linear_out = torch.nn.Linear(2, 7, bias=False)


def test_tiled_output_head_matches_full_multilora_value_and_gradients():
    torch.manual_seed(42)
    counts = (3, 0, 2)
    scales = torch.tensor([1.0, 0.5, 0.75])
    base = torch.nn.Linear(4, 7, bias=False)
    adapters = torch.nn.ModuleList([_Adapter() for _ in counts])
    reference_base = copy.deepcopy(base)
    reference_adapters = copy.deepcopy(adapters)
    hidden = torch.randn(sum(counts), 4, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()

    tiled = base(hidden)
    _add_tiled_output_head_delta(tiled, hidden, adapters, counts, scales, tile_rows=2)
    tiled.square().sum().backward()

    offset = 0
    parts = []
    for slot, count in enumerate(counts):
        x = reference_hidden[offset : offset + count]
        parts.append(reference_adapters[slot].linear_out(reference_adapters[slot].linear_in(x)) * scales[slot])
        offset += count
    expected = reference_base(reference_hidden) + torch.cat(parts)
    expected.square().sum().backward()

    torch.testing.assert_close(tiled, expected)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad)
    torch.testing.assert_close(base.weight.grad, reference_base.weight.grad)
    for adapter, reference in zip(adapters, reference_adapters, strict=True):
        torch.testing.assert_close(adapter.linear_in.weight.grad, reference.linear_in.weight.grad)
        torch.testing.assert_close(adapter.linear_out.weight.grad, reference.linear_out.weight.grad)
