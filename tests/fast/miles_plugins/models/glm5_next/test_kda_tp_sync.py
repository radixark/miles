from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from miles_plugins.models.glm5_next import kda

_EXPECTED_PARAMETERS = frozenset(
    {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "conv1d.weight",
        "b_proj.weight",
        "f_a_proj.weight",
        "f_b_proj.weight",
        "g_a_proj.weight",
        "g_b_proj.weight",
        "A_log",
        "dt_bias",
        "o_norm.weight",
        "o_proj.weight",
    }
)


class _StubShortConvolution(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False, activation: str | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, 1, kernel_size))


class _StubFusedRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, activation: str = "sigmoid") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))


def test_kda_marks_all_replicated_parameters_for_tp_gradient_averaging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every parameter on replicated Glm5NextKDA must opt into Megatron's TP gradient averaging."""
    monkeypatch.setattr(kda, "ShortConvolution", _StubShortConvolution)
    monkeypatch.setattr(kda, "FusedRMSNormGated", _StubFusedRMSNormGated)
    monkeypatch.setattr(kda, "chunk_kda", lambda *args, **kwargs: None)

    module = kda.Glm5NextKDA(
        hidden_size=8,
        num_heads=2,
        head_dim=4,
        conv_kernel_size=4,
        gate_lower_bound=-10.0,
        rms_norm_eps=1e-5,
    )

    named_params = dict(module.named_parameters())
    assert set(named_params) == _EXPECTED_PARAMETERS
    for name, parameter in named_params.items():
        assert getattr(parameter, "average_gradients_across_tp_domain", False) is True, name
