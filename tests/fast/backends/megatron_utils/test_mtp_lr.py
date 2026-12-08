from types import SimpleNamespace

import pytest
import torch
from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer_param_scheduler import combine_param_group_overrides

from miles.backends.megatron_utils.model import _mtp_lr_overrides

POLICY_LR, MTP_LR, DECOUPLED_LR = 1e-6, 3e-6, 2e-6


def _override_of(overrides: dict, name: str, shape: tuple[int, ...], **attrs: bool) -> dict:
    # What Megatron's param grouping gives this parameter: the overrides of every key it matches, combined.
    param = torch.nn.Parameter(torch.empty(shape))
    for attr, value in attrs.items():
        setattr(param, attr, value)
    return combine_param_group_overrides([override for key, override in overrides.items() if key.matches(param, name)])


@pytest.mark.parametrize(
    ("name", "shape", "attrs", "expected"),
    [
        ("module.mtp.layers.0.eh_proj.weight", (4, 8), {}, {"max_lr": MTP_LR}),
        ("module.mtp.layers.0.enorm.weight", (4,), {}, {"max_lr": MTP_LR, "wd_mult": 0.0}),
        ("module.decoder.layers.0.mlp.linear_fc1.weight", (4, 4), {}, {}),
        ("module.decoder.layers.0.mlp.linear_fc1.bias", (4,), {}, {"wd_mult": 0.0}),
        ("module.decoder.final_layernorm.weight", (4,), {}, {"wd_mult": 0.0}),
        (
            "module.embedding.word_embeddings.weight",
            (8, 4),
            {"is_embedding_or_output_parameter": True},
            {"max_lr": DECOUPLED_LR},
        ),
    ],
)
def test_mtp_lr_keeps_megatron_standard_overrides(
    name: str, shape: tuple[int, ...], attrs: dict[str, bool], expected: dict
) -> None:
    """--mtp-lr changes only the MTP layers' peak LR: biases and norms still skip weight decay, --decoupled-lr holds."""
    config = OptimizerConfig(lr=POLICY_LR, decoupled_lr=DECOUPLED_LR)

    overrides = _mtp_lr_overrides(SimpleNamespace(mtp_lr=MTP_LR), config)

    assert _override_of(overrides, name, shape, **attrs) == expected


def test_without_mtp_lr_megatron_keeps_its_own_overrides() -> None:
    """No --mtp-lr passes no overrides, so Megatron applies its standard ones itself."""
    assert _mtp_lr_overrides(SimpleNamespace(mtp_lr=None), OptimizerConfig(lr=POLICY_LR)) is None
