from types import SimpleNamespace

import pytest
import torch
from megatron.core.optimizer import OptimizerConfig, _get_param_groups
from megatron.core.optimizer.optimizer import MegatronOptimizer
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


def test_matching_the_policy_lr_does_not_split_checkpoint_groups() -> None:
    """Explicitly using the policy LR must keep the same groups as omitting --mtp-lr."""
    assert _mtp_lr_overrides(SimpleNamespace(mtp_lr=POLICY_LR), OptimizerConfig(lr=POLICY_LR)) is None


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 4))
        self.norm = torch.nn.Parameter(torch.zeros(4))


def _policy_with_mtp() -> torch.nn.Module:
    model = torch.nn.Module()
    model.decoder = _Layer()
    model.mtp = _Layer()
    return model


def test_a_resume_gives_each_param_group_back_its_own_lr(monkeypatch: pytest.MonkeyPatch) -> None:
    """A checkpoint load pairs each param group with the saved one of the same param_group_identifier_keys, which
    carry max_lr, so the MTP layers resume at --mtp-lr and the policy at --lr, norms included."""
    # _get_param_groups aligns the groups across ranks; this is the only rank
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda gathered, obj, group=None: gathered.__setitem__(0, obj)
    )
    config = OptimizerConfig(lr=POLICY_LR, min_lr=0.0)
    groups = _get_param_groups([_policy_with_mtp()], config, _mtp_lr_overrides(SimpleNamespace(mtp_lr=MTP_LR), config))
    saved_groups = [{**group, "params": list(range(len(group["params"])))} for group in groups]

    resumed = MegatronOptimizer._filter_and_reorder_param_groups(groups, saved_groups)

    assert sorted({group["max_lr"] for group in groups}) == [POLICY_LR, MTP_LR]
    assert [group["max_lr"] for group in resumed] == [group["max_lr"] for group in groups]
