from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from megatron.core.optimizer import OptimizerConfig, _get_param_groups, param_group_identifier_keys
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler, combine_param_group_overrides
from tests.fast.backends.megatron_utils.sdk_config_fixtures import _ModelSdk, model_sdk
from tests.fast.fixtures.args_fixtures import make_trainer_config

from miles.backends.megatron_utils.model import _mtp_lr_overrides

__all__ = ["model_sdk"]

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


def _resume_like_megatron(saved_groups: list[dict], steps: int):
    # What a Megatron checkpoint load does to the param groups: DistributedOptimizer.load_state_dict hands each group
    # the settings of the saved group with the same param_group_identifier_keys, and the scheduler replays its steps.
    # A key a group lacks counts as None, as Megatron does since it added max_lr and min_lr to the keys.
    def identifier(group: dict) -> tuple:
        return tuple(group.get(key) for key in param_group_identifier_keys)

    def load_checkpoint(_model, optimizer, opt_param_scheduler, **_kwargs) -> tuple[int, bool]:
        saved = {identifier(group): group for group in saved_groups}
        optimizer.param_groups = [
            {**saved[identifier(group)], "params": group["params"]} for group in optimizer.param_groups
        ]
        opt_param_scheduler.step(increment=steps)
        return steps, True

    return load_checkpoint


def test_resume_keeps_each_param_group_lr(
    model_sdk: _ModelSdk, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A resume with optimizer state leaves the MTP layers at --mtp-lr and the policy at --lr, norms included."""
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda gathered, obj, group=None: gathered.__setitem__(0, obj)
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("3")
    args = make_trainer_config(load=str(tmp_path), mtp_lr=MTP_LR, lora_rank=0, multi_lora=False, ci_test=False)
    config = OptimizerConfig(lr=POLICY_LR, min_lr=0.0)
    groups = _get_param_groups([_policy_with_mtp()], config, _mtp_lr_overrides(args, config))
    built_max_lrs = [group["max_lr"] for group in groups]
    optimizer = SimpleNamespace(param_groups=groups)
    scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=0.0,
        max_lr=POLICY_LR,
        min_lr=0.0,
        lr_warmup_steps=0,
        lr_decay_steps=10,
        lr_decay_style="linear",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=10,
        wd_incr_style="constant",
    )
    saved_groups = [{key: value for key, value in group.items() if key != "params"} for group in groups]
    monkeypatch.setattr(model_sdk.module, "load_checkpoint", _resume_like_megatron(saved_groups, steps=3))

    model_sdk.module.load_model_state(
        args,
        model=[model_sdk.model],
        optimizer=optimizer,
        opt_param_scheduler=scheduler,
        role="actor",
        checkpointing_context=None,
        resume_from_ckpt=True,
        adapter_no_load_optim=False,
    )

    assert sorted(set(built_max_lrs)) == [POLICY_LR, MTP_LR]
    assert [group["max_lr"] for group in optimizer.param_groups] == built_max_lrs
    # linear decay to min_lr 0 over 10 steps, 3 of them done
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.7 * lr for lr in built_max_lrs])
