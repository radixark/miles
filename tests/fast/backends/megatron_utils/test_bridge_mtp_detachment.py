"""CPU regression tests for MTP detachment on bridge-built providers."""

import argparse
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.mark.parametrize(
    ("detach", "initial_detach"),
    [(True, False), (True, True), (False, False), (False, True)],
)
def test_bridge_mtp_detachment(
    apply_bridge_runtime_config: Callable,
    runtime_args: argparse.Namespace,
    detach: bool,
    initial_detach: bool,
) -> None:
    """The provider takes --mtp-detach-heads from args, whatever the bridge's HF config set."""
    runtime_args.backend.mtp_detach_heads = detach
    provider = SimpleNamespace(mtp_num_layers=1, mtp_detach_heads=initial_detach)

    apply_bridge_runtime_config(provider, runtime_args)

    assert provider.mtp_detach_heads is detach
    assert provider.mtp_num_layers == 1


@pytest.mark.parametrize(
    ("mtp_args", "expected_layers"),
    [({}, 1), ({"mtp_num_layers": None}, None), ({"mtp_num_layers": 2}, 2)],
    ids=["absent", "disabled", "enabled"],
)
def test_bridge_mtp_runtime_depth(apply_bridge_runtime_config, runtime_args, mtp_args, expected_layers):
    vars(runtime_args.backend).update(mtp_args)
    provider = SimpleNamespace(mtp_num_layers=1)

    apply_bridge_runtime_config(provider, runtime_args)

    assert provider.mtp_num_layers == expected_layers


@pytest.mark.parametrize("repeated", [True, False])
def test_bridge_mtp_repeated_layer(apply_bridge_runtime_config, runtime_args, repeated: bool) -> None:
    """The provider takes --mtp-use-repeated-layer from args, so one MTP layer can run at several depths."""
    runtime_args.backend.mtp_num_layers = 3
    runtime_args.backend.mtp_use_repeated_layer = repeated
    provider = SimpleNamespace(mtp_num_layers=1, mtp_use_repeated_layer=not repeated)

    apply_bridge_runtime_config(provider, runtime_args)

    assert (provider.mtp_num_layers, provider.mtp_use_repeated_layer) == (3, repeated)


@pytest.mark.parametrize(("asked", "expected"), [(True, (True, "linear")), (False, (True, "native"))])
def test_bridge_forwards_the_cross_entropy_fusion_only_when_asked(
    apply_bridge_runtime_config, runtime_args, asked: bool, expected: tuple[bool, str]
) -> None:
    """--cross-entropy-fusion-impl linear reaches a bridge-built model, and unasked the provider keeps its own."""
    vars(runtime_args.backend).update(cross_entropy_loss_fusion=asked, cross_entropy_fusion_impl="linear")
    provider = SimpleNamespace(cross_entropy_loss_fusion=True, cross_entropy_fusion_impl="native")

    apply_bridge_runtime_config(provider, runtime_args)

    assert (provider.cross_entropy_loss_fusion, provider.cross_entropy_fusion_impl) == expected
