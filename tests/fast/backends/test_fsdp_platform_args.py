import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import pytest
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

from miles import platforms
from miles.backends.fsdp_utils.arguments import validate_platform_args
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.platforms.neuron import NeuronPlatform
from miles.platforms.xpu import XpuPlatform
from miles.utils.function_registry import function_registry


@pytest.fixture
def on_xpu(monkeypatch):
    """The process platform takes the XpuPlatform facts the startup check reads."""
    for fact in ("triton_kernels", "weight_transfer_modes"):
        monkeypatch.setattr(platforms.current_platform, fact, getattr(XpuPlatform, fact))


def _tpu_platform(monkeypatch):
    """TpuPlatform, read from its module loaded against a stub torch_tpu."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location("_test_tpu_modes", Path(platforms.__file__).with_name("tpu.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TpuPlatform


@pytest.fixture(params=["neuron", "tpu", "xpu"])
def listed_modes(request, monkeypatch):
    """The process platform takes the facts the startup check reads, from a platform that lists its transfer modes."""
    platform = {"neuron": NeuronPlatform, "xpu": XpuPlatform}.get(request.param) or _tpu_platform(monkeypatch)
    for fact in ("triton_kernels", "weight_transfer_modes"):
        monkeypatch.setattr(platforms.current_platform, fact, getattr(platform, fact))
    return platform.weight_transfer_modes


def _args(**overrides) -> Namespace:
    base = dict(log_probs_backend="torch", colocate=False, update_weight_transfer_mode="broadcast")
    return Namespace(**{**base, **overrides})


@pytest.mark.parametrize(
    "unsupported",
    [
        dict(update_weight_transfer_mode="p2p"),
        dict(update_weight_transfer_mode="disk-delta"),
        dict(colocate=True),
    ],
)
def test_xpu_refuses_the_weight_sync_modes_with_a_cuda_call_on_their_path(on_xpu, unsupported):
    """p2p stages its replica on a CUDA device, disk-delta waits on a CUDA stream, colocate shares CUDA IPC handles."""
    with pytest.raises(ValueError, match="update-weight-transfer-mode broadcast or http-lora"):
        validate_platform_args(_args(**unsupported))


@pytest.mark.parametrize("mode", ["broadcast", "http-lora"])
def test_xpu_takes_the_weight_sync_modes_that_cross_no_cuda_call(on_xpu, mode):
    validate_platform_args(_args(update_weight_transfer_mode=mode))


def test_xpu_refuses_the_triton_log_prob_kernel(on_xpu):
    with pytest.raises(ValueError, match="on .* use --log-probs-backend torch"):
        validate_platform_args(_args(log_probs_backend="fused"))


def test_cuda_takes_every_mode_the_check_refuses_on_xpu():
    """The base platform sets no limit, so this check changes nothing for CUDA and ROCm runs."""
    validate_platform_args(_args(log_probs_backend="fused", colocate=True, update_weight_transfer_mode="p2p"))


def test_an_xpu_fsdp_launch_is_refused_while_its_arguments_are_parsed(on_xpu):
    """The FSDP backend runs the check itself; before, only torchtitan read the platform's limits."""
    with pytest.raises(ValueError, match="update-weight-transfer-mode broadcast or http-lora"):
        parse_fsdp_test_config("--colocate")
    with pytest.raises(ValueError, match="on .* use --log-probs-backend torch"):
        parse_fsdp_test_config("--log-probs-backend", "fused")
    parse_fsdp_test_config()


def test_a_custom_protocol_class_passes_where_the_platform_lists_its_modes(listed_modes):
    """The list names the built-in modes the platform's engines take; a class from outside miles validates itself."""
    assert "custom" not in listed_modes
    validate_platform_args(_args(update_weight_transfer_mode="custom"))
    # p2p is in none of the three lists: a built-in mode outside the list is still refused, and so is colocate
    with pytest.raises(ValueError, match="got 'p2p'"):
        validate_platform_args(_args(update_weight_transfer_mode="p2p"))
    with pytest.raises(ValueError, match="got 'custom' with --colocate"):
        validate_platform_args(_args(update_weight_transfer_mode="custom", colocate=True))


def test_an_fsdp_launch_with_a_custom_protocol_class_parses_on_such_a_platform(listed_modes):
    custom = ["--update-weight-transfer-mode", "custom", "--custom-weight-transfer-protocol-path", "test:protocol"]
    with function_registry.temporary("test:protocol", WeightTransferProtocol):
        parse_fsdp_test_config(*custom)


def test_a_class_named_through_the_custom_path_is_not_checked_against_the_platform_s_list(listed_modes):
    """Also when it is one of miles' own protocol classes: the check reads the mode, not the class."""
    p2p = "miles.backends.training_utils.weight_update.protocols.p2p.UpdateWeightP2P"
    assert "p2p" not in listed_modes
    validate_platform_args(_args(update_weight_transfer_mode="custom", custom_weight_transfer_protocol_path=p2p))
    parse_fsdp_test_config("--update-weight-transfer-mode", "custom", "--custom-weight-transfer-protocol-path", p2p)


def test_cuda_takes_a_custom_protocol_class_as_before():
    validate_platform_args(_args(update_weight_transfer_mode="custom"))
