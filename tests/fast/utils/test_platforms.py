import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import pytest
import torch
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config, parse_megatron_test_config

from miles import platforms
from miles.backends.fsdp_utils.arguments import validate_platform_args
from miles.platforms.xpu import XpuPlatform
from miles.utils.arguments import parse_args


def test_an_unknown_accelerator_is_refused(monkeypatch):
    """Any value but cuda, tpu, neuron or xpu would otherwise run the CUDA platform silently."""
    monkeypatch.setenv("MILES_ACCELERATOR", "TPU")
    with pytest.raises(ValueError, match="expected cuda, tpu, neuron or xpu"):
        platforms._select_platform()


def test_sail_is_probed_behind_the_cuda_default(monkeypatch):
    """SAIL runs on torch.cuda, so only the cuda-family probe can tell it apart from NVIDIA."""
    monkeypatch.delenv("MILES_ACCELERATOR", raising=False)
    monkeypatch.setattr(platforms, "_is_sail", lambda: True)
    platform = platforms._select_platform()
    assert type(platform).__name__ == "SailPlatform"
    assert platform.device_type == "cuda"
    monkeypatch.setattr(platforms, "_is_sail", lambda: False)
    assert type(platforms._select_platform()) is platforms.Platform


def test_is_sail_probes_the_device_node_without_initializing_cuda(monkeypatch):
    """_select_platform() runs at import, in CPU-only processes too, so a torch.cuda call in the probe would take a
    context on device 0 of every one of them."""

    def refuse():
        raise AssertionError("the probe must not touch torch.cuda")

    monkeypatch.setattr(platforms.torch.cuda, "is_available", refuse)
    monkeypatch.setattr(platforms.torch.cuda, "get_device_name", refuse)
    monkeypatch.setattr(platforms.os.path, "exists", lambda p: p == "/dev/alixpu")
    assert platforms._is_sail() is True
    monkeypatch.setattr(platforms.os.path, "exists", lambda p: False)
    assert platforms._is_sail() is False


def test_a_dynamic_helper_runs_eager_where_the_platform_compiles_static_shapes_only(monkeypatch):
    """The TPU compile backend rejects dynamic shapes, so the helper must stay the plain function there."""

    def helper(x):
        return x + 1

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    assert platforms.torch_compile(dynamic=True)(helper) is helper

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", True)
    assert platforms.torch_compile(dynamic=True)(helper) is not helper


def test_xpu_is_selected_by_name(monkeypatch):
    """MILES_ACCELERATOR=xpu picks the XPU platform."""
    monkeypatch.setenv("MILES_ACCELERATOR", "xpu")
    assert isinstance(platforms._select_platform(), XpuPlatform)


def test_default_platform_spmd_safe_is_identity():
    def fn(x):
        return x

    assert platforms.Platform().spmd_safe(fn) is fn


def test_tpu_platform_exposes_non_colocated_capabilities(monkeypatch):
    """TpuPlatform declares TPU Ray resources and supports disk-delta and custom weight-sync plugins."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location(
        "_test_tpu_platform_caps", Path(platforms.__file__).with_name("tpu.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tpu = module.TpuPlatform

    assert platforms.Platform.ray_accelerator_resource == "GPU"
    assert tpu.ray_accelerator_resource == "TPU"
    assert tpu.weight_transfer_modes == frozenset({"disk-delta", "custom"})


def test_the_platform_judges_the_resolved_arguments_before_any_worker_starts(monkeypatch):
    """A platform refuses what it cannot run at parse time, not deep inside a worker."""
    seen = []

    def refuse(args):
        seen.append((args.train_backend, args.colocate))
        raise ValueError("this platform cannot colocate")

    monkeypatch.setattr(platforms.current_platform, "validate_args", refuse)
    with pytest.raises(ValueError, match="cannot colocate"):
        parse_fsdp_test_config("--colocate")
    assert seen == [("fsdp", True)]


def test_cuda_accepts_every_argument():
    assert platforms.Platform().validate_args(object()) is None


def _parse_torchtitan_test_config(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    argv = ["--train-backend", "torchtitan", "--rollout-batch-size", "2", "--num-rollout", "1"]
    argv += ["--actor-num-gpus-per-node", "1", "--micro-batch-size", "1", "--rollout-max-response-len", "1024"]
    monkeypatch.setattr(sys, "argv", ["test", *argv])
    return parse_args()


@pytest.mark.parametrize(
    "train_backend",
    [pytest.param("megatron", id="megatron-where-megatron-lm-is-importable"), "fsdp", "torchtitan"],
)
def test_every_train_backend_asks_the_platform_once_while_it_parses(monkeypatch, train_backend):
    """Each parser calls the hook once, and the hook sees what miles_validate_args derives."""
    seen = []
    monkeypatch.setattr(
        platforms.current_platform,
        "validate_args",
        lambda args: seen.append((args.train_backend, args.starts_inference_engines)),
    )
    if train_backend == "torchtitan":
        _parse_torchtitan_test_config(monkeypatch)
    else:
        {"megatron": parse_megatron_test_config, "fsdp": parse_fsdp_test_config}[train_backend]()
    assert seen == [(train_backend, True)]


def test_the_startup_check_asks_the_platform_after_its_capability_checks(monkeypatch):
    """One check holds both kinds of refusal, each as an error of its own: a capability's, then the platform's."""

    def refuse(args):
        raise ValueError("the platform's own reason")

    args = Namespace(log_probs_backend="fused", colocate=False, update_weight_transfer_mode="broadcast")
    monkeypatch.setattr(platforms.current_platform, "validate_args", refuse)
    with pytest.raises(ValueError, match="the platform's own reason"):
        validate_platform_args(args)
    monkeypatch.setattr(platforms.current_platform, "triton_kernels", False)
    with pytest.raises(ValueError, match="--log-probs-backend fused is a Triton kernel"):
        validate_platform_args(args)
