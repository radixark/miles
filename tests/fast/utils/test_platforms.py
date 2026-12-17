import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from miles import platforms
from miles.platforms.xpu import XpuPlatform


def test_an_unknown_accelerator_is_refused(monkeypatch):
    """Any value but cuda, tpu, neuron or xpu would otherwise run the CUDA platform silently."""
    monkeypatch.setenv("MILES_ACCELERATOR", "TPU")
    with pytest.raises(ValueError, match="expected cuda, tpu, neuron or xpu"):
        platforms._select_platform()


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


def test_only_neuron_opts_fsdp_in_to_padded_rows(monkeypatch):
    """TPU has no dynamic shapes either and does not opt in: that fact alone does not select FSDP's fixed-shape path."""
    from miles.platforms.neuron import NeuronPlatform

    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location(
        "_test_tpu_platform_shapes", Path(platforms.__file__).with_name("tpu.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tpu = module.TpuPlatform

    assert not NeuronPlatform.dynamic_shapes and NeuronPlatform.fsdp_padded_rows is True
    assert not tpu.dynamic_shapes and tpu.fsdp_padded_rows is False
    assert platforms.Platform.fsdp_padded_rows is False and XpuPlatform.fsdp_padded_rows is False


def test_default_platform_spmd_safe_is_identity():
    def fn(x):
        return x

    assert platforms.Platform().spmd_safe(fn) is fn


def test_tpu_platform_exposes_non_colocated_capabilities(monkeypatch):
    """TpuPlatform declares TPU Ray resources and supports ICI, tpu-sync, and disk-delta weight sync."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location(
        "_test_tpu_platform_caps", Path(platforms.__file__).with_name("tpu.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tpu = module.TpuPlatform

    assert platforms.Platform.ray_accelerator_resource == "GPU"
    assert tpu.ray_accelerator_resource == "TPU"
    assert tpu.weight_transfer_modes == frozenset({"ici", "tpu-sync", "disk-delta"})
