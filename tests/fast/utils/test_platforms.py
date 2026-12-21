import builtins
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch.distributed as dist

from miles import platforms
from miles.platforms.xpu import XpuPlatform


def test_an_unknown_accelerator_is_refused(monkeypatch):
    """Any value but cuda, npu, tpu, neuron or xpu would otherwise run the CUDA platform silently."""
    monkeypatch.setenv("MILES_ACCELERATOR", "TPU")
    with pytest.raises(ValueError, match="expected cuda, npu, tpu, neuron or xpu"):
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


def test_the_default_accelerator_is_cuda_and_does_not_load_the_npu_platform(monkeypatch):
    """A CUDA process must keep working on a machine where torch_npu is not installed."""
    monkeypatch.delenv("MILES_ACCELERATOR", raising=False)
    sys.modules.pop("miles.platforms.npu", None)
    platform = platforms._select_platform()
    assert platform.device_type == "cuda"
    assert platform.dist_backend == "nccl"
    assert platform.visible_devices_env == "CUDA_VISIBLE_DEVICES"
    assert platform.sglang_attention_backend is None
    assert "miles.platforms.npu" not in sys.modules


def test_npu_without_torch_npu_names_the_missing_package(monkeypatch):
    """The failure points at torch_npu. Selecting npu must not break the CUDA import of this package."""
    monkeypatch.setenv("MILES_ACCELERATOR", "npu")
    sys.modules.pop("miles.platforms.npu", None)
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch_npu":
            raise ModuleNotFoundError("No module named 'torch_npu'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ImportError, match="torch_npu"):
        platforms._select_platform()


def test_npu_selects_the_torch_npu_platform(monkeypatch):
    """The NPU facts are readable without a device: broadcast only, no Triton, no NVML, bf16 KV."""
    monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    sys.modules.pop("miles.platforms.npu", None)
    monkeypatch.setenv("MILES_ACCELERATOR", "npu")
    platform = platforms._select_platform()
    assert platform.device_type == "npu"
    assert platform.compile_backend == "eager"
    assert platform.triton_kernels is False
    assert platform.flex_attention is False
    assert platform.rooted_reduce is True
    assert platform.premul_sum_reduce is False
    assert platform.weight_transfer_modes == frozenset({"broadcast"})
    # torch maps npu to hccl only once the real torch_npu registers the device; this test stubs the module
    monkeypatch.setattr(dist, "get_default_backend_for_device", lambda device: "hccl" if device == "npu" else "nccl")
    assert platform.dist_backend == "hccl"
    assert platform.visible_devices_env == "ASCEND_RT_VISIBLE_DEVICES"
    assert platform.sglang_attention_backend == "ascend"
    assert platform.extra_process_env == {"ASCEND_USE_FIA": "1"}
    assert platform.prefill_weight_versions is False
    assert platform.dynamic_shapes is False
    assert platform.nvml_numa_affinity is False
    assert platform.rollout_kv_cache_dtype == "bfloat16"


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
