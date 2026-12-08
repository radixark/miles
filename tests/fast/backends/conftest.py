import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from miles import platforms

_TPU_FACTS = (
    "dynamic_shapes",
    "compile_backend",
    "triton_kernels",
    "flex_attention",
    "trains_multimodal_encoders",
    "rooted_reduce",
    "premul_sum_reduce",
    "weight_transfer_modes",
    "titan_fp8_rowwise",
    "titan_params_on_device",
)


@pytest.fixture
def on_tpu(monkeypatch):
    """The process platform takes TpuPlatform's facts, read from its module loaded against a stub torch_tpu."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location("_test_tpu_platform", Path(platforms.__file__).with_name("tpu.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fact in _TPU_FACTS:
        monkeypatch.setattr(platforms.current_platform, fact, getattr(module.TpuPlatform, fact))
    # TPU trainers sync weights over ICI, which needs the slice they share with the engine
    monkeypatch.setenv("MILES_TPU_SHARED_SLICE", "0,8,localhost:29600")
