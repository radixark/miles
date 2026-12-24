import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("triton")

_TOOLS = Path(__file__).resolve().parents[3] / "tools"


def _load_tool(monkeypatch):
    monkeypatch.syspath_prepend(str(_TOOLS))
    spec = importlib.util.spec_from_file_location("fp8_cast_bf16", _TOOLS / "fp8_cast_bf16.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mxfp8_scales_are_refused(monkeypatch):
    tool = _load_tool(monkeypatch)
    weight = torch.zeros(256, 512, dtype=torch.float8_e4m3fn)
    mxfp8_scale = torch.zeros(256, 512 // 32)

    with pytest.raises(ValueError, match=r"needs scales of shape \(2, 4\), got \(256, 16\)"):
        tool.weight_dequant(weight, mxfp8_scale)
