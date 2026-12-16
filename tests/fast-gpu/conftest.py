import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


@pytest.fixture
def nccl_world(tmp_path):
    """A 1-rank NCCL group: the torch backend's fused CE reaches a collective."""
    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


# DeepSeek's inference code for DeepSeek-V4.1, pinned: the reference its image rules are tested against.
DEEPSEEK_V41_REFERENCE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
DEEPSEEK_V41_REFERENCE_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"


@pytest.fixture(scope="module")
def deepseek_v41_reference():
    """DeepSeek's inference modules (model, engram, vision, image_processor), its GPU kernel module stubbed out."""
    from huggingface_hub import hf_hub_download

    names = ("engram", "image_processor", "vision", "model")
    saved = {name: sys.modules.get(name) for name in (*names, "kernel")}
    sys.modules["kernel"] = types.ModuleType("kernel")
    for name in ("act_quant", "fp4_act_quant", "fp4_gemm", "fp8_gemm", "hc_split_sinkhorn", "sparse_attn"):
        setattr(sys.modules["kernel"], name, None)
    modules = {}
    try:
        for name in names:
            path = hf_hub_download(
                DEEPSEEK_V41_REFERENCE_REPO, f"inference/{name}.py", revision=DEEPSEEK_V41_REFERENCE_REVISION
            )
            spec = importlib.util.spec_from_file_location(name, path)
            modules[name] = sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(modules[name])
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    modules["model"].default_dtype = torch.bfloat16
    return SimpleNamespace(**modules)
