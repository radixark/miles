"""The DeepSeek-V4.1 vision tower matches DeepSeek's reference ViT, aligner and image span.

pixel_values [patches, 3, 14, 14] --ViT--> [patches, dim] --3x3 aligner--> [tokens, hidden]
span = image_start, each aligner row followed by image_newline, image_end

test_tower_matches_reference_span          fp32, attention swapped for SDPA as the reference uses: tight
test_tower_on_flash_attention_stays_close  bf16 on the device's flash-attention, as SGLang runs it
test_loaded_tower_keeps_fp32_norms         load_vision_tower reads the checkpoint names, RMSNorm stays fp32
test_tower_matches_sglang_on_hopper        bitwise against SGLang's ViT and aligner, the rows the engines embed
"""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper", "blackwell"], num_gpus=1
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from miles_plugins.models.deepseek_v4_1 import vision  # noqa: E402
from miles_plugins.models.deepseek_v4_1.vision import DeepSeekV41VisionTower, load_vision_tower  # noqa: E402

CONFIG = SimpleNamespace(
    vision_n_layers=2,
    vision_dim=64,
    vision_n_heads=4,
    vision_inter_dim=96,
    vision_patch_size=14,
    vision_rope_theta=10000,
    vision_downsample_ratio=3,
    hidden_size=128,
    dim=128,
)
# Patch grids: divisible by 3, and with a padded last row and column.
GRIDS = ((6, 9), (7, 5))


def _sdpa_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    # One image per call, so the varlen batch is a single sequence.
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
    return out.transpose(0, 1)


def _reference_rows(reference, tower, patches, dtype):
    ref_vit = reference.vision.ViT(CONFIG).cuda().to(dtype)
    ref_aligner = reference.vision.Aligner(CONFIG).cuda().to(dtype)
    state = tower.state_dict()
    ref_vit.load_state_dict({k.removeprefix("vision."): v for k, v in state.items() if k.startswith("vision.")})
    ref_aligner.load_state_dict({k.removeprefix("aligner."): v for k, v in state.items() if k.startswith("aligner.")})
    ref_transformer = SimpleNamespace(
        image_start=tower.image_start,
        image_end=tower.image_end,
        image_newline=tower.image_newline,
        encode_image=lambda p, vh, vw: ref_aligner(ref_vit(p, vh, vw), vh, vw),
    )
    spans = []
    torch.set_default_device("cuda")  # the reference builds its RoPE table on the default device
    try:
        for image_patches, (h, w) in zip(patches, GRIDS, strict=True):
            types = reference.image_processor.image_token_types(-(-h // 3), -(-w // 3)).cuda()
            span = torch.zeros(types.numel(), CONFIG.hidden_size, device="cuda", dtype=dtype)
            image = SimpleNamespace(types=types, start=0, patches=image_patches, n_vit_h=h, n_vit_w=w)
            reference.model.Transformer.merge_image_embeddings(ref_transformer, [[image]], span.unsqueeze(0))
            spans.append(span)
    finally:
        torch.set_default_device(None)
    return torch.cat(spans)


def _tower_and_rows(reference, dtype):
    torch.manual_seed(0)
    tower = DeepSeekV41VisionTower(CONFIG).cuda().to(dtype)
    for param in tower.parameters():
        param.data.normal_(0, 0.05)
    patches = [torch.randn(h * w, 3, 14, 14, device="cuda").to(dtype) for h, w in GRIDS]
    n_h = torch.tensor([h for h, _ in GRIDS], device="cuda")
    n_w = torch.tensor([w for _, w in GRIDS], device="cuda")
    return tower(torch.cat(patches), n_h, n_w), _reference_rows(reference, tower, patches, dtype)


def test_tower_matches_reference_span(deepseek_v41_reference, monkeypatch):
    """A wrong RoPE pairing, norm, aligner unshuffle or newline placement puts every image token in the wrong place."""
    monkeypatch.setattr(vision, "get_device_flash_attn_varlen_func", lambda: _sdpa_varlen)
    rows, expected = _tower_and_rows(deepseek_v41_reference, torch.float32)
    assert rows.shape == expected.shape
    torch.testing.assert_close(rows, expected, rtol=1e-5, atol=1e-6)


def test_tower_on_flash_attention_stays_close(deepseek_v41_reference):
    """The device kernel the engines use differs from SDPA only by rounding."""
    rows, expected = _tower_and_rows(deepseek_v41_reference, torch.bfloat16)
    processor = deepseek_v41_reference.image_processor
    delimiters = torch.cat(
        [processor.image_token_types(-(-h // 3), -(-w // 3)) != processor.IMAGE for h, w in GRIDS]
    ).cuda()
    assert torch.equal(rows[delimiters], expected[delimiters]), "span delimiters differ from the reference"
    torch.testing.assert_close(rows, expected, rtol=2e-2, atol=2e-2)


def test_loaded_tower_keeps_fp32_norms(tmp_path):
    """The checkpoint names must load strictly, and the norms must keep full fp32 precision."""
    from safetensors.torch import save_file

    tower = DeepSeekV41VisionTower(CONFIG)
    fp32_norm = torch.linspace(0.5, 1.5, CONFIG.vision_dim, dtype=torch.float32)
    assert not torch.equal(fp32_norm.bfloat16().float(), fp32_norm)
    state = {
        k: (fp32_norm if k == "vision.blocks.0.norm1.weight" else v.bfloat16()) for k, v in tower.state_dict().items()
    }
    state["layers.0.ffn.gate.bias_vl"] = torch.ones(8, dtype=torch.float32)
    save_file(state, str(tmp_path / "model.safetensors"))
    loaded = load_vision_tower(str(tmp_path), CONFIG, device=torch.device("cuda"), dtype=torch.bfloat16)
    assert loaded.vision.blocks[0].norm1.weight.dtype == torch.float32
    assert torch.equal(loaded.vision.blocks[0].norm1.weight.cpu(), fp32_norm)
    assert loaded.vision.patch_embed.proj.weight.dtype == torch.bfloat16
    assert not any(param.requires_grad for param in loaded.parameters())


@pytest.fixture
def sglang_vision_world(monkeypatch):
    """A one-rank SGLang process group and default server args, as SGLang's own vision attention tests use."""
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.runtime_context import get_context, get_parallel
    from sglang.test.test_utils import publish_build_topology

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    publish_build_topology(tp_size=1)
    initialize_model_parallel(backend="gloo")
    try:
        with (
            get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
            get_context().override_server_args(),
        ):
            yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def test_tower_matches_sglang_on_hopper(sglang_vision_world):
    """The trainer must embed the rows the rollout engines embedded, or every image token's log-prob drifts."""
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("SGLang's FA3 is the trainer's build only on Hopper; on Blackwell its FA4 is a fork")
    from sglang.srt.models.deepseek_v41_vit import Aligner, ViT

    torch.manual_seed(0)
    tower = DeepSeekV41VisionTower(CONFIG).cuda().bfloat16()
    for param in tower.parameters():
        param.data.normal_(0, 0.05)
    sgl_vit, sgl_aligner = ViT(CONFIG).cuda().bfloat16(), Aligner(CONFIG).cuda().bfloat16()
    state = tower.state_dict()
    # SGLang's loader renames the attention projections, as remap_weight_name_to_dpsk_hf_format does.
    sgl_vit.load_state_dict(
        {
            k.removeprefix("vision.").replace(".attn.wqkv.", ".attn.qkv_proj.").replace(".attn.wo.", ".attn.proj."): v
            for k, v in state.items()
            if k.startswith("vision.")
        }
    )
    sgl_aligner.load_state_dict({k.removeprefix("aligner."): v for k, v in state.items() if k.startswith("aligner.")})
    for h, w in GRIDS:
        patches = torch.randn(h * w, 3, 14, 14, device="cuda").bfloat16()
        ours = tower.aligner(tower.vision(patches, h, w), h, w)
        theirs = sgl_aligner(sgl_vit(patches, h, w), h, w)
        assert torch.equal(ours, theirs), f"grid {h}x{w}: max diff {(ours - theirs).abs().max().item()}"
