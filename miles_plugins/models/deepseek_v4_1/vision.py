"""Pure-torch port of the frozen DeepSeek-V4.1 vision tower, computed the way SGLang's ``deepseek_v41_vit`` computes it.

It follows DeepSeek's reference ``inference/vision.py`` with SGLang's numerics (RoPE table built in fp32 on the CPU,
fp32 RMSNorm, the device's varlen flash-attention), and names its parameters as the checkpoint does.
"""

import torch
import torch.nn.functional as F
from torch import nn

from miles.backends.training_utils.weight_update.hf_weight_iterator.checkpoint_towers import (
    is_image_routing_bias_key,
    load_checkpoint_towers,
)
from miles_plugins.models.flash_attn_varlen import get_device_flash_attn_varlen_func


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Each head's two halves rotate as a pair, in fp32.
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def _rope_cos_sin(n_h: int, n_w: int, dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = (torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq).flatten(1)
    return freqs.cos().unsqueeze(1).to(device), freqs.sin().unsqueeze(1).to(device)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        return (self.weight.float() * h).to(x.dtype)


class _Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.wqkv = nn.Linear(dim, 3 * dim)
        self.wo = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        q, k, v = (t.view(n, self.n_heads, -1) for t in self.wqkv(x).chunk(3, dim=-1))
        out = get_device_flash_attn_varlen_func()(
            _rotate(q, cos, sin),
            _rotate(k, cos, sin),
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=n,
            max_seqlen_k=n,
        )
        return self.wo(out.reshape(n, -1))


class _MLP(nn.Module):
    def __init__(self, dim: int, inter_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, 2 * inter_dim, bias=False)
        self.w2 = nn.Linear(inter_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class _Block(nn.Module):
    def __init__(self, dim: int, n_heads: int, inter_dim: int):
        super().__init__()
        self.norm1 = _RMSNorm(dim)
        self.attn = _Attention(dim, n_heads)
        self.norm2 = _RMSNorm(dim)
        self.mlp = _MLP(dim, inter_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cu_seqlens)
        return x + self.mlp(self.norm2(x))


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(3 * patch_size**2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


class _ViT(nn.Module):
    def __init__(self, hf_config):
        super().__init__()
        dim, n_heads = hf_config.vision_dim, hf_config.vision_n_heads
        self.rope_dim = dim // n_heads // 2
        self.rope_theta = hf_config.vision_rope_theta
        self.patch_embed = _PatchEmbed(hf_config.vision_patch_size, dim)
        self.blocks = nn.ModuleList(
            _Block(dim, n_heads, hf_config.vision_inter_dim) for _ in range(hf_config.vision_n_layers)
        )
        self.norm = _RMSNorm(dim)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = _rope_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta, x.device)
        # The whole image is one attention sequence.
        cu_seqlens = torch.tensor([0, x.shape[0]], dtype=torch.int32, device=x.device)
        for block in self.blocks:
            x = block(x, cos, sin, cu_seqlens)
        return self.norm(x)


class _Aligner(nn.Module):
    def __init__(self, hf_config):
        super().__init__()
        self.ratio = hf_config.vision_downsample_ratio
        self.w1 = nn.Linear(hf_config.vision_dim * self.ratio**2, hf_config.hidden_size)
        self.w2 = nn.Linear(hf_config.hidden_size, hf_config.hidden_size)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        # r x r pixel-unshuffle (r = downsample ratio): each block of ViT rows, zero-padded at the bottom and right, becomes one token.
        r = self.ratio
        x = F.pad(x.view(n_h, n_w, -1).permute(2, 0, 1), (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))


class DeepSeekV41VisionTower(nn.Module):
    """``vision.*``, ``aligner.*`` and ``image_*`` of a DeepSeek-V4.1 checkpoint: patches in, image spans out."""

    def __init__(self, hf_config):
        super().__init__()
        self.vision = _ViT(hf_config)
        self.aligner = _Aligner(hf_config)
        self.image_start = nn.Parameter(torch.zeros(hf_config.hidden_size))
        self.image_end = nn.Parameter(torch.zeros(hf_config.hidden_size))
        self.image_newline = nn.Parameter(torch.zeros(hf_config.hidden_size))

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, n_vit_h: torch.Tensor, n_vit_w: torch.Tensor) -> torch.Tensor:
        """Embed every image of a batch.

        Args:
            pixel_values: [num_patches, 3, patch, patch] patches of every image, in image order.
            n_vit_h: [num_images] patch rows of every image.
            n_vit_w: [num_images] patch columns of every image.

        Returns:
            [num_span_rows, hidden_size] rows, one per image placeholder token, in image order.
        """
        # Deferred: SGLang is only importable where it is installed.
        from sglang.srt.multimodal.deepseek_v41_image_processing import (
            IMAGE,
            IMAGE_END,
            IMAGE_NEW_LINE,
            IMAGE_START,
            image_token_types,
        )

        dtype = self.image_start.dtype
        grids = list(zip(n_vit_h.tolist(), n_vit_w.tolist(), strict=True))
        patches = pixel_values.to(device=self.image_start.device, dtype=dtype).split([h * w for h, w in grids])
        r = self.aligner.ratio
        spans = []
        for image_patches, (h, w) in zip(patches, grids, strict=True):
            types = image_token_types(-(-h // r), -(-w // r)).to(self.image_start.device)
            span = torch.empty(types.numel(), self.image_start.numel(), device=self.image_start.device, dtype=dtype)
            span[types == IMAGE_START] = self.image_start
            span[types == IMAGE] = self.aligner(self.vision(image_patches, h, w), h, w).to(dtype)
            span[types == IMAGE_NEW_LINE] = self.image_newline
            span[types == IMAGE_END] = self.image_end
            spans.append(span)
        return torch.cat(spans)


def load_vision_tower(hf_checkpoint: str, hf_config, *, device: torch.device, dtype: torch.dtype):
    """Build the frozen tower from a DeepSeek-V4.1 checkpoint's vision tensors."""
    with torch.device(device):
        tower = DeepSeekV41VisionTower(hf_config).to(device=device, dtype=dtype)
    for module in tower.modules():
        if isinstance(module, _RMSNorm):
            module.float()
    state = {
        name: tensor for name, tensor in load_checkpoint_towers(hf_checkpoint) if not is_image_routing_bias_key(name)
    }
    tower.load_state_dict(state, strict=True)
    tower.requires_grad_(False)
    return tower.eval()
