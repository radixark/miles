"""Frozen GLM LoopLM vision tower for torchtitan multimodal training.

Matches ``GlmLoopVisionModel`` (and SGLang's ``Glm5NextVisionModel``) in pure PyTorch so the trainer does not depend on
a specific transformers version's defaults (e.g. ``Glm5NextVisionConfig.swiglu_limit=10.0`` when checkpoints omit it).
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

_VISUAL_PREFIX = "model.visual."


@dataclass(frozen=True, slots=True)
class GlmLoopVisionConfig:
    depth: int
    hidden_size: int
    intermediate_size: int
    out_hidden_size: int
    projection_intermediate_size: int
    num_heads: int
    in_channels: int = 3
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    rms_norm_eps: float = 1e-5
    attention_bias: bool = True
    rope_theta: float = 10000.0
    swiglu_limit: float | None = None

    @classmethod
    def from_hf_config(cls, vision_config) -> GlmLoopVisionConfig:
        if isinstance(vision_config, dict):
            get = vision_config.get
        else:

            def get(key, default=None):
                return getattr(vision_config, key, default)  # config-access-exempt: HF PretrainedConfig fields

        hidden_act = get("hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(f"GlmLoopVisionModel supports hidden_act='silu', got {hidden_act!r}")
        rope_params = get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", 10000.0))
        proj_intermediate = get("projection_intermediate_size")
        if proj_intermediate is None:
            proj_intermediate = get("intermediate_size")
        return cls(
            depth=int(get("depth")),
            hidden_size=int(get("hidden_size")),
            intermediate_size=int(get("intermediate_size")),
            out_hidden_size=int(get("out_hidden_size")),
            projection_intermediate_size=int(proj_intermediate),
            num_heads=int(get("num_heads")),
            in_channels=int(get("in_channels", 3)),
            patch_size=int(get("patch_size", 14)),
            temporal_patch_size=int(get("temporal_patch_size", 2)),
            spatial_merge_size=int(get("spatial_merge_size", 2)),
            rms_norm_eps=float(get("rms_norm_eps", 1e-5)),
            attention_bias=bool(get("attention_bias", True)),
            rope_theta=rope_theta,
            swiglu_limit=get("swiglu_limit", None),
        )


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float | None) -> torch.Tensor:
    if limit is not None and limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q_f, k_f = q.float(), k.float()
    cos_f, sin_f = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_out = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
    k_out = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
    return q_out.to(orig_q_dtype), k_out.to(orig_k_dtype)


def _vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    device = grid_thw.device
    parts: list[torch.Tensor] = []
    for t, h, w in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos = hpos.reshape(block_shape).transpose(1, 2).flatten()
        wpos = wpos.reshape(block_shape).transpose(1, 2).flatten()
        parts.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(parts, dim=0)


class _VisionRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


class _VisionPatchEmbed(nn.Module):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        return self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)


class _VisionRotaryEmbedding(nn.Module):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        head_dim = config.hidden_size // config.num_heads
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Keep inv_freq in FP32 even if a caller casts the module with .to(dtype=torch.bfloat16).
        inv_freq = self.inv_freq
        super()._apply(fn, recurse=recurse)
        self.inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def forward(self, device: torch.device, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=device, dtype=torch.float32)
        cos = freqs.cos()
        sin = freqs.sin()
        cos_hw = torch.cat([cos[:, 0], cos[:, 1]], dim=-1)
        sin_hw = torch.cat([sin[:, 0], sin[:, 1]], dim=-1)
        return torch.cat([cos_hw, cos_hw], dim=-1), torch.cat([sin_hw, sin_hw], dim=-1)


class _VisionAttention(nn.Module):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=config.attention_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.q_norm = _VisionRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = _VisionRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lengths: list[int],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        )
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb_vision(q, k, cos, sin)

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        q_splits = torch.split(q, lengths, dim=2)
        k_splits = torch.split(k, lengths, dim=2)
        v_splits = torch.split(v, lengths, dim=2)
        attn_outputs = [
            F.scaled_dot_product_attention(qs, ks, vs, is_causal=False, scale=self.scaling).transpose(1, 2)
            for qs, ks, vs in zip(q_splits, k_splits, v_splits, strict=True)
        ]
        attn_output = torch.cat(attn_outputs, dim=1).reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class _VisionMLP(nn.Module):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.attention_bias)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(_swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.swiglu_limit))


class _VisionBlock(nn.Module):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.norm1 = _VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = _VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = _VisionAttention(config)
        self.mlp = _VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lengths: list[int],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), lengths, position_embeddings)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class _VisionPatchMerger(nn.Module):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        dim = config.out_hidden_size
        context_dim = config.projection_intermediate_size
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim, eps=config.rms_norm_eps)
        self.act1 = nn.GELU()
        self.gate_proj = nn.Linear(dim, context_dim, bias=False)
        self.up_proj = nn.Linear(dim, context_dim, bias=False)
        self.down_proj = nn.Linear(context_dim, dim, bias=False)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.act1(self.post_projection_norm(self.proj(hidden_states)))
        return self.down_proj(_swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.swiglu_limit))


def _load_visual_state_dict(hf_checkpoint: str) -> dict[str, nn.Parameter]:
    index_path = os.path.join(hf_checkpoint, "model.safetensors.index.json")
    by_shard: dict[str, list[str]] = {}
    if os.path.isfile(index_path):
        with open(index_path) as f:
            for key, shard in json.load(f)["weight_map"].items():
                if key.startswith(_VISUAL_PREFIX):
                    by_shard.setdefault(shard, []).append(key)
    else:
        for path in sorted(glob.glob(os.path.join(hf_checkpoint, "*.safetensors"))):
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = [k for k in f.keys() if k.startswith(_VISUAL_PREFIX)]
            if keys:
                by_shard[os.path.basename(path)] = keys

    if not by_shard:
        raise FileNotFoundError(f"No '{_VISUAL_PREFIX}*' vision weights found in {hf_checkpoint}")

    state: dict[str, nn.Parameter] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(os.path.join(hf_checkpoint, shard), framework="pt", device="cpu") as f:
            for key in keys:
                state[key.removeprefix(_VISUAL_PREFIX)] = nn.Parameter(f.get_tensor(key), requires_grad=False)
    return state


class GlmLoopVisionModel(nn.Module):
    """Frozen vision encoder for GLM LoopLM, kept off-GPU between multimodal passes."""

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = _VisionPatchEmbed(config)
        self.rotary_pos_emb = _VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([_VisionBlock(config) for _ in range(config.depth)])
        self.merger = _VisionPatchMerger(config)
        self.downsample = nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
        )
        self.post_layernorm = _VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._cpu_state_dict: dict[str, nn.Parameter] | None = None
        self._device = torch.device("cpu")
        self.requires_grad_(False)
        self.eval()

    def load_from_checkpoint(self, hf_checkpoint: str) -> None:
        state = _load_visual_state_dict(hf_checkpoint)
        self.load_state_dict(state, strict=True, assign=True)
        self._cpu_state_dict = state
        self._device = torch.device("cpu")
        self.requires_grad_(False)
        self.eval()

    def ensure_on_device(self, device: torch.device) -> None:
        target = torch.device(device)
        if self._device == target and next(self.parameters()).device == target:
            return
        if self._cpu_state_dict is None:
            self.to(target)
            self._device = target
            return
        if target.type == "cpu":
            self.offload_to_cpu()
            return
        gpu_state = {
            name: nn.Parameter(param.data.to(device=target, non_blocking=True), requires_grad=False)
            for name, param in self._cpu_state_dict.items()
        }
        self.load_state_dict(gpu_state, strict=True, assign=True)
        self._device = target

    def offload_to_cpu(self) -> None:
        if self._cpu_state_dict is None or self._device.type == "cpu":
            return
        # Rebind the original CPU weights directly instead of copying frozen weights back over PCIe.
        self.load_state_dict(self._cpu_state_dict, strict=True, assign=True)
        self._device = torch.device("cpu")

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        position_ids = _vision_position_ids(grid_thw, self.spatial_merge_size)
        lengths = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).tolist()

        hidden_states = self.patch_embed(pixel_values)
        position_embeddings = self.rotary_pos_emb(hidden_states.device, position_ids)

        for block in self.blocks:
            hidden_states = block(hidden_states, lengths, position_embeddings)

        hidden_states = self.post_layernorm(hidden_states)
        hidden_states = hidden_states.view(
            -1, self.spatial_merge_size, self.spatial_merge_size, hidden_states.shape[-1]
        )
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.config.out_hidden_size)
        return self.merger(hidden_states)

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        return self(pixel_values, image_grid_thw)

    @torch.no_grad()
    def encode_videos(self, pixel_values_videos: torch.Tensor, video_grid_thw: torch.Tensor) -> torch.Tensor:
        t = video_grid_thw[:, 0]
        flattened_hw = torch.repeat_interleave(video_grid_thw[:, 1:], t, dim=0)
        flattened_grid = torch.cat([video_grid_thw.new_ones(flattened_hw.shape[0], 1), flattened_hw], dim=1)
        return self(pixel_values_videos, flattened_grid)
