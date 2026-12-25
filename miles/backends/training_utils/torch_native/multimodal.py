"""Shared token-space multimodal helpers for ``torch_native`` backends (torchtitan and FSDP).

Holds the backend-agnostic pieces: modality key definitions, per-token bank-index construction,
pure-PyTorch no-sync vision row gather, and frozen vision tower loading/embedding. Each backend
keeps only its own thin model-injection seam (e.g. torchtitan's ``_prepare_multimodal_embeds``).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class MediaModality:
    """Column names connecting a token-space processor modality to model inputs."""

    patches_key: str
    grid_key: str
    rows_key: str
    model_grid_key: str
    bank_indices_key: str


MEDIA_MODALITIES: tuple[MediaModality, ...] = (
    MediaModality(
        patches_key="pixel_values",
        grid_key="image_grid_thw",
        rows_key="mm_image_positions",
        model_grid_key="grid_thw",
        bank_indices_key="image_vision_bank_indices_T",
    ),
    MediaModality(
        patches_key="pixel_values_videos",
        grid_key="video_grid_thw",
        rows_key="mm_video_positions",
        model_grid_key="grid_thw_videos",
        bank_indices_key="video_vision_bank_indices_T",
    ),
)


def build_vision_bank_indices(rows: torch.Tensor, *, num_tokens: int) -> torch.Tensor:
    """Build per-token vision bank indices of length ``num_tokens`` (-1 keeps the text embedding)."""
    bank_indices = torch.full((num_tokens,), -1, dtype=torch.int32, device=rows.device)
    bank_indices[rows] = torch.arange(rows.numel(), dtype=torch.int32, device=rows.device)
    return bank_indices


def gather_vision_embeds(
    inputs_TD: torch.Tensor,
    *,
    vision_bank_VD: torch.Tensor,
    vision_bank_indices_T: torch.Tensor,
) -> torch.Tensor:
    """Gather packed vision features into placeholder token positions without a host sync."""
    if vision_bank_VD.shape[0] == 0:
        return inputs_TD
    vision_bank_VD = vision_bank_VD.to(inputs_TD.dtype)
    is_vision_T1 = (vision_bank_indices_T >= 0).unsqueeze(-1)
    gathered_TD = vision_bank_VD[vision_bank_indices_T.clamp(min=0)]
    return torch.where(is_vision_T1, gathered_TD, inputs_TD)


def load_frozen_vision_tower(
    hf_checkpoint: str,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """Load the frozen vision tower for ``hf_checkpoint`` outside the trained model's module tree."""
    # Deferred: miles_plugins.models.qwen3_5.vision is CUDA-only and unneeded on text-only runs.
    from miles_plugins.models.qwen3_5.vision import load_vision_tower

    return load_vision_tower(hf_checkpoint, device=device, dtype=dtype)


def embed_with_frozen_tower(
    tokens: torch.Tensor,
    *,
    embed_tokens: Callable[[torch.Tensor], torch.Tensor],
    tower: torch.nn.Module,
    modalities: Iterable[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]],
    gather_fn: Callable[..., torch.Tensor] = gather_vision_embeds,
) -> torch.Tensor:
    """Embed ``tokens`` and replace each present modality's placeholder rows with the frozen tower's outputs."""
    embeds = embed_tokens(tokens)
    for patches, grid, bank_indices in modalities:
        if patches is None:
            continue
        with torch.no_grad():
            rows = tower(patches, grid)
        embeds = gather_fn(embeds, vision_bank_VD=rows, vision_bank_indices_T=bank_indices)
    return embeds
