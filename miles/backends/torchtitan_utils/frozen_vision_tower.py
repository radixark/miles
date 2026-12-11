"""The frozen Qwen3.5 vision tower in front of torchtitan's language model, as Megatron's ``mm_towers`` does.

The tower lives in the closure, not as a submodule, so FSDP, the optimizer, checkpoints and ``named_parameters``
never see it; weight sync sends its tensors from the HF checkpoint.
"""

import torch
from torchtitan.models.common.multimodal import gather_vision_embeds

from miles_plugins.models.qwen3_5.vision import load_vision_tower


def attach_frozen_vision_tower(model: torch.nn.Module, *, hf_checkpoint: str, device: torch.device) -> None:
    """Replace the model's encoder-and-merge step with the frozen tower and a gather into the token embeddings."""
    tower = load_vision_tower(hf_checkpoint, device=device, dtype=torch.bfloat16)

    def embed(
        tokens,
        *,
        pixel_values,
        pixel_values_videos,
        grid_thw,
        grid_thw_videos,
        image_vision_bank_indices_T,
        video_vision_bank_indices_T,
        **_,
    ):
        embeds = model.tok_embeddings(tokens)
        for patches, grid, bank_indices in (
            (pixel_values, grid_thw, image_vision_bank_indices_T),
            (pixel_values_videos, grid_thw_videos, video_vision_bank_indices_T),
        ):
            if patches is None:
                continue
            with torch.no_grad():
                rows = tower(patches, grid)
            embeds = gather_vision_embeds(embeds, vision_bank_VD=rows, vision_bank_indices_T=bank_indices)
        return embeds

    # shadows Qwen3_5Model._prepare_multimodal_embeds, which forward calls only on the first pipeline stage
    model._prepare_multimodal_embeds = embed
