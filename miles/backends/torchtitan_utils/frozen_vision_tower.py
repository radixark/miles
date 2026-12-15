"""Attach the shared ``torch_native`` frozen vision tower to a torchtitan ``MultimodalModel``.

The tower lives in the closure, not as a submodule, so FSDP, the optimizer, checkpoints and ``named_parameters``
never see it; weight sync sends its tensors from the HF checkpoint, and ``TitanTrainer`` tracks it for offload.
"""

import torch
from torchtitan.models.common.multimodal import MultimodalModel, gather_vision_embeds

from miles.backends.training_utils.torch_native.multimodal import embed_with_frozen_tower, load_frozen_vision_tower


def attach_frozen_vision_tower(model: torch.nn.Module, *, hf_checkpoint: str, device: torch.device) -> torch.nn.Module:
    """Replace the model's encoder-and-merge step with the frozen tower and a gather into the token embeddings.

    Returns the tower so the caller can move it with the model during offload and reference-model passes.
    """
    if not isinstance(model, MultimodalModel):
        raise ValueError(
            f"--multimodal-token-space-processing needs a torchtitan multimodal model; {type(model).__name__} "
            "never reads media and would train on the placeholder tokens alone"
        )
    tower = load_frozen_vision_tower(hf_checkpoint, device=device, dtype=torch.bfloat16)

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
        return embed_with_frozen_tower(
            tokens,
            embed_tokens=model.tok_embeddings,
            tower=tower,
            modalities=(
                (pixel_values, grid_thw, image_vision_bank_indices_T),
                (pixel_values_videos, grid_thw_videos, video_vision_bank_indices_T),
            ),
            gather_fn=gather_vision_embeds,
        )

    # shadows MultimodalModel._prepare_multimodal_embeds, which forward calls only on the first pipeline stage
    model._prepare_multimodal_embeds = embed
    return tower
