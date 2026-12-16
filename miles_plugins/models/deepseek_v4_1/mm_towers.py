"""Wire the frozen DeepSeek-V4.1 vision tower into the V4.1 GPTModel (Qwen3.5 ``mm_towers`` pattern).

``pre_process`` ranks write the tower's image span rows into ``decoder_input`` at ``mm_image_positions``; the tower
lives in ``model.__dict__``, so the optimizer and checkpoints never see it and every weight sync re-sends it.
"""

import torch

from miles.backends.training_utils.data.context_parallel import scatter_cp_rows
from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.deepseek_v4_1.vision import load_vision_tower

MM_KWARGS = ("pixel_values", "n_vit_h", "n_vit_w", "mm_image_positions")


def wire_mm_towers(model, hf_checkpoint: str) -> None:
    """Wrap a DeepSeek-V4.1 GPTModel's forward to merge the vision tower's image spans into its embedding."""
    import megatron.core.parallel_state as ps

    orig_forward = model.forward

    if not model.pre_process:

        def passthrough(*args, **kwargs):
            # Only the first pipeline stage embeds media.
            for name in MM_KWARGS:
                kwargs.pop(name, None)
            return orig_forward(*args, **kwargs)

        model.forward = passthrough
        return

    tower = load_vision_tower(
        hf_checkpoint,
        load_hf_config(hf_checkpoint),
        device=torch.device("cuda", torch.cuda.current_device()),
        dtype=model.config.params_dtype,
    )
    model.__dict__["_mm_tower"] = tower

    def mm_forward(*args, pixel_values=None, n_vit_h=None, n_vit_w=None, mm_image_positions=None, **kwargs):
        decoder_input = model.embedding(input_ids=kwargs["input_ids"], position_ids=None)
        if pixel_values is not None:
            rows = tower(pixel_values, n_vit_h, n_vit_w)
            assert (
                rows.shape[0] == mm_image_positions.numel()
            ), f"{rows.shape[0]} image span rows vs {mm_image_positions.numel()} placeholder positions"
            sequence_parallel = model.config.sequence_parallel and ps.get_tensor_model_parallel_world_size() > 1
            sp_rank = ps.get_tensor_model_parallel_rank() if sequence_parallel else 0
            decoder_input = scatter_cp_rows(
                decoder_input, rows, mm_image_positions.to(decoder_input.device), sp_rank=sp_rank
            )
        kwargs["decoder_input"] = decoder_input
        return orig_forward(*args, **kwargs)

    model.forward = mm_forward


def deepseek_v4_1_mm_model_provider(pre_process: bool = True, post_process: bool = True, vp_stage=None, *, args):
    """The DeepSeek-V4.1 text model the default provider builds, plus the frozen vision tower.

    Launch with ``--custom-model-provider-path
    miles_plugins.models.deepseek_v4_1.mm_towers.deepseek_v4_1_mm_model_provider`` and
    ``--multimodal-token-space-processing``.
    """
    from miles.backends.megatron_utils.model_provider import get_model_provider_func

    base_provider = get_model_provider_func(
        type(args).model_validate(dict(args) | {"custom_model_provider_path": None})
    )
    model = base_provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    wire_mm_towers(model, args.hf_checkpoint)
    return model
