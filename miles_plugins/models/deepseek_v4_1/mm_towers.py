"""Wire the frozen DeepSeek-V4.1 vision tower into the V4.1 GPTModel (Qwen3.5 ``mm_towers`` pattern).

``pre_process`` ranks write the tower's image span rows into ``decoder_input`` at ``mm_image_positions``; the tower
lives in ``model.__dict__``, so the optimizer and checkpoints never see it and every weight sync re-sends it.
"""

import json
import os

import torch

from miles.backends.training_utils.data.context_parallel import scatter_cp_rows
from miles.backends.training_utils.weight_update.hf_weight_iterator.checkpoint_towers import (
    has_checkpoint_towers,
    is_image_routing_bias_key,
)
from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.deepseek_v4_1.vision import load_vision_tower

MM_KWARGS = ("pixel_values", "n_vit_h", "n_vit_w", "mm_image_positions")


def check_multimodal_setup(args) -> None:
    """Reject what the frozen tower cannot place its image rows under.

    Only this provider reaches these settings, so selecting it is what asks for them.
    """
    if not args.multimodal_token_space_processing:
        raise ValueError(
            "the DeepSeek-V4.1 multimodal model takes its image spans from SGLang's token-space processor; "
            "set --multimodal-token-space-processing"
        )
    if args.qkv_format != "thd":
        raise ValueError("DeepSeek-V4.1 image rows are placed into a THD-packed stream only: use --qkv-format thd.")
    if args.backend.context_parallel_size != 1:
        raise ValueError(
            "DeepSeek-V4.1 image rows are placed without context-parallel offsets: use --context-parallel-size 1."
        )
    if args.megatron_to_hf_mode != "raw":
        raise ValueError("the trainer places the DeepSeek-V4.1 image rows under --megatron-to-hf-mode raw only.")
    if args.backend.mtp_num_layers:
        raise ValueError("MTP re-embeds the input ids and would overwrite the DeepSeek-V4.1 image rows.")
    if args.enable_witness:
        raise ValueError("the DeepSeek-V4.1 multimodal provider does not support the witness.")
    hf_config = load_hf_config(args.hf_checkpoint)
    with open(os.path.join(args.hf_checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    num_image_routing_biases = sum(map(is_image_routing_bias_key, weight_map))
    # SGLang only warns about missing weights and serves them uninitialized.
    if not has_checkpoint_towers(args.hf_checkpoint) or num_image_routing_biases != hf_config.num_hidden_layers:
        raise ValueError(
            f"{args.hf_checkpoint} lacks the DeepSeek-V4.1 vision tensors or image routing biases "
            f"({num_image_routing_biases} of {hf_config.num_hidden_layers}): it was converted without them, so "
            "re-convert it from the released checkpoint with the vision tensors and image routing biases kept."
        )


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
    check_multimodal_setup(args)
    from miles.backends.megatron_utils.model_provider import get_model_provider_func

    base_provider = get_model_provider_func(
        type(args).model_validate(dict(args) | {"custom_model_provider_path": None})
    )
    model = base_provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    wire_mm_towers(model, args.hf_checkpoint)
    return model
