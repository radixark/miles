"""Wire the frozen DeepSeek-V4.1 vision tower and image routing biases into the V4.1 GPTModel.

``pre_process`` ranks write the tower's image span rows into ``decoder_input`` at ``mm_image_positions``; the tower
lives in ``model.__dict__``, and every pipeline stage's ``DeepSeekV41Router`` keeps its frozen ``_vl_routing_bias``
as a non-persistent FP32 buffer. Neither enters checkpoints or the optimizer, and every full weight sync re-sends them
from the HF checkpoint via ``checkpoint_towers``.
"""

import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator.checkpoint_towers import (
    checkpoint_weight_names,
    is_image_routing_bias_key,
    is_tower_key,
    load_checkpoint_towers,
)
from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.deepseek_v4_1.vision import load_vision_tower

MM_KWARGS = ("pixel_values", "n_vit_h", "n_vit_w", "mm_image_positions")


def check_multimodal_setup(args) -> None:
    """Reject what the frozen tower or DeepSeek-V4.1 image routing cannot run under.

    Only ``deepseek_v4_1_mm_model_provider`` calls this, so selecting the multimodal provider is the single switch
    between text-only and multimodal DeepSeek-V4.1.
    """
    if not args.multimodal_token_space_processing:
        raise ValueError(
            "the DeepSeek-V4.1 multimodal model takes its image spans from SGLang's token-space processor; "
            "set --multimodal-token-space-processing"
        )
    if args.qkv_format != "thd":
        raise ValueError("DeepSeek-V4.1 image rows are placed into a THD-packed stream only: use --qkv-format thd.")
    backend = args.backend
    if backend.context_parallel_size > 1 and not args.allgather_cp:
        raise ValueError(
            "DeepSeek-V4.1 image rows follow the allgather CP chunk: add --allgather-cp to use context parallelism."
        )
    if args.megatron_to_hf_mode != "raw":
        raise ValueError("the trainer places the DeepSeek-V4.1 image rows under --megatron-to-hf-mode raw only.")
    if backend.mtp_num_layers:
        raise ValueError("MTP re-embeds the input ids and would overwrite the DeepSeek-V4.1 image rows.")
    if args.enable_witness:
        raise ValueError("the DeepSeek-V4.1 multimodal provider does not support the witness.")
    if backend.fp8_param_gather:
        raise ValueError("the DeepSeek-V4.1 multimodal model does not support --fp8-param-gather.")
    if getattr(
        backend, "init_model_with_meta_device", False
    ):  # config-access-exempt: older Megatron builds omit init_model_with_meta_device
        raise ValueError("the DeepSeek-V4.1 multimodal model does not support --init-model-with-meta-device.")

    # Image tokens pick experts with their own frozen correction bias, which DeepSeekV41Router swaps in per call.
    if not backend.moe_router_enable_expert_bias:
        raise ValueError(
            "DeepSeek-V4.1 image routing needs the router's correction bias enabled: set "
            "--moe-router-enable-expert-bias."
        )
    if not backend.freeze_e_score_correction_bias:
        raise ValueError(
            "DeepSeek-V4.1 multimodal training keeps the image correction bias frozen, and the text bias must not "
            "learn from image tokens: set --freeze-e-score-correction-bias."
        )
    if backend.moe_router_load_balancing_type == "sinkhorn":
        raise ValueError(
            "sinkhorn load balancing ignores the expert correction bias: do not use "
            "--moe-router-load-balancing-type sinkhorn."
        )
    if getattr(
        backend, "moe_n_hash_layers", 0
    ):  # config-access-exempt: Megatron versions without hash routing omit moe_n_hash_layers
        raise ValueError("hash-routed layers have no expert correction bias: set --moe-n-hash-layers 0.")
    if backend.moe_router_fusion:
        raise ValueError("the fused router takes one bias for every token: drop --moe-router-fusion.")
    if (
        backend.cuda_graph_impl != "none"
        or getattr(backend, "enable_cuda_graph", False)
        or getattr(backend, "external_cuda_graph", False)
    ):  # config-access-exempt: Megatron's validate_args folds these deprecated flags into cuda_graph_impl
        raise ValueError("a captured graph replays the text bias for image tokens: drop --cuda-graph-impl.")
    if backend.overlap_moe_expert_parallel_comm:
        raise ValueError(
            "the overlapped MoE schedule calls the router without the input ids that pick the image bias: drop "
            "--overlap-moe-expert-parallel-comm."
        )

    hf_config = load_hf_config(args.hf_checkpoint)
    if hf_config.model_type != "deepseek_v41" or hf_config.vision_n_layers <= 0:
        raise ValueError(
            f"{args.hf_checkpoint} is not a DeepSeek-V4.1 multimodal checkpoint "
            f"(model_type={hf_config.model_type!r}, vision_n_layers={hf_config.vision_n_layers})."
        )
    weight_names = set(checkpoint_weight_names(args.hf_checkpoint))
    has_vision_tensors = any(is_tower_key(name) and not is_image_routing_bias_key(name) for name in weight_names)
    expected_biases = {f"layers.{layer_id}.ffn.gate.bias_vl" for layer_id in range(hf_config.num_hidden_layers)}
    missing_biases = sorted(expected_biases - weight_names)
    # SGLang only warns about missing weights and serves them uninitialized.
    if not has_vision_tensors or missing_biases:
        raise ValueError(
            f"{args.hf_checkpoint} lacks the DeepSeek-V4.1 vision tensors or image routing biases "
            f"(has_vision_tensors={has_vision_tensors}, missing {len(missing_biases)} of "
            f"{hf_config.num_hidden_layers} biases, e.g. {missing_biases[:3]}): it was converted without them, so "
            "re-convert it from the released checkpoint with the vision tensors and image routing biases kept."
        )


def _load_image_routing_biases(model, hf_checkpoint: str, device: torch.device) -> None:
    """Populate every ``DeepSeekV41Router`` on this pipeline stage from the checkpoint's frozen ``bias_vl`` tensors."""
    from megatron.core.transformer.module import mark_keep_in_fp32

    from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import DeepSeekV41Router

    biases = {
        name: tensor for name, tensor in load_checkpoint_towers(hf_checkpoint) if is_image_routing_bias_key(name)
    }
    for layer in model.decoder.layers:
        router = layer.mlp.router
        if not isinstance(router, DeepSeekV41Router):
            continue
        key = f"layers.{layer.layer_number - 1}.ffn.gate.bias_vl"
        if key not in biases:
            raise ValueError(f"{hf_checkpoint} is missing image routing bias {key!r}")
        bias = biases[key]
        if bias.shape != router._vl_routing_bias.shape:
            raise ValueError(
                f"{hf_checkpoint} tensor {key!r} has shape {tuple(bias.shape)}, "
                f"expected {tuple(router._vl_routing_bias.shape)}"
            )
        # Allocate directly on the stage's CUDA device and mark keep_in_fp32 so get_model()'s .cuda() and
        # Float16Module leave this frozen FP32 buffer untouched.
        router.register_buffer(
            "_vl_routing_bias",
            mark_keep_in_fp32(bias.to(device=device, dtype=torch.float32)),
            persistent=False,
        )


def wire_mm_towers(model, hf_checkpoint: str) -> None:
    """Load per-stage frozen image routing biases and wrap ``pre_process`` forward to merge vision spans."""
    import megatron.core.parallel_state as ps

    from miles.backends.training_utils.data.context_parallel import scatter_cp_rows

    device = torch.device("cuda", torch.cuda.current_device())
    _load_image_routing_biases(model, hf_checkpoint, device)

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
        device=device,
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
    """Multimodal DeepSeek-V4.1 provider: V4.1 GPTModel with image Engram/routing rules and the frozen vision tower.

    Launch with ``--custom-model-provider-path
    miles_plugins.models.deepseek_v4_1.mm_towers.deepseek_v4_1_mm_model_provider`` and
    ``--multimodal-token-space-processing``.
    """
    from megatron.core.models.gpt import GPTModel
    from megatron.training.arguments import core_transformer_config_from_args

    from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import get_dsv41_spec

    check_multimodal_setup(args)
    backend = args.backend
    config = core_transformer_config_from_args(backend)
    model_kwargs = {
        "config": config,
        "transformer_layer_spec": get_dsv41_spec(args, config, vp_stage, multimodal=True),
        "vocab_size": backend.padded_vocab_size,
        "max_sequence_length": backend.max_position_embeddings,
        "pre_process": pre_process,
        "post_process": post_process,
        "fp16_lm_cross_entropy": backend.fp16_lm_cross_entropy,
        "parallel_output": True,
        "share_embeddings_and_output_weights": not backend.untie_embeddings_and_output_weights,
        "position_embedding_type": backend.position_embedding_type,
        "rotary_percent": backend.rotary_percent,
        "rotary_base": backend.rotary_base,
        "rope_scaling": backend.use_rope_scaling,
    }
    if vp_stage is not None:
        model_kwargs["vp_stage"] = vp_stage
    model = GPTModel(**model_kwargs)
    wire_mm_towers(model, args.hf_checkpoint)
    return model
