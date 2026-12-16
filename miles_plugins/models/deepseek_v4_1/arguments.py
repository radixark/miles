"""DeepSeek-V4.1 command-line arguments.

Imports nothing from megatron or the plugin's kernels: argument parsing runs long before they load,
so the caller passes the HuggingFace config in.
"""

from argparse import Namespace


def validate_image_routing_args(args: Namespace, hf_config) -> None:
    """Reject what a checkpoint carrying a vision tower cannot route image tokens under.

    ``get_dsv41_spec`` installs ``DeepSeekV41Router`` whenever the checkpoint has a vision tower, whichever
    provider builds the model, so these hold for a text-only run on that checkpoint too.
    """
    if hf_config.model_type != "deepseek_v41" or hf_config.vision_n_layers == 0:
        return
    # Image tokens pick experts with their own correction bias, which DeepSeekV41Router swaps in on each call.
    if not args.freeze_e_score_correction_bias:
        raise ValueError(
            "DeepSeek-V4.1 with a vision tower keeps the image correction bias frozen, and the text bias must not "
            "learn from image tokens: set --freeze-e-score-correction-bias."
        )
    if args.moe_router_fusion:
        raise ValueError("the fused router takes one bias for every token: drop --moe-router-fusion.")
    if (
        args.cuda_graph_impl != "none"
        or getattr(args, "enable_cuda_graph", False)
        or getattr(args, "external_cuda_graph", False)
    ):  # config-access-exempt: Megatron's validate_args folds these deprecated flags into cuda_graph_impl
        raise ValueError("a captured graph replays the text bias for image tokens: drop --cuda-graph-impl.")
    if args.overlap_moe_expert_parallel_comm:
        raise ValueError(
            "the overlapped MoE schedule calls the router without the input ids that pick the image bias: drop "
            "--overlap-moe-expert-parallel-comm."
        )
