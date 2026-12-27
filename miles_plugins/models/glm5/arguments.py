"""Select the raw DSA implementation before Megatron validates its config."""

from argparse import ArgumentParser, Namespace


MILES_DSA_SPEC = ("miles_plugins.models.glm5.glm5", "get_glm5_spec")
MEGATRON_DSA_SPEC = ("miles_plugins.models.glm5.megatron_spec", "get_dsa_spec")
KIMI_K31_DSA_SPEC = ("miles_plugins.models.kimi_k31", "get_kimi_k31_spec")


def add_dsa_arguments(parser: ArgumentParser) -> ArgumentParser:
    # Distinguish an omitted Megatron CP setting from an explicit incompatible choice.
    parser.set_defaults(cp_comm_type=None)
    group = parser.add_argument_group(title="deepseek-sparse-attention")
    group.add_argument(
        "--dsa-impl",
        choices=["miles", "megatron"],
        default="miles",
        help=(
            "Raw-mode DSA implementation for DeepSeek-V3.2, GLM-5/5.1/5.2, and Kimi-K3.1. "
            "'miles' uses the Miles DSA plugin; 'megatron' uses native Megatron DSA "
            "with --dsa-kernel-backend. Convert torch_dist checkpoints with the same selection. "
            "DeepSeek-V4 uses --dsv4-impl instead; bridge mode uses --dsa-attention-backend."
        ),
    )
    group.add_argument(
        "--miles-dsa-topk-backend",
        choices=["canonical", "torch", "flashinfer"],
        default="canonical",
        help=(
            "DSA indexer top-k backend for both raw DSA implementations. 'canonical' is the exact top-k with "
            "ties at the k-th score broken toward the smaller key, like the rollout's top-k, returned in "
            "ascending key order; native Megatron DSA runs it as its exact 'torch' top-k."
        ),
    )
    return parser


def normalize_dsa_args(args: Namespace, hf_config) -> None:
    """Map raw DSA plugin specs and HF indexer conventions to native Megatron."""
    if args.dsa_impl != "megatron":
        return
    if args.megatron_to_hf_mode != "raw":
        raise ValueError("--dsa-impl megatron requires --megatron-to-hf-mode raw")
    spec = tuple(args.spec or ())
    is_kimi_k31 = spec == KIMI_K31_DSA_SPEC
    if not is_kimi_k31 and spec not in (MILES_DSA_SPEC, MEGATRON_DSA_SPEC):
        raise ValueError("--dsa-impl megatron requires the shared DeepSeek-V3.2/GLM or Kimi-K3.1 DSA spec")
    if is_kimi_k31:
        if hf_config.model_type != "kimi_k31":
            raise ValueError(
                f"--dsa-impl megatron with the Kimi-K3.1 spec requires model_type='kimi_k31', got {hf_config.model_type!r}"
            )
    elif hf_config.model_type not in ("deepseek_v32", "glm_moe_dsa"):
        raise ValueError(f"--dsa-impl megatron does not support model_type={hf_config.model_type!r}")
    if getattr(args, "use_indexer_replay", False) or getattr(
        args, "use_rollout_indexer_replay", False
    ):  # config-access-exempt: conversion CLI configs omit replay flags
        raise ValueError("--dsa-impl megatron does not support --use-indexer-replay or --use-rollout-indexer-replay")
    if args.context_parallel_size > 1 and args.allgather_cp:
        raise ValueError(
            "--dsa-impl megatron uses zigzag CP token partitioning; remove --allgather-cp. "
            "Megatron's attention communication still uses --cp-comm-type allgather."
        )
    if args.cp_comm_type is None:
        args.cp_comm_type = ["allgather"]
    elif any(comm_type != "allgather" for comm_type in args.cp_comm_type):
        raise ValueError("--dsa-impl megatron requires --cp-comm-type allgather")

    args.experimental_attention_variant = "dsa"
    args.enable_experimental = True
    args.dsa_indexer_topk_backend = (
        "torch" if args.miles_dsa_topk_backend == "canonical" else args.miles_dsa_topk_backend
    )
    if is_kimi_k31:
        text_config = hf_config.text_config
        dsa_config = text_config.dsa_config
        if dsa_config is None:
            raise ValueError("--dsa-impl megatron for Kimi-K3.1 requires text_config.dsa_config")
        if dsa_config.get("index_topk_freq", 1) != 1:
            raise ValueError(
                f"Kimi-K3.1 DSA requires index_topk_freq=1, got {dsa_config.get('index_topk_freq')!r}"
            )
        if dsa_config.get("index_rope_dim", 0) != 0:
            raise ValueError(
                f"Kimi-K3.1 DSA requires index_rope_dim=0 (NoPE), got {dsa_config.get('index_rope_dim')!r}"
            )
        if dsa_config.get("index_k_norm_type", "layernorm") != "layernorm":
            raise ValueError(
                f"Kimi-K3.1 DSA requires index_k_norm_type='layernorm', got {dsa_config.get('index_k_norm_type')!r}"
            )
        args.spec = list(KIMI_K31_DSA_SPEC)
        args.dsa_indexer_n_heads = dsa_config["index_num_heads"]
        args.dsa_indexer_head_dim = dsa_config["index_head_dim"]
        args.dsa_indexer_topk = dsa_config["index_topk"]
        args.dsa_indexer_rope_interleaved = False
        args.indexer_rope_interleave = False
        args.dsa_indexer_topk_freq = 1
        args.dsa_indexer_skip_topk_offset = 0
        args.dsa_indexer_rotate_activation = False
        args.dsa_indexer_k_norm_epsilon = text_config.rms_norm_eps
        args.dsa_indexer_k_norm_fp32 = True
    else:
        args.spec = list(MEGATRON_DSA_SPEC)
        args.dsa_indexer_n_heads = hf_config.index_n_heads
        args.dsa_indexer_head_dim = hf_config.index_head_dim
        args.dsa_indexer_topk = hf_config.index_topk
        args.dsa_indexer_rope_interleaved = bool(
            getattr(hf_config, "indexer_rope_interleave", False)
        )  # config-access-exempt: HF indexer configurations may omit rotary interleaving
        args.indexer_rope_interleave = args.dsa_indexer_rope_interleaved
        args.dsa_indexer_topk_freq = (
            getattr(hf_config, "index_topk_freq", 1) or 1
        )  # config-access-exempt: HF indexer configurations may omit top-k frequency
        args.dsa_indexer_skip_topk_offset = (
            getattr(hf_config, "index_skip_topk_offset", 0) or 0
        )  # config-access-exempt: HF indexer configurations may omit the top-k skip offset
        # Match the existing raw indexer: no Hadamard rotation, fp32 key LayerNorm,
        # and no auxiliary indexer objective unless the user explicitly requests one.
        args.dsa_indexer_rotate_activation = False
        args.dsa_indexer_k_norm_epsilon = 1e-6
        args.dsa_indexer_k_norm_fp32 = True
    if args.dsa_indexer_loss_coeff is None:
        args.dsa_indexer_loss_coeff = 0.0
    if args.dsa_indexer_loss_coeff < 0:
        raise ValueError("--dsa-indexer-loss-coeff must be non-negative")
