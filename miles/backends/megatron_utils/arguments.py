import logging
import os

from megatron.core.tokenizers.utils.build_tokenizer import vocab_size_with_padding as _vocab_size_with_padding
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import parse_args, validate_args

from miles.utils.args.configs.custom_megatron_plugins import MOE_ROUTER_LOSS_ARGS
from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.deepseek_v4.arguments import is_dsv4_model, normalize_dsv4_args
from miles_plugins.models.glm5.arguments import normalize_dsa_args

__all__ = ["validate_args", "parse_args", "set_default_megatron_args"]

logger = logging.getLogger(__name__)


def _has_nvrx_async_ckpt_support() -> bool:
    """Whether the NVRx async-checkpoint backend Megatron would import is actually installed."""
    try:
        from megatron.training.utils import has_nvrx_checkpointing_async_support
    except ImportError:
        return False
    return bool(has_nvrx_checkpointing_async_support())


def set_default_megatron_args(args):
    if args.true_on_policy_mode:
        raise NotImplementedError(
            "--true-on-policy-mode is not supported on the megatron backend with this Megatron "
            "version; support lands in a follow-up PR. Use --train-backend fsdp for true-on-policy."
        )
    # Muon currently owns its sharding path, and Megatron's distributed optimizer
    # only supports Adam-family optimizers.
    args.use_distributed_optimizer = (
        args.optimizer is None or args.optimizer.lower() == "adam"
    ) and not args.debug_disable_optimizer
    # Multi-LoRA: per-slot LayerWise optimizers require plain DDP all-reduce.
    if args.multi_lora_n_adapters > 0:
        args.use_distributed_optimizer = False
    # TODO: maybe change this after megatron has good fp8 support
    args.bf16 = not args.fp16
    # placeholders
    if args.seq_length is None:
        args.seq_length = 4096
    args.max_position_embeddings = args.seq_length
    # Notice(Jiajun): new megatron has removed this argument and use dp_reshardable instead of fully_shard
    if os.getenv("DEPRECATED_MEGATRON_COMPATIBLE", "0") == "1":
        args.dist_ckpt_save_pre_mcore_014 = True
    # Before 20260819, radixark/Megatron-LM pick torch gemm for router, which is fp32 x fp32 ->
    # fp32, and 20260819 convert the default to TE gemm which is bf16 x bf16 -> fp32. Result show
    # the TE one increase log prob diff so manually set back
    args.moe_router_use_torch_mm = True
    # Since 20260819, Megatron defaults --async-strategy to "nvrx", which hard-requires
    # nvidia-resiliency-ext. That package is CUDA-only, so the ROCm images drop it and an
    # --async-save run would otherwise only discover the missing backend when the first
    # checkpoint is written. Fall back to Megatron's in-tree "mcore" saver instead.
    if (
        getattr(args, "async_save", False)
        and getattr(args, "async_strategy", None) == "nvrx"
        and not _has_nvrx_async_ckpt_support()
    ):
        logger.warning("nvidia-resiliency-ext is not installed, falling back to --async-strategy mcore.")
        args.async_strategy = "mcore"
    # compatible for megatron
    if args.rope_type is None:
        args.rope_type = "yarn" if args.multi_latent_attention else "rope"

    if args.vocab_size and not args.padded_vocab_size:
        args.padded_vocab_size = _vocab_size_with_padding(args.vocab_size, args)

    if not args.tokenizer_model and not args.tokenizer_type:
        logger.info("--tokenizer-model not set, use --hf-checkpoint as tokenizer model.")
        args.tokenizer_model = args.hf_checkpoint
        args.tokenizer_type = "HuggingFaceTokenizer"

    args.trust_remote_code = True

    if is_dsv4_model(args):
        normalize_dsv4_args(args)

    # Omitted router-loss flags are None so bridge mode keeps the Bridge provider's; the raw model takes Megatron's.
    if args.megatron_to_hf_mode != "bridge":
        for name in MOE_ROUTER_LOSS_ARGS:
            if getattr(args, name) is None:  # config-access-exempt: flags named in MOE_ROUTER_LOSS_ARGS
                setattr(args, name, getattr(TransformerConfig, name))  # config-access-exempt: as above

    if args.dsa_impl == "megatron":
        normalize_dsa_args(args, load_hf_config(args.hf_checkpoint))
    elif args.cp_comm_type is None:
        args.cp_comm_type = ["p2p"]

    return args
