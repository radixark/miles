"""Qwen4 multimodal provider with the shared Qwen vision tower and Next decoder."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from megatron.core.models.gpt import GPTModel

    from miles.utils.args.runtime import TrainerConfig


def check_multimodal_setup(args: "TrainerConfig") -> None:
    """PLE n-grams and QSA block selection both need the full packed sequence on each rank."""
    if args.backend.context_parallel_size > 1:
        raise ValueError("Qwen4 multimodal PLE and QSA require complete sequences. Use --context-parallel-size 1.")


def qwen4_mm_model_provider(
    pre_process: bool = True, post_process: bool = True, vp_stage: int | None = None, *, args: "TrainerConfig"
) -> "GPTModel":
    """Build Qwen4 with mRoPE and publish the PLE context for each batch."""
    check_multimodal_setup(args)

    # Defer Megatron and Transformer Engine imports until after the topology check.
    from miles_plugins.models.qwen3_5.model import build_qwen_mm_model
    from miles_plugins.models.qwen3_8_next.model_provider import _install_ple_context_hooks
    from miles_plugins.models.qwen3_8_next.qwen3_8_next import get_qwen3_8_next_spec

    model = build_qwen_mm_model(args, get_qwen3_8_next_spec, pre_process, post_process, vp_stage)
    _install_ple_context_hooks(model)
    return model
