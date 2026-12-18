"""Backend selection and checkpoint writing for Megatron HF exports."""

import logging
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import torch
from megatron.core.distributed import DistributedDataParallel as DDP

from miles.backends.megatron_utils.lora.bridge_adapter_slots import BridgeAdapterSlots
from miles.backends.megatron_utils.lora.checkpoint import single_lora_parametrization
from miles.backends.megatron_utils.lora.native.checkpoint import NativeAdapterSlots
from miles.backends.megatron_utils.lora.native.merge import merge_lora_into_weights
from miles.backends.megatron_utils.lora.utils import is_lora_model
from miles.backends.megatron_utils.named_weights import named_params_and_buffers
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import write_peft_export, write_sampler_export
from miles.backends.training_utils.checkpoint.adapter.adapter_exports import has_plain_peft_form
from miles.backends.training_utils.checkpoint.io import write_checkpoint_dir
from miles.backends.training_utils.parallel import get_parallel_state
from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER
from miles.utils.megatron_bridge_utils import load_auto_bridge, patch_megatron_model

logger = logging.getLogger(__name__)


@cache
def _get_hf_bridge(hf_checkpoint: str):
    return load_auto_bridge(hf_checkpoint)


def save_hf_model(
    args,
    rollout_id: int,
    model: Sequence[DDP],
    *,
    publisher: SnapshotPublisher,
    adapter_slots: BridgeAdapterSlots | NativeAdapterSlots | None,
    path: str | Path | None = None,
    raise_on_error: bool = False,
) -> bool:
    """Collectively write an HF model, with an additional HF adapter for LoRA.

    Writes a ``.complete`` marker after all ranks finish. Export errors are logged
    and return False unless ``raise_on_error`` is set.
    """
    should_log = get_parallel_state().effective_dp_cp.rank == 0 and get_parallel_state().tp.rank == 0
    # Only periodic saves must stay out of the directory owned by eval.
    protected_paths = (args.eval_hf_dir,) if path is None else ()
    path = Path(path if path is not None else args.save_hf.format(rollout_id=rollout_id))

    is_lora = is_lora_model(model)
    parametrization = None

    def write_weights(checkpoint_dir: Path):
        nonlocal parametrization
        if args.megatron_to_hf_mode == "raw":
            weights = dict(named_params_and_buffers(args, model, convert_to_global_name=True))
            publisher.write_model(
                checkpoint_dir,
                weights=merge_lora_into_weights(model, weights) if is_lora else weights,
                hf_checkpoint=args.hf_checkpoint,
                revision=args.hf_checkpoint_revision,
            )
        else:
            bridge = _get_hf_bridge(args.hf_checkpoint)
            with patch_megatron_model(model):
                bridge.save_hf_pretrained(model, path=checkpoint_dir)
            torch.distributed.barrier(group=get_gloo_group())
            missing_weights = [False]
            if torch.distributed.get_rank() == 0:
                missing_weights[0] = not any(checkpoint_dir.glob("*.safetensors")) and not any(
                    checkpoint_dir.glob("*.bin")
                )
            torch.distributed.broadcast_object_list(missing_weights, src=0, group=get_gloo_group())
            if missing_weights[0]:
                raise RuntimeError(
                    f"HF export to {path} produced no weight files — the megatron "
                    f"bridge likely has no mapping for this model architecture."
                )
        if is_lora:
            assert adapter_slots is not None, "a LoRA export needs the model's adapter slots"
            parametrization = single_lora_parametrization(adapter_slots, args)

    def write_adapter(checkpoint_dir: Path):
        assert adapter_slots is not None and parametrization is not None
        # native keeps sglang's stacked expert layout; a fused module whose components have their own A has no
        # PEFT name, and sglang's names, as main wrote, do
        write_export = (
            write_sampler_export
            if adapter_slots.bf16_adapter_key_style == "sampler"
            or not has_plain_peft_form(parametrization, adapter_slots.targets)
            else write_peft_export
        )
        write_export(
            checkpoint_dir / "adapter",
            adapter_slots,
            0,
            parametrization,
            adapter_slots.targets,
            lora_dropout=args.lora_dropout,
        )

    if should_log:
        logger.info(f"Saving model in HuggingFace format to {path}")
    try:
        write_checkpoint_dir(
            path,
            write_weights,
            write_adapter=write_adapter if is_lora else None,
            completion_marker=HF_EXPORT_COMPLETE_MARKER,
            protected_paths=protected_paths,
        )
    except Exception as e:
        if raise_on_error:
            raise
        if should_log:
            logger.error(f"Failed to save HuggingFace format: {e}")
        return False
    if should_log:
        logger.info(f"Successfully saved HuggingFace model to {path}")
    return True
