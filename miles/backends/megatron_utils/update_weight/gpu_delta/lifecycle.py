"""Megatron actor lifecycle hooks for GPU-delta checkpoints, restore, and eval snapshots."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from miles.backends.training_utils.weight_update.protocols.gpu_delta.eval import (
    uses_gpu_delta_eval,
    write_eval_snapshot,
)


def is_gpu_delta_mode(args) -> bool:
    return getattr(
        args, "update_weight_transfer_mode", None
    ) == "gpu-delta" and not getattr(  # config-access-exempt: lightweight test stubs may omit unrelated transfer-mode fields
        args, "colocate", False
    )  # config-access-exempt: lightweight test stubs may omit unrelated colocate flag


def needs_hf_snapshot_publisher(args) -> bool:
    """Dedicated GPU-delta eval exports publications directly unless --save-hf also needs HF shards."""
    return not (uses_gpu_delta_eval(args) and args.save_hf is None)


def update_weights_kwargs(actor) -> dict:
    return {"rollout_id": actor._last_rollout_id} if is_gpu_delta_mode(actor.args) else {}


def _allocations(args):
    # Keep persistent codec and recovery allocations outside the offloaded model allocator.
    if not args.offload_train:
        return nullcontext()
    from torch_memory_saver import torch_memory_saver

    return torch_memory_saver.disable()


def _initialized_protocol(updater):
    updater.protocol.initialize_export(updater.parallel_state, updater._hf_weight_iterator.placement)
    return updater.protocol, updater._iter_base_buckets


def restore_checkpoint(actor, ckpt_load_config, load_output, indep_dp_info) -> None:
    updater = getattr(
        actor, "weight_updater", None
    )  # config-access-exempt: lightweight actor stubs may omit weight_updater
    if (
        updater is None
        or not is_gpu_delta_mode(actor.args)
        or ckpt_load_config.load is None
        or load_output.start_rollout_id != load_output.loaded_rollout_id + 1
    ):
        return
    from megatron.training.checkpointing import get_checkpoint_name

    # Use the iteration Megatron actually restored, before the trainer can take another step.
    checkpoint_dir = get_checkpoint_name(ckpt_load_config.load, load_output.loaded_rollout_id, return_base_dir=True)
    with _allocations(actor.args), torch.no_grad():
        protocol, iter_buckets = _initialized_protocol(updater)
        protocol.restore_checkpoint(
            checkpoint_dir,
            load_output.loaded_rollout_id,
            iter_buckets,
            publish_eval_stream=indep_dp_info.alive_rank == 0,
        )


def prepare_checkpoint(actor, rollout_id: int) -> None:
    updater = getattr(
        actor, "weight_updater", None
    )  # config-access-exempt: lightweight actor stubs may omit weight_updater
    if actor.role != "actor" or updater is None or not is_gpu_delta_mode(actor.args):
        return
    from megatron.training.checkpointing import get_checkpoint_name

    checkpoint_dir = get_checkpoint_name(actor.args.backend.save, rollout_id, return_base_dir=True)
    with _allocations(actor.args), torch.no_grad():
        protocol, iter_buckets = _initialized_protocol(updater)
        protocol.prepare_checkpoint(checkpoint_dir, rollout_id, actor._get_actor_weight_version(), iter_buckets)


def export_hf_eval_snapshot(actor, rollout_id: int) -> None:
    # Dedicated eval pins --save-hf only without --eval-hf-dir.
    if not (uses_gpu_delta_eval(actor.args) and actor.args.eval_hf_dir is None):
        return
    with _allocations(actor.args), torch.no_grad():
        protocol, iter_buckets = _initialized_protocol(actor.weight_updater)
        protocol.export_snapshot(
            actor.args.save_hf.format(rollout_id=rollout_id),
            rollout_id,
            actor._get_actor_weight_version(),
            iter_buckets,
            in_hf_export=True,
        )


def finalize_checkpoint(actor) -> None:
    updater = getattr(
        actor, "weight_updater", None
    )  # config-access-exempt: lightweight actor stubs may omit weight_updater
    if updater is not None and is_gpu_delta_mode(actor.args):
        updater.protocol.finalize_checkpoint()


def export_eval_snapshot(actor, rollout_id: int, path: str) -> bool:
    """Export an immutable publication for dedicated GPU-delta eval; return False to fall back to HF."""
    if not uses_gpu_delta_eval(actor.args):
        return False
    # EvalDispatcher onloads the trainer first.
    with _allocations(actor.args), torch.no_grad():
        protocol, iter_buckets = _initialized_protocol(actor.weight_updater)
        write_eval_snapshot(
            lambda directory: protocol.export_snapshot(
                directory, rollout_id, actor._get_actor_weight_version(), iter_buckets
            ),
            path,
        )
    return True
