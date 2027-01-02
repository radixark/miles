from __future__ import annotations

import json
import logging
import re
import shutil
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful

from miles.backends.training_utils.checkpoint.pending_save import PendingSave
from miles.backends.training_utils.checkpoint.tracker import (
    CHECKPOINT_TRACKER_FILENAME,
    find_tracked_checkpoint,
    read_checkpoint_tracker_iteration,
)
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.distributed_utils import RanksFailedError, agree_on_failure_context, raise_if_any_rank_failed
from miles.utils.file_utils import atomic_torch_save, atomic_write_text

logger = logging.getLogger(__name__)

# keys of dcp_states in save(); one async gloo group each
DCP_DIRNAMES = ("model", "optimizer", "lr_scheduler")

_STEP_PREFIX = "iter_"
_STEP_DIGITS = 7
_INTERRUPTED_SUFFIX = ".interrupted-"
_INTERRUPTED_RE = re.compile(
    rf"\.{re.escape(_STEP_PREFIX)}[0-9]{{{_STEP_DIGITS},}}{re.escape(_INTERRUPTED_SUFFIX)}[0-9]+"
)


class ModelState(Stateful):
    """Wrapper for model state only."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        model_state_dict, _ = get_state_dict(self.model, optimizers=[])
        return {"model": model_state_dict}

    def load_state_dict(self, state_dict):
        set_state_dict(self.model, optimizers=[], model_state_dict=state_dict["model"], optim_state_dict=None)


class OptimizerState(Stateful):
    """Wrapper for optimizer state only."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def state_dict(self):
        _, optimizer_state_dict = get_state_dict(self.model, optimizers=self.optimizer)
        return {"optim": optimizer_state_dict}

    def load_state_dict(self, state_dict):
        set_state_dict(
            self.model, optimizers=self.optimizer, model_state_dict=None, optim_state_dict=state_dict["optim"]
        )


class LRSchedulerState(Stateful):
    """Wrapper for LR scheduler state only."""

    def __init__(self, lr_scheduler):
        self.lr_scheduler = lr_scheduler

    def state_dict(self):
        return {"lr_scheduler": self.lr_scheduler.state_dict()}

    def load_state_dict(self, state_dict):
        self.lr_scheduler.load_state_dict(state_dict["lr_scheduler"])


def _read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse checkpoint metadata at {path}")
        return {}


def _write_checkpoint_metadata(path: Path, metadata: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(metadata, indent=2, sort_keys=True))


def _has_dcp_checkpoint(directory: Path) -> bool:
    # DCP writes `.metadata` last
    return (directory / ".metadata").exists()


def _rng_path(checkpoint_dir: Path, rank: int) -> Path:
    return checkpoint_dir / f"rng_rank{rank:05d}.pt"


def _load_rng_state(checkpoint_dir: Path) -> dict[str, Any] | None:
    rank_path = _rng_path(checkpoint_dir, dist.get_rank())
    if rank_path.exists():
        return torch.load(rank_path, map_location="cpu")
    # older checkpoints: rank 0's rng.pt only
    legacy_path = checkpoint_dir / "rng.pt"
    if legacy_path.exists():
        return torch.load(legacy_path, map_location="cpu")
    logger.warning(f"[FSDP] {rank_path} not found; this rank resumes with a fresh RNG state")
    return None


def load(actor: Any) -> dict[str, Any] | None:
    """Load checkpoint from disk.

    Loads model weights and optionally optimizer state from separate directories.
    This allows loading weights without optimizer or deleting optimizer before loading.
    """
    load_root = actor.args.backend.load
    if load_root is None:
        return None

    root_path = Path(load_root).expanduser()
    if not root_path.exists():
        if actor.args.backend.ckpt_step is not None:
            raise FileNotFoundError(
                f"[FSDP] --load {root_path} does not exist, but --ckpt-step selects step {actor.args.backend.ckpt_step}"
            )
        logger.info(f"[FSDP] Checkpoint directory {root_path} not found; skipping load.")
        return None

    tracked = find_tracked_checkpoint(root_path, iteration=actor.args.backend.ckpt_step)
    if tracked is None:
        logger.info(f"[FSDP] No tracker file in {root_path}; skipping load.")
        return None
    if tracked.iteration is None:
        raise ValueError(
            f"[FSDP] {root_path} holds a Megatron release checkpoint; "
            "FSDP loads only iter_NNNNNNN steps it saved itself"
        )
    target_step = tracked.iteration
    checkpoint_dir = tracked.directory
    model_dir = checkpoint_dir / "model"
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"

    if not model_dir.exists():
        raise FileNotFoundError(
            f"[FSDP] {model_dir} does not exist, but the tracker or --ckpt-step names step {target_step}"
        )

    # Load model weights (always)
    if SNAPSHOT_TESTING_ENABLED:
        ConfigSnapshotDumper.dump(
            stage="checkpoint_load", config={"args": actor.args, "load": str(checkpoint_dir), "format": "fsdp"}
        )
    model_state = ModelState(actor.model)
    state_dict = {"model_state": model_state}

    dcp.load(state_dict=state_dict, checkpoint_id=str(model_dir))
    logger.info(f"[FSDP] Loaded model from {model_dir}")

    # Load optimizer state (optional)
    load_optimizer = not actor.args.backend.no_load_optim and hasattr(
        actor, "optimizer"
    )  # config-access-exempt: optimizer is absent when the actor has no training state
    if load_optimizer and _has_dcp_checkpoint(optimizer_dir):
        optimizer_state = OptimizerState(actor.model, actor.optimizer)
        optim_state_dict = {"optim_state": optimizer_state}
        dcp.load(state_dict=optim_state_dict, checkpoint_id=str(optimizer_dir))
        logger.info(f"[FSDP] Loaded optimizer from {optimizer_dir}")
    elif load_optimizer:
        logger.info(f"[FSDP] Optimizer checkpoint not found at {optimizer_dir}, skipping optimizer load.")

    # Load LR scheduler state (optional)
    load_lr_scheduler = hasattr(actor, "lr_scheduler") and _has_dcp_checkpoint(
        lr_scheduler_dir
    )  # config-access-exempt: lr_scheduler is absent when the actor has no training state
    if load_lr_scheduler:
        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        lr_scheduler_state_dict = {"lr_scheduler_state": lr_scheduler_state}
        dcp.load(state_dict=lr_scheduler_state_dict, checkpoint_id=str(lr_scheduler_dir))
        logger.info(f"[FSDP] Loaded LR scheduler from {lr_scheduler_dir}")
    elif hasattr(
        actor, "lr_scheduler"
    ):  # config-access-exempt: lr_scheduler is absent when the actor has no training state
        logger.info(f"[FSDP] LR scheduler checkpoint not found at {lr_scheduler_dir}, skipping LR scheduler load.")

    rng_state = None if actor.args.backend.no_load_rng else _load_rng_state(checkpoint_dir)
    metadata = _read_checkpoint_metadata(checkpoint_dir / "meta.json")

    return {
        "rng": rng_state,
        "metadata": metadata,
        "iteration": target_step,
    }


def finalize_load(actor: Any, checkpoint_payload: dict[str, Any] | None) -> None:
    if checkpoint_payload is None:
        dist.barrier()
        return

    if checkpoint_payload.get("rng") is not None and not actor.args.backend.no_load_rng:
        rng_state = checkpoint_payload["rng"]
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and "cuda" in rng_state:
            torch.cuda.set_rng_state_all(rng_state["cuda"])

    metadata = checkpoint_payload.get("metadata") or {}
    iteration = checkpoint_payload.get("iteration")
    if metadata:
        actor.global_step = int(metadata.get("global_step", actor.global_step))
        actor.micro_step = int(metadata.get("micro_step", actor.micro_step))
        next_rollout = metadata.get("next_rollout_id")
        if next_rollout is not None:
            actor.args.start_rollout_id = next_rollout
    elif iteration is not None:
        if actor.args.start_rollout_id is None:
            actor.args.start_rollout_id = iteration

    torch.cuda.synchronize()
    dist.barrier()


def _prune_interrupted_checkpoints(base_dir: Path) -> None:
    try:
        entries = list(base_dir.iterdir())
    except OSError as exc:
        logger.warning(f"[FSDP] Could not list checkpoints in {base_dir}: {exc}")
        return

    for old in entries:
        try:
            if _INTERRUPTED_RE.fullmatch(old.name) and not old.is_symlink() and old.is_dir():
                shutil.rmtree(old)
        except OSError as exc:
            logger.warning(f"[FSDP] Could not prune interrupted checkpoint {old}: {exc}")


def save(
    actor: Any,
    iteration: int,
    *,
    save_root: str | Path,
    async_save_groups: dict[str, dist.ProcessGroup] | None = None,
) -> PendingSave | None:
    """Save checkpoint to disk, under ``save_root``.

    Saves model weights and optimizer state to separate directories.
    This allows loading weights without optimizer or deleting optimizer before loading.
    With ``async_save_groups`` (one gloo group per DCP directory: each background write runs its collectives on its
    own thread), the DCP state is staged to host memory and written in the background; the returned ``PendingSave``
    writes the RNG states, ``meta.json`` and the tracker once those writes finish.
    """
    torch.cuda.synchronize()

    base_dir = Path(save_root).expanduser()
    step_id = iteration + 1
    checkpoint_dir = base_dir / f"{_STEP_PREFIX}{step_id:0{_STEP_DIGITS}d}"

    save_optim_and_scheduler = not actor.args.backend.no_save_optim
    save_optimizer = (
        save_optim_and_scheduler and hasattr(actor, "optimizer") and actor.optimizer is not None
    )  # config-access-exempt: optimizer is absent when the actor has no training state
    save_lr_scheduler = (
        save_optim_and_scheduler and hasattr(actor, "lr_scheduler") and actor.lr_scheduler is not None
    )  # config-access-exempt: lr_scheduler is absent when the actor has no training state

    dcp_states = {"model": {"model_state": ModelState(actor.model)}}
    if save_optimizer:
        dcp_states["optimizer"] = {"optim_state": OptimizerState(actor.model, actor.optimizer)}
    if save_lr_scheduler:
        dcp_states["lr_scheduler"] = {"lr_scheduler_state": LRSchedulerState(actor.lr_scheduler)}
    # a state missing from DCP_DIRNAMES has no async group: fail on every save, not only async ones
    assert set(dcp_states) <= set(DCP_DIRNAMES), f"add {set(dcp_states) - set(DCP_DIRNAMES)} to DCP_DIRNAMES"

    with agree_on_failure_context(context="creating FSDP checkpoint directories"):
        if dist.get_rank() == 0:
            # Pruning is best-effort, but the retry must start with a clean directory.
            if checkpoint_dir.is_dir() and step_id > (read_checkpoint_tracker_iteration(base_dir) or 0):
                _prune_interrupted_checkpoints(base_dir)
                stale = checkpoint_dir.rename(
                    base_dir / f".{checkpoint_dir.name}{_INTERRUPTED_SUFFIX}{time.time_ns()}"
                )
                logger.warning(f"[FSDP] Moved unpublished checkpoint to {stale} before retrying")
            checkpoint_dir.mkdir(parents=True)
            for dirname in dcp_states:
                (checkpoint_dir / dirname).mkdir()

    # read now: training goes on while an async save is written
    publish = partial(
        _publish_step,
        base_dir=base_dir,
        checkpoint_dir=checkpoint_dir,
        # rng state differs per rank
        rng_state={"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
        metadata={
            "iteration": step_id,
            "rollout_id": iteration,
            "next_rollout_id": iteration + 1,
            "global_step": actor.global_step,
            "micro_step": actor.micro_step,
            "world_size": dist.get_world_size(),
            "timestamp": time.time(),
        },
    )
    if async_save_groups is None:
        try:
            for dirname, state in dcp_states.items():
                error = None
                try:
                    dcp.save(state, checkpoint_id=str(checkpoint_dir / dirname))
                except (Exception, dcp.CheckpointException) as exc:
                    error = exc
                raise_if_any_rank_failed(error, context=f"saving FSDP {dirname}")
        except RanksFailedError:
            # Only clean up after all writers agreed to stop.
            if dist.get_rank() == 0:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)
            raise
        publish()
        return None
    futures = [
        dcp.async_save(state, checkpoint_id=str(checkpoint_dir / dirname), process_group=async_save_groups[dirname])
        for dirname, state in dcp_states.items()
    ]
    return PendingSave(futures=futures, publish=publish)


def _publish_step(
    *, base_dir: Path, checkpoint_dir: Path, rng_state: dict[str, Any], metadata: dict[str, Any]
) -> None:
    with agree_on_failure_context(context="writing FSDP RNG states"):
        atomic_torch_save(_rng_path(checkpoint_dir, dist.get_rank()), rng_state)

    with agree_on_failure_context(context="publishing FSDP checkpoint"):
        if dist.get_rank() == 0:
            _write_checkpoint_metadata(checkpoint_dir / "meta.json", metadata)
            atomic_write_text(base_dir / CHECKPOINT_TRACKER_FILENAME, str(metadata["iteration"]))
            logger.info(f"[FSDP] Saved checkpoint to {checkpoint_dir}")
