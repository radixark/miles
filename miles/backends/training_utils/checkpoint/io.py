"""Checkpoint directory writes with completion metadata and failure cleanup."""

# TODO: isolate checkpoint IO failures in Tinker; they still terminate the trainer cell.

import logging
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import torch.distributed as dist
from safetensors import SafetensorError

from miles.utils.distributed_utils import get_gloo_group
from miles.utils.file_utils import resolve_checkpoint_destination

logger = logging.getLogger(__name__)

# safetensors reports filesystem failures from its Rust writer as SafetensorError.
_WRITE_ERRORS = (OSError, SafetensorError)


class CheckpointWriteError(RuntimeError):
    """The destination failed at a point where all ranks can safely resume training."""


def write_checkpoint_dir(
    path: str | Path,
    write_shards: Callable[[Path], None],
    *,
    write_adapter: Callable[[Path], None] | None = None,
    overwrite: bool = True,
    completion_marker: str | None = None,
    protected_paths: Sequence[str | Path | None] = (),
) -> None:
    """Replace a checkpoint; callers must exclude concurrent readers.

    All ranks must call and finish weight collectives before raising local write errors.
    """
    checkpoint_dir = Path(path)
    distributed = dist.is_initialized()
    is_rank0 = not distributed or dist.get_rank() == 0
    prepare_error = [None]
    if is_rank0:
        try:
            target = resolve_checkpoint_destination(path)
            for source in protected_paths:
                if source is None:
                    continue
                protected = Path(source).expanduser().resolve()
                if protected.is_relative_to(target) or target.is_relative_to(protected):
                    raise ValueError(f"Checkpoint destination {target} overlaps protected checkpoint {protected}")
            if checkpoint_dir.exists():
                if not overwrite:
                    raise FileExistsError(f"checkpoint {checkpoint_dir} already exists")
                if completion_marker is not None and not (checkpoint_dir / completion_marker).is_file():
                    if any(checkpoint_dir.iterdir()):
                        raise ValueError(f"Refusing to overwrite nonempty {target} without {completion_marker}")
                shutil.rmtree(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True)
        except Exception as exc:
            prepare_error[0] = exc
    if distributed:
        dist.broadcast_object_list(prepare_error, src=0, group=get_gloo_group())
    if prepare_error[0] is not None:
        if completion_marker is not None:
            raise CheckpointWriteError(str(prepare_error[0])) from prepare_error[0]
        raise prepare_error[0]

    # A node-local mkdir failure must reach every rank before anyone starts gathering weights.
    error = _run_checkpoint_phase(lambda: checkpoint_dir.mkdir(parents=True, exist_ok=True))
    if error is None:
        error = _run_checkpoint_phase(lambda: write_shards(checkpoint_dir))
    # An adapter gathers tensors too. Do not enter its collectives while a peer reports a model write failure.
    if error is None and write_adapter is not None:
        error = _run_checkpoint_phase(lambda: write_adapter(checkpoint_dir))
    try:
        if error is not None:
            raise error
        if is_rank0:
            if completion_marker is not None:
                (checkpoint_dir / completion_marker).touch()
    except Exception as exc:
        if is_rank0:
            try:
                shutil.rmtree(checkpoint_dir)
            except OSError:
                logger.exception(f"Failed to clean up checkpoint {checkpoint_dir}")
        if completion_marker is not None and isinstance(exc, _WRITE_ERRORS):
            raise CheckpointWriteError(str(exc)) from exc
        raise


def _run_checkpoint_phase(action: Callable[[], None]) -> Exception | None:
    local_error = None
    try:
        action()
    except Exception as exc:
        local_error = exc
    if not dist.is_initialized():
        return local_error

    # A failed collective must propagate without cleaning up files that peers may still be writing.
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(
        errors,
        (
            (isinstance(local_error, _WRITE_ERRORS), f"{type(local_error).__name__}: {local_error}")
            if local_error is not None
            else None
        ),
        group=get_gloo_group(),
    )
    if local_error is not None:
        return local_error
    if any(errors):
        failures = "; ".join(f"rank {rank}: {error[1]}" for rank, error in enumerate(errors) if error is not None)
        error_type = CheckpointWriteError if all(error[0] for error in errors if error is not None) else RuntimeError
        return error_type(f"Checkpoint write failed: {failures}")
    return None
