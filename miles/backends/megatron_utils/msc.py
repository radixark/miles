"""Megatron-specific checks for Multi-Storage Client (MSC) checkpoint paths.

Megatron reads and writes ``msc://`` checkpoints only with ``--enable-msc``, and only in a process where
``MultiStorageClientFeature`` is on. Miles' own checkpoint files (rollout state, events, HF export, LoRA)
still go through ``pathlib``, so an ``msc://`` save or resume would split one checkpoint between object
storage and a local ``./msc:/...`` directory; those are rejected at launch.
"""

import re
from pathlib import Path

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.backends.training_utils.checkpoint.tracker import find_tracked_checkpoint
from miles.utils.msc_utils import is_msc_path, storage_is_dir


def require_enable_msc(flag: str, path: str | None, args) -> None:
    """An ``msc://`` path Megatron would read without ``--enable-msc`` finds no checkpoint and starts
    from random weights."""
    if is_msc_path(path) and not args.enable_msc:
        raise ValueError(
            f"{flag} {path} is an msc:// path, which Megatron reads only with --enable-msc; "
            "without it Megatron finds no checkpoint and starts from random weights."
        )


def validate_msc_checkpoint_args(args) -> None:
    """Reject ``msc://`` checkpoint paths that Megatron or Miles would not read or write through MSC, for
    every trainer after its ``--megatron-config`` and ``--critic-load`` / ``--critic-save`` overrides."""
    for trainer in resolve_megatron_config(args, base_args={}).trainers:
        name = f"trainer {trainer.trainer_id!r}"
        load = trainer.overrides.get("load", args.load)
        if is_msc_path(load):
            raise ValueError(
                f"{name} loads {load}: resuming from an msc:// checkpoint is not supported yet, because the "
                "rollout state is restored from a local path; use --ref-load for an msc:// initial checkpoint."
            )
        for field, default in (("save", args.save), ("save_hf", args.save_hf)):
            path = trainer.overrides.get(field, default)
            if is_msc_path(path):
                raise ValueError(
                    f"{name} has {field} {path}: saving to msc:// is not supported yet, because Miles writes "
                    "the rollout state, events and HF/LoRA exports through local paths, so the checkpoint "
                    "would be split between object storage and a local ./msc:/... directory."
                )
        ref_load = trainer.overrides.get("ref_load", args.ref_load)
        if not is_msc_path(ref_load):
            continue
        require_enable_msc(f"{name} ref_load", ref_load, args)
        if re.fullmatch(r"iter_\d{7}", ref_load.rstrip("/").rsplit("/", 1)[-1]):
            raise ValueError(
                f"{name} ref_load {ref_load} is a single iteration directory: Megatron looks for the tracker "
                "inside it, finds none and starts from random weights. Pass the checkpoint directory that holds "
                "it, and --ref-ckpt-step to select the step."
            )
        selected = find_tracked_checkpoint(ref_load, iteration=args.ref_ckpt_step)
        if selected is None:
            reject_msc_hf_checkpoint(f"{name} ref_load", ref_load)
        elif not storage_is_dir(selected.directory):
            raise FileNotFoundError(
                f"{name} reference checkpoint {selected.directory} does not exist. "
                "Check --ref-ckpt-step and the checkpoint tracker."
            )


def reject_msc_hf_checkpoint(flag: str, path: str | Path) -> None:
    """Only Megatron reads ``msc://``; the HF loaders (``AutoBridge.from_hf_pretrained``, the raw HF
    loader) would fail on the URL inside the trainer worker."""
    if is_msc_path(path):
        raise ValueError(
            f"{flag} {path} is an msc:// path but not a Megatron checkpoint (no "
            "latest_checkpointed_iteration.txt or iter_XXXXXXX directory); only Megatron torch_dist "
            "checkpoints are read from msc://, so an HF checkpoint must be on a local path."
        )


def enable_megatron_msc(args) -> None:
    """Turn Megatron's MSC checkpoint I/O on in this process when ``--enable-msc`` is set.

    Megatron enables it inside ``parse_args``, which runs only in the driver; trainer workers
    receive the parsed args and must enable it themselves.
    """
    if not args.enable_msc:
        return
    # Imported here: the driver imports this module while parsing arguments, before Megatron is needed.
    from megatron.core.msc_utils import MultiStorageClientFeature

    MultiStorageClientFeature.enable()
    if not MultiStorageClientFeature.is_enabled():
        raise RuntimeError("--enable-msc is set but multi-storage-client is not available in this trainer worker")


def assert_megatron_msc_enabled(load_path: str | Path) -> None:
    """Before Megatron reads ``load_path``: an ``msc://`` path it cannot see would start from random weights."""
    if not is_msc_path(load_path):
        return
    # Imported here: the driver imports this module while parsing arguments, before Megatron is needed.
    from megatron.core.msc_utils import MultiStorageClientFeature

    if not MultiStorageClientFeature.is_enabled():
        raise RuntimeError(
            f"{load_path} is an msc:// checkpoint but Megatron's MSC support is off in this process; "
            "pass --enable-msc."
        )
