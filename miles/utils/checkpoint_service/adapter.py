"""Single-LoRA RL checkpoints use a committed adapter link locally and a plain directory remotely."""

from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path

from miles.backends.training_utils.checkpoint.adapter.adapter_dir import TRAINING_STATE_FILENAME, read_training_state
from miles.backends.training_utils.checkpoint.adapter.adapter_state import ADAPTER_STATE_DIRNAME, adapter_shard_sizes
from miles.backends.training_utils.checkpoint.adapter.commit import resolve_adapter_dir
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    PARAMETRIZATION_FILENAME,
    read_parametrization,
)


def local_base_paths(args: Namespace) -> Iterator[tuple[str, Path]]:
    """Megatron can initialize from the reference or HF weights when --load has no checkpoint."""
    for flag, path in (("--load", args.load), ("--ref-load", args.ref_load), ("--hf-checkpoint", args.hf_checkpoint)):
        if path and "://" not in path:
            yield flag, Path(path).resolve()


def adapter_path(root: Path, step: int) -> Path:
    return root / f"iter_{step:07d}" / "adapter"


def is_adapter_checkpoint(root: Path, step: int, files: list[dict]) -> bool:
    """The inventory still identifies an adapter after its public link disappears."""
    adapter = adapter_path(root, step)
    hidden = f"{adapter.parent.name}/.adapter."
    return adapter.is_symlink() or adapter.is_dir() or any(entry["path"].startswith(hidden) for entry in files)


def _resolve_adapter_storage(
    root: Path, step: int, files: list[dict], *, downloaded: bool = False, require_rollout: bool = True
) -> Path:
    adapter = adapter_path(root, step)
    physical = adapter
    if adapter.is_symlink():
        committed = resolve_adapter_dir(adapter.parent, adapter.name, tenant=None)
        if committed is None or committed.path.is_symlink():
            raise ValueError(f"{adapter} does not point to a committed adapter directory")
        physical = committed.path
    prefix = physical.relative_to(root).as_posix() + "/"
    members = {
        entry["path"].removeprefix(prefix): entry["size"] for entry in files if entry["path"].startswith(prefix)
    }
    required = {TRAINING_STATE_FILENAME, PARAMETRIZATION_FILENAME, f"{ADAPTER_STATE_DIRNAME}/.metadata"}
    if missing := required - members.keys():
        raise ValueError(f"Step {step} is missing LoRA checkpoint files for {adapter}: {sorted(missing)}")
    # Check the writer's index before publishing either manifest. Never unpickle remote metadata on the driver.
    if not downloaded:
        for shard, size in adapter_shard_sizes(physical).items():
            if members.get(f"{ADAPTER_STATE_DIRNAME}/{shard}", -1) < size:
                raise ValueError(f"Step {step} has a missing or truncated adapter shard {shard} in {adapter}")
    if require_rollout:
        from miles.ray.rollout.rollout_executor import rollout_executor_state_path

        snapshot = rollout_executor_state_path(Path(), rollout_id=step).as_posix()
        if not any(entry["path"] == snapshot and entry["size"] > 0 for entry in files):
            raise ValueError(f"Step {step} is missing its rollout executor snapshot {snapshot}")
    # Use the trainer's parser before a damaged local file gets a new remote checksum.
    try:
        read_parametrization(physical)
    except (AssertionError, AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Malformed adapter parametrization in {adapter}: {error}") from error
    state = read_training_state(physical)
    if not isinstance(state, dict) or state.get("iteration") != step:
        raise ValueError(f"The training state of {adapter} does not match checkpoint step {step}")
    if type(state.get("first_rollout")) is not int:
        raise ValueError(f"Missing or invalid first_rollout in the training state of {adapter}")
    if "lr_scheduler" in state and any(type(state.get(key)) is not int for key in ("step", "steps_per_rollout")):
        raise ValueError(f"Missing or invalid TorchTitan schedule in the training state of {adapter}")
    return physical


def validate_adapter_critic(step: int, files: dict, *, advantage_estimator: str) -> None:
    if advantage_estimator == "ppo" and not files.get("critic_save"):
        raise ValueError(f"LoRA step {step} has no paired critic. Resume PPO from a step that saved both models.")


def resolve_rl_adapter(root: Path, step: int, files: list[dict], *, downloaded: bool = False) -> Path:
    """Keep the public name: the rollout loader recognizes iter_N/adapter and reads rollout/N beside iter_N."""
    _resolve_adapter_storage(root, step, files, downloaded=downloaded)
    return adapter_path(root, step)


def iter_upload_files(
    root: Path, step: int, files: list[dict], *, require_rollout: bool = True
) -> Iterator[tuple[dict, Path]]:
    """Pair remote entries with the original files. Never upload through a mutable link."""
    adapter = adapter_path(root, step)
    if not is_adapter_checkpoint(root, step, files):
        for entry in files:
            yield entry, root / entry["path"]
        return

    physical = _resolve_adapter_storage(root, step, files, require_rollout=require_rollout)
    hidden = f"{adapter.parent.name}/.adapter."
    for entry in files:
        path = root / entry["path"]
        if path.is_relative_to(physical):
            public = adapter / path.relative_to(physical)
            yield {**entry, "path": public.relative_to(root).as_posix()}, path
        elif not entry["path"].startswith(hidden):
            yield entry, path
