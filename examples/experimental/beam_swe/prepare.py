"""Freeze a local Harbor SWE-Gym Lite task split and emit Miles prompt data.

This is offline preparation, not an environment or oracle validation. Run with
``python -m examples.experimental.beam_swe.prepare --help`` from the Miles checkout.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

_REQUIRED_FILES = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "solution/solve.sh",
    "tests/test.sh",
)


def _read_ids(path: Path) -> set[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate task IDs in {path}")
    return set(values)


def _fingerprint(task: Path) -> dict[str, str]:
    """Hash all task assets, rejecting links to files outside the frozen task."""
    if task.is_symlink():
        raise ValueError(f"Task must not be a symlink: {task}")
    files = {}
    for path in sorted(task.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Task asset must not be a symlink: {path}")
        if path.is_file():
            files[path.relative_to(task).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    missing = set(_REQUIRED_FILES) - files.keys()
    if missing:
        raise ValueError(f"Incomplete Harbor task {task.name!r}: missing {sorted(missing)}")
    if not (task / "instruction.md").read_text(encoding="utf-8").strip():
        raise ValueError(f"Empty instruction for task {task.name!r}")
    return files


def _read_split(path: Path) -> dict:
    split = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(split, dict):
        raise ValueError("Split JSON must be an object")
    for name in ("train", "val"):
        ids = split.get(name)
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item for item in ids):
            raise ValueError(f"Split {name!r} must be a nonempty list of task IDs")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate task IDs in split {name!r}")
    if set(split["train"]) & set(split["val"]):
        raise ValueError("Training and evaluation tasks overlap")
    return split


def prepare(
    *,
    tasks_dir: Path,
    output_dir: Path,
    heldout_ids: set[str],
    excluded_ids: set[str],
    source_revision: str,
    train_size: int | None = None,
    seed: int = 42,
    split_json: Path | None = None,
) -> None:
    """Create a new split; never overwrite a previous experiment's manifest.

    Explicit JSON splits preserve task membership and order. Excluded IDs identify
    previously used development/training tasks and cannot enter the held-out set.
    Only public instructions and routing metadata enter the prompt files.
    """
    explicit_split = _read_split(split_json) if split_json is not None else None
    if explicit_split is not None:
        excluded_ids = excluded_ids | set(explicit_split.get("excluded", []))
        heldout_ids = set(explicit_split["val"])
        train_size = len(explicit_split["train"])
    if train_size is None:
        raise ValueError("Specify split_json or train_size")
    if train_size < 1:
        raise ValueError("train_size must be positive")
    if not source_revision.strip():
        raise ValueError("source_revision must identify the source task snapshot")
    if not heldout_ids:
        raise ValueError("Select a nonempty held-out set before preparing the training set")
    if heldout_ids & excluded_ids:
        raise ValueError(f"Held-out tasks were already used: {sorted(heldout_ids & excluded_ids)}")
    tasks_dir = tasks_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; verify or choose a new directory: {output_dir}")
    task_paths = sorted(path for path in tasks_dir.iterdir() if (path / "task.toml").is_file())
    fingerprints = {path.name: _fingerprint(path) for path in task_paths}
    unknown = (heldout_ids | excluded_ids) - fingerprints.keys()
    if unknown:
        raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    eligible = fingerprints.keys() - heldout_ids - excluded_ids
    # Hash ranking is independent of filesystem enumeration and Python RNG versions.
    ranked = sorted(eligible, key=lambda task_id: (hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest(), task_id))
    if explicit_split is not None:
        unavailable = set(explicit_split["train"]) - eligible
        if unavailable:
            raise ValueError(
                f"Explicit training tasks are unknown, excluded, or outside the requested subset: {sorted(unavailable)}"
            )
        ranked = explicit_split["train"]
    if len(ranked) < train_size:
        raise ValueError(f"Need {train_size} eligible tasks, found {len(ranked)}")
    splits = {
        "train": ranked[:train_size],
        "reserve": sorted(fingerprints.keys() - set(ranked[:train_size]) - heldout_ids - excluded_ids),
        "heldout": explicit_split["val"] if explicit_split is not None else sorted(heldout_ids),
        "excluded": sorted(excluded_ids),
    }
    manifest = {
        "schema_version": 2,
        "dataset": explicit_split.get("dataset", "SWE-Gym/SWE-Gym-Lite") if explicit_split else "SWE-Gym/SWE-Gym-Lite",
        "source_revision": source_revision,
        "seed": explicit_split.get("seed") if explicit_split is not None else seed,
        "splits": splits,
        "task_files": fingerprints,
    }
    if explicit_split is not None:
        manifest["source_split"] = explicit_split
    # Build in a sibling directory so interrupted writes cannot look complete.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as staging:
        stage = Path(staging)
        for split in ("train", "heldout"):
            with (stage / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
                for task_id in splits[split]:
                    row = {
                        "prompt": (tasks_dir / task_id / "instruction.md").read_text(encoding="utf-8"),
                        "metadata": {"instance_id": task_id, "agent_name": "mini-swe-agent", "split": split},
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        for task_id in splits["train"]:
            shutil.copytree(tasks_dir / task_id, stage / "train_tasks" / task_id)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify(tasks_dir=tasks_dir, prepared_dir=stage)
        stage.rename(output_dir)


def verify(*, tasks_dir: Path, prepared_dir: Path) -> None:
    """Fail if source tasks, training copies, or emitted prompts have changed."""
    manifest = json.loads((prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] not in (1, 2):
        raise ValueError("Unsupported manifest schema")
    # Existing frozen datasets retain their original split and artifact names.
    train_split = "pilot" if manifest["schema_version"] == 1 else "train"
    copied_dir = prepared_dir / f"{train_split}_tasks"
    source_ids = {path.name for path in tasks_dir.iterdir() if (path / "task.toml").is_file()}
    if source_ids != manifest["task_files"].keys():
        raise ValueError("Source task inventory changed")
    copied_ids = {path.name for path in copied_dir.iterdir()}
    if copied_ids != set(manifest["splits"][train_split]):
        raise ValueError("Training task inventory changed")
    for task_id, expected in manifest["task_files"].items():
        if _fingerprint(tasks_dir / task_id) != expected:
            raise ValueError(f"Source task changed: {task_id}")
    for task_id in manifest["splits"][train_split]:
        if _fingerprint(copied_dir / task_id) != manifest["task_files"][task_id]:
            raise ValueError(f"Training task copy changed: {task_id}")
    for split in (train_split, "heldout"):
        with (prepared_dir / f"{split}.jsonl").open(encoding="utf-8") as stream:
            actual = [json.loads(line) for line in stream]
        expected_rows = [
            {
                "prompt": (tasks_dir / task_id / "instruction.md").read_text(encoding="utf-8"),
                "metadata": {"instance_id": task_id, "agent_name": "mini-swe-agent", "split": split},
            }
            for task_id in manifest["splits"][split]
        ]
        if actual != expected_rows:
            raise ValueError(f"Prompt data changed: {split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Verify an existing preparation without changing it")
    parser.add_argument("--split-json", type=Path, help="Explicit ordered train and val lists; no split is resampled")
    parser.add_argument("--heldout-ids", type=Path, help="One local Harbor task directory name per line")
    parser.add_argument("--excluded-ids", type=Path, help="Previously used development/training task IDs")
    parser.add_argument("--source-revision", help="Pinned Harbor task dataset revision or snapshot identifier")
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.verify:
        verify(tasks_dir=args.tasks_dir, prepared_dir=args.output_dir)
        print(f"Verified {args.output_dir}")
        return
    if args.split_json and (args.heldout_ids or args.train_size is not None or args.seed is not None):
        parser.error("--split-json cannot be combined with --heldout-ids, --train-size, or --seed")
    if (args.heldout_ids is None and args.split_json is None) or args.source_revision is None:
        parser.error("preparation requires --source-revision and either --split-json or --heldout-ids")
    if args.split_json is None and args.train_size is None:
        parser.error("preparation without --split-json requires --train-size")
    prepare(
        tasks_dir=args.tasks_dir,
        output_dir=args.output_dir,
        heldout_ids=_read_ids(args.heldout_ids) if args.heldout_ids else set(),
        excluded_ids=_read_ids(args.excluded_ids) if args.excluded_ids else set(),
        source_revision=args.source_revision,
        train_size=args.train_size,
        seed=args.seed if args.seed is not None else 42,
        split_json=args.split_json,
    )
    print(f"Prepared tasks in {args.output_dir}; oracle validation is still required")


if __name__ == "__main__":
    main()
