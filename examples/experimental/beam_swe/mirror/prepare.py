"""Prepare OpenEnv Docker tasks and trainer records from a pinned HF dataset."""

import argparse
import json
import re
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

_TABLE = "data/test-00000-of-00001.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New runtime data directory")
    parser.add_argument("--source", type=Path, help="Use a local HF snapshot instead of downloading")
    args = parser.parse_args()
    split_path = Path(__file__).parent.parent / "data/mirror-split.json"
    split = json.loads(split_path.read_text())
    source = args.source or Path(
        snapshot_download(
            repo_id=split["dataset"],
            repo_type="dataset",
            revision=split["source_revision"],
            allow_patterns=[_TABLE, "tasks/*/tests/*"],
        )
    )
    prepare(source, args.destination, split_path)


def _read_records(source, split):
    # Read only runtime fields, never reference solutions or evaluation results.
    rows = pq.read_table(
        source / _TABLE,
        columns=["task_id", "instruction", "docker_image", "task_path"],
    ).to_pylist()
    records = {row["task_id"]: row for row in rows}
    members = [task for label in ("train", "val", "excluded") for task in split[label]]
    if len(records) != len(rows) or len(set(members)) != len(members):
        raise ValueError("Task IDs and split memberships must be unique")
    if set(records) != set(members):
        raise ValueError("Dataset and split must contain the same tasks")
    for task_id, row in records.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task_id):
            raise ValueError("Invalid task ID")
        if row["task_path"] != f"tasks/{task_id}":
            raise ValueError("Unexpected task path")
        if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", row["docker_image"]):
            raise ValueError("Task images must be pinned by SHA256 digest")
    return records


def _write_task(source, row, destination):
    task_dir = destination / "tasks" / row["task_id"]
    shutil.copytree(source / row["task_path"] / "tests", task_dir / "tests")
    (task_dir / "instruction.md").write_text(row["instruction"] + "\n")
    image = json.dumps(row["docker_image"])
    (task_dir / "task.toml").write_text(f"[environment]\ndocker_image = {image}\n\n[verifier]\ntimeout_sec = 1800\n")


def prepare(source: Path, destination: Path, split_path: Path):
    """Write prompts, metadata, and verifier files from the dataset."""
    split_config = json.loads(split_path.read_text())
    rows = _read_records(source, split_config)
    destination.mkdir(parents=True, exist_ok=False)
    records = {split: [] for split in ("train", "test", "excluded", "all")}
    for split, label in (("train", "train"), ("val", "test"), ("excluded", "excluded")):
        for task_id in split_config[split]:
            row = rows[task_id]
            _write_task(source, row, destination)
            record = {
                "instance_id": task_id,
                "problem_statement": row["instruction"],
                "docker_image": row["docker_image"],
            }
            records[label].append(record)
            records["all"].append(record)
    (destination / "split.json").write_text(split_path.read_text())
    for split, items in records.items():
        (destination / f"{split}.json").write_text(json.dumps(items, indent=2) + "\n")
    for split, label in (("train", "train"), ("test", "heldout")):
        items = [
            {"prompt": row["problem_statement"], "metadata": {"instance_id": row["instance_id"], "split": label}}
            for row in records[split]
        ]
        (destination / f"{label}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    print("Prepared " + ", ".join(f"{len(items)} {split}" for split, items in records.items()))


if __name__ == "__main__":
    main()
