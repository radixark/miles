"""Download and convert a pinned SWE-Gym snapshot or selected local records without running task code."""

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from examples.experimental.beam_swe import prepare

HARBOR_REVISION = "00dc6a7003be8202e4e5ef6ac79c347c1b26033f"
SWEGYM_REVISION = "f70b1a29ab120eb0a0ee7a1deb029825e735b2b0"


def read_records(path: Path) -> list[dict]:
    """Normalize selected source records without changing expected test membership."""
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("Records JSON must contain a nonempty array")
    seen = set()
    for record in records:
        task_id = record["instance_id"]
        if not isinstance(task_id, str) or not task_id or Path(task_id).name != task_id or task_id in {".", ".."}:
            raise ValueError(f"Invalid task ID: {task_id!r}")
        if task_id in seen:
            raise ValueError(f"Duplicate task ID: {task_id}")
        seen.add(task_id)
        for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            value = record[key]
            if isinstance(value, str):
                value = ast.literal_eval(value)
            if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
                raise ValueError(f"Invalid {key} list for {task_id}")
            record[key] = value
        if not record["FAIL_TO_PASS"]:
            raise ValueError(f"Missing FAIL_TO_PASS tests for {task_id}")
    return records


def download_tasks(output_dir: Path, records_json: Path | None = None, source_revision: str | None = None) -> None:
    """Publish a complete snapshot atomically, refusing to replace existing data."""
    records = read_records(records_json) if records_json is not None else None
    if records is not None and not source_revision:
        raise ValueError("Local records require a source revision")
    revision = source_revision if records is not None else SWEGYM_REVISION
    expected_count = len(records) if records is not None else 230
    task_directory = "selected-tasks" if records is not None else "swegym-lite"
    output_dir = output_dir.absolute()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".swegym-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        source = staging / "source"
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/harbor-framework/harbor.git", str(source)],
            check=True,
        )
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", HARBOR_REVISION], check=True)
        adapter = source / "adapters/swegym/adapter.py"
        original = 'load_dataset(hf_name)["train"]'
        contents = adapter.read_text()
        if contents.count(original) != 1:
            raise ValueError("Pinned Harbor adapter has an unexpected dataset loader")
        if records is None:
            replacement = f'load_dataset(hf_name, revision="{SWEGYM_REVISION}")["train"]'
        else:
            replacement = 'json.loads(Path(__file__).with_name("selected-records.json").read_text())'
            normalized = json.dumps(records, indent=2) + "\n"
            (adapter.parent / "selected-records.json").write_text(normalized)
            (staging / "selected-records.json").write_text(normalized)
            (staging / "records-sha256.txt").write_text(hashlib.sha256(normalized.encode()).hexdigest() + "\n")
        adapter.write_text(contents.replace(original, replacement))
        patch = subprocess.run(["git", "-C", str(source), "diff"], check=True, capture_output=True, text=True)
        (staging / "adapter.patch").write_text(patch.stdout)
        dependencies = staging / "preparation"
        dependencies.mkdir()
        for name in ("pyproject.toml", "uv.lock"):
            shutil.copyfile(Path(__file__).parent / "data" / "preparation" / name, dependencies / name)
        tasks = staging / task_directory
        subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(dependencies),
                "--locked",
                "--python",
                "3.12",
                "python",
                str(source / "adapters/swegym/run_adapter.py"),
                "--dataset",
                "full" if records is not None else "lite",
                "--task-dir",
                str(tasks),
            ],
            cwd=dependencies,
            check=True,
        )
        # Upstream reports conversion failures without returning a nonzero exit code.
        task_paths = sorted(tasks.iterdir())
        if len(task_paths) != expected_count:
            raise ValueError(f"Expected {expected_count} tasks, found {len(task_paths)}")
        if records is not None and {path.name for path in task_paths} != {record["instance_id"] for record in records}:
            raise ValueError("Converted task IDs differ from selected records")
        fingerprints = {task.name: prepare._fingerprint(task) for task in task_paths}
        (staging / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2, sort_keys=True) + "\n")
        (staging / "source-revision.txt").write_text(f"{HARBOR_REVISION}/{revision}\n")
        shutil.rmtree(source)
        venv = dependencies / ".venv"
        # uv keeps the environment elsewhere under UV_PROJECT_ENVIRONMENT
        if venv.exists():
            shutil.rmtree(venv)
        staging.rename(output_dir)
    print(f"Prepared {expected_count} tasks in {output_dir / task_directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for tasks and provenance")
    parser.add_argument("--records-json", type=Path, help="Selected SWE-Gym records as a JSON array")
    parser.add_argument("--source-revision", help="Dataset revision for the selected local records")
    args = parser.parse_args()
    if bool(args.records_json) != bool(args.source_revision):
        parser.error("--records-json and --source-revision must be supplied together")
    download_tasks(args.output_dir, args.records_json, args.source_revision)


if __name__ == "__main__":
    main()
