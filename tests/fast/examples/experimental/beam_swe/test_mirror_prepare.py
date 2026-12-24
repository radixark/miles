import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tomllib
from examples.experimental.beam_swe.mirror import prepare


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    rows = []
    splits = {"dataset": "example/tasks", "source_revision": "a" * 40}
    for split in ("train", "val", "excluded"):
        task_id = f"example-{split}"
        splits[split] = [task_id]
        prefix = "tasks/" + task_id
        tests = source / prefix / "tests"
        tests.mkdir(parents=True)
        (tests / "test.sh").write_text("echo 0 > /logs/verifier/reward.txt\n")
        solution = source / prefix / "solution"
        solution.mkdir()
        (solution / "answer").write_text("must not be copied")
        rows.append(
            {
                "task_id": task_id,
                "instruction": "Fix the example.",
                "docker_image": "example.invalid/task@sha256:" + "a" * 64,
                "task_path": prefix,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), source / prepare._TABLE)
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(splits))
    return source, tmp_path / "output", split_path


def test_preparation_writes_docker_tasks_and_disjoint_records(inputs):
    source, destination, split_path = inputs
    prepare.prepare(*inputs)
    task = destination / "tasks/example-train"
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["environment"]["docker_image"] == "example.invalid/task@sha256:" + "a" * 64
    assert config["verifier"]["timeout_sec"] == 1800
    assert (task / "instruction.md").read_text() == "Fix the example.\n"
    assert (task / "tests/test.sh").read_text() == "echo 0 > /logs/verifier/reward.txt\n"
    assert not (task / "solution").exists()
    assert (destination / "split.json").read_bytes() == split_path.read_bytes()
    assert json.loads((destination / "heldout.jsonl").read_text()) == {
        "prompt": "Fix the example.",
        "metadata": {"instance_id": "example-val", "split": "heldout"},
    }
    assert set(json.loads((destination / "all.json").read_text())[0]) == {
        "instance_id",
        "problem_statement",
        "docker_image",
    }


def test_preparation_rejects_overlapping_split(inputs):
    _, destination, split_path = inputs
    split = json.loads(split_path.read_text())
    split["val"] = split["train"]
    split_path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="unique"):
        prepare.prepare(*inputs)
    assert not destination.exists()


def test_preparation_rejects_mutable_image_tag(inputs):
    source, destination, _ = inputs
    table = source / prepare._TABLE
    rows = pq.read_table(table).to_pylist()
    rows[0]["docker_image"] = "example.invalid/task:latest"
    pq.write_table(pa.Table.from_pylist(rows), table)
    with pytest.raises(ValueError, match="pinned"):
        prepare.prepare(*inputs)
    assert not destination.exists()
