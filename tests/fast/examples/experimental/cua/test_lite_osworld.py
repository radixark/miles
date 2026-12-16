"""Offline tests for the Lite.OSWorld task kit: its shipped task lists and the Harbor task dirs it writes."""

import importlib.util
import json
from argparse import Namespace

import pytest
import tomllib

from . import EXAMPLE_DIR

KIT_DIR = EXAMPLE_DIR / "lite_osworld"
_spec = importlib.util.spec_from_file_location("lite_osworld_make_tasks", KIT_DIR / "make_tasks.py")
make_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_tasks)

_TIMEOUTS = Namespace(agent_timeout_sec=1800.0, verifier_timeout_sec=600.0, setup_timeout_sec=300.0)


def test_the_shipped_lists_are_the_validated_pool_and_held_out_set():
    train = make_tasks.read_task_list(KIT_DIR / "train.libreoffice.txt")
    held_out = make_tasks.read_task_list(KIT_DIR / "eval.libreoffice.txt")

    assert (len(train), len(held_out)) == (369, 117)
    assert {split for split, _ in train} == {"train.synth"} and {split for split, _ in held_out} == {"eval"}
    assert not {task for _, task in train} & {task for _, task in held_out}


@pytest.mark.parametrize(
    ("text", "match"),
    [("train.synth a\ntrain.synth a\n", "twice"), ("train.synth\n", "expected"), ("eval a b\n", "expected")],
)
def test_a_malformed_list_is_refused(tmp_path, text, match):
    path = tmp_path / "tasks.txt"
    path.write_text(text)

    with pytest.raises(ValueError, match=match):
        make_tasks.read_task_list(path)


def test_a_task_dir_sets_up_scores_and_solves_itself_in_its_sandbox(tmp_path):
    row = make_tasks.write_task_dir(tmp_path, "calc_1", "train.synth", "Fill the blanks.", _TIMEOUTS)
    task_dir = tmp_path / "calc_1"
    config = tomllib.loads((task_dir / "task.toml").read_text())

    assert (task_dir / "instruction.md").read_text() == "Fill the blanks."
    assert config["environment"]["healthcheck"]["command"] == "/opt/lite-eval/run setup calc_1"
    assert (task_dir / "tests" / "test.sh").read_text().endswith("exec /opt/lite-eval/run score calc_1\n")
    assert (task_dir / "solution" / "solve.sh").read_text().endswith("exec /opt/lite-eval/run oracle calc_1\n")
    assert all((task_dir / sub).stat().st_mode & 0o111 for sub in ("tests/test.sh", "solution/solve.sh"))
    assert (config["agent"]["user"], config["verifier"]["timeout_sec"]) == ("user", 600.0)
    assert row["metadata"] == {
        "instance_id": "calc_1",
        "agent_name": "computer-1",
        "split": "train.synth",
        "env_key": "lite.osworld@calc_1",
    }
    assert json.loads(json.dumps(row)) == row
