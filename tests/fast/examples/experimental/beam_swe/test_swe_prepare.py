"""Offline preparation tests; runnable without Miles' GPU test fixtures."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from examples.experimental.beam_swe import download_tasks, prepare


class PrepareTest(unittest.TestCase):
    def test_explicit_split_preserves_order_and_provenance(self):
        split = {
            "train": ["repo__project-3", "repo__project-1"],
            "val": ["repo__project-4", "repo__project-2"],
            "seed": 42,
        }
        path = self.root / "split.json"
        path.write_text(json.dumps(split))
        self.prepare(split_json=path, excluded_ids=set())
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["splits"]["train"], split["train"])
        self.assertEqual(manifest["splits"]["heldout"], split["val"])
        self.assertEqual(manifest["source_split"], split)
        prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_explicit_split_rejects_invalid_membership(self):
        for train, val, error in [
            (["repo__project-1"] * 2, ["repo__project-4"], "Duplicate"),
            (["repo__project-1"], ["repo__project-1"], "overlap"),
            (["unknown"], ["repo__project-4"], "unknown"),
            (["repo__project-3"], ["repo__project-4"], "excluded"),
        ]:
            with self.subTest(train=train, val=val):
                path = self.root / "split.json"
                path.write_text(json.dumps({"train": train, "val": val}))
                with self.assertRaisesRegex(ValueError, error):
                    self.prepare(split_json=path)
                self.assertFalse(self.output.exists())

    def test_explicit_exclusions_never_enter_training(self):
        path = self.root / "split.json"
        path.write_text(
            json.dumps(
                {
                    "train": ["repo__project-1"],
                    "val": ["repo__project-4"],
                    "excluded": ["repo__project-2"],
                    "dataset": "SWE-Gym/SWE-Gym",
                }
            )
        )
        self.prepare(split_json=path, excluded_ids=set())
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["splits"]["excluded"], ["repo__project-2"])
        self.assertEqual(manifest["dataset"], "SWE-Gym/SWE-Gym")
        self.assertFalse((self.output / "train_tasks/repo__project-2").exists())
        prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_local_records_preserve_expected_test_ids(self):
        path = self.root / "records.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "instance_id": "python__mypy-1",
                        "FAIL_TO_PASS": "['test_a']",
                        "PASS_TO_PASS": ["test_b"],
                    }
                ]
            )
        )
        record = download_tasks.read_records(path)[0]
        self.assertEqual(record["FAIL_TO_PASS"], ["test_a"])
        self.assertEqual(record["PASS_TO_PASS"], ["test_b"])

    def test_local_records_reject_duplicate_ids(self):
        path = self.root / "records.json"
        record = {"instance_id": "python__mypy-1", "FAIL_TO_PASS": ["test_a"], "PASS_TO_PASS": []}
        path.write_text(json.dumps([record, record]))
        with self.assertRaisesRegex(ValueError, "Duplicate task ID"):
            download_tasks.read_records(path)

    def test_download_refuses_existing_destination(self):
        with self.assertRaises(FileExistsError):
            download_tasks.download_tasks(self.tasks)
        self.assertEqual(len(list(self.tasks.iterdir())), 4)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tasks = self.root / "tasks"
        self.output = self.root / "prepared"
        for task_id in ("repo__project-1", "repo__project-2", "repo__project-3", "repo__project-4"):
            task = self.tasks / task_id
            (task / "environment").mkdir(parents=True)
            (task / "solution").mkdir()
            (task / "tests").mkdir()
            (task / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
            (task / "instruction.md").write_text(f"Fix {task_id}.\n", encoding="utf-8")
            (task / "environment/Dockerfile").write_text("FROM example.invalid/fixture\n", encoding="utf-8")
            (task / "solution/solve.sh").write_text("REFERENCE_PATCH\n", encoding="utf-8")
            (task / "tests/test.sh").write_text("TRUSTED_VERIFIER\n", encoding="utf-8")

    def prepare(self, **overrides):
        options = {
            "tasks_dir": self.tasks,
            "output_dir": self.output,
            "heldout_ids": {"repo__project-4"},
            "excluded_ids": {"repo__project-3"},
            "source_revision": "fixture-v1",
            "train_size": 1,
        }
        options.update(overrides)
        prepare.prepare(**options)

    def test_split_is_reproducible_and_disjoint(self):
        self.prepare()
        other = self.root / "second"
        self.prepare(output_dir=other)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 2)
        splits = manifest["splits"]
        self.assertEqual((self.output / "manifest.json").read_bytes(), (other / "manifest.json").read_bytes())
        self.assertEqual(set(splits["train"] + splits["reserve"]), {"repo__project-1", "repo__project-2"})
        self.assertEqual(len(splits["train"]), 1)
        self.assertEqual(splits["heldout"], ["repo__project-4"])
        self.assertEqual(splits["excluded"], ["repo__project-3"])
        prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_prompts_omit_reference_and_verifier_assets(self):
        self.prepare()
        row = json.loads((self.output / "train.jsonl").read_text())
        task_id = row["metadata"]["instance_id"]
        self.assertEqual(
            row,
            {
                "prompt": f"Fix {task_id}.\n",
                "metadata": {"instance_id": task_id, "agent_name": "mini-swe-agent", "split": "train"},
            },
        )
        copied = self.output / "train_tasks" / task_id
        self.assertEqual((copied / "solution/solve.sh").read_text(), "REFERENCE_PATCH\n")
        self.assertEqual(len(list((self.output / "train_tasks").iterdir())), 1)

    def test_previous_manifest_and_artifact_names_remain_verifiable(self):
        self.prepare()
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["schema_version"] = 1
        manifest["splits"]["pilot"] = manifest["splits"].pop("train")
        manifest_path.write_text(json.dumps(manifest))
        prompts = self.output / "train.jsonl"
        row = json.loads(prompts.read_text())
        row["metadata"]["split"] = "pilot"
        prompts.write_text(json.dumps(row) + "\n")
        prompts.rename(self.output / "pilot.jsonl")
        (self.output / "train_tasks").rename(self.output / "pilot_tasks")

        prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

        (self.output / "pilot.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "Prompt data changed"):
            prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_previously_used_task_cannot_enter_heldout(self):
        with self.assertRaisesRegex(ValueError, "already used"):
            self.prepare(heldout_ids={"repo__project-3"})
        self.assertFalse(self.output.exists())

    def test_unknown_task_fails_before_writing(self):
        with self.assertRaisesRegex(ValueError, "Unknown task"):
            self.prepare(heldout_ids={"unknown"})
        self.assertFalse(self.output.exists())

    def test_insufficient_tasks_do_not_silently_shrink_training_set(self):
        with self.assertRaisesRegex(ValueError, "Need 20 eligible tasks, found 2"):
            self.prepare(train_size=20)
        self.assertFalse(self.output.exists())

    def test_existing_experiment_is_not_overwritten(self):
        self.prepare()
        before = (self.output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare(seed=10)
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)

    def test_missing_verifier_fails_before_writing(self):
        (self.tasks / "repo__project-1/tests/test.sh").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete Harbor task"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_symlink_assets_are_rejected(self):
        (self.tasks / "repo__project-1/tests/linked").symlink_to(self.tasks / "repo__project-2/instruction.md")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.prepare()

    def test_changed_source_verifier_is_detected(self):
        self.prepare()
        (self.tasks / "repo__project-1/tests/test.sh").write_text("CHANGED\n")
        with self.assertRaisesRegex(ValueError, "Source task changed"):
            prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_changed_training_copy_is_detected(self):
        self.prepare()
        task = next((self.output / "train_tasks").iterdir())
        (task / "solution/solve.sh").write_text("CHANGED\n")
        with self.assertRaisesRegex(ValueError, "Training task copy changed"):
            prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_changed_prompt_is_detected(self):
        self.prepare()
        (self.output / "train.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "Prompt data changed"):
            prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_extra_task_in_oracle_directory_is_detected(self):
        self.prepare()
        shutil.copytree(self.tasks / "repo__project-4", self.output / "train_tasks/repo__project-4")
        with self.assertRaisesRegex(ValueError, "Training task inventory changed"):
            prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_added_source_task_is_detected(self):
        self.prepare()
        shutil.copytree(self.tasks / "repo__project-1", self.tasks / "repo__project-5")
        with self.assertRaisesRegex(ValueError, "Source task inventory changed"):
            prepare.verify(tasks_dir=self.tasks, prepared_dir=self.output)

    def test_duplicate_ids_in_selection_file_are_rejected(self):
        path = self.root / "heldout.txt"
        path.write_text("repo__project-1\nrepo__project-1\n")
        with self.assertRaisesRegex(ValueError, "Duplicate task IDs"):
            prepare._read_ids(path)

    def test_cli_prepares_twenty_tasks_and_verifies_them(self):
        for index in range(5, 25):
            shutil.copytree(self.tasks / "repo__project-1", self.tasks / f"repo__project-{index}")
        heldout = self.root / "heldout.txt"
        heldout.write_text("repo__project-4\n")
        command = [
            sys.executable,
            "-m",
            "examples.experimental.beam_swe.prepare",
            "--tasks-dir",
            str(self.tasks),
            "--output-dir",
            str(self.output),
        ]
        root = Path(__file__).resolve().parents[5]
        subprocess.run(
            command + ["--heldout-ids", str(heldout), "--source-revision", "fixture-v1", "--train-size", "20"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(len((self.output / "train.jsonl").read_text().splitlines()), 20)
        self.assertEqual(len(list((self.output / "train_tasks").iterdir())), 20)
        result = subprocess.run(command + ["--verify"], cwd=root, check=True, capture_output=True, text=True)
        self.assertIn("Verified", result.stdout)


if __name__ == "__main__":
    unittest.main()
