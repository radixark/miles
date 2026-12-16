"""Local staging and rollout settings for the multi-slice TPU launcher."""

import json
from pathlib import Path

import pytest
from scripts.tpu import run_multislice_tpu_sync as launch


def _checkpoint(directory, value):
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_text(value)


def test_local_staging_keys_the_source_and_rejects_partial_checkpoints(tmp_path):
    dst = tmp_path / "model"
    first, second = tmp_path / "first", tmp_path / "second"
    _checkpoint(first, "a")
    _checkpoint(second, "b")
    cached = launch._stage_model(first, dst, "unused")
    assert launch._stage_model(first, dst, "unused") == cached
    changed = launch._stage_model(second, dst, "unused")
    assert (changed / "model.safetensors").read_text() == "b"
    assert (cached / "model.safetensors").read_text() == "a"
    (second / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "missing.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="missing.safetensors"):
        launch._stage_model(second, dst, "unused")


def test_requested_hub_checkpoint_wins_over_old_config(tmp_path, monkeypatch):
    old, new = tmp_path / "model", tmp_path / "snapshot"
    _checkpoint(old, "old")
    _checkpoint(new, "new")

    def download(repo, *, cache_dir):
        assert repo == "org/new"
        return new

    monkeypatch.setattr(launch, "snapshot_download", download)
    assert launch._stage_model(None, old, "org/new") == new


def test_dapo_only_source_stages_aime_only_for_evaluation(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    train = src / "dapo-math-17k" / "dapo-math-17k.jsonl"
    train.parent.mkdir(parents=True)
    train.write_text("{}")
    calls = []

    def download(cmd, *, check):
        calls.append(cmd[4])
        path = Path(cmd[-1])
        path.mkdir(parents=True)
        (path / "aime-2024.jsonl").write_text("{}")

    monkeypatch.setattr(launch.subprocess, "run", download)
    assert launch._stage_dapo_data(src, dst, evaluate=False, is_gdn=True) == (train, None)
    assert not calls
    assert launch._stage_dapo_data(src, dst, evaluate=True, is_gdn=False) == (train, dst / "aime-2024/aime-2024.jsonl")
    assert calls == ["zhuzilin/aime-2024"]
