"""Local staging and rollout settings for the multi-slice TPU launcher."""

import json
from pathlib import Path

import pytest
from scripts.tpu import run_multislice_tpu_sync_large as launch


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


@pytest.mark.parametrize("quant,expected", [("", (4, 4, 0.65)), ("fp8", (2, 2, 0.32))])
def test_35b_precision_matches_the_engine_budget(monkeypatch, quant, expected):
    for key in ("MILES_ROLLOUT_TP", "MILES_EP_SIZE", "MILES_MEM_FRACTION_STATIC"):
        monkeypatch.delenv(key, raising=False)
    spec = launch.MODEL_PRESETS["35b"]
    tp, ep, fraction = launch._engine_settings(spec, quant)
    assert (tp, ep, fraction) == expected
    cmd = launch._engine_cmd(
        launch._EnginePlacement(0, 0, ("localhost",), 0),
        port=30000,
        spec=spec,
        model_dir=Path("/model"),
        tp_size=tp,
        ep_size=ep,
        seq_len=spec.default_seq_len,
        max_reqs=spec.default_max_reqs,
        mem_fraction_static=fraction,
        quant=quant,
        fp8_runtime="channelwise",
        routing_replay=spec.default_routing_replay,
        extra_sglang_args="",
    )
    assert cmd[cmd.index("--mem-fraction-static") + 1] == str(fraction)
    assert ("--quantization" in cmd) == (quant == "fp8")
    assert "--enable-return-routed-experts" not in cmd
    monkeypatch.setenv("MILES_ROLLOUT_TP", "2")
    monkeypatch.setenv("MILES_EP_SIZE", "2")
    monkeypatch.setenv("MILES_MEM_FRACTION_STATIC", "0.50")
    with pytest.raises(ValueError, match="TP2/EP2"):
        launch._engine_settings(spec, quant)


def test_weight_sync_and_libtpu_extra_overrides(monkeypatch):
    assert launch._weight_sync_args("tpu-sync", "8") == [
        "--update-weight-transfer-mode",
        "tpu-sync",
        "--tpu-sync-num-groups",
        "8",
    ]
    assert launch._weight_sync_args("tpu-delta", "8") == ["--update-weight-transfer-mode", "tpu-delta"]
    with pytest.raises(ValueError, match="MILES_UPDATE_WEIGHT_TRANSFER_MODE"):
        launch._weight_sync_args("invalid", "1")

    spec = launch.MODEL_PRESETS["397b"]
    monkeypatch.delenv("MILES_TRAINER_LIBTPU_EXTRA", raising=False)
    assert "xla_tpu_scoped_vmem_limit_kib=65472" in launch._trainer_libtpu_args(spec)
    monkeypatch.setenv("MILES_TRAINER_LIBTPU_EXTRA", "")
    assert "xla_tpu_scoped_vmem_limit_kib=65472" not in launch._trainer_libtpu_args(spec)
