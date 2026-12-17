import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from miles.rollout.data_source import (
    DataSource,
    LegacyRolloutDataSourceWithBuffer,
    RolloutDataResumeMismatch,
    RolloutDataSource,
)
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample


class TestReadOnlyDataSource:
    def test_a_custom_source_only_implements_read_and_checkpoint_operations(self, tmp_path: Path) -> None:
        """A custom source can instantiate without implementing sample recycling."""
        source = _ReadOnlyDataSource()

        assert source.get_samples(num_samples=1)[0][0].prompt == "0"
        source.save(tmp_path)
        source.load(tmp_path)


def _make_args(**overrides) -> SimpleNamespace:
    defaults = dict(rollout_global_dataset=False, save=None, load=None, rollout_shuffle=False)
    return SimpleNamespace(**{**defaults, **overrides})


def test_save_writes_nothing_without_a_global_dataset(tmp_path: Path) -> None:
    """The built-in source guards itself, so the executor needs no outer guard to keep it silent."""
    source = RolloutDataSource(_make_args(save=str(tmp_path)))

    source.save(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_load_reads_nothing_without_a_global_dataset(tmp_path: Path) -> None:
    """The load side has always been called unconditionally and relies on the same internal guard."""
    source = RolloutDataSource(_make_args(load=str(tmp_path)))

    source.load(tmp_path)

    assert source.sample_offset == 0
    assert source.epoch_id == 0


def _bare_source(**overrides) -> RolloutDataSource:
    source = RolloutDataSource.__new__(RolloutDataSource)
    source.args = _make_args(**overrides)
    source.metadata = {}
    return source


def test_load_rejects_a_directory_without_the_data_source_file(tmp_path: Path) -> None:
    """A dataset silently starting over is a run replaying samples its trainers already trained on."""
    source = _bare_source(rollout_global_dataset=True)

    with pytest.raises(AssertionError, match="state.pt"):
        source.load(tmp_path)


def test_load_says_so_when_the_run_keeps_no_global_dataset(tmp_path: Path, caplog) -> None:
    """A custom rollout function keeps its own state, and the operator has to know this one restored none."""
    source = _bare_source(rollout_global_dataset=False)

    with caplog.at_level(logging.WARNING, logger="miles.rollout.data_source"):
        source.load(tmp_path)

    assert "rollout-global-dataset" in caplog.text


def test_load_restores_the_state_it_finds(tmp_path: Path) -> None:
    """This is the ordinary resume, and the position it restores is what keeps a run off samples it has seen."""
    torch.save({"sample_offset": 7, "epoch_id": 1}, tmp_path / "state.pt")
    source = _bare_source(rollout_global_dataset=True)

    source.load(tmp_path)

    assert (source.sample_offset, source.epoch_id) == (7, 1)


class _ReadOnlyDataSource(DataSource):
    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        return [[Sample(prompt=str(index))] for index in range(num_samples)]

    def save(self, directory: Path) -> None:
        pass

    def load(self, directory: Path) -> None:
        pass


def test_legacy_source_rejects_checkpoint_loading(tmp_path: Path) -> None:
    """Legacy buffered sources explicitly refuse checkpoint loading."""
    source = LegacyRolloutDataSourceWithBuffer.__new__(LegacyRolloutDataSourceWithBuffer)
    with pytest.raises(NotImplementedError, match="does not support checkpoint loading"):
        source.load(tmp_path)


def test_legacy_source_cannot_load_the_state_it_saves(tmp_path: Path) -> None:
    """The save is the plain source's, without the recycled groups, so argument validation warns a run that saves."""
    source = LegacyRolloutDataSourceWithBuffer.__new__(LegacyRolloutDataSourceWithBuffer)
    source.args = _make_args(rollout_global_dataset=True)
    source.sample_offset, source.epoch_id, source.sample_group_index, source.sample_index = 7, 1, 9, 18
    source.metadata = {}
    source.buffer = [[Sample(prompt="recycled")]]

    source.save(tmp_path)

    assert set(load_simple_checkpoint(directory=tmp_path)) == {
        "sample_offset",
        "epoch_id",
        "sample_group_index",
        "sample_index",
        "metadata",
    }
    with pytest.raises(NotImplementedError, match="does not support checkpoint loading"):
        source.load(tmp_path)


def test_a_mix_checkpoint_starts_the_single_dataset_over_without_the_flag(tmp_path: Path) -> None:
    """A --rollout-data-yaml-config position means nothing to one dataset, so --prompt-data starts it over."""
    save_simple_checkpoint(
        directory=tmp_path,
        data={"offsets": {"math": 3}, "epoch_ids": {"math": 1}, "sample_group_index": 5, "sample_index": 10},
    )
    source = _bare_source(rollout_global_dataset=True)

    with pytest.raises(RolloutDataResumeMismatch, match="--prompt-data dataset starts from its first prompt") as err:
        source.load(tmp_path)
    assert not err.value.needs_flag

    source.sample_group_index = source.sample_index = 0
    source.load_sample_ids(tmp_path)
    assert (source.sample_group_index, source.sample_index) == (5, 10)
