import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from miles.rollout import data_source
from miles.rollout.data_source import (
    DataSource,
    LegacyRolloutDataSourceWithBuffer,
    RolloutDataResumeMismatch,
    RolloutDataSource,
)
from miles.utils.simple_checkpointer import save_simple_checkpoint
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


class _WordTokenizer:
    def __call__(self, prompts, add_special_tokens=False):
        return {"input_ids": [prompt.split() for prompt in prompts]}


def _global_dataset_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompts: list[str], *, max_prompt_len: int | None
) -> RolloutDataSource:
    monkeypatch.setattr(data_source, "_load_prompt_tokenizer_and_processor", lambda args: (_WordTokenizer(), None))
    prompt_data = tmp_path / "prompts.jsonl"
    prompt_data.write_text("".join(json.dumps({"input": prompt}) + "\n" for prompt in prompts))
    args = _make_args(
        rollout_global_dataset=True,
        prompt_data=str(prompt_data),
        rollout_max_prompt_len=max_prompt_len,
        rollout_seed=42,
        n_samples_per_prompt=2,
        input_key="input",
        label_key=None,
        metadata_key="metadata",
        tool_key=None,
        multimodal_keys=None,
        multimodal_token_space_processing=False,
        inline_media=False,
        shared_media_dir=None,
        apply_chat_template=False,
        apply_chat_template_kwargs={},
    )
    return RolloutDataSource(args)


class TestADatasetWithoutPrompts:
    def test_a_dataset_empty_after_filtering_fails_at_startup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty dataset answers every request with no group, and the rollout loop asks again without yielding."""
        with pytest.raises(ValueError, match=r"prompts\.jsonl has no prompts within --rollout-max-prompt-len 1$"):
            _global_dataset_source(tmp_path, monkeypatch, ["two words", "three words here"], max_prompt_len=1)

    @pytest.mark.parametrize("max_prompt_len", [None, 4])
    def test_a_data_file_without_rows_fails_at_startup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_prompt_len: int | None
    ) -> None:
        """The same refusal with and without a length limit, not an index error from the filter."""
        named_limit = "$" if max_prompt_len is None else f" within --rollout-max-prompt-len {max_prompt_len}$"
        with pytest.raises(ValueError, match=rf"prompts\.jsonl has no prompts{named_limit}"):
            _global_dataset_source(tmp_path, monkeypatch, [], max_prompt_len=max_prompt_len)

    def test_one_prompt_within_the_limit_is_enough(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A dataset shorter than a request wraps around, so every request still returns groups."""
        source = _global_dataset_source(tmp_path, monkeypatch, ["short", "three words here"], max_prompt_len=1)

        groups = source.get_samples(2)

        assert [[sample.prompt for sample in group] for group in groups] == [["short", "short"]] * 2
