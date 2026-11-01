import pytest
from tests.fast.rollout.inference_rollout.conftest import make_eval_args, make_state
from tests.fast.rollout.test_sglang_rollout import _make_generate_args

from miles.rollout import data_source, sglang_rollout
from miles.rollout.inference_rollout import inference_rollout_eval


class _MediaDir(Exception):
    pass


@pytest.mark.parametrize("loader", ["train", "eval", "legacy eval"])
async def test_prompt_datasets_write_media_under_the_run(monkeypatch: pytest.MonkeyPatch, loader: str) -> None:
    def record(*args, media_dir: str, **kwargs) -> None:
        raise _MediaDir(media_dir)

    args = _make_generate_args()
    vars(args).update(
        make_eval_args(), shared_media_dir="/fake/media", run_uuid="run-1", tool_key=None, rollout_seed=1
    )
    [dataset] = args.eval_datasets
    for module in (data_source, sglang_rollout, inference_rollout_eval):
        monkeypatch.setattr(module, "Dataset", record)
        monkeypatch.setattr(module, "load_tokenizer", lambda *args, **kwargs: object())
        monkeypatch.setattr(module, "load_processor", lambda *args, **kwargs: None)
    monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", {})

    with pytest.raises(_MediaDir) as media_dir:
        if loader == "train":
            data_source._load_prompt_dataset(args, "/fake/data", tokenizer=None, processor=None, max_length=None)
        elif loader == "eval":
            await inference_rollout_eval.eval_rollout_single_dataset(make_state(None, args=args), dataset, {})
        else:
            await sglang_rollout.eval_rollout_single_dataset(args, 0, dataset)

    assert str(media_dir.value) == "/fake/media/run-1"
