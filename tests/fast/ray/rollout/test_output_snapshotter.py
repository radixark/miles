from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from tests.fast.utils.output_store.test_dropped import sample_owning

from miles.ray.rollout.output_snapshotter import (
    _MAX_RETAINED_OUTPUTS,
    _clone_sample,
    _RolloutExecutorOutputSnapshotter,
)
from miles.utils.output_store import dropped
from miles.utils.output_store.dropped import take_dropped_refs
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall


def _args(**overrides) -> Namespace:
    return Namespace(
        **{
            "ci_test": False,
            "ci_inject_missing_prefetched_batch_bug": False,
            "enable_sample_ownership_checker": False,
            "use_output_store": False,
            **overrides,
        }
    )


class TestRolloutExecutorOutputSnapshotter:
    def test_the_ci_switch_leaves_a_restored_batch_unreplayed(self, tmp_path: Path) -> None:
        """The injected bug has to make the resumed run skip the batch it restored, without failing the load."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(
            args=_args(ci_test=True, ci_inject_missing_prefetched_batch_bug=True)
        )
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=3) is None

    def test_the_ci_switch_lets_the_regenerated_batch_be_captured(self, tmp_path: Path) -> None:
        """The refused restored entry must go, or capturing the regenerated batch hits the duplicate key assert."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(
            args=_args(ci_test=True, ci_inject_missing_prefetched_batch_bug=True)
        )
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=3) is None
        restored.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=8)], metadata={})

    @pytest.mark.parametrize("use_output_store", [False, True])
    def test_a_batch_restored_with_inline_replay_is_regenerated_under_the_store_switch(
        self, tmp_path: Path, use_output_store: bool
    ) -> None:
        """A run saved without --use-output-store holds inline replay arrays, which convert rejects under it."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        inline = Sample(index=7, rollout_routed_experts=np.zeros((1, 1, 1), dtype=np.int32))
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[inline], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args(use_output_store=use_output_store))
        restored.load(tmp_path)

        assert (restored.get(trainer_model_id=None, rollout_id=3) is None) == use_output_store

    def test_a_replayed_batch_cannot_be_captured_twice(self, tmp_path: Path) -> None:
        """Re-capturing a key would overwrite the snapshot a replayed rollout still owns."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=2, data=[], metadata={})

        with pytest.raises(AssertionError, match="captured before"):
            snapshotter.capture(trainer_model_id=None, rollout_id=2, data=[], metadata={})

    def test_a_batch_this_process_generated_is_never_replayed(self, tmp_path: Path) -> None:
        """Replaying what the running process just produced would train the same batch twice."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=2, data=[], metadata={})

        with pytest.raises(AssertionError, match="must not be replayed"):
            snapshotter.get(trainer_model_id=None, rollout_id=2)

    def test_only_the_newest_captures_are_retained(self, tmp_path: Path) -> None:
        """An unbounded store would hold every rollout a long run ever generated."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        for rollout_id in range(_MAX_RETAINED_OUTPUTS + 1):
            snapshotter.capture(trainer_model_id=None, rollout_id=rollout_id, data=[], metadata={})

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=0) is None
        for rollout_id in range(1, _MAX_RETAINED_OUTPUTS + 1):
            assert restored.get(trainer_model_id=None, rollout_id=rollout_id) is not None

    def test_restored_batches_do_not_push_out_the_newest_captures(self, tmp_path: Path) -> None:
        """Retention bounds what this process generated, so a batch awaiting replay cannot be evicted by it."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        for rollout_id in range(4, 4 + _MAX_RETAINED_OUTPUTS):
            restored.capture(trainer_model_id=None, rollout_id=rollout_id, data=[], metadata={})

        assert restored.get(trainer_model_id=None, rollout_id=3) is not None

    def test_a_restored_batch_is_replayed_exactly_once(self, tmp_path: Path) -> None:
        """A replayed batch reaches training once; asking for it twice is a bug, not a regeneration."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7)]
        with pytest.raises(AssertionError, match="was already replayed"):
            restored.get(trainer_model_id=None, rollout_id=3)

    def test_an_unreplayed_restored_batch_survives_the_next_save(self, tmp_path: Path) -> None:
        """A checkpoint taken before the restored batch is consumed must keep it."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)

        assert resumed.get(trainer_model_id=None, rollout_id=3) is not None

    def test_a_replayed_batch_still_reaches_the_next_checkpoint(self, tmp_path: Path) -> None:
        """A save writes everything the executor holds, so a restore finds captured and replayed batches alike."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        restored.capture(trainer_model_id=None, rollout_id=4, data=[Sample(index=8)], metadata={})
        assert restored.get(trainer_model_id=None, rollout_id=3) is not None

        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)

        assert resumed.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7)]
        assert resumed.get(trainer_model_id=None, rollout_id=4).data == [Sample(index=8)]

    def test_captured_outputs_are_isolated_from_later_mutations(self, tmp_path: Path) -> None:
        """Conversion mutates the samples it was handed, and the checkpoint must not follow."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        samples = [Sample(index=7, tokens=[1, 2])]
        metadata = {"prompt_group_sizes": [1]}
        snapshotter.capture(trainer_model_id="actor", rollout_id=3, data=samples, metadata=metadata)
        samples[0].tokens.append(3)
        metadata["prompt_group_sizes"].append(2)

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        output = restored.get(trainer_model_id="actor", rollout_id=3)
        assert output.data == [Sample(index=7, tokens=[1, 2])]
        assert output.metadata == {"prompt_group_sizes": [1]}

    def test_replayed_outputs_are_isolated_from_later_mutations(self, tmp_path: Path) -> None:
        """A replayed batch is mutated by conversion, and a save before training must not follow."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7, tokens=[1])], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        restored.get(trainer_model_id=None, rollout_id=3).data[0].tokens.append(2)
        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)

        assert resumed.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7, tokens=[1])]


class TestCheckpointProgressPruning:
    def test_repeated_restarts_keep_only_unfinished_batches(self, tmp_path: Path) -> None:
        """Restored snapshots are retired by completed training rather than accumulating each restart."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        for cycle in range(5):
            first = cycle * 3
            for rollout_id in range(first, first + 3):
                snapshotter.capture(trainer_model_id=None, rollout_id=rollout_id, data=[], metadata={})
            snapshotter.discard_completed(completed_rollout_ids={None: first + 1})
            snapshotter.save(tmp_path)
            snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
            snapshotter.load(tmp_path)
            assert len(snapshotter._snapshots) == 1
            assert snapshotter.get(trainer_model_id=None, rollout_id=first + 2) is not None

    def test_replayed_but_untrained_batch_survives_pruning(self, tmp_path: Path) -> None:
        """Returning a batch does not make it part of the model checkpoint."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.load(tmp_path)
        snapshotter.get(trainer_model_id=None, rollout_id=3)
        snapshotter.discard_completed(completed_rollout_ids={None: 2})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        assert restored.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7)]

    def test_each_policy_uses_its_own_completed_position(self, tmp_path: Path) -> None:
        """A fast leader must not retire the slower policy's untrained snapshot."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        for model_id in ["solver", "verifier"]:
            snapshotter.capture(trainer_model_id=model_id, rollout_id=4, data=[Sample(index=4)], metadata={})
        snapshotter.discard_completed(completed_rollout_ids={"solver": 4, "verifier": 2})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        assert restored.get(trainer_model_id="solver", rollout_id=4) is None
        assert restored.get(trainer_model_id="verifier", rollout_id=4).data == [Sample(index=4)]


class TestFastSampleCloningAndRegeneratedCapture:
    def test_clone_sample_isolates_mutable_fields_keeps_lambdas_and_shares_replay_arrays(self) -> None:
        """Fast clone isolates every mutable field, preserves unpicklable metadata, and avoids copying replay arrays."""
        re_arr = np.arange(24, dtype=np.int32).reshape(4, 2, 3)
        topk_ids = np.arange(8, dtype=np.int32).reshape(2, 4)
        topk_lps = np.full((2, 4), -0.5, dtype=np.float32)
        indexer = np.arange(16, dtype=np.int32).reshape(4, 2, 2)
        mask = RolloutSamplingMask.from_mask_list([[1, 2], [3]])
        pixel_values = torch.ones(2, 3)
        callback = lambda x: x + 1  # noqa: E731

        original = Sample(
            index=7,
            prompt=[{"role": "user", "content": "hi"}],
            tokens=[1, 2, 3, 4, 5],
            loss_mask=[1, 0],
            rollout_log_probs=[-0.1, -0.2],
            teacher_log_probs=[-0.3, -0.4],
            opd_reverse_kl=[0.01, 0.02],
            reward={"score": 1.0},
            metadata={"nested": [1, 2], "fn": callback},
            train_metadata={"tag": ["a"]},
            multimodal_inputs={"images": ["a.png"]},
            multimodal_train_inputs={"pixel_values": pixel_values},
            weight_versions=[WeightVersionsPerCall(spans=[WeightVersionSpan("0", 0, 5)], output_start=0)],
            rollout_routed_experts=re_arr,
            rollout_topk_token_ids=topk_ids,
            rollout_topk_log_probs=topk_lps,
            rollout_indexer_topk=indexer,
            rollout_sampling_mask=mask,
        )
        original.spec_info.spec_verify_ct = 3
        original.prefix_cache_info.cached_tokens = 12

        cloned = _clone_sample(original)

        # Mutate every mutable container on original; cloned must stay unaffected.
        original.tokens.append(99)
        original.loss_mask[0] = 0
        original.rollout_log_probs.append(-9.0)
        original.teacher_log_probs.append(-9.0)
        original.opd_reverse_kl.append(9.0)
        original.prompt.append({"role": "assistant", "content": "mut"})
        original.reward["score"] = 0.0
        original.metadata["nested"].append(3)
        original.train_metadata["tag"].append("b")
        original.multimodal_inputs["images"].append("b.png")
        original.multimodal_train_inputs["pixel_values"].zero_()
        original.weight_versions[0].spans.append(WeightVersionSpan("1", 5, 6))
        original.spec_info.spec_verify_ct = 99
        original.prefix_cache_info.cached_tokens = 99
        original.rollout_routed_experts = None

        assert cloned.tokens == [1, 2, 3, 4, 5]
        assert cloned.loss_mask == [1, 0]
        assert cloned.rollout_log_probs == [-0.1, -0.2]
        assert cloned.teacher_log_probs == [-0.3, -0.4]
        assert cloned.opd_reverse_kl == [0.01, 0.02]
        assert cloned.prompt == [{"role": "user", "content": "hi"}]
        assert cloned.reward == {"score": 1.0}
        assert cloned.metadata["nested"] == [1, 2]
        assert cloned.metadata["fn"](41) == 42
        assert cloned.train_metadata == {"tag": ["a"]}
        assert cloned.multimodal_inputs == {"images": ["a.png"]}
        assert torch.equal(cloned.multimodal_train_inputs["pixel_values"], torch.ones(2, 3))
        assert len(cloned.weight_versions[0].spans) == 1
        assert cloned.spec_info.spec_verify_ct == 3
        assert cloned.prefix_cache_info.cached_tokens == 12

        # Large immutable replay buffers are shared without duplicating GBs of memory.
        assert cloned.rollout_routed_experts is re_arr
        assert cloned.rollout_topk_token_ids is topk_ids
        assert cloned.rollout_topk_log_probs is topk_lps
        assert cloned.rollout_indexer_topk is indexer
        assert cloned.rollout_sampling_mask is mask

    def test_capture_skips_regenerated_inline_replay_without_ownership_checker(self, tmp_path: Path) -> None:
        """Under --use-output-store, inline replay batches without store refs are discarded by load() anyway."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args(use_output_store=True))
        inline = Sample(
            index=7,
            tokens=list(range(1000)),
            rollout_routed_experts=np.zeros((999, 2, 2), dtype=np.int32),
        )
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[inline], metadata={"k": "v"})

        assert snapshotter._snapshots == {}
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args(use_output_store=True))
        restored.load(tmp_path)
        assert restored.get(trainer_model_id=None, rollout_id=3) is None

    def test_capture_keeps_only_lightweight_stubs_for_output_store_ref_batches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Store-ref batches drop tokens/metadata at capture while preserving ref cleanup on restore."""
        monkeypatch.setattr(dropped, "_dropped", {})
        sample = sample_owning("stored-key")
        sample.index = 7
        sample.tokens = list(range(1000))
        sample.loss_mask = [1] * 500
        sample.rollout_log_probs = [-0.1] * 500

        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args(use_output_store=True))
        snapshotter.capture(trainer_model_id=None, rollout_id=4, data=[sample], metadata={"heavy": [1, 2, 3]})

        captured_entry = next(iter(snapshotter._snapshots.values()))
        assert captured_entry.data[0].tokens == []
        assert captured_entry.data[0].loss_mask is None
        assert captured_entry.metadata == {}
        assert captured_entry.data[0].rollout_store_plan is sample.rollout_store_plan

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args(use_output_store=True))
        restored.load(tmp_path)
        assert restored.get(trainer_model_id=None, rollout_id=4) is None
        assert list(take_dropped_refs()) == ["stored-key"]
