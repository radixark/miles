from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from miles.ray.rollout.output_snapshotter import _MAX_RETAINED_OUTPUTS, _RolloutExecutorOutputSnapshotter
from miles.utils.types import Sample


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

    def test_captured_replay_arrays_are_shared_readonly_without_copying_and_views_stay_isolated(
        self, tmp_path: Path
    ) -> None:
        """Owned and bytes-backed replay ndarrays are shared read-only; writable-backed views are still copied."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        owned = np.arange(12, dtype=np.int32).reshape(3, 2, 2).copy()
        bytes_backed = np.frombuffer(owned.tobytes(), dtype=np.int32).reshape(3, 2, 2)
        backing = np.arange(12, dtype=np.int32).reshape(3, 2, 2)
        writable_view = backing[:]
        ro_view_of_writable = backing[:]
        ro_view_of_writable.setflags(write=False)

        samples = [
            Sample(index=1, rollout_routed_experts=owned, rollout_indexer_topk=bytes_backed),
            Sample(index=2, rollout_routed_experts=writable_view, rollout_indexer_topk=ro_view_of_writable),
        ]
        snapshotter.capture(trainer_model_id=None, rollout_id=1, data=samples, metadata={})

        snap_samples = next(iter(snapshotter._snapshots.values())).data
        assert snap_samples[0].rollout_routed_experts is owned
        assert not owned.flags.writeable
        assert snap_samples[0].rollout_indexer_topk is bytes_backed
        with pytest.raises(ValueError, match="read-only"):
            owned[0, 0, 0] = 99

        # Writable-backed views must be copied so mutating the external backing buffer cannot alter the snapshot.
        assert snap_samples[1].rollout_routed_experts is not writable_view
        assert snap_samples[1].rollout_indexer_topk is not ro_view_of_writable
        backing[0, 0, 0] = 777
        assert snap_samples[1].rollout_routed_experts[0, 0, 0] == 0
        assert snap_samples[1].rollout_indexer_topk[0, 0, 0] == 0

        # Replacing the attribute on the caller's Sample does not alter the snapshot, and save/load round-trips cleanly.
        samples[0].rollout_routed_experts = np.ones((3, 2, 2), dtype=np.int32)
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        out = restored.get(trainer_model_id=None, rollout_id=1)
        np.testing.assert_array_equal(
            out.data[0].rollout_routed_experts, np.arange(12, dtype=np.int32).reshape(3, 2, 2)
        )
        assert (
            out.data[0].rollout_routed_experts
            is next(iter(restored._snapshots.values())).data[0].rollout_routed_experts
        )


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
