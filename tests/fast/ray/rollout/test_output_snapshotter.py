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

    @pytest.mark.parametrize("readonly_owner", [False, True])
    def test_capture_isolates_owned_arrays_from_existing_writable_views(
        self, tmp_path: Path, readonly_owner: bool
    ) -> None:
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        expected = np.arange(6, dtype=np.uint8).reshape(2, 1, 3)
        owner = expected.copy()
        alias = owner[:, 0, :]
        if readonly_owner:
            owner.setflags(write=False)
        sample = Sample(rollout_routed_experts=owner)
        snapshotter.capture(trainer_model_id=None, rollout_id=5, data=[sample], metadata={})

        # Marking the owner read-only never revokes write access through an earlier view.
        alias[0, 0] = 99
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        replayed = restored.get(trainer_model_id=None, rollout_id=5).data[0]
        np.testing.assert_array_equal(replayed.rollout_routed_experts, expected)
        assert owner.flags.writeable == (not readonly_owner)

    def test_sharing_immutable_bytes_keeps_array_shapes_independent(self, tmp_path: Path) -> None:
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        experts = np.frombuffer(bytes(range(6)), dtype=np.uint8).reshape(2, 1, 3)
        sample = Sample(rollout_routed_experts=experts)
        snapshotter.capture(trainer_model_id=None, rollout_id=5, data=[sample], metadata={})
        captured = snapshotter._snapshots[(None, 5)].data[0].rollout_routed_experts
        assert np.shares_memory(captured, experts)
        experts.shape = (6,)
        assert captured.shape == (2, 1, 3)

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        replayed = restored.get(trainer_model_id=None, rollout_id=5).data[0]
        replayed.rollout_routed_experts.shape = (6,)
        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)
        assert resumed.get(trainer_model_id=None, rollout_id=5).data[0].rollout_routed_experts.shape == (2, 1, 3)

    def test_scalar_lists_and_ndarrays_are_isolated(self, tmp_path: Path) -> None:
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        owned = np.arange(6, dtype=np.uint8).reshape(2, 3).copy()
        raw_bytes = np.array([10, 20, 30], dtype=np.int32).tobytes()
        bytes_view = np.frombuffer(raw_bytes, dtype=np.int32).reshape(1, 3)
        backing = np.arange(8, dtype=np.float32)
        writable_view = backing[2:6].reshape(2, 2)
        ro_backing = np.arange(4, dtype=np.int32)
        ro_view_of_writable = ro_backing[1:3]
        ro_view_of_writable.setflags(write=False)
        obj_arr = np.array([{"k": "v"}], dtype=object)

        sample = Sample(
            index=1,
            tokens=[1, 2],
            loss_mask=[0, 1],
            rollout_log_probs=[-0.5],
            teacher_log_probs=[-0.4],
            opd_reverse_kl=[0.1],
            rollout_routed_experts=owned,
            rollout_indexer_topk=bytes_view,
            rollout_topk_log_probs=writable_view,
            rollout_topk_token_ids=ro_view_of_writable,
            metadata={"nested": [1], "obj": obj_arr},
        )
        snapshotter.capture(trainer_model_id=None, rollout_id=5, data=[sample], metadata={"m": [1]})

        captured = snapshotter._snapshots[(None, 5)].data[0]
        owned[0, 0] = 99
        assert not captured.rollout_routed_experts.flags.writeable
        assert np.shares_memory(captured.rollout_indexer_topk, bytes_view)
        assert not captured.rollout_indexer_topk.flags.writeable

        # Views backed by a writable buffer (even read-only views) are copied and frozen so base writes stay isolated.
        backing[:] = -1.0
        ro_backing[:] = -9
        np.testing.assert_array_equal(captured.rollout_topk_log_probs, np.array([[2.0, 3.0], [4.0, 5.0]], np.float32))
        assert not captured.rollout_topk_log_probs.flags.writeable
        assert captured.rollout_topk_token_ids is not ro_view_of_writable
        np.testing.assert_array_equal(captured.rollout_topk_token_ids, np.array([1, 2], np.int32))
        assert not captured.rollout_topk_token_ids.flags.writeable

        # Scalar lists and nested/object metadata are isolated from caller mutations.
        sample.tokens.append(99)
        sample.loss_mask.append(0)
        sample.rollout_log_probs.append(-9.0)
        sample.teacher_log_probs.append(-9.0)
        sample.opd_reverse_kl.append(9.0)
        sample.metadata["nested"].append(2)
        obj_arr[0]["k"] = "mutated"

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        replayed_entry = restored.get(trainer_model_id=None, rollout_id=5)
        replayed = replayed_entry.data[0]
        assert replayed.tokens == [1, 2]
        assert replayed.loss_mask == [0, 1]
        assert replayed.rollout_log_probs == [-0.5]
        assert replayed.teacher_log_probs == [-0.4]
        assert replayed.opd_reverse_kl == [0.1]
        assert replayed.metadata["nested"] == [1]
        assert replayed.metadata["obj"][0]["k"] == "v"
        np.testing.assert_array_equal(replayed.rollout_routed_experts, np.arange(6, dtype=np.uint8).reshape(2, 3))
        assert not replayed.rollout_routed_experts.flags.writeable

        # Mutating the replayed entry must not affect the snapshot retained in restored._snapshots for a later save().
        with pytest.raises(ValueError, match="read-only"):
            replayed.rollout_routed_experts[0, 0] = 7
        with pytest.raises(ValueError, match="read-only"):
            replayed.rollout_indexer_topk[0, 0] = 7
        with pytest.raises(ValueError, match="read-only"):
            replayed.rollout_topk_log_probs[0, 0] = 7.0
        with pytest.raises(ValueError, match="read-only"):
            replayed.rollout_topk_token_ids[0] = 7
        replayed.tokens.append(100)
        replayed.loss_mask.append(0)
        replayed.rollout_log_probs.append(-10.0)
        replayed.teacher_log_probs.append(-10.0)
        replayed.opd_reverse_kl.append(10.0)
        replayed.metadata["nested"].append(3)
        replayed.metadata["obj"][0]["k"] = "replayed-mutated"
        replayed_entry.metadata["m"].append(2)
        replayed_copy = replayed.rollout_routed_experts.copy()
        replayed_copy[0, 0] = 42
        replayed.rollout_routed_experts = replayed_copy

        resaved_dir = tmp_path / "resaved"
        resaved_dir.mkdir()
        restored.save(resaved_dir)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(resaved_dir)
        resumed_entry = resumed.get(trainer_model_id=None, rollout_id=5)
        resumed_sample = resumed_entry.data[0]
        assert resumed_sample.tokens == [1, 2]
        assert resumed_sample.loss_mask == [0, 1]
        assert resumed_sample.rollout_log_probs == [-0.5]
        assert resumed_sample.teacher_log_probs == [-0.4]
        assert resumed_sample.opd_reverse_kl == [0.1]
        assert resumed_sample.metadata["nested"] == [1]
        assert resumed_sample.metadata["obj"][0]["k"] == "v"
        assert resumed_entry.metadata == {"m": [1]}
        np.testing.assert_array_equal(
            resumed_sample.rollout_routed_experts, np.arange(6, dtype=np.uint8).reshape(2, 3)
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
