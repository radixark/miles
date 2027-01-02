"""Tests for event_analyzer rules/inference_engine_weight_checksum_consistency."""

from datetime import datetime, timezone

from miles.utils.audit_utils.event_analyzer.rules.inference_engine_weight_checksum_consistency import check
from miles.utils.audit_utils.event_logger.models import InferenceEngineWeightChecksumEvent
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity

_FIXED_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _make_event(
    *, rollout_id: int, engine_checksums: list[dict[str, str]], layouts: list[str] | None = None
) -> InferenceEngineWeightChecksumEvent:
    return InferenceEngineWeightChecksumEvent(
        timestamp=_FIXED_TS,
        source=SimpleProcessIdentity(component="main"),
        rollout_id=rollout_id,
        weight_version=rollout_id + 1,
        debug_trainer_load_state_timestamp=0.0,
        debug_weight_update_id=f"update-{rollout_id + 1}",
        engine_snapshots=[
            dict(
                cell_id=f"cell-{index}",
                workers_hash=f"incarnation-{index}",
                tensor_checksums=checksums,
                layout=layouts[index] if layouts else "",
            )
            for index, checksums in enumerate(engine_checksums)
        ],
    )


class TestCheck:
    def test_empty_events_no_mismatches(self) -> None:
        """No engine checksum events means nothing to check."""
        assert check([]) == []

    def test_single_engine_no_comparison(self) -> None:
        """A single engine has no peer to compare against."""
        events = [_make_event(rollout_id=0, engine_checksums=[{"rank0/w": "aaa"}])]
        assert check(events) == []

    def test_matching_engines_no_mismatches(self) -> None:
        """All engines holding identical checksums produce no issues."""
        events = [
            _make_event(rollout_id=0, engine_checksums=[{"rank0/w": "aaa"}, {"rank0/w": "aaa"}, {"rank0/w": "aaa"}])
        ]
        assert check(events) == []

    def test_tensor_mismatch_reports_engine_and_tensor(self) -> None:
        """A single differing tensor on one engine is reported with engine and tensor labels."""
        events = [_make_event(rollout_id=5, engine_checksums=[{"rank0/w": "aaa"}, {"rank0/w": "zzz"}])]
        mismatches = check(events)
        assert len(mismatches) == 1
        assert mismatches[0].key == "rank0/w"
        assert mismatches[0].label_a == "version_6/cell_cell-0"
        assert mismatches[0].label_b == "version_6/cell_cell-1"

    def test_missing_tensor_on_one_engine_detected(self) -> None:
        """A tensor present on engine 0 but absent on engine 1 is a mismatch."""
        events = [
            _make_event(rollout_id=0, engine_checksums=[{"rank0/w": "aaa", "rank0/b": "bbb"}, {"rank0/w": "aaa"}])
        ]
        mismatches = check(events)
        assert any(m.key == "rank0/b" and "<missing>" in m.value_b for m in mismatches)

    def test_all_engines_compared_against_first(self) -> None:
        """Every engine is compared against engine 0; a later engine's diff names engine_2."""
        events = [
            _make_event(rollout_id=0, engine_checksums=[{"rank0/w": "aaa"}, {"rank0/w": "aaa"}, {"rank0/w": "bbb"}])
        ]
        mismatches = check(events)
        assert len(mismatches) == 1
        assert mismatches[0].label_a == "version_1/cell_cell-0"
        assert mismatches[0].label_b == "version_1/cell_cell-2"

    def test_startup_sync_mismatch_labelled_with_the_id_before_the_first_rollout(self) -> None:
        """The out-of-loop startup sync is stamped -1, and its engines are checked like any other rollout's."""
        events = [_make_event(rollout_id=-1, engine_checksums=[{"rank0/w": "aaa"}, {"rank0/w": "zzz"}])]
        mismatches = check(events)
        assert len(mismatches) == 1
        assert mismatches[0].label_a == "version_0/cell_cell-0"
        assert mismatches[0].label_b == "version_0/cell_cell-1"

    def test_only_mismatched_rollout_reported(self) -> None:
        """Each rollout is its own event; only the inconsistent rollout yields issues."""
        events = [
            _make_event(rollout_id=0, engine_checksums=[{"rank0/w": "aaa"}, {"rank0/w": "aaa"}]),
            _make_event(rollout_id=1, engine_checksums=[{"rank0/w": "aaa"}, {"rank0/w": "zzz"}]),
        ]
        mismatches = check(events)
        assert len(mismatches) == 1
        assert "version_2/" in mismatches[0].label_a

    def test_engines_are_compared_only_with_engines_of_their_own_layout(self) -> None:
        """Rank 0 holds the whole tensor at TP1 and half of it at TP2, so comparing them stopped healthy runs; a stale
        engine must still be found among its equals."""
        tp1, tp2, stale = {"rank0/w": "whole"}, {"rank0/w": "half-0", "rank1/w": "half-1"}, {"rank0/w": "old"}
        layouts = ["tp1-dp1-pp1", "tp2-dp1-pp1", "tp1-dp1-pp1"]

        assert check([_make_event(rollout_id=0, engine_checksums=[tp1, tp2, tp1], layouts=layouts)]) == []

        [mismatch] = check([_make_event(rollout_id=0, engine_checksums=[tp1, tp2, stale], layouts=layouts)])
        assert (mismatch.label_a, mismatch.label_b) == ("version_1/cell_cell-0", "version_1/cell_cell-2")
