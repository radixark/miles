"""Unit tests for HF-namespace atomic grouping and size packing."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["weight-update"])


import pytest
import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import (
    AtomicUpdateGroup,
    ReplicaSpread,
    assemble_atomic_update_groups,
    pack_units_by_size,
)


def _unit(*names, numel=4):
    return [(name, torch.zeros(numel, dtype=torch.uint8)) for name in names]


PAIR_GROUP = AtomicUpdateGroup("pair", (".b.weight", ".c.weight"))


class TestAssembleAtomicUpdateGroups:
    def test_ungrouped_units_stream_through(self):
        optional = AtomicUpdateGroup("pair", (".b.weight", ".c.weight"), optional=True)
        units = [_unit("layers.0.a.weight"), _unit("layers.1.a.weight")]
        out = list(assemble_atomic_update_groups(units, [optional]))
        assert [[n for n, _ in u] for u in out] == [["layers.0.a.weight"], ["layers.1.a.weight"]]

    def test_group_members_merge_into_one_unit(self):
        units = [_unit("layers.0.a.weight"), _unit("layers.0.b.weight"), _unit("layers.0.c.weight")]
        out = list(assemble_atomic_update_groups(units, [PAIR_GROUP]))
        assert [[n for n, _ in u] for u in out] == [
            ["layers.0.a.weight"],
            ["layers.0.b.weight", "layers.0.c.weight"],
        ]

    def test_merge_is_per_prefix_instance(self):
        units = [
            _unit("layers.0.b.weight"),
            _unit("layers.1.b.weight"),
            _unit("layers.1.c.weight"),
            _unit("layers.0.c.weight"),
        ]
        out = list(assemble_atomic_update_groups(units, [PAIR_GROUP]))
        assert [[n for n, _ in u] for u in out] == [
            ["layers.1.b.weight", "layers.1.c.weight"],
            ["layers.0.b.weight", "layers.0.c.weight"],
        ]

    def test_quant_scales_ride_inside_the_matching_unit(self):
        """A unit is matched by any member; non-matching members (scales) come along."""
        units = [
            _unit("layers.0.b.weight", "layers.0.b.weight_scale_inv"),
            _unit("layers.0.c.weight", "layers.0.c.weight_scale_inv"),
        ]
        out = list(assemble_atomic_update_groups(units, [PAIR_GROUP]))
        assert [[n for n, _ in u] for u in out] == [
            [
                "layers.0.b.weight",
                "layers.0.b.weight_scale_inv",
                "layers.0.c.weight",
                "layers.0.c.weight_scale_inv",
            ]
        ]

    def test_empty_units_are_skipped(self):
        out = list(assemble_atomic_update_groups([[], _unit("layers.0.a.weight")], []))
        assert [[n for n, _ in u] for u in out] == [["layers.0.a.weight"]]

    def test_incomplete_group_raises_at_end_of_stream(self):
        with pytest.raises(AssertionError, match="Incomplete atomic update groups"):
            list(assemble_atomic_update_groups([_unit("layers.0.b.weight")], [PAIR_GROUP]))

    def test_required_group_matching_nothing_raises(self):
        with pytest.raises(AssertionError, match="matched no params"):
            list(assemble_atomic_update_groups([_unit("layers.0.a.weight")], [PAIR_GROUP]))

    def test_optional_group_matching_nothing_passes(self):
        optional = AtomicUpdateGroup("pair", (".b.weight", ".c.weight"), optional=True)
        out = list(assemble_atomic_update_groups([_unit("layers.0.a.weight")], [optional]))
        assert len(out) == 1

    def test_unit_matching_two_suffixes_raises(self):
        with pytest.raises(AssertionError, match="matches multiple"):
            list(assemble_atomic_update_groups([_unit("layers.0.b.weight", "layers.0.c.weight")], [PAIR_GROUP]))

    def test_invalid_group_specs_raise(self):
        for groups, error in [
            ([AtomicUpdateGroup("empty", ())], "has no suffixes"),
            ([AtomicUpdateGroup("dup", (".a", ".a"))], "duplicate suffixes"),
            ([AtomicUpdateGroup("k", (".a",)), AtomicUpdateGroup("k", (".b",))], "Duplicate atomic update group keys"),
        ]:
            with pytest.raises(AssertionError, match=error):
                list(assemble_atomic_update_groups([], groups))


class TestPackUnitsBySize:
    def test_packs_up_to_max_bytes(self):
        units = [_unit("a", numel=4), _unit("b", numel=4), _unit("c", numel=4)]
        out = list(pack_units_by_size(units, max_bytes=9))
        assert [[n for n, _ in u] for u in out] == [["a", "b"], ["c"]]

    def test_never_splits_a_unit(self):
        units = [_unit("a", numel=4), _unit("b1", "b2", numel=4)]
        out = list(pack_units_by_size(units, max_bytes=6))
        assert [[n for n, _ in u] for u in out] == [["a"], ["b1", "b2"]]

    def test_empty_stream_yields_nothing(self):
        assert list(pack_units_by_size([], max_bytes=8)) == []


class TestReplicaSpread:
    def test_each_unit_goes_to_the_replica_holding_the_fewest_bytes(self):
        spread = ReplicaSpread(2, [])

        replicas = [spread.assign(_unit(f"w{i}", numel=numel)) for i, numel in enumerate([8, 2, 2, 2, 4])]

        # 8 | 2, 2, 2 | then 4 joins the 6-byte replica rather than the 8-byte one
        assert replicas == [0, 1, 1, 1, 1]

    def test_replicas_fed_the_same_stream_agree(self):
        units = [_unit(f"w{i}", numel=1 + i % 5) for i in range(40)]

        first, second = (
            [spread.assign(unit) for unit in units] for spread in (ReplicaSpread(3, []), ReplicaSpread(3, []))
        )

        assert first == second
        assert set(first) == {0, 1, 2}

    def test_an_atomic_update_group_stays_on_one_replica(self):
        spread = ReplicaSpread(2, [PAIR_GROUP])

        first_member = spread.assign(_unit("layers.0.b.weight", numel=8))
        other_layer = spread.assign(_unit("layers.1.b.weight", numel=2))
        # the replica holding fewer bytes is the other one; the group still decides
        second_member = spread.assign(_unit("layers.0.c.weight", numel=2))

        assert (first_member, other_layer, second_member) == (0, 1, 0)
