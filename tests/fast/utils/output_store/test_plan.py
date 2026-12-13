"""Seg / Segments / StorePlan: edits read only refs; materialize reads objects given as plain dicts."""

import itertools
import json
import sys
import types
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pytest
import torch

from miles.utils.output_store.plan import (
    FIELDS,
    MASK_LENGTHS,
    MASK_SUPPORT_LOGPROBS,
    MASK_TOKEN_IDS,
    ForwardSegments,
    IndexerTopkSegments,
    RoutedExpertsSegments,
    RowRead,
    SamplingMaskSegments,
    Seg,
    StorePlan,
    StorePlanError,
    combine_plans,
    store_reads,
    store_ref_from_dict,
)

R3, INDEXER, MASK = (cls.name for cls in FIELDS)
ALL = {R3, INDEXER, MASK}


class Spec(NamedTuple):
    name: str
    dtype: str
    shape: tuple[int, ...]


class Ref(NamedTuple):
    key: str
    fields: tuple[Spec, ...]

    def to_builtins(self) -> dict:
        # As StoreRef.to_builtins: tuple-typed fields stay tuples.
        return {"key": self.key, "fields": tuple(spec._asdict() for spec in self.fields)}

    @classmethod
    def from_builtins(cls, value: dict) -> "Ref":
        return cls(value["key"], tuple(Spec(f["name"], f["dtype"], tuple(f["shape"])) for f in value["fields"]))


def part(name: str, shape: tuple[int, ...], dtype: str = "int32", *, start: int = 0) -> Spec:
    """The spec of a forward field's part holding streams ``[start, start + shape[1])``."""
    return Spec(f"{name}.{start}-{start + shape[1]}", dtype, shape)


def stored_parts(name: str, rows: np.ndarray, splits: list[int]) -> dict[str, np.ndarray]:
    """A forward field's parts as SGLang stores them, split at ``splits`` along the stream axis."""
    edges = [0, *splits, rows.shape[1]]
    return {f"{name}.{a}-{b}": np.ascontiguousarray(rows[:, a:b]) for a, b in itertools.pairwise(edges)}


def fake_store_refs(monkeypatch) -> None:
    """CPU CI has no radix_transfer_plugins: refs read back as ``Ref`` wherever they are decoded."""
    module = types.ModuleType("radix_transfer_plugins")
    module.StoreRef = Ref
    monkeypatch.setitem(sys.modules, "radix_transfer_plugins", module)


def ref(key: str, *, seq_rows: int | None = None, mask_rows: int | None = None) -> Ref:
    specs = []
    if seq_rows is not None:
        specs.append(part(R3, (seq_rows, 2, 4)))
        specs.append(part(INDEXER, (seq_rows, 2, 8)))
    if mask_rows is not None:
        specs.append(Spec(MASK_LENGTHS, "int32", (mask_rows,)))
        specs.append(Spec(MASK_TOKEN_IDS, "int32", (3 * mask_rows,)))
        specs.append(Spec(MASK_SUPPORT_LOGPROBS, "float32", (3 * mask_rows,)))
    return Ref(key, tuple(specs))


def request(names=ALL, **extra) -> dict:
    """The request fields that ask SGLang for ``names``."""
    return {cls.request_key: True for cls in FIELDS if cls.name in names} | extra


def response(key: str, *, prompt: int, output: int, requested=ALL, **kwargs) -> StorePlan:
    return StorePlan.from_response(
        ref(key, seq_rows=prompt + output - 1, mask_rows=output),
        request=request(requested),
        num_tokens=prompt + output,
        response_length=output,
        **kwargs,
    )


def segs(plan: StorePlan, name: str) -> list[tuple[str | None, int, int]]:
    return [(None if seg.ref is None else seg.ref.key, seg.start, seg.end) for seg in plan.fields[name].segs]


class TestFromResponse:
    def test_requested_fields_take_every_row_of_the_object(self):
        plan = response("a", prompt=3, output=2)
        assert segs(plan, R3) == [("a", 0, 4)] and segs(plan, INDEXER) == [("a", 0, 4)]
        assert segs(plan, MASK) == [("a", 0, 2)]
        assert [r.key for r in plan.owned_refs] == ["a"]
        assert isinstance(plan.fields[R3], RoutedExpertsSegments)
        assert isinstance(plan.fields[INDEXER], IndexerTopkSegments)
        assert isinstance(plan.fields[MASK], SamplingMaskSegments)

    def test_unrequested_fields_are_absent_and_requested_ones_must_be_stored(self):
        plan = response("a", prompt=3, output=2, requested={MASK})
        assert list(plan.fields) == [MASK]
        with pytest.raises(StorePlanError, match="asked for routed_experts"):
            StorePlan.from_response(ref("a", mask_rows=2), request=request({R3}), num_tokens=5, response_length=2)

    def test_a_no_output_abort_may_store_nothing(self):
        # Aborted in SGLang's waiting queue: no forward ran, and no ref came back.
        plan = StorePlan.from_response(None, request=request(), num_tokens=3, response_length=0, no_output_abort=True)
        assert plan.fields == {
            R3: RoutedExpertsSegments(),
            INDEXER: IndexerTopkSegments(),
            MASK: SamplingMaskSegments(),
        }
        assert plan.owned_refs == ()
        # Aborted after its prefill: the forward rows are stored, the mask is not.
        prefilled = StorePlan.from_response(
            ref("a", seq_rows=2), request=request({R3, MASK}), num_tokens=3, response_length=0, no_output_abort=True
        )
        assert segs(prefilled, R3) == [("a", 0, 2)] and segs(prefilled, MASK) == []
        with pytest.raises(StorePlanError, match="asked for routed_experts"):
            StorePlan.from_response(None, request=request(), num_tokens=3, response_length=0)
        with pytest.raises(StorePlanError, match="asked for routed_experts"):
            StorePlan.from_response(
                ref("a", mask_rows=0),
                request=request({R3, MASK}),
                num_tokens=3,
                response_length=0,
                no_output_abort=True,
            )

    def test_row_counts_are_checked_against_the_sample(self):
        with pytest.raises(StorePlanError, match="has 4 rows; expected 5"):
            StorePlan.from_response(ref("a", seq_rows=4), request=request({R3}), num_tokens=6, response_length=2)
        with pytest.raises(StorePlanError, match="has 3 rows; expected 2"):
            StorePlan.from_response(ref("a", mask_rows=3), request=request({MASK}), num_tokens=5, response_length=2)

    def test_an_incremental_forward_covers_only_its_new_rows(self):
        # The object of routed experts starts at sequence position 4; indexer top-k always covers all of it.
        b = Ref("b", (part(R3, (6, 2, 4)), part(INDEXER, (10, 2, 8))))
        plan = StorePlan.from_response(
            b, request=request({R3, INDEXER}, routed_experts_start_len=4), num_tokens=11, response_length=1
        )
        assert segs(plan, R3) == [(None, 0, 4), ("b", 0, 6)] and segs(plan, INDEXER) == [("b", 0, 10)]
        plan.validate(num_tokens=11, response_length=1)
        with pytest.raises(StorePlanError, match="has 6 rows; expected 7"):
            StorePlan.from_response(
                b, request=request({R3}, routed_experts_start_len=3), num_tokens=11, response_length=1
            )


class TestEdits:
    def test_next_response_replaces_forward_rows_and_appends_mask_rows(self):
        first = response("a", prompt=3, output=2)
        second = response("b", prompt=5, output=3)  # its forward covered the whole sequence again

        plan = first.append_response(second)

        assert segs(plan, R3) == [("b", 0, 7)] and segs(plan, MASK) == [("a", 0, 2), ("b", 0, 3)]
        assert [r.key for r in plan.owned_refs] == ["a", "b"]  # the replaced object stays owned

    def test_an_incremental_forward_keeps_the_rows_before_it(self):
        turn1 = response("a", prompt=3, output=2, requested={R3, MASK})  # forward rows 0..3
        # 3 observation tokens, then a turn over 8 input tokens and 1 output token (forward rows 0..7),
        # whose object stores rows 4..7 only.
        b = Ref("b", (part(R3, (4, 2, 4)), Spec(MASK_LENGTHS, "int32", (1,)), Spec(MASK_TOKEN_IDS, "int32", (3,))))
        turn2 = StorePlan.from_response(
            b, request=request({R3, MASK}, routed_experts_start_len=4), num_tokens=9, response_length=1
        )

        plan = turn1.merge_turn(turn2, observation_tokens=3)

        assert segs(plan, R3) == [("a", 0, 4), ("b", 0, 4)]
        assert segs(plan, MASK) == [("a", 0, 2), (None, 0, 3), ("b", 0, 1)]
        plan.validate(num_tokens=9, response_length=6)

    def test_an_incremental_forward_needs_every_row_before_it(self):
        # Rows 0..3 came before, but the next object starts at position 5: a row is missing.
        before = response("a", prompt=3, output=2, requested={R3})
        later = StorePlan.from_response(
            Ref("b", (part(R3, (3, 2, 4)),)),
            request=request({R3}, routed_experts_start_len=5),
            num_tokens=9,
            response_length=1,
        )
        with pytest.raises(StorePlanError, match="continues from row 5, but only 4 rows precede it"):
            before.append_response(later)
        # Nothing precedes the first response of a sample.
        with pytest.raises(StorePlanError, match="continues from row 5, but only 0 rows precede it"):
            RoutedExpertsSegments().append(later.fields[R3])

    def test_a_tool_observation_adds_ref_less_rows_to_every_field(self):
        plan = response("a", prompt=3, output=2).insert_tokens(3)
        assert segs(plan, R3) == segs(plan, INDEXER) == [("a", 0, 4), (None, 0, 3)]
        assert segs(plan, MASK) == [("a", 0, 2), (None, 0, 3)]
        plan.validate(num_tokens=8, response_length=5)
        assert plan.insert_tokens(0) == plan

    def test_an_incremental_forward_cannot_keep_rows_no_forward_ran(self):
        # 3 observation tokens after rows 0..3, but the next object starts at position 6.
        before = response("a", prompt=3, output=2, requested={R3}).insert_tokens(3)
        later = StorePlan.from_response(
            Ref("b", (part(R3, (3, 2, 4)),)),
            request=request({R3}, routed_experts_start_len=6),
            num_tokens=10,
            response_length=1,
        )
        with pytest.raises(StorePlanError, match="continues from row 6, past rows no forward ran"):
            before.append_response(later)

    def test_num_forwarded_rows_stops_before_ref_less_rows(self):
        assert RoutedExpertsSegments().num_forwarded_rows() == 0
        assert seq_rows_of(R3, ("a", 0, 4)).num_forwarded_rows() == 4
        assert seq_rows_of(R3, ("a", 0, 4), (None, 0, 3)).num_forwarded_rows() == 4
        assert seq_rows_of(R3, ("a", 0, 4), ("b", 0, 5), (None, 0, 2), (None, 0, 1)).num_forwarded_rows() == 9
        assert seq_rows_of(R3, (None, 0, 3)).num_forwarded_rows() == 0
        assert seq_rows_of(R3, (None, 0, 4), ("b", 0, 6)).num_forwarded_rows() == 0
        assert seq_rows_of(R3, ("a", 0, 4), (None, 0, 2), ("b", 0, 3)).num_forwarded_rows() == 4

    def test_session_merge_puts_forced_rows_between_turns_and_keeps_the_later_forward(self):
        turn1 = response("a", prompt=3, output=2)
        turn2 = response("b", prompt=8, output=1)  # 3 prompt + 2 output + 3 observation tokens

        plan = turn1.merge_turn(turn2, observation_tokens=3)

        assert segs(plan, R3) == [("b", 0, 8)]
        assert segs(plan, MASK) == [("a", 0, 2), (None, 0, 3), ("b", 0, 1)]
        plan.validate(num_tokens=9, response_length=6)

    def test_strip_tail_cuts_across_segments_and_keeps_every_ref(self):
        plan = response("a", prompt=3, output=2).merge_turn(response("b", prompt=8, output=1), observation_tokens=3)

        plan = plan.strip_tail(2)

        assert segs(plan, R3) == [("b", 0, 6)] and segs(plan, MASK) == [("a", 0, 2), (None, 0, 2)]
        assert [r.key for r in plan.owned_refs] == ["a", "b"]
        plan.validate(num_tokens=7, response_length=4)

    def test_adopted_refs_are_owned_but_unused(self):
        plan = response("a", prompt=3, output=2).adopt_refs([ref("x"), ref("a")])
        assert [r.key for r in plan.owned_refs] == ["a", "x"] and segs(plan, R3) == [("a", 0, 4)]

    def test_strict_field_rule(self):
        with_mask = response("a", prompt=3, output=2)
        without = response("b", prompt=5, output=1, requested={R3, INDEXER})
        with pytest.raises(StorePlanError, match="cannot combine"):
            with_mask.append_response(without)
        assert combine_plans(None, None, lambda a, b: a) is None
        with pytest.raises(StorePlanError, match="with output store data and one without"):
            combine_plans(with_mask, None, lambda a, b: a)


class TestReads:
    def test_only_the_arrays_the_rows_come_from_are_read_once_per_object(self):
        plan = response("a", prompt=3, output=2).merge_turn(response("b", prompt=8, output=1), observation_tokens=3)
        plan = plan.adopt_refs([ref("x", seq_rows=4)])

        reads = store_reads([plan, plan], support_topk=2)

        # Forward fields are read per micro batch, not here; "x" is owned but unused.
        assert {key: names for key, (_, names) in reads.items()} == {
            "a": [MASK_LENGTHS, MASK_TOKEN_IDS, MASK_SUPPORT_LOGPROBS],
            "b": [MASK_LENGTHS, MASK_TOKEN_IDS, MASK_SUPPORT_LOGPROBS],
        }
        assert reads["b"][0] is plan.fields[MASK].segs[-1].ref

    def test_plans_sharing_an_object_read_it_once(self):
        merged = response("a", prompt=3, output=2).merge_turn(response("b", prompt=8, output=1), observation_tokens=3)
        alone = response("a", prompt=3, output=2)

        reads = store_reads([merged, alone], support_topk=2)

        assert reads["a"][1] == [MASK_LENGTHS, MASK_TOKEN_IDS, MASK_SUPPORT_LOGPROBS]

    def test_support_log_probs_are_read_only_in_support_mode(self):
        # A selected-mode request: SGLang stores no support log-probs.
        selected = Ref("s", (Spec(MASK_LENGTHS, "int32", (2,)), Spec(MASK_TOKEN_IDS, "int32", (3,))))
        plan = StorePlan.from_response(selected, request=request({MASK}), num_tokens=5, response_length=2)

        assert store_reads([plan], support_topk=0)["s"][1] == [MASK_LENGTHS, MASK_TOKEN_IDS]
        # Asked for though the ref lacks them, so the read fails instead of materialize.
        assert store_reads([plan], support_topk=2)["s"][1] == [MASK_LENGTHS, MASK_TOKEN_IDS, MASK_SUPPORT_LOGPROBS]
        assert store_reads([StorePlan(fields={}, owned_refs=(ref("x"),))], support_topk=2) == {}


class TestValidate:
    def test_rows_must_match_the_sample(self):
        plan = response("a", prompt=3, output=2)
        plan.validate(num_tokens=5, response_length=2)
        with pytest.raises(StorePlanError, match="routed_experts has 4 rows; expected 5"):
            plan.validate(num_tokens=6, response_length=2)
        with pytest.raises(StorePlanError, match="sampling_mask has 2 rows; expected 3"):
            plan.validate(num_tokens=5, response_length=3)


class TestDict:
    @pytest.fixture(autouse=True)
    def _fake_refs(self, monkeypatch):
        fake_store_refs(monkeypatch)

    def test_round_trip_keeps_fields_forced_rows_empty_fields_and_unused_refs(self):
        plan = response("a", prompt=3, output=2).merge_turn(response("b", prompt=8, output=1), observation_tokens=3)
        plan = plan.adopt_refs([ref("x")])
        plan = replace(plan, fields={**plan.fields, INDEXER: IndexerTopkSegments()})

        value = plan.to_dict()

        assert value["fields"] == {
            R3: [["b", 0, 8]],
            INDEXER: [],
            MASK: [["a", 0, 2], [None, 0, 3], ["b", 0, 1]],
        }
        assert [r["key"] for r in value["refs"]] == ["a", "b", "x"]
        assert StorePlan.from_dict(value) == plan

    def test_the_dict_holds_json_types_only(self):
        # The train dict's msgpack codec packs with strict_types, which rejects tuples and numpy scalars.
        value = response("a", prompt=3, output=2).insert_tokens(2).to_dict()
        assert json.loads(json.dumps(value)) == value  # a tuple would come back as an unequal list

    def test_a_plan_without_fields_round_trips(self):
        plan = StorePlan(fields={}, owned_refs=(ref("a"),))
        assert StorePlan.from_dict(plan.to_dict()) == plan


def test_no_ref_stays_none():
    assert store_ref_from_dict(None) is None


def test_store_refs_round_trip():
    rtp = pytest.importorskip("radix_transfer_plugins")
    spec = rtp.FieldSpec(name=f"{R3}.0-2", dtype="int32", shape=(4, 2, 4), codec="raw", nbytes=128)
    plan = StorePlan.from_response(
        rtp.StoreRef(backend="mooncake", key="k", fields=(spec,)),
        request=request({R3}),
        num_tokens=5,
        response_length=2,
    )
    value = plan.to_dict()
    assert json.loads(json.dumps(value)) == value
    assert StorePlan.from_dict(value) == plan


# ============================== materialize ==============================


def opts(*, support_topk: int = 0, indexer_streams: int | None = None) -> dict:
    return dict(support_topk=support_topk, indexer_streams=indexer_streams)


def r3(rows: int, seed: int, streams: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 64, size=(rows, streams, 4), dtype=np.int32)


def mask_arrays(supports: list[list[int]], logprobs: list[list[float]] | None = None) -> dict[str, np.ndarray]:
    arrays = {
        MASK_LENGTHS: np.asarray([len(s) for s in supports], dtype=np.int32),
        MASK_TOKEN_IDS: np.asarray([t for s in supports for t in s], dtype=np.int32),
    }
    if logprobs is not None:
        arrays[MASK_SUPPORT_LOGPROBS] = np.asarray([v for r in logprobs for v in r], dtype=np.float32)
    return arrays


def rows_of(name: str, *segs: tuple[str, int, int]):
    cls = {cls.name: cls for cls in FIELDS}[name]
    return cls(tuple(Seg(None if key is None else ref(key), start, end) for key, start, end in segs))


def seq_rows_of(name: str, *segs: tuple[str | None, int, int], rows: int = 6):
    """Segments over objects that each hold ``rows`` forward rows."""
    cls = {cls.name: cls for cls in FIELDS}[name]
    return cls(tuple(Seg(None if key is None else ref(key, seq_rows=rows), start, end) for key, start, end in segs))


def read_rows(segments: ForwardSegments, objects: dict) -> np.ndarray:
    """All of a sample's rows from ``objects``, read part by part through ``range_reads`` as replay reads them."""
    return np.concatenate([read_part(segments, objects, block) for block in segments.parts()], axis=1)


def read_part(segments: ForwardSegments, objects: dict, block: tuple[int, int]) -> np.ndarray:
    dtype, row_shape = segments.row_format(block)
    name = segments.part_name(block)
    rows = np.empty((segments.num_rows(), *row_shape), dtype=dtype)
    dst = rows.reshape(-1).view(np.uint8)
    reads, pads = segments.range_reads([(0, segments.num_rows())], dst_offset=0, block=block)
    for read in reads:
        src = np.ascontiguousarray(objects[read.ref.key][name]).reshape(-1).view(np.uint8)
        dst[read.dst_offset : read.dst_offset + read.nbytes] = src[read.src_offset : read.src_offset + read.nbytes]
    # Inserted rows no forward ran, as _BlockRegion.rows pads them.
    for start, end in pads:
        rows[start:end] = -1
    return rows


class TestMaterializeForward:
    def test_the_column_is_the_segments_and_nothing_is_read_whole(self):
        segments = seq_rows_of(R3, ("a", 0, 4), ("b", 0, 6))

        columns = segments.materialize({}, response_tokens=np.empty(0), **opts())

        assert columns == {"rollout_routed_experts": segments}
        plan = StorePlan(fields={R3: segments}, owned_refs=())
        assert store_reads([plan], support_topk=0) == {}

    def test_all_zero_routed_experts_are_rejected_per_read(self):
        segments = seq_rows_of(R3, ("a", 0, 4))
        with pytest.raises(StorePlanError, match="all zeros"):
            segments.check_rows([np.zeros((3, 2, 4), dtype=np.int32)])
        # Expert 0 is valid: only rows that are all zeros are rejected.
        segments.check_rows([np.concatenate([np.zeros((2, 2, 4), dtype=np.int32), r3(1, 2)])])
        # So is a part of dense layers only, read with the rows of another part.
        segments.check_rows([np.zeros((3, 1, 4), dtype=np.int32), r3(3, 2, streams=1)])
        with pytest.raises(StorePlanError, match="all zeros"):
            segments.check_rows([np.zeros((3, 1, 4), dtype=np.int32), np.zeros((3, 1, 4), dtype=np.int32)])

    def test_indexer_streams_must_match_the_model(self):
        segments = seq_rows_of(INDEXER, ("a", 0, 3))
        assert segments.row_format((0, 2)) == (np.dtype("int32"), (2, 8))
        segments.materialize({}, response_tokens=np.empty(0), **opts(indexer_streams=2))
        with pytest.raises(StorePlanError, match="2 streams but the model has 4"):
            segments.materialize({}, response_tokens=np.empty(0), **opts(indexer_streams=4))


class TestRangeReads:
    ROW = 2 * 4 * 4  # bytes of an R3 row of ref(): 2 streams x 4 ids x int32

    def test_a_ranks_rows_come_from_each_segment_and_positions_past_the_rows_are_padding(self):
        # A two-turn session sample with T = 10: rows 0-5 in object a, rows 6-8 in object b.
        # cp 2 zigzag in chunks of 3: rank 0 holds positions [0, 3) and [9, 12), rank 1 [3, 6) and [6, 9).
        segments = seq_rows_of(R3, ("a", 0, 6), ("b", 0, 3))
        a, b = segments.segs[0].ref, segments.segs[1].ref
        row = self.ROW

        assert segments.range_reads([(0, 3), (9, 12)], dst_offset=0, block=(0, 2)) == (
            [RowRead(a, 0, 3 * row, 0)],
            [(3, 6)],
        )
        assert segments.range_reads([(3, 6), (6, 9)], dst_offset=64, block=(0, 2)) == (
            [RowRead(a, 3 * row, 3 * row, 64), RowRead(b, 0, 3 * row, 64 + 3 * row)],
            [],
        )

    def test_adjacent_rows_of_one_object_are_one_read(self):
        segments = seq_rows_of(R3, ("a", 1, 6), rows=8)
        a, row = segments.segs[0].ref, self.ROW
        # Local positions 2-3 then 3-5 (the last zigzag rank's two chunks) are object rows 3-6.
        assert segments.range_reads([(2, 3), (3, 5)], dst_offset=0, block=(0, 2)) == (
            [RowRead(a, 3 * row, 3 * row, 0)],
            [],
        )
        # Out of local order, two reads.
        assert segments.range_reads([(3, 5), (2, 3)], dst_offset=0, block=(0, 2)) == (
            [RowRead(a, 4 * row, 2 * row, 0), RowRead(a, 3 * row, row, 2 * row)],
            [],
        )

    def test_inserted_rows_are_padding_and_their_local_rows_come_back_as_pads(self):
        # Rows 0-3 in object a, then 2 inserted rows no forward ran; cp 2 zigzag in chunks of 2.
        segments = seq_rows_of(R3, ("a", 0, 4), (None, 0, 2))
        a, row = segments.segs[0].ref, self.ROW

        assert segments.range_reads([(0, 2), (6, 8)], dst_offset=0, block=(0, 2)) == (
            [RowRead(a, 0, 2 * row, 0)],
            [(2, 4)],
        )
        assert segments.range_reads([(2, 4), (4, 6)], dst_offset=0, block=(0, 2)) == (
            [RowRead(a, 2 * row, 2 * row, 0)],
            [(2, 4)],
        )
        objects = {"a": stored_parts(R3, r3(6, 1), [])}
        expected = np.concatenate([objects["a"][f"{R3}.0-2"][:4], np.full((2, 2, 4), -1, dtype=np.int32)])
        np.testing.assert_array_equal(read_rows(segments, objects), expected)

    def test_rows_no_object_holds_or_of_two_formats_cannot_be_read(self):
        with pytest.raises(StorePlanError, match="no object to read"):
            seq_rows_of(R3, (None, 0, 2), ("a", 0, 2)).range_reads([(0, 4)], dst_offset=0, block=(0, 2))
        mixed = RoutedExpertsSegments(
            (
                Seg(ref("a", seq_rows=2), 0, 2),
                Seg(ref("b", seq_rows=2)._replace(fields=(part(R3, (2, 2, 4), "int16"),)), 0, 2),
            )
        )
        with pytest.raises(StorePlanError, match="2 formats"):
            mixed.range_reads([(0, 4)], dst_offset=0, block=(0, 2))


class TestParts:
    """A forward field stored in parts along its stream axis, as SGLang splits it at ``replay_layer_splits``."""

    @staticmethod
    def split_ref(key: str, rows: int, *edges: int) -> Ref:
        """An object of R3 rows, 4 layers split at ``edges``."""
        bounds = [0, *edges, 4]
        return Ref(key, tuple(part(R3, (rows, b - a, 8), start=a) for a, b in itertools.pairwise(bounds)))

    def test_any_part_counts_the_rows_and_every_part_must_hold_them(self):
        plan = StorePlan.from_response(
            self.split_ref("a", 4, 1, 3),
            request=request({R3}, replay_layer_splits=[1, 3]),
            num_tokens=5,
            response_length=1,
        )
        assert segs(plan, R3) == [("a", 0, 4)]
        assert plan.fields[R3].parts() == [(0, 1), (1, 3), (3, 4)]
        short = Ref("a", (part(R3, (4, 2, 8)), part(R3, (3, 2, 8), start=2)))
        with pytest.raises(StorePlanError, match=r"stored routed_experts\.2-4 has 3 rows; expected 4"):
            StorePlan.from_response(
                short, request=request({R3}, replay_layer_splits=[2]), num_tokens=5, response_length=1
            )

    def test_routed_experts_must_be_split_where_the_request_asked(self):
        def stored(ref, splits):
            return StorePlan.from_response(
                ref, request=request({R3}, replay_layer_splits=splits), num_tokens=5, response_length=1
            )

        assert segs(stored(self.split_ref("a", 4, 1, 3), [1, 3]), R3) == [("a", 0, 4)]
        with pytest.raises(
            StorePlanError, match=r"split at layers \[\], but the request's replay_layer_splits are \[1, 3\]"
        ):
            stored(self.split_ref("a", 4), [1, 3])
        with pytest.raises(
            StorePlanError, match=r"split at layers \[2\], but the request's replay_layer_splits are \[\]"
        ):
            stored(self.split_ref("a", 4, 2), [])
        # Indexer parts are in indexer layers, which need not meet at the requested layers.
        indexer = Ref("a", (part(INDEXER, (4, 3, 8)),))
        plan = StorePlan.from_response(
            indexer, request=request({INDEXER}, replay_layer_splits=[2]), num_tokens=5, response_length=1
        )
        assert segs(plan, INDEXER) == [("a", 0, 4)]

    def test_an_unsplit_array_is_not_a_part(self):
        # What an SGLang without stored parts writes: the request's field is reported missing, with what is there.
        with pytest.raises(StorePlanError, match=r"has none: it holds \['routed_experts'\]"):
            StorePlan.from_response(
                Ref("a", (Spec(R3, "int32", (4, 4, 8)),)), request=request({R3}), num_tokens=5, response_length=1
            )

    def test_a_part_is_read_as_rows_of_its_streams(self):
        segments = RoutedExpertsSegments((Seg(self.split_ref("a", 6, 1, 3), 1, 5),))
        row = 2 * 8 * 4  # streams 1-3: 2 layers x 8 ids x int32
        assert segments.row_format((1, 3)) == (np.dtype("int32"), (2, 8))
        assert segments.range_reads([(1, 3)], dst_offset=16, block=(1, 3)) == (
            [RowRead(segments.segs[0].ref, 2 * row, 2 * row, 16)],
            [],
        )

    def test_a_block_that_is_not_a_stored_part_cannot_be_read(self):
        segments = RoutedExpertsSegments((Seg(self.split_ref("a", 6, 2), 0, 6),))
        with pytest.raises(
            StorePlanError, match=r"streams 0-1 are not a stored part: object a has parts \[\(0, 2\), \(2, 4\)\]"
        ):
            segments.range_reads([(0, 6)], dst_offset=0, block=(0, 1))
        wrong = RoutedExpertsSegments((Seg(Ref("a", (Spec(f"{R3}.0-2", "int32", (6, 3, 8)),)), 0, 6),))
        with pytest.raises(StorePlanError, match="has 3 streams; its name says 2"):
            wrong.row_format((0, 2))

    def test_every_object_of_a_sample_has_the_same_parts_covering_the_streams(self):
        same = RoutedExpertsSegments((Seg(self.split_ref("a", 4, 2), 0, 4), Seg(self.split_ref("b", 4, 2), 0, 4)))
        assert same.parts() == [(0, 2), (2, 4)]
        mixed = RoutedExpertsSegments((Seg(self.split_ref("a", 4, 2), 0, 4), Seg(self.split_ref("b", 4, 1), 0, 4)))
        with pytest.raises(StorePlanError, match="2 part layouts"):
            mixed.parts()
        gap = RoutedExpertsSegments((Seg(Ref("a", (part(R3, (4, 2, 8)), part(R3, (4, 1, 8), start=3))), 0, 4),))
        with pytest.raises(StorePlanError, match="do not cover its streams from 0 without a gap"):
            gap.parts()


class TestMaterializeMask:
    def test_forced_rows_hold_their_token_and_columns_match_the_inline_layout(self):
        objects = {"a": mask_arrays([[5, 6], [7, 8, 9]]), "b": mask_arrays([[11], [12, 13]])}
        # Sampled 6, 8; forced 40, 41; then row 1 of object b (sampled 13).
        plan = rows_of(MASK, ("a", 0, 2), (None, 0, 2), ("b", 1, 2))

        columns = plan.materialize(objects, response_tokens=np.asarray([6, 8, 40, 41, 13]), **opts())

        assert columns["rollout_sampling_mask_ids"].tolist() == [5, 6, 7, 8, 9, 40, 41, 12, 13]
        assert columns["rollout_sampling_mask_offsets"].tolist() == [0, 2, 5, 6, 7, 9]
        assert columns["rollout_sampling_mask_ids"].dtype == torch.int32
        assert columns["rollout_sampling_mask_offsets"].dtype == torch.int64
        assert "rollout_topk_token_ids" not in columns

    def test_support_mode_builds_the_top_k_candidates_with_forced_rows_empty(self):
        objects = {"a": mask_arrays([[5, 6], [7, 8, 9]], [[-0.5, -1.0], [-0.1, -0.2, -0.3]])}
        plan = rows_of(MASK, ("a", 0, 2), (None, 0, 1))
        support = opts(support_topk=3)

        columns = plan.materialize(objects, response_tokens=np.asarray([6, 8, 40]), **support)

        assert columns["rollout_sampling_mask_ids"].tolist() == [5, 6, 7, 8, 9, 40]
        assert columns["rollout_topk_token_ids"].tolist() == [[5, 6, -1], [7, 8, 9], [-1, -1, -1]]
        np.testing.assert_array_equal(
            columns["rollout_topk_log_probs"][1], np.asarray([-0.1, -0.2, -0.3], dtype=np.float32)
        )
        assert np.isneginf(columns["rollout_topk_log_probs"][2]).all()
        assert columns["rollout_topk_token_ids"].dtype == np.int32

    def test_a_mask_of_forced_rows_only_or_no_rows_needs_no_object(self):
        forced = rows_of(MASK, (None, 0, 2)).materialize({}, response_tokens=np.asarray([3, 4]), **opts())
        assert forced["rollout_sampling_mask_ids"].tolist() == [3, 4]
        assert forced["rollout_sampling_mask_offsets"].tolist() == [0, 1, 2]
        empty = SamplingMaskSegments().materialize({}, response_tokens=np.empty(0, dtype=np.int64), **opts())
        assert empty["rollout_sampling_mask_ids"].tolist() == [] and empty[
            "rollout_sampling_mask_offsets"
        ].tolist() == [0]

    def test_without_support_log_probs_the_mask_needs_none_stored(self):
        # Support launch mode without top-k collection sends selected-mode requests: no log-probs stored.
        objects = {"a": mask_arrays([[5, 6], [7, 6, 6]])}
        columns = rows_of(MASK, ("a", 0, 2)).materialize(objects, response_tokens=np.asarray([6, 6]), **opts())
        assert columns["rollout_sampling_mask_ids"].tolist() == [5, 6, 7, 6, 6]
        assert "rollout_topk_token_ids" not in columns

    def test_the_sampled_token_must_be_in_its_support(self):
        objects = {"a": mask_arrays([[5, 6], [7, 7]], [[-0.5, -1.0], [-0.1, -0.2]])}
        plan = rows_of(MASK, ("a", 0, 2))
        with pytest.raises(StorePlanError, match="absent from its sampling support"):
            plan.materialize(objects, response_tokens=np.asarray([9, 7]), **opts())
        with pytest.raises(StorePlanError, match="exactly once"):
            plan.materialize(objects, response_tokens=np.asarray([6, 7]), **opts(support_topk=2))
        with pytest.raises(StorePlanError, match="at least one token"):
            rows_of(MASK, ("b", 0, 1)).materialize({"b": mask_arrays([[]])}, response_tokens=np.asarray([1]), **opts())

    def test_a_support_wider_than_k_is_rejected(self):
        objects = {"a": mask_arrays([[5, 6, 7]], [[-0.1, -0.2, -0.3]])}
        with pytest.raises(StorePlanError, match="exceeds --rollout-top-logprobs-num"):
            rows_of(MASK, ("a", 0, 1)).materialize(
                objects,
                response_tokens=np.asarray([6]),
                **opts(support_topk=2),
            )


def test_plan_materialize_merges_every_fields_columns():
    plan = StorePlan.from_response(
        ref("a", seq_rows=4, mask_rows=2), request=request(), num_tokens=5, response_length=2
    )
    objects = {"a": {R3: r3(4, 1), INDEXER: r3(4, 2), **mask_arrays([[5, 6], [8]])}}

    columns = plan.materialize(objects, response_tokens=np.asarray([6, 8]), **opts())

    assert set(columns) == {
        "rollout_routed_experts",
        "rollout_indexer_topk",
        "rollout_sampling_mask_ids",
        "rollout_sampling_mask_offsets",
    }
