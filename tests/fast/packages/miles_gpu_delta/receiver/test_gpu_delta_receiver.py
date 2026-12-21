"""Receiver preparation, plan reuse and decode/apply lifecycle contracts."""

import copy
import sys
import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from miles_gpu_delta.receiver import bindings as byte_layout
from miles_gpu_delta.receiver import receiver
from miles_gpu_delta.receiver.derived import PreparedCopy
from miles_gpu_delta.utils.host_worker import TENSOR_DTYPE
from miles_gpu_delta.utils.publication import FROZEN_MODULE, STATIC_DRAFT


def publication_view(catalog):
    return SimpleNamespace(
        header={"plan_digest": catalog["plan_digest"]},
        read_catalog=lambda: catalog,
    )


class TestCanonicalPlanCache(unittest.TestCase):
    def publication(self):
        entries = [
            {
                "name": name,
                "dtype": "U8",
                "shape": [2, 4],
                "encoding": "xor_bytes",
                "byte_order": "little",
                "nbytes": 8,
            }
            for name in ("local", "foreign")
        ]
        backend = SimpleNamespace(
            binding_table=None,
            batch_plan=None,
            layers_per_batch=1,
            layout=SimpleNamespace(
                finish=Mock(),
                inventory={
                    name: {"dtype": "U8", "shape": [2, 4], "encoding": "xor_bytes"} for name in ("local", "foreign")
                },
                excluded={"foreign": byte_layout.REMOTE_EXPERT},
                bindings=[
                    SimpleNamespace(
                        name="local",
                        slices=[[0, 2], [0, 2]],
                        is_raw=False,
                        raw_ue8m0=False,
                        layer=None,
                        live_name=None,
                        storage_pointers=(),
                    )
                ],
                derived=[],
                computed=[],
            ),
        )
        definitions = [
            {key: entry[key] for key in ("name", "dtype", "shape", "encoding")}
            for entry in sorted(entries, key=lambda entry: entry["name"])
        ]
        backend.plan_digest = receiver.plan_digest(definitions, "a" * 64)
        return backend, {
            "tensors": sorted(entries, key=lambda entry: entry["name"]),
            "plan_digest": backend.plan_digest,
        }

    def test_warm_plan_reuses_admitted_digest_with_fresh_payloads(self):
        backend, publication = self.publication()
        definitions = [{"name": name, **metadata} for name, metadata in backend.layout.inventory.items()]
        foreign = publication_view(publication | {"plan_digest": receiver.plan_digest(definitions, "b" * 64)})
        with (
            patch.object(foreign, "read_catalog", side_effect=AssertionError("foreign prior admitted")),
            self.assertRaisesRegex(ValueError, "checkpoint bytes"),
        ):
            receiver._qualify_canonical_plan(backend, foreign)
        self.assertIsNone(backend.binding_table)

        # One canonical catalog admits every rank-local slice cold, without per-rank views.
        for slices in ([[0, 2], [2, 4]], [[0, 2], [0, 4]], [[0, 2], [0, 2]]):
            backend.binding_table = None
            backend.layout.bindings[0].slices = slices
            admitted, reused = receiver._qualify_canonical_plan(backend, publication_view(publication))
            self.assertFalse(reused)
            self.assertEqual(admitted.bindings[0].slices, slices)
            np.testing.assert_array_equal(admitted.ordinals, [1])
            np.testing.assert_array_equal(admitted.nbytes, [8])
            self.assertTrue(all("views" not in entry for entry in publication["tensors"]))
        updated = publication_view(publication)
        with (
            patch.object(receiver, "plan_digest", side_effect=AssertionError("cold only")),
            patch.object(updated, "read_catalog", side_effect=AssertionError("cold only")),
        ):
            entries, reused = receiver._qualify_canonical_plan(backend, updated)
        self.assertTrue(reused)
        self.assertIs(entries, admitted)
        with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
            receiver._qualify_canonical_plan(backend, foreign)
        self.assertIs(backend.binding_table, admitted)

    def test_compact_scale_format_matches_the_checkpoint_prior(self):
        backend, publication = self.publication()
        definitions = []
        for entry in publication["tensors"]:
            entry["encoding"] = "xor_raw_bytes"
            canonical = backend.layout.inventory[entry["name"]]
            canonical.update(
                encoding="xor_raw_bytes",
                format="fp8-block128-ue8m0",
                checkpoint_dtype="F32",
            )
            definition = {key: entry[key] for key in ("name", "dtype", "shape", "encoding")}
            entry.update(format="fp8-block128-ue8m0", checkpoint_dtype="F32")
            definition.update(format="fp8-block128-ue8m0", checkpoint_dtype="F32")
            definitions.append(definition)
        publication["plan_digest"] = backend.plan_digest = receiver.plan_digest(definitions, "a" * 64)
        receiver._qualify_canonical_plan(backend, publication_view(publication))
        backend.binding_table = None
        backend.layout.inventory["local"]["checkpoint_dtype"] = "U8"
        with self.assertRaisesRegex(ValueError, "canonical tensor metadata mismatch"):
            receiver._qualify_canonical_plan(backend, publication_view(publication))

    def test_failed_cold_qualification_does_not_admit_a_cache(self):
        for message, mutate in (
            ("canonical tensor plan", lambda _, catalog: catalog.update(plan_digest="invalid")),
            ("missing canonical tensors", lambda _, catalog: catalog["tensors"].pop(1)),
            ("unadmitted tensor", lambda backend, _: backend.layout.excluded.update(local=STATIC_DRAFT)),
            ("unadmitted tensor: local", lambda backend, _: backend.layout.excluded.update(local=FROZEN_MODULE)),
            # Not excluded is not bound: a mapping that binds nothing must record why.
            ("unadmitted tensor: foreign", lambda backend, _: backend.layout.excluded.pop("foreign")),
            # Static calibration never carries an update; a publication that names it is rejected.
            (
                "unadmitted tensor: foreign$",
                lambda backend, _: backend.layout.excluded.update(foreign=byte_layout.STATIC_CALIBRATION),
            ),
        ):
            with self.subTest(message):
                backend, publication = self.publication()
                invalid = copy.deepcopy(publication)
                mutate(backend, invalid)
                with self.assertRaisesRegex(ValueError, message):
                    receiver._qualify_canonical_plan(backend, publication_view(invalid))
                self.assertIsNone(backend.binding_table)
                backend.layout.excluded = {"foreign": byte_layout.REMOTE_EXPERT}
                self.assertFalse(receiver._qualify_canonical_plan(backend, publication_view(publication))[1])


class TestReceiverPreparation(unittest.TestCase):
    def test_matrix_pipelines_fence_each_slot_before_its_apply_and_reuse(self):
        # All branches of _apply_matrices, with recording streams.
        for hardware, direct in ((False, False), (False, True), (True, False)):
            with self.subTest(hardware=hardware, direct=direct):
                self._check_matrix_pipeline(hardware, direct)

    def _check_matrix_pipeline(self, hardware, direct=False):
        # The io stream copies inputs for CUDA decode on the compute stream, or decodes on the DE engine itself.
        # It fills each slot; the compute stream waits for that before the batch's status gate, and a refill
        # waits for the release two batches later. Direct-apply decoders keep the input slot until direct_apply finishes.
        events = []

        class Stream:
            def __init__(self, name):
                self.name = name

            def wait_event(self, event):
                events.append((self.name, "wait", event.name))

            def wait_stream(self, stream):
                events.append((self.name, "wait", stream.name))

        class Event:
            def __init__(self, name):
                self.name = name

            def record(self, stream):
                events.append((stream.name, "record", self.name))

        prepared = receiver.PreparedDelta.__new__(receiver.PreparedDelta)
        prepared.hardware, prepared.timings, prepared.derived, prepared.computed = hardware, {}, (), ()
        prepared.stream, prepared.io_stream = Stream("compute"), Stream("io")
        prepared.decoded_ready = [Event(f"ready{i}") for i in range(2)]
        prepared.decoded_free = [Event(f"free{i}") for i in range(2)]
        prepared.batches = [
            SimpleNamespace(
                decoder=SimpleNamespace(
                    stream=prepared.io_stream,
                    copy_input=lambda stream, i=i: events.append(("copy", i)),
                    enqueue=lambda i=i: events.append(("decode", i)),
                ),
                zero_ranges=[],
                check_status=lambda i=i: events.append(("status", i)),
                apply=lambda i=i: events.append(("apply", i)),
                direct_apply=(lambda i=i: events.append(("direct", i))) if direct else None,
            )
            for i in range(4)
        ]
        with patch.object(torch.cuda, "stream", return_value=nullcontext()):
            if not hardware:
                prepared.io_stream.wait_stream(prepared.stream)
                prepared._copy_decoder(prepared.batches[0].decoder, 0)
            prepared._apply_matrices()
        self.assertEqual(events[0], ("io", "wait", "compute"))
        filled = "decode" if hardware else "copy"
        released = "apply" if hardware else ("direct" if direct else "decode")
        for i in range(4):
            slot, fill = i % 2, events.index((filled, i))
            ready = events.index(("io", "record", f"ready{slot}"), fill)
            self.assertLess(events.index(("compute", "wait", f"ready{slot}"), ready), events.index(("status", i)))
            self.assertLess(events.index(("decode", i)), events.index(("status", i)))
            self.assertLess(events.index(("status", i)), events.index(("apply", i)))
            if direct:
                self.assertLess(events.index(("apply", i)), events.index(("direct", i)))
            if i < 3:  # The next copy is queued before this decode; the next DE decode after this apply.
                first, then = (("apply", i), ("decode", i + 1)) if hardware else (("copy", i + 1), ("decode", i))
                self.assertLess(events.index(first), events.index(then))
            if i >= 2:
                free = events.index(("compute", "record", f"free{slot}"), events.index((released, i - 2)))
                self.assertLess(events.index(("io", "wait", f"free{slot}"), free), fill)

    def test_decode_table_preserves_sparse_rows_and_natural_zero_ranges(self):
        plans = [
            (np.array([[0, 1], [0, 64]], dtype="<i8"), 80, None),
            (np.empty((2, 0), dtype="<i8"), 0, None),
            (np.array([[2], [0]], dtype="<i8"), 32, None),
            (np.array([[3], [0]], dtype="<i8"), 24, None),
        ]
        tensors = np.zeros(4, dtype=TENSOR_DTYPE)
        tensors["frame_start"] = [0, 2, 2, 3]
        tensors["frame_count"] = [2, 0, 1, 0]
        tensors["gap_start"] = [0, 3, 4, 6]
        tensors["gap_count"] = [3, 1, 2, 1]
        publication = SimpleNamespace(
            tensors=tensors,
            frames=np.array([[0, 16, 8], [3, 5, 7], [8, 8, 8], [8, 24, 16]], dtype="<i8"),
            gaps=np.array(
                [[0, 8], [16, 8], [32, 16], [0, 16], [0, 16], [24, 8], [0, 24]],
                dtype="<i8",
            ),
        )
        # DE offsets differ from the shared prepared image; both must produce
        # the same decoded geometry without changing the shared metadata.
        original_frames, original_gaps = (
            publication.frames.copy(),
            publication.gaps.copy(),
        )
        for offsets in (np.array([64, 192, 128, 256]), np.array([0, 64, 80, 112])):
            table, counts, gaps = receiver._plan_decode(plans, publication, offsets)
            self.assertEqual(table.dtype, np.int64)
            self.assertTrue(table.flags.c_contiguous)
            np.testing.assert_array_equal(
                table,
                [
                    [offsets[0], offsets[0] + 16, offsets[2] + 8],
                    [3, 5, 7],
                    [8, 8, 8],
                    [8, 24, 16],
                ],
            )
            self.assertEqual(counts, [2, 0, 1, 0])
            for actual, expected in zip(
                gaps,
                (
                    [[0, 8], [16, 8], [32, 16], [64, 16]],
                    [],
                    [[0, 16], [24, 8]],
                    [[0, 24]],
                ),
                strict=True,
            ):
                np.testing.assert_array_equal(actual, np.asarray(expected, dtype="<i8").reshape(-1, 2))
        np.testing.assert_array_equal(publication.frames, original_frames)
        np.testing.assert_array_equal(publication.gaps, original_gaps)
        empty, counts, gaps = receiver._plan_decode(plans[-1:], publication, offsets)
        self.assertEqual(empty.shape, (4, 0))
        self.assertEqual(counts, [0])
        np.testing.assert_array_equal(gaps[0], [[0, 24]])
        empty, counts, gaps = receiver._plan_decode([], publication, offsets)
        self.assertEqual(empty.shape, (4, 0))
        self.assertEqual((counts, gaps), ([], []))

    def test_direct_gap_planning_covers_all_modes_filtering_and_multi_piece_targets(self):
        from miles_gpu_delta.utils import gap

        # 5 modes: 1D->1D (1), 1D->2D inner-contig (2), 2D-strided->1D (3), 1D->ND affine (4),
        # and ND nested strided->ND affine (0), plus multi-piece CUDA targets.
        p_1d = (((16, (16,), (1,), (16,), (1,)), 8, 4096, None),)
        p_2d_dst = (((32, (32,), (1,), (2, 16), (32, 1)), 0, 8192, None),)
        p_2d_src = (((32, (4, 8), (16, 1), (32,), (1,)), 8, 12288, None),)
        p_nd_dst = (((64, (64,), (1,), (2, 2, 4, 4), (64, 16, 4, 1)), 0, 16384, None),)
        p_3d_src = (((16, (2, 2, 4), (16, 8, 1), (16,), (1,)), 0, 20480, None),)
        p_multi = (
            ((16, (16,), (1,), (16,), (1,)), 0, 24576, None),
            ((16, (16,), (1,), (16,), (1,)), 0, 28672, None),
        )
        p_cpu = (((16, (16,), (1,), (16,), (1,)), 0, 4096, ("cpu", 0, None)),)
        p_non_unit_src = (((16, (4, 4), (8, 2), (16,), (1,)), 0, 4096, None),)
        eligible, descs, pieces = gap.pack_direct_descriptors(
            [p_1d, p_2d_dst, p_2d_src, p_nd_dst, p_3d_src, p_multi, (), p_cpu, p_non_unit_src]
        )
        self.assertEqual(eligible.tolist(), [True, True, True, True, True, True, False, False, False])
        self.assertEqual(int(descs[pieces[0][0][2]]), gap.DESC_MODE_CONTIGUOUS)
        self.assertEqual(int(descs[pieces[1][0][2]]), gap.DESC_MODE_CONTIG_TO_2D_INNER)
        self.assertEqual(int(descs[pieces[2][0][2]]), gap.DESC_MODE_2D_STRIDED_TO_CONTIG)
        self.assertEqual(int(descs[pieces[3][0][2]]), gap.DESC_MODE_CONTIGUOUS_SRC)
        self.assertEqual(int(descs[pieces[4][0][2]]), gap.DESC_MODE_AFFINE)
        self.assertEqual(len(pieces[5]), 2)
        # Same contract across both pieces of p_multi and p_1d shares one deduplicated descriptor.
        self.assertEqual(pieces[0][0][2], pieces[5][0][2])
        self.assertEqual(pieces[5][0][2], pieces[5][1][2])

        # Local-slice overlap filtering:
        # Batch 0: fallback ordinal 0 + direct row-sliced ordinal 1 (slice [24, 56), only frames 1..3 of 4 overlap)
        #          + multi-piece direct ordinal 3 (2 destinations covering [0, 16)).
        # Batch 1: direct ordinal 2 (slice [0, 16)) whose only frame [32, 48) does NOT overlap -> filtered out!
        p_row_slice = (((32, (32,), (1,), (32,), (1,)), 24, 4096, None),)
        p_miss = (((16, (16,), (1,), (16,), (1,)), 0, 8192, None),)
        _, _, bp = gap.pack_direct_descriptors([p_cpu, p_row_slice, p_miss, p_multi])
        table = SimpleNamespace(ordinals=np.array([0, 1, 2, 3], dtype=np.int64), direct_pieces=bp)
        direct_plan = receiver._build_direct_gap_plan(
            table, [np.array([1, 3], dtype=np.int64), np.array([2], dtype=np.int64)]
        )
        self.assertFalse(direct_plan.all_single_piece)
        plans = [
            (np.array([[0], [0]], dtype="<i8"), 32, None),
            (np.empty((2, 0), dtype="<i8"), 0, None),
        ]
        tensors = np.zeros(4, dtype=TENSOR_DTYPE)
        tensors["frame_start"] = [0, 1, 5, 6]
        tensors["frame_count"] = [1, 4, 1, 1]
        tensors["gap_start"] = [0, 1, 1, 1]
        tensors["gap_count"] = [1, 0, 0, 0]
        publication = SimpleNamespace(
            tensors=tensors,
            frames=np.array(
                [
                    [0, 0, 16, 32, 48, 0, 0],
                    [4, 4, 8, 4, 8, 4, 4],
                    [16, 16, 16, 16, 16, 16, 16],
                    [16, 0, 16, 32, 48, 32, 0],
                ],
                dtype="<i8",
            ),
            gaps=np.array([[0, 16]], dtype="<i8"),
        )
        offsets = np.array([100, 200, 300, 400], dtype="<i8")
        frame_table, counts, direct_counts, gaps, direct_jobs, job_counts = receiver._plan_direct_gap(
            plans, direct_plan, publication, offsets
        )
        # Batch 0 keeps 1 fallback + 3 overlapping frames of ordinal 1 (frame 0 [0,16) dropped!) + 1 of ordinal 3 = 5.
        # Batch 1 drops ordinal 2's non-overlapping frame [32,48) completely -> 0 frames transferred/validated.
        self.assertEqual(counts, [5, 0])
        self.assertEqual(direct_counts, [4, 0])
        self.assertEqual(job_counts, [5, 0])
        # Direct frame inputs must contain only the overlapping frames (216, 232, 248, 400), never 200 or 300.
        self.assertEqual(frame_table[0].tolist(), [100, 216, 232, 248, 400])
        self.assertEqual(frame_table[3].tolist(), [16, 0, 0, 0, 0])
        # Jobs: frames 0,1,2 -> ordinal 1 rel_bases (-8, 8, 24); frame 3 -> 2 pieces of ordinal 3 rel_base 0.
        self.assertEqual(direct_jobs[0].tolist(), [0, 1, 2, 3, 3])
        self.assertEqual(direct_jobs[1].tolist(), [-8, 8, 24, 0, 0])
        self.assertEqual(direct_jobs[3].tolist(), [4096, 4096, 4096, 24576, 28672])
        np.testing.assert_array_equal(gaps[0], [[0, 16]])

    def test_prepare_uses_shared_publication_and_only_local_ordinals(self):
        backend, catalog = TestCanonicalPlanCache().publication()
        backend.device = torch.device("cpu")
        backend.decoders = {"lz4": SimpleNamespace(hardware=True)}
        refs = []

        class TrackedEntry(dict):
            pass

        def read_catalog():
            value = copy.deepcopy(catalog)
            foreign = TrackedEntry(value["tensors"][0])
            value["tensors"][0] = foreign
            refs.append(weakref.ref(foreign))
            return value

        publication = SimpleNamespace(
            header={
                "codec": "lz4-zstd",
                "backend": "hardware",
                "target_version": 7,
                "plan_digest": catalog["plan_digest"],
            },
            read_catalog=read_catalog,
        )

        def prepare_local(actual, tensor_ids, timings, hardware, cancelled=None):
            self.assertIs(actual, publication)
            self.assertTrue(hardware)
            self.assertIsNone(refs[-1]())
            self.assertEqual(tuple(tensor_ids), (1,))
            raise RuntimeError("stop at local preparation boundary")

        backend.host_arena = SimpleNamespace(
            prepare_publication=lambda *args: publication, prepare_local=prepare_local
        )
        with self.assertRaisesRegex(RuntimeError, "local preparation boundary"):
            receiver.PreparedDelta(backend).prepare({})
        backend.layout.finish.assert_called_once_with()

    def test_layer_batch_cache_tracks_active_rows_and_grouping(self):
        names = [
            "model.layers.0.a",
            "model.layers.0.b",
            "model.layers.1.a",
            "model.layers.2.a",
            "model.layers.3.a",
            "standalone",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ]
        bindings = [
            byte_layout._direct_binding(
                name,
                {"dtype": "U8", "shape": [2, 4], "encoding": "xor_bytes"},
                torch.zeros(2, 4, dtype=torch.uint8),
            )
            for name in names
        ]
        entries = {b.name: (i, {"nbytes": 8}) for i, b in enumerate(bindings)}
        table = receiver._BindingTable(SimpleNamespace(bindings=bindings, derived=[], computed=[]), entries)
        rows = np.arange(len(bindings))
        backend = SimpleNamespace(batch_plan=None, layers_per_batch=1)
        # Keep Triton out of this grouping test; native tests exercise the launched plans.
        geometry = Mock(return_value=())
        planner = SimpleNamespace(apply_geometry=geometry, group_apply=list, raw_geometry=Mock())
        with patch.dict(sys.modules, {"miles_gpu_delta.utils.apply": planner}):
            self.assertEqual(receiver._plan_layers(backend, table, rows[:0]), [])
            self.assertEqual(geometry.call_count, len(rows))
            reduced = receiver._plan_layers(backend, table, rows[1:])
            self.assertEqual(reduced[3][0].tolist(), [[1], [0]])
            self.assertEqual(geometry.call_count, len(rows))
            full = receiver._plan_layers(backend, table, rows)
            self.assertEqual(full[3][0].tolist(), [[0, 1], [0, 16]])
            for index, (before, after) in enumerate(zip(reduced, full, strict=True)):
                self.assertEqual(before is after, index != 3)
            self.assertIs(receiver._plan_layers(backend, table, rows), full)
            self.assertEqual(geometry.call_count, len(rows))
            for count, expected in ((1, [[0], [1], [2], [3]]), (2, [[0, 1], [2, 3]])):
                backend = SimpleNamespace(batch_plan=None, layers_per_batch=count)
                grouped = receiver._plan_layers(backend, table, rows)
                self.assertEqual(
                    [list(dict.fromkeys(bindings[i].layer for i in plan[0][0])) for plan in grouped],
                    [[None], [None], [None], *expected],
                )
                self.assertIs(receiver._plan_layers(backend, table, rows), grouped)
            self.assertEqual(receiver._plan_layers(backend, table, rows[:0]), [])
            self.assertEqual(geometry.call_count, len(rows))

    def test_binding_table_selects_active_rows_and_derived_sources(self):
        bindings = [
            byte_layout._direct_binding(
                name,
                {"dtype": "U8", "shape": [2, 4], "encoding": "xor_bytes"},
                torch.zeros(2, 4, dtype=torch.uint8),
            )
            for name in ("matrix0", "matrix1")
        ]
        bindings += [
            byte_layout._direct_binding(
                "raw", {"dtype": "F32", "shape": [1], "encoding": "xor_raw_bytes"}, torch.zeros(1)
            ),
            byte_layout.TensorBinding(
                "scale",
                "U8",
                (1,),
                [[0, 1]],
                (torch.zeros(1),),
                encoding="xor_raw_bytes",
                format="fp8-block128-ue8m0",
            ),
        ]
        image = SimpleNamespace(source_pointers=(bindings[1].storage_pointers[0],))
        table = receiver._BindingTable(
            SimpleNamespace(bindings=bindings, derived=[image], computed=[]),
            {
                b.name: (ordinal, {"nbytes": size})
                for b, ordinal, size in zip(bindings, [2, 0, 3, 1], [8, 8, 4, 1], strict=False)
            },
        )
        tensors = np.zeros(4, dtype=TENSOR_DTYPE)
        tensors["changed_bytes"] = [8, 1, 8, 4]
        tensors["frame_count"] = [0, 0, 1, 0]
        matrices, raw, derived, computed = table.select(tensors)
        np.testing.assert_array_equal(matrices, [0])
        np.testing.assert_array_equal(raw, [2, 3])
        self.assertEqual((derived, computed), ([], []))
        tensors["frame_count"][0] = 1
        tensors["changed_bytes"][1] = 0
        matrices, raw, derived, computed = table.select(tensors)
        np.testing.assert_array_equal(matrices, [0, 1])
        np.testing.assert_array_equal(raw, [2])
        self.assertEqual((derived, computed), ([image], []))

    def test_refresh_runs_copies_prepared_then_computed_behind_the_sticky_error(self):
        prepared = receiver.PreparedDelta.__new__(receiver.PreparedDelta)
        events = []
        fakes = [SimpleNamespace(refresh=lambda ok, name=name: events.append((name, bool(ok)))) for name in "abc"]
        prepared.derived, prepared.computed = fakes[:2], fakes[2:]
        prepared.error = torch.zeros(1, dtype=torch.int32)
        prepared._refresh_images()
        self.assertEqual(events, [("a", True), ("b", True), ("c", True)])

        source = torch.linspace(-2, 2, 4)
        copy = byte_layout.DerivedImage("copy", torch.zeros(4), source)
        update = PreparedCopy(torch.zeros(2), torch.full((2,), 5.0))
        computed = byte_layout.ComputedImage("A", (source,), (torch.zeros(4),), lambda log: (-torch.exp(log.float()),))
        prepared.derived, prepared.computed = [copy, update], [computed]
        destinations = (copy.destination, update.destination, *computed.destinations)
        before = [destination.clone() for destination in destinations]
        prepared.error.fill_(1)
        prepared._refresh_images()
        for destination, original in zip(destinations, before, strict=True):
            self.assertTrue(torch.equal(destination, original))
        prepared.error.zero_()
        prepared._refresh_images()
        self.assertTrue(torch.equal(copy.destination, source))
        self.assertTrue(torch.equal(update.destination, update.source))
        self.assertTrue(torch.equal(computed.destinations[0], -torch.exp(source)))
        # Nothing to refresh never reads the error gate.
        prepared.derived, prepared.computed, prepared.error = [], [], None
        prepared._refresh_images()

    def test_backend_reads_inventory_once_and_drains_all_streams_on_failure(self):
        fake_plan = SimpleNamespace(check_identity=lambda: None, finish=Mock(), inventory={}, bindings=[], excluded={})
        fake_model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cpu"))]))
        model_runner = SimpleNamespace(model=fake_model, device="cuda", gpu_id=0)
        with (
            patch.dict(receiver.os.environ, GPU_DELTA_LAYERS_PER_BATCH="3"),
            patch.object(receiver, "GpuDeltaLayout", return_value=fake_plan) as layout_type,
            patch.object(receiver, "HostArena") as arena_type,
            patch.object(
                receiver, "read_canonical_checkpoint", return_value=SimpleNamespace(content_digest="a" * 64)
            ) as read_checkpoint,
        ):
            shadows = byte_layout.CanonicalShadows({}, create=True)
            backend = receiver.GpuDeltaBackend(model_runner, {"engine_id": "test-engine"}, shadows)
            layout_type.assert_called_once_with(fake_model, read_checkpoint.return_value, shadows)
            self.assertEqual(backend.device, torch.device("cuda", 0))
            self.assertEqual(backend.decoders, {})
            self.assertIsNone(backend.apply_stream)
            self.assertIsNone(backend.io_stream)
            self.assertEqual(backend.layers_per_batch, 3)
            with patch.dict(receiver.os.environ, GPU_DELTA_LAYERS_PER_BATCH="0"):
                self.assertEqual(backend.layers_per_batch, 3)
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    receiver.GpuDeltaBackend(model_runner, {"engine_id": "invalid"}, shadows)
            read_checkpoint.assert_called_once()
            # A rejected checkpoint or layout names the rank and creates no host resources.
            layout_type.side_effect = ValueError("mismatched dtypes")
            with self.assertRaisesRegex(ValueError, "^tp_rank=1 dp_rank=2: mismatched dtypes$"):
                receiver.GpuDeltaBackend(model_runner, {"engine_id": "rejected", "tp_rank": 1, "dp_rank": 2}, shadows)
            read_checkpoint.side_effect = ValueError("unsupported checkpoint architecture")
            with self.assertRaisesRegex(ValueError, "^tp_rank=1 dp_rank=2: unsupported checkpoint architecture$"):
                receiver.GpuDeltaBackend(model_runner, {"engine_id": "rejected", "tp_rank": 1, "dp_rank": 2}, shadows)
            read_checkpoint.side_effect = None
            arena_type.assert_called_once_with("test-engine", 0, {"engine_id": "test-engine"})
            backend.host_arena.prepare_publication.side_effect = ValueError("bad manifest")
            with patch.object(torch.cuda, "device", return_value=nullcontext()):
                with self.assertRaisesRegex(ValueError, "bad manifest"):
                    backend.prepare({})
            fake_plan.finish.assert_not_called()
            backend.host_arena.close.assert_not_called()
            with (
                patch.object(torch.cuda, "device", return_value=nullcontext()),
                patch.object(
                    receiver.PreparedDelta, "close", side_effect=RuntimeError("partial prepare drain failed")
                ),
            ):
                with self.assertRaisesRegex(receiver.PreparationDrainError, "partial prepare drain failed"):
                    backend.prepare({})

        drains = []

        def decode_failure():
            drains.append("decode")
            raise RuntimeError("decode stream failed")

        prepared = receiver.PreparedDelta.__new__(receiver.PreparedDelta)
        prepared._gpu_complete = True
        prepared.io_stream = SimpleNamespace(synchronize=decode_failure)
        prepared.stream = SimpleNamespace(synchronize=lambda: drains.append("compute"))
        prepared._release_gpu = lambda: drains.append("release-gpu")
        prepared.host_snapshot = SimpleNamespace(close=lambda reuse: drains.append(("snapshot", reuse)))
        prepared.raw_pinned = object()
        with self.assertRaisesRegex(RuntimeError, "decode stream failed"):
            prepared.close()
        self.assertEqual(drains, ["decode", "compute"])
        self.assertIsNotNone(prepared.raw_pinned)
        self.assertIsNotNone(prepared.host_snapshot)

        drains.clear()
        prepared.io_stream.synchronize = lambda: drains.append("decode")
        prepared.close()
        self.assertEqual(
            drains,
            ["decode", "compute", "release-gpu", ("snapshot", False)],
        )
        self.assertIsNone(prepared.raw_pinned)
        self.assertIsNone(prepared.host_snapshot)

        # Successful resume releases its host lease once. It skips the stream
        # drains only when apply has already fenced and released GPU scratch.
        for complete in (False, True):
            with self.subTest(gpu_complete=complete):
                drains.clear()
                prepared._gpu_complete = complete
                prepared.host_snapshot = SimpleNamespace(close=lambda reuse: drains.append(("snapshot", reuse)))
                prepared.raw_pinned = object()
                prepared.close(True)
                expected = [] if complete else ["decode", "compute", "release-gpu"]
                self.assertEqual(drains, [*expected, ("snapshot", True)])
                self.assertIsNone(prepared.raw_pinned)
                self.assertIsNone(prepared.host_snapshot)

    def test_apply_slab_retains_staged_metadata_until_released(self):
        group = SimpleNamespace(
            sources=[0],
            source_indices=[0],
            source_limit=16,
            base_pointers_array=np.array([0, 64], dtype=np.int64),
            metadata_array=np.array([1, 2, 3, 4], dtype=np.int64),
            metadata_size=4,
            cpu_targets=(),
            cpu_storages={},
            grid_ctas=1,
            contracts=(object(),),
            word32_contracts=1,
            bind_launch=lambda ptrs, meta, error: (ptrs, meta, error),
        )
        slab = receiver._ApplySlab(("k", 2), [group], 2, torch.device("cpu"), torch.zeros(1, dtype=torch.int32))
        self.assertIsNotNone(slab._staged_metadata)
        self.assertEqual(slab._staged_metadata.tolist(), [1, 2, 3, 4])
        self.assertEqual(slab.device_metadata.tolist(), [1, 2, 3, 4])
        slab.release_staged_metadata()
        self.assertIsNone(slab._staged_metadata)


if __name__ == "__main__":
    unittest.main()
