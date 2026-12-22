"""The engine weights export: each trainer rank writes its share of the buckets a weight update streams."""

import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from tests.fast.backends.training_utils.weight_update.test_dist_weight_update_lifecycle import (
    _make_engines,
    _make_updater,
)

from miles.backends.training_utils.weight_update import weights_export
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.weights_export import (
    EngineWeightsWriter,
    WeightsExport,
    WeightsExportWriter,
    finish_engine_weights_export,
    validate_engine_weights_export_args,
)

_UPDATER_MODULE = "miles.backends.training_utils.weight_update.updater"


def _buckets() -> list[list[tuple[str, torch.Tensor]]]:
    return [
        [("model.embed_tokens.weight", torch.ones(4, 2, dtype=torch.bfloat16))],
        # a quantized weight and its scale, as the converters yield them
        [("layers.0.mlp.w", torch.zeros(4, 2, dtype=torch.float8_e4m3fn)), ("layers.0.mlp.w_scale", torch.ones(1))],
        [("lm_head.weight", torch.arange(8, dtype=torch.float32).view(4, 2))],
    ]


def _export(tmp_path, *, world_size: int) -> WeightsExport:
    shares = []
    for rank in range(world_size):
        writer = WeightsExportWriter(tmp_path, rank=rank, world_size=world_size)
        for index, bucket in enumerate(_buckets()):
            writer.add(index, bucket)
        writer.close()
        shares.append(writer.poll(wait=True))
    return WeightsExport.merge(shares)


class TestWeightsExportWriter:
    @pytest.mark.parametrize("world_size", [1, 2])
    def test_the_ranks_together_write_every_tensor_once_with_its_bytes(self, tmp_path, world_size):
        """Every rank holds every bucket; each must write only its own, and the union must be the whole update."""
        export = _export(tmp_path, world_size=world_size)

        assert export.state == "saved"
        assert set(export.files) == {name for bucket in _buckets() for name, _ in bucket}
        assert len(set(export.files.values())) == min(world_size, len(_buckets()))
        expected = {name: tensor for bucket in _buckets() for name, tensor in bucket}
        for file in set(export.files.values()):
            for name, tensor in load_file(tmp_path / file).items():
                assert tensor.dtype == expected[name].dtype
                assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8))
        assert not list(tmp_path.glob(".*.tmp"))
        assert all((tmp_path / file).stat().st_mode & 0o777 == 0o644 for file in set(export.files.values()))

    def test_an_update_that_stopped_part_way_fails_the_export(self, tmp_path):
        """A half-streamed update must not look like a complete checkpoint."""
        writer = WeightsExportWriter(tmp_path, rank=0, world_size=1)
        writer.add(0, _buckets()[0])
        writer.close(failed=RuntimeError("NCCL timeout"))

        export = writer.poll(wait=True)

        assert export.state == "failed" and "NCCL timeout" in export.error

    def test_a_write_still_running_reports_writing_without_blocking(self, tmp_path):
        writer = WeightsExportWriter(tmp_path, rank=0, world_size=1)
        writer.add(0, _buckets()[0])

        assert writer.poll(wait=False).state == "writing"
        writer.close()
        assert writer.poll(wait=True).state == "saved"

    def test_a_failed_export_reports_writing_until_its_last_write_ends(self, tmp_path, monkeypatch):
        """A retry may clean up the directory only once no rank still writes into it."""
        monkeypatch.setattr(weights_export, "_SHARD_BYTES", 1)
        write_started, disk_ready = threading.Event(), threading.Event()
        write = WeightsExportWriter._write
        monkeypatch.setattr(
            WeightsExportWriter, "_write", lambda *args: (write_started.set(), disk_ready.wait(), write(*args))
        )
        writer = WeightsExportWriter(tmp_path, rank=0, world_size=1)
        writer.add(0, _buckets()[0])
        assert write_started.wait(timeout=10)

        writer.close(failed=RuntimeError("NCCL timeout"))

        assert writer.poll(wait=False).state == "writing"
        disk_ready.set()
        assert writer.poll(wait=True).state == "failed"

    def test_a_slow_disk_makes_the_update_wait_instead_of_piling_up_host_copies(self, tmp_path, monkeypatch):
        """An unbounded queue would hold up to this rank's whole share of the model in host memory."""
        monkeypatch.setattr(weights_export, "_SHARD_BYTES", 1)
        disk_ready = threading.Event()
        write = WeightsExportWriter._write
        monkeypatch.setattr(WeightsExportWriter, "_write", lambda *args: (disk_ready.wait(), write(*args)))
        writer = WeightsExportWriter(tmp_path, rank=0, world_size=1)
        buckets = [[(f"w{i}", torch.ones(2))] for i in range(weights_export._QUEUED_BUCKETS + 3)]
        adder = threading.Thread(target=lambda: [writer.add(i, bucket) for i, bucket in enumerate(buckets)])

        adder.start()
        adder.join(timeout=0.5)
        assert adder.is_alive(), "the update must wait for the disk"
        disk_ready.set()
        adder.join(timeout=10)
        writer.close()

        export = writer.poll(wait=True)
        assert export.state == "saved" and set(export.files) == {f"w{i}" for i in range(len(buckets))}

    def test_a_write_that_fails_part_way_leaves_no_temporary_file(self, tmp_path, monkeypatch):
        """A stray hidden shard would sit in the checkpoint directory, and be uploaded, forever."""

        def fsync_fails(path):
            raise OSError("EIO")

        monkeypatch.setattr(weights_export, "fsync_path", fsync_fails)
        writer = WeightsExportWriter(tmp_path, rank=0, world_size=1)
        writer.add(0, _buckets()[0])
        writer.close()

        export = writer.poll(wait=True)

        assert export.state == "failed" and "EIO" in export.error
        assert not list(tmp_path.iterdir())

    def test_each_writer_makes_the_export_directory_but_not_its_parents(self, tmp_path):
        """A node may not yet see the directory another node made (NFS), but a path not shared with this node at all
        must fail, not quietly collect shards on a local disk."""
        shared, unshared = tmp_path / "step_1", tmp_path / "missing" / "step_1"
        exports = []
        for path in (shared, unshared):
            writer = WeightsExportWriter(path, rank=0, world_size=1)
            writer.add(0, _buckets()[0])
            writer.close()
            exports.append(writer.poll(wait=True))

        assert exports[0].state == "saved" and (shared / exports[0].files["model.embed_tokens.weight"]).is_file()
        assert exports[1].state == "failed" and not unshared.parent.exists()

    def test_a_rank_with_no_bucket_saves_an_empty_share_without_touching_the_directory(self, tmp_path):
        """More ranks than buckets leaves some ranks nothing to write; on NFS such a rank may not see the directory
        yet, so it must not fail the export by syncing it."""
        writer = WeightsExportWriter(tmp_path / "not_visible_here", rank=3, world_size=4)
        for index, bucket in enumerate(_buckets()):
            writer.add(index, bucket)
        writer.close()

        assert writer.poll(wait=True) == WeightsExport(state="saved", files={}, error=None)


class TestMerge:
    def test_merge_waits_on_any_writer_then_fails_on_any_failure_and_unions_files(self):
        saved = WeightsExport(state="saved", files={"a": "f0"}, error=None)
        writing = WeightsExport(state="writing", files={}, error=None)
        failed = WeightsExport(state="failed", files={}, error="disk full")

        assert WeightsExport.merge([saved, writing]).state == "writing"
        # the other ranks still write into the directory a failed export would be removed from
        assert WeightsExport.merge([saved, writing, failed]).state == "writing"
        assert WeightsExport.merge([saved, failed]) == WeightsExport(state="failed", files={}, error="disk full")
        assert WeightsExport.merge([saved, WeightsExport(state="saved", files={"b": "f1"}, error=None)]).files == {
            "a": "f0",
            "b": "f1",
        }

    def test_merge_keeps_the_format_and_refuses_shares_in_two_formats(self):
        delta = WeightsExport(state="saved", files={"owner-0": "owner-0.bin"}, error=None, format="delta")

        assert WeightsExport.merge([delta, delta]).format == "delta"
        with pytest.raises(ValueError):
            WeightsExport.merge([delta, WeightsExport(state="saved", files={}, error=None)])


class TestUpdaterExport:
    def _update(self, updater, export_dir):
        with (
            patch(f"{_UPDATER_MODULE}.dist") as dist_mock,
            patch(f"{_UPDATER_MODULE}.get_gloo_group", return_value=None),
        ):
            dist_mock.get_rank.return_value = 0
            dist_mock.get_world_size.return_value = 1
            dist_mock.all_gather_object.side_effect = lambda results, value, group: results.__setitem__(0, value)
            return updater.update_weights(weight_version=1, publish_groups=[], export_dir=export_dir)

    def test_an_export_materializes_on_every_rank_and_writes_what_the_update_streams(self, tmp_path):
        """A rank that sends nothing still holds its share of the export, so it must convert the buckets too."""
        updater = _make_updater(_make_engines([]))
        updater.protocol.is_sender = False
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())

        assert self._update(updater, str(tmp_path))
        export = updater.finalize_weights_export(str(tmp_path), wait=True)

        assert updater._hf_weight_iterator.iter_hf_weights.call_args.kwargs["materialize"] is True
        assert export.state == "saved" and "lm_head.weight" in export.files
        assert (
            updater.finalize_weights_export(str(tmp_path), wait=False) == export
        ), "every rank answers until the next export"

    def test_an_update_without_an_export_keeps_the_running_one(self, tmp_path):
        """The caller finalizes an export before the next one starts, but plain updates may come in between."""
        updater = _make_updater(_make_engines([]))
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())
        self._update(updater, str(tmp_path))
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())

        self._update(updater, None)

        assert updater.finalize_weights_export(str(tmp_path), wait=True).state == "saved"

    def test_an_export_over_one_still_writing_is_refused(self, tmp_path):
        updater = _make_updater(_make_engines([]))
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())
        still_writing = WeightsExport(state="writing", files={}, error=None)
        previous = SimpleNamespace(path=tmp_path / "previous", poll=lambda *, wait: still_writing)
        updater._weights_export = previous

        self._update(updater, str(tmp_path / "next"))

        assert updater.finalize_weights_export(str(tmp_path / "next"), wait=True) is None
        # the previous export is still the one polled, with its own result
        assert updater.finalize_weights_export(str(tmp_path / "previous"), wait=True) is still_writing

    def test_a_skipped_round_fails_its_export(self, tmp_path):
        updater = _make_updater(_make_engines([]), begin_sync_result=False)

        assert not self._update(updater, str(tmp_path))

        assert updater.finalize_weights_export(str(tmp_path), wait=True).state == "failed"

    def test_a_round_that_fails_to_begin_fails_its_export(self, tmp_path):
        """Left open, the export would report writing forever and its directory would never be cleaned up."""
        updater = _make_updater(_make_engines([]))

        def begin_sync_fails(*args):
            raise RuntimeError("engine unreachable")

        updater.protocol.begin_sync = begin_sync_fails

        with pytest.raises(RuntimeError, match="engine unreachable"):
            self._update(updater, str(tmp_path))

        export = updater.finalize_weights_export(str(tmp_path), wait=True)
        assert export.state == "failed" and "engine unreachable" in export.error

    def test_a_kept_result_never_answers_for_another_export(self, tmp_path):
        """Shard names repeat across exports, so an older export's file map would look valid for the new one."""
        (tmp_path / "step_1").mkdir()
        updater = _make_updater(_make_engines([]))
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())
        self._update(updater, str(tmp_path / "step_1"))
        assert updater.finalize_weights_export(str(tmp_path / "step_1"), wait=True).state == "saved"

        assert updater.finalize_weights_export(str(tmp_path / "step_2"), wait=False) is None


def test_a_failed_host_copy_fails_the_export_without_raising_into_the_update(tmp_path):
    """Raising mid-stream would leave the other ranks waiting in this bucket's collective until the cell is killed."""

    class UncopyableTensor(torch.Tensor):
        def to(self, *args, **kwargs):
            raise RuntimeError("out of host memory")

    writer = WeightsExportWriter(tmp_path, rank=0, world_size=1)
    writer.add(0, [("w", torch.ones(2).as_subclass(UncopyableTensor))])
    writer.close()

    export = writer.poll(wait=True)
    assert export.state == "failed" and "out of host memory" in export.error


class _RecordingWriter(EngineWeightsWriter):
    """A protocol's own format: it writes from what the protocol already holds, not from the update's buckets."""

    consumes_buckets = False

    def __init__(self, path) -> None:
        self.path = path
        self.calls: list = []

    def add(self, index, bucket) -> None:
        self.calls.append(("add", index))

    def close(self, *, failed=None) -> None:
        self.calls.append(("close", failed))

    def poll(self, *, wait: bool) -> WeightsExport:
        return WeightsExport(state="saved", files={"owner-0": "owner-0.bin"}, error=None, format="delta")


class TestExportFormat:
    def _update(self, updater, export_dir):
        return TestUpdaterExport()._update(updater, export_dir)

    def test_a_protocol_format_exports_through_the_protocol_writer_without_materializing(self, tmp_path):
        """A rank that sends nothing must not convert the buckets for a writer that never reads them."""
        updater = _make_updater(_make_engines([]), save_engine_weights_interval=1, save_engine_weights_format="delta")
        updater.protocol.is_sender = False
        writers = []
        updater.protocol.engine_weights_writer = (
            lambda export_dir, export_format: writers.append((export_format, _RecordingWriter(export_dir)))
            or writers[-1][1]
        )
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())

        assert self._update(updater, str(tmp_path))

        ((export_format, writer),) = writers
        assert export_format == "delta" and writer.calls[-1] == ("close", None)
        assert updater._hf_weight_iterator.iter_hf_weights.call_args.kwargs["materialize"] is False
        assert updater.finalize_weights_export(str(tmp_path), wait=True).format == "delta"

    @pytest.mark.parametrize(
        "iterator_change",
        [
            pytest.param({"placement": WeightUpdatePlacement(gather_pp=False)}, id="partial-gather"),
            # each rank holds only its own experts, though the placement says full gather
            pytest.param({"yields_rank_local_experts": True}, id="rank-local-experts"),
        ],
    )
    def test_an_hf_export_the_placement_cannot_produce_refuses_to_build_the_trainer(self, iterator_change):
        """Every export would fail: a long run would otherwise commit every step without its engine weights."""
        with pytest.raises(ValueError, match="--save-engine-weights-interval"):
            _make_updater(_make_engines([]), save_engine_weights_interval=1, **iterator_change)

    def test_the_placement_is_checked_only_when_the_run_exports(self):
        _make_updater(_make_engines([]), placement=WeightUpdatePlacement(gather_pp=False))

    def test_a_protocol_format_is_not_held_to_the_hf_placement(self):
        _make_updater(
            _make_engines([]),
            save_engine_weights_interval=1,
            save_engine_weights_format="delta",
            placement=WeightUpdatePlacement(gather_pp=False),
        )


class TestSpreadPlacementExport:
    """A spread placement yields each tensor on one rank only: that rank writes it, whatever its bucket index."""

    def test_each_rank_writes_every_bucket_it_yields(self, tmp_path):
        shares = []
        for rank, buckets in enumerate((_buckets()[:2], _buckets()[2:])):
            writer = WeightsExportWriter(tmp_path, rank=rank, world_size=2, split_by_index=False)
            for index, bucket in enumerate(buckets):
                writer.add(index, bucket)
            writer.close()
            shares.append(writer.poll(wait=True))

        export = WeightsExport.merge(shares)

        assert export.state == "saved"
        assert set(export.files) == {name for bucket in _buckets() for name, _ in bucket}

    def test_the_updater_builds_and_writes_own_buckets_for_a_spread_placement(self, tmp_path):
        updater = _make_updater(
            _make_engines([]),
            save_engine_weights_interval=1,
            placement=WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True),
        )
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter(_buckets())

        assert TestUpdaterExport()._update(updater, str(tmp_path))

        assert updater._weights_export._split_by_index is False
        assert updater.finalize_weights_export(str(tmp_path), wait=True).state == "saved"


class TestFinishExport:
    def test_an_hf_export_gets_its_index_and_a_protocol_format_does_not(self, tmp_path):
        hf_dir, delta_dir = tmp_path / "hf", tmp_path / "delta"
        export = _export(hf_dir, world_size=1)
        delta_dir.mkdir()
        (delta_dir / "owner-0.bin").write_bytes(b"x")
        delta = WeightsExport(state="saved", files={"owner-0": "owner-0.bin"}, error=None, format="delta")

        assert finish_engine_weights_export(hf_dir, export) is None
        assert finish_engine_weights_export(delta_dir, delta) is None

        assert (hf_dir / "model.safetensors.index.json").is_file()
        assert not (delta_dir / "model.safetensors.index.json").exists()

    @pytest.mark.parametrize(
        "export, error",
        [
            (None, "no export ran"),
            (WeightsExport(state="failed", files={}, error="disk full"), "disk full"),
            (WeightsExport(state="saved", files={}, error=None), "wrote no files"),
        ],
    )
    def test_a_failed_export_is_removed_and_says_why(self, tmp_path, export, error):
        (tmp_path / "weights").mkdir()

        assert error in finish_engine_weights_export(tmp_path / "weights", export)
        assert not (tmp_path / "weights").exists()


def _export_args(tmp_path, **overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "save_engine_weights_interval": 2,
            "save_engine_weights_format": "hf",
            "save_interval": 2,
            "update_weights_interval": 1,
            "hf_checkpoint": str(tmp_path),
            "lora_rank": 0,
            "lora_adapter_path": None,
            "debug_train_only": False,
            "load_debug_rollout_data": None,
            "debug_rollout_only": False,
            "debug_skip_weight_update": False,
            "colocate": True,
            "update_weight_transfer_mode": "broadcast",
            "custom_weight_transfer_protocol_path": None,
            "http_lora_ship": "path",
            "train_backend": "megatron",
            "custom_checkpointer_path": None,
            "megatron_config": None,
            **overrides,
        }
    )


class TestExportArgs:
    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"save_engine_weights_interval": 0}, "must be positive"),
            ({"save_engine_weights_interval": 3}, "multiple of --save-interval"),
            (
                {"save_engine_weights_interval": 2, "update_weights_interval": 4},
                "multiple of --update-weights-interval",
            ),
        ],
    )
    def test_an_interval_off_the_save_and_update_cadence_is_refused(self, tmp_path, overrides, message):
        """An export step that is not a saved step, or has no weight update, would never be written."""
        with pytest.raises(ValueError, match=message):
            validate_engine_weights_export_args(_export_args(tmp_path, **overrides))

    @pytest.mark.parametrize("hf_checkpoint", [None, "Qwen/Qwen3-4B"])
    def test_an_export_needs_a_local_hf_checkpoint(self, tmp_path, hf_checkpoint):
        """The export copies its config and tokenizer next to the weights so an engine can start from it."""
        with pytest.raises(ValueError, match="must be a local directory"):
            validate_engine_weights_export_args(_export_args(tmp_path, hf_checkpoint=hf_checkpoint))

    @pytest.mark.parametrize(
        "overrides, flag",
        [
            ({"debug_train_only": True}, "--debug-train-only"),
            ({"load_debug_rollout_data": "rollout_{}.pt"}, "--load-debug-rollout-data"),
            ({"debug_rollout_only": True}, "--debug-rollout-only"),
            ({"debug_skip_weight_update": True}, "--debug-skip-weight-update"),
        ],
    )
    def test_an_export_is_refused_without_weight_updates(self, tmp_path, overrides, flag):
        """Without a weight update the export of a step would never be written."""
        with pytest.raises(ValueError, match=flag):
            validate_engine_weights_export_args(_export_args(tmp_path, **overrides))

    @pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
    def test_the_default_checkpointer_exports_only_beside_megatron_steps(self, tmp_path, backend):
        """It writes iter_N/weights; FSDP saves rollout N into iter_{N+1} and torchtitan under its own tree."""
        with pytest.raises(ValueError, match=f"--train-backend {backend} keeps its steps elsewhere"):
            validate_engine_weights_export_args(_export_args(tmp_path, train_backend=backend))
        validate_engine_weights_export_args(
            _export_args(tmp_path, train_backend=backend, custom_checkpointer_path="checkpoint_service.plugin")
        )

    def test_the_default_checkpointer_exports_only_beside_its_own_iter_dirs(self, tmp_path):
        """--megatron-config trainers save under <save>/trainers/<trainer_id>, not beside iter_N/weights."""
        with pytest.raises(ValueError, match="--megatron-config trainers save under"):
            validate_engine_weights_export_args(_export_args(tmp_path, megatron_config="trainers.yaml"))

    def test_a_lora_run_is_refused(self, tmp_path):
        """A LoRA update streams the adapter, so the export would hold the base weights without it."""
        with pytest.raises(ValueError, match="LoRA"):
            validate_engine_weights_export_args(_export_args(tmp_path, lora_rank=8))

    def test_a_format_the_protocol_does_not_write_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="--save-engine-weights-format 'delta'"):
            validate_engine_weights_export_args(_export_args(tmp_path, save_engine_weights_format="delta"))

    def test_a_supported_run_and_a_run_without_exports_pass(self, tmp_path):
        validate_engine_weights_export_args(_export_args(tmp_path))
        validate_engine_weights_export_args(_export_args(tmp_path, save_engine_weights_interval=None))
