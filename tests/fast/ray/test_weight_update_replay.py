from pathlib import Path
from types import SimpleNamespace

import pytest

from miles.ray import placement_group
from miles.ray.rollout.inference_controller import InferenceController
from miles.ray.train_actor import WeightUpdateOutput
from miles.utils.audit_utils.checksum_utils import diff_inference_engine_checksums
from miles.utils.context_lock import ContextLock

_KERNEL_STATE = {"model.layers.0.self_attn.kv_b_proj.weight": "aa", "model.layers.0.self_attn.w_kc": "bb"}


def _engine_body(checksums: dict[str, str]) -> dict:
    return {"success": True, "ranks": [{"checksums": checksums, "parallelism_info": [{"rank": 0}]}]}


class _ReplayServer:
    """Engines whose kernel state is `synced` until a disk reload makes it `reloaded`."""

    def __init__(self, *, synced: dict[str, str], reloaded: dict[str, str]) -> None:
        self._state, self._reloaded = synced, reloaded
        self.calls: list[tuple] = []

    async def check_weights(self, *, action: str, selector: str, cell_ids: list[str]) -> list[tuple]:
        self.calls.append(("check_weights", action, selector, tuple(cell_ids)))
        return [(SimpleNamespace(cell_id=cell_id), _engine_body(self._state)) for cell_id in cell_ids]

    async def reload_weights_from_disk(self, checkpoint_dir: str, weight_version: str, cell_ids: list[str]) -> None:
        self.calls.append(("reload", checkpoint_dir, weight_version, tuple(cell_ids)))
        self._state = self._reloaded


async def _check_replay(srv: _ReplayServer) -> None:
    controller = InferenceController.__new__(InferenceController)
    controller.args = SimpleNamespace(check_weight_update_selector="target")
    controller.context_lock = ContextLock("InferenceController")
    controller._get_updatable_server = lambda model_id=None: srv
    async with controller.context_lock:
        await controller._check_weight_update_replay(
            model_id=None, cell_ids=["engine-0"], checkpoint_dir="/replay/weight_v7", weight_version="7"
        )


class TestControllerComparesTheSyncedEngineWithAReload:
    async def test_an_update_the_reload_does_not_change_passes(self):
        srv = _ReplayServer(synced=_KERNEL_STATE, reloaded=_KERNEL_STATE)

        await _check_replay(srv)

        assert srv.calls == [
            ("check_weights", "kernel_state_checksum", "target", ("engine-0",)),
            ("reload", "/replay/weight_v7", "7", ("engine-0",)),
            ("check_weights", "kernel_state_checksum", "target", ("engine-0",)),
        ]

    async def test_a_derived_tensor_the_update_left_stale_fails_by_name(self):
        """A transfer that rewrites kv_b_proj but not the w_kc derived from it differs from the loader's result."""
        srv = _ReplayServer(synced=_KERNEL_STATE, reloaded=_KERNEL_STATE | {"model.layers.0.self_attn.w_kc": "cc"})

        with pytest.raises(RuntimeError, match=r"version 7 .* cell engine-0: 1 tensors differ.*self_attn\.w_kc"):
            await _check_replay(srv)


def test_the_diff_names_changed_and_one_sided_tensors():
    expected = {"same": "1", "changed": "2", "only_expected": "3"}
    actual = {"same": "1", "changed": "9", "only_actual": "4"}

    assert diff_inference_engine_checksums(expected, actual) == ["changed", "only_actual", "only_expected"]


class _Recorder:
    def __init__(self, calls: list, *, end_error: Exception | None = None) -> None:
        self.calls = calls
        self.admission_versions = []
        self._end_error = end_error

    async def start_update_weights(self, model_id=None):
        return SimpleNamespace(snapshot_cell_id_to_hashes={"engine-0": "hash"})

    async def update_weights(self, info, rollout_id, export_dir):
        self.calls.append("update_weights")
        return WeightUpdateOutput(weight_version=7, failed_cell_ids=())

    async def export_hf(self, rollout_id, path):
        self.calls.append(("export_hf", rollout_id, path))
        Path(path).mkdir(parents=True)

    async def abort_update_weights(self):
        self.calls.append("abort")

    async def end_update_weights(self, **kwargs):
        self.admission_versions.append(kwargs["weight_version"])
        self.calls.append(("end", kwargs["replay_checkpoint_dir"], kwargs["replay_weight_version"]))
        if self._end_error is not None:
            raise self._end_error
        return []

    async def set_weight_version(self, weight_version, trainer_model_id=None):
        self.calls.append(("set_weight_version", weight_version))


def _args(replay_dir):
    return SimpleNamespace(
        check_weight_update_replay_dir=None if replay_dir is None else str(replay_dir),
        log_inference_engine_weight_checksums=False,
    )


class TestDriverExportsTheSyncedVersionForTheReplay:
    async def test_the_export_follows_the_update_and_is_deleted_once_checked(self, tmp_path):
        calls: list = []
        recorder = _Recorder(calls)
        export_dir = str(tmp_path / "weight_v7")

        await placement_group.update_weights(_args(tmp_path), recorder, recorder, recorder)

        assert calls == [
            "update_weights",
            ("export_hf", 0, export_dir),
            ("end", export_dir, "7"),
            ("set_weight_version", 7),
        ]
        assert not (tmp_path / "weight_v7").exists()
        assert recorder.admission_versions == ["7"]

    async def test_a_rejected_export_preserves_the_preexisting_directory(self, tmp_path):
        recorder = _Recorder([])
        original = tmp_path / "weight_v7/partial"
        original.parent.mkdir()
        original.touch()

        with pytest.raises(FileExistsError):
            await placement_group.update_weights(_args(tmp_path), recorder, recorder, recorder)

        assert original.exists()
        assert recorder.calls[-1] == "abort"

    async def test_a_failed_check_still_deletes_the_export(self, tmp_path):
        recorder = _Recorder([], end_error=RuntimeError("tensors differ"))

        with pytest.raises(RuntimeError, match="tensors differ"):
            await placement_group.update_weights(_args(tmp_path), recorder, recorder, recorder)

        assert not (tmp_path / "weight_v7").exists()
        assert recorder.admission_versions == ["7"]

    async def test_without_the_flag_nothing_is_exported_or_replayed(self, tmp_path):
        calls: list = []
        recorder = _Recorder(calls)

        await placement_group.update_weights(_args(None), recorder, recorder, recorder)

        assert calls == ["update_weights", ("end", None, None), ("set_weight_version", 7)]
        assert recorder.admission_versions == ["7"]
