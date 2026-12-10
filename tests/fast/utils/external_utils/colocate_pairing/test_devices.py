from __future__ import annotations

from pathlib import Path

import pytest

from miles.utils.external_utils.colocate_pairing import devices

_TRAINER_CARDS = ["GPU-aaaa", "GPU-bbbb"]
_HOST_INDEX = {"GPU-aaaa": 5, "GPU-bbbb": 1}


@pytest.fixture
def devices_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(devices, "_DEVICES_DIR", tmp_path)
    monkeypatch.setattr(devices, "_wait_until_idle", lambda used_bytes, *, timeout: None)
    monkeypatch.setattr(devices, "_host_index_of", _HOST_INDEX.__getitem__)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    return tmp_path


class TestVisibleDevicesEnv:
    def test_names_discontiguous_host_cards_in_the_trainer_order(self):
        """cuda:0 of the engine must be the trainer's cuda:0, here host card 5, or an IPC handle opens elsewhere."""
        env = devices.visible_devices_env(_TRAINER_CARDS, host_index_of=_HOST_INDEX.__getitem__)

        assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "5,1"}


class TestPublishAndAttach:
    def test_the_engine_attaches_to_the_cards_the_trainer_published(self, devices_dir, monkeypatch):
        """The trainer pod's uid is the only name both pods know for the file."""
        monkeypatch.setattr(devices, "_cuda_uuids", lambda: list(_TRAINER_CARDS))

        devices.publish(trainer_pod_uid="uid-t")
        env = devices.attach(trainer_pod_uid="uid-t")

        assert env["CUDA_VISIBLE_DEVICES"] == "5,1"

    def test_the_engine_refuses_to_start_when_cuda_sees_other_cards(self, devices_dir, monkeypatch):
        """A CUDA that started before attach, or ignores the variable, would hand the engine someone else's card."""
        monkeypatch.setattr(devices, "_cuda_uuids", lambda: list(_TRAINER_CARDS))
        devices.publish(trainer_pod_uid="uid-t")
        monkeypatch.setattr(devices, "_cuda_uuids", lambda: ["GPU-0000", "GPU-1111"])

        with pytest.raises(AssertionError, match="not the paired trainer's cards"):
            devices.attach(trainer_pod_uid="uid-t")


class TestWaitUntilIdle:
    def test_gives_up_on_a_card_the_previous_job_still_holds(self):
        """Starting on a card another job still runs on is the bug this replaces; a clear failure is the fallback."""
        held = [devices.IDLE_USED_BYTES + (1 << 30), 600 << 20]

        with pytest.raises(AssertionError, match=r"still hold \[2048, 600\] MiB"):
            devices._wait_until_idle(lambda: held, timeout=0)

    def test_passes_cards_with_only_the_idle_driver_footprint(self):
        devices._wait_until_idle(lambda: [613 << 20, 613 << 20], timeout=0)
