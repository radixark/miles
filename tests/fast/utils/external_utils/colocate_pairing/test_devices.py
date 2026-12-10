from __future__ import annotations

import os
from pathlib import Path

import pytest

from miles.utils.external_utils.colocate_pairing import devices

_TRAINER_CARDS = ["GPU-aaaa", "GPU-bbbb"]
_HOST_INDEX = {"GPU-aaaa": 5, "GPU-bbbb": 1}


@pytest.fixture
def devices_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(devices, "_DEVICES_DIR", tmp_path)
    monkeypatch.setattr(devices, "_host_index_of", _HOST_INDEX.__getitem__)
    # attach writes the process env the command is exec'd with; a copy keeps that from leaking into later tests
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if not k.startswith("CUDA_")})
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
        devices.attach(trainer_pod_uid="uid-t")

        assert (os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"]) == ("PCI_BUS_ID", "5,1")

    def test_the_engine_refuses_to_start_when_cuda_sees_other_cards(self, devices_dir, monkeypatch):
        """A CUDA that started before attach, or ignores the variable, would hand the engine someone else's card."""
        monkeypatch.setattr(devices, "_cuda_uuids", lambda: list(_TRAINER_CARDS))
        devices.publish(trainer_pod_uid="uid-t")
        monkeypatch.setattr(devices, "_cuda_uuids", lambda: ["GPU-0000", "GPU-1111"])

        with pytest.raises(AssertionError, match="not the paired trainer's cards"):
            devices.attach(trainer_pod_uid="uid-t")
