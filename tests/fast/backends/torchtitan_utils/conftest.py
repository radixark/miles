import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _unexpected_backend_call(*args: object, **kwargs: object) -> None:
    raise AssertionError("Rejected requests must not initialize the TorchTitan backend")


@pytest.fixture
def titan_actor_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    config = ModuleType("miles.backends.torchtitan_utils.config")
    config.build_trainer_config = _unexpected_backend_call
    trainer = ModuleType("miles.backends.torchtitan_utils.trainer")
    trainer.TitanTrainer = _unexpected_backend_call
    monkeypatch.setitem(sys.modules, config.__name__, config)
    monkeypatch.setitem(sys.modules, trainer.__name__, trainer)

    return _load_backend_file("actor")


class _CheckpointManager:
    """How torchtitan picks a checkpoint: the latest under its own folder, else ``initial_load_path``."""

    class Config:
        pass

    save_future = None

    def __init__(self, folder: Path, initial_load_path: Path | None) -> None:
        self.folder, self.initial_load_path = folder, initial_load_path

    def _create_checkpoint_id(self, step: int) -> str:
        return str(Path(self.folder) / f"step-{step}")

    def save(self, step: int) -> None:
        Path(self._create_checkpoint_id(step)).mkdir(parents=True, exist_ok=True)

    def load(self) -> None:
        steps = [int(path.name.removeprefix("step-")) for path in Path(self.folder).glob("step-*")]
        checkpoint = self._create_checkpoint_id(max(steps)) if steps else self.initial_load_path
        if checkpoint is not None:
            self._load_checkpoint({}, str(checkpoint), from_hf=False, from_quantized=False)

    def _load_checkpoint(self, states: dict, checkpoint_id: str, *, from_hf: bool, from_quantized: bool) -> None:
        pass


@pytest.fixture
def titan_components_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    checkpointer = ModuleType("torchtitan.components.checkpointer")
    checkpointer.MODEL, checkpointer.CheckpointManager = "model", _CheckpointManager
    for name in ("torchtitan", "torchtitan.components"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, checkpointer.__name__, checkpointer)
    return _load_backend_file("components")


def _load_backend_file(name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[4] / f"miles/backends/torchtitan_utils/{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_titan_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
