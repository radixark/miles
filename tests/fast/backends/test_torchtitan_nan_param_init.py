from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from miles.backends.torchtitan_utils.nan_param_init import nan_fill_, nan_param_init, unloaded_params
from miles.utils.distributed_utils import RanksFailedError


_SHARED_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02)}


@dataclass
class _Leaf:
    param_init: dict | None = None


@dataclass
class _Node:
    head: _Leaf
    layers: list = field(default_factory=list)
    by_name: dict = field(default_factory=dict)


def test_every_param_init_in_the_tree_becomes_a_nan_fill_without_touching_shared_dicts():
    shared = _Leaf(param_init=_SHARED_INIT)
    config = _Node(
        head=_Leaf(param_init={"weight": nn.init.normal_, "bias": nn.init.zeros_}),
        layers=[shared, shared, _Leaf(param_init=None)],
        by_name={"norm": _Leaf(param_init={"weight": nn.init.ones_})},
    )
    nan_param_init(config)
    assert config.head.param_init == {"weight": nan_fill_, "bias": nan_fill_}
    assert shared.param_init == {"weight": nan_fill_}
    assert config.layers[2].param_init is None
    assert config.by_name["norm"].param_init == {"weight": nan_fill_}
    # the module-level dict flavors share across models keeps its random init
    assert _SHARED_INIT["weight"].func is nn.init.trunc_normal_


def test_unloaded_params_names_what_still_holds_nan_and_counts_tied_params_once():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    model[1].weight = model[0].weight
    with torch.no_grad():
        for param in model.parameters():
            nan_fill_(param)
        model[0].weight.copy_(torch.ones(4, 4))
        model[0].bias.zero_()
    assert unloaded_params([model]) == ["1.bias"]
    assert unloaded_params([nn.Sequential()]) == []


def test_qwen3_built_with_nan_param_init_starts_with_every_param_nan():
    pytest.importorskip("torchtitan")
    from torchtitan.config import ParallelismConfig
    from torchtitan.models.qwen3 import build_model_config

    config = build_model_config("debugmodel", parallelism=ParallelismConfig(), seq_len=256)
    nan_param_init(config)
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="cpu")
    with torch.no_grad():
        model.init_weights(buffer_device=None)
    names = [name for name, _ in model.named_parameters()]
    assert names and unloaded_params([model]) == names


@pytest.mark.parametrize("loaded", [True, False])
def test_load_fails_while_a_param_holds_its_nan_init(monkeypatch, loaded):
    pytest.importorskip("torchtitan")
    from torchtitan.components.checkpointer import MODEL, CheckpointManager

    from miles.backends.torchtitan_utils.components import TiedCheckpointManager

    model = nn.Linear(2, 2)
    with torch.no_grad():
        nan_fill_(model.weight)
        model.bias.zero_()
    monkeypatch.setattr(CheckpointManager, "load", lambda self, step=-1: loaded)
    manager = TiedCheckpointManager.__new__(TiedCheckpointManager)
    manager.states = {MODEL: SimpleNamespace(model=[model])}

    manager.nan_param_init = False
    assert manager.load() is loaded
    manager.nan_param_init = True
    with pytest.raises(RanksFailedError, match="weight" if loaded else "no checkpoint loaded"):
        manager.load()
    if loaded:
        with torch.no_grad():
            model.weight.zero_()
        assert manager.load() is True


def test_a_failure_inside_the_load_goes_through_the_agreement(monkeypatch):
    pytest.importorskip("torchtitan")
    from torchtitan.components.checkpointer import MODEL, CheckpointManager

    from miles.backends.torchtitan_utils.components import TiedCheckpointManager

    def failing_load(self, step=-1):
        raise OSError("shard went away")

    monkeypatch.setattr(CheckpointManager, "load", failing_load)
    manager = TiedCheckpointManager.__new__(TiedCheckpointManager)
    manager.states = {MODEL: SimpleNamespace(model=[nn.Linear(2, 2)])}
    manager.nan_param_init = True
    with pytest.raises(RanksFailedError, match="checkpoint load failed: rank 0: shard went away"):
        manager.load()
