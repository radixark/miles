"""The sglang.srt.plugins entry point installs the receiver through hooks instead of SGLang call sites."""

import importlib.metadata
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib
from fastapi import FastAPI
from miles_gpu_delta.receiver import integration
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

_MIXIN = "sglang.srt.managers.tokenizer_control_mixin.TokenizerControlMixin"


@pytest.fixture
def hooks(monkeypatch):
    registered = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        classmethod(lambda cls, target, hook, hook_type: registered.setdefault(target, (hook, hook_type))),
    )
    integration.register()
    return registered


def test_entry_point_names_register():
    pyproject = tomllib.loads((Path(__file__).parents[5] / "packages/miles-gpu-delta/pyproject.toml").read_text())
    entry = pyproject["project"]["entry-points"]["sglang.srt.plugins"]["miles_gpu_delta"]
    assert entry == "miles_gpu_delta.receiver.integration:register"


def test_entry_point_discovered_by_importlib_metadata():
    entries = list(importlib.metadata.entry_points(group="sglang.srt.plugins").select(name="miles_gpu_delta"))
    assert [entry.value for entry in entries] == ["miles_gpu_delta.receiver.integration:register"]
    assert entries[0].load() is integration.register


def test_hooks_target_the_three_former_call_sites(hooks):
    assert set(hooks) == {
        "sglang.srt.managers.scheduler.Scheduler.init_request_dispatcher",
        f"{_MIXIN}.init_communicators",
        f"{_MIXIN}.update_control_communicator_fan_out",
    }
    assert {hook_type for _, hook_type in hooks.values()} == {HookType.AFTER}


def test_scheduler_hook_wraps_the_dispatcher(hooks, monkeypatch):
    monkeypatch.setattr(integration, "with_gpu_delta_controls", lambda scheduler, dispatcher: ("wrapped", dispatcher))
    scheduler = SimpleNamespace(_request_dispatcher="original")
    hook, _ = hooks["sglang.srt.managers.scheduler.Scheduler.init_request_dispatcher"]
    hook(None, scheduler)
    assert scheduler._request_dispatcher == ("wrapped", "original")


@pytest.mark.parametrize("serves_http", [True, False])
def test_tokenizer_hooks_install_control_routes_and_fan_out(hooks, monkeypatch, serves_http):
    import sglang.srt.runtime_context as runtime_context

    monkeypatch.setattr(runtime_context, "get_parallel", lambda: SimpleNamespace(num_dp_ranks=2))
    controls = []
    monkeypatch.setattr(integration, "init_tokenizer_control", lambda manager, count: controls.append(("init", count)))
    monkeypatch.setattr(
        integration, "update_tokenizer_fan_out", lambda manager, count: controls.append(("fan", count))
    )
    app = FastAPI()
    if serves_http:
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.http_server",
            SimpleNamespace(app=app, get_global_state=lambda: None),
        )
    else:
        monkeypatch.delitem(sys.modules, "sglang.srt.entrypoints.http_server", raising=False)
    manager = object()
    hooks[f"{_MIXIN}.init_communicators"][0](None, manager)
    hooks[f"{_MIXIN}.update_control_communicator_fan_out"][0](None, manager, 4)
    assert controls == [("init", 2), ("fan", 4)]
    paths = {route.path for route in app.routes}
    assert ("/get_gpu_delta_info" in paths) == serves_http
