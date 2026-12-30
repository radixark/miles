import asyncio
import base64
import io
import json
import os
import pickle
from argparse import Namespace
from collections.abc import Callable
from unittest.mock import patch

import httpx
import pytest
import safetensors.torch
import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocols import http_lora
from miles.backends.training_utils.weight_update.protocols.http_lora import (
    UpdateWeightHttpLoraPath,
    UpdateWeightHttpLoraTensors,
)
from miles.utils.args.custom_function import CustomFunctionConfig, resolve_custom_function_configs
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.args.schema import BaseConfig
from miles.utils.function_registry import function_registry
from miles.utils.lora.utils import LORA_ADAPTER_NAME

_MODULE = "miles.backends.training_utils.weight_update.protocols.http_lora"
_HF_KEY = "model.layers.0.self_attn.q_proj.lora_A.weight"


def _http_error(status_code: int, text: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://engine")
    return httpx.HTTPStatusError(text, request=request, response=httpx.Response(status_code, text=text))


class _FakeEngine:
    """Models SGLang's LoRA registry: a held name rejects a plain load; upsert replaces it."""

    def __init__(self, url: str = "http://e:1", held: dict | None = None) -> None:
        self.server_url = url
        self.served: dict[str, object] = dict(held or {})
        self.calls: list[str] = []
        self.load_error: httpx.HTTPStatusError | None = None
        self.load_hangs = False
        self.pause_error: Exception | None = None

    async def load_lora_adapter(self, lora_name, lora_path, pinned=False, upsert=False):
        if self.load_hangs:
            await asyncio.sleep(60)
        return self._load("load", lora_name, lora_path, upsert)

    def _load(self, route: str, lora_name: str, payload: object, upsert: bool) -> dict:
        self.calls.append(f"{route}+upsert" if upsert else route)
        if self.load_error is not None:
            raise self.load_error
        if lora_name in self.served and not upsert:
            raise _http_error(400, f"LoRA with name {lora_name} already exists. Loaded LoRAs: [{lora_name}]")
        self.served[lora_name] = payload
        return {"success": True}

    async def pause_generation(self, mode="retract"):
        self.calls.append("pause")
        if self.pause_error is not None:
            raise self.pause_error

    async def flush_cache(self):
        self.calls.append("flush")

    async def continue_generation(self):
        self.calls.append("resume")

    async def update_weight_version(self, weight_version, abort_all_requests=False):
        self.calls.append(f"version={weight_version}")


class _FakeSessionEngine:
    """Records what a weight-update session receives; the session frame itself belongs to the updater."""

    def __init__(self, url: str = "http://e:1", reject: bool = False) -> None:
        self.server_url = url
        self.reject = reject
        self.posted: list[list[str]] = []

    async def update_weights_from_tensor(self, serialized_named_tensors, load_format=None, flush_cache=False, **_):
        self.posted.append(list(serialized_named_tensors))
        if self.reject:
            return {"success": False, "error_message": "stash refused"}
        return {"success": True, "message": "Success"}

    async def update_weights_from_tensor_encoded(self, body: bytes):
        return await self.update_weights_from_tensor(**json.loads(body))


def _make_args(tmp_path, **overrides) -> Namespace:
    args = Namespace(
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.0,
        lora_adapter_targets=["q_proj", "v_proj"],
        update_weight_disk_dir=str(tmp_path),
        custom_update_weight_post_write_path=None,
        http_lora_ship="path",
        fully_async=False,
        colocate=False,
        pause_generation_mode="retract",
        ft_components=[],
        update_weight_engine_request_timeout=10.0,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _connect(
    args: Namespace, engines: list, gpu_counts: list[int] | None = None, protocol_cls=UpdateWeightHttpLoraPath
):
    protocol = protocol_cls(args)
    with patch(f"{_MODULE}.dist.get_rank", return_value=0):
        protocol.connect(
            engines,
            gpu_counts or [1] * len(engines),
            None,
            engine_cell_ids=[f"cell-{index}" for index in range(len(engines))],
            parallel_state=None,
            placement=WeightUpdatePlacement(gather_pp=True),
            selector="all",
        )
    return protocol


def _sync(protocol: UpdateWeightHttpLoraPath, weight_version: int, adapter_value: float = 1.0) -> None:
    protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{_HF_KEY}", torch.full((16, 8), adapter_value))])
    protocol.finalize(weight_version)


def _served_path(engine: _FakeEngine) -> str:
    return os.path.basename(engine.served[LORA_ADAPTER_NAME])


def test_every_sync_upserts_in_place_under_a_pause(tmp_path):
    engine = _FakeEngine()
    protocol = _connect(_make_args(tmp_path), [engine])

    _sync(protocol, 1)
    assert engine.calls == ["pause", "flush", "load+upsert", "version=1", "resume"]
    engine.calls.clear()
    _sync(protocol, 2)

    assert _served_path(engine).endswith("_v2")
    assert engine.calls == ["pause", "flush", "load+upsert", "version=2", "resume"]


def test_an_adapter_left_by_an_earlier_run_is_replaced_in_place(tmp_path):
    engine = _FakeEngine(held={LORA_ADAPTER_NAME: "/old/run/v30"})
    protocol = _connect(_make_args(tmp_path), [engine])

    _sync(protocol, 1)

    assert _served_path(engine).endswith("_v1")
    assert engine.calls == ["pause", "flush", "load+upsert", "version=1", "resume"]


def test_a_load_failure_raises_and_resumes(tmp_path):
    engine = _FakeEngine()
    engine.load_error = _http_error(400, "rank 64 exceeds --max-lora-rank")
    protocol = _connect(_make_args(tmp_path), [engine])

    with pytest.raises(httpx.HTTPStatusError, match="max-lora-rank"):
        _sync(protocol, 1)
    assert engine.calls[-1] == "resume"


def test_a_load_is_bounded_by_the_engine_request_timeout(tmp_path):
    engine = _FakeEngine()
    engine.load_hangs = True
    protocol = _connect(_make_args(tmp_path, update_weight_engine_request_timeout=0.05), [engine])

    with pytest.raises(TimeoutError):
        _sync(protocol, 1)
    assert engine.calls[-1] == "resume"


def test_a_failed_pause_still_resumes_the_fleet(tmp_path):
    engine = _FakeEngine()
    engine.pause_error = TimeoutError("Timeout while flushing cache")
    protocol = _connect(_make_args(tmp_path), [engine])

    with pytest.raises(TimeoutError):
        _sync(protocol, 1)
    assert engine.calls == ["pause", "resume"]


def test_path_mode_stages_a_peft_dir_with_the_run_lora_config(tmp_path):
    engine = _FakeEngine()
    protocol = _connect(_make_args(tmp_path), [engine])

    _sync(protocol, 1, adapter_value=3.0)

    adapter_dir = engine.served[LORA_ADAPTER_NAME]
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        config = json.load(f)
    assert config["r"] == 16 and config["lora_alpha"] == 32 and config["target_modules"] == ["q_proj", "v_proj"]
    weights = safetensors.torch.load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    assert torch.equal(weights[_HF_KEY], torch.full((16, 8), 3.0))


def test_path_mode_keeps_the_newest_versions_of_this_run_only(tmp_path):
    os.makedirs(tmp_path / f"{LORA_ADAPTER_NAME}_19990101-000000_v30")
    protocol = _connect(_make_args(tmp_path), [_FakeEngine()])

    for version in range(1, 6):
        _sync(protocol, version)

    own_versions = sorted(name for name in os.listdir(tmp_path) if protocol._run_tag in name)
    assert [name.rsplit("_v", 1)[1] for name in own_versions] == ["3", "4", "5"]
    assert os.path.isdir(tmp_path / f"{LORA_ADAPTER_NAME}_19990101-000000_v30")


class _PublishConfig(BaseConfig):
    publish_bucket: str = "default"


class _HookRunConfig(BaseConfig):
    custom_update_weight_post_write_path: CustomFunctionConfig | None


def _connect_with_hook(args: Namespace, hook: Callable, engines: list) -> UpdateWeightHttpLoraPath:
    args.custom_update_weight_post_write_path = "test_http_lora.hook"
    with function_registry.temporary("test_http_lora.hook", hook):
        resolve_custom_function_configs(args, config_class=_HookRunConfig)
        return _connect(ImmutableNamespace(**vars(args)), engines)


def test_the_post_write_hook_reads_its_own_flag_and_sees_the_staged_adapter_before_any_load(tmp_path):
    engines = [_FakeEngine("http://a:1"), _FakeEngine("http://b:1")]
    seen = []

    def publish(args, adapter_dir, rollout_engines):
        assert sorted(os.listdir(adapter_dir)) == ["adapter_config.json", "adapter_model.safetensors"]
        assert [engine.calls for engine in engines] == [[], []]
        seen.append((args.publish_bucket, adapter_dir, rollout_engines))

    publish.config_class = _PublishConfig
    protocol = _connect_with_hook(_make_args(tmp_path, publish_bucket="s3://adapters"), publish, engines)
    assert "publish_bucket" not in dict(protocol.args)

    _sync(protocol, 1)

    assert seen == [("s3://adapters", engines[0].served[LORA_ADAPTER_NAME], engines)]


def test_a_post_write_hook_without_a_config_class_reads_the_run_args(tmp_path):
    engine = _FakeEngine()
    seen = []

    def publish(args, adapter_dir, rollout_engines):
        seen.append((args.update_weight_disk_dir, args.lora_rank))

    _sync(_connect_with_hook(_make_args(tmp_path), publish, [engine]), 1)

    assert seen == [(str(tmp_path), 16)]
    assert _served_path(engine).endswith("_v1")


def _tensors_args(tmp_path) -> Namespace:
    return _make_args(tmp_path, http_lora_ship="tensors", update_weight_disk_dir=None)


def test_tensors_mode_posts_one_copy_per_engine_whatever_its_gpu_count_and_writes_nothing(tmp_path):
    engines = [_FakeSessionEngine("http://a:1"), _FakeSessionEngine("http://b:1")]
    protocol = _connect(_tensors_args(tmp_path), engines, gpu_counts=[2, 8], protocol_cls=UpdateWeightHttpLoraTensors)

    name = f"{LORA_ADAPTER_NAME}:{_HF_KEY}"
    protocol.send_bucket([(name, torch.full((16, 8), 5.0))])
    protocol.finalize(1)

    for engine in engines:
        # The engine shares the single payload across its TP ranks.
        assert len(engine.posted) == 1 and len(engine.posted[0]) == 1
        named = pickle.loads(base64.b64decode(engine.posted[0][0]))
        assert [n for n, _ in named] == [name]
        assert torch.equal(named[0][1], torch.full((16, 8), 5.0))
    assert not any(tmp_path.iterdir())
    assert protocol.pop_metrics()["http_lora/bytes"] == 16 * 8 * 4


def test_tensors_mode_raises_when_an_engine_rejects_a_bucket(tmp_path):
    engines = [_FakeSessionEngine("http://a:1"), _FakeSessionEngine("http://b:1", reject=True)]
    protocol = _connect(_tensors_args(tmp_path), engines, protocol_cls=UpdateWeightHttpLoraTensors)

    with pytest.raises(RuntimeError, match="stash refused"):
        protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{_HF_KEY}", torch.ones(2, 2))])


def test_tensors_mode_rejects_a_bucket_for_another_adapter(tmp_path):
    protocol = _connect(_tensors_args(tmp_path), [_FakeSessionEngine()], protocol_cls=UpdateWeightHttpLoraTensors)

    with pytest.raises(AssertionError, match="one adapter"):
        protocol.send_bucket([(f"other:{_HF_KEY}", torch.ones(2, 2))])


def _foreign_load_from_bytes(b):
    return torch.load(io.BytesIO(b), weights_only=True)


def test_tensors_payload_names_the_stock_torch_loader_under_a_patched_torch(monkeypatch):
    monkeypatch.setattr(torch.storage, "_load_from_bytes", _foreign_load_from_bytes)
    assert b"_foreign_load_from_bytes" in pickle.dumps({"w": torch.ones(2, 2)})

    payload = http_lora._pickle_with_torch_globals({"w": torch.ones(2, 2)})

    assert b"_foreign_load_from_bytes" not in payload
    assert torch.storage._load_from_bytes is _foreign_load_from_bytes
    monkeypatch.undo()
    assert torch.equal(pickle.loads(payload)["w"], torch.ones(2, 2))
