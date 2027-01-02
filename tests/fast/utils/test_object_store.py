import itertools
import json
import os
import pickle
import shutil
import socket
import subprocess
import sys
import time
from argparse import Namespace
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter, ValidationError
from tests.fast.import_isolation_utils import run_with_blocked_imports

from miles.backends.training_utils.weight_update.protocols.transports import mooncake as mooncake_transport
from miles.ray.rollout.train_data_conversion import ROLLOUT_DATA_VALUE_SPEC
from miles.utils import object_store
from miles.utils.object_store_config import apply_mooncake_handshake_defaults, compute_mooncake_handshake_env_vars
from miles.utils.output_store import config as output_store_config


def _mooncake_available() -> bool:
    if shutil.which("mooncake_master") is None:
        return False
    try:
        from mooncake.structured_object_store import FieldSchema, export_ref  # noqa: F401
    except ImportError:
        return False
    return True


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _tolist(value: Any) -> list:
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _make_rollout_data() -> dict[str, Any]:
    return {
        "tokens": [torch.tensor([1, 2, 3], dtype=torch.int32), torch.tensor([4, 5], dtype=torch.int32)],
        "loss_masks": [torch.tensor([1, 1, 1], dtype=torch.int32), torch.tensor([1, 1], dtype=torch.int32)],
        "rewards": [0.5, 1.0],
        "response_lengths": [3, 2],
        "partition": [0, 1],
        "sample_indices": [0, 1],
        "truncated": [0, 0],
        "raw_reward": [0.5, 1.0],
        "total_lengths": [3, 2],
        "prompt": ["hello", "world"],
        "metadata": [{"a": 1}, {"b": 2}],
        "weight_versions": [
            [
                {"spans": [{"version": "2", "abs_start": 1, "abs_end": 3}], "prefill_spans": [], "output_start": 1},
                {
                    "spans": [{"version": "3", "abs_start": 3, "abs_end": 3}],
                    "prefill_spans": [
                        {"version": "1", "abs_start": 0, "abs_end": 2},
                        {"version": "3", "abs_start": 2, "abs_end": 3},
                    ],
                    "output_start": 3,
                },
            ],
            [],
        ],
        # StorePlan.to_dict rows: a forced segment has a null key.
        "rollout_store_plan": [
            {
                "fields": {"sampling_mask": [["miles/r0", 0, 2], [None, 0, 1]]},
                "refs": [
                    {
                        "backend": "mooncake",
                        "key": "miles/r0",
                        "fields": [
                            {
                                "name": "output_token_sampling_mask_lengths",
                                "dtype": "int32",
                                "shape": [2],
                                "codec": "raw",
                                "nbytes": 8,
                            }
                        ],
                    }
                ],
            },
            {"fields": {"sampling_mask": [[None, 0, 2]]}, "refs": []},
        ],
    }


def _assert_roundtrip_equal(fetched: dict[str, Any], original: dict[str, Any]) -> None:
    assert sorted(fetched.keys()) == sorted(original.keys())
    assert [_tolist(t) for t in fetched["tokens"]] == [_tolist(t) for t in original["tokens"]]
    assert _tolist(fetched["rewards"]) == original["rewards"]
    assert _tolist(fetched["raw_reward"]) == original["raw_reward"]
    assert _tolist(fetched["total_lengths"]) == original["total_lengths"]
    assert list(fetched["prompt"]) == original["prompt"]
    assert list(fetched["weight_versions"]) == original["weight_versions"]
    assert list(fetched["metadata"]) == original["metadata"]
    assert list(fetched["rollout_store_plan"]) == original["rollout_store_plan"]


@pytest.fixture(autouse=True)
def _reset_object_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_store, "_INSTANCE", None)


class TestDefaultContributeSegment:
    def test_no_local_rank_contributes(self, monkeypatch: pytest.MonkeyPatch):
        """Processes without LOCAL_RANK (drivers, rollout manager) contribute by default."""
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        assert object_store._default_contribute_segment() is True

    def test_local_rank_zero_contributes(self, monkeypatch: pytest.MonkeyPatch):
        """LOCAL_RANK=0 contributes a segment."""
        monkeypatch.setenv("LOCAL_RANK", "0")
        assert object_store._default_contribute_segment() is True

    def test_nonzero_local_rank_does_not_contribute(self, monkeypatch: pytest.MonkeyPatch):
        """LOCAL_RANK>0 does not contribute a segment."""
        monkeypatch.setenv("LOCAL_RANK", "3")
        assert object_store._default_contribute_segment() is False


@dataclass
class _StubFieldSchema:
    codec: str
    nullable: bool
    metadata: dict[str, Any]


class TestFieldSchemasForValue:
    @pytest.fixture(autouse=True)
    def _stub_field_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(object_store, "FieldSchema", _StubFieldSchema)

    def test_none_spec_returns_none(self):
        """Without a value spec, no field schemas are generated."""
        assert object_store._field_schemas_for_value({"a": 1}, None) is None

    def test_auto_codec_pins_meta_info_section(self):
        """codec='auto' fields go to meta_info; others go to non_tensor_batch."""
        spec = {
            "scalar": object_store.ValueSpec(codec="auto"),
            "ragged": object_store.ValueSpec(codec="typed_ragged", dtype="int32"),
        }
        schemas = object_store._field_schemas_for_value({"scalar": 1, "ragged": [2]}, spec)
        assert schemas["scalar"].metadata["section"] == "meta_info"
        assert schemas["ragged"].metadata["section"] == "non_tensor_batch"

    def test_dtype_included_only_when_set(self):
        """dtype appears in schema metadata only for specs that declare it."""
        spec = {
            "typed": object_store.ValueSpec(codec="typed_ragged", dtype="int32"),
            "untyped": object_store.ValueSpec(codec="msgpack"),
        }
        schemas = object_store._field_schemas_for_value({"typed": [1], "untyped": [2]}, spec)
        assert schemas["typed"].metadata["dtype"] == "int32"
        assert "dtype" not in schemas["untyped"].metadata
        assert all(schema.nullable is False for schema in schemas.values())

    def test_spec_fields_absent_from_value_are_skipped(self):
        """Spec entries for keys missing from the value dict produce no schema."""
        spec = {
            "present": object_store.ValueSpec(codec="auto"),
            "absent": object_store.ValueSpec(codec="auto"),
        }
        schemas = object_store._field_schemas_for_value({"present": 1}, spec)
        assert sorted(schemas.keys()) == ["present"]


class TestSingletonContract:
    def test_double_init_rejected(self):
        """Calling init_instance twice in one process asserts."""
        args = Namespace(object_store_backend="ray", worker_comm_backend="ray")
        object_store.init_instance(args)
        with pytest.raises(AssertionError):
            object_store.init_instance(args)

    def test_unknown_backend_rejected(self):
        """An unknown backend value raises ValueError from the enum lookup."""
        with pytest.raises(ValueError):
            object_store.init_instance(Namespace(object_store_backend="bogus"))


class TestObjectStoreGetResult:
    def test_value_property_and_release_on_exit(self):
        """The context manager exposes the value and calls release_fn exactly once on exit."""
        released: list[Any] = []
        result = object_store.ObjectStoreGetResult(value={"a": 1}, release_fn=released.append)
        assert result.value == {"a": 1}
        with result as value:
            assert value == {"a": 1}
            assert released == []
        assert released == [{"a": 1}]


class TestStoreObjectRefWireValidation:
    def test_a_wire_reference_without_a_backend_tag_is_rejected(self) -> None:
        """A wire reference without a backend discriminator is rejected."""
        adapter = TypeAdapter(object_store.StoreObjectRef)

        with pytest.raises(ValidationError):
            adapter.validate_json('{"payload": "opaque-reference"}')

    def test_a_corrupt_encoded_ray_reference_is_rejected_at_the_wire_boundary(self) -> None:
        """A Ray reference with corrupt cloudpickle data is rejected during wire validation."""
        adapter = TypeAdapter(object_store.StoreObjectRef)

        with pytest.raises(pickle.UnpicklingError):
            adapter.validate_json('{"backend": "ray", "payload": "bm90IGEgcGlja2xl"}')


class TestRayObjectStore:
    @pytest.fixture(scope="class", autouse=True)
    def _ray_minicluster(self, ray_local_mode):
        yield

    def test_roundtrip_and_noop_remove(self):
        """RayObjectStore puts/gets a rollout dict and remove is a no-op."""
        args = Namespace(object_store_backend="ray", worker_comm_backend="ray")
        store = object_store.init_instance(args)
        assert isinstance(store, object_store.RayObjectStore)

        data = _make_rollout_data()
        ref = store.put(value=data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
        get_result = store.get(ref)
        _assert_roundtrip_equal(get_result.value, data)
        with get_result:
            pass
        store.remove(ref)
        _assert_roundtrip_equal(store.get(ref).value, data)

    def test_roundtrip_preserves_narrow_routed_experts_dtypes(self):
        """Narrow uint8/int16 rollout_routed_experts survive store.put/get without widening."""
        args = Namespace(object_store_backend="ray", worker_comm_backend="ray")
        store = object_store.init_instance(args)

        data = _make_rollout_data()
        u8_rows = np.array([[[1, 2], [3, 255]], [[4, 5], [6, 7]]], dtype=np.uint8)
        i16_rows = np.array([[[1, 300], [-1, -1]]], dtype=np.int16)
        data["rollout_routed_experts"] = [u8_rows, i16_rows]

        ref = store.put(value=data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
        with store.get(ref) as fetched:
            _assert_roundtrip_equal(fetched, data)
            assert [arr.dtype for arr in fetched["rollout_routed_experts"]] == [np.uint8, np.int16]
            np.testing.assert_array_equal(fetched["rollout_routed_experts"][0], u8_rows)
            np.testing.assert_array_equal(fetched["rollout_routed_experts"][1], i16_rows)

    def test_get_instance_requires_init(self):
        """get_instance asserts when init_instance was never called."""
        with pytest.raises(AssertionError):
            object_store.get_instance()


@pytest.mark.skipif(not _mooncake_available(), reason="mooncake with structured_object_store API not installed")
class TestMooncakeObjectStore:
    @pytest.fixture(scope="class")
    def mooncake_master_port(self):
        port = _free_port()
        master = subprocess.Popen(
            ["mooncake_master", "--rpc_port", str(port), "--metrics_port", str(_free_port())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2)
        yield port
        master.terminate()
        master.wait(timeout=10)

    def _make_args(self, port: int) -> Namespace:
        return Namespace(
            object_store_backend="mooncake",
            mooncake_store_init_kwargs={
                "protocol": "tcp",
                "master_server_address": f"127.0.0.1:{port}",
                "global_segment_size": "64mb",
                "local_buffer_size": "64mb",
            },
            mooncake_replica_num=1,
        )

    def test_roundtrip_release_and_remove(self, mooncake_master_port: int):
        """MooncakeObjectStore round-trips a rollout dict; remove deletes the object."""
        store = object_store.init_instance(self._make_args(mooncake_master_port))
        assert isinstance(store, object_store.MooncakeObjectStore)

        data = _make_rollout_data()
        ref = store.put(value=data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
        get_result = store.get(ref)
        _assert_roundtrip_equal(get_result.value, data)
        with get_result:
            pass

        store.remove(ref)
        with pytest.raises(Exception):  # noqa: B017 - mooncake surfaces missing keys as varying exception types
            store.get(ref)

    def test_replica_num_below_one_rejected(self, mooncake_master_port: int):
        """Constructing the store with replica num < 1 raises ValueError."""
        args = self._make_args(mooncake_master_port)
        args.mooncake_replica_num = 0
        with pytest.raises(ValueError):
            object_store.init_instance(args)


def _track_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Advance the clock only when the operation or retry loop sleeps."""
    sleeps: list[float] = []
    monkeypatch.setattr(time, "monotonic", lambda: sum(sleeps))
    monkeypatch.setattr(time, "sleep", sleeps.append)
    return sleeps


class TestMooncakeSetupRetry:
    def _make_store(self) -> object_store.MooncakeObjectStore:
        return object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={"local_hostname": "127.0.0.1"}, mooncake_replica_num=1),
            contribute_segment=False,
        )

    def _stores_whose_setup_returns(
        self, monkeypatch: pytest.MonkeyPatch, setup_results: Iterable[int]
    ) -> tuple[list[Mock], list[float]]:
        """Every store the code under test creates, and every sleep it takes on a clock only sleeping advances."""
        results = iter(setup_results)
        stores: list[Mock] = []

        def create_store() -> Mock:
            stores.append(Mock(setup=Mock(side_effect=lambda config: next(results))))
            return stores[-1]

        monkeypatch.setattr(object_store, "MooncakeDistributedStore", create_store)
        return stores, _track_sleeps(monkeypatch)

    def test_setup_outlasts_a_master_that_is_not_answering_yet(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A master whose pod is still starting must delay the run, not end it."""
        stores, sleeps = self._stores_whose_setup_returns(monkeypatch, [-1, -1, -1, 0])

        self._make_store()

        assert [store.setup.call_count for store in stores] == [1, 1, 1, 1]
        assert len(sleeps) == 3
        assert object_store.MooncakeBundleTransfer.call_args.args == (stores[-1],)

    def test_a_master_that_never_answers_fails_the_run_at_the_deadline(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The run still ends with the store's own error once the master has had its time to start."""
        stores, sleeps = self._stores_whose_setup_returns(monkeypatch, itertools.repeat(-1))

        with pytest.raises(RuntimeError, match="^Mooncake store setup failed: -1$"):
            self._make_store()

        assert sum(sleeps) == object_store._SETUP_RETRY_SECONDS
        assert len(stores) == len(sleeps) + 1
        object_store.MooncakeBundleTransfer.assert_not_called()

    def test_bind_conflict_while_waiting_for_the_master_retries_on_a_fresh_store(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stores = [
            Mock(setup=Mock(return_value=-1)),
            Mock(setup=Mock(side_effect=RuntimeError("bind: Address already in use"))),
            Mock(setup=Mock(return_value=0)),
        ]
        monkeypatch.setattr(object_store, "MooncakeDistributedStore", Mock(side_effect=stores))
        monkeypatch.setattr(time, "sleep", lambda _: None)

        self._make_store()

        assert [store.setup.call_count for store in stores] == [1, 1, 1]
        assert object_store.MooncakeBundleTransfer.call_args.args == (stores[-1],)

    def test_setup_fails_fast_on_non_bind_errors(self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """An invalid configuration still fails immediately."""
        error = ValueError("unknown protocol")
        create_store = Mock(return_value=Mock(setup=Mock(side_effect=error)))
        monkeypatch.setattr(object_store, "MooncakeDistributedStore", create_store)

        with pytest.raises(ValueError) as caught:
            self._make_store()

        assert caught.value is error
        assert create_store.call_count == 1


class TestMooncakeReplicaFailover:
    @pytest.mark.parametrize(
        "error",
        [
            json.JSONDecodeError("Expecting value", "", 0),
            RuntimeError("get_into_ranges failed for key: expected 8, got -800"),
            RuntimeError("batch_get_into failed for key: expected 8, got -800"),
            RuntimeError("get_into_ranges failed for key: expected 8, got -703"),
            RuntimeError("batch_get_into failed for key: expected 8, got -703"),
        ],
    )
    def test_a_failed_replica_read_recovers_without_losing_the_value(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        """Transient replica transfer failures preserve a subsequent successful read."""
        monkeypatch.setattr(time, "sleep", lambda seconds: None)
        mooncake_reader.get.side_effect = [error, {"value": 42}]
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={"local_hostname": "127.0.0.1"}, mooncake_replica_num=2),
            contribute_segment=False,
        )
        with store.get(object_store._MooncakeStoreObjectRef(payload="ref")) as value:
            assert value == {"value": 42}

    def test_a_replica_read_that_waits_out_the_transfer_timeout_is_retried(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A read of a replica on a just-died segment fails only after the 60 s transfer timeout."""
        _track_sleeps(monkeypatch)

        def read(*args: Any, **kwargs: Any) -> dict[str, int]:
            if mooncake_reader.get.call_count == 1:
                time.sleep(60.0)
                raise RuntimeError(
                    "batch_get_into failed for miles-object-store/default/x/meta: expected 2817, got -800"
                )
            return {"value": 42}

        mooncake_reader.get.side_effect = read
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={"local_hostname": "127.0.0.1"}, mooncake_replica_num=2),
            contribute_segment=False,
        )
        with store.get(object_store._MooncakeStoreObjectRef(payload="ref")) as value:
            assert value == {"value": 42}

    def test_a_permanent_replica_failure_is_raised_after_the_deadline(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unavailable replicated object cannot retry forever."""
        sleeps = _track_sleeps(monkeypatch)
        error = json.JSONDecodeError("Expecting value", "", 0)
        mooncake_reader.get.side_effect = error
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={"local_hostname": "127.0.0.1"}, mooncake_replica_num=2),
            contribute_segment=False,
        )
        with pytest.raises(json.JSONDecodeError) as caught:
            store.get(object_store._MooncakeStoreObjectRef(payload="ref"))
        assert caught.value is error
        assert sum(sleeps) == object_store._TRANSFER_RETRY_SECONDS
        assert mooncake_reader.get.call_count == len(sleeps) + 1

    @pytest.mark.parametrize(
        "error",
        [json.JSONDecodeError("Expecting value", "broken", 0), RuntimeError("unsupported structured field encoding")],
    )
    def test_invalid_objects_fail_without_retrying(self, mooncake_reader: Any, error: Exception) -> None:
        """Malformed objects and programming errors are not replica failovers."""
        mooncake_reader.get.side_effect = error
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={"local_hostname": "127.0.0.1"}, mooncake_replica_num=2),
            contribute_segment=False,
        )
        with pytest.raises(type(error)) as caught:
            store.get(object_store._MooncakeStoreObjectRef(payload="ref"))
        assert caught.value is error
        assert mooncake_reader.get.call_count == 1

    @pytest.mark.parametrize("operation", ["put", "batch_put_from"])
    def test_a_failed_replica_write_retries_the_same_value(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch, operation: str
    ) -> None:
        """A departing replica does not lose the already generated rollout batch."""
        monkeypatch.setattr(time, "sleep", lambda seconds: None)
        monkeypatch.setattr(object_store, "export_ref", lambda ref: ref, raising=False)
        monkeypatch.setattr(object_store, "ReplicateConfig", Namespace)
        mooncake_reader.put.side_effect = [RuntimeError(f"{operation} failed for key: -800"), "published"]
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={}, mooncake_replica_num=2), contribute_segment=False
        )
        value = {"tokens": [1, 2, 3]}

        assert store.put(value=value).payload == "published"
        assert len(mooncake_reader.put.call_args_list) == 2
        assert all(call.args[0] is value for call in mooncake_reader.put.call_args_list)
        assert all(call.kwargs["config"].replica_num == 2 for call in mooncake_reader.put.call_args_list)

    def test_a_permanent_write_failure_stops_at_the_deadline(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A permanently unavailable write target fails within the retry budget."""
        monkeypatch.setattr(object_store, "ReplicateConfig", Namespace)
        sleeps = _track_sleeps(monkeypatch)
        error = RuntimeError("put failed for key: -800")
        mooncake_reader.put.side_effect = error
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={}, mooncake_replica_num=2), contribute_segment=False
        )

        with pytest.raises(RuntimeError) as caught:
            store.put(value={"tokens": [1]})
        assert caught.value is error
        assert sum(sleeps) == object_store._TRANSFER_RETRY_SECONDS
        assert mooncake_reader.put.call_count == len(sleeps) + 1

    def test_a_single_replica_write_retries_after_its_target_dies(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A put to the segment of a client that just died fails, and the next one is placed elsewhere."""
        monkeypatch.setattr(time, "sleep", lambda seconds: None)
        monkeypatch.setattr(object_store, "export_ref", lambda ref: ref, raising=False)
        mooncake_reader.put.side_effect = [RuntimeError("put failed for key: -800"), "published"]
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={}, mooncake_replica_num=1), contribute_segment=False
        )

        assert store.put(value={"tokens": [1]}).payload == "published"
        assert mooncake_reader.put.call_count == 2

    @pytest.mark.parametrize(
        ("replicas", "message"),
        [
            (2, "put failed for key: -100"),
            (2, "unsupported structured field encoding"),
        ],
    )
    def test_non_failover_write_errors_are_not_retried(
        self, mooncake_reader: Any, monkeypatch: pytest.MonkeyPatch, replicas: int, message: str
    ) -> None:
        """Errors other than a failed transfer retain their failure semantics."""
        monkeypatch.setattr(object_store, "ReplicateConfig", Namespace)
        error = RuntimeError(message)
        mooncake_reader.put.side_effect = error
        store = object_store.MooncakeObjectStore(
            Namespace(mooncake_store_init_kwargs={}, mooncake_replica_num=replicas), contribute_segment=False
        )

        with pytest.raises(RuntimeError) as caught:
            store.put(value={"tokens": [1]})
        assert caught.value is error
        assert mooncake_reader.put.call_count == 1


_HANDSHAKE_DEFAULTS = {"MC_HANDSHAKE_LISTEN_BACKLOG": "4096", "MC_HANDSHAKE_CONNECT_TIMEOUT": "30"}
_STORE_ARGS = Namespace(
    object_store_backend="mooncake", mooncake_store_init_kwargs=None, mooncake_replica_num=1, run_uuid="0a"
)


class TestMooncakeHandshakeDefaults:
    @pytest.fixture(autouse=True)
    def _unset_handshake_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _HANDSHAKE_DEFAULTS:
            monkeypatch.setenv(name, "")  # makes the teardown remove what the code under test sets
            monkeypatch.delenv(name)

    @pytest.fixture
    def env_at_import(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str | None]]:
        """The handshake variables at every import from a fake Mooncake that nothing has imported yet."""
        seen: list[dict[str, str | None]] = []
        client = Mock(setup=Mock(return_value=0), remove_by_regex=Mock(return_value=0))

        def import_name(name: str) -> Mock:
            if name.startswith("__"):
                raise AttributeError(name)
            seen.append({variable: os.environ.get(variable) for variable in _HANDSHAKE_DEFAULTS})
            return Mock(return_value=client)

        for name in ("mooncake", "mooncake.store", "mooncake.structured_object_store", "mooncake.engine"):
            module = ModuleType(name)
            module.__getattr__ = import_name
            monkeypatch.setitem(sys.modules, name, module)
        for name in (
            "_MOONCAKE_AVAILABLE",
            "MooncakeDistributedStore",
            "ReplicateConfig",
            "FieldSchema",
            "MooncakeBundleTransfer",
            "export_ref",
            "import_ref",
        ):
            monkeypatch.setattr(object_store, name, None)

        def create_backend(name: str, config: str) -> Any:
            from mooncake.store import MooncakeDistributedStore

            return MooncakeDistributedStore()

        plugins = ModuleType("radix_transfer_plugins")
        plugins.OutputStore, plugins.create_backend = Mock(), create_backend
        monkeypatch.setitem(sys.modules, "radix_transfer_plugins", plugins)
        return seen

    @pytest.mark.parametrize(
        "start_client",
        [
            pytest.param(
                lambda: object_store._create_instance(_STORE_ARGS, contribute_segment=False), id="object-store"
            ),
            pytest.param(
                lambda: output_store_config.connect_output_store({"local_hostname": None, "device_name": None}),
                id="output-store",
            ),
            pytest.param(lambda: output_store_config.sweep_output_store(_STORE_ARGS), id="output-store-sweep"),
            pytest.param(lambda: mooncake_transport._create_transfer_engine(), id="p2p-weight-transfer"),
        ],
    )
    def test_every_client_miles_starts_sets_the_defaults_before_importing_mooncake(
        self,
        monkeypatch: pytest.MonkeyPatch,
        env_at_import: list[dict[str, str | None]],
        start_client: Callable[[], Any],
    ) -> None:
        monkeypatch.setenv("MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1")
        monkeypatch.setattr("ray._private.services.get_node_ip_address", lambda: "127.0.0.1")

        start_client()

        assert env_at_import
        assert all(env == _HANDSHAKE_DEFAULTS for env in env_at_import)

    def test_importing_the_object_store_does_not_import_mooncake(self) -> None:
        run_with_blocked_imports(
            blocked_prefixes=("mooncake",),
            script="""
from miles.utils import object_store
assert object_store._MOONCAKE_AVAILABLE is None
""",
        )

    def test_a_ray_object_store_neither_imports_mooncake_nor_sets_the_defaults(
        self, env_at_import: list[dict[str, str | None]]
    ) -> None:
        args = Namespace(object_store_backend="ray", worker_comm_backend="ray")
        object_store._create_instance(args, contribute_segment=False)

        assert env_at_import == []
        assert not _HANDSHAKE_DEFAULTS.keys() & os.environ.keys()

    def test_a_value_the_user_set_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MC_HANDSHAKE_LISTEN_BACKLOG", "8192")
        expected = {"MC_HANDSHAKE_LISTEN_BACKLOG": "8192", "MC_HANDSHAKE_CONNECT_TIMEOUT": "30"}

        assert compute_mooncake_handshake_env_vars() == expected
        apply_mooncake_handshake_defaults()
        assert {name: os.environ[name] for name in expected} == expected
