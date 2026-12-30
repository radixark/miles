from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import torch

from miles.backends.training_utils.weight_update.protocol import (
    get_weight_transfer_protocol,
    get_weight_transfer_protocol_class,
)
from miles.backends.training_utils.weight_update.protocol_registry import get_weight_transfer_protocol_path
from miles.backends.training_utils.weight_update.protocols.modelexpress import UpdateWeightFromModelExpress


@pytest.fixture
def pull(p2p_protocol):
    # Load the protocol after the shared fixture supplies the optional SGLang APIs.
    from miles.backends.training_utils.weight_update.protocols import modelexpress_pull

    return modelexpress_pull


@pytest.fixture
def protocol(monkeypatch, pull, p2p_protocol, request):
    from miles.backends.training_utils.weight_update.protocols.utils import transfer_buffers

    monkeypatch.setattr(
        transfer_buffers, "_allocate_transfer_buffer", lambda n, device: torch.empty(n, dtype=torch.uint8)
    )
    monkeypatch.setattr(p2p_protocol, "get_gloo_group", lambda: None)
    monkeypatch.setattr(pull.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(pull, "get_gloo_group", lambda: None)
    monkeypatch.setattr(pull.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(pull.dist, "all_gather_object", lambda out, item, group: out.__setitem__(0, item))
    args = SimpleNamespace(
        run_uuid="test",
        ft_components=[],
        update_weight_engine_request_timeout=90,
        check_weight_transfer_checksum=True,
        update_weight_transfer_mode="modelexpress",
        modelexpress_config={"type": "nixl"},
        custom_weight_transfer_protocol_path=None,
        colocate=False,
    )
    if hasattr(request, "param"):  # config-access-exempt: pytest only sets param for indirect cases
        args.modelexpress_config["seed_indices"] = request.param
    args.sglang = Mock()
    args.sglang.common_value.return_value = 1
    monkeypatch.setattr(pull.atexit, "register", Mock())
    protocol = get_weight_transfer_protocol(args)
    assert isinstance(protocol, pull.UpdateWeightFromModelExpressNixl)
    protocol._version = SimpleNamespace(version_id="version-id")
    protocol._trainer = Mock()
    protocol._transfer_buffers = protocol._create_transfer_buffers(1)
    protocol._transfer_buffers.readers = frozenset({(None, 3, "target")})
    protocol.on_bucket = Mock()
    protocol.on_finish = Mock()
    protocol._transfer_buffers.subscribe(on_bucket=protocol.on_bucket, on_finish=protocol.on_finish)
    protocol._control = Mock()
    protocol._refit = Mock()
    yield protocol
    protocol._executor.shutdown()


def test_modelexpress_selects_backend_without_p2p_setup(monkeypatch):
    monkeypatch.setitem(UpdateWeightFromModelExpress._backends, "test", "example.TestProtocol")
    args = SimpleNamespace(
        update_weight_transfer_mode="modelexpress",
        modelexpress_config={"type": "test"},
        custom_weight_transfer_protocol_path=None,
        colocate=False,
    )
    assert get_weight_transfer_protocol_path(args) == "example.TestProtocol"


def test_modelexpress_capabilities_before_connect(pull):
    args = SimpleNamespace(
        update_weight_transfer_mode="modelexpress",
        modelexpress_config={"type": "nixl"},
        custom_weight_transfer_protocol_path=None,
        colocate=False,
    )
    cls = get_weight_transfer_protocol_class(args)
    assert cls is pull.UpdateWeightFromModelExpressNixl
    assert not cls.supports_partial_target
    assert not cls.supports_sender_failover
    assert cls.required_placement.gather_pp
    assert cls.required_placement.gather_ep
    assert not cls.required_placement.spread_across_replicas


def test_connect_uses_rank_layouts_without_transport_discovery(
    protocol, p2p_sender, make_rollout_api, pull, make_bucket
):
    protocol.args.hf_checkpoint = "/model"
    api = make_rollout_api("cell-a", gpu_count=2, moe_runner_backend="triton")
    p2p_sender.connect(protocol, [api])
    assert protocol._readers == {(None, 0, "target"), (None, 1, "target")}
    assert [replica.tp_rank for replica in p2p_sender.replicas_created] == [0, 1]
    assert api.calls.count("get_parallelism_info target") == 2
    assert not any(name.startswith("get_remote_instance_transfer_engine_info") for name in api.calls)
    assert protocol._transport is None

    protocol.args.update_weight_buffer_size = 1
    pull.UpdateWeightP2P.begin_sync(protocol, 1, lambda materialize: [make_bucket("hf.w", "hf.q", "hf.k")])
    protocol._transfer_buffers.subscribe(on_bucket=protocol.on_bucket, on_finish=protocol.on_finish)
    protocol.on_bucket.side_effect = lambda reader_id, pack, checksum: pack(
        protocol._transfer_buffers.buffers[next(iter(reader_id))[1]]
    )
    protocol.send_bucket(make_bucket("hf.w"))
    protocol.after_base_weights()
    assert [c.args[0] for c in protocol.on_bucket.call_args_list] == [{(None, 0, "target")}, {(None, 1, "target")}]
    for rank, slot in enumerate(protocol._transfer_buffers.buffers):
        # The fake rank loader adds 100 per TP rank.
        assert slot[:16].view(torch.float32).tolist() == [v + 100 * rank for v in (1, 2, 3, 4)]


@pytest.mark.parametrize("is_sender", [True, False])
def test_setup_failure_stops_all_ranks_before_mesh(protocol, pull, monkeypatch, is_sender):
    from miles.utils import distributed_utils

    protocol._version = None
    protocol.is_sender = is_sender
    protocol._transfer_buffers = None
    protocol._compute_transfer_buffer_nbytes = Mock(return_value=8)
    protocol._create_transfer_buffers = Mock(side_effect=MemoryError("allocation failed"))
    protocol._ensure_mesh = Mock(side_effect=AssertionError("entered mesh setup"))
    monkeypatch.setattr(distributed_utils, "get_gloo_group", lambda: None)
    monkeypatch.setattr(pull.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(pull.dist, "get_world_size", lambda group=None: 2)

    def gather(errors, local, group):
        assert protocol._hf_tensor_specs == {}
        assert local == ("MemoryError: allocation failed" if is_sender else None)
        errors[:] = ["MemoryError: allocation failed", None]

    monkeypatch.setattr(pull.dist, "all_gather_object", gather)
    with pytest.raises(distributed_utils.RanksFailedError, match="rank 0: MemoryError: allocation failed"):
        protocol.begin_sync(1, lambda materialize: [])
    protocol._ensure_mesh.assert_not_called()


def test_discovery_failure_is_shared_before_mesh_binding(protocol, pull, monkeypatch):
    monkeypatch.setattr(pull.UpdateWeightP2P, "connect", Mock(side_effect=ValueError("bad layout")))
    with pytest.raises(RuntimeError, match="trainer rank 0: bad layout"):
        protocol.connect([], [])


def test_matching_engines_share_one_packed_replica(protocol, p2p_sender, make_rollout_api):
    protocol.args.hf_checkpoint = "/model"
    apis = [
        make_rollout_api(
            name, gpu_count=1, moe_runner_backend="triton", speculative_args={"dist_init_addr": f"{name}:1234"}
        )
        for name in ("a", "b")
    ]
    p2p_sender.connect(protocol, apis)
    (target,) = protocol._runner_senders[0].replica_targets
    assert target.readers == {("a:1234", 0, "target"), ("b:1234", 0, "target")}


def test_mesh_binds_original_buffers_once_across_versions(protocol, pull, monkeypatch):
    mx = pytest.importorskip("modelexpress_rl")

    monkeypatch.setattr(mx.ModelExpressControlClient, "connect", Mock(return_value=protocol._control))
    monkeypatch.setattr(mx.ModelExpressTrainerClient, "initialize", Mock(return_value=protocol._trainer))
    control = protocol._control
    protocol._control = protocol._trainer = None
    monkeypatch.setattr(pull, "current_platform", Mock())
    pull.current_platform.current_device.return_value = torch.device("cpu", 0)
    monkeypatch.setattr(pull.UpdateWeightP2P, "begin_sync", Mock(return_value=True))
    monkeypatch.setattr(protocol, "_pull_into_rollout", Mock())
    protocol.is_sender = True
    protocol._readers = frozenset({(None, 3, "target")})
    protocol._transfer_buffers = protocol._create_transfer_buffers(9)
    protocol._version = None
    control.create_trainer_mesh.side_effect = lambda **kw: SimpleNamespace(
        mesh_id=kw["idempotency_key"], generation=1, workers=kw["workers"]
    )
    protocol.cell_updaters_of_cell_id = {"cell": Mock(is_errored=False)}
    monkeypatch.setattr(pull, "maybe_resume_engines", Mock())
    for version in (1, 2):
        ref = mx.WeightVersionRef(str(version))
        control.create_full_tensor_version.return_value.ref = ref
        protocol.begin_sync(version, iter_buckets=Mock())
        protocol._trainer.publish_version.assert_called_with(version=ref)
        protocol.finalize(version)
        protocol._trainer.release_version.assert_called_with(version=ref)
    (config,) = mx.ModelExpressTrainerClient.initialize.call_args.args
    assert config.buffered_slots
    assert config.model_name == "test"
    assert config.rpc_timeout_seconds == 90
    protocol._trainer.bind_tensors.assert_called_once_with(protocol._transfer_buffers)
    assert protocol._transfer_buffers.readers == {(None, 3, "target")}
    assert protocol._mesh.mesh_id == "test-mesh-0"
    assert config.worker_id == "test-publisher-0"
    protocol._transfer_buffers = protocol._create_transfer_buffers(18)
    with monkeypatch.context() as patch:
        patch.setattr(protocol, "_configure_mesh", Mock(side_effect=RuntimeError("mesh unavailable")))
        with pytest.raises(RuntimeError, match="mesh unavailable"):
            protocol.begin_sync(73, iter_buckets=Mock())
    protocol.begin_sync(73, iter_buckets=Mock())
    protocol._control.delete_trainer_mesh.assert_called_once_with("test-mesh-0")
    assert protocol._mesh.mesh_id == "test-mesh-1"
    assert protocol._control.create_full_tensor_version.call_args.kwargs["trainer_mesh_id"] == "test-mesh-1"
    assert protocol._trainer.bind_tensors.call_count == 3
    mx.ModelExpressTrainerClient.initialize.assert_called_once()
    protocol._trainer.close.assert_not_called()
    protocol.finalize(73)
    protocol._shutdown()
    protocol._control.delete_trainer_mesh.assert_called_with("test-mesh-1")
    protocol._trainer.close.assert_called_once()
    protocol._control.close.assert_called_once()


def test_only_driver_configures_mesh_and_shares_version(protocol, pull, monkeypatch):
    protocol.global_rank = 1
    monkeypatch.setattr(pull.dist, "get_world_size", lambda group: 2)
    version = protocol._version

    def gather(out, item, group):
        assert item == (None, None)
        out[:] = [(version, None), item]

    monkeypatch.setattr(pull.dist, "all_gather_object", gather)
    assert protocol._on_driver(protocol._create_version, 1) is version
    protocol._on_driver(protocol._configure_mesh, [])
    assert protocol._mesh is None
    assert not protocol._control.mock_calls


def test_reader_change_rebinds_existing_slots(protocol):
    protocol.is_sender = True
    protocol._readers = protocol._transfer_buffers.readers
    protocol._control.create_trainer_mesh.return_value = SimpleNamespace(mesh_id="old", workers={})
    protocol._trainer.bind_tensors.return_value = SimpleNamespace(logical_shard_id="a")
    protocol._ensure_mesh()
    slots = protocol._transfer_buffers.buffers
    protocol._readers = frozenset({("other:1234", 0, "target")})
    protocol._ensure_mesh()
    assert protocol._trainer.bind_tensors.call_count == 2
    assert protocol._transfer_buffers.buffers is slots
    assert protocol._transfer_buffers.readers == protocol._readers


def test_growing_slots_drops_only_the_source_references(protocol):
    original = protocol._create_transfer_buffers(16)
    registered = original.buffers
    original.release()
    replacement = protocol._create_transfer_buffers(32)
    assert len(registered) == len(replacement.buffers) == 2
    assert all(slot.nbytes == 16 for slot in registered)
    assert all(slot.nbytes == 32 for slot in replacement.buffers)
    assert not original.buffers


def test_mesh_update_preserves_coverage_and_checks_server_generation(protocol):
    old = SimpleNamespace(logical_shard_id="shard", metadata_endpoint="old")
    protocol._mesh = SimpleNamespace(mesh_id="mesh", generation=7, workers={"worker": old})
    replacement = SimpleNamespace(logical_shard_id="shard", metadata_endpoint="new")
    workers = {"replacement": replacement}
    protocol._configure_mesh([None, *workers.items()])
    assert protocol._mesh is protocol._control.update_trainer_mesh.return_value
    protocol._control.update_trainer_mesh.assert_called_once_with(
        mesh_id="mesh", expected_generation=7, workers=workers
    )
    protocol._control.create_trainer_mesh.assert_not_called()
    protocol._control.delete_trainer_mesh.assert_not_called()


def test_mesh_replacement_preserves_previous_mesh_on_create_failure(protocol):
    protocol._mesh = SimpleNamespace(mesh_id="old", workers={"worker": SimpleNamespace(logical_shard_id="a")})
    protocol._control.create_trainer_mesh.side_effect = RuntimeError("failed")
    with pytest.raises(RuntimeError, match="failed"):
        protocol._configure_mesh([("worker", SimpleNamespace(logical_shard_id="b"))])
    protocol._control.delete_trainer_mesh.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_bucket_exposes_typed_views_of_the_client_buffer(protocol, dtype):
    buffer = torch.empty(4 * dtype.itemsize, dtype=torch.uint8)
    layout = SimpleNamespace(dtype=dtype, shape=(2, 2), stride=(1, 2))
    replica = Mock(transfer_buffer_param_layouts={"weight": layout})
    target = SimpleNamespace(model_replica=replica, readers=frozenset({(None, 3, "target")}))
    replica.load_into.return_value = {"weight": buffer}
    protocol._send_group(target, ["weight"], [])
    readers, pack = protocol.on_bucket.call_args.args
    assert readers == {(None, 3, "target")}
    assert protocol.on_bucket.call_args.kwargs["checksum"]
    tensor = pack(buffer)["weight"]
    assert tensor.stride() == (1, 2)
    replica.load_into.assert_called_once_with(buffer, ["weight"], [])
    assert tensor.shape == (2, 2)
    assert tensor.dtype == dtype
    assert tensor.data_ptr() == buffer.data_ptr()
    protocol.after_base_weights()
    protocol.on_finish.assert_called_once_with()


def test_sender_error_is_deferred_until_all_ranks_finish_iteration(protocol, monkeypatch, pull):
    send = Mock(side_effect=ValueError("packing failed"))
    monkeypatch.setattr(pull.UpdateWeightP2P, "send_bucket", send)
    protocol.send_bucket([])
    protocol.send_bucket([])
    send.assert_called_once()
    with pytest.raises(RuntimeError, match="trainer rank 0: packing failed"):
        protocol.after_base_weights()
    protocol.on_finish.assert_called_once_with()


def test_frozen_draft_is_skipped_and_trained_draft_rejected(protocol, p2p_sender, make_rollout_api):
    protocol.args.hf_checkpoint = "/model"
    api = make_rollout_api(
        "cell-a",
        gpu_count=1,
        speculative_args={"speculative_algorithm": "EAGLE", "speculative_draft_model_path": "/model"},
    )
    p2p_sender.connect(protocol, [api], selector="target")
    assert protocol._readers == {(None, 0, "target")}
    with pytest.raises(ValueError, match="trained MTP"):
        p2p_sender.connect(protocol, [api], selector="all")


def test_all_engines_start_before_waiting_for_shared_slots(protocol, pull, monkeypatch):
    cells = [Mock(), Mock()]
    protocol.cell_updaters_of_cell_id = dict(enumerate(cells))
    monkeypatch.setattr(pull, "maybe_pause_engines", Mock())

    def first_result():
        cells[1].submit_client_call.assert_called_once_with(
            "update_weights_from_modelexpress", weight_version="version-id"
        )
        return {"success": True}

    cells[0].submit_client_call.return_value.result.side_effect = first_result
    cells[1].submit_client_call.return_value.result.return_value = {"success": False, "error": "bad weights"}
    with pytest.raises(RuntimeError, match="bad weights"):
        protocol._pull_into_rollout()
    pull.maybe_pause_engines.assert_called_once_with(protocol.args, cells)


@pytest.mark.parametrize("failed", [False, True])
def test_version_update_precedes_release_and_resume(protocol, monkeypatch, failed, pull):
    from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater

    events = Mock()
    events.update_weight_version = AsyncMock(side_effect=RuntimeError("offline") if failed else None)
    cell = _RolloutCellUpdater(protocol.args, "cell", events)
    protocol.cell_updaters_of_cell_id = {"cell": cell}
    monkeypatch.setattr(pull, "maybe_resume_engines", events.resume)
    ref = protocol._version
    protocol._trainer.release_version = events.release
    protocol._control.delete_weight_version = events.delete
    if failed:
        with pytest.raises(RuntimeError, match="offline"):
            protocol.finalize(7)
        assert events.mock_calls == [call.update_weight_version(weight_version="7")]
        assert protocol._version is ref
        return
    protocol.finalize(7)
    assert events.mock_calls == [
        call.update_weight_version(weight_version="7"),
        call.release(version=ref),
        call.delete("version-id"),
        call.resume(protocol.args, [cell]),
    ]
    assert protocol._version is None


def test_rollout_failure_waits_for_every_submitted_pull(protocol, pull, monkeypatch):
    cells = [Mock(), Mock()]
    protocol.cell_updaters_of_cell_id = dict(enumerate(cells))
    monkeypatch.setattr(pull, "maybe_pause_engines", Mock())
    cells[0].submit_client_call.return_value.result.side_effect = RuntimeError("failed pull")
    with pytest.raises(RuntimeError, match="failed pull"):
        protocol._pull_into_rollout()
    cells[1].submit_client_call.return_value.result.assert_called_once()


@pytest.mark.parametrize("indices", [(), (-1,), (2,), (0, 1)])
def test_peer_fanout_requires_seeds_and_followers(protocol, indices):
    protocol._seed_indices = frozenset(indices)
    with pytest.raises(ValueError, match="seed indices"):
        protocol.connect([Mock(), Mock()], [1, 1])


@pytest.mark.parametrize("indices", [None, [], [-1], [0, 0], [True], "0", [0.5]])
def test_invalid_seed_indices_fail_at_launch(pull, indices):
    with pytest.raises(ValueError, match="seed_indices"):
        pull.UpdateWeightFromModelExpressNixl.validate_args(
            SimpleNamespace(modelexpress_config={"seed_indices": indices})
        )


@pytest.mark.parametrize("protocol", [[1]], indirect=True)
def test_peer_readers_only_include_seed_ranks(protocol, p2p_sender, make_rollout_api):
    protocol.args.hf_checkpoint = "/model"
    apis = [
        make_rollout_api(
            name, gpu_count=2, moe_runner_backend="triton", speculative_args={"dist_init_addr": f"{name}:1234"}
        )
        for name in ("follower", "seed")
    ]
    p2p_sender.connect(protocol, apis)
    assert protocol._readers == {("seed:1234", 0, "target"), ("seed:1234", 1, "target")}


@pytest.mark.parametrize("failure", [None, "pull", "stale", "record"])
@pytest.mark.parametrize("protocol", [[0, 2]], indirect=True)
def test_peer_fanout_waits_for_release_and_checks_versions(protocol, pull, monkeypatch, failure):
    cells = [Mock(cell_id=str(i), is_errored=False) for i in range(3)]
    protocol.cell_updaters_of_cell_id = {cell.cell_id: cell for cell in cells}
    events = Mock()
    monkeypatch.setattr(pull, "maybe_pause_engines", events.pause)
    monkeypatch.setattr(pull, "maybe_resume_engines", events.resume)
    monkeypatch.setattr(pull, "set_weight_version", events.record)
    protocol._trainer.release_version = events.release
    protocol._control.delete_weight_version = events.delete
    ref = protocol._version

    def submit(index, method, **kwargs):
        future = Mock()
        if method == "get_weight_version":
            events.read(index)
            future.result.return_value = "old" if failure == "stale" and index == 1 else ref.version_id
        else:
            assert method == "update_weights_from_modelexpress"
            events.pull(index, kwargs["weight_version"])
            future.result.return_value = {"success": failure != "pull" or index != 1, "error": "peer failed"}
        return future

    for i, cell in enumerate(cells):
        cell.submit_client_call.side_effect = lambda method, i=i, **kw: submit(i, method, **kw)
    protocol._pull_into_rollout()
    if failure:
        if failure == "record":
            cells[1].is_errored = True
        message = {"pull": "peer failed", "stale": "got old", "record": "Failed to record"}[failure]
        with pytest.raises(RuntimeError, match=message):
            protocol.finalize(7)
        assert protocol._version is ref
        if failure != "record":
            events.record.assert_not_called()
        events.delete.assert_not_called()
        events.resume.assert_not_called()
        return

    protocol.finalize(7)
    assert events.mock_calls == [
        call.pause(protocol.args, cells),
        call.pull(0, ref.version_id),
        call.pull(2, ref.version_id),
        call.release(version=ref),
        call.pull(1, ref.version_id),
        call.read(0),
        call.read(1),
        call.read(2),
        call.record(cells, 7),
        call.delete(ref.version_id),
        call.resume(protocol.args, cells),
    ]
