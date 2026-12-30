from __future__ import annotations

import asyncio
import threading
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from tests.fast.utils.workers.rpc.server.fake_workers import OutcomeRecorder

from miles.ray.rollout.rollout_executor import RolloutExecutor, compute_rollout_checkpoint_dir
from miles.ray.train.group import TrainerController
from miles.utils.data import RolloutDataPack
from miles.utils.object_store import _MooncakeStoreObjectRef
from miles.utils.workers.rpc.common.metadata import collect_rpc_method_specs
from miles.utils.workers.rpc.server.executor import RpcCallExecutor


def _round_trip(pack: RolloutDataPack) -> RolloutDataPack:
    serializer = collect_rpc_method_specs(RolloutExecutor)["get"].serializer
    return serializer.decode_result(serializer.encode_result(pack))


class TestWhatARolloutHandsToTheDriver:
    def test_the_data_reference_arrives_as_a_store_reference(self):
        """A pack typed as a plain mapping degrades the reference to a dict, and nothing can free it again."""
        pack = RolloutDataPack(sample_indices=[1, 2], data_ref=_MooncakeStoreObjectRef(payload={"key": "store/7"}))

        restored = _round_trip(pack)

        assert isinstance(restored.data_ref, _MooncakeStoreObjectRef)
        assert restored == pack

    def test_a_sharded_rollout_arrives_as_a_list_of_store_references(self):
        """With --delay-split-train-data-by-dp off the driver receives one reference per dp rank."""
        refs = [_MooncakeStoreObjectRef(payload={"key": f"store/{index}"}) for index in range(3)]
        pack = RolloutDataPack(sample_indices=[0], data_ref=refs)

        restored = _round_trip(pack)

        assert restored.data_ref == refs
        assert all(isinstance(ref, _MooncakeStoreObjectRef) for ref in restored.data_ref)

    def test_an_unknown_key_is_refused_rather_than_carried(self):
        """The pack is a contract between two processes; a key only one side knows is a silent mismatch."""
        with pytest.raises(ValidationError):
            RolloutDataPack(sample_indices=[0], data_reference=None)

    def test_try_get_round_trips_none_and_store_pack(self):
        """try_get crosses the same RPC boundary as get and must preserve both None and store references."""
        serializer = collect_rpc_method_specs(RolloutExecutor)["try_get"].serializer
        query = serializer.decode_query(serializer.encode_query({"rollout_id": 3, "weight_version": 4}))
        assert query == {"rollout_id": 3, "trainer_model_id": None, "weight_version": 4}
        assert serializer.decode_result(serializer.encode_result(None)) is None

        pack = RolloutDataPack(sample_indices=[2], data_ref=_MooncakeStoreObjectRef(payload={"key": "store/9"}))
        restored = serializer.decode_result(serializer.encode_result(pack))
        assert isinstance(restored.data_ref, _MooncakeStoreObjectRef)
        assert restored == pack


class TestRolloutExecutorLifecycleRpc:
    async def test_load_restores_on_the_isolated_worker_event_loop(self, tmp_path: Path) -> None:
        """The native RPC executor awaits checkpoint state restoration."""
        worker = RolloutExecutor.__new__(RolloutExecutor)
        loaded = threading.Event()

        rpc_loop = asyncio.get_running_loop()

        def load_state(_directory) -> None:
            assert asyncio.get_running_loop() is not rpc_loop
            loaded.set()

        worker.args = Namespace(save_debug_event_data=None, rollout_data_reset_on_load=False)
        worker.use_legacy_rollout_v1 = True
        compute_rollout_checkpoint_dir(tmp_path, rollout_id=7).mkdir(parents=True)
        worker._output_snapshotter = SimpleNamespace(
            load=lambda _directory: None, discard_completed=lambda **_kwargs: None
        )
        worker.data_source = SimpleNamespace(load=load_state)
        specs = collect_rpc_method_specs(RolloutExecutor)
        assert specs["load"].is_async and specs["save"].is_async
        executor = RpcCallExecutor(worker=worker, specs=specs)
        recorder = OutcomeRecorder()

        executor.start(
            spec=specs["load"],
            kwargs={"rollout_id": 7, "load": str(tmp_path)},
            call_id="load",
            finish=recorder.finish,
        )
        try:
            await asyncio.gather(*executor._background_tasks)
        finally:
            await executor.close()

        assert loaded.is_set()
        assert [outcome.status for outcome in recorder.outcomes] == ["success"]


class TestThePackTheTrainerControllerIsGiven:
    def test_the_controller_receives_the_same_pack_the_executor_returned(self):
        """The controller forwards data_ref to its cells, so it must arrive as a reference here too."""
        spec = collect_rpc_method_specs(TrainerController)["train"]
        pack = RolloutDataPack(sample_indices=[4], data_ref=_MooncakeStoreObjectRef(payload={"key": "store/4"}))

        decoded = spec.serializer.decode_query(
            spec.serializer.encode_query(dict(rollout_id=1, rollout_data_pack=pack))
        )

        assert decoded["rollout_data_pack"] == pack
        assert isinstance(decoded["rollout_data_pack"].data_ref, _MooncakeStoreObjectRef)


class TestInferenceRuntimeRefresh:
    async def test_each_refresh_replaces_counts_from_the_current_controller_snapshot(self) -> None:
        """Scaling changes reach existing rollout configuration without replacing its mutable state object."""
        from miles.utils.args.component_rollout import InferenceRuntimeImmutState, InferenceRuntimeMutState

        snapshots = iter(
            [
                InferenceRuntimeImmutState(engine_count=2, gpu_count=4, eval_engine_count=1),
                InferenceRuntimeImmutState(engine_count=1, gpu_count=2, eval_engine_count=0),
            ]
        )

        class Controller:
            async def get_inference_runtime_immut_state(self) -> InferenceRuntimeImmutState:
                return next(snapshots)

        state = InferenceRuntimeMutState()
        worker = RolloutExecutor.__new__(RolloutExecutor)
        worker.args = SimpleNamespace(starts_inference_engines=True, inference_runtime_mut_state=state)
        worker._inference_controller_provider = SimpleNamespace(get_handle=lambda name: Controller())

        await worker._refresh_inference_runtime_mut_state()
        assert state.model_dump() == {"engine_count": 2, "gpu_count": 4, "eval_engine_count": 1}
        await worker._refresh_inference_runtime_mut_state()
        assert worker.args.inference_runtime_mut_state is state
        assert state.model_dump() == {"engine_count": 1, "gpu_count": 2, "eval_engine_count": 0}
