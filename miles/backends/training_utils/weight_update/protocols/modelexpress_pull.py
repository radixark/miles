"""Publish trainer-packed buffers for a ModelExpress versioned NIXL pull."""

from __future__ import annotations

import atexit
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, TypeVar

import torch.distributed as dist

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocols.p2p import UpdateWeightP2P
from miles.backends.training_utils.weight_update.protocols.utils.modelexpress_packing import (
    _build_runner_senders,
    _MilesTensorSource,
)
from miles.backends.training_utils.weight_update.session import (
    check_weight_sync_results,
    maybe_pause_engines,
    maybe_resume_engines,
    set_weight_version,
)
from miles.platforms import current_platform
from miles.utils.async_utils import wait_futures
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group

if TYPE_CHECKING:
    import torch
    from modelexpress_rl import (
        ModelExpressControlClient,
        ModelExpressTrainerClient,
        TrainerMesh,
        TrainerTensorsMetadata,
        WeightVersionRef,
    )

    from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
    from miles.backends.training_utils.weight_update.protocols.utils.model_replica import RolloutEngineRankConfig
    from miles.backends.training_utils.weight_update.protocols.utils.modelexpress_packing import _PullTarget, _Reader
    from miles.backends.training_utils.weight_update.protocols.utils.rollout_engine_rank_assignment import (
        RolloutEngineRankAssignment,
    )

    _WorkerBinding = tuple[str, TrainerTensorsMetadata]
    _NamedTensors = list[tuple[str, torch.Tensor]]

_T = TypeVar("_T")


class UpdateWeightFromModelExpressNixl(UpdateWeightP2P):
    """Update SGLang weights by streaming one training version through ModelExpress (MX).

    Miles reuses the P2P code to group trainer tensors and convert them into
    each rollout rank's parameter layout. Here SGLang pulls those weights from
    trainer memory over NIXL. Packing and pulling overlap so each sender needs
    only two host buffers, even when the model is much larger.

    connect() assigns rollout readers to trainer ranks. In begin_sync(), senders
    bind their buffers to MX and rank zero creates the trainer mesh. Subsequent
    updates reuse that mesh while the buffers and reader assignments stay the same.

    For each version, senders publish their buffers before they contain the new
    weights. Rank zero pauses generation and starts the pulls in the background.
    As send_bucket() assembles complete parameter groups, _MilesTensorSource
    packs them into buffers and MX tells the assigned readers what is ready.

    after_base_weights() signals the end of the stream. finalize() waits for
    the pulls to succeed, records the Miles version on the engines, and waits
    for all senders to release the MX version before rank zero retires it and
    resumes generation.
    """

    # One sender must publish every layer for its assigned rollout rank.
    required_placement = WeightUpdatePlacement(gather_pp=True)
    use_weight_update_session = False
    # Each slot needs all assigned readers to acknowledge it. A replacement
    # sender cannot take over the original sender's live registrations.
    supports_partial_target = False
    supports_sender_failover = False

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        assert not args.sglang_modelexpress_config, "Miles sets --sglang-modelexpress-config automatically"
        assert args.sglang_enable_engine_info_bootstrap, "ModelExpress requires --sglang-enable-engine-info-bootstrap"
        assert (
            args.pause_generation_mode != "in_place"
        ), "ModelExpress NIXL requires abort or retract generation pausing"
        assert args.prefill_num_servers is None, "ModelExpress NIXL does not support PD disaggregation"
        assert args.lora_rank <= 0, "ModelExpress NIXL does not support LoRA weight sync"

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._timeout = args.update_weight_engine_request_timeout
        self._trainer: ModelExpressTrainerClient | None = None
        self._mesh: TrainerMesh | None = None
        self._control: ModelExpressControlClient | None = None
        self._version: WeightVersionRef | None = None
        self._refit: Future[None] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1) if self.global_rank == 0 else None
        self._producer_error: Exception | None = None
        self._binding: tuple[_MilesTensorSource | None, frozenset[_Reader]] | None = None
        self._binding_generation = 0
        atexit.register(self._shutdown)

    def connect(
        self, rollout_engines: Sequence[SGLangApiClient], engine_gpu_counts: Sequence[int], *args: Any, **kwargs: Any
    ) -> None:
        assignments = _all_ranks_call(self._connect_readers, rollout_engines, engine_gpu_counts, *args, **kwargs)
        # Discovery can omit failed engines. Check the readers we actually found
        # across all trainers before any sender publishes its slots.
        readers = [reader for group in assignments for reader in group]
        target_count = sum(role == "target" for _, _, role in readers)
        if len(set(readers)) != len(readers) or target_count != sum(engine_gpu_counts):
            raise ValueError("trainer-packed pull requires one publisher per rollout rank")
        # A target-only pull would leave draft buckets waiting for acknowledgements.
        if any(role == "draft" for _, _, role in readers):
            raise ValueError("ModelExpress NIXL does not support trained MTP drafts")
        self._readers = frozenset(assignments[self.global_rank])

    def _connect_readers(self, *args: Any, **kwargs: Any) -> list[_Reader]:
        super().connect(*args, **kwargs)
        return [
            reader for runner in self._runner_senders for target in runner.replica_targets for reader in target.readers
        ]

    def _connect_runners(
        self,
        engine_cell_ids: Sequence[str],
        assignments: Sequence[RolloutEngineRankAssignment],
        configs_by_runner_role: dict[str, dict[int, RolloutEngineRankConfig]],
    ) -> None:
        cells = [self.cell_updaters_of_cell_id[cell_id] for cell_id in engine_cell_ids]
        self._runner_senders.extend(
            _build_runner_senders(
                configs_by_runner_role,
                assignments,
                cells,
                replicas_by_role=self._model_replicas_by_runner_role,
                model_path=self.args.hf_checkpoint,
            )
        )

    def _create_transfer_buffers(self, buffer_nbytes: int) -> _MilesTensorSource:
        return _MilesTensorSource(buffer_nbytes)

    def _prepare_transfer(self) -> None:
        # All ranks have finished the iterator collectives and must agree before mesh setup.
        with agree_on_failure_context(context="ModelExpress sender setup"):
            super()._prepare_transfer()

    def begin_sync(self, weight_version: int, iter_buckets: Callable[..., Iterator[_NamedTensors]]) -> bool:
        if self._version is not None:
            raise RuntimeError("previous ModelExpress pull has not completed")
        super().begin_sync(weight_version, iter_buckets)
        self._ensure_mesh()
        self._version = self._on_driver(self._create_version, weight_version)
        _all_ranks_call(self._publish_version)
        # Waiting for the pulls here would block the trainer that must fill the slots.
        if self._executor is not None:
            self._refit = self._executor.submit(self._pull_into_rollout)
        return True

    def send_bucket(self, converted_named_tensors: _NamedTensors) -> None:
        if self._producer_error is not None:
            return
        try:
            super().send_bucket(converted_named_tensors)
        except Exception as error:
            # Other trainer ranks must still exit the HF iterator's collectives.
            self._producer_error = error

    def _send_group(self, target: _PullTarget, param_names: list[str], hf_tensors: _NamedTensors) -> None:
        self._transfer_buffers.send(target, param_names, hf_tensors, checksum=self.args.check_weight_transfer_checksum)

    def after_base_weights(self) -> None:
        def validate() -> None:
            # End the stream even on packing errors so readers can detect missing weights.
            if self._trainer is not None:
                self._transfer_buffers.finish()
            if self._producer_error is not None:
                raise self._producer_error
            for runner in self._runner_senders:
                runner.model_param_stager.assert_all_done()

        _all_ranks_call(validate)

    def finalize(self, weight_version: int) -> None:
        # All trainers must see a successful pull before releasing their slots.
        # Resume generation only after every sender has released the version.
        self._on_driver(self._complete_rollout_pull, weight_version)
        _all_ranks_call(self._release_version)
        self._on_driver(self._retire_and_resume)
        self._version = self._refit = None

    def _on_driver(self, action: Callable[..., _T], *args: Any) -> _T:
        """Run the action on rank zero and share its result or failure with every rank."""
        return _all_ranks_call(action if self.global_rank == 0 else None, *args)[0]

    def _ensure_mesh(self) -> None:
        binding = (self._transfer_buffers if self.is_sender else None, self._readers)
        # A buffer resize or reader reassignment on one rank changes the shared mesh.
        if self._binding is not None and not any(_all_ranks_call(lambda: binding != self._binding)):
            return
        # Invalidate the old binding so a failed mesh update is retried on every rank.
        self._binding = None
        bindings = _all_ranks_call(self._bind_source)
        self._on_driver(self._configure_mesh, bindings)
        self._binding = binding
        self._binding_generation += 1

    def _bind_source(self) -> _WorkerBinding | None:
        if not self.is_sender:
            if self._trainer is not None:
                self._trainer.close()
                self._trainer = None
            return None
        worker_id = f"{self.args.run_uuid}-publisher-{self.global_rank}"
        if self._trainer is None:
            from modelexpress_rl import ModelExpressTrainerClient

            self._trainer = ModelExpressTrainerClient.initialize(
                ModelExpressTrainerClient.Config(
                    model_name=self.args.run_uuid,
                    device_id=current_platform.current_device().index,
                    worker_id=worker_id,
                    rpc_timeout_seconds=self._timeout,
                    buffered_slots=True,
                )
            )
        self._transfer_buffers.readers = self._readers
        return worker_id, self._trainer.bind_tensors(self._transfer_buffers)

    def _configure_mesh(self, bindings: Sequence[_WorkerBinding | None]) -> None:
        if self._control is None:
            from modelexpress_rl import ModelExpressControlClient

            self._control = ModelExpressControlClient.connect(rpc_timeout_seconds=self._timeout)
        workers = dict(binding for binding in bindings if binding is not None)
        current = self._mesh
        if current is not None and current.workers != workers and _same_coverage(current.workers, workers):
            self._mesh = self._control.update_trainer_mesh(
                mesh_id=current.mesh_id, expected_generation=current.generation, workers=workers
            )
            return

        # An address-only change is invisible to update_trainer_mesh. A fresh
        # mesh forces receivers to fetch the replacement registrations.
        mesh = self._control.create_trainer_mesh(
            model_name=self.args.run_uuid,
            idempotency_key=f"{self.args.run_uuid}-mesh-{self._binding_generation}",
            workers=workers,
        )
        if current is not None:
            self._control.delete_trainer_mesh(current.mesh_id)
        self._mesh = mesh

    def _create_version(self, weight_version: int) -> WeightVersionRef:
        return self._control.create_full_tensor_version(
            model_name=self.args.run_uuid,
            idempotency_key=f"{self.args.run_uuid}-packed-{weight_version}",
            trainer_mesh_id=self._mesh.mesh_id,
            version_number=weight_version,
        ).ref

    def _publish_version(self) -> None:
        if self._trainer is not None:
            self._trainer.publish_version(version=self._version)

    def _pull_into_rollout(self) -> None:
        cells = list(self.cell_updaters_of_cell_id.values())
        maybe_pause_engines(self.args, cells)
        # Shared slots cannot drain until every assigned engine starts pulling.
        pulls = [
            cell.submit_client_call("update_weights_from_modelexpress", weight_version=self._version.version_id)
            for cell in cells
        ]
        results = wait_futures(pulls)
        if None in results:
            raise RuntimeError("rollout failed during ModelExpress pull")
        check_weight_sync_results(results, is_lora=False)

    def _complete_rollout_pull(self, weight_version: int) -> None:
        self._refit.result()
        cells = list(self.cell_updaters_of_cell_id.values())
        # SGLang pulls by MX version ID. Miles tracks the numeric training version.
        set_weight_version(cells, weight_version)

    def _release_version(self) -> None:
        if self._trainer is not None:
            self._trainer.release_version(version=self._version)

    def _retire_and_resume(self) -> None:
        self._control.delete_weight_version(self._version.version_id)
        maybe_resume_engines(self.args, list(self.cell_updaters_of_cell_id.values()))

    def _shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
        if self._version is not None:
            return
        if self._trainer is not None:
            self._trainer.close()
        if self._control is not None:
            try:
                if self._mesh is not None:
                    self._control.delete_trainer_mesh(self._mesh.mesh_id)
            finally:
                self._control.close()


def _same_coverage(previous: dict[str, TrainerTensorsMetadata], workers: dict[str, TrainerTensorsMetadata]) -> bool:
    return {w.logical_shard_id for w in previous.values()} == {w.logical_shard_id for w in workers.values()}


def _all_ranks_call(action: Callable[..., _T] | None, *args: Any, **kwargs: Any) -> list[_T]:
    """Share the control-plane outcome before any rank advances the update."""
    local_error = None
    try:
        result = (action(*args, **kwargs) if action is not None else None, None)
    except Exception as error:  # noqa: BLE001 - every rank must join the collective.
        local_error = error
        result = (None, str(error) or type(error).__name__)
    group = get_gloo_group()
    gathered = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, result, group=group)
    for rank, (_, error) in enumerate(gathered):
        if error is not None:
            raise RuntimeError(f"ModelExpress NIXL failed on trainer rank {rank}: {error}") from local_error
    return [value for value, _ in gathered]
