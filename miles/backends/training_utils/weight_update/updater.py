"""Backend-neutral weight-update driver.

The updater owns the lifecycle: it builds the HF weight iterator against the
protocol's required placement, runs the engine session frame, streams base
buckets (senders transmit, other ranks join the gathers), and orchestrates
LoRA adapter pushes.
"""

import gc
import logging
import random
from argparse import Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from tqdm import tqdm

from miles.backends.sglang_utils.arguments import sglang_attention_dp_enabled
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.conn_status import ConnStatusManager
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.receiver_pool import ReceiverPools
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
from miles.backends.training_utils.weight_update.session import (
    begin_weight_update,
    end_weight_update,
    maybe_pause_engines,
    maybe_resume_engines,
    pause_pipeline_parallel_engines,
    register_lora_adapter,
    resume_engines,
    set_weight_version,
    weight_update_selector,
)
from miles.backends.training_utils.weight_update.utils import record_lora_checksums
from miles.backends.training_utils.weight_update.weights_export import (
    HF_FORMAT,
    EngineWeightsWriter,
    WeightsExport,
    WeightsExportWriter,
    hf_export_refusal,
)
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.lora.utils import LORA_ADAPTER_NAME
from miles.utils.timer import timer

if TYPE_CHECKING:
    from miles.ray.rollout.inference_controller import UpdatableEngines

logger = logging.getLogger(__name__)


class WeightUpdater:
    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        *,
        weights_getter: Callable[[], Mapping[str, torch.Tensor] | None],
        model_name: str,
        quantization_config: dict | None,
        iterator_factory: Callable,
        parallel_state: ParallelState,
        is_lora: bool,
        lora_sync_config: dict | None = None,
    ) -> None:
        self.args = args
        self.parallel_state = parallel_state
        self.protocol = get_weight_transfer_protocol(args)
        self.conn_status = ConnStatusManager()
        assert (
            not is_lora or self.protocol.supports_lora
        ), f"LoRA weight sync is not supported for {args.update_weight_transfer_mode!r} weight transfer."
        self._hf_weight_iterator = iterator_factory(
            args,
            model,
            required_placement=self.protocol.required_placement,
            model_name=model_name,
            quantization_config=quantization_config,
            **({"yields_rank_local_experts": True} if self.protocol.yields_rank_local_experts else {}),
        )
        if args.save_engine_weights_interval is not None and args.save_engine_weights_format == HF_FORMAT:
            # the placement is resolved only now, so this is the first point the check can be made
            refusal = hf_export_refusal(
                self._hf_weight_iterator.placement,
                yields_rank_local_experts=self._hf_weight_iterator.yields_rank_local_experts,
            )
            if refusal is not None:
                raise ValueError(f"--save-engine-weights-interval: {refusal}.")
        # the last export, kept until the next one: a poll may find only some ranks done
        self._weights_export: EngineWeightsWriter | None = None
        self.weights_getter = weights_getter
        self.is_lora = is_lora
        if is_lora:
            assert lora_sync_config is not None
        self._lora_sync_config = lora_sync_config
        self._registered_adapters: set[str] = set()
        self._receiver_pools = ReceiverPools()

    def receiver_pool(self, pool_id: str):
        return self._receiver_pools.activate(self, pool_id)

    def mark_trainer_stale(self) -> None:
        self._receiver_pools.mark_trainer_stale(self)

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
    ) -> None:
        self.protocol.connect(
            rollout_engines=rollout_engines,
            engine_gpu_counts=engine_gpu_counts,
            engine_gpu_offsets=engine_gpu_offsets,
            engine_cell_ids=engine_cell_ids,
            parallel_state=self.parallel_state,
            placement=self._hf_weight_iterator.placement,
            selector=weight_update_selector(enable_mtp_training=self.args.enable_mtp_training),
        )
        assert self.protocol.is_sender is not None, "connect() must set is_sender"
        self._registered_adapters.clear()

    def reconnect_if_needed(self, info: "UpdatableEngines") -> bool:
        if not self.conn_status.needs_reconnect(info.snapshot_cell_id_to_hashes):
            return False
        self.reconnect(info)
        return True

    def reconnect(self, info: "UpdatableEngines") -> None:
        active_engines = [
            engine
            for cell_id, engine in zip(info.engine_cell_ids, info.rollout_engines, strict=True)
            if cell_id not in info.kv_offloaded_cell_ids
        ]
        paused = self._pause_engines_for_connect(active_engines)
        try:
            self.connect_rollout_engines(
                info.rollout_engines,
                engine_gpu_counts=info.engine_gpu_counts,
                engine_gpu_offsets=info.engine_gpu_offsets,
                engine_cell_ids=info.engine_cell_ids,
            )
            self.conn_status.mark_reconnected(info.snapshot_cell_id_to_hashes)
            # Every sender has joined its group once all ranks pass this barrier.
            dist.barrier(group=get_gloo_group())
        except BaseException:
            resume_engines(paused, raise_errors=False)
            raise
        resume_engines(paused)

    def _pause_engines_for_connect(self, engines: Sequence[SGLangApiClient]) -> list[SGLangApiClient]:
        """Rank 0 pauses the pipeline-parallel engines once for every sender's join, since SGLang's pause is a
        flag rather than a count, and tells every rank whether that worked so none starts a join the engines
        cannot finish. Returns the engines this rank paused (only rank 0 pauses)."""
        if not self.protocol.joins_engine_group:
            return []
        paused, error = [], None
        if dist.get_rank() == 0:
            try:
                paused = pause_pipeline_parallel_engines(self.args, engines)
            except Exception as e:
                error = e
        ok = [error is None]
        dist.broadcast_object_list(ok, src=0, group=get_gloo_group())
        if error is not None:
            raise error
        if not ok[0]:
            raise RuntimeError("rank 0 failed to pause the pipeline-parallel engines before the weight-update connect")
        return paused

    def verify_engine_version(self, rollout_engines: Sequence[SGLangApiClient], *, weight_version: int) -> None:
        if not rollout_engines:
            return
        engine = random.choice(list(rollout_engines))
        engine_version = async_utils.run(engine.get_weight_version())
        if str(engine_version) != str(weight_version):
            raise RuntimeError(f"Weight version mismatch! Engine: {engine_version}, Updater: {weight_version}")

    def pop_metrics(self) -> dict[str, float]:
        """Return and clear the protocol's metrics; the actor drains them onto the step log."""
        return self.protocol.pop_metrics()

    @property
    def has_pending_sync(self) -> bool:
        return self.protocol.has_pending_sync

    def wait_pending_sync(self) -> None:
        self.protocol.wait_pending_sync()

    @torch.no_grad()
    def update_weights(
        self,
        weight_version: int,
        export_dir: str | None = None,
        *,
        kv_offloaded_cell_ids: frozenset[str] = frozenset(),
    ) -> bool:
        """Run one weight sync: session frame + base-bucket stream + adapter pushes for LoRA. With ``export_dir``,
        the weights are also exported there in --save-engine-weights-format (finalize_weights_export)."""
        writer = self._start_export(export_dir)
        try:
            if not self.protocol.begin_sync(weight_version, self._iter_base_buckets):
                if writer is not None:
                    writer.close(failed=RuntimeError("the weight update skipped this round"))
                return False
            with _garbage_collection_paused():
                self._sync(weight_version, writer, kv_offloaded_cell_ids, exporting=export_dir is not None)
        except BaseException as error:
            if writer is not None:
                writer.close(failed=error)
            raise
        if writer is not None:
            writer.close()
        return True

    def finalize_weights_export(self, export_dir: str, *, wait: bool) -> WeightsExport | None:
        """This rank's share of the export into ``export_dir``; None when it did not run here."""
        export = self._weights_export
        if export is None or export.path != Path(export_dir):
            return None
        return export.poll(wait=wait)

    def _start_export(self, export_dir: str | None) -> EngineWeightsWriter | None:
        """The writer this update exports through, or None."""
        if export_dir is None:
            return None
        previous = self._weights_export
        # replacing a live writer would orphan its thread and host copies; this export's share reads as not run
        if previous is not None and previous.poll(wait=False).state == "writing":
            logger.error(f"refusing the export into {export_dir}: the export into {previous.path} is still writing")
            return None
        export_format = self.args.save_engine_weights_format
        if export_format == HF_FORMAT:
            self._weights_export = WeightsExportWriter(
                export_dir,
                rank=dist.get_rank(),
                world_size=dist.get_world_size(),
                split_by_index=not self._hf_weight_iterator.placement.spread_across_replicas,
            )
        else:
            self._weights_export = self.protocol.engine_weights_writer(Path(export_dir), export_format)
        return self._weights_export

    def _sync(
        self,
        weight_version: int,
        writer: EngineWeightsWriter | None,
        kv_offloaded_cell_ids: frozenset[str],
        *,
        exporting: bool = False,
    ) -> None:
        protocol = self.protocol

        sync_base = not self.is_lora or protocol.needs_base_resync_for_lora
        adapters = self._get_updated_adapters()

        driver = dist.get_rank() == 0
        cell_updaters = list(protocol.cell_updaters_of_cell_id.values())
        # A released KV cache already gates generation. The Rust server waits
        # for scheduler acks on pause/continue, which cannot arrive until onload.
        active_updaters = [u for u in cell_updaters if u.cell_id not in kv_offloaded_cell_ids]
        if protocol.use_weight_update_session and driver:
            maybe_pause_engines(self.args, active_updaters)
            self._register_new_lora_adapters(protocol.rollout_engines, adapters)
            begin_weight_update(
                cell_updaters,
                weight_update_selector(enable_mtp_training=self.args.enable_mtp_training),
                sync_base=sync_base,
            )
        _mark_cells_errored_on_any_rank(cell_updaters)
        dist.barrier(group=get_gloo_group())

        checksums = {name: {} for name, _ in adapters} if self.is_lora and self.args.check_lora_weight_equal else None
        # a full gather gives rank 0 the whole adapter; a PP-local sync splits it across senders
        records_checksums = protocol.is_sender and (driver or not self._hf_weight_iterator.placement.gather_pp)
        with timer("update_weights_implementation"):
            pbar = tqdm(desc=f"[{protocol.group_name}] Update weights", total=0) if protocol.is_sender else None
            for index, bucket in enumerate(
                self._hf_weight_iterator.iter_hf_weights(
                    self.weights_getter(),
                    include_base=sync_base,
                    adapters=adapters,
                    # an hf export needs the converted tensors on every rank, not only on the senders
                    materialize=protocol.is_sender or (writer is not None and writer.consumes_buckets),
                    **protocol.iteration_options(self._hf_weight_iterator, exporting=exporting),
                )
            ):
                if writer is not None:
                    writer.add(index, bucket)
                # a rank that does not send the gathered tensors still sends the experts only it holds
                if protocol.is_sender or not self._hf_weight_iterator.placement.gather_ep:
                    if checksums is not None and records_checksums:
                        record_lora_checksums(bucket, checksums)
                    protocol.send_bucket(bucket)
                    if pbar is not None:
                        pbar.update(1)
            protocol.after_base_weights()
            dist.barrier(group=get_gloo_group())
        if checksums is not None:
            checksums = _gather_lora_checksums(checksums)

        with timer("finalize_and_resume_engines"):
            protocol.finalize(weight_version)
            _mark_cells_errored_on_any_rank(cell_updaters)
            if protocol.use_weight_update_session and driver:
                end_weight_update(cell_updaters, expected_lora_checksums=checksums)
                set_weight_version(cell_updaters, weight_version)
                maybe_resume_engines(self.args, active_updaters)
            _mark_cells_errored_on_any_rank(cell_updaters)
            dist.barrier(group=get_gloo_group())
        protocol.after_engines_resumed()

    def _iter_base_buckets(self, *, materialize: bool):
        return self._hf_weight_iterator.iter_hf_weights(self.weights_getter(), materialize=materialize)

    def _get_updated_adapters(self) -> list[tuple[str, object]]:
        """``(lora_name, adapter_or_None)`` pairs for this sync; the push set is
        identical on every rank so the iterator's collectives align."""
        if not self.is_lora:
            return []
        return [(LORA_ADAPTER_NAME, None)]

    def _register_new_lora_adapters(self, rollout_engines, adapters: list[tuple[str, object]]) -> None:
        """Register adapters the current engine set has not seen, with their
        per-adapter config; eager so the engine validates rank before any bytes move."""
        for lora_name, adapter in adapters:
            if lora_name in self._registered_adapters:
                continue
            config = self._lora_sync_config
            if adapter is not None:
                config = config | {"r": adapter.rank, "lora_alpha": adapter.alpha}
            register_lora_adapter(
                rollout_engines,
                lora_name=lora_name,
                lora_config=config,
                pinned=sglang_attention_dp_enabled(attn_dp_size=self.args.sglang.base_args["attn_dp_size"]),
            )
            self._registered_adapters.add(lora_name)


@contextmanager
def _garbage_collection_paused() -> Iterator[None]:
    """Keep a collection from unloading a GPU kernel on the thread that sends the engines' requests.

    The unload waits for the GPU, the GPU for the engines to join the broadcast, and the engines for that thread.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _gather_lora_checksums(checksums: dict[str, dict[str, str]]) -> dict[str, dict[str, str]] | None:
    """Union of every sender's manifest, on rank 0; a PP-local sync splits the adapter across senders."""
    group = get_gloo_group()
    gathered = [None] * dist.get_world_size(group) if dist.get_rank() == 0 else None
    dist.gather_object(checksums, gathered, dst=0, group=group)
    if gathered is None:
        return None
    merged = {name: {} for name in checksums}
    for sender_checksums in gathered:
        for name, entries in sender_checksums.items():
            merged[name].update(entries)
    return merged


def _mark_cells_errored_on_any_rank(cell_updaters: Sequence[_RolloutCellUpdater]) -> set[str]:
    group = get_gloo_group()
    errored_cell_ids_per_rank: list[list[str] | None] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(errored_cell_ids_per_rank, [u.cell_id for u in cell_updaters if u.is_errored], group=group)

    errored_cell_ids = {cell_id for cell_ids in errored_cell_ids_per_rank for cell_id in cell_ids}
    for cell_updater in cell_updaters:
        if cell_updater.cell_id in errored_cell_ids and not cell_updater.is_errored:
            cell_updater.mark_errored(
                RuntimeError(f"another trainer rank failed to update cell {cell_updater.cell_id}")
            )
    return errored_cell_ids
