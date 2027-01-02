import asyncio
import logging
from argparse import Namespace
from collections.abc import Iterator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from sglang.srt.utils import MultiprocessingSerializer

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import check_weight_sync_results
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.lora.utils import lora_rollout_enabled

try:
    from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket  # type: ignore[import]
except ImportError:
    from sglang.srt.model_executor.model_runner import FlattenedTensorBucket  # type: ignore[import]

from .broadcast import (
    connect_rollout_engines_from_distributed,
    disconnect_rollout_engines_from_distributed,
    update_weights_from_distributed,
)

logger = logging.getLogger(__name__)

_EXPANDABLE_SEGMENTS_ON = "expandable_segments:True"


class UpdateWeightFromTensor(WeightTransferProtocol):
    """
    Colocated transfer: every training rank serializes its bucket to CUDA-IPC
    handles and gather_objects them to its engine group's src rank, which hands
    them to the engine over Ray. Hybrid deployments broadcast to the
    non-colocated engine tail over NCCL from the global source rank.
    """

    joins_engine_group = True

    required_placement = WeightUpdatePlacement(gather_pp=True)
    supports_lora = True
    supports_pd = True

    def __init__(self, args: Namespace) -> None:
        """
        Create IPC Gloo groups (rollout_num_gpus_per_engine ranks/group).
        """
        super().__init__(args)
        self._model_update_groups = None
        # Overwritten with "miles" when connect finds a distributed engine tail.
        self.group_name = "miles-colocate"

        for start_rank in range(0, dist.get_world_size(), self.args.rollout_num_gpus_per_engine):
            end_rank = min(start_rank + self.args.rollout_num_gpus_per_engine, dist.get_world_size())
            group_ranks = list(range(start_rank, end_rank))
            new_group = dist.new_group(ranks=group_ranks, backend="gloo")
            if dist.get_rank() in group_ranks:
                self._ipc_gather_group = new_group
                self._ipc_gather_src = start_rank

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        """
        Split colocated/distributed engines. Global source rank (DP=TP=PP=0) creates NCCL
        for distributed. Map ranks to colocated IPC engines.
        """
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, self.rollout_engines, engine_cell_ids)
        self._selector = selector

        assert engine_gpu_counts is not None and len(engine_gpu_counts) == len(rollout_engines)
        assert engine_gpu_offsets is not None and len(engine_gpu_offsets) == len(rollout_engines)

        # Compute colocated engine count: engines whose GPUs fall within actor GPU range.
        total_actor_gpus = dist.get_world_size()
        colocate_engine_nums = 0
        for gpu_offset, gpu_count in zip(engine_gpu_offsets, engine_gpu_counts, strict=True):
            if gpu_offset + gpu_count > total_actor_gpus:
                break
            colocate_engine_nums += 1

        self.use_distribute = len(rollout_engines) > colocate_engine_nums
        if self.use_distribute and lora_rollout_enabled(self.args):
            raise NotImplementedError("LoRA weight sync is not supported for hybrid colocated+distributed deployments")
        # The engine on GPU 0 is larger than this trainer cell: CUDA IPC cannot cover it, and NCCL
        # refuses to broadcast to it from rank 0 on the same GPU.
        if engine_gpu_offsets and engine_gpu_offsets[0] == 0 and engine_gpu_counts[0] > total_actor_gpus:
            raise ValueError(
                f"The engine on GPU 0 uses {engine_gpu_counts[0]} GPUs, but a trainer cell has only "
                f"{total_actor_gpus}. It must fit in one trainer cell (TP x PP x CP ranks under --indep-dp)."
            )

        if self.use_distribute:
            # Only the transport is split. Pause, version and resume cover both sets of recipients.
            self.rollout_engines = rollout_engines[:colocate_engine_nums]
            self.distributed_rollout_engines = rollout_engines[colocate_engine_nums:]
            distributed_gpu_counts = engine_gpu_counts[colocate_engine_nums:]
            self._is_distributed_src_rank = (
                parallel_state.intra_dp_cp.rank == 0 and parallel_state.tp.rank == 0 and parallel_state.pp.rank == 0
            )
            self.group_name = "miles"
            if self._is_distributed_src_rank:
                if (g := self._model_update_groups) is not None:
                    disconnect_rollout_engines_from_distributed(self.group_name, g, self.distributed_rollout_engines)

                self._model_update_groups = connect_rollout_engines_from_distributed(
                    self.group_name,
                    self.distributed_rollout_engines,
                    engine_gpu_counts=distributed_gpu_counts,
                )

        colocate_gpu_offsets = engine_gpu_offsets[:colocate_engine_nums]
        colocate_gpu_counts = engine_gpu_counts[:colocate_engine_nums]

        # Determine whether this rank is covered by any colocated engine.
        all_colocated_ranks = set()
        for offset, count in zip(colocate_gpu_offsets, colocate_gpu_counts, strict=True):
            all_colocated_ranks.update(range(offset, offset + count))
        rank_has_engine = dist.get_rank() in all_colocated_ranks

        # Create IPC Gloo gather groups matching actual engine layout.
        # Re-create on first call or when engine layout changes (placeholder ranks
        # that had a group from __init__ but no actual engine need to be reset).
        if rank_has_engine:
            if self._ipc_gather_group is None:
                for i in range(colocate_engine_nums):
                    group_ranks = list(
                        range(colocate_gpu_offsets[i], colocate_gpu_offsets[i] + colocate_gpu_counts[i])
                    )
                    new_group = dist.new_group(ranks=group_ranks, backend="gloo")
                    if dist.get_rank() in group_ranks:
                        self._ipc_gather_group = new_group
                        self._ipc_gather_src = colocate_gpu_offsets[i]
        else:
            # Ranks not covered by any engine (e.g. placeholder GPU slots)
            self._ipc_gather_group = None
            self._ipc_gather_src = None

        # Map training ranks to colocated engine actors.
        self._ipc_engine = None
        for i, engine in enumerate(self.rollout_engines):
            start = colocate_gpu_offsets[i]
            end = start + colocate_gpu_counts[i]
            if start <= dist.get_rank() < end:
                self._ipc_engine = engine

        # The remote broadcast source must send even when it occupies a local placeholder.
        self.is_sender = self._ipc_gather_group is not None or (self.use_distribute and self._is_distributed_src_rank)

        # Remote engines (use_distribute) keep the base as well. Never true unless
        # args.lora_sync_sends_base, which is all the trainer's host backup reads.
        self.needs_base_resync_for_lora = self.args.lora_sync_sends_base and (
            self.args.check_weight_update_equal or not self.use_distribute
        )

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        futures, long_lived_tensors = _send_to_colocated_engine(
            hf_named_tensors=bucket,
            ipc_engine=self._ipc_engine,
            ipc_gather_src=self._ipc_gather_src,
            ipc_gather_group=self._ipc_gather_group,
            selector=self._selector,
        )
        if self.use_distribute and self._is_distributed_src_rank:
            futures_distributed = update_weights_from_distributed(
                self.group_name,
                self._model_update_groups,
                self.distributed_rollout_engines,
                bucket,
                selector=self._selector,
            )
            if futures_distributed:
                futures = (futures or []) + futures_distributed
        self._wait_for_receivers(futures)
        del long_lived_tensors

    def _wait_for_receivers(self, futures: list[Future]) -> None:
        check_weight_sync_results(async_utils.wait_futures(futures or []), is_lora=False)
        # Only the gather source receives the engine RPC future, but every rank
        # owns storage referenced by the gathered CUDA IPC handles. Keep each
        # producer bucket alive until its consumer has completed the import.
        if self._ipc_gather_group is not None:
            dist.barrier(group=self._ipc_gather_group)

    def after_engines_resumed(self) -> None:
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()


class UpdateWeightFromLocalExperts(UpdateWeightFromTensor):
    """One full engine per PP stage. SGLang loads flattened_bucket[tp_rank] on the same GPU."""

    required_placement = WeightUpdatePlacement(gather_pp=True, gather_ep=False)
    supports_lora = False

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        width = self.args.rollout_num_gpus_per_engine
        if not (
            placement == self.required_placement
            and parallel_state.ep.size == width
            and len(rollout_engines) * width == dist.get_world_size()
            and engine_gpu_counts is not None
            and list(engine_gpu_counts) == [width] * len(rollout_engines)
            and engine_gpu_offsets is not None
            and list(engine_gpu_offsets) == list(range(0, dist.get_world_size(), width))
            and len(set(engine_cell_ids)) == len(engine_cell_ids) == len(rollout_engines)
        ):
            raise ValueError("EP-local IPC needs complete, contiguous engines aligned with trainer EP")
        super().connect(
            rollout_engines,
            engine_gpu_counts,
            engine_gpu_offsets,
            engine_cell_ids,
            parallel_state,
            placement,
            selector,
        )
        # Validate the live layout on every (re)connect. Per-engine overrides can differ from launch flags.
        with _agree_on_ipc_result():
            if dist.get_rank() == self._ipc_gather_src:
                info = async_utils.submit(self._ipc_engine.get_server_info()).result()
                _validate_local_receiver(info, width)

    def _wait_for_receivers(self, futures: list[Future]) -> None:
        with _agree_on_ipc_result():
            replies = async_utils.wait_futures(futures)
            check_weight_sync_results(replies, is_lora=False)
            if dist.get_rank() == self._ipc_gather_src and (
                not replies
                or any(not isinstance(reply, dict) or reply.get("success") is not True for reply in replies)
            ):
                raise RuntimeError("Missing EP-local IPC acknowledgement")


@contextmanager
def _agree_on_ipc_result() -> Iterator[None]:
    # All PP columns must stop together on an RPC failure. The vote also keeps the IPC
    # storage alive until every engine finishes importing it.
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    ok = torch.tensor(int(error is None), device="cpu")
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=get_gloo_group())
    if not ok.item():
        raise RuntimeError("EP-local IPC failed on a rollout engine") from error


def _validate_local_receiver(info: dict[str, Any], width: int) -> None:
    # Each TP rank must own exactly its contiguous EP interval for the entire session.
    expected = {
        "tp_size": width,
        "ep_size": width,
        "pp_size": 1,
        "dp_size": 1,
        "init_expert_location": "trivial",
        "ep_num_redundant_experts": 0,
        "enable_eplb": False,
        "ep_join_mode": None,
        "elastic_ep_initial_size": None,
        "dwdp_size": 1,
        "kt_weight_path": None,
        "speculative_algorithm": None,
    }
    invalid = [key for key, value in expected.items() if key not in info or info[key] != value]
    if invalid:
        raise ValueError(f"EP-local IPC needs static expert placement; incompatible server fields: {invalid}")


def _send_to_colocated_engine(
    hf_named_tensors: list[tuple[str, torch.Tensor]],
    *,
    ipc_engine,
    ipc_gather_src,
    ipc_gather_group,
    selector: str = "all",
) -> tuple[list[Future], Any]:
    # Placeholder ranks (GPU slots reserved but no engine) have no gather group.
    # gather_object is only collective among group members, so we skip entirely.
    if ipc_gather_group is None:
        return [], None

    is_gather_src = dist.get_rank() == ipc_gather_src
    long_live_tensors = []

    if getattr(
        FlattenedTensorBucket, "supports_multi_dtypes", False
    ):  # config-access-exempt: bucket implementations differ in multi-dtype support
        converted_named_tensors_by_dtypes = {"dtype": hf_named_tensors}
    else:
        converted_named_tensors_by_dtypes = {}
        for name, tensor in hf_named_tensors:
            dtype = tensor.dtype
            if dtype not in converted_named_tensors_by_dtypes:
                converted_named_tensors_by_dtypes[dtype] = []
            converted_named_tensors_by_dtypes[dtype].append((name, tensor))

    serialized_tensors: list = []
    for _dtype, named_tensors in converted_named_tensors_by_dtypes.items():
        with _ipc_shareable_allocations():
            flattened_tensor_bucket = FlattenedTensorBucket(named_tensors=named_tensors)
        flattened_tensor_data = {
            "flattened_tensor": flattened_tensor_bucket.get_flattened_tensor(),
            "metadata": flattened_tensor_bucket.get_metadata(),
        }
        long_live_tensors.append(flattened_tensor_data)
        serialized_tensors.append(MultiprocessingSerializer.serialize(flattened_tensor_data, output_str=True))

    serialized_named_tensors = [None] * dist.get_world_size(ipc_gather_group) if is_gather_src else None
    dist.gather_object(
        serialized_tensors,
        object_gather_list=serialized_named_tensors,
        dst=ipc_gather_src,
        group=ipc_gather_group,
    )

    futures: list[Future] = []
    if is_gather_src:
        num_dtypes = len(serialized_named_tensors[0])
        ipc_gate = asyncio.Lock()
        for i in range(num_dtypes):
            kwargs = {
                "serialized_named_tensors": [tensors[i] for tensors in serialized_named_tensors],
                "load_format": "flattened_bucket",
                "selector": selector,
            }
            futures.append(async_utils.submit(_update_weights_from_tensor_gated(ipc_gate, ipc_engine, kwargs)))

    return futures, long_live_tensors


@contextmanager
def _ipc_shareable_allocations() -> Iterator[None]:
    """Allocate from ordinary segments inside: torch shares an expandable segment through `pidfd_open` on
    this process's pid, which an engine in another PID namespace (another Kubernetes pod) cannot resolve,
    while an ordinary segment shares through a CUDA IPC handle that names no process."""
    # torch before 2.12, as in the ROCm image, has no settings getter, so the bucket keeps the process's settings
    get_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)  # config-access-exempt: older torch
    settings = get_settings() if get_settings is not None else ""
    if _EXPANDABLE_SEGMENTS_ON not in settings:
        yield
        return
    # Setting the allocator resets some options the string leaves out, so both calls send all of them
    torch._C._accelerator_setAllocatorSettings(settings.replace(_EXPANDABLE_SEGMENTS_ON, "expandable_segments:False"))
    try:
        yield
    finally:
        torch._C._accelerator_setAllocatorSettings(settings)


async def _update_weights_from_tensor_gated(
    gate: asyncio.Lock, api_client: SGLangApiClient, kwargs: dict[str, Any]
) -> Any:
    async with gate:
        return await api_client.update_weights_from_tensor(**kwargs)
