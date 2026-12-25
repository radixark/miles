from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import check_weight_sync_results
from miles.platforms import tpu_shared_slice
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.timer import timer


class UpdateWeightFromIci(WeightTransferProtocol):
    """Device-to-device weight sync over the ICI links of a TPU slice the trainer shares with its engines.

    The engines take the slice ranks after the trainer's, in order. Engine slice rank d hears from trainer rank
    (d - trainer ranks) % trainer ranks, so trainer and engine sizes need not match and several engines can share
    the slice. Each sender sends a bucket in one transfer per engine rank, all ranks at once: the gathered dense
    tensors and its own experts, with their names, since those differ per rank. Each engine rank loads them through
    its own weight loader; no host copies.
    """

    # every trainer rank sends whole dense tensors, so it must hold every PP stage's
    required_placement = WeightUpdatePlacement(gather_pp=True)

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self.group_name = "miles-ici"
        self._streaming = False
        self._pending_load = None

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
        shared = tpu_shared_slice.spec()
        trainer_size = dist.get_world_size()
        # offsets count from the first engine device, so an errored engine leaves a gap rather than shifting the rest
        engine_slice_ranks = [
            trainer_size + offset + rank
            for offset, count in zip(engine_gpu_offsets or (), engine_gpu_counts or (), strict=True)
            for rank in range(count)
        ]
        # the engines find the store at slice rank 0; slice ranks past theirs (an OPD teacher) receive nothing
        if shared.rank_offset != 0 or not engine_slice_ranks or max(engine_slice_ranks) >= shared.size:
            raise ValueError(
                "--update-weight-transfer-mode ici puts the trainer at slice ranks 0.. and its engines right after: "
                f"slice rank offset {shared.rank_offset} (must be 0), trainer ranks {trainer_size}, engine devices "
                f"{engine_gpu_counts} at offsets {engine_gpu_offsets}, slice size {shared.size}"
            )
        # startup checked the flags; an external engine's real size can still differ, and then experts go stale. Every
        # engine must have k devices, k the --rollout-num-gpus-per-engine the trainer splits its experts by, k
        # dividing the trainer's expert shard group (all trainer ranks, or dp_shard under HSDP), and start on a
        # multiple of k: trainer rank i then feeds EP rank i % k from inside its group
        shard_group = trainer_size // self.args.backend.dp_replicate_size
        k = self.args.rollout_num_gpus_per_engine
        if self.args.sglang.actor_value("ep_size") > 1 and (
            set(engine_gpu_counts) != {k} or shard_group % k or any(offset % k for offset in engine_gpu_offsets)
        ):
            raise ValueError(
                f"ICI weight transfer of a MoE model needs engines of one size k = --rollout-num-gpus-per-engine "
                f"({k}) that divides the trainer's expert shard group ({trainer_size} trainer ranks / "
                f"--dp-replicate-size {self.args.backend.dp_replicate_size} = {shard_group}), each at an offset "
                f"that is a multiple of k, got {engine_gpu_counts} at offsets {engine_gpu_offsets}"
            )
        source_of = {dst: (dst - trainer_size) % trainer_size for dst in engine_slice_ranks}
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.is_sender = True
        self._selector = selector
        self._dst_slice_ranks = [dst for dst, src in source_of.items() if src == dist.get_rank()]
        tpu_shared_slice.reset_tags()
        if dist.get_rank() == 0:
            tpu_shared_slice.post_sources(source_of)
            if self.args.backend.titan_fp8_recipe is not None:
                _assert_engines_serve_fp8(self.cell_updaters_of_cell_id)
            futures = [
                updater.submit_client_call(
                    "init_weights_update_group",
                    master_address=shared.store_host,
                    master_port=shared.store_port,
                    rank_offset=0,
                    world_size=shared.size,
                    group_name=self.group_name,
                    backend=tpu_shared_slice.receiver_contract().BACKEND_NAME,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
            async_utils.wait_futures(futures)

    def begin_sync(self, weight_version: int, iter_buckets) -> bool:
        # A previous stream must have drained before its weight version can be published.
        if self._pending_load is not None:
            raise RuntimeError("Previous ICI bucket has not finished loading")
        self._streaming = True
        return True

    def after_base_weights(self) -> None:
        self._streaming = False
        if self._pending_load is not None:
            self._finish_load()

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        names = [name for name, _ in bucket]
        # pack before asking the engine to enter its receives, so a refused dtype cannot strand it there; rank 0 packs
        # even with no engine rank of its own, since only it posts the receives
        pack_error = None
        packed = None
        try:
            if self._dst_slice_ranks or dist.get_rank() == 0:
                packed = tpu_shared_slice.pack([tensor for _, tensor in bucket])
        except Exception as error:
            pack_error = error
        # Agree on packing even for the first bucket. A single rank can run out of
        # memory while holding both buffers, leaving its receiver blocked.
        self._finish_load(pack_error)
        futures = []
        if dist.get_rank() == 0:
            # posts the engine's receives; each engine rank reads its paired trainer rank's names from the store
            futures = [
                updater.submit_client_call(
                    "update_weights_from_distributed",
                    names=names,
                    dtypes=[tensor.dtype for _, tensor in bucket],
                    shapes=[tensor.shape for _, tensor in bucket],
                    selector=self._selector,
                    group_name=self.group_name,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
        with timer("ici_send"):
            for dst_slice_rank in self._dst_slice_ranks:
                tpu_shared_slice.send(packed, dst_slice_rank, names=names)
        # Keep the source alive until the paired receiver has read it. Direct callers
        # outside an update session still get a synchronous result.
        self._pending_load = futures, packed
        if not self._streaming:
            self._finish_load()

    def _finish_load(self, pack_error: Exception | None = None) -> None:
        pending = self._pending_load
        self._pending_load = None
        with timer("ici_engine_load"):
            engine_error = None
            if pending is not None and pending[0]:
                try:
                    check_weight_sync_results(async_utils.wait_futures(pending[0]), is_lora=False)
                except Exception as error:  # re-raised below, once every rank knows
                    engine_error = error
            # Share both results in the same collective before advancing any tag.
            status = torch.tensor([engine_error is None, pack_error is None], dtype=torch.int32)
            dist.all_reduce(status, op=dist.ReduceOp.MIN, group=get_gloo_group())
        if engine_error is not None:
            raise engine_error
        if pack_error is not None:
            raise pack_error
        if not status[0].item():
            raise RuntimeError("the engine failed to load an ICI weight bucket (see trainer rank 0)")
        if not status[1].item():
            raise RuntimeError("another trainer rank failed to pack an ICI weight bucket")


def _assert_engines_serve_fp8(cell_updaters_of_cell_id: dict) -> None:
    # --titan-fp8-recipe trains the W8A8 FP8 forward the engine serves; a BF16 engine samples from another policy
    for cell_id, updater in cell_updaters_of_cell_id.items():
        server_info = updater.submit_client_call("get_server_info").result()
        quantization = None if server_info is None else server_info.get("quantization")
        if quantization != "fp8":
            raise ValueError(
                f"--titan-fp8-recipe trains with W8A8 FP8 linears, but rollout engine {cell_id} serves "
                f"--quantization {quantization}; launch it with --quantization fp8 --tpu-fp8-runtime channelwise"
            )
