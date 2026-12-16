"""Transfer protocol contract and factory."""

from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, ClassVar

import torch

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import HfWeightIteratorBase, WeightUpdatePlacement
from miles.utils.args.configs.rollout import WEIGHT_TRANSFER_MODES

if TYPE_CHECKING:
    from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater


class WeightTransferProtocol(ABC):
    """Moves HF-named weight buckets from training ranks to rollout engines.

    ``connect`` makes every pairing decision once: it sets ``is_sender`` and
    whatever send channels the protocol needs. The updater then drives
    ``send_bucket`` on sender ranks only; streamed adapter tensors are ordinary
    bucket entries (``{lora_name}:{hf_key}`` names).
    """

    required_placement: ClassVar[WeightUpdatePlacement] = WeightUpdatePlacement(gather_pp=False)
    supports_lora: ClassVar[bool] = False
    # Opt in only when separate instances own independent transfer state.
    supports_receiver_pools: ClassVar[bool] = False
    use_weight_update_session: ClassVar[bool] = True
    needs_base_resync_for_lora: bool = False

    def __init__(self, args: Namespace) -> None:
        self.args = args
        self.rollout_engines: Sequence[SGLangApiClient] | None = None
        self.is_sender: bool | None = None
        self.group_name = "miles"
        self.update_weight_metrics: dict[str, float] = {}
        self.cell_updaters_of_cell_id: dict[str, _RolloutCellUpdater] = {}

    @abstractmethod
    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None: ...

    def configure_model(self, iterator: HfWeightIteratorBase) -> None:  # noqa: B027
        """Bind the iterator when a transport needs native parameter metadata."""

    def engine_session_guard(self) -> AbstractContextManager:
        """Allow collective transports to propagate driver RPC failures to all senders."""
        return nullcontext()

    def before_base_weights(self, weights: Mapping[str, torch.Tensor] | None) -> None:  # noqa: B027
        """Transfer any native shards before the residual HF stream, inside the session."""

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        """Hook before the session frame; return False to skip this round.
        The return value must be identical on every rank."""
        return True

    @abstractmethod
    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None: ...

    def after_base_weights(self) -> None:  # noqa: B027 — optional hook
        """Hook after the base-weight stream completes (e.g. await in-flight writes)."""

    def finalize(self, weight_version: int) -> None:  # noqa: B027 — optional hook
        """Hook after all sends (e.g. publish + engine reload)."""

    def after_engines_resumed(self) -> None:  # noqa: B027 — optional hook
        """Hook once the engines have applied every bucket and resumed generation."""

    def pop_metrics(self) -> dict[str, float]:
        metrics, self.update_weight_metrics = self.update_weight_metrics, {}
        return metrics


def get_weight_transfer_protocol(args: Namespace) -> WeightTransferProtocol:
    mode = args.update_weight_transfer_mode
    if mode not in WEIGHT_TRANSFER_MODES:
        raise ValueError(f"Unknown --update-weight-transfer-mode {mode!r}")
    if mode == "broadcast_packed" and args.colocate:
        raise ValueError("broadcast_packed is a non-colocated weight transfer; drop --colocate or pick another mode")
    if mode == "nccl-m2n":
        if args.colocate:
            raise ValueError("NCCL M2N requires disaggregated rollout engines")
        from miles.backends.training_utils.weight_update.protocols.nccl_m2n import UpdateWeightFromNcclM2N

        return UpdateWeightFromNcclM2N(args)
    if args.colocate:
        from miles.backends.training_utils.weight_update.protocols.cuda_ipc import UpdateWeightFromTensor

        return UpdateWeightFromTensor(args)
    if mode in ("broadcast", "broadcast_packed"):
        from miles.backends.training_utils.weight_update.protocols.broadcast import UpdateWeightFromDistributed

        return UpdateWeightFromDistributed(args)
    if mode == "disk-delta":
        from miles.backends.training_utils.weight_update.protocols.delta import UpdateWeightFromDiskDelta

        return UpdateWeightFromDiskDelta(args)
    if mode == "ici":
        from miles.backends.training_utils.weight_update.protocols.ici import UpdateWeightFromIci

        return UpdateWeightFromIci(args)
    if mode == "tpu-sync":
        from miles.backends.training_utils.weight_update.protocols.tpu_sync import UpdateWeightTpuSync

        return UpdateWeightTpuSync(args)
    if mode == "p2p":
        from miles.backends.training_utils.weight_update.protocols.p2p import UpdateWeightP2P

        return UpdateWeightP2P(args)
    if mode == "http-lora":
        from miles.backends.training_utils.weight_update.protocols.http_lora import (
            UpdateWeightHttpLoraPath,
            UpdateWeightHttpLoraTensors,
        )

        if args.http_lora_ship == "tensors":
            return UpdateWeightHttpLoraTensors(args)
        return UpdateWeightHttpLoraPath(args)
    raise ValueError(f"Unknown --update-weight-transfer-mode {mode!r}")
