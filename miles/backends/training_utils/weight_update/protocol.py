"""Transfer protocol contract and factory."""

from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol_registry import (
    CUSTOM_MODE,
    get_weight_transfer_protocol_path,
)
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.function_registry import load_function

if TYPE_CHECKING:
    from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
    from miles.backends.training_utils.weight_update.weights_export import EngineWeightsWriter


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
    # Whether ``connect`` makes the engines join a weight-update group, which pipeline-parallel engines
    # can only do with no micro-batch in flight (see ``pause_pipeline_parallel_engines``).
    joins_engine_group: ClassVar[bool] = False
    # A sync can target a subset of the rollout cells, and a cell that stops during it fails only itself.
    supports_partial_target: ClassVar[bool] = False
    # A sync that failed on one trainer cell can be sent again from another, whose protocol instance is new.
    # False for a protocol whose receivers cannot be brought back to a point a new sender knows.
    supports_sender_failover: ClassVar[bool] = True
    # Whether this protocol can run under --colocate (trainer and rollout engines sharing GPUs).
    supports_colocate: ClassVar[bool] = False
    # Whether this protocol patches rollout weights in place across syncs and therefore requires
    # rollout weight storage to survive memory-saver offload/onload intact (never discarded).
    preserves_rollout_weights: ClassVar[bool] = False
    # --save-engine-weights-format values this protocol writes itself; "hf" (the update's own buckets) needs none.
    engine_weights_formats: ClassVar[tuple[str, ...]] = ()
    needs_base_resync_for_lora: bool = False

    def __init__(self, args: Namespace) -> None:
        self.args = args
        self.rollout_engines: Sequence[SGLangApiClient] | None = None
        self.is_sender: bool | None = None
        self.group_name = "miles"
        self.update_weight_metrics: dict[str, float] = {}
        self.cell_updaters_of_cell_id: dict[str, _RolloutCellUpdater] = {}

    @classmethod  # noqa: B027 — optional hook
    def validate_args(cls, args: Namespace) -> None:
        """Hook in argument validation: reject the argument combinations this protocol does not support.
        ``args`` is the parsed namespace; for a ``--custom-weight-transfer-protocol-path`` class it carries
        the flags of the class's ``config_class``."""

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

    def engine_weights_writer(self, export_dir: Path, format: str) -> "EngineWeightsWriter":
        """This rank's writer of an engine weights export in ``format``, one of ``engine_weights_formats``, for the
        update about to run."""
        raise NotImplementedError

    def pop_metrics(self) -> dict[str, float]:
        metrics, self.update_weight_metrics = self.update_weight_metrics, {}
        return metrics


def get_weight_transfer_protocol_class(args: Namespace) -> type[WeightTransferProtocol]:
    protocol_class = load_function(get_weight_transfer_protocol_path(args))
    assert isinstance(protocol_class, type) and issubclass(
        protocol_class, WeightTransferProtocol
    ), f"{protocol_class!r} is not a WeightTransferProtocol subclass"
    if args.colocate and not protocol_class.supports_colocate:
        raise ValueError(
            f"{protocol_class.__name__} does not support --colocate; drop --colocate or use a colocated protocol"
        )
    return protocol_class


def protocol_preserves_rollout_weights(args: Namespace) -> bool:
    """Whether the active weight-transfer protocol requires rollout weights to survive memory-saver pauses."""
    if args.update_weight_transfer_mode != CUSTOM_MODE:
        return False
    return get_weight_transfer_protocol_class(args).preserves_rollout_weights


def get_weight_transfer_protocol(args: Namespace) -> WeightTransferProtocol:
    protocol_class = get_weight_transfer_protocol_class(args)
    if args.update_weight_transfer_mode == CUSTOM_MODE:
        # Argument resolution moved the class's own flags off args, into the config of its path.
        args = compute_custom_function_config(args, args.custom_weight_transfer_protocol_path)
    return protocol_class(args)
