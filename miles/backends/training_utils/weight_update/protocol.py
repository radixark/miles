"""Transfer protocol contract and factory."""

from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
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
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace, compute_custom_function_config
from miles.utils.args.runtime_base import BaseLeafConfig
from miles.utils.function_registry import load_function

if TYPE_CHECKING:
    from miles.backends.training_utils.weight_update.hf_weight_iterator import HfWeightIteratorBase
    from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
    from miles.backends.training_utils.weight_update.weights_export import EngineWeightsWriter
    from miles.ray.rollout.inference_controller import UpdatableEngines


class WeightUpdatePublishStatus(str, Enum):
    """Outcome reported by an orchestrator-owned ``WeightUpdateCoordinator`` to trainer ranks."""

    SUCCEEDED = "succeeded"
    # Publication failed and no in-flight transfer still reads staged buffers; trainer may unbind without committing.
    FAILED = "failed"
    # Publication timed out or was cancelled with unknown in-flight transfer state; trainer must keep buffers/poison.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class WeightUpdatePublishResult:
    """Result of an orchestrator-coordinated publish passed back via ``wait_pending_weight_update``."""

    status: WeightUpdatePublishStatus = WeightUpdatePublishStatus.SUCCEEDED
    failed_cell_ids: tuple[str, ...] = ()
    metrics: tuple[tuple[str, float], ...] = ()
    # Seconds the trainers waited for a foreground publish, which perf/update_weights_time must still include.
    trainer_wait_s: float = field(default=0.0, compare=False)


class WeightUpdateCoordinator(ABC):
    """Optional orchestrator-owned control plane paired with a ``WeightTransferProtocol``."""

    @abstractmethod
    def prepare_attempt_context(self, info: "UpdatableEngines", *, allow_overlap: bool) -> object:
        """Return an opaque, wire-serializable context forwarded to trainer ranks for the upcoming sync."""

    def can_publish_in_background(self, staged_payload: object) -> bool:
        """Return whether the orchestrator may return before ``publish`` finishes for ``staged_payload``."""
        return False

    @abstractmethod
    async def publish(
        self,
        info: "UpdatableEngines",
        staged_payload: object,
        *,
        weight_version: int,
        timeout_s: float | None = None,
    ) -> WeightUpdatePublishResult:
        """Publish weights staged by trainer ranks to ``info`` and return the per-cell outcome."""

    @property
    def in_flight(self) -> bool:
        return False

    @property
    def poisoned(self) -> bool:
        return False

    def close(self) -> None:  # noqa: B027 — optional hook
        """Release any resources owned by this coordinator (idempotent)."""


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
    # Updates the prefill and the decode engines of a PD-disaggregated model. Opt in once tested with PD. It needs a cell
    # updater for every receiver, and a protocol that runs its own session must publish to both roles or to neither.
    supports_pd: ClassVar[bool] = False
    # A sync that failed on one trainer cell can be sent again from another, whose protocol instance is new.
    # False for a protocol whose receivers cannot be brought back to a point a new sender knows.
    supports_sender_failover: ClassVar[bool] = True
    # Whether the protocol supports returning control before background transfer completion.
    supports_background_sync: ClassVar[bool] = False
    # Whether the HF weight iterator yields each trainer rank's local routed experts instead of gathering them.
    yields_rank_local_experts: ClassVar[bool] = False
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

    @classmethod  # noqa: B027 — optional hook
    def before_distributed_init(cls, args: Namespace, *, job_rank: int, job_size: int) -> None:
        """Optional hook run in TrainRayActor.__init__ before init_process_group or first device touch."""

    @classmethod  # noqa: B027 — optional hook
    def validate_model_config(cls, args: Namespace, model_config: object) -> None:
        """Optional backend-specific model compatibility check run before training starts."""

    @classmethod
    def create_coordinator(cls, args: Namespace) -> WeightUpdateCoordinator | None:
        """Return an orchestrator-owned coordinator for this protocol, or ``None`` if trainer-driven."""
        return None

    @property
    def has_pending_sync(self) -> bool:
        return False

    def set_attempt_context(self, context: object) -> None:  # noqa: B027 — optional hook
        """Receive the opaque context produced by ``WeightUpdateCoordinator.prepare_attempt_context``."""

    def pop_pending_publish_payload(self) -> object | None:
        """Return and clear the opaque, wire-serializable payload for ``WeightUpdateCoordinator.publish``."""
        return None

    def wait_pending_sync(self) -> None:  # noqa: B027 — optional hook
        """Wait for any background weight transfer started by this protocol."""

    def complete_coordinated_sync(self, publish_result: WeightUpdatePublishResult) -> dict[str, float] | None:
        """Finalize staging. Rank 0 may return timings to log with this background publish."""
        self.wait_pending_sync()

    def iteration_options(self, iterator: "HfWeightIteratorBase", *, exporting: bool) -> dict[str, bool]:
        """Extra HF iterator options for this round. By default every base tensor participates."""
        return {}

    def prepare_attempt(  # noqa: B027 — optional hook
        self,
        *,
        published_receipt: object | None,
        snapshot_cell_id_to_hashes: dict[str, str],
    ) -> None:
        """Inspect the framework's last published opaque receipt before the next sync attempt."""

    def make_receipt(
        self,
        *,
        attempt_id: str | None,
        weight_version: int,
        snapshot_cell_id_to_hashes: dict[str, str],
    ) -> object | None:
        """Return an opaque publication receipt to persist once the framework publishes ``weight_version``."""
        return None

    def record_candidate_receipt(self, receipt: object | None) -> None:  # noqa: B027 — optional hook
        """Record the receipt whose local transfer completed (before publication is confirmed)."""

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
    return protocol_class


def resolve_weight_transfer_protocol_args(args: Namespace) -> Namespace:
    """Return ``args`` with a custom protocol's resolved ``config_class`` fields merged back in."""
    if args.update_weight_transfer_mode != CUSTOM_MODE:
        return args
    hook = args.custom_weight_transfer_protocol_path
    if not isinstance(hook, CustomFunctionConfig):
        return args
    if isinstance(args, (BaseLeafConfig, ImmutableNamespace)):
        return compute_custom_function_config(args, hook)
    if hook.config is None:
        return args
    return Namespace(**(vars(args) | dict(hook.config)))


def get_weight_transfer_protocol(args: Namespace) -> WeightTransferProtocol:
    protocol_class = get_weight_transfer_protocol_class(args)
    return protocol_class(resolve_weight_transfer_protocol_args(args))


def create_weight_update_coordinator(args: Namespace) -> WeightUpdateCoordinator | None:
    """Instantiate the protocol's orchestrator coordinator when both training and rollout are active."""
    if args.debug_train_only or args.debug_rollout_only:
        return None
    protocol_class = get_weight_transfer_protocol_class(args)
    return protocol_class.create_coordinator(resolve_weight_transfer_protocol_args(args))
