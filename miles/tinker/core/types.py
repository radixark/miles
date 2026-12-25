"""Shared commands, datums, and configuration for the Tinker gateway.

An internal datum has tokens = model_input + target_tokens[-1:] and explicit target_tokens.
Its target_len counts every label position, including prompt positions; loss inputs align to it.
"""

import asyncio
from dataclasses import dataclass, field
from enum import Enum


class CommandOp(str, Enum):
    FORWARD_BACKWARD = "forward_backward"
    FORWARD_ONLY = "forward_only"
    OPTIM_STEP = "optim_step"
    SAVE_STATE = "save_state"
    LOAD_STATE = "load_state"
    SAVE_WEIGHTS_FOR_SAMPLER = "save_weights_for_sampler"
    SAVE_WEIGHTS_EXTERNAL = "save_weights_external"

    def is_batch(self) -> bool:
        """Batch ops pack into BatchUnits; every other op is a barrier."""
        return self in (CommandOp.FORWARD_BACKWARD, CommandOp.FORWARD_ONLY)

    def requires_model_close_on_failure(self, category: str) -> bool:
        if self == CommandOp.LOAD_STATE:
            # a load is refused as a user error before the slot changes
            return category != "user"
        return self in (CommandOp.FORWARD_BACKWARD, CommandOp.OPTIM_STEP)


# wire loss_fn_inputs key -> internal datum key
LOSS_INPUT_KEYS = {
    "weights": "weights",
    "advantages": "advantages",
    "logprobs": "sampling_logprobs",
    "answer_position": "answer_position",
}

# reject missing loss inputs before they enter a shared batch
LOSS_FN_INPUTS = {
    "cross_entropy": ("weights",),
    "restricted_cross_entropy": ("weights", "answer_position"),
    "importance_sampling": ("logprobs", "advantages"),
    "ppo": ("logprobs", "advantages"),
    "cispo": ("logprobs", "advantages"),
    "dro": ("logprobs", "advantages"),
}


class UserInputError(Exception):
    """Rejected request content; fails the future with category user."""


class NotFoundError(Exception):
    """A checkpoint, or a download URL's target, that does not exist (any more)."""


class OwnershipError(Exception):
    """model/checkpoint does not belong to the caller's tenant."""


@dataclass
class GatewayConfig:
    base_model: str
    n_slots: int
    checkpoint_root: str
    vocab_size: int
    # the model family's official Tinker names were checked; save_weights_external is refused otherwise
    exports_tinker_names: bool
    max_datums_per_request: int = 1024
    max_tokens_per_datum: int = 32768
    max_tokens_per_sample: int = 32768
    max_tokens_per_request: int = 4_000_000
    max_samples_per_request: int = 64
    max_lora_rank: int = 32  # the slot capacity the server was built with (--lora-rank)
    lora_alpha: float | None = None  # None: 2 * rank
    lora_type: str = "lora"
    experts_shared_outer_loras: bool = False
    # the base's architecture fingerprint, recorded in the adapters this gateway commits
    base_model_fingerprint: str | None = None
    # what the server-wide adapter layout trains; create_model rejects deviations
    trains_attn: bool = True
    trains_mlp: bool = True
    trains_unembed: bool = False
    # download URLs are built from it; None: from the URL each request arrived at, wrong behind an ingress
    public_url: str | None = None
    # the engines can replace a loaded adapter in place, which kind="inflight" saves need
    supports_inflight: bool = True
    lease_timeout_s: float = 300.0  # sessions stale beyond this lose their sampling, models, and slots
    batch_token_budget: int = 262_144  # packing bound per BatchUnit


@dataclass
class Command:
    model_id: str
    seq_id: int
    op: CommandOp
    payload: dict
    request_id: str
    arrival: int  # global submit order for selecting the scheduler's seed
    validation_error: str | None = None


@dataclass
class InflightState:
    """A model's kind="inflight" saves, and how far its one engine adapter has been brought to them."""

    latest_save: int = 0  # the newest save's number; saves count from 1
    # save number -> (tinker path, commit id); an entry outlives the tenant's delete_checkpoint, which frees the name
    exports_by_save: dict[int, tuple[str, str]] = field(default_factory=dict)
    # every engine holding the adapter holds this save or a newer one
    published_save: int = 0
    # the engines the last publication loaded the adapter on
    engine_keys: frozenset[str] = frozenset()
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # callers queued behind a failed publication take its error instead of each repeating it
    publish_attempts: int = 0
    publish_error: str | None = None


@dataclass
class ModelRecord:
    model_id: str
    session_id: str
    tenant: str
    slot: int
    base_model: str
    lora_rank: int
    lora_alpha: float
    create_request_id: str
    request_id_by_seq: dict[int, str] = field(default_factory=dict)
    slot_initialized: bool = False
    # failed publications burn their version number, leaving gaps
    next_sampler_version: int = 1
    inflight: InflightState = field(default_factory=InflightState)


@dataclass
class SessionRecord:
    tenant: str
    last_heartbeat: float
    models_by_seq: dict[int, tuple[str, str]] = field(default_factory=dict)
    sampling_sessions_by_seq: dict[int, str] = field(default_factory=dict)


@dataclass
class SamplingSessionRecord:
    tenant: str
    model_path: str | None
    session_id: str
    # kind="inflight": (its training model, the inflight save this session must at least sample); model_path is None.
    # The record, not the model id: like a snapshot session, it keeps sampling after its model closes
    inflight: tuple[ModelRecord, int] | None = None
    samples_by_seq: dict[int, tuple[str, list[str]]] = field(default_factory=dict)
