import math
import re

from miles.tinker.core.types import LOSS_FN_INPUTS, LOSS_INPUT_KEYS, CommandOp, GatewayConfig, UserInputError


def validate_model_config(lora_config: dict, config: GatewayConfig) -> None:
    """Reject per-model settings that conflict with the fixed server adapter layout."""
    if lora_config.get("seed") is not None:
        raise UserInputError("lora_config.seed is not supported: adapter initialization is not per-model seedable")
    layout = {
        "train_attn": config.trains_attn,
        "train_mlp": config.trains_mlp,
        "train_unembed": config.trains_unembed,
    }
    for field, layout_trains in layout.items():
        requested = lora_config.get(field)
        if requested is not None and requested != layout_trains:
            raise UserInputError(
                f"lora_config.{field}={requested} conflicts with this gateway's adapter layout "
                f"({field}={layout_trains}); the layout is fixed by the gateway target selection at server start"
            )
    rank = lora_config.get("rank", 32)
    if type(rank) is not int or not 1 <= rank <= config.max_lora_rank:
        raise UserInputError(f"lora_config.rank must be an integer in [1, {config.max_lora_rank}], got {rank!r}")


def validate_batch_payload(op: CommandOp, payload: dict, config: GatewayConfig) -> None:
    if not op.is_batch():
        return
    datums = payload["datums"]
    if not datums:
        raise UserInputError("forward_backward with no data")
    if len(datums) > config.max_datums_per_request:
        raise UserInputError(f"{len(datums)} datums exceeds max_datums_per_request={config.max_datums_per_request}")
    required_inputs = LOSS_FN_INPUTS.get(payload["loss_fn"])
    if required_inputs is None:
        raise UserInputError(f"unknown loss_fn {payload['loss_fn']!r}; known: {sorted(LOSS_FN_INPUTS)}")
    loss_fn_config = payload.get("loss_fn_config")
    if loss_fn_config is not None:
        if not isinstance(loss_fn_config, dict):
            raise UserInputError("loss_fn_config must be an object")
        config_keys = {
            "ppo": ("clip_low_threshold", "clip_high_threshold"),
            "cispo": ("clip_low_threshold", "clip_high_threshold"),
            "dro": ("beta",),
        }.get(payload["loss_fn"], ())
        for key in config_keys:
            if key in loss_fn_config:
                value = loss_fn_config[key]
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise UserInputError(f"loss_fn_config[{key!r}] must be a finite number")
    candidate_ids = (
        _validate_restricted_loss_config(loss_fn_config or {}, config.vocab_size)
        if payload["loss_fn"] == "restricted_cross_entropy"
        else None
    )
    total_tokens = 0
    for index, datum in enumerate(datums):
        validate_token_ids(datum["tokens"], config.vocab_size, f"datum {index}: model_input")
        validate_token_ids(datum["target_tokens"], config.vocab_size, f"datum {index}: target_tokens")
        if len(datum["tokens"]) > config.max_tokens_per_datum:
            raise UserInputError(f"datum {index}: {len(datum['tokens'])} tokens exceeds {config.max_tokens_per_datum}")
        total_tokens += len(datum["tokens"])
        for wire_key in required_inputs:
            values = datum.get(LOSS_INPUT_KEYS[wire_key])
            if values is None:
                raise UserInputError(
                    f"datum {index}: loss_fn {payload['loss_fn']!r} needs loss_fn_inputs[{wire_key!r}]"
                )
            if candidate_ids is not None and wire_key in ("weights", "answer_position"):
                continue
            if len(values) != datum["target_len"]:
                raise UserInputError(
                    f"datum {index}: loss_fn_inputs[{wire_key!r}] has {len(values)} values "
                    f"for {datum['target_len']} target tokens"
                )
        if candidate_ids is not None:
            _validate_restricted_datum(datum, candidate_ids, index)
        unread = [
            wire_key
            for wire_key, datum_key in LOSS_INPUT_KEYS.items()
            if wire_key not in required_inputs and datum_key in datum
        ]
        if unread:
            raise UserInputError(
                f"datum {index}: loss_fn {payload['loss_fn']!r} does not read loss_fn_inputs {unread}"
            )
    if total_tokens > config.max_tokens_per_request:
        raise UserInputError(f"{total_tokens} tokens exceeds max_tokens_per_request={config.max_tokens_per_request}")


def _validate_restricted_loss_config(loss_fn_config: dict, vocab_size: int) -> list[int]:
    encoded_ids = loss_fn_config.get("candidate_token_ids")
    if not isinstance(encoded_ids, str):
        raise UserInputError("restricted_cross_entropy needs loss_fn_config['candidate_token_ids'] as text")
    try:
        candidate_ids = [int(token) for token in encoded_ids.split(",")]
    except ValueError:
        raise UserInputError("candidate_token_ids must be comma-separated integers") from None
    if not 2 <= len(candidate_ids) <= 128 or len(set(candidate_ids)) != len(candidate_ids):
        raise UserInputError("candidate_token_ids must contain 2 to 128 distinct token IDs")
    validate_token_ids(candidate_ids, vocab_size, "candidate_token_ids")
    batch_size = loss_fn_config.get("global_batch_size")
    if type(batch_size) not in (int, float) or not math.isfinite(batch_size) or batch_size <= 0:
        raise UserInputError("restricted_cross_entropy needs positive numeric global_batch_size")
    return candidate_ids


def _validate_restricted_datum(datum: dict, candidate_ids: list[int], index: int) -> None:
    distribution = datum["weights"]
    if (
        len(distribution) != len(candidate_ids)
        or any(not math.isfinite(value) or value < 0 for value in distribution)
        or not math.isclose(sum(distribution), 1.0, abs_tol=1e-5)
    ):
        raise UserInputError(f"datum {index}: weights must be a {len(candidate_ids)}-value probability distribution")
    position = datum["answer_position"]
    if len(position) != 1 or type(position[0]) is not int or not 0 <= position[0] < datum["target_len"]:
        raise UserInputError(f"datum {index}: answer_position must be one valid target index")
    if datum["target_tokens"][position[0]] not in candidate_ids:
        raise UserInputError(f"datum {index}: selected answer token is not in candidate_token_ids")


def validate_sample_payload(payload: dict, config: GatewayConfig) -> None:
    validate_token_ids(payload["prompt_tokens"], config.vocab_size, "prompt")
    max_tokens = payload["sampling_params"]["max_tokens"]
    if type(max_tokens) is not int or max_tokens < 0:
        raise UserInputError("sampling_params.max_tokens must be a nonnegative integer")
    prompt_length = len(payload["prompt_tokens"])
    # compute_logprobs scores a full sampled sequence with max_tokens=1; at the window it is clamped to 0
    scoring = bool(payload.get("prompt_logprobs") or payload.get("topk_prompt_logprobs"))
    if prompt_length > config.max_tokens_per_sample or (
        max_tokens > 0 and prompt_length == config.max_tokens_per_sample and not scoring
    ):
        raise UserInputError(
            f"prompt is too long: {prompt_length} prompt tokens leave no generation budget "
            f"in the {config.max_tokens_per_sample}-token context window"
        )
    num_samples = payload.get("num_samples", 1)
    if type(num_samples) is not int or not 1 <= num_samples <= config.max_samples_per_request:
        raise UserInputError(f"num_samples must be an integer in [1, {config.max_samples_per_request}]")
    topk = payload.get("topk_prompt_logprobs", 0)
    if type(topk) is not int or topk < 0:
        raise UserInputError("topk_prompt_logprobs must be a nonnegative integer")


def validate_seq_id(value, name: str, minimum: int = 1) -> int:
    # request seq_ids are 1-based (last_enqueued_seq_id starts at 0); idempotency keys are 0-based
    if not isinstance(value, int) or value < minimum:
        raise UserInputError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def validate_checkpoint_segment(segment: str) -> None:
    """Reject client path segments that could escape the checkpoint root."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", segment) is None:
        raise UserInputError(f"invalid checkpoint path segment {segment!r}")


# the SDK's range for ttl_seconds
MIN_TTL_S = 3600
MAX_TTL_S = 10 * 365 * 24 * 3600


def validate_ttl_seconds(ttl_seconds) -> None:
    if ttl_seconds is not None and not (type(ttl_seconds) is int and MIN_TTL_S <= ttl_seconds <= MAX_TTL_S):
        raise UserInputError(
            f"ttl_seconds must be an integer between {MIN_TTL_S} and {MAX_TTL_S}, got {ttl_seconds!r}"
        )


def validate_save_options(ttl_seconds: int | None, user_metadata: dict | None) -> None:
    validate_ttl_seconds(ttl_seconds)
    if user_metadata is not None:
        raise UserInputError("user_metadata is not supported by this gateway")


def validate_token_ids(tokens: list, vocab_size: int, field: str) -> None:
    if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
        raise UserInputError(f"{field} must contain integer token IDs in [0, {vocab_size})")


def validate_checkpoint_metadata(meta, shown_path: str) -> None:
    fields = {
        "tenant_digest": (str,),
        "base_model": (str,),
        "lora_rank": (int,),
        "lora_alpha": (int, float),
        "train_attn": (bool,),
        "train_mlp": (bool,),
        "train_unembed": (bool,),
    }
    if not isinstance(meta, dict) or any(type(meta.get(key)) not in types for key, types in fields.items()):
        raise UserInputError(f"checkpoint {shown_path!r} has invalid or unsupported metadata")
    if meta["lora_rank"] <= 0 or not math.isfinite(meta["lora_alpha"]):
        raise UserInputError(f"checkpoint {shown_path!r} has invalid LoRA metadata")
