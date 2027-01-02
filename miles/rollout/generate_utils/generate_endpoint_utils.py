"""
Utils to integrate SGLang's `/generate` endpoint with RL things like Sample.
"""

from copy import deepcopy
from typing import Any

import numpy as np
import pybase64

from miles.rollout.generate_utils.chunked_replay import ChunkedReplayBuffers, run_in_rollout_cpu_executor
from miles.rollout.generate_utils.rollout_topk_logprobs import (
    configure_rollout_topk_logprobs_request,
    decode_rollout_topk_logprobs,
)
from miles.rollout.generate_utils.sampling_mask import (
    _append_sampling_mask,
    configure_sampling_mask_request,
    decode_sampling_metadata,
    read_sampled_logprobs,
    should_return_sampling_mask,
)
from miles.router.backend import make_router_backend
from miles.utils.lora.utils import LORA_ADAPTER_NAME, lora_rollout_enabled
from miles.utils.media_refs import has_media, rollout_media_payload
from miles.utils.output_store.plan import (
    FIELDS,
    OUTPUT_STORE_REF_KEY,
    OUTPUT_STORE_REQUEST_KEY,
    REPLAY_LAYER_SPLITS_KEY,
    StorePlan,
    StorePlanError,
    store_ref_from_dict,
)
from miles.utils.processing_utils import encode_image_for_rollout_engine, extract_multimodal_train_inputs
from miles.utils.routed_experts import decode_routed_experts, num_forwarded_rows
from miles.utils.types import Sample


# Make this an isolated function because users may want to compute their own
def compute_prompt_ids_from_sample(state, sample, tools=None):
    prompt = sample.prompt

    # In token space SGLang expands the media placeholders and the trainer builds the processor tensors.
    if (
        state.processor
        and sample.multimodal_inputs
        and any(v is not None for v in sample.multimodal_inputs.values())
        and not state.args.multimodal_token_space_processing
    ):
        processor_output = state.processor(text=prompt, **sample.multimodal_inputs)
        prompt_ids = processor_output["input_ids"][0]

        # TODO shall we move it to other places? then can make this function immutable
        sample.multimodal_train_inputs = extract_multimodal_train_inputs(processor_output)

        return prompt_ids
    else:
        if not isinstance(prompt, str):
            prompt = state.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True, tools=tools
            )

        return state.tokenizer.encode(prompt, add_special_tokens=False)


def router_routes_by_key(args) -> bool:
    return make_router_backend(args).routes_by_key(args.sglang.models)


def compute_routing_headers(args, sample: Sample) -> dict[str, str]:
    return make_router_backend(args).routing_headers(sample.routing_key, args.sglang.models)


def apply_sample_max_response_len(sampling_params: dict[str, Any], sample: Sample) -> dict[str, Any]:
    """Return the sampling params with `sample.max_response_len` as `max_new_tokens`.

    The incoming `max_new_tokens` sizes training memory and packing, so a sample may only lower it;
    a larger value raises instead of being clamped.
    """
    if (limit := sample.max_response_len) is None:
        return sampling_params
    upper_bound = sampling_params.get("max_new_tokens")
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or (upper_bound is not None and limit > upper_bound)
    ):
        raise ValueError(
            f"sample (index={sample.index}) max_response_len={limit!r} must be an int in [1, {upper_bound}], "
            "the run's max_new_tokens"
        )
    return {**sampling_params, "max_new_tokens": limit}


def token_space_request_fields(mm_token_expansion_start_len: int) -> dict[str, Any]:
    """Ask SGLang to expand media placeholders after the already expanded prefix and return the prompt IDs."""
    # The request carries every media reference; SGLang matches the placeholders after the prefix
    # to the trailing references, so a resumed request with a fully expanded prefix expands nothing.
    return {"mm_token_expansion_start_len": mm_token_expansion_start_len, "return_prompt_token_ids": True}


def adopt_expanded_prompt_ids(sample: Sample, payload: dict, output: dict) -> None:
    """Replace the request's prompt IDs with the ones SGLang expanded in token space.

    Args:
        sample: The sample the request was built from; its tokens, and on a later turn its response fields, grow.
        payload: The request sent to SGLang; nothing happens unless it asked for ``return_prompt_token_ids``.
        output: SGLang's response, carrying the expanded ``prompt_token_ids``.
    """
    if not payload.get("return_prompt_token_ids"):
        return
    prompt_token_ids = output["prompt_token_ids"]
    num_added_prompt_tokens = len(prompt_token_ids) - len(sample.tokens)
    if sample.response_length:
        # Expansion after the first response belongs to the zero-loss input suffix of a later turn.
        sample.response_length += num_added_prompt_tokens
        if sample.loss_mask is not None:
            sample.loss_mask += [0] * num_added_prompt_tokens
        if sample.rollout_log_probs is not None:
            sample.rollout_log_probs += [0.0] * num_added_prompt_tokens
    sample.tokens = list(prompt_token_ids)


def compute_request_payload(
    args,
    input_ids: list[int],
    sampling_params: dict,
    multimodal_inputs: dict | None = None,
    *,
    evaluation: bool = False,
    kv_cache_namespace: str | None = None,
    request_priority: int | None = None,
    mm_token_expansion_start_len: int = 0,
    routed_experts_start_len: int = 0,
) -> tuple[dict[str, Any] | None, Sample.Status | None]:
    sampling_params = deepcopy(sampling_params)
    max_new_tokens = sampling_params.pop("max_new_tokens", args.rollout_max_response_len)
    if x := args.max_seq_len:
        # In token space this is only an upper bound: SGLang expands the media placeholders of input_ids after
        # it is taken, and the response is trimmed back to the limit when it arrives.
        max_new_tokens = min(max_new_tokens, x - len(input_ids))
    if max_new_tokens <= 0:
        return None, Sample.Status.TRUNCATED

    return_sampling_mask = should_return_sampling_mask(args, sampling_params, evaluation=evaluation)

    payload = {
        "input_ids": input_ids,
        "sampling_params": {**sampling_params, "max_new_tokens": max_new_tokens},
        "return_logprob": True,
        "return_routed_experts": args.use_rollout_routing_replay,
        "return_indexer_topk": args.use_rollout_indexer_replay,
    }
    if return_sampling_mask:
        payload["return_sampling_mask"] = True
    if lora_rollout_enabled(args):
        payload["lora_path"] = LORA_ADAPTER_NAME
    if has_media(multimodal_inputs) and args.multimodal_token_space_processing:
        payload.update(rollout_media_payload(multimodal_inputs))
        payload.update(token_space_request_fields(mm_token_expansion_start_len))
    elif image_data := (multimodal_inputs or {}).get("images"):
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]
    if kv_cache_namespace is not None:
        payload["extra_key"] = kv_cache_namespace
    if request_priority is not None:
        payload["priority"] = request_priority
    # The caller holds R3 rows for this causal prefix of input_ids: ask only for the rest (additional R3). The held
    # rows are the routes the prefix was decoded with, which a re-prefill after a retract may not reproduce.
    if routed_experts_start_len:
        payload["routed_experts_start_len"] = routed_experts_start_len

    if not evaluation:
        configure_rollout_topk_logprobs_request(args, payload)
    if args.use_output_store and not evaluation and any(payload.get(field.request_key) for field in FIELDS):
        if "image_data" in payload:
            # A media prompt's routed experts have one row per expanded media token, not per prompt token.
            raise StorePlanError("--use-output-store does not serve multimodal prompts")
        # TODO: sweep the run's unreferenced objects periodically; a retried request orphans the one an earlier
        # attempt stored.
        payload[OUTPUT_STORE_REQUEST_KEY] = True
        if args.replay_layer_splits:
            payload[REPLAY_LAYER_SPLITS_KEY] = list(args.replay_layer_splits)
    configure_sampling_mask_request(payload)
    return payload, None


def truncate_to_max_seq_len(args, sample: Sample, tokenizer) -> None:
    """Trim the output of a sample that SGLang's media expansion carried past ``--max-seq-len``.

    ``max_new_tokens`` was budgeted from the unexpanded prompt, so in token space the expanded prompt plus the
    response can exceed the limit. The cut is taken from the end of the output; a multi-turn caller whose
    observations carry media decides on the expanded observation before calling, so the cut stays in the response.

    The dataset filter counts text tokens only, so a prompt can expand past the limit on its own. Such a sample
    keeps no response, like one whose prompt left no budget before the request.
    """
    overrun = len(sample.tokens) - args.max_seq_len if args.max_seq_len else 0
    if overrun <= 0:
        return
    sample.strip_last_output_tokens(min(overrun, sample.response_length), tokenizer)
    sample.status = Sample.Status.TRUNCATED


def _decode_response_replay(
    args,
    payload: dict,
    output: dict,
    *,
    new_response_tokens: list[int],
    via_store: bool,
    sampling_logprobs_mode: str,
    total_tokens_after: int,
):
    """Decode a response's base64 replay payloads (sampling mask, top-k, routed experts, indexer top-k)."""
    meta_info = output["meta_info"]
    turn_mask = None
    mask_log_probs = None
    if payload.get("return_sampling_mask", False) and not via_store:
        turn_mask, mask_log_probs = decode_sampling_metadata(
            new_response_tokens,
            meta_info,
            sampling_logprobs_mode=sampling_logprobs_mode,
        )

    topk_ids = None
    topk_logps = None
    if payload.get("top_logprobs_num") or (sampling_logprobs_mode == "support" and not via_store):
        k = args.rollout_top_logprobs_num
        if k:
            topk_ids, topk_logps = decode_rollout_topk_logprobs(
                meta_info,
                k,
                sampling_logprobs_mode=sampling_logprobs_mode,
            )

    re_patch = None
    re_start = payload.get("routed_experts_start_len", 0)
    if (routed_experts := meta_info.get("routed_experts")) is not None:
        num_tokens = meta_info["prompt_tokens"] + meta_info["completion_tokens"] - 1 - re_start
        re_patch = decode_routed_experts(routed_experts, num_tokens, args.num_layers)

    indexer_rows = None
    if (indexer_info := meta_info.get("indexer_topk")) is not None:
        num_layers = meta_info.get("indexer_topk_num_layers")
        assert num_layers is not None, (
            "Server returned indexer_topk without indexer_topk_num_layers; "
            "sglang-miles must include the layer count in meta_info."
        )
        expected_num_streams = args.rollout_indexer_topk_num_streams
        assert expected_num_streams is None or num_layers == expected_num_streams, (
            f"Server returned indexer_topk with {num_layers} streams but the model has "
            f"{expected_num_streams} indexer layers; replaying it would map streams to the wrong layers."
        )
        indexer_rows = _decode_topk_buffer(indexer_info, total_tokens_after - 1, num_layers, -1)

    return turn_mask, mask_log_probs, topk_ids, topk_logps, re_patch, re_start, indexer_rows


async def update_sample_from_response(
    args,
    sample: Sample,
    payload: dict,
    output: dict,
    update_loss_mask: bool = False,
    *,
    tokenizer=None,
    replay_buffers: ChunkedReplayBuffers | None = None,
):
    """Append SGLang's response to the sample.

    Args:
        args: Run arguments.
        sample: The sample the request was built from.
        payload: The request sent to SGLang.
        output: SGLang's response.
        update_loss_mask: Extend ``sample.loss_mask`` with ones for the new output tokens.
        tokenizer: Re-decodes ``sample.response`` when a token-space response is trimmed to ``--max-seq-len``;
            a request without ``return_prompt_token_ids`` never needs it.
        replay_buffers: Optional ``O(T)`` chunked replay accumulator. When given, per-turn replay arrays
            are buffered in O(1) instead of concatenated onto ``sample`` on every turn; the caller must
            call ``replay_buffers.materialize(sample)`` once at episode end.
    """
    # Initialize sample.tokens for the first turn
    if (len(sample.response) == 0) and not sample.tokens:
        sample.tokens = payload["input_ids"]
    adopt_expanded_prompt_ids(sample, payload, output)

    meta_info = output["meta_info"]
    if x := meta_info.get("output_token_logprobs"):
        new_response_tokens = [item[1] for item in x]
        new_response_log_probs = [item[0] for item in x]
    else:
        new_response_tokens, new_response_log_probs = [], []

    via_store = payload.get(OUTPUT_STORE_REQUEST_KEY, False)
    sampling_logprobs_mode = payload.get("sampling_logprobs_mode", "selected")
    has_inline_replay = (
        (payload.get("return_sampling_mask", False) and not via_store)
        or bool(payload.get("top_logprobs_num"))
        or (sampling_logprobs_mode == "support" and not via_store)
        or meta_info.get("routed_experts") is not None
        or meta_info.get("indexer_topk") is not None
    )

    turn_mask = None
    mask_log_probs = None
    topk_ids = None
    topk_logps = None
    re_patch = None
    re_start = 0
    indexer_rows = None
    if has_inline_replay:
        (
            turn_mask,
            mask_log_probs,
            topk_ids,
            topk_logps,
            re_patch,
            re_start,
            indexer_rows,
        ) = await run_in_rollout_cpu_executor(
            _decode_response_replay,
            args,
            payload,
            output,
            new_response_tokens=new_response_tokens,
            via_store=via_store,
            sampling_logprobs_mode=sampling_logprobs_mode,
            total_tokens_after=len(sample.tokens) + len(new_response_tokens),
        )

    if payload.get("return_sampling_mask", False):
        if via_store:
            # Only the mask rows are stored; the sampled tokens' log-probs, one per token, stay in meta_info.
            new_response_log_probs = read_sampled_logprobs(
                meta_info,
                new_response_tokens,
                sampling_logprobs_mode=sampling_logprobs_mode,
            )
        else:
            assert turn_mask is not None and mask_log_probs is not None
            if replay_buffers is not None:
                replay_buffers.append_mask(turn_mask, expected_response_length=sample.response_length)
            else:
                _append_sampling_mask(sample, turn_mask)
            new_response_log_probs = mask_log_probs

    # Update sample with tokens directly - avoiding re-tokenization
    sample.tokens = sample.tokens + new_response_tokens
    sample.response_length += len(new_response_tokens)
    sample.response += output["text"]

    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += new_response_log_probs
    # With the output store, the trainer builds support-mode candidates from the stored mask.
    if topk_ids is not None and topk_logps is not None:
        if replay_buffers is not None:
            replay_buffers.append_topk(topk_ids, topk_logps, args.rollout_top_logprobs_num)
        else:
            for name, values in (("rollout_topk_token_ids", topk_ids), ("rollout_topk_log_probs", topk_logps)):
                previous = getattr(
                    sample, name
                )  # config-access-exempt: sample field name is selected from the paired top-k array fields
                setattr(sample, name, values if previous is None else np.concatenate((previous, values)))

    if update_loss_mask:
        if sample.loss_mask is None:
            sample.loss_mask = []
        sample.loss_mask += [1] * len(new_response_tokens)

    if replay_buffers is not None:
        if re_patch is not None:
            replay_buffers.append_routed_experts(re_patch, start=re_start)
        if indexer_rows is not None:
            replay_buffers.set_indexer_topk(indexer_rows)
    else:
        sample.rollout_routed_experts = _merge_decoded_routed_experts(sample, re_patch, re_start)
        sample.rollout_indexer_topk = indexer_rows
    if via_store:
        # This response's routed experts, indexer top-k and mask are in the output store: record its rows.
        sample.rollout_store_plan = _append_store_response(
            sample.rollout_store_plan,
            payload,
            meta_info,
            num_tokens=len(sample.tokens),
            response_length=len(new_response_tokens),
        )

    # TODO may unify (currently there are both methods inside Sample and separate functions)
    sample.update_from_meta_info(args, meta_info)
    if payload.get("return_prompt_token_ids"):
        # Only a token-space media request expands after max_new_tokens was budgeted.
        assert tokenizer is not None, "a token-space request needs the tokenizer to re-decode a trimmed response"
        truncate_to_max_seq_len(args, sample, tokenizer)
        if replay_buffers is not None:
            replay_buffers.truncate(
                max_routed_experts_rows=max(0, len(sample.tokens) - 1),
                max_response_rows=sample.response_length,
            )


def _append_store_response(
    plan: StorePlan | None, payload: dict, meta_info: dict, *, num_tokens: int, response_length: int
) -> StorePlan:
    """The sample's plan after a response whose replay arrays SGLang put in the output store."""
    no_output_abort = not response_length and (meta_info.get("finish_reason") or {}).get("type") == "abort"
    new = StorePlan.from_response(
        store_ref_from_dict(meta_info.get(OUTPUT_STORE_REF_KEY)),
        request=payload,
        num_tokens=num_tokens,
        response_length=response_length,
        no_output_abort=no_output_abort,
    )
    return new if plan is None else plan.append_response(new)


def _decode_topk_buffer(info: str, num_tokens: int, num_layers: int, topk: int) -> np.ndarray:
    # validate=True: SGLang sends plain base64; pybase64 skips its slow non-alphabet filtering pass.
    x = np.frombuffer(pybase64.b64decode(info, validate=True), dtype=np.int32)
    if num_tokens <= 0:
        return np.empty((0, num_layers, max(0, topk)), dtype=np.int32)
    if topk == -1:  # indexer: topk dim recovered from buffer length
        topk = len(x) // (num_tokens * num_layers)
    return x.reshape(num_tokens, num_layers, topk)


def get_routed_experts_from_response(args, output, num_tokens: int):
    payload = output["meta_info"].get("routed_experts")
    return None if payload is None else decode_routed_experts(payload, num_tokens, args.num_layers)


def _merge_decoded_routed_experts(sample: Sample, patch: np.ndarray | None, start: int):
    if patch is None:
        return None
    if start == 0:
        return patch
    retained = sample.rollout_routed_experts
    assert (
        retained is not None and num_forwarded_rows(retained) == start
    ), f"additional R3 asked for rows from {start} but the sample retains {num_forwarded_rows(retained)}"
    # Rows past start pad a tool observation no forward ran; this response's rows replace them. The rows
    # kept are all forwarded, so they go back to the engine's dtype from the padding's signed one.
    return np.concatenate([retained[:start].astype(patch.dtype, copy=False), patch])


def _merge_routed_experts(args, sample: Sample, payload: dict, output: dict):
    meta_info = output["meta_info"]
    if (routed_experts := meta_info.get("routed_experts")) is None:
        return None
    start = payload.get("routed_experts_start_len", 0)
    # The engine's token count: it may expand multimodal prompts beyond sample.tokens.
    num_tokens = meta_info["prompt_tokens"] + meta_info["completion_tokens"] - 1 - start
    patch = decode_routed_experts(routed_experts, num_tokens, args.num_layers)
    return _merge_decoded_routed_experts(sample, patch, start)


def get_indexer_topk_from_response(args, output, sample):
    info = output["meta_info"].get("indexer_topk")
    if info is None:
        return None
    num_layers = output["meta_info"].get("indexer_topk_num_layers")
    assert num_layers is not None, (
        "Server returned indexer_topk without indexer_topk_num_layers; "
        "sglang-miles must include the layer count in meta_info."
    )
    expected_num_streams = args.rollout_indexer_topk_num_streams
    assert expected_num_streams is None or num_layers == expected_num_streams, (
        f"Server returned indexer_topk with {num_layers} streams but the model has "
        f"{expected_num_streams} indexer layers; replaying it would map streams to the wrong layers."
    )
    return _decode_topk_buffer(info, len(sample.tokens) - 1, num_layers, -1)
