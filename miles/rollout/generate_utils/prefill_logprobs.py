from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from miles.rollout.generate_utils.generate_endpoint_utils import compute_routing_headers, router_routes_by_key
from miles.utils.http_utils import post
from miles.utils.logit_temperature import logit_temperature
from miles.utils.lora.utils import LORA_ADAPTER_NAME, lora_rollout_enabled
from miles.utils.media_refs import has_media, rollout_media_payload
from miles.utils.processing_utils import encode_image_for_rollout_engine
from miles.utils.types import Sample


def _lora_path_for_sample(args: Any, sample: Sample) -> str | None:
    """Adapter name to score under: the fixed single-LoRA name, or None."""
    if lora_rollout_enabled(args):
        return LORA_ADAPTER_NAME
    return None


def _build_prefill_scoring_payload(
    args: Any,
    sample: Sample,
    sampling_params: Mapping[str, Any],
) -> dict[str, Any]:
    prompt_len = len(sample.tokens) - sample.response_length
    if prompt_len <= 0:
        raise ValueError(
            "Cannot recompute rollout logprobs via prefill without at least one prompt token: "
            f"tokens={len(sample.tokens)}, response_length={sample.response_length}"
        )

    payload = {
        "input_ids": sample.tokens,
        "sampling_params": {
            **dict(sampling_params),
            "max_new_tokens": 0,
            "temperature": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        # SGLang returns input_token_logprobs aligned to tokens from logprob_start_len,
        # with the first value None. Start one token before the response so the
        # returned tail contains every response-token logprob.
        "logprob_start_len": prompt_len - 1,
    }
    # Forced from --rollout-temperature, a launch constraint: the trainer scores tempered logits, but SGLang's
    # input_token_logprobs are an untempered log_softmax unless the request sets input_logprob_temperature.
    # The engine's echo is checked in _check_input_logprob_temperature.
    if (temperature := logit_temperature(args.rollout_temperature)) is not None:
        payload["input_logprob_temperature"] = temperature

    if (lora_path := _lora_path_for_sample(args, sample)) is not None:
        payload["lora_path"] = lora_path

    if has_media(sample.multimodal_inputs) and args.multimodal_token_space_processing:
        payload.update(rollout_media_payload(sample.multimodal_inputs))
    elif sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        image_data = sample.multimodal_inputs["images"]
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

    return payload


def _can_batch_prefill_score(args: Any, samples: list[Sample]) -> bool:
    if router_routes_by_key(args):
        return False
    if any(has_media(sample.multimodal_inputs) for sample in samples) and args.multimodal_token_space_processing:
        return False
    return not any(sample.multimodal_inputs and sample.multimodal_inputs.get("images") for sample in samples)


def _build_batch_prefill_scoring_payload(
    args: Any,
    samples: list[Sample],
    sampling_params: Mapping[str, Any],
) -> dict[str, Any]:
    payloads = [_build_prefill_scoring_payload(args, sample, sampling_params) for sample in samples]
    logprob_start_len = payloads[0]["logprob_start_len"]
    if any(payload["logprob_start_len"] != logprob_start_len for payload in payloads):
        raise ValueError("Batched SGLang prefill scoring requires a shared logprob_start_len")

    lora_paths = {payload.get("lora_path") for payload in payloads}
    if len(lora_paths) > 1:
        # A batch payload carries a single lora_path; callers must group samples by adapter first.
        raise ValueError("Batched SGLang prefill scoring requires a shared lora_path")

    batch_payload: dict[str, Any] = {
        "input_ids": [payload["input_ids"] for payload in payloads],
        "sampling_params": payloads[0]["sampling_params"],
        "return_logprob": True,
        "logprob_start_len": logprob_start_len,
    }
    if "input_logprob_temperature" in payloads[0]:
        # A scalar applies to every request of the batch.
        batch_payload["input_logprob_temperature"] = payloads[0]["input_logprob_temperature"]
    if (lora_path := next(iter(lora_paths))) is not None:
        batch_payload["lora_path"] = lora_path
    return batch_payload


def _check_input_logprob_temperature(args: Any, meta_info: Mapping[str, Any]) -> None:
    """Fail when the engine dropped input_logprob_temperature instead of scoring untempered in silence."""
    expected = logit_temperature(args.rollout_temperature)
    if expected is None:
        return
    echoed = meta_info.get("input_logprob_temperature")
    if echoed is None or float(echoed) != expected:
        raise ValueError(
            f"SGLang prefill scoring did not apply input_logprob_temperature={expected} "
            f"(meta_info.input_logprob_temperature={echoed!r}). The rollout engine needs input-logprob "
            "temperature support (sgl-project/sglang#46342); without it the recomputed rollout log-probs "
            "are untempered and do not match the trainer at --rollout-temperature != 1."
        )


def _extract_response_logprobs(sample: Sample, meta_info: Mapping[str, Any]) -> list[float]:
    input_token_logprobs = meta_info.get("input_token_logprobs")
    if not input_token_logprobs:
        raise ValueError("SGLang prefill scoring response did not include input_token_logprobs")

    response_items = input_token_logprobs[-sample.response_length :]
    response_tokens = sample.tokens[-sample.response_length :]
    scored_tokens = [item[1] for item in response_items]
    if scored_tokens != response_tokens:
        raise ValueError(
            "SGLang prefill scoring token alignment mismatch: "
            f"expected response tail {response_tokens[:8]}... len={len(response_tokens)}, "
            f"got {scored_tokens[:8]}... len={len(scored_tokens)}"
        )

    response_logprobs = [item[0] for item in response_items]
    if any(logprob is None for logprob in response_logprobs):
        raise ValueError("SGLang prefill scoring returned None for a response-token logprob")

    return response_logprobs


async def recompute_rollout_logprobs_via_prefill(
    args: Any,
    sample: Sample,
    *,
    url: str,
    sampling_params: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
) -> None:
    if not args.recompute_logprobs_via_prefill:
        return
    if sample.response_length == 0:
        sample.rollout_log_probs = []
        return
    if sample.status == Sample.Status.ABORTED:
        return

    payload = _build_prefill_scoring_payload(args, sample, sampling_params)
    output = await post(url, payload, headers=headers)
    _check_input_logprob_temperature(args, output["meta_info"])
    sample.rollout_log_probs = _extract_response_logprobs(sample, output["meta_info"])
    sample.metadata["rollout_log_probs_source"] = "sglang_prefill_recompute"


async def recompute_samples_rollout_logprobs_via_prefill(
    args: Any,
    samples: list[Sample],
    *,
    url: str,
    sampling_params: Mapping[str, Any],
) -> None:
    if not args.recompute_logprobs_via_prefill:
        return

    samples_to_score = [
        sample for sample in samples if sample.response_length != 0 and sample.status != Sample.Status.ABORTED
    ]
    if not samples_to_score:
        return

    flush_url = url.rsplit("/", 1)[0] + "/flush_cache"

    if _can_batch_prefill_score(args, samples_to_score):
        # A batch must share one logprob_start_len and one lora_path, so group by both.
        samples_by_batch_key: dict[tuple[int, str | None], list[Sample]] = defaultdict(list)
        for sample in samples_to_score:
            prompt_len = len(sample.tokens) - sample.response_length
            samples_by_batch_key[(prompt_len - 1, _lora_path_for_sample(args, sample))].append(sample)

        for batch_samples in samples_by_batch_key.values():
            # SGLang can serve scoring requests from radix/KV cache. Flush before
            # each scoring group so every group uses the same clean-prefill path.
            await post(flush_url, {})
            payload = _build_batch_prefill_scoring_payload(args, batch_samples, sampling_params)
            outputs = await post(url, payload)
            if not isinstance(outputs, list):
                raise ValueError(f"SGLang batch prefill scoring returned {type(outputs).__name__}, expected list")
            if len(outputs) != len(batch_samples):
                raise ValueError(
                    "SGLang batch prefill scoring output count mismatch: "
                    f"expected {len(batch_samples)}, got {len(outputs)}"
                )
            for sample, output in zip(batch_samples, outputs, strict=True):
                _check_input_logprob_temperature(args, output["meta_info"])
                sample.rollout_log_probs = _extract_response_logprobs(sample, output["meta_info"])
                sample.metadata["rollout_log_probs_source"] = "sglang_prefill_recompute"
        return

    for sample in samples_to_score:
        headers = compute_routing_headers(args, sample)

        await post(flush_url, {}, headers=headers)
        await recompute_rollout_logprobs_via_prefill(
            args,
            sample,
            url=url,
            sampling_params=sampling_params,
            headers=headers,
        )
