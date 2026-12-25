from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from examples.geo3k_vlm.multi_turn.base_env import BaseInteractionEnv

# When executed as a module: python -m examples.geo3k_vlm.multi_turn.rollout
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.chunked_replay import ChunkedReplayBuffers, run_in_rollout_cpu_executor
from miles.rollout.generate_utils.generate_endpoint_utils import (
    adopt_expanded_prompt_ids,
    get_routed_experts_from_response,
    token_space_request_fields,
    truncate_to_max_seq_len,
)
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.http_utils import post
from miles.utils.media_refs import collect_media_refs
from miles.utils.processing_utils import encode_image_for_rollout_engine
from miles.utils.types import Sample

DEFAULT_ENV_MODULE = "examples.geo3k_vlm.multi_turn.env_geo3k"


class Geo3kConfig(BaseConfig):
    max_turns: A[int, Arg()]
    rollout_interaction_env_path: A[str, Arg()] = DEFAULT_ENV_MODULE


# Dummy messages used for calculating trim length in chat template encoding
DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


def _load_env_module(env_path: str | None):
    """Load the interaction environment module from a module path or a file path."""
    target = env_path or DEFAULT_ENV_MODULE
    module_path = Path(target)
    if module_path.suffix == ".py" and module_path.exists():
        spec = importlib.util.spec_from_file_location(f"rollout_env_{module_path.stem}", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import environment module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(target)


def _build_env(env_module, sample: Sample, args: Any):
    """Instantiate the interaction environment using the provided module."""
    build_fn = env_module.build_env
    if not callable(build_fn):
        raise ValueError("Environment module must expose a callable `build_env(sample, args)`.")
    try:
        return build_fn(sample=sample, args=args)
    except TypeError:
        # Fallback to positional signature
        return build_fn(sample, args)


def _encode_observation_for_generation(
    tokenizer,
    processor,
    message: dict,
    metadata: dict | None,
    apply_chat_template: bool,
    apply_chat_template_kwargs: dict | None,
    token_space: bool,
    media_dir: str | None,
    inline_media: bool,
):
    """
    Encode a single observation turn that may include images/videos in the content list.
    Trim out the system/tool preamble added by the chat template so only the observation tokens remain.
    """
    tools = metadata.get("tools") if metadata else None
    apply_kwargs = apply_chat_template_kwargs or {}

    trim_length = 0

    if apply_chat_template:
        dummy_prompt = tokenizer.apply_chat_template(
            DUMMY_MESSAGES,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            **apply_kwargs,
        )
        formatted_prompt = tokenizer.apply_chat_template(
            DUMMY_MESSAGES + [message],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            **apply_kwargs,
        )
        trim_length = len(tokenizer.encode(dummy_prompt, add_special_tokens=False))
    else:
        formatted_prompt = [message]

    multimodal_inputs = None
    multimodal_train_inputs = None
    if processor:
        # Convert content-embedded images/videos into multimodal inputs for the processor.
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info([message])
        multimodal_inputs = {"images": images, "videos": videos}
        processor_output = processor(text=formatted_prompt, **multimodal_inputs)
        prompt_ids = processor_output["input_ids"][0]
        multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None
    else:
        # Token space: the media ride along as references and SGLang expands the placeholders on the next request.
        multimodal_inputs = collect_media_refs([message], media_dir, inline=inline_media) if token_space else None
        prompt_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)

    if trim_length:
        prompt_ids = prompt_ids[trim_length:]

    image_data = _image_data_for_engine(multimodal_inputs, token_space)
    return prompt_ids, image_data, multimodal_inputs, multimodal_train_inputs


def _image_data_for_engine(multimodal_inputs: dict | None, token_space: bool) -> list:
    """The request's image_data: the references as they are in token space, else base64 of the PIL images."""
    images = (multimodal_inputs or {}).get("images")
    if not images:
        return []
    return list(images) if token_space else [encode_image_for_rollout_engine(img) for img in images]


def _merge_multimodal_train_inputs(chunks: list[dict | None]) -> dict | None:
    """
    Merge per-turn multimodal_train_inputs with a single concat per key.

    Note: Only torch.Tensor values are merged; non-tensor fields are ignored by design.
    """
    if not chunks:
        return None

    values_by_key = {}
    for chunk in chunks:
        if not chunk:
            continue
        for key, val in chunk.items():
            if val is None:
                continue
            values_by_key.setdefault(key, []).append(val)

    merged = {}
    for key, values in values_by_key.items():
        if all(isinstance(v, torch.Tensor) for v in values):
            merged[key] = torch.cat(values, dim=0)

    return merged


def _initialize_resources(args: Any, sample: Sample):
    env_module = _load_env_module(args.rollout_interaction_env_path)
    max_turns = args.max_turns
    if max_turns is None:
        raise ValueError("max_turns must be set with --max-turns.")
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sample.metadata = sample.metadata or {}
    env = _build_env(env_module, sample, args)
    config = {"max_turns": max_turns}
    return env, env_module, config, url


def _prepare_initial_inputs(sample: Sample, processor, tokenizer, token_space: bool):
    if processor:
        processor_output = processor(text=sample.prompt, **(sample.multimodal_inputs or {}))
        prompt_ids = processor_output["input_ids"][0]
        sample.multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None
    else:
        prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)

    image_data = _image_data_for_engine(sample.multimodal_inputs, token_space)
    return prompt_ids, image_data, sample.multimodal_train_inputs


def _prepare_start_state(sample: Sample, state, processor, args: Any, sampling_params: dict):
    prompt_ids, image_data, init_mm_train = _prepare_initial_inputs(
        sample, processor, state.tokenizer, args.multimodal_token_space_processing
    )
    current_image_data = image_data
    multimodal_train_inputs_buffer: list[dict | None] = []
    if init_mm_train:
        multimodal_train_inputs_buffer.append(init_mm_train)

    if not sample.tokens:
        sample.tokens = list(prompt_ids)
    response_tokens: list[int] = sample.tokens[len(prompt_ids) :] if len(sample.tokens) >= len(prompt_ids) else []
    sample.loss_mask = sample.loss_mask or []
    sample.rollout_log_probs = sample.rollout_log_probs or []
    sample.response_length = len(response_tokens)

    budget = None
    if args.max_seq_len is not None:
        budget = args.max_seq_len - len(sample.tokens)
    elif sampling_params.get("max_new_tokens") is not None:
        budget = sampling_params["max_new_tokens"] - len(sample.tokens)
    return current_image_data, response_tokens, budget, multimodal_train_inputs_buffer


async def _run_inference_step(
    url: str,
    sample: Sample,
    sampling_params: dict,
    image_data,
    mm_token_expansion_start_len: int | None,
    *,
    args,
    replay_buffers: ChunkedReplayBuffers | None = None,
):
    payload = {
        "input_ids": sample.tokens,
        "sampling_params": sampling_params,
        "return_logprob": True,
    }
    if sample.request_priority is not None:
        payload["priority"] = sample.request_priority
    if image_data:
        payload["image_data"] = image_data
    record_routed_experts = mm_token_expansion_start_len is not None and args.use_rollout_routing_replay
    held_rows = (
        replay_buffers.routed_experts_forwarded_rows
        if replay_buffers is not None
        else (0 if sample.rollout_routed_experts is None else len(sample.rollout_routed_experts))
    )
    if mm_token_expansion_start_len is not None:
        payload.update(token_space_request_fields(mm_token_expansion_start_len))
        payload["return_routed_experts"] = args.use_rollout_routing_replay
    if record_routed_experts:
        # Keep the rows earlier requests recorded: this request's prefill would route bf16 ties differently.
        payload["routed_experts_start_len"] = held_rows

    output = await post(url, payload)
    adopt_expanded_prompt_ids(sample, payload, output)
    # A request aborted while still queued answers without prompt_tokens or routed experts: no new rows to keep.
    if record_routed_experts and "routed_experts" in output["meta_info"]:
        meta_info = output["meta_info"]
        new_rows = meta_info["prompt_tokens"] + meta_info["completion_tokens"] - 1 - held_rows
        patch = await run_in_rollout_cpu_executor(get_routed_experts_from_response, args, output, new_rows)
        if patch is not None:
            if replay_buffers is not None:
                replay_buffers.append_routed_experts(patch)
            else:
                sample.rollout_routed_experts = (
                    patch
                    if sample.rollout_routed_experts is None
                    else np.concatenate([sample.rollout_routed_experts, patch])
                )
    response_text = output["text"]
    if "output_token_logprobs" in output["meta_info"]:
        new_tokens = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
        new_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
    else:
        new_tokens, new_log_probs = [], []
    finish_type = output["meta_info"]["finish_reason"]["type"]
    return response_text, new_tokens, new_log_probs, finish_type


def _process_env_step(env: BaseInteractionEnv, response_text: str, tokenizer, processor, args, sample_metadata):
    observation, done, _ = env.step(response_text)
    if done:
        return None, None, None, None, True

    next_user_message = env.format_observation(observation)
    obs_prompt_ids, obs_image_data, obs_multimodal_inputs, obs_multimodal_train_inputs = (
        _encode_observation_for_generation(
            tokenizer,
            processor,
            next_user_message,
            sample_metadata,
            args.apply_chat_template,
            args.apply_chat_template_kwargs,
            args.multimodal_token_space_processing,
            args.shared_media_dir,
            args.inline_media,
        )
    )

    bos_id = tokenizer.bos_token_id
    if bos_id is not None and obs_prompt_ids and obs_prompt_ids[0] == bos_id:
        obs_prompt_ids = obs_prompt_ids[1:]

    return obs_prompt_ids, obs_image_data, obs_multimodal_inputs, obs_multimodal_train_inputs, False


def _append_to_sample(
    sample: Sample,
    response_tokens: list[int],
    tokens_to_add: list[int],
    logprobs: list[float],
    loss_mask_val: int,
) -> None:
    sample.tokens.extend(tokens_to_add)
    response_tokens.extend(tokens_to_add)
    sample.loss_mask.extend([loss_mask_val] * len(tokens_to_add))
    sample.rollout_log_probs.extend(logprobs)
    sample.response_length = len(response_tokens)


def _update_multimodal_state(
    sample: Sample,
    current_image_data,
    obs_image_data,
    obs_multimodal_inputs,
    obs_multimodal_train_inputs,
    multimodal_train_inputs_buffer: list[dict | None],
):
    if obs_image_data:
        current_image_data = (current_image_data or []) + obs_image_data

    if obs_multimodal_inputs:
        if not sample.multimodal_inputs:
            sample.multimodal_inputs = obs_multimodal_inputs
        elif isinstance(sample.multimodal_inputs, dict) and isinstance(obs_multimodal_inputs, dict):
            for key, val in obs_multimodal_inputs.items():
                if val is None:
                    continue
                if (
                    key in sample.multimodal_inputs
                    and isinstance(sample.multimodal_inputs[key], list)
                    and isinstance(val, list)
                ):
                    sample.multimodal_inputs[key].extend(val)
        else:
            sample.multimodal_inputs = obs_multimodal_inputs

    if obs_multimodal_train_inputs:
        multimodal_train_inputs_buffer.append(obs_multimodal_train_inputs)

    return current_image_data


@dataclass(frozen=True)
class _ObservationCheckpoint:
    """The sample right before an observation is appended in token space: what a roll-back restores."""

    num_tokens: int
    multimodal_inputs: dict | None
    media_counts: dict[str, int]


def _checkpoint_before_observation(sample: Sample) -> _ObservationCheckpoint:
    media = sample.multimodal_inputs
    media_counts = {key: len(refs) for key, refs in (media or {}).items() if isinstance(refs, list)}
    return _ObservationCheckpoint(len(sample.tokens), media, media_counts)


def _roll_back_observation(sample: Sample, checkpoint: _ObservationCheckpoint, tokenizer) -> None:
    """Drop an observation and the response after it: its media expanded into all the room --max-seq-len had left."""
    sample.strip_last_output_tokens(len(sample.tokens) - checkpoint.num_tokens, tokenizer)
    sample.multimodal_inputs = checkpoint.multimodal_inputs
    for key, count in checkpoint.media_counts.items():
        del sample.multimodal_inputs[key][count:]
    sample.status = Sample.Status.TRUNCATED


def _should_stop_on_finish(sample: Sample, finish_type: str) -> bool:
    match finish_type:
        case "length":
            sample.status = Sample.Status.TRUNCATED
            return True
        case "abort":
            sample.status = Sample.Status.ABORTED
            return True
    return False


def _update_budget(budget, consumed: int):
    if budget is None:
        return None
    return budget - consumed


def _finalize_sample(
    sample: Sample,
    tokenizer,
    response_tokens,
    multimodal_train_inputs_buffer,
    replay_buffers: ChunkedReplayBuffers | None = None,
):
    if replay_buffers is not None:
        replay_buffers.materialize(sample)
    sample.multimodal_train_inputs = _merge_multimodal_train_inputs(multimodal_train_inputs_buffer)
    sample.response = tokenizer.decode(response_tokens, skip_special_tokens=False)
    sample.response_length = len(response_tokens)
    if sample.status is None:
        sample.status = Sample.Status.COMPLETED
    return sample


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    """Custom multi-turn rollout that interacts with a pluggable environment."""
    args, sample, sampling_params = input.args, input.sample, input.sampling_params
    assert not args.partial_rollout, "Partial rollout is not supported for interaction rollouts."

    state = input.state
    env, env_module, config, url = _initialize_resources(args, sample)
    sampling_params = sampling_params.copy()
    # In token space SGLang expands the media placeholders and the trainer builds the processor tensors.
    processor = None if args.multimodal_token_space_processing else state.processor
    mm_token_expansion_start_len = 0 if args.multimodal_token_space_processing else None
    current_image_data, response_tokens, budget, multimodal_train_inputs_buffer = _prepare_start_state(
        sample, state, processor, args, sampling_params
    )
    replay_buffers = ChunkedReplayBuffers.from_sample(sample)
    try:
        env.reset()
        if budget is not None and budget <= 0:
            await run_in_rollout_cpu_executor(replay_buffers.materialize, sample)
            sample.status = Sample.Status.TRUNCATED
            return GenerateFnOutput(samples=sample)

        cur_sampling_params = sampling_params
        checkpoint = None
        for turn_idx in range(config["max_turns"]):
            if budget is not None:
                cur_sampling_params["max_new_tokens"] = budget

            tokens_before_expansion = len(sample.tokens)
            response_text, new_response_tokens, new_response_log_probs, finish_type = await _run_inference_step(
                url,
                sample,
                cur_sampling_params,
                current_image_data,
                mm_token_expansion_start_len,
                args=args,
                replay_buffers=replay_buffers,
            )
            if num_expanded_tokens := len(sample.tokens) - tokens_before_expansion:
                # SGLang expanded the prompt, or on a later turn the latest observation inside the response.
                response_tokens[:] = sample.tokens[len(sample.tokens) - sample.response_length :]
                budget = _update_budget(budget, num_expanded_tokens)
            _append_to_sample(sample, response_tokens, new_response_tokens, new_response_log_probs, loss_mask_val=1)
            budget = _update_budget(budget, len(new_response_tokens))
            if args.multimodal_token_space_processing:
                # max_new_tokens was only an upper bound: this turn's media expanded after it was taken.
                expanded_prompt_len = len(sample.tokens) - len(new_response_tokens)
                if checkpoint is not None and args.max_seq_len and expanded_prompt_len >= args.max_seq_len:
                    # The expanded observation left no room for a response token: the whole turn goes.
                    _roll_back_observation(sample, checkpoint, state.tokenizer)
                else:
                    truncate_to_max_seq_len(args, sample, state.tokenizer)
                if sample.status == Sample.Status.TRUNCATED:
                    response_tokens[:] = sample.tokens[len(sample.tokens) - sample.response_length :]
                    break

            if _should_stop_on_finish(sample, finish_type):
                break
            if budget is not None and budget <= 0:
                sample.status = Sample.Status.TRUNCATED
                break

            obs_prompt_ids, obs_image_data, obs_multimodal_inputs, obs_multimodal_train_inputs, done = (
                await run_in_rollout_cpu_executor(
                    _process_env_step, env, response_text, state.tokenizer, processor, args, sample.metadata
                )
            )
            if done:
                sample.status = Sample.Status.COMPLETED
                break

            if args.multimodal_token_space_processing:
                # SGLang expands the observation's media placeholders only on the next request, so an observation
                # that no request follows stays out of the sample; its length here is the unexpanded one.
                if turn_idx + 1 >= config["max_turns"]:
                    sample.status = Sample.Status.COMPLETED
                    break
                if budget is not None and budget - len(obs_prompt_ids) <= 0:
                    sample.status = Sample.Status.TRUNCATED
                    break
                # The turn is rolled back to this point when the expansion leaves no room for a response.
                checkpoint = _checkpoint_before_observation(sample)
                mm_token_expansion_start_len = checkpoint.num_tokens
            obs_log_probs = [0.0] * len(obs_prompt_ids)
            _append_to_sample(sample, response_tokens, obs_prompt_ids, obs_log_probs, loss_mask_val=0)
            budget = _update_budget(budget, len(obs_prompt_ids))

            current_image_data = _update_multimodal_state(
                sample,
                current_image_data,
                obs_image_data,
                obs_multimodal_inputs,
                obs_multimodal_train_inputs,
                multimodal_train_inputs_buffer,
            )

            if budget is not None and budget <= 0:
                sample.status = Sample.Status.TRUNCATED
                break
            if turn_idx + 1 >= config["max_turns"]:
                sample.status = Sample.Status.COMPLETED
                break

        return GenerateFnOutput(
            samples=await run_in_rollout_cpu_executor(
                _finalize_sample,
                sample,
                state.tokenizer,
                response_tokens,
                multimodal_train_inputs_buffer,
                replay_buffers,
            )
        )
    finally:
        try:
            env.close()
        except Exception:
            pass


generate.config_class = Geo3kConfig
