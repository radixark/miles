import asyncio
import copy
import logging
import uuid
from argparse import Namespace
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import numpy as np
from tqdm import tqdm

from miles.backends.sglang_utils.arguments import sglang_num_dp_ranks
from miles.backends.sglang_utils.sglang_config import request_settings
from miles.rollout.base_types import GenerateFnInput, RolloutFnEvalOutput, RolloutFnTrainOutput
from miles.rollout.filter_hub.base_types import MetricGatherer
from miles.rollout.filter_hub.common_filters import apply_aborted_filter, apply_preput_filters
from miles.rollout.generate_utils.rollout_topk_logprobs import (
    append_rollout_topk_logprobs,
    configure_rollout_topk_logprobs_request,
)
from miles.rollout.inference_rollout.compatibility import load_generate_function
from miles.rollout.inference_rollout.inference_rollout_common import stamp_sample_lineage
from miles.utils import dumper_utils
from miles.utils.async_utils import DynamicLimitSemaphore, run
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.data import Dataset
from miles.utils.eval_config import EvalDatasetConfig
from miles.utils.function_registry import load_function
from miles.utils.http_utils import get, post, router_worker_base_urls, wrap_ipv6
from miles.utils.lifecycle import TrajectoryLifecycle
from miles.utils.lora.utils import LORA_ADAPTER_NAME, lora_rollout_enabled
from miles.utils.media_refs import has_media, rollout_media_payload
from miles.utils.misc import SingletonMeta, call_agent_abort_hook
from miles.utils.processing_utils import (
    call_processor,
    encode_image_for_rollout_engine,
    extract_multimodal_train_inputs,
    load_processor,
    load_tokenizer,
)
from miles.utils.routed_experts import decode_routed_experts
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

from .generate_utils.generate_endpoint_utils import (
    adopt_expanded_prompt_ids,
    apply_sample_max_response_len,
    compute_routing_headers,
    get_indexer_topk_from_response,
    router_routes_by_key,
    token_space_request_fields,
    truncate_to_max_seq_len,
)
from .generate_utils.prefill_logprobs import recompute_samples_rollout_logprobs_via_prefill
from .generate_utils.sample_utils import reward_log_summary, sample_text_preview
from .generate_utils.sampling_mask import (
    append_sampling_metadata,
    configure_sampling_mask_request,
    should_return_sampling_mask,
)
from .rm_hub import async_rm, batched_async_rm

__all__ = ["generate_rollout", "get_model_url"]

logger = logging.getLogger(__name__)


def get_model_url(args: Namespace, model_name: str, endpoint: str = "/generate", *, strict: bool = False) -> str:
    """Return the router URL for a named model.

    Use this in custom rollout functions to route requests to a specific
    model when multiple models are deployed via ``--sglang-config``::

        url = get_model_url(args, "ref", "/generate")
        resp = await post(url, json=payload)

    Falls back to the default router if *model_name* is not found or
    ``sglang_model_routers`` is not set; with ``strict``, such a name raises
    ``NonRetryableError`` instead.
    """
    routers = args.sglang_model_routers or {}
    if model_name in routers:
        ip, port = routers[model_name]
        return f"http://{wrap_ipv6(ip)}:{port}{endpoint}"
    if strict:
        # NonRetryableError, so a reward function that builds its client cannot swallow a misnamed model.
        raise NonRetryableError(f"no router for model {model_name!r}; the run's models are {sorted(routers)}")
    return f"http://{args.sglang_router_ip}:{args.sglang_router_port}{endpoint}"


def model_entry(args: Namespace, model_name: str) -> dict[str, Any]:
    """``model_name``'s name, router URL and ``--sglang-config`` request settings, as plain JSON; an unknown name raises."""
    url = get_model_url(args, model_name, "", strict=True)
    # A reward function's own args, as in its tests, may carry no parsed --sglang-config.
    return {"name": model_name, "url": url, **request_settings(getattr(args, "sglang", None), model_name)}


def agent_models(args: Namespace) -> dict[str, dict[str, Any]]:
    """What an agent function gets as ``models``: ``model_entry`` of every model with a router."""
    # Rollout args built by hand, as in tests, may carry no router map; that means no models.
    return {name: model_entry(args, name) for name in getattr(args, "sglang_model_routers", None) or {}}


class GenerateState(metaclass=SingletonMeta):
    """
    The global state for the generation process.
    """

    def __init__(self, args: Namespace) -> None:
        # persistent state for the generation process
        self.args = args
        self.tokenizer = load_tokenizer(
            args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True
        )
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

        self.semaphore = DynamicLimitSemaphore(
            lambda: args.sglang_server_concurrency * max(args.inference_runtime_mut_state.engine_count, 1)
        )
        self.sampling_params: dict[str, Any] = dict(
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
            stop=args.rollout_stop,
            stop_token_ids=args.rollout_stop_token_ids,
            skip_special_tokens=args.rollout_skip_special_tokens,
            no_stop_trim=True,
            spaces_between_special_tokens=False,
        )

        if args.sglang.common_value("enable_deterministic_inference"):
            sampling_seed_base = args.rollout_seed
            self.group_sampling_seeds = [sampling_seed_base + i for i in range(args.n_samples_per_prompt)]

        # dp rank balancing
        self.dp_counts = [0] * sglang_num_dp_ranks(
            dp_size=args.sglang.actor_value("dp_size") or 1,
            attn_dp_size=args.sglang.actor_value("attn_dp_size") or 1,
        )
        self.dp_rank = 0

        self.reset()

    @classmethod
    def _validate_reuse(cls, instance: "GenerateState", args: Namespace) -> None:
        assert instance.args == args

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def reset(self) -> None:
        self.remaining_batch_size = 0
        self.pendings = set()
        self.aborted = False

    def submit_generate_tasks(self, samples: list[list[Sample]]) -> None:
        for group in samples:
            self.pendings.add(
                asyncio.create_task(
                    # submit a group of samples as a single task.
                    generate_and_rm_group(
                        self.args,
                        group,
                        sampling_params=self.sampling_params.copy(),
                        evaluation=False,
                    )
                )
            )
        self.remaining_batch_size += len(samples)


async def generate(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    *,
    evaluation: bool = False,
) -> Sample:
    """Generate using traditional SGLang router with token-based workflow"""
    if args.ci_test:
        assert isinstance(sample.prompt, str)

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    assert (
        sample.status == Sample.Status.PENDING or sample.status == Sample.Status.ABORTED
    ), f"Sample status is {sample.status}"

    token_space = args.multimodal_token_space_processing and has_media(sample.multimodal_inputs)
    if token_space:
        # Without --apply-chat-template the dataset keeps the raw messages, so render them here. SGLang
        # expands the media placeholders and the trainer builds the processor tensors.
        prompt = sample.prompt
        if not isinstance(prompt, str):
            prompt = state.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        prompt_ids = state.tokenizer.encode(prompt, add_special_tokens=False)
    elif state.processor and (
        isinstance(sample.prompt, (list, tuple))
        or (sample.multimodal_inputs and any(v is not None for v in sample.multimodal_inputs.values()))
    ):
        processor_output = call_processor(state.processor, sample.prompt, sample.multimodal_inputs)
        prompt_ids = processor_output["input_ids"][0]
        prompt_ids = (
            prompt_ids.tolist() if hasattr(prompt_ids, "tolist") else list(prompt_ids)
        )  # config-access-exempt: tokenizers may return tensors, arrays, or Python lists
        sample.multimodal_train_inputs = extract_multimodal_train_inputs(processor_output)
    else:
        prompt_ids = state.tokenizer.encode(sample.prompt, add_special_tokens=False)

    if len(sample.response) > 0:
        sampling_params["max_new_tokens"] -= (
            sample.response_length if token_space else len(sample.tokens) - len(prompt_ids)
        )

    assert (
        sampling_params["max_new_tokens"] >= 0
    ), f"max_new_tokens: {sampling_params['max_new_tokens']} should not be less than 0"
    if sampling_params["max_new_tokens"] == 0:
        sample.status = Sample.Status.TRUNCATED
        return sample

    return_sampling_mask = should_return_sampling_mask(args, sampling_params, evaluation=evaluation)

    # Prepare payload for sglang server
    payload = {
        "sampling_params": sampling_params,
        "return_logprob": True,
    }
    if return_sampling_mask:
        payload["return_sampling_mask"] = True
        configure_sampling_mask_request(payload)
    opd_top_k = args.opd_log_prob_top_k or 0
    opd_top_k_strategy = args.opd_top_k_strategy
    if args.use_opd and opd_top_k > 0 and opd_top_k_strategy != "only-teacher":
        payload["top_logprobs_num"] = opd_top_k
    if not evaluation:
        configure_rollout_topk_logprobs_request(args, payload)

    if (extra_key := sample.kv_cache_namespace) is not None:
        payload["extra_key"] = extra_key
    if sample.request_priority is not None:
        payload["priority"] = sample.request_priority
    if lora_rollout_enabled(args):
        payload["lora_path"] = LORA_ADAPTER_NAME

    if args.use_rollout_routing_replay:
        payload["return_routed_experts"] = True
    if args.use_rollout_indexer_replay:
        payload["return_indexer_topk"] = True

    if token_space:
        # Media references: SGLang loads the files itself and expands the placeholders.
        payload.update(rollout_media_payload(sample.multimodal_inputs))
    else:
        if sample.multimodal_inputs and sample.multimodal_inputs["images"]:
            image_data = sample.multimodal_inputs["images"]
            payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

        if sample.multimodal_inputs and sample.multimodal_inputs.get("audios"):
            import base64 as _b64

            payload["audio_data"] = [
                f"data:audio;base64,{_b64.b64encode(a).decode('ascii')}" for a in sample.multimodal_inputs["audios"]
            ]

    # Use existing tokens for multi-turn or tokenize the new prompt
    if len(sample.response) > 0:
        payload["input_ids"] = sample.tokens
    else:
        payload["input_ids"] = prompt_ids
        if not sample.tokens:  # Initialize sample.tokens for the first turn
            sample.tokens = prompt_ids
    if token_space:
        # A partial-rollout resume resends the tokens SGLang already expanded, so nothing is expanded again.
        payload.update(token_space_request_fields(len(sample.tokens) if len(sample.response) > 0 else 0))

    headers = compute_routing_headers(args, sample)

    output = await post(url, payload, headers=headers)
    adopt_expanded_prompt_ids(sample, payload, output)
    if args.use_opd and opd_top_k > 0 and opd_top_k_strategy != "only-teacher":
        output_top_logprobs = output.get("meta_info", {}).get("output_top_logprobs")
        if output_top_logprobs is not None:
            sample.metadata.setdefault("opd_student_top_logprobs", [])
            sample.metadata["opd_student_top_logprobs"].extend(output_top_logprobs)

    if "output_token_logprobs" in output["meta_info"]:
        new_response_tokens = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
        new_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
    else:
        new_response_tokens, new_response_log_probs = [], []

    if payload.get("return_sampling_mask", False):
        new_response_log_probs = append_sampling_metadata(
            sample,
            new_response_tokens,
            output["meta_info"],
            sampling_logprobs_mode=payload.get("sampling_logprobs_mode", "selected"),
        )

    # Update sample with tokens directly - avoiding re-tokenization
    sample.tokens = sample.tokens + new_response_tokens
    sample.response_length += len(new_response_tokens)
    sample.response += output["text"]
    if not evaluation:
        append_rollout_topk_logprobs(
            sample,
            output["meta_info"],
            args.rollout_top_logprobs_num,
            sampling_logprobs_mode=payload.get("sampling_logprobs_mode", "selected"),
        )

    # When partial rollout and masking off policy is enabled, update the loss mask
    if sample.loss_mask is not None:
        assert args.partial_rollout and args.mask_offpolicy_in_partial_rollout
        sample.loss_mask += [1] * len(new_response_tokens)

    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += new_response_log_probs

    if "routed_experts" in output["meta_info"]:
        sample.rollout_routed_experts = decode_routed_experts(
            output["meta_info"]["routed_experts"],
            num_tokens=int(output["meta_info"]["prompt_tokens"]) + len(new_response_tokens) - 1,
            num_layers=args.num_layers,
            allow_extra_tail_row=True,
        )
    if "indexer_topk" in output["meta_info"]:
        sample.rollout_indexer_topk = get_indexer_topk_from_response(args, output, sample)

    sample.update_from_meta_info(args, output["meta_info"])
    if token_space:
        # max_new_tokens was budgeted from the unexpanded prompt; the expansion can carry the sample past the limit.
        truncate_to_max_seq_len(args, sample, state.tokenizer)

    return sample


async def generate_and_rm(
    args: Namespace,
    sample: Sample | list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    input_sample_index = sample.index

    # mask previous off-policy generation for partial rollout
    if args.partial_rollout and args.mask_offpolicy_in_partial_rollout and sample.response_length > 0:
        sample.loss_mask = [0] * sample.response_length

    # For samples with existing response, check if they're complete
    if sample.status == Sample.Status.COMPLETED or sample.status == Sample.Status.TRUNCATED:
        assert sample.response is not None
        if not args.group_rm:
            assert sample.reward is not None
        return sample

    state = GenerateState(args)
    sampling_params = apply_sample_max_response_len(sampling_params, sample)

    # dashboard lifecycle probe (design §18.3): the semaphore wait IS the
    # queue; attempt_end fires once generation is over, before reward
    sink = None if evaluation else TrajectoryLifecycle().sink
    if sink is not None:
        sink.attempt_start(sample)

    # generate
    async with state.semaphore:
        if state.aborted:
            sample.status = Sample.Status.ABORTED
            if sink is not None:
                sink.attempt_end(sample)
            return sample
        if sink is not None:
            sink.gen_start(sample)

        with state.dp_rank_context() as _:
            # Check sample.generate_function_path for per-sample custom_generate_function_path (e.g., from eval dataset config)
            custom_func_path = sample.generate_function_path or args.custom_generate_function_path

            generate_fn = load_generate_function(custom_func_path) if custom_func_path else None
            if generate_fn is not None:
                output = await generate_fn(
                    GenerateFnInput(state=state, sample=sample, sampling_params=sampling_params, evaluation=evaluation)
                )
                sample = output.samples
            else:
                sample = await generate(args, sample, sampling_params, evaluation=evaluation)
            if not evaluation:
                stamp_sample_lineage(sample, source_sample_index=input_sample_index)

    if sink is not None:
        sink.attempt_end(sample)

    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return sample

    # multi samples
    if isinstance(sample, list):
        samples = sample
        if any([sample.status == Sample.Status.ABORTED for sample in samples]):
            return samples

        # for multi agent system, the reward of some sample is calculated during generation.
        samples_need_reward = [sample for sample in samples if sample.reward is None]
        rewards = await batched_async_rm(args, samples_need_reward)
        for sample, reward in zip(samples_need_reward, rewards, strict=False):
            sample.reward = reward
        return samples
    else:
        if sample.status == Sample.Status.ABORTED:
            return sample
        # for multi-turn environment, a reward could be assigned to the agent.
        if sample.reward is None:
            sample.reward = await async_rm(args, sample)

    return sample


async def generate_and_rm_group(
    args: Namespace, group: list[Sample], sampling_params: dict[str, Any], evaluation: bool = False
) -> list[Sample]:
    state = GenerateState(args)

    if state.aborted:
        return group

    # Generate a unique routing_key for each sample in the group (routing-key policies only)
    if router_routes_by_key(args):
        for sample in group:
            if sample.routing_key is None:
                sample.routing_key = str(uuid.uuid4())

    tasks = []
    for idx, sample in enumerate(group):
        current_sampling_params = sampling_params.copy()
        if args.sglang.common_value("enable_deterministic_inference"):
            seed = state.group_sampling_seeds[idx]
            current_sampling_params["sampling_seed"] = seed
        tasks.append(
            asyncio.create_task(generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation))
        )

    group = await asyncio.gather(*tasks)

    # for the rm that need the whole group, we will do the rm here; a group the aborted filter drops is not scored
    if not state.aborted and args.group_rm and apply_aborted_filter(args, group).keep:
        rewards = await batched_async_rm(args, group)
        for sample, reward in zip(group, rewards, strict=False):
            sample.reward = reward

    return group


async def abort(args: Namespace, rollout_id: int) -> list[list[Sample]]:
    aborted_samples = []

    state = GenerateState(args)
    assert not state.aborted
    state.aborted = True

    response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/workers")
    urls = router_worker_base_urls([worker["url"] for worker in response["workers"]])

    logger.info(f"Abort request for {urls}")
    abort_tasks = [post(f"{url}/abort_request", {"abort_all": True}) for url in urls]
    abort_results = await asyncio.gather(*abort_tasks, return_exceptions=True)
    for url, result in zip(urls, abort_results, strict=True):
        if isinstance(result, Exception):
            logger.warning(f"Failed to abort worker at {url}: {result}")

    # Let the agent integration tear down its in-flight trials so they stop hitting
    # SGLang, instead of running on until their own max_seq_len / timeout.
    await call_agent_abort_hook(args)

    # make sure all the pending tasks are finished
    count = 0
    while state.pendings:
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)

        if not args.partial_rollout:
            if args.enable_sample_ownership_checker:
                groups = [task.result() for task in done]
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=groups, after=[], reason="aborted")
            continue

        # for partial rollout, collect the partial samples into the data buffer
        for task in done:
            group = task.result()
            for sample in group:
                if sample.response and "start_rollout_id" not in sample.metadata:
                    sample.metadata["start_rollout_id"] = rollout_id
            aborted_samples.append(group)
            count += len(group)

    if args.partial_rollout:
        logger.info(f"Collected {count} partial samples into the data buffer")

    return aborted_samples


async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Callable[[int], list[list[Sample]]]
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: any partial groups collected during abort when partial_rollout is enabled
    """
    assert args.rollout_global_dataset

    await dumper_utils.configure_sglang(args)

    state = GenerateState(args)

    # instantiate data filters
    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )

    metric_gatherer = MetricGatherer()

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    data = []
    all_data = []
    do_print = True
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Rollout generation")
    while len(data) < target_data_size:
        while state.remaining_batch_size < target_data_size:
            # get samples from the buffer and submit the generation requests.
            samples = data_source(args.over_sampling_batch_size)
            state.submit_generate_tasks(samples)

        # wait for the generation to finish
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            group: list[Sample] = task.result()

            if do_print:
                sample = group[0][0] if isinstance(group[0], list) else group[0]
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            assert len(group) == args.n_samples_per_prompt
            all_data.append(group)
            filter_output = apply_preput_filters(args, dynamic_filter, group, metric_gatherer=metric_gatherer)
            if not filter_output.keep:
                metric_gatherer.on_dynamic_filter_drop(reason=filter_output.reason)
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason="dynamic_filter")
                state.remaining_batch_size -= 1
                continue

            # add the samples to the data
            # NOTE: here we have not stored all the unused samples back to the data buffer.
            if len(data) < target_data_size:
                data.append(group)
                pbar.update(args.n_samples_per_prompt)
            else:
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason="oversampling")

    pbar.close()
    sample = data[-1][0][0] if isinstance(data[-1][0], list) else data[-1][0]
    logger.info(
        "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
        sample_text_preview(sample),
        str(sample.label)[:100],
        reward_log_summary(sample.reward),
    )

    # there are still some unfinished requests, abort them
    aborted_samples = await abort(args, rollout_id)

    assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    data = sorted(data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
    all_samples = sorted(
        all_data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
    )

    # reset the global state to prevent effects on the next rollout or eval.
    state.reset()
    before_filter = SampleOwnershipRecorder.flatten_samples(data)
    if (x := args.rollout_sample_filter_path) is not None:
        filter_func = load_function(x)
        filter_func(args, data)
    SampleOwnershipRecorder.log_dropped_groups(
        args=args, before=before_filter, after=data, reason="rollout_sample_filter"
    )

    # There can be circumstances where users want to process all samples including filtered ones.
    if (x := args.rollout_all_samples_process_path) is not None:
        process_func = load_function(x)
        process_func(args, all_samples, data_source)

    await recompute_samples_rollout_logprobs_via_prefill(
        args,
        [sample for group in data for sample in group],
        url=get_model_url(args, "default"),
        sampling_params=state.sampling_params,
    )

    return RolloutFnTrainOutput(samples=data, metrics=metric_gatherer.collect()), aborted_samples


EVAL_PROMPT_DATASET = {}


async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[dict[str, dict[str, list[Any]]], list[list[Sample]]]:
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    coros = []
    for dataset_cfg in args.eval_datasets or []:
        coros.append(eval_rollout_single_dataset(args, rollout_id, dataset_cfg))
    results_list = await asyncio.gather(*coros)
    results = {}
    for r in results_list:
        results.update(r)
    return RolloutFnEvalOutput(data=results), []


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_cfg: EvalDatasetConfig
) -> dict[str, dict[str, list[Any]]]:
    """An example to implement the eval_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_cfg: configuration of the dataset
    """
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    global EVAL_PROMPT_DATASET

    cache_key = dataset_cfg.cache_key + (args.hf_checkpoint, args.apply_chat_template, args.chat_template_path)
    if cache_key not in EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(
            args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True
        )
        processor = (
            None
            if args.multimodal_token_space_processing
            else load_processor(args.hf_checkpoint, trust_remote_code=True)
        )
        EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=args.multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            media_dir=args.shared_media_dir,
            inline_media=args.inline_media,
            token_space_processing=args.multimodal_token_space_processing,
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]

    base_sampling_params = dict(
        temperature=dataset_cfg.temperature,
        top_p=dataset_cfg.top_p,
        top_k=dataset_cfg.top_k,
        max_new_tokens=dataset_cfg.max_response_len,
        stop=args.rollout_stop,
        stop_token_ids=args.rollout_stop_token_ids,
        skip_special_tokens=args.rollout_skip_special_tokens,
        no_stop_trim=True,
        spaces_between_special_tokens=False,
    )

    tasks = []
    # do multiple samples for eval prompts
    sample_index = 0
    for _i, prompt_sample in enumerate(dataset.samples):
        for j in range(dataset_cfg.n_samples_per_eval_prompt):
            # use the same prompt for multiple samples
            sample = copy.deepcopy(prompt_sample)
            sample.index = sample_index
            sample_index += 1
            sample.metadata = dataset_cfg.inject_metadata(sample.metadata)
            sample.reward_spec = dataset_cfg.reward_spec
            sample.generate_function_path = x.path if (x := dataset_cfg.custom_generate_function_path) else None
            if router_routes_by_key(args):
                sample.routing_key = str(uuid.uuid4())
            sampling_params = base_sampling_params
            if args.sglang.common_value("enable_deterministic_inference"):
                sampling_params = base_sampling_params.copy()
                sampling_params["sampling_seed"] = args.rollout_seed + j
            tasks.append(
                asyncio.create_task(
                    generate_and_rm(
                        args,
                        sample,
                        sampling_params=sampling_params,
                        evaluation=True,
                    )
                )
            )

    data = []
    do_print = True
    pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_cfg.name}", disable=not do_print)
    for coro in asyncio.as_completed(tasks):
        sample = await coro
        if do_print:
            logged_sample = sample[0] if isinstance(sample, list) else sample
            logger.info(
                "eval_rollout_single_dataset example data: "
                f"{[str(logged_sample.prompt) + logged_sample.response]} "
                f"reward={logged_sample.reward}"
            )
            do_print = False
        if isinstance(sample, list):
            data.extend(sample)
        else:
            data.append(sample)
        pbar.update(1)
    pbar.close()

    data.sort(key=lambda sample: sample.index)

    reward_key = args.eval_reward_key or args.reward_key
    return {
        dataset_cfg.name: {
            "rewards": [sample.reward if not reward_key else sample.reward[reward_key] for sample in data],
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in data],
            "samples": data,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_buffer: the data buffer to store the generated samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        list[list[Sample]]: a list of list of samples generated by the rollout
    """
    assert args.rollout_global_dataset
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output, aborted_samples = run(generate_rollout_async(args, rollout_id, data_source.get_samples))
    if aborted_samples:
        data_source.add_samples(aborted_samples)
    return output
