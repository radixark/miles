import asyncio
import logging
from argparse import Namespace
from collections.abc import Callable

from tqdm import tqdm

from miles.ray.specs.inference import inference_controller_worker_name

from miles.rollout.base_types import RolloutFnTrainOutput, stamp_kv_cache_namespace
from miles.rollout.filter_hub.base_types import MetricGatherer
from miles.rollout.filter_hub.common_filters import apply_preput_filters
from miles.rollout.generate_utils.prefill_logprobs import recompute_samples_rollout_logprobs_via_prefill
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils import dumper_utils
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.http_utils import get, post, router_worker_base_urls
from miles.utils.misc import as_completed_async, call_agent_abort_hook
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


async def abort(state: GenerateState, pendings: set, rollout_id: int) -> list[list[Sample]]:
    args = state.args

    assert not state.aborted
    state.aborted = True

    # The controller owns the engine addresses and credentials for each model.
    provider = state.inference_controller_provider
    if args.dynamo_config is not None and provider is None:
        raise ValueError("Dynamo abort requires the inference-controller provider")
    if provider is not None:
        # Match the router actually used by generation, which may differ from the trainer model.
        if args.sglang_model_routers is None:
            raise ValueError("Rollout abort requires resolved per-model routers")
        router = (args.sglang_router_ip, args.sglang_router_port)
        model_ids = [name for name, address in args.sglang_model_routers.items() if address == router]
        if len(model_ids) != 1:
            raise ValueError(f"Rollout abort requires one model for rollout router {router!r}; got {model_ids}")
        model_id = model_ids[0]
        try:
            await provider.get_handle(inference_controller_worker_name()).abort_model(model_id=model_id)
        except ValueError:
            raise
        except Exception as error:
            logger.warning(f"Failed to abort inference model {model_id!r}: {error}")
        urls = []
    else:
        urls = await get_worker_urls(args)
    logger.info(f"Abort request for {urls}")
    results = await asyncio.gather(
        *[post(f"{url}/abort_request", {"abort_all": True}) for url in urls], return_exceptions=True
    )
    for url, result in zip(urls, results, strict=True):
        if isinstance(result, Exception):
            logger.warning(f"Failed to abort worker at {url}: {result}")

    # Let the agent integration tear down its in-flight trials so they stop hitting
    # SGLang, instead of running on until their own max_seq_len / timeout.
    await call_agent_abort_hook(args)

    # make sure all the pending tasks are finished
    aborted_samples = []
    async for group in as_completed_async(pendings):
        if not args.partial_rollout:
            record_dropped_samples(group)
            SampleOwnershipRecorder.log_dropped_samples(
                args=args,
                samples=[sample for item in group for sample in (item if isinstance(item, list) else [item])],
                reason="aborted",
            )
            continue

        # for partial rollout, collect the partial samples into the data buffer
        for sample in group:
            if sample.response and "start_rollout_id" not in sample.metadata:
                sample.metadata["start_rollout_id"] = rollout_id
        aborted_samples.append(group)

    if args.partial_rollout:
        logger.info(f"Collected {sum(len(x) for x in aborted_samples)} partial samples into the data buffer")

    return aborted_samples


async def get_worker_urls(args: Namespace):
    response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/workers")
    return router_worker_base_urls([worker["url"] for worker in response["workers"]])


def submit_generate_tasks(
    state: GenerateState,
    samples: list[list[Sample]],
    sample_done_callback: Callable[[], None] | None = None,
):
    return [
        asyncio.create_task(
            # submit a group of samples as a single task.
            generate_and_rm_group(
                state,
                group,
                sampling_params=state.sampling_params.copy(),
                evaluation=False,
                sample_done_callback=sample_done_callback,
            )
        )
        for group in samples
    ]


def _keep_lowest_index_groups(
    args: Namespace, data: list[list[Sample]], *, target_data_size: int
) -> list[list[Sample]]:
    """The `target_data_size` passing groups with the lowest sample indices; the rest are over-sampling drops."""
    data = sorted(data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
    for group in data[target_data_size:]:
        record_dropped_samples(group)
        SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason="oversampling")
    return data[:target_data_size]


async def generate_rollout_async(
    state: GenerateState,
    rollout_id: int,
    data_source: Callable[[int], list[list[Sample]]],
    *,
    kv_cache_namespace: str | None = None,
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    args = state.args
    assert args.rollout_global_dataset

    await dumper_utils.configure_sglang(args)

    # instantiate data filters
    dynamic_filter = load_function(args.dynamic_sampling_filter_path)

    metric_gatherer = MetricGatherer()

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    # default to group level submission for sync/one-step async rollout
    scheduler = make_submission_scheduler(args, default="group")

    # With deterministic inference every sample is a pure function of (weights, prompt, seed), but with over-sampling
    # the *set* of kept groups would still depend on completion order (first passing groups win). Under deterministic
    # inference, wait for every submitted group and keep the passing groups with the lowest indices instead, so the kept
    # set depends only on the data. This trades the early stop of over-sampling for reproducibility; with --partial-rollout
    # it also leaves nothing to abort and resume, since the resumed samples would depend on when the abort happened.
    deterministic_selection = bool(args.sglang.common_value("enable_deterministic_inference"))

    pendings = set()
    data = []
    all_data = []
    do_print = True
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Rollout generation")
    while len(data) < target_data_size:
        while scheduler.has_capacity(pending_groups=len(pendings), group_budget=target_data_size - len(data)):
            # get samples from the buffer and submit the generation requests.
            samples = data_source(args.over_sampling_batch_size)
            stamp_kv_cache_namespace(samples, namespace=kv_cache_namespace)
            scheduler.on_submit(samples)
            pendings.update(submit_generate_tasks(state, samples, scheduler.sample_done_callback))

        # wait for the generation to finish
        logger.debug(f"[rollout] Waiting on {len(pendings)} pending tasks, data={len(data)}/{target_data_size}")
        if deterministic_selection:
            # every submitted group, so the next submission depends only on the data
            done, pendings = await asyncio.wait(pendings)
        else:
            done, pendings = await scheduler.wait_for_progress(pendings)
        logger.debug(f"[rollout] asyncio.wait returned: {len(done)} done, {len(pendings)} pending")
        for task in done:
            try:
                group: list[Sample] = task.result()
            except NonRetryableError:
                # A broken contract fails every later group the same way; stop instead of spinning.
                raise
            except Exception as e:
                logger.error(f"[rollout] Task raised exception: {e!r}", exc_info=True)
                continue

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
                record_dropped_samples(group)
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason="dynamic_filter")
                continue

            # add the samples to the data
            # NOTE: here we have not stored all the unused samples back to the data buffer.
            if deterministic_selection or len(data) < target_data_size:
                data.append(group)
                pbar.update(args.n_samples_per_prompt)
            else:
                record_dropped_samples(group)
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason="oversampling")

    if deterministic_selection:
        if args.partial_rollout and len(data) > target_data_size:
            # Every submitted group ran to the end, so nothing is left to abort and resume: reproducibility wins over
            # partial rollout, whose resumed samples would depend on when the abort happened.
            logger.info(
                f"[rollout] Deterministic inference: {len(data) - target_data_size} over-sampled group(s) ran to the "
                "end and are dropped; --partial-rollout has nothing to resume"
            )
        data = _keep_lowest_index_groups(args, data, target_data_size=target_data_size)

    pbar.close()
    sample = data[-1][0][0] if isinstance(data[-1][0], list) else data[-1][0]
    logger.info(
        "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
        sample_text_preview(sample),
        str(sample.label)[:100],
        reward_log_summary(sample.reward),
    )

    # there are still some unfinished requests, abort them
    aborted_samples = await abort(state, pendings, rollout_id)

    assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    data = sorted(data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
    all_samples = sorted(
        all_data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
    )

    # reset the global state to prevent effects on the next rollout or eval.
    state.reset()

    before_filter = SampleOwnershipRecorder.flatten_samples(data)
    if f := load_function(args.rollout_sample_filter_path):
        f(args, data)
    kept = {id(sample) for sample in SampleOwnershipRecorder.flatten_samples(data)}
    record_dropped_samples(sample for sample in before_filter if id(sample) not in kept)
    SampleOwnershipRecorder.log_dropped_groups(
        args=args, before=before_filter, after=data, reason="rollout_sample_filter"
    )
    # There can be circumstances where users want to process all samples including filtered ones.
    if f := load_function(args.rollout_all_samples_process_path):
        f(args, all_samples, data_source)

    await recompute_samples_rollout_logprobs_via_prefill(
        args,
        [sample for group in data for sample in group],
        url=f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate",
        sampling_params=state.sampling_params,
    )

    return RolloutFnTrainOutput(samples=data, metrics=metric_gatherer.collect()), aborted_samples
