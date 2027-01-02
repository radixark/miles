import asyncio
import logging
import uuid
from argparse import Namespace
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any

from miles.rollout.base_types import (
    BaseRolloutFn,
    GenerateFnInput,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    compute_kv_cache_namespace,
)
from miles.rollout.generate_hub.single_turn import generate
from miles.rollout.generate_utils.generate_endpoint_utils import apply_sample_max_response_len, router_routes_by_key
from miles.rollout.inference_rollout.compatibility import load_generate_function
from miles.rollout.rm_hub import async_rm, batched_async_rm
from miles.utils.async_utils import DynamicLimitSemaphore
from miles.utils.function_registry import load_function
from miles.utils.lifecycle import TrajectoryLifecycle
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.processing_utils import load_processor, load_tokenizer
from miles.utils.types import Sample, SampleLineage

logger = logging.getLogger(__name__)


class SampleAborted(Exception):
    """Ends a sample the rollout's abort made pointless: miles returns it with ``Sample.Status.ABORTED``."""


class GenerateState:
    def __init__(self, args: Namespace) -> None:
        # persistent state for the generation process
        self.args = args
        self.inference_controller_provider = None
        self.tokenizer = load_tokenizer(
            args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True
        )
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

        self.generate_fn_semaphore = DynamicLimitSemaphore(
            lambda: args.sglang_server_concurrency * max(args.inference_runtime_mut_state.engine_count, 1)
        )
        self.sampling_params: dict[str, Any] = compute_sampling_params(
            args,
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
        )

        self.generate_function = load_generate_function(args.custom_generate_function_path) or generate
        self.sample_generate_functions: dict[str, Any] = {}
        self.sample_context = load_function(args.custom_sample_context_path)

        self.reset()

    def generate_function_for(self, path: str | None):
        """The generate function a sample names, built once per path like the flag's; else the run-wide one."""
        if path is None:
            return self.generate_function
        if path not in self.sample_generate_functions:
            self.sample_generate_functions[path] = load_generate_function(path) or self.generate_function
        return self.sample_generate_functions[path]

    def reset(self) -> None:
        self.aborted = False

    @property
    def aborted(self) -> bool:
        return self._aborted.is_set()

    @aborted.setter
    def aborted(self, aborted: bool) -> None:
        if aborted:
            self._aborted.set()
        else:
            # A new event rather than a cleared one: nothing waits across a reset, and an event stays
            # bound to the loop its waiters ran on.
            self._aborted = asyncio.Event()

    async def wait_aborted(self) -> None:
        """Return once the rollout is aborted, for code that would otherwise poll ``aborted``."""
        await self._aborted.wait()

    @asynccontextmanager
    async def cancel_on_abort(self) -> AsyncIterator[None]:
        """Cancel the code inside once the rollout aborts, and end it with :class:`SampleAborted`.

        As ``asyncio.timeout`` does with its deadline: only the cancellation this scope sent becomes
        ``SampleAborted``. One the task received from anyone else stays a ``CancelledError``.
        """
        task = asyncio.current_task()
        assert task is not None
        canceller = asyncio.ensure_future(self._cancel_once_aborted(task))
        try:
            yield
        except asyncio.CancelledError:
            sent_by_this_scope = canceller.done() and not canceller.cancelled()
            if sent_by_this_scope and task.uncancel() == 0:
                raise SampleAborted from None
            raise
        finally:
            canceller.cancel()

    async def _cancel_once_aborted(self, task: asyncio.Task[Any]) -> None:
        await self.wait_aborted()
        task.cancel()


async def run_sample(
    state: GenerateState, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False
) -> Sample | list[Sample]:
    """Generate and grade one sample, inside ``--custom-sample-context-path``'s context when one is set."""
    try:
        if state.sample_context is None:
            return await generate_and_rm(state, sample, sampling_params, evaluation=evaluation)
        async with state.sample_context(state, sample, evaluation):
            return await generate_and_rm(state, sample, sampling_params, evaluation=evaluation)
    except SampleAborted:
        # It ends as any other aborted sample, not as a failure of its group.
        sample.status = Sample.Status.ABORTED
        return sample


async def generate_and_rm(
    state: GenerateState,
    sample: Sample | list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    args = state.args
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

    sampling_params = apply_sample_max_response_len(sampling_params, sample)

    # dashboard lifecycle probe: the semaphore wait is the queue; attempt_end fires before reward
    sink = None if evaluation else TrajectoryLifecycle().sink
    if sink is not None:
        sink.attempt_start(sample)

    # generate
    log_prefix = f"[sample={sample.index}]"
    logger.debug(f"{log_prefix} Waiting for semaphore...")
    try:
        async with state.generate_fn_semaphore:
            if state.aborted:
                sample.status = Sample.Status.ABORTED
                return sample

            logger.debug(f"{log_prefix} Acquired semaphore, calling generate_function")
            if sink is not None:
                sink.gen_start(sample)
            # per-sample override, e.g. an eval dataset naming its own generate function
            generate_fn = state.generate_function_for(sample.generate_function_path)
            output = await generate_fn(
                GenerateFnInput(
                    state=state,
                    sample=sample,
                    sampling_params=deepcopy(sampling_params),
                    evaluation=evaluation,
                )
            )
            sample = output.samples
            if not evaluation:
                stamp_sample_lineage(sample, source_sample_index=input_sample_index)
            logger.debug(f"{log_prefix} generate_function returned")
    finally:
        if sink is not None:
            sink.attempt_end(sample)

    # TODO change to `if not args.group_rm: do reward model` for more clarity after the refactor below
    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return sample

    # TODO: unify the two branches into one if we decide to use list as output type
    # multi samples
    try:
        if isinstance(sample, list):
            samples = sample
            if any([sample.status == Sample.Status.ABORTED for sample in samples]):
                return samples

            # for multi agent system, the reward of some sample is calculated during generation.
            samples_need_reward = [sample for sample in samples if sample.reward is None]
            await batched_async_rm(args, samples_need_reward, inplace_set_reward_field=True)
            return samples
        else:
            if sample.status == Sample.Status.ABORTED:
                return sample
            # for multi-turn environment, a reward could be assigned to the agent.
            if sample.reward is None:
                sample.reward = await async_rm(args, sample)
    except BaseException:
        # A generate function may return new samples; once their reward fails, nothing else holds their refs.
        record_dropped_samples([sample])
        raise

    logger.debug(f"{log_prefix} generate_and_rm complete")
    return sample


async def generate_and_rm_group(
    state: GenerateState,
    group: list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
    sample_done_callback: Callable[[], None] | None = None,
) -> list[Sample]:
    args = state.args

    if state.aborted:
        return group

    if router_routes_by_key(args):
        for sample in group:
            if sample.routing_key is None:
                sample.routing_key = str(uuid.uuid4())

    log_prefix = f"[group indices={[s.index for s in group]}]"
    logger.debug(f"{log_prefix} Starting group with {len(group)} samples")
    tasks = []
    for idx, sample in enumerate(group):
        current_sampling_params = sampling_params.copy()
        if args.sglang.common_value("enable_deterministic_inference"):
            current_sampling_params["sampling_seed"] = args.rollout_seed + idx
        task = asyncio.create_task(run_sample(state, sample, current_sampling_params, evaluation=evaluation))
        if sample_done_callback is not None:
            # fires on success, exception, and cancellation, so in-flight accounting is conserved
            task.add_done_callback(lambda _task: sample_done_callback())
        tasks.append(task)

    try:
        group = await asyncio.gather(*tasks)
        logger.debug(f"{log_prefix} [group] All {len(group)} samples completed")
        if state.aborted:
            return group

        if args.group_rm:
            await batched_async_rm(args, group, inplace_set_reward_field=True)
    except BaseException:
        # cancel siblings and let them settle: the group returns only after every
        # sample task is done, so no orphan generation or in-flight credit outlives it
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        finished = [task.result() for task in tasks if not task.cancelled() and task.exception() is None]
        # A failed group reaches no drop site: hand over the refs its samples hold, filled in place or returned.
        record_dropped_samples([group, finished])
        raise

    return group


def compute_sampling_params(
    args,
    *,
    # after unifying configuration, this can be further refactored
    temperature,
    top_p,
    top_k,
    max_new_tokens,
):
    return dict(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        stop=args.rollout_stop,
        stop_token_ids=args.rollout_stop_token_ids,
        skip_special_tokens=args.rollout_skip_special_tokens,
        no_stop_trim=True,
        spaces_between_special_tokens=False,
    )


class InferenceRolloutFn(BaseRolloutFn):
    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        self.data_source = input.data_source
        self.state = GenerateState(input.args)
        self.state.inference_controller_provider = input.inference_controller_provider
        self.eval_prompt_dataset_cache = {}

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        if input.evaluation:
            return await self._call_eval(input)
        return await self._call_train(input)

    async def _call_train(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        from miles.rollout.inference_rollout.inference_rollout_train import generate_rollout_async

        output, aborted_samples = await generate_rollout_async(
            self.state,
            input.rollout_id,
            self.data_source.get_samples,
            kv_cache_namespace=compute_kv_cache_namespace(self.state.args, input),
        )
        if aborted_samples:
            self.data_source.add_samples(aborted_samples)
        return output

    async def _call_eval(self, input: RolloutFnEvalInput) -> RolloutFnEvalOutput:
        # Local: inference_rollout_eval imports GenerateState from this module.
        from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets

        state = input.generate_state or self.state
        results = await run_eval_datasets(
            state,
            self.eval_prompt_dataset_cache,
            kv_cache_namespace=compute_kv_cache_namespace(state.args, input),
        )
        return RolloutFnEvalOutput(data=results)


def stamp_sample_lineage(output: Sample | list[Sample], *, source_sample_index: int) -> None:
    samples = output if isinstance(output, list) else [output]
    assert source_sample_index is not None, "Sample lineage requires a source sample index"
    for output_index, sample in enumerate(samples):
        sample.lineage = SampleLineage(
            source_sample_index=source_sample_index, output_index=output_index, output_count=len(samples)
        )
