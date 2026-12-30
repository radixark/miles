import asyncio
import logging
import time

from miles.backends.training_utils.weight_update.protocol import create_weight_update_coordinator
from miles.ray.checkpointer import CheckpointerContext, create_checkpointer
from miles.ray.placement_group import (
    PendingWeightUpdate,
    create_components,
    create_trainer_handles,
    maybe_start_api_server,
    start_update_weights,
)
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.specs.train import compute_trainer_configs
from miles.utils.arguments import validate_async_off_policy_correction
from miles.utils.async_utils import Disposer, eager_create_task, with_disposer
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.metric_utils import compute_rollout_step, namespace_metrics
from miles.utils.misc import should_run_periodic_action
from miles.utils.orchestration_utils import (
    OrchestratorStartupInfo,
    init_orchestration_script,
    parse_orchestrator_startup_info,
)
from miles.utils.tracking_utils import tracking

logger = logging.getLogger(__name__)


def _log_background_weight_update_metrics(
    args,
    *,
    pending_rollout_id: int,
    start_s: float,
    try_get_s: float,
    settle_wait_s: float,
    try_get_hit: bool | None,
    try_get_hits: int,
    try_get_attempts: int,
) -> None:
    exposed_s = start_s + try_get_s + settle_wait_s
    metrics: dict[str, float] = {
        "perf/background_weight_update_start_time": start_s,
        "perf/background_weight_update_settle_wait_time": settle_wait_s,
        "perf/background_weight_update_exposed_time": exposed_s,
    }
    suffix = ""
    if try_get_hit is not None:
        metrics["perf/pending_try_get_time"] = try_get_s
        metrics["rollout/fully_async/pending_try_get_hit"] = 1.0 if try_get_hit else 0.0
        metrics["rollout/fully_async/pending_try_get_hit_rate"] = try_get_hits / try_get_attempts
        suffix = (
            f" try_get={'hit' if try_get_hit else 'miss'} "
            f"try_get_time={try_get_s:.3f}s hit_rate={try_get_hits}/{try_get_attempts}"
        )
    logger.info(
        "Settled background weight update for rollout_id=%d (start=%.3fs settle_wait=%.3fs exposed=%.3fs%s)",
        pending_rollout_id,
        start_s,
        settle_wait_s,
        exposed_s,
        suffix,
    )
    try:
        log_dict, step_key = namespace_metrics(
            metrics,
            trainer_model_id=None,
            step_name="rollout/step",
            step=compute_rollout_step(args, pending_rollout_id),
        )
        tracking.log(args, log_dict, step_key=step_key)
    except Exception:
        logger.warning("Failed to log background weight update metrics", exc_info=True)


# The framework supports other asynchronous approaches such as fully async (see miles/rollout/fully_async_rollout.py).
async def train(startup_info: OrchestratorStartupInfo, *, disposer: Disposer):
    args = startup_info.args
    assert not args.colocate or args.fully_async, "Colocation is only supported for async training with --fully-async."
    validate_async_off_policy_correction(args)
    capability = init_orchestration_script(startup_info, disposer=disposer)
    trainer_handles = create_trainer_handles(
        args, trainer_configs=compute_trainer_configs(args), capability=capability
    )

    # the rollout manager, with sglang engines inside, and the actor and critic models
    components, actor_model, critic_model = await create_components(
        args, capability=capability, trainer_handles=trainer_handles, disposer=disposer
    )
    inference_controller, rollout_executor, num_rollout_per_epoch = components

    disposer.add(
        maybe_start_api_server(
            args,
            trainer_models={"actor": actor_model},
            inference_controller=inference_controller,
            capability=capability,
        )
    )
    disposer.add(rollout_executor)
    weight_update_coordinator = create_weight_update_coordinator(args)
    if weight_update_coordinator is not None:
        disposer.add(weight_update_coordinator.close)
    coordinator_kwargs = {"coordinator": weight_update_coordinator} if weight_update_coordinator is not None else {}
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    pending_weight_update: PendingWeightUpdate | None = await start_update_weights(
        args, actor_model, rollout_executor, inference_controller, **coordinator_kwargs
    )
    if pending_weight_update is not None:
        await pending_weight_update.settle()
        pending_weight_update = None

    if args.check_weight_update_equal:
        await inference_controller.check_weights(
            action="compare",
            allow_quant_error=args.check_weight_update_allow_quant_error,
            selector=args.check_weight_update_selector,
            skip_list=args.check_weight_update_skip_list,
        )

    if args.offload_rollout:
        await inference_controller.onload_kv()

    eval_dispatcher = EvalDispatcher(args, actor_model, rollout_executor)
    disposer.add(eval_dispatcher.drain)

    if args.eval_interval is not None and args.start_rollout_id == 0 and not args.skip_eval_before_train:
        await inference_controller.prepare_eval()
        await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)

    # The executor answers a release only when its event loop gets to it, which under a fully-async producer
    # with thousands of streams in flight can take tens of seconds; nothing after the training step reads the
    # released objects, so the call runs in the background and the step moves on to the weight update. One
    # release is outstanding at most: the next step's is issued only after this one has landed.
    pending_release: asyncio.Task | None = None

    async def release_rollout(rollout_id: int) -> None:
        await rollout_executor.release(rollout_id)

    async def settle_release() -> None:
        nonlocal pending_release
        if pending_release is not None:
            try:
                await asyncio.shield(pending_release)
            finally:
                if pending_release.done():
                    pending_release = None

    # on every exit path the outstanding release lands before the executor's final audit and disposal
    disposer.add(settle_release)

    pending_start_s = 0.0
    pending_try_get_s = 0.0
    pending_try_get_hit: bool | None = None
    deferred_prepare_rollout_id: int | None = None
    try_get_attempts = 0
    try_get_hits = 0

    async def settle_weight_update(*, resume_rollout: bool = True) -> None:
        nonlocal pending_weight_update, pending_start_s, pending_try_get_s
        nonlocal pending_try_get_hit, deferred_prepare_rollout_id
        if pending_weight_update is None:
            if deferred_prepare_rollout_id is not None:
                prepare_id, deferred_prepare_rollout_id = deferred_prepare_rollout_id, None
                if resume_rollout:
                    await inference_controller.prepare_rollout(prepare_id)
            return
        pending = pending_weight_update
        start_s = pending_start_s
        try_get_s = pending_try_get_s
        try_get_hit = pending_try_get_hit
        t_settle0 = time.perf_counter()
        try:
            await pending.settle()
        except BaseException:
            if pending_weight_update is pending and pending.done:
                pending_weight_update = None
                pending_start_s = 0.0
                pending_try_get_s = 0.0
                pending_try_get_hit = None
                deferred_prepare_rollout_id = None
            raise
        settle_wait_s = time.perf_counter() - t_settle0
        settled_here = pending_weight_update is pending and pending.done
        if settled_here:
            pending_weight_update = None
            pending_start_s = 0.0
            pending_try_get_s = 0.0
            pending_try_get_hit = None
        if settled_here and pending.rollout_id is not None:
            _log_background_weight_update_metrics(
                args,
                pending_rollout_id=pending.rollout_id,
                start_s=start_s,
                try_get_s=try_get_s,
                settle_wait_s=settle_wait_s,
                try_get_hit=try_get_hit,
                try_get_hits=try_get_hits,
                try_get_attempts=try_get_attempts,
            )
        if settled_here and deferred_prepare_rollout_id is not None:
            prepare_id, deferred_prepare_rollout_id = deferred_prepare_rollout_id, None
            if resume_rollout:
                await inference_controller.prepare_rollout(prepare_id)

    async def save_training_model(model, rollout_id, force_sync, save_subdir):
        if args.use_critic and args.offload_train:
            await model.onload()
        await model.save_model(rollout_id, force_sync=force_sync, save_subdir=save_subdir)
        if args.use_critic and args.offload_train:
            await model.offload()

    async def save(rollout_id, force_sync, save_subdir):
        # the executor's save records what it still holds: the trained rollout must be gone by then
        await settle_release()
        # Settle background weight updates before persisting rollout version/state.
        await settle_weight_update()
        # Persist data progress before model saving publishes the latest checkpoint.
        await rollout_executor.save(rollout_id, save_subdir=save_subdir)
        # saved in critic-only steps too: a resume restores the actor and the critic to the same rollout
        await save_training_model(actor_model, rollout_id, force_sync, save_subdir)
        if args.use_critic:
            await save_training_model(critic_model, rollout_id, force_sync, save_subdir)

    checkpointer = create_checkpointer(
        args,
        CheckpointerContext(
            save_parts=save,
            num_rollout_per_epoch=num_rollout_per_epoch,
            trainers=[model for model in (actor_model, critic_model) if model is not None],
            weights_exporter=actor_model,
            trainers_stay_awake_after_save=not (args.use_critic and args.offload_train),
        ),
    )
    disposer.add_exit(checkpointer.close)

    async def settle_weight_update_on_exit(succeeded: bool) -> None:
        try:
            await settle_weight_update(resume_rollout=False)
        except Exception:
            if succeeded:
                raise
            logger.exception("Failed to drain pending background weight update during error teardown")

    # Registered after checkpointer.close so LIFO unwind settles pending updates before closing the checkpointer.
    disposer.add_exit(settle_weight_update_on_exit)

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await settle_weight_update()
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def prepare_and_generate(rollout_id):
        await settle_weight_update()
        await inference_controller.prepare_rollout(rollout_id)
        return await rollout_executor.get(rollout_id)

    # async train loop.
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await rollout_data_next_future
            rollout_data_next_future = None

        has_next_rollout = rollout_id + 1 < args.num_rollout
        on_update_cadence = (rollout_id + 1) % args.update_weights_interval == 0
        # the last rollout can export engine weights off the update cadence
        weight_update_due = on_update_cadence or checkpointer.exports_engine_weights(rollout_id)
        eval_due = should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout)
        debug_exit_due = (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        )

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due
        # In non-fully-async mode, defer prefetching N+1 across a scheduled save so
        # step N saves cleanly without waiting on or failing inside N+1.
        defer_next_for_save = not args.fully_async and has_next_rollout and checkpointer.scheduled_save_due(rollout_id)
        # Never settle a pending background weight update concurrently with actor_model.train().
        # Guard with ``not defer_next_drain`` so a fully-async step due to update weights does not
        # launch prepare_and_generate(rollout_id + 1) both after train and after start_update_weights.
        defer_next_for_pending_weight_update = (
            has_next_rollout and pending_weight_update is not None and not defer_next_drain
        )
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if (
                has_next_rollout
                and not defer_next_drain
                and not defer_next_for_save
                and not defer_next_for_pending_weight_update
            ):
                await settle_weight_update()
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if args.use_critic:
            values = await critic_model.train(rollout_id, rollout_data_curr_ref)
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await actor_model.train(rollout_id, rollout_data_curr_ref, external_data=values)
                if args.offload_train:
                    await settle_weight_update()
                    await actor_model.offload()
            remove_train_output_refs(values)
        else:
            await actor_model.train(rollout_id, rollout_data_curr_ref)
        remove_rollout_data_refs(args, rollout_data_curr_ref)
        await settle_release()
        pending_release = await eager_create_task(release_rollout(rollout_id))

        if not args.fully_async and rollout_data_next_future is not None and checkpointer.save_due(rollout_id):
            # InferenceRolloutFn does not checkpoint in-flight prompts; settle the prefetched rollout so
            # _output_snapshotter captures it alongside the data_source cursor that already drew it.
            rollout_data_curr_ref = await rollout_data_next_future
            rollout_data_next_future = None
        await checkpointer.after_train(rollout_id)

        if (defer_next_for_save or defer_next_for_pending_weight_update) and not args.colocate:
            await settle_weight_update()
            rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due:
            if not args.fully_async and rollout_data_next_future is not None:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = await rollout_data_next_future
                rollout_data_next_future = None
            await settle_weight_update()
            export_dir = await checkpointer.engine_weights_export_dir(rollout_id)
            allow_overlap = not args.colocate and export_dir is None and args.custom_checkpointer_path is None
            t_start0 = time.perf_counter()
            pending_weight_update = await start_update_weights(
                args,
                actor_model,
                rollout_executor,
                inference_controller,
                rollout_id=rollout_id,
                export_dir=export_dir,
                **(coordinator_kwargs | {"allow_overlap": allow_overlap} if coordinator_kwargs else {}),
            )
            if pending_weight_update is not None:
                pending_start_s = time.perf_counter() - t_start0
                pending_try_get_s = 0.0
                pending_try_get_hit = None
            if args.colocate or export_dir is not None or args.custom_checkpointer_path is not None:
                await settle_weight_update()
            if defer_next_drain and not args.colocate:
                next_rollout_id = rollout_id + 1
                prefetched_pack = None
                if pending_weight_update is not None and not eval_due and not debug_exit_due:
                    try_get_attempts += 1
                    t_try_get0 = time.perf_counter()
                    prefetched_pack = await rollout_executor.try_get(
                        next_rollout_id,
                        weight_version=pending_weight_update.weight_version,
                    )
                    pending_try_get_s = time.perf_counter() - t_try_get0
                    hit = prefetched_pack is not None
                    pending_try_get_hit = hit
                    if hit:
                        try_get_hits += 1
                if prefetched_pack is not None:
                    # prepare_rollout acquires inference_controller's context_lock, so restore it right
                    # after this pending update settles.
                    deferred_prepare_rollout_id = next_rollout_id
                    rollout_data_curr_ref = prefetched_pack
                    rollout_data_next_future = None
                else:
                    if pending_weight_update is not None:
                        await settle_weight_update()
                    rollout_data_next_future = await eager_create_task(prepare_and_generate(next_rollout_id))
        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
        if weight_update_due:
            await checkpointer.after_update_weights(rollout_id)

        if eval_due:
            await settle_weight_update()
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(rollout_id, force=rollout_id == args.num_rollout - 1)

        if debug_exit_due:
            logger.info(
                "debug_exit_after_rollout=%d reached at rollout_id=%d, exiting",
                args.debug_exit_after_rollout,
                rollout_id,
            )
            break
    await settle_weight_update()
    await settle_release()


if __name__ == "__main__":
    asyncio.run(with_disposer(train, parse_orchestrator_startup_info()))
