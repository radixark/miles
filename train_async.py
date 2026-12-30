import asyncio
import logging
import time

from miles.ray.checkpointer import CheckpointerContext, create_checkpointer
from miles.ray.placement_group import (
    create_components,
    create_trainer_handles,
    finish_coordinated_weight_update,
    maybe_start_api_server,
    start_coordinated_weight_update,
    update_weights,
)
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.specs.train import compute_trainer_configs
from miles.ray.tpu_sync_coordinator import create_tpu_sync_coordinator
from miles.utils.arguments import validate_async_off_policy_correction
from miles.utils.async_utils import Disposer, eager_create_task, with_disposer
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.misc import should_run_periodic_action
from miles.utils.orchestration_utils import (
    OrchestratorStartupInfo,
    init_orchestration_script,
    parse_orchestrator_startup_info,
)

logger = logging.getLogger(__name__)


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
    tpu_sync_coordinator = create_tpu_sync_coordinator(args)
    if tpu_sync_coordinator is not None:
        disposer.add(tpu_sync_coordinator.close)
    update_kwargs = {"tpu_sync_coordinator": tpu_sync_coordinator} if tpu_sync_coordinator is not None else {}
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller, **update_kwargs)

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

    # At most one coordinated tpu-sync publish runs in the background while training advances.
    # Settling mirrors pending_release and lands before coordinator.close() and executor disposal.
    pending_update: asyncio.Task[int | None] | None = None

    async def settle_weight_update() -> None:
        nonlocal pending_update
        if pending_update is not None:
            t_wait0 = time.perf_counter()
            try:
                await asyncio.shield(pending_update)
            finally:
                if pending_update.done():
                    pending_update = None
                    wait_s = time.perf_counter() - t_wait0
                    if wait_s >= 0.001:
                        logger.info("[tpu-sync] settled pending weight update in %.3fs", wait_s)

    disposer.add(settle_weight_update)

    async def save_training_model(model, rollout_id, force_sync, save_subdir):
        if args.use_critic and args.offload_train:
            await model.onload()
        await model.save_model(rollout_id, force_sync=force_sync, save_subdir=save_subdir)
        if args.use_critic and args.offload_train:
            await model.offload()

    async def save(rollout_id, force_sync, save_subdir):
        # ensure any overlapped publish commits before recording executor state and trainer weights
        await settle_weight_update()
        # the executor's save records what it still holds: the trained rollout must be gone by then
        await settle_release()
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

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def prepare_and_generate(rollout_id):
        await inference_controller.prepare_rollout(rollout_id)
        return await rollout_executor.get(rollout_id)

    async def await_next_rollout(future: asyncio.Task):
        nonlocal pending_update
        # A failed publish takes precedence even if the next batch is already buffered.
        # Race both tasks so a blocked get() cannot hide a failure on paused engines.
        if pending_update is not None:
            done, _ = await asyncio.wait({future, pending_update}, return_when=asyncio.FIRST_COMPLETED)
            if pending_update in done:
                task, pending_update = pending_update, None
                if task.cancelled() or task.exception() is not None:
                    future.cancel()
                    await asyncio.gather(future, return_exceptions=True)
                    await task
        return await future

    async def dispatch_overlapped_update(rollout_id: int, *, export_dir: str | None, defer_next_drain: bool):
        nonlocal pending_update
        assert tpu_sync_coordinator is not None
        pending = await start_coordinated_weight_update(
            args,
            actor_model,
            inference_controller,
            coordinator=tpu_sync_coordinator,
            rollout_id=rollout_id,
            export_dir=export_dir,
            allow_overlap=True,
        )
        if not pending.staged_weights.skip_d2h:
            await finish_coordinated_weight_update(
                args,
                actor_model,
                rollout_executor,
                inference_controller,
                coordinator=tpu_sync_coordinator,
                pending=pending,
            )
            return await eager_create_task(prepare_and_generate(rollout_id + 1)) if defer_next_drain else None

        prepare_next_id = rollout_id + 1 if defer_next_drain else None

        async def finish_and_prepare() -> int | None:
            version = await finish_coordinated_weight_update(
                args,
                actor_model,
                rollout_executor,
                inference_controller,
                coordinator=tpu_sync_coordinator,
                pending=pending,
                notify_rollout_version=False,
            )
            if prepare_next_id is not None:
                await inference_controller.prepare_rollout(prepare_next_id)
            return version

        # Assign pending_update synchronously before yielding so cancellation during startup cannot orphan
        # the task or release context_lock early, and start publish immediately without waiting on
        # rollout_executor's event loop (which can lag tens of seconds when busy).
        pending_update = asyncio.create_task(finish_and_prepare())
        await asyncio.sleep(0)
        # Notify rollout_executor of trainer version k before draining so --max-weight-staleness
        # compares against the weights that will train on the batch. Lock release, health checks,
        # failed cells, and WeightUpdateResultEvent stay committed after install.
        await rollout_executor.set_weight_version(pending.staged_output.weight_version)

        if not defer_next_drain:
            return None
        # context_lock is held by pending_update; reuse cached inference state and let finish_and_prepare
        # call prepare_rollout() right after install releases the lock.
        return await eager_create_task(rollout_executor.get(rollout_id + 1, refresh_inference_state=False))

    # async train loop.
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await await_next_rollout(rollout_data_next_future)
            rollout_data_next_future = None

        has_next_rollout = rollout_id + 1 < args.num_rollout
        on_update_cadence = (rollout_id + 1) % args.update_weights_interval == 0
        # the last rollout can export engine weights off the update cadence
        weight_update_due = on_update_cadence or checkpointer.exports_engine_weights(rollout_id)

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due
        # In non-fully-async mode, defer prefetching N+1 across a scheduled save so
        # step N saves cleanly without waiting on or failing inside N+1.
        defer_next_for_save = not args.fully_async and has_next_rollout and checkpointer.scheduled_save_due(rollout_id)
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if has_next_rollout and not defer_next_drain and not defer_next_for_save:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if args.use_critic:
            values = await critic_model.train(rollout_id, rollout_data_curr_ref)
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await actor_model.train(rollout_id, rollout_data_curr_ref, external_data=values)
                if args.offload_train:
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

        if defer_next_for_save and not args.colocate:
            rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due:
            await settle_weight_update()
            if not args.fully_async and rollout_data_next_future is not None:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = await rollout_data_next_future
                rollout_data_next_future = None
            export_dir = await checkpointer.engine_weights_export_dir(rollout_id)
            if (
                tpu_sync_coordinator is not None
                and args.tpu_sync_return_after_d2h
                and args.fully_async
                and not args.colocate
            ):
                rollout_data_next_future = await dispatch_overlapped_update(
                    rollout_id, export_dir=export_dir, defer_next_drain=defer_next_drain
                )
            else:
                await update_weights(
                    args,
                    actor_model,
                    rollout_executor,
                    inference_controller,
                    rollout_id=rollout_id,
                    export_dir=export_dir,
                    **update_kwargs,
                )
                if defer_next_drain and not args.colocate:
                    rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
        if weight_update_due:
            await checkpointer.after_update_weights(rollout_id)

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout):
            await settle_weight_update()
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(rollout_id, force=rollout_id == args.num_rollout - 1)

        if (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        ):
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
