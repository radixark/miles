import asyncio
import logging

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
from miles.utils.arguments import old_actor_scores_rollouts, validate_async_off_policy_correction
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
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    pending_weight_update: PendingWeightUpdate | None = await start_update_weights(
        args, actor_model, rollout_executor, inference_controller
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

    async def settle_weight_update() -> None:
        nonlocal pending_weight_update
        if pending_weight_update is not None:
            pending = pending_weight_update
            try:
                await pending.settle()
            finally:
                if pending_weight_update is pending and pending.done:
                    pending_weight_update = None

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
            await settle_weight_update()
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

    # Above interval 1 the Megatron actor's old actor holds the last update's weights,
    # so the driver starts the next rollout after a due update.
    old_actor_follows_update = old_actor_scores_rollouts(args) and args.update_weights_interval > 1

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

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        # With an old actor that follows the update, the driver defers it too.
        defer_next_drain = (args.fully_async or old_actor_follows_update) and has_next_rollout and weight_update_due
        # In non-fully-async mode, defer prefetching N+1 across a scheduled save so
        # step N saves cleanly without waiting on or failing inside N+1.
        defer_next_for_save = not args.fully_async and has_next_rollout and checkpointer.scheduled_save_due(rollout_id)
        # Never settle a pending background weight update concurrently with actor_model.train().
        defer_next_for_pending_weight_update = (
            not args.fully_async and has_next_rollout and pending_weight_update is not None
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

        if (
            (defer_next_for_save or defer_next_for_pending_weight_update)
            and not defer_next_drain
            and not args.colocate
        ):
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
            pending_weight_update = await start_update_weights(
                args,
                actor_model,
                rollout_executor,
                inference_controller,
                rollout_id=rollout_id,
                export_dir=export_dir,
            )
            if args.colocate or export_dir is not None or args.custom_checkpointer_path is not None:
                await settle_weight_update()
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
