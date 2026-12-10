import asyncio
import logging
import os

from miles.ray.placement_group import create_components, create_trainer_handles, maybe_start_api_server, update_weights
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.specs.train import compute_trainer_configs
from miles.utils import checkpoint_decay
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
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller)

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

    async def save_training_model(model, rollout_id, force_sync):
        if args.use_critic and args.offload_train:
            await model.onload()
        await model.save_model(rollout_id, force_sync=force_sync)
        if args.use_critic and args.offload_train:
            await model.offload()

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

    # async train loop.
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await rollout_data_next_future
            rollout_data_next_future = None

        has_next_rollout = rollout_id + 1 < args.num_rollout
        weight_update_due = (rollout_id + 1) % args.update_weights_interval == 0
        scheduled_save_due = should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        )

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due
        # In non-fully-async mode, defer prefetching N+1 across a scheduled save so
        # step N saves cleanly without waiting on or failing inside N+1.
        defer_next_for_save = not args.fully_async and has_next_rollout and scheduled_save_due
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

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        if external_save or scheduled_save_due:
            force_sync = external_save or rollout_id == args.num_rollout - 1
            if not args.fully_async and rollout_data_next_future is not None:
                # InferenceRolloutFn does not checkpoint in-flight prompts; settle the prefetched rollout so
                # _output_snapshotter captures it alongside the data_source cursor that already drew it.
                rollout_data_curr_ref = await rollout_data_next_future
                rollout_data_next_future = None
            # the executor's save records what it still holds: the trained rollout must be gone by then
            await settle_release()
            # Persist data progress before model saving publishes the latest checkpoint.
            await rollout_executor.save(rollout_id)
            await save_training_model(actor_model, rollout_id, force_sync)
            if args.use_critic:
                await save_training_model(critic_model, rollout_id, force_sync)
            if args.keep_recent_checkpoints is not None:
                await asyncio.to_thread(
                    checkpoint_decay.prune_checkpoints,
                    args.save,
                    saved_step=rollout_id,
                    keep_recent=args.keep_recent_checkpoints,
                    keep_every=args.keep_checkpoint_every,
                    pin_saved=external_save,
                )
            if external_save:
                os.remove(args.save_trigger_sentinel)

        if defer_next_for_save and not args.colocate:
            rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        sync_before_offload = args.weight_sync_before_offload and weight_update_due
        if args.colocate and not sync_before_offload:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        elif sync_before_offload:
            await inference_controller.onload_weights()
        if weight_update_due:
            if not args.fully_async and rollout_data_next_future is not None:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = await rollout_data_next_future
                rollout_data_next_future = None
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
            if defer_next_drain and not args.colocate:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
        if sync_before_offload:
            await offload_train()
        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout):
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
    await settle_release()


if __name__ == "__main__":
    asyncio.run(with_disposer(train, parse_orchestrator_startup_info()))
