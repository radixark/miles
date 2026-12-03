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


def _weight_version_delta_for_update(args) -> int | None:
    """Weight versions published by one upcoming ``update_weights`` call, or None when it cannot be predicted."""
    if args.train_backend != "megatron":
        # TorchNativeTrainActor advances its published version by 1 per update_weights call.
        return 1
    if args.use_dynamic_global_batch_size:
        steps_per_rollout = 1
    elif args.num_steps_per_rollout is not None:
        steps_per_rollout = args.num_steps_per_rollout
    elif args.rollout_batch_size is not None and args.global_batch_size:
        samples_per_rollout = args.rollout_batch_size * args.n_samples_per_prompt
        if samples_per_rollout < args.global_batch_size or samples_per_rollout % args.global_batch_size != 0:
            return None
        steps_per_rollout = samples_per_rollout // args.global_batch_size
    else:
        steps_per_rollout = 1
    return args.update_weights_interval * steps_per_rollout


def _early_drain_version_delta(args, *, rollout_id: int) -> int | None:
    """Version bump the next batch will train after, or None when the drain must wait for ``update_weights``.

    The buffer's staleness filter checks each group against the version passed to the drain. When a fully-async step
    is about to publish weights, draining early passes the upcoming training weight version so ``--max-weight-staleness
    N`` keeps its exact meaning against the weights the batch trains with, while still overlapping the drain (buffer
    wait, sample conversion, DP split, store put) with training and the update. A strictly on-policy run (bound 0 or
    none), or one whose update advances more versions than ``N``, keeps the drain after the update.
    """
    if args.max_weight_staleness is None or args.max_weight_staleness < 1:
        return None
    if args.use_critic and rollout_id < args.num_critic_only_steps:
        return None
    delta = _weight_version_delta_for_update(args)
    if delta is None or delta > args.max_weight_staleness:
        return None
    return delta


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
    published_weight_version = await update_weights(args, actor_model, rollout_executor, inference_controller)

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

    async def prepare_and_generate(rollout_id, *, target_weight_version: int | None = None):
        await inference_controller.prepare_rollout(rollout_id)
        if target_weight_version is not None:
            return await rollout_executor.get(rollout_id, target_weight_version=target_weight_version)
        return await rollout_executor.get(rollout_id)

    # async train loop.
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await rollout_data_next_future

        has_next_rollout = rollout_id + 1 < args.num_rollout
        weight_update_due = (rollout_id + 1) % args.update_weights_interval == 0

        # A fully-async producer keeps generating without a pending get(). When weights will change, defer the
        # next drain unless the run tolerates the upcoming weight update: then drain early while passing the
        # weight version the batch will train with so --max-weight-staleness N keeps its bound.
        early_drain_delta = (
            _early_drain_version_delta(args, rollout_id=rollout_id)
            if args.fully_async and has_next_rollout and weight_update_due
            else None
        )
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due and early_drain_delta is None
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if has_next_rollout and not defer_next_drain:
                target_weight_version = (
                    published_weight_version + early_drain_delta
                    if early_drain_delta is not None and published_weight_version is not None
                    else None
                )
                rollout_data_next_future = await eager_create_task(
                    prepare_and_generate(rollout_id + 1, target_weight_version=target_weight_version)
                )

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
        await rollout_executor.release(rollout_id)

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        if external_save or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        ):
            force_sync = external_save or rollout_id == args.num_rollout - 1
            await save_training_model(actor_model, rollout_id, force_sync)
            if args.use_critic:
                await save_training_model(critic_model, rollout_id, force_sync)
            await rollout_executor.save(rollout_id)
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

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due:
            if not args.fully_async:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = (await x) if (x := rollout_data_next_future) is not None else None
                rollout_data_next_future = None
            published_weight_version = await update_weights(
                args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id
            )
            if defer_next_drain and not args.colocate:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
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


if __name__ == "__main__":
    asyncio.run(with_disposer(train, parse_orchestrator_startup_info()))
