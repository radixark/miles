import asyncio
import logging

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from miles.ray.checkpointer import CheckpointerContext, create_checkpointer
from miles.ray.placement_group import create_components, create_trainer_handles, maybe_start_api_server, update_weights
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.specs.train import compute_trainer_configs
from miles.utils.arguments import old_actor_scores_rollouts
from miles.utils.async_utils import Disposer, with_disposer
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.lora.utils import lora_rollout_enabled
from miles.utils.misc import should_run_periodic_action
from miles.utils.orchestration_utils import (
    OrchestratorStartupInfo,
    init_orchestration_script,
    parse_orchestrator_startup_info,
)

logger = logging.getLogger(__name__)


async def train(startup_info: OrchestratorStartupInfo, *, disposer: Disposer):
    args = startup_info.args
    assert not args.fully_async, "--fully-async requires the async driver: run train_async.py"
    if old_actor_scores_rollouts(args) and args.update_weights_interval == 1:
        logger.warning(
            "--keep-old-actor with --update-weights-interval 1: this loop generates each rollout after the last "
            "weight update, and each weight update gives the Megatron actor's old actor the weights of the update "
            "before it. From the second rollout on, the old actor scores a rollout that follows a weight update with "
            "weights one update older than the weights that generated it. Its log-probs are the PPO ratio's "
            "denominator unless --use-rollout-logprobs is set. train_async.py without --fully-async keeps the two "
            "matched from a fresh start."
        )
    capability = init_orchestration_script(startup_info, disposer=disposer)
    trainer_handles = create_trainer_handles(
        args, trainer_configs=compute_trainer_configs(args), capability=capability
    )

    if args.colocate_memory_peak_device == "gpu":
        assert (
            args.offload_train and args.offload_rollout
        ), "--colocate-memory-peak-device gpu requires --offload-train and --offload-rollout"
        assert not args.use_critic, "--colocate-memory-peak-device gpu is not wired for the critic path"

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

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        await inference_controller.prepare_eval()
        await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def save(rollout_id, force_sync, save_subdir):
        async def save_training_model(model):
            if args.use_critic and args.offload_train:
                await model.onload()
            await model.save_model(rollout_id, force_sync=force_sync, save_subdir=save_subdir)
            if args.use_critic and args.offload_train:
                await model.offload()

        # Persist data progress before model saving publishes the latest checkpoint.
        await rollout_executor.save(rollout_id, save_subdir=save_subdir)
        # saved in critic-only steps too: a resume restores the actor and the critic to the same rollout
        await save_training_model(actor_model)
        if args.use_critic:
            await save_training_model(critic_model)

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

    if args.num_rollout > args.start_rollout_id and args.eval_interval is not None and not args.skip_eval_before_train:
        await inference_controller.prepare_eval()
        if args.start_rollout_id == 0:
            await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)
        else:
            await eval_dispatcher.dispatch(args.start_rollout_id - 1)

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        await inference_controller.prepare_rollout(rollout_id)
        rollout_data_pack = await rollout_executor.get(rollout_id)

        if args.offload_rollout:
            if args.colocate_memory_peak_device == "gpu":
                await inference_controller.offload_kv()
                await actor_model.onload()
                await inference_controller.offload_weights()
            else:
                offload_tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
                if "kv_cache" in args.offload_rollout_level:
                    offload_tags.append(GPU_MEMORY_TYPE_KV_CACHE)
                if "weight" in args.offload_rollout_level:
                    offload_tags.append(GPU_MEMORY_TYPE_WEIGHTS)
                await inference_controller.offload(tags=offload_tags)

        if args.use_critic:
            values = await critic_model.train(rollout_id, rollout_data_pack)
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await actor_model.train(rollout_id, rollout_data_pack, external_data=values)
                if args.offload_train:
                    await actor_model.offload()
            remove_train_output_refs(values)
        else:
            await actor_model.train(rollout_id, rollout_data_pack)
        remove_rollout_data_refs(args, rollout_data_pack)
        await rollout_executor.release(rollout_id)

        await checkpointer.after_train(rollout_id)

        # One predicate for both blocks: the handoff below exists to feed this eval on the last rollout.
        eval_due = should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout)
        if rollout_id + 1 < args.num_rollout or eval_due or checkpointer.exports_engine_weights(rollout_id):
            if args.colocate_memory_peak_device == "gpu":
                await actor_model.clear_memory()
                if lora_rollout_enabled(args):
                    await actor_model.offload_grad_buffer()
                await inference_controller.onload_weights()
                await offload_train()
            else:
                await offload_train()
                if args.offload_rollout:
                    await inference_controller.onload_weights()
            await update_weights(
                args,
                actor_model,
                rollout_executor,
                inference_controller,
                rollout_id=rollout_id,
                export_dir=await checkpointer.engine_weights_export_dir(rollout_id),
            )
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await checkpointer.after_update_weights(rollout_id)

        if eval_due:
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
