from miles.backends.megatron_utils.megatron_config import ACTOR_ROLE
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.ray.specs.train import compute_trainer_configs
from miles.utils.workers.types import DeployComponent


def _compute_trainer_num_gpus(args) -> int:
    num_policies = len([config for config in compute_trainer_configs(args) if config.role == ACTOR_ROLE])
    return args.actor_num_nodes * args.actor_num_gpus_per_node * num_policies


def get_placement_group_layout(args) -> tuple[int, int]:
    selector = DeployComponent(args.deploy_component)
    trainer_num_gpus = _compute_trainer_num_gpus(args) if selector.selects(DeployComponent.TRAINER) else 0
    if args.debug_train_only:
        eval_num_gpus = args.eval_num_gpus if selector.selects(DeployComponent.INFERENCE) else 0
        return trainer_num_gpus + eval_num_gpus, trainer_num_gpus

    rollout_num_gpus = (
        (args.rollout_num_gpus or 0) + args.eval_num_gpus if selector.selects(DeployComponent.INFERENCE) else 0
    )
    if args.rollout_external:
        return (0, 0) if args.debug_rollout_only else (trainer_num_gpus, trainer_num_gpus)
    if args.debug_rollout_only:
        return rollout_num_gpus, 0
    if args.colocate:
        return max(trainer_num_gpus, rollout_num_gpus), 0
    return trainer_num_gpus + rollout_num_gpus, trainer_num_gpus


def resolve_non_gpu_bundle_size(args, *, num_devices: int, rollout_offset: int, resource_key: str) -> int:
    if args.colocate and not args.debug_train_only and not args.rollout_external and not args.debug_rollout_only:
        raise ValueError(
            f"Colocated {resource_key} placement (--colocate) is not supported; use non-colocated single-host slices."
        )
    has_trainer = rollout_offset > 0
    has_rollout = rollout_offset < num_devices
    if has_trainer and args.actor_num_nodes > 1:
        raise ValueError(
            f"Multi-host {resource_key} training (--actor-num-nodes={args.actor_num_nodes}) "
            "is not supported yet; use single-host slices."
        )
    if has_trainer and has_rollout and args.actor_num_gpus_per_node != args.num_gpus_per_node:
        raise ValueError(
            f"Non-colocated {resource_key} placement requires --actor-num-gpus-per-node "
            f"({args.actor_num_gpus_per_node}) == --num-gpus-per-node ({args.num_gpus_per_node})."
        )
    bundle_size = args.actor_num_gpus_per_node if has_trainer else args.num_gpus_per_node
    if bundle_size <= 0 or rollout_offset % bundle_size != 0:
        raise ValueError(
            f"Whole-slice {resource_key} placement requires trainer slots ({rollout_offset}) "
            f"to be a multiple of the per-host device count ({bundle_size})."
        )
    if has_rollout:
        _validate_non_gpu_inference_groups(args, bundle_size=bundle_size, resource_key=resource_key)
    if num_devices <= 0 or num_devices % bundle_size != 0:
        raise ValueError(
            f"Whole-slice {resource_key} placement requires num_devices ({num_devices}) "
            f"to be a positive multiple of bundle_size ({bundle_size})."
        )
    return bundle_size


def _validate_non_gpu_inference_groups(args, *, bundle_size: int, resource_key: str) -> None:
    for model in args.sglang.models:
        for group_index, entry in enumerate(model.server_groups):
            if entry.worker_type != WorkerType.PLACEHOLDER and entry.num_gpus_per_engine != bundle_size:
                raise ValueError(
                    f"Whole-slice {resource_key} inference requires num_gpus_per_engine ({entry.num_gpus_per_engine}) "
                    f"== per-host device count ({bundle_size}); sub-slice and multi-host engines are not supported yet."
                )
            group_scaling = args.sglang_scaling.group(model_name=model.name, group_index=group_index)
            if group_scaling.num_gpus % bundle_size != 0 or group_scaling.gpu_offset % bundle_size != 0:
                raise ValueError(
                    f"Whole-slice {resource_key} inference requires server group {model.name!r}[{group_index}] "
                    f"({entry.worker_type.value}) slots (num_gpus={group_scaling.num_gpus}, "
                    f"gpu_offset={group_scaling.gpu_offset}) to be aligned to the per-host device count "
                    f"({bundle_size})."
                )


def validate_non_gpu_whole_host_args(args, *, resource_key: str) -> None:
    num_devices, rollout_offset = get_placement_group_layout(args)
    if num_devices > 0:
        resolve_non_gpu_bundle_size(
            args, num_devices=num_devices, rollout_offset=rollout_offset, resource_key=resource_key
        )
