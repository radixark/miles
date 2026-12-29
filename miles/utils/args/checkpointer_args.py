"""The --custom-checkpointer-path hooks that run at argument validation; the driver side is miles.ray.checkpointer."""

from argparse import Namespace

from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.function_registry import load_function
from miles.utils.workers.types import ClusterBackend


def prepare_checkpointer_args(args: Namespace) -> None:
    """At argument validation, before anything reads --load: run the installed factory's optional
    ``prepare_args(args)`` and ``resolve_load(request) -> LoadRequest`` hooks.

    The request as given is kept in ``args.load_request`` so a Kubernetes orchestrator can resolve it again; the
    factory's own flags are plain attributes of ``args`` here, not yet ``args.custom_checkpointer_path.config``."""
    if args.custom_checkpointer_path is None:
        return
    factory = load_function(args.custom_checkpointer_path)
    prepare_args = getattr(factory, "prepare_args", None)  # config-access-exempt: optional checkpointer hook
    if prepare_args is not None:
        prepare_args(args)
    resolve_load = getattr(factory, "resolve_load", None)  # config-access-exempt: optional checkpointer hook
    if resolve_load is None or args.load is None:
        return
    _refuse_load_a_kubernetes_restart_cannot_resolve(args)
    # Once an adapter owns the training step, its critic is already resolved. Only load the frozen base here.
    base_only = vars(args).get("resolved_adapter_step") is not None
    # only Megatron registers --ckpt-step; the other backends take it as a backend argument
    args.load_request = LoadRequest(
        load=args.load, critic_load=None if base_only else args.critic_load, ckpt_step=vars(args).get("ckpt_step")
    )
    resolved = resolve_load(args.load_request)
    args.load, args.ckpt_step = resolved.load, resolved.ckpt_step
    if not base_only:
        args.critic_load = resolved.critic_load


def _refuse_load_a_kubernetes_restart_cannot_resolve(args: Namespace) -> None:
    """A Kubernetes restart re-points only the Megatron actor's load, which the orchestrator sends its trainers; the
    other backends and a critic read the load from the trainer config the launcher wrote."""
    if ClusterBackend(args.cluster_backend) is not ClusterBackend.KUBERNETES:
        return
    if args.train_backend != "megatron" or args.advantage_estimator == "ppo" or args.megatron_config is not None:
        raise ValueError(
            f"--custom-checkpointer-path {args.custom_checkpointer_path} resolves --load, which a Kubernetes restart "
            f"redoes only for one Megatron actor without a critic and without --megatron-config; this run has "
            f"--train-backend {args.train_backend}, --advantage-estimator {args.advantage_estimator}, "
            f"--megatron-config {args.megatron_config}: a restart would resume the step chosen at launch."
        )
