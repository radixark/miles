from argparse import ArgumentParser

from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.schema import A, Arg, BaseConfig

# Megatron-LM's router-loss flags, which bridge mode forwards onto the provider only when stated.
MOE_ROUTER_LOSS_ARGS = ("moe_router_load_balancing_type", "moe_z_loss_coeff")


class CustomMegatronPluginsConfig(BaseConfig):
    """
    Add custom Megatron plugins arguments.
    This is a placeholder for any additional arguments that might be needed.
    """

    custom_megatron_init_path: A[
        CustomFunctionConfig | None,
        Arg(),
    ] = None
    custom_megatron_before_log_prob_hook_path: A[
        CustomFunctionConfig | None,
        Arg(),
    ] = None
    custom_megatron_train_step_log_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "The custom function for logging a training step, called on every rank after each step. "
                "Signature: def log_train_step(rollout_id, step_id, args, model, optimizer, opt_param_scheduler, "
                "num_microbatches, extra_metrics) -> None. Metrics it adds to extra_metrics are logged with the "
                "step's."
            ),
        ),
    ] = None
    custom_megatron_before_train_step_hook_path: A[
        CustomFunctionConfig | None,
        Arg(),
    ] = None

    @classmethod
    def add_arguments(cls, parser: ArgumentParser) -> None:
        super().add_arguments(parser=parser)
        # Megatron-LM's defaults (aux_loss, None) cannot be told from a stated value in bridge mode: left None,
        # an omitted flag keeps the Bridge provider's value. set_default_megatron_args restores Megatron's
        # default on the raw path.
        dests = {action.dest for action in parser._actions}
        parser.set_defaults(**{dest: None for dest in MOE_ROUTER_LOSS_ARGS if dest in dests})


class Dsv4MegatronPluginsConfig(BaseConfig):
    miles_dsa_indexer_query_chunk_size: A[
        int | None,
        Arg(help="Limit DeepSeek-V4 indexer score rows per call. Each chunk sees all compressed keys."),
    ] = None
    dsv4_impl: A[
        str,
        Arg(
            choices=["miles", "megatron"],
            help=(
                "Which DeepSeek-V4 attention implementation to train with. 'miles' is the plugin path "
                "(BSHD, sparse context parallelism, tilelang kernels, miles' hyper-connections) and is "
                "the only one that supports tensor parallelism. 'megatron' is Megatron's native "
                "dsv4_hybrid path (THD, cuDNN or unfused kernels, native hyper-connections). The two "
                "read the same HuggingFace checkpoint but their torch_dist checkpoints are not "
                "interchangeable."
            ),
        ),
    ] = "megatron"


class DsaMegatronPluginsConfig(BaseConfig):
    dsa_impl: A[str, Arg(choices=["miles", "megatron"])] = "miles"
    miles_dsa_topk_backend: A[
        str,
        Arg(
            choices=["canonical", "torch", "flashinfer"],
            help=(
                "DSA indexer top-k backend for both raw DSA implementations. 'canonical' is the exact top-k with "
                "ties at the k-th score broken toward the smaller key, like the rollout's top-k, returned in "
                "ascending key order; native Megatron DSA runs it as its exact 'torch' top-k."
            ),
        ),
    ] = "canonical"

    @classmethod
    def add_arguments(cls, parser: ArgumentParser) -> None:
        super().add_arguments(parser=parser)
        if any(action.dest == "cp_comm_type" for action in parser._actions):
            parser.set_defaults(cp_comm_type=None)
