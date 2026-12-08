import dataclasses
import logging
import os
import random
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from megatron.core import mpu, tensor_parallel
from megatron.core.config import set_experimental_flag
from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator
from megatron.core.tensor_parallel.random import _get_all_rng_states, _set_all_rng_states
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.global_vars import _build_tokenizer, set_args, set_run_config

from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace
from miles.backends.training_utils.parallel import get_parallel_state, set_parallel_state
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.hf_utils.config import register_hf_config_aliases

from .ft.indep_dp import create_indep_dp_group
from .parallel import create_megatron_parallel_state

logger = logging.getLogger(__name__)


def _set_random_seed(
    seed_: int,
    data_parallel_random_init: bool = False,
    te_rng_tracker: bool = False,
    inference_rng_tracker: bool = False,
    use_cudagraphable_rng: bool = False,
):
    """Set random seed for reproducability."""
    # Ensure that different pipeline MP stages get different seeds.
    seed = seed_ + (100 * get_parallel_state().pp.rank)
    # Ensure different data parallel ranks get different seeds
    if data_parallel_random_init:
        seed = seed + (10 * get_parallel_state().effective_dp.rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tensor_parallel.model_parallel_cuda_manual_seed(seed, te_rng_tracker, inference_rng_tracker, use_cudagraphable_rng)


def set_random_seed_from_args(args) -> None:
    if args.backend.rank == 0:
        logger.info(f"> setting random seeds to {args.backend.seed} ...")
    _set_random_seed(
        args.backend.seed,
        args.backend.data_parallel_random_init,
        args.backend.te_rng_tracker,
        args.backend.inference_rng_tracker,
    )


@dataclasses.dataclass(frozen=True)
class RandomState:
    python: tuple[Any, ...]
    numpy: dict[str, Any] | tuple[Any, ...]
    megatron: tuple[Any, ...]

    @classmethod
    def capture(cls) -> "RandomState":
        return cls(python=random.getstate(), numpy=np.random.get_state(), megatron=_get_all_rng_states())

    def restore(self) -> None:
        random.setstate(self.python)
        np.random.set_state(self.numpy)
        _set_all_rng_states(*self.megatron)


def _initialize_distributed(args, get_embedding_ranks=None, get_position_embedding_ranks=None):
    """Initialize torch.distributed and core model parallel."""
    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.
    mpu.initialize_model_parallel(
        args.backend.tensor_model_parallel_size,
        args.backend.pipeline_model_parallel_size,
        args.backend.virtual_pipeline_model_parallel_size,
        pipeline_model_parallel_comm_backend=args.backend.pipeline_model_parallel_comm_backend,
        context_parallel_size=args.backend.context_parallel_size,
        hierarchical_context_parallel_sizes=args.backend.hierarchical_context_parallel_sizes,
        expert_model_parallel_size=args.backend.expert_model_parallel_size,
        num_distributed_optimizer_instances=args.backend.num_distributed_optimizer_instances,
        expert_tensor_parallel_size=args.backend.expert_tensor_parallel_size,
        distributed_timeout_minutes=args.backend.distributed_timeout_minutes,
        nccl_communicator_config_path=args.backend.nccl_communicator_config_path,
        order="tp-cp-ep-dp-pp" if not args.backend.use_tp_pp_dp_mapping else "tp-cp-ep-pp-dp",
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        create_gloo_process_groups=args.backend.use_gloo_process_groups,
    )


def init(
    args,
    indep_dp_store_addr: str | None = None,
    indep_dp_info: IndepDPInfo | None = None,
    *,
    ckpt_load_config: MegatronCkptLoadConfig | None = None,
):
    assert isinstance(args.backend, MegatronArgsNamespace)
    if indep_dp_info is None:
        indep_dp_info = IndepDPInfo.create_trivial()

    with args.backend.mutable():
        cfg = pretrain_cfg_container_from_args(args.backend)
    set_run_config(cfg)
    set_args(args.backend)
    if args.backend.enable_experimental:
        logger.info("Enable megatron experimental")
        set_experimental_flag(True)

    # Pytorch distributed.
    _initialize_distributed(args)

    indep_dp = create_indep_dp_group(
        store_addr=indep_dp_store_addr,
        indep_dp_info=indep_dp_info,
        megatron_rank=dist.get_rank(),
        megatron_world_size=dist.get_world_size(),
    )

    set_parallel_state(create_megatron_parallel_state(indep_dp=indep_dp))

    # sanity check
    if args.indep_dp:
        assert args.backend.data_parallel_size == 1

    # Random seeds for reproducibility.
    set_random_seed_from_args(args)
    register_hf_config_aliases()
    with args.backend.mutable():
        _build_tokenizer(cfg, args.backend)
        cfg_tokenizer = getattr(cfg, "tokenizer", None)
        if args.backend.padded_vocab_size is None and getattr(cfg_tokenizer, "padded_vocab_size", None) is not None:
            args.backend.padded_vocab_size = cfg_tokenizer.padded_vocab_size
    # We won't use this. initialize to pass some validation in megatron.
    init_num_microbatches_calculator(
        args.backend.rank,
        args.backend.rampup_batch_size,
        args.backend.global_batch_size,
        args.backend.micro_batch_size,
        args.backend.data_parallel_size,
        args.backend.decrease_batch_size_if_needed,
    )

    if args.backend.deterministic_mode:
        if args.backend.rank == 0:
            logger.info("> running in deterministic mode")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        # deterministic mode otherwise fills every torch.empty, which only catches reads of
        # uninitialized memory and costs ~5% of forward kernel time
        torch.utils.deterministic.fill_uninitialized_memory = os.environ.get("MILES_FILL_UNINIT", "0") == "1"

    if args.debug_deterministic_collective:
        assert not args.backend.overlap_grad_reduce, "deterministic collectives require synchronous grad sync"

    if args.backend.tp_comm_overlap:
        from megatron.training.initialize import _initialize_tp_communicators

        cfg_model = getattr(cfg, "model", None)
        _initialize_tp_communicators(
            getattr(cfg_model, "transformer", None),
            sequence_length=args.backend.seq_length,
            micro_batch_size=args.backend.micro_batch_size,
            tp_comm_overlap_cfg=getattr(args.backend, "tp_comm_overlap_cfg", None),
        )

    if (x := args.custom_megatron_init_path) is not None:
        from miles.utils.args.custom_view import compute_custom_function_config
        from miles.utils.function_registry import load_function

        custom_init = load_function(x)
        extra_src = ckpt_load_config.model_dump() if ckpt_load_config is not None else {}
        fn_args = compute_custom_function_config(args, x, extra_src)
        custom_init(fn_args)


# TODO shall we use a simpler method to determine which rank to init wandb?
def is_first_replica_megatron_main_rank():
    return (
        get_parallel_state().effective_dp_cp.rank == 0
        and get_parallel_state().tp.rank == 0
        and get_parallel_state().pp.rank == get_parallel_state().pp.size - 1
    )


def is_local_replica_megatron_main_rank() -> bool:
    parallel = get_parallel_state()
    return (
        parallel.intra_dp.rank == 0
        and parallel.cp.rank == 0
        and parallel.tp.rank == 0
        and parallel.pp.rank == parallel.pp.size - 1
    )
