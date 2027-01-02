"""AWS Trainium through torch-neuronx's native `neuron` device."""

import torch

from miles.platforms import Platform


def _get_memory_info(device=None) -> tuple[int, int]:
    # neuron has no mem_get_info; what the caching allocator has not reserved counts as free
    total = torch.neuron.get_device_properties(device).total_memory
    return total - torch.neuron.memory_reserved(device), total


REFUSAL_HEADER = "MILES_ACCELERATOR=neuron cannot serve this run:"


def _world_backends(distributed_backend: str) -> list[str]:
    """The backend names in a --distributed-backend value: one name, or `device:name` pairs separated by commas, in
    lower case, as torch reads the value (`NCCL` is `nccl`)."""
    return [part.rpartition(":")[2].strip() for part in distributed_backend.lower().split(",")]


def refusals(args) -> list[str]:
    """Why NeuronCores cannot serve a run with these options, one reason per option; empty when they can.
    The memory recorder is refused only where the trainer starts it; the train backend and the world backend are
    judged as named, also in a run that starts no trainer."""
    reasons = []
    if args.train_backend == "megatron":
        reasons.append(
            "--train-backend megatron (the default): the Megatron backend builds its process groups and places its "
            "tensors with torch.cuda calls"
        )
    if args.debug_deterministic_collective:
        reasons.append(
            "--debug-deterministic-collective: it runs the training world on det_nccl, which wraps an NCCL group"
        )
    # an unset option is served: the training world then runs on the platform's own backend (Platform.dist_backend)
    elif args.distributed_backend is not None and "nccl" in _world_backends(args.distributed_backend):
        reasons.append(
            f"--distributed-backend {args.distributed_backend}: NCCL is CUDA's; name torch-neuronx's process group, "
            '"neuron"'
        )
    # TrainProfiler starts the recorder only for the train_overall target, in a run that trains
    records_memory = args.record_memory_history and "train_overall" in args.profile_target
    if records_memory and args.memory_recorder == "torch" and not args.debug_rollout_only:
        reasons.append(
            "--record-memory-history with --memory-recorder torch: it records torch.cuda's allocator history; use "
            "--memory-recorder memray"
        )
    return reasons


class NeuronPlatform(Platform):
    device_type = "neuron"
    # torch-neuronx's dynamo backend compiles each graph into one NEFF
    compile_backend = "neuron"
    # neuron compiles each new shape into its own NEFF; dynamic-shape helpers stay eager
    dynamic_shapes = False
    nvml_numa_affinity = False
    # FlexAttention lowers through inductor/Triton, which neuron lacks
    flex_attention = False
    # a multimodal model's encoders keep their FlexAttention, so the trainer builds the language model alone
    trains_multimodal_encoders = False
    # gather's scatter_add backward races the collectives and reads out of bounds
    gather_backward = False
    # no Triton on neuron (--log-probs-backend fused is refused)
    triton_kernels = False
    # neuronx-cc cannot lower torch._grouped_mm; routed experts run on the NKI blockwise kernels
    grouped_mm = False
    # a compiled, rematerialized block under TP fails in dynamo (it traces a tensor with a grad_fn)
    tensor_parallel = False
    # sglang-neuron reloads a checkpoint from disk into its compiled graphs; it takes no tensor or NCCL updates
    weight_transfer_modes = frozenset({"disk-delta"})
    # upstream SGLang, which sglang-neuron plugs into, has no --enable-prefill-weight-versions
    prefill_weight_versions = False

    def __init__(self) -> None:
        # torch-neuronx's allocator is not a c10 DeviceAllocator, so torch.accelerator's memory
        # calls assert; route the ones miles makes to torch.neuron's own
        torch.accelerator.empty_cache = torch.neuron.empty_cache
        torch.accelerator.memory_allocated = torch.neuron.memory_allocated
        torch.accelerator.memory_reserved = torch.neuron.memory_reserved
        torch.accelerator.get_memory_info = _get_memory_info

    def bind_device_before_process_group(self, local_rank: int) -> None:
        # one process per logical NeuronCore among NEURON_RT_VISIBLE_CORES, as torchrun does it
        torch.neuron.set_device(local_rank)

    def device_name(self) -> str | None:
        return None

    def validate_args(self, args) -> None:
        reasons = refusals(args)
        if reasons:
            raise ValueError(REFUSAL_HEADER + "\n- " + "\n- ".join(reasons))
