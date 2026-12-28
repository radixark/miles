"""TPU v7x through torch_tpu."""

from collections.abc import Callable

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch

from miles.platforms import Platform


class TpuPlatform(Platform):
    device_type = "tpu"
    # torch_tpu lowers compiled graphs to XLA
    compile_backend = "tpu"
    triton_kernels = False
    # torch_tpu runs FlexAttention as one dense L x L mask
    flex_attention = False
    tile_gemma_attention = True
    # the encoders' FlexAttention has no TPU kernel and recompiles every step; their recompute's eager replay aborts
    trains_multimodal_encoders = False
    # tpu_dist has no rooted reduce
    rooted_reduce = False
    # tpu_dist has no PREMUL_SUM
    premul_sum_reduce = False
    # ICI within a shared slice, or tpu-sync / disk-delta across independent slices; no NCCL or CUDA IPC
    weight_transfer_modes = frozenset({"ici", "tpu-sync", "disk-delta"})
    # sglang-torchtpu has no --enable-prefill-weight-versions, so its server args lack the key
    prefill_weight_versions = False
    # the tpu compile backend takes static shapes only
    dynamic_shapes = False
    # GLM attention consumes document positions directly on the packed path.
    glm5_packed_positions = True
    # Nested FSDP hooks require a compiler that supports them inside the block.
    glm5_nested_fsdp = False
    # sglang-torchtpu's true on-policy log-prob kernel returns fp32, as the trainer's same kernel does
    true_on_policy_fp32_logprobs = True
    nvml_numa_affinity = False
    # sglang-torchtpu turns "auto" into an fp8 KV cache without scales, which skews rollout logprobs against the
    # bf16 trainer; fp8 stays available through --sglang-kv-cache-dtype fp8_e4m3
    rollout_kv_cache_dtype = "bfloat16"
    titan_fp8_rowwise = True
    titan_params_on_device = True
    titan_auto_skip_actor_forward_only = True
    ray_accelerator_resource = "TPU"

    def titan_passthrough_attention_types(self) -> tuple[type, ...]:
        from miles.backends.torchtitan_utils.models.deepseek_v4_flash import PackedV4Attention

        return (PackedV4Attention.Config,)

    def bind_device_before_process_group(self, local_rank: int) -> None:
        # touching the device before init_process_group breaks the multi-process rendezvous
        pass

    def bind_device_after_process_group(self) -> None:
        # each process sees its one device, which the process group has brought up
        torch.accelerator.set_device_index(0)

    def device_name(self) -> str | None:
        return None

    def spmd_safe(self, fn: Callable) -> Callable:
        return torch.tpu.distributed.spmd_safe(fn)

    def optimization_barrier(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type == "tpu" and torch.compiler.is_compiling():
            return torch.tpu.ops.optimization_barrier([tensor])[0]
        return tensor

    def profiler_activities(self) -> list[torch.profiler.ProfilerActivity]:
        # torch_tpu's Kineto plugin records PrivateUse1, which torch_tpu also names ProfilerActivity.TPU
        return [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1]

    def profiler_experimental_config(self, args, rank: int) -> torch.profiler._ExperimentalConfig:
        from torch.tpu.profiler import TpuProfilerConfig

        # the device tracer is on by default; the XProf xplane goes next to torch.profiler's trace, under
        # --tensorboard-dir/plugins/profile/<time>/<host>_<rank>.xplane.pb, so co-located ranks do not overwrite it.
        # The config's python_tracer_level overrides the one with_stack sets, so it follows the same flag.
        return TpuProfilerConfig(
            run_dir=args.backend.tensorboard_dir,
            worker_rank=str(rank),
            python_tracer_level=int(args.backend.pytorch_profiler_collect_callstack),
        )

    def validate_profiler_args(self, args) -> None:
        if not args.use_pytorch_profiler:
            return
        unsupported = sorted(set(args.profile_target) - {"train_overall"})
        if unsupported:
            # the torchtitan trainer drains the microbatch generator before computing, so a per-microbatch window
            # would count batch fetches; one trace session runs per process, so targets cannot overlap
            raise ValueError(
                f"--profile-target {' '.join(unsupported)} is not supported with --use-pytorch-profiler on tpu; "
                "use --profile-target train_overall"
            )
        if args.tensorboard_dir is None:
            raise ValueError("--use-pytorch-profiler on tpu writes its XProf trace under --tensorboard-dir; set it")
        if "://" in args.tensorboard_dir:
            raise ValueError(
                f"--tensorboard-dir {args.tensorboard_dir}: the XProf trace is written to a local directory; "
                "use a local or mounted path and copy the trace afterwards"
            )
