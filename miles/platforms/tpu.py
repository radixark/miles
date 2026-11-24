"""TPU v7x through torch_tpu."""

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch

from miles.platforms import Platform, tpu_profiler


class TpuPlatform(Platform):
    device_type = "tpu"
    # torch_tpu lowers compiled graphs to XLA
    compile_backend = "tpu"
    triton_kernels = False
    # torch_tpu runs FlexAttention as one dense L x L mask
    flex_attention = False
    # the encoders' FlexAttention has no TPU kernel and recompiles every step; their recompute's eager replay aborts
    trains_multimodal_encoders = False
    # tpu_dist has no rooted reduce
    rooted_reduce = False
    # tpu_dist has no PREMUL_SUM
    premul_sum_reduce = False
    # device to device over the slice's ICI links; a TPU engine shares neither NCCL nor CUDA IPC with the trainer
    weight_transfer_modes = frozenset({"ici"})
    # sglang-torchtpu has no --enable-prefill-weight-versions, so its server args lack the key
    prefill_weight_versions = False
    # the tpu compile backend takes static shapes only
    dynamic_shapes = False
    # sglang-torchtpu's true on-policy log-prob kernel returns fp32, as the trainer's same kernel does
    true_on_policy_fp32_logprobs = True
    nvml_numa_affinity = False
    # sglang-torchtpu turns "auto" into an fp8 KV cache without scales, which skews rollout logprobs against the
    # bf16 trainer; fp8 stays available through --sglang-kv-cache-dtype fp8_e4m3
    rollout_kv_cache_dtype = "bfloat16"
    titan_fp8_rowwise = True
    titan_params_on_device = True

    def bind_device_before_process_group(self, local_rank: int) -> None:
        # touching the device before init_process_group breaks the multi-process rendezvous
        pass

    def bind_device_after_process_group(self) -> None:
        # each process sees its one device, which the process group has brought up
        torch.accelerator.set_device_index(0)

    def device_name(self) -> str | None:
        return None

    def optimization_barrier(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type == "tpu" and torch.compiler.is_compiling():
            return torch.tpu.ops.optimization_barrier([tensor])[0]
        return tensor

    def create_trace_profiler(self, args, name: str) -> tpu_profiler.XprofProfiler:
        # torch.profiler sees no TPU activity; libtpu's tracer writes an XProf xplane of the device and host planes
        return tpu_profiler.XprofProfiler(args, name=name)

    def validate_profiler_args(self, args) -> None:
        tpu_profiler.validate_profiler_args(args)
