"""The training process's platform: what differs between CUDA, NPU (torch_npu), TPU (torch_tpu), Neuron (torch-neuronx) and XPU,
chosen once by MILES_ACCELERATOR.

Everything `torch.accelerator` covers (synchronize, empty_cache, memory stats, the device index) is called directly.
"""

import functools
import importlib
import os
from collections.abc import Callable

import torch
import torch.distributed as dist


class Platform:
    """CUDA, and the base other platforms override: every method is the call main makes on CUDA."""

    device_type = "cuda"
    # the environment variable that narrows the process to a set of devices
    visible_devices_env = "CUDA_VISIBLE_DEVICES"
    # environment a launcher sets for every job on this platform
    extra_process_env: dict[str, str] = {}
    # the SGLang attention backend this platform serves with; None keeps SGLang's choice
    sglang_attention_backend: str | None = None
    # the torch.compile backend for model code
    compile_backend = "inductor"
    # Triton kernels (e.g. --log-probs-backend fused) run here
    triton_kernels = True
    # FlexAttention compiles to a block-sparse kernel here
    flex_attention = True
    # a multimodal model's encoders train here; elsewhere the trainer builds its language model alone
    trains_multimodal_encoders = True
    # the process group has a rooted reduce
    rooted_reduce = True
    # the process group has PREMUL_SUM, which FSDP picks for a gradient divide factor other than the group size
    premul_sum_reduce = True
    # the --update-weight-transfer-mode values an engine on this platform can receive; None: all of them
    weight_transfer_modes: frozenset[str] | None = None
    # the engine reports the weight version each prompt's KV was computed under (--sglang-enable-prefill-weight-versions)
    prefill_weight_versions = True
    # torch.compile(dynamic=True) works here; a platform without it runs dynamic-shape helpers eager
    dynamic_shapes = True
    # NVML sees the devices, so each training rank is pinned to its GPU's NUMA node
    nvml_numa_affinity = True
    # gather's backward (scatter_add) is ordered with the collectives around it
    gather_backward = True
    # torch._grouped_mm compiles here; elsewhere routed experts run on the platform's own MoE kernels
    grouped_mm = True
    # torchtitan trains with --tensor-model-parallel-size > 1 here
    tensor_parallel = True
    # the rollout engines' KV cache dtype when --sglang-kv-cache-dtype is left at "auto"; None keeps the engine's choice
    rollout_kv_cache_dtype: str | None = None
    # under --true-on-policy-mode the engine returns log-probs in the trainer's precision (bf16); True: in fp32
    true_on_policy_fp32_logprobs = False
    # torch_tpu lowers rowwise torch._scaled_mm and 2D x 3D torch._scaled_grouped_mm (--titan-fp8-recipe)
    titan_fp8_rowwise = False
    # --titan-params-on-device (host AdamW over device-resident params) is validated on this platform
    titan_params_on_device = False
    # TorchTitan skips redundant actor scoring by default on this platform
    titan_auto_skip_actor_forward_only = False
    # Ray cluster resource key advertising accelerator devices on worker nodes
    ray_accelerator_resource = "GPU"

    def bind_device_before_process_group(self, local_rank: int) -> None:
        # the vendor reads the current device at init_process_group; torch.accelerator maps local_rank to it
        torch.accelerator.set_device_index(local_rank)

    def bind_device_after_process_group(self) -> None:
        pass

    def current_device(self) -> torch.device:
        return torch.device(self.device_type, torch.accelerator.current_device_index())

    @property
    def dist_backend(self) -> str:
        """The collective backend torch pairs with this device: nccl on CUDA/ROCm, xccl on XPU."""
        return dist.get_default_backend_for_device(self.device_type)

    @functools.cache  # noqa: B019 -- one instance per process
    def device_name(self) -> str | None:
        """The CUDA device's marketing name (for peak-FLOPs lookup); None without a CUDA device."""
        return torch.cuda.get_device_name() if torch.cuda.is_available() else None

    def optimization_barrier(self, tensor: torch.Tensor) -> torch.Tensor:
        """Keep the compiler from fusing producer/consumer layouts across `tensor` where needed."""
        return tensor

    def profiler_activities(self) -> list[torch.profiler.ProfilerActivity] | None:
        """--use-pytorch-profiler's torch.profiler activities; None: torch.profiler's default (CPU, and CUDA here)."""
        return None

    def profiler_experimental_config(self, args, rank: int) -> torch.profiler._ExperimentalConfig | None:
        """--use-pytorch-profiler's torch.profiler experimental_config for this rank; None: none."""
        return None

    def validate_profiler_args(self, args) -> None:
        """Refuse --use-pytorch-profiler setups this platform's tracer cannot record; CUDA takes them all."""

    def spmd_safe(self, fn: Callable) -> Callable:
        """Lets the platform compile the collectives in `fn` with the code around them. Only for code that issues
        the same ops, collectives and shapes on every rank."""
        return fn


def _is_sail() -> bool:
    """SAIL is CUDA-like (torch.cuda, PCCL as "nccl"); its device node names it without initializing the runtime."""
    return os.path.exists("/dev/alixpu")


# where each non-CUDA platform lives; a module imports its vendor runtime only when it is selected
_PLATFORM_MODULES = {
    "npu": ("miles.platforms.npu", "NpuPlatform"),
    "tpu": ("miles.platforms.tpu", "TpuPlatform"),
    "neuron": ("miles.platforms.neuron", "NeuronPlatform"),
    "xpu": ("miles.platforms.xpu", "XpuPlatform"),
}


def _select_platform() -> Platform:
    device_type = os.environ.get("MILES_ACCELERATOR", "cuda")
    if device_type == "cuda":
        if _is_sail():
            from miles.platforms.sail import SailPlatform

            return SailPlatform()
        return Platform()
    target = _PLATFORM_MODULES.get(device_type)
    if target is None:
        raise ValueError(f"MILES_ACCELERATOR={device_type!r}; expected cuda, npu, tpu, neuron or xpu")
    module_name, class_name = target
    return getattr(
        importlib.import_module(module_name), class_name
    )()  # config-access-exempt: class chosen from _PLATFORM_MODULES


current_platform = _select_platform()
# TODO: the TPU stack's remaining call-site checks become platform capabilities, then this goes
IS_TPU = current_platform.device_type == "tpu"


def torch_compile(*, dynamic: bool):
    """`torch.compile(dynamic=dynamic)` where the platform supports it; a dynamic helper runs eager elsewhere.

    Only for helpers without data-dependent control flow (`compute_approx_kl`, `compute_policy_loss`, the entropy's
    `mul_reduce`). Eager results are numerically close to the compiled ones, not bit-identical: fusion can change
    reduction order and intermediate rounding. Eager `mul_reduce` also materializes the [rows, vocab] product the
    fused kernel avoids, one more fp32 transient per log-prob chunk.
    """

    def wrap(fn):
        if dynamic and not current_platform.dynamic_shapes:
            return fn
        return torch.compile(dynamic=dynamic)(fn)

    return wrap
