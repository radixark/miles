"""torchtitan 0.4.0 is released against torch 2.15; these shims run it on the torch 2.14 sglang links,
plus the opt-in TPU SimpleFSDP adapter (`MILES_TPU_SIMPLE_FSDP=1`).

`backport_torch_apis` must run before torchtitan is first imported, so the package `__init__` runs it;
`install` patches FSDP once the trainer starts.
"""

import inspect
import logging
import os
import sys

import torch.distributed.fsdp as torch_fsdp
import torch.distributed.pipelining as torch_pipelining

logger = logging.getLogger(__name__)

_DIST_MOE_PIPELINING_APIS = ("analyze_pipeline_activation_liveness", "PipelineStageInfo")
_SIMPLE_FSDP_INSTALLED = False


def backport_torch_apis() -> None:
    _stub_dist_moe_pipelining_apis()
    _accept_unset_param_dtype_override()


def install() -> None:
    _patch_fsdp2_grad_accumulation_attr_error()
    simple_fsdp_env = os.environ.get("MILES_TPU_SIMPLE_FSDP", "")
    if simple_fsdp_env not in ("", "0", "1"):
        raise ValueError(f"MILES_TPU_SIMPLE_FSDP must be '0', '1', or unset, got {simple_fsdp_env!r}")
    if simple_fsdp_env == "1":
        from miles.platforms import current_platform

        if current_platform.device_type != "tpu":
            raise ValueError(f"MILES_TPU_SIMPLE_FSDP=1 is only supported on TPU, got {current_platform.device_type!r}")
        install_simple_fsdp()


def install_simple_fsdp() -> None:
    """Opt-in SimpleFSDP replacement for FSDP2 (fuses AG/RS into compiled blocks, drops chunk_cat)."""
    global _SIMPLE_FSDP_INSTALLED
    if _SIMPLE_FSDP_INSTALLED:
        return
    import torch.distributed.checkpoint.hf_storage as hf_storage
    import torchtitan.models.common.decoder as tt_decoder
    from torchtitan.experiments.graph_trainer import simple_fsdp as sfsdp_mod
    from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
    from torchtitan.experiments.graph_trainer.simple_fsdp import disable_active_parametrization
    from torchtitan.training_engine import TrainingEngine

    cls_cache: dict[tuple, type] = {}

    def _shared_register_parametrization(module, param_names, parametrization_init):
        if not param_names:
            return
        param_names_t = tuple(sorted(param_names))
        orig_cls = module.__class__
        store = {}
        for pn in param_names_t:
            p = parametrization_init(pn)
            if hasattr(p, "param_fqn"):  # config-access-exempt: SimpleFSDP parametrization may expose param_fqn
                # Collapses per-layer FSDP_PARAM_FQNS_META to bare names to avoid Dynamo guards;
                # safe only while miles skips GraphTrainer's FSDP FX passes.
                p.param_fqn = pn
            store[pn] = p
        module._sfsdp_params = store
        key = (orig_cls, param_names_t)
        cls = cls_cache.get(key)
        if cls is None:
            props = {
                pn: property(lambda self, _pn=pn: self._sfsdp_params[_pn](self._parameters[_pn]))
                for pn in param_names_t
            }
            cls = type(f"SimpleFSDP{orig_cls.__name__}_{len(cls_cache)}", (orig_cls,), props)
            if cls.__module__ in sys.modules:
                # Expose generated class for pickle / GraphPickler resolution.
                sys.modules[cls.__module__].__dict__[cls.__name__] = cls
            cls_cache[key] = cls
        module.__class__ = cls

    def _sfsdp_apply(self, *, parallelism_context, training, parallelism):
        if training.enable_cpu_offload:
            raise ValueError("MILES_TPU_SIMPLE_FSDP=1 does not support training.enable_cpu_offload=True")
        if parallelism_context.pp_enabled:
            raise ValueError("MILES_TPU_SIMPLE_FSDP=1 does not support pipeline parallelism")
        if parallelism.fsdp_defer_gradient_reduction:
            raise ValueError(
                "MILES_TPU_SIMPLE_FSDP=1 does not support --titan-fsdp-gather-once"
                " (fsdp_defer_gradient_reduction=True)"
            )
        if parallelism.fsdp_reshard_after_forward != "default":
            raise ValueError(
                "MILES_TPU_SIMPLE_FSDP=1 only supports fsdp_reshard_after_forward='default', "
                f"got {parallelism.fsdp_reshard_after_forward!r}"
            )
        if parallelism.fsdp_symm_mem_scope is not None:
            raise ValueError(
                f"MILES_TPU_SIMPLE_FSDP=1 does not support fsdp_symm_mem_scope={parallelism.fsdp_symm_mem_scope!r}"
            )
        if any(isinstance(m, torch_fsdp.FSDPModule) for m in self.modules()):
            raise ValueError(
                f"MILES_TPU_SIMPLE_FSDP=1 cannot wrap {type(self).__name__}: submodules are already FSDP2-sharded"
            )
        if training.mixed_precision_reduce != training.mixed_precision_param:
            # torchtitan's SimpleFSDP skips ctx.set_output_grad_dtype under Dynamo (simple_fsdp.py:356-358),
            # so gradients inside compiled blocks enter backward in param_dtype before reduction.
            logger.warning(
                "MILES_TPU_SIMPLE_FSDP=1 with mixed_precision_reduce=%s != mixed_precision_param=%s: "
                "under torch.compile, gradients enter backward in %s before reduction to %s",
                training.mixed_precision_reduce,
                training.mixed_precision_param,
                training.mixed_precision_param,
                training.mixed_precision_reduce,
            )
        for m in self.modules():
            if getattr(m, "inplace_wgrad_accum", False):  # config-access-exempt: Linear exposes inplace_wgrad_accum
                # SimpleFSDP rejects inplace_wgrad_accum=True (e.g., on lm_head).
                m.inplace_wgrad_accum = False
        apply_simple_fsdp(self, parallelism_context=parallelism_context, training=training)

    orig_read_data = hf_storage.HuggingFaceStorageReader.read_data

    def _serial_read_data(self, plan, planner):
        # Multi-threaded hf_storage copy_() crashes the TPU runtime (RuntimeUnexpectedCoreHalt).
        prev_thread_count = self.thread_count
        self.thread_count = 1
        try:
            return orig_read_data(self, plan, planner)
        finally:
            self.thread_count = prev_thread_count

    orig_init_model = TrainingEngine._initialize_model

    def _init_model_guard(self, *args, **kwargs):
        result = orig_init_model(self, *args, **kwargs)
        # Catch models whose parallelize() or _apply_fsdp() bypasses Decoder._apply_fsdp
        # (e.g., KimiK25Model, DeepSeekV4Model, DeepSeekV3 MTP, FluxModel).
        for part in self.model_parts:
            if any(isinstance(m, torch_fsdp.FSDPModule) for m in part.modules()):
                raise ValueError(
                    f"MILES_TPU_SIMPLE_FSDP=1 cannot be used with {type(part).__name__}: "
                    "its _apply_fsdp applied FSDP2 instead of SimpleFSDP"
                )
        return result

    orig_init_states = tt_decoder.Decoder.init_states

    def _init_states(self, *args, **kwargs):
        # Suppress parametrization getters so weight-tying assignment and reset_parameters() write raw parameters.
        with disable_active_parametrization():
            return orig_init_states(self, *args, **kwargs)

    orig_load_ckpt = TrainingEngine.load_checkpoint

    def _load_ckpt(self, *args, **kwargs):
        # Suppress parametrization getters while loading raw checkpoint weights.
        with disable_active_parametrization():
            return orig_load_ckpt(self, *args, **kwargs)

    sfsdp_mod._register_parametrization = _shared_register_parametrization
    tt_decoder.Decoder._apply_fsdp = _sfsdp_apply
    tt_decoder.Decoder.init_states = _init_states
    TrainingEngine._initialize_model = _init_model_guard
    hf_storage.HuggingFaceStorageReader.read_data = _serial_read_data
    TrainingEngine.load_checkpoint = _load_ckpt
    _SIMPLE_FSDP_INSTALLED = True
    logger.info("Installed opt-in SimpleFSDP replacement for FSDP2 (MILES_TPU_SIMPLE_FSDP=1)")


def _stub_dist_moe_pipelining_apis() -> None:
    def unsupported(*args, **kwargs):
        raise NotImplementedError("Dist-MoE pipeline liveness needs torch>=2.15")

    for name in _DIST_MOE_PIPELINING_APIS:
        if not hasattr(torch_pipelining, name):  # config-access-exempt: torch 2.15 adds these pipelining APIs
            setattr(torch_pipelining, name, unsupported)


def _accept_unset_param_dtype_override() -> None:
    policy_cls = torch_fsdp.MixedPrecisionPolicy
    if "param_dtype_override_fn" in inspect.signature(policy_cls).parameters:
        return

    def mixed_precision_policy(*args, param_dtype_override_fn=None, **kwargs):
        if param_dtype_override_fn is not None:
            raise NotImplementedError("MixedPrecisionPolicy(param_dtype_override_fn=...) needs torch>=2.15")
        return policy_cls(*args, **kwargs)

    torch_fsdp.MixedPrecisionPolicy = mixed_precision_policy
    logger.info("Let MixedPrecisionPolicy accept the unset param_dtype_override_fn torchtitan passes")


def _patch_fsdp2_grad_accumulation_attr_error() -> None:
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

    # torch 2.15 removed to_accumulated_grad_if_needed.
    if not hasattr(FSDPParam, "to_accumulated_grad_if_needed"):  # config-access-exempt: torch 2.15 removed this method
        return
    if "getattr" in inspect.getsource(FSDPParam.to_accumulated_grad_if_needed):
        return

    def to_accumulated_grad_if_needed(self) -> None:
        unsharded_param = getattr(
            self, "_unsharded_param", None
        )  # config-access-exempt: PyTorch FSDP may not materialize an unsharded parameter yet
        if (
            self.reduce_dtype is None
            or unsharded_param is None
            or unsharded_param.grad is None
            or unsharded_param.grad.dtype == self.reduce_dtype
        ):
            return
        unsharded_grad = unsharded_param.grad
        unsharded_param.grad = None
        self.unsharded_accumulated_grad = unsharded_grad.to(self.reduce_dtype)

    FSDPParam.to_accumulated_grad_if_needed = to_accumulated_grad_if_needed
    logger.info("Patched FSDPParam.to_accumulated_grad_if_needed with the upstream getattr guard")
