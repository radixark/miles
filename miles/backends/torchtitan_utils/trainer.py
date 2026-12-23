import contextlib
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.pipelining.schedules import PipelineScheduleSingle
from torchtitan.components.checkpointer import MODEL, CheckpointManager
from torchtitan.config import Configurable
from torchtitan.config.validation import validate_model_training_config
from torchtitan.distributed import ParallelismContext
from torchtitan.models.base import BaseModel
from torchtitan.models.base.module import Module
from torchtitan.training_engine import TrainingEngine

from miles import platforms
from miles.backends.torchtitan_utils import lora_names, routing_replay, w8a16
from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher, valid_token_mask
from miles.backends.torchtitan_utils.host_adamw import install_host_adamw
from miles.backends.training_utils.torch_native.step_runner import StepMetrics

_FLEX_BLOCK = 128
_CP_LENGTH_BUCKET = 1024


def _force_sum_reduction(model_parts: list[torch.nn.Module]) -> None:
    """torchtitan sets every FSDP gradient divide factor to 1, so a plain SUM reduce gives the same gradients."""
    for model in model_parts:
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)


@contextlib.contextmanager
def _no_param_init() -> Iterator[None]:
    """Inside, torchtitan's ``init_states`` allocates parameters without giving them values.

    Random init replicates each sharded parameter on every rank before it writes, and the checkpoint load that
    follows overwrites the result. torchtitan has no switch for this: only a per-parameter ``skip_param_init``.
    """
    init_self_parameters = Module._init_self_parameters
    Module._init_self_parameters = lambda module: None
    try:
        yield
    finally:
        Module._init_self_parameters = init_self_parameters


def _init_adapter_params(model_parts: list[torch.nn.Module], parallelism: ParallelismContext) -> None:
    """LoRA adapters have no checkpoint tensors, so they are the parameters that still need their init."""
    with parallelism.activate_spmd(), torch.no_grad():
        for model in model_parts:
            for fqn, module in model.named_modules():
                if lora_names.is_adapter_key(f"{fqn}.weight"):
                    module._init_self_parameters()


def _compile_blocks(model_parts: list[torch.nn.Module], *, backend: str) -> None:
    # the forward only: FSDP's hooks stay eager around each compiled block. Wrap the whole compiled block as
    # spmd_safe so collectives inside it fuse with surrounding ops; partial spmd_safe inside a compiled+remat block
    # miscompiles on torch_tpu and is rejected by newer torch_tpu's whole-graph spmd_safe check.
    for model in model_parts:
        for block in model.get_submodule("layers").children():
            block.forward = torch.compile(
                platforms.current_platform.spmd_safe(block.forward), backend=backend, fullgraph=True
            )


class _TrainingEngine(TrainingEngine):
    """Reads the checkpoint through an adapter for the checkpoint's layout, which keeps parts the trained model drops
    (multimodal encoders on TPU); torchtitan builds the adapter from the trained model's config."""

    # TODO: drop once torchtitan's adapters take the HF layout from the checkpoint instead of the model config

    def __init__(self, *args, checkpoint_model: BaseModel.Config, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._checkpoint_model = checkpoint_model

    def _initialize_model(self, *, hf_assets_path: str, **kwargs) -> None:
        super()._initialize_model(hf_assets_path=hf_assets_path, **kwargs)
        if self.state_dict_adapter is not None and self._checkpoint_model is not self.model_config:
            self.state_dict_adapter = type(self.state_dict_adapter)(self._checkpoint_model, hf_assets_path)


class TitanTrainer(Configurable):
    """torchtitan's TrainingEngine builds, parallelizes, checkpoints and steps the model; miles feeds it
    variable-length packed microbatches through its own forward/backward loop.

    Construction leaves every parameter except the LoRA adapters uninitialized: ``load_checkpoint`` fills them.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TrainingEngine.Config):
        model: BaseModel.Config
        # the model the checkpoint is laid out for: `model` plus any parts the trained model drops
        checkpoint_model: BaseModel.Config
        hf_assets_path: str
        output_dir: str
        # torch.compile backend for each transformer block; None runs them eager
        compile_backend: str | None = None
        # --true-on-policy-mode: the forward runs the rollout engine's batch-invariant ops (true_on_policy.py)
        true_on_policy: bool = False
        # --titan-params-on-device: fp32 params and grads stay on the device; the AdamW update runs on the host
        # (host_adamw.py)
        params_on_device: bool = False
        # load frozen multimodal towers (e.g. vision encoder) onto CPU alongside the text checkpoint
        load_frozen_towers: bool = False

        def __post_init__(self) -> None:
            TrainingEngine.Config.__post_init__(self)
            validate_model_training_config(
                self.model,
                parallelism=self.parallelism,
                training=self.training,
                debug=self.debug,
                activation_remat=self.activation_remat,
                max_num_documents=None,
            )

    def __init__(self, config: Config, *, parallelism: ParallelismContext | None = None):
        self.config = config
        torch.autograd.set_multithreading_enabled(False)
        self.engine = _TrainingEngine(
            config,
            model_config=config.model,
            checkpoint_model=config.checkpoint_model,
            max_num_documents=None,
            output_dir=config.output_dir,
        )
        if parallelism is not None:
            self.engine.parallelism_context = parallelism
        with _no_param_init():
            self.engine.initialize(hf_assets_path=config.hf_assets_path)
        self.parallelism = self.engine.parallelism_context
        self.model_parts = self.engine.model_parts
        _init_adapter_params(self.model_parts, self.parallelism)
        if not platforms.current_platform.premul_sum_reduce:
            _force_sum_reduction(self.model_parts)
        if config.true_on_policy:
            # TPU only (validated at startup): it imports sglang_tpu
            from miles.backends.torchtitan_utils import true_on_policy

            for model in self.model_parts:
                true_on_policy.install(model)
                # install replaces each block's forward, and with it the engine's remat wrapper
                if config.activation_remat is not None:
                    config.activation_remat.apply(model)
        if config.compile_backend is not None:
            _compile_blocks(self.model_parts, backend=config.compile_backend)
        self.optimizers = self.engine.optim.optimizers
        if config.params_on_device:
            install_host_adamw(self.engine.optim)
        self.device = self.engine.device
        self.loss_fn = self.engine.loss_fn

    def load_checkpoint(self) -> None:
        if not self.engine.load_checkpoint():
            raise RuntimeError("no checkpoint was loaded, so the model's parameters have no values")
        w8a16.load_scales(self.model_parts, self.engine.state_dict_adapter, self.config.hf_assets_path)
        if self.config.load_frozen_towers:
            for part in self.model_parts:
                if hasattr(part, "load_frozen_towers"):  # config-access-exempt: optional multimodal model hook
                    part.load_frozen_towers(self.config.hf_assets_path)

    def _release_frozen_towers(self) -> None:
        for part in self.model_parts:
            if hasattr(part, "release_frozen_towers"):  # config-access-exempt: optional multimodal model hook
                part.release_frozen_towers()

    def release_state_dict_cache(self) -> None:
        """Call before moving the model to another device.

        torchtitan's checkpointer caches the model's state dict, and those tensors keep the storage a move leaves
        behind: a second copy of this rank's parameters. The next save rebuilds the cache.
        """
        self.checkpointer.states[MODEL].cached_state_dict = {}

    @property
    def checkpointer(self) -> CheckpointManager:
        return self.engine.checkpointer

    @property
    def step(self) -> int:
        return self.engine.num_completed_steps

    def padded_length(self, n_tokens: int) -> int:
        if self.parallelism.pp_enabled or not platforms.current_platform.dynamic_shapes:
            # PP stages exchange one shape, and a fixed-shape platform compiles a program per shape
            target = self.config.training.max_context_length
            if n_tokens > target:
                raise ValueError(
                    f"packed microbatch of {n_tokens} tokens exceeds --seq-length {target}, the fixed shape every "
                    "microbatch pads to"
                )
            return target
        sp_degree = self.parallelism.tp if self.parallelism.sp_enabled else 1
        if self.parallelism.cp_enabled:
            align = math.lcm(
                max(self.parallelism.cp * _FLEX_BLOCK, _CP_LENGTH_BUCKET), self.parallelism.cp * sp_degree
            )
        else:
            align = sp_degree
        return n_tokens + (align - n_tokens % align) % align

    def align_token_side_channel(self, tensor: torch.Tensor, pad_value: int, *, shard_tp: bool) -> torch.Tensor:
        missing = self.padded_length(tensor.shape[0]) - tensor.shape[0]
        if missing:
            pad = torch.full((missing, *tensor.shape[1:]), pad_value, dtype=tensor.dtype, device=tensor.device)
            tensor = torch.cat([tensor, pad], dim=0)
        axes = ("cp", "tp") if shard_tp and self.parallelism.sp_enabled else ("cp",)
        for axis in axes:
            mesh = self.parallelism.get_optional_mesh(axis)
            if mesh is None:
                continue
            if tensor.shape[0] % mesh.size():
                raise ValueError(
                    f"a {tensor.shape[0]}-token side channel does not divide across {mesh.size()} {axis} ranks"
                )
            tensor = tensor.chunk(mesh.size(), dim=0)[dist.get_rank(mesh.get_group())]
        return tensor

    def _microbatch_inputs(self, batches: list) -> list[tuple]:
        if self.parallelism.pp_enabled:
            expected = self.config.parallelism.num_pp_microbatches
            if len(batches) != expected:
                raise ValueError(
                    f"the PP schedule was built for {expected} microbatches per optimizer step "
                    f"but this step has {len(batches)}; global_batch_size / dp / "
                    "micro_batch_size must be constant (no dynamic batch sizing with PP)"
                )

        prepared = []
        for index, batch in enumerate(batches):
            tokens, positions = batch["tokens"].flatten(), batch["position_ids"].flatten()
            pad = self.padded_length(tokens.shape[0]) - tokens.shape[0]
            if pad:
                tokens = torch.nn.functional.pad(tokens, (0, pad), value=0)
                positions = torch.cat([positions, torch.arange(pad, device=positions.device, dtype=positions.dtype)])
            if self.config.true_on_policy:
                from miles.backends.torchtitan_utils import true_on_policy

                true_on_policy.check_microbatch(positions)
            input_dict: dict[str, object] = {
                "input": tokens.to(self.device),
                "labels": torch.full_like(tokens, index, dtype=torch.long, device=self.device),
                "positions": positions.to(self.device),
            }
            mrope_positions = batch.get("mrope_position_ids")
            if mrope_positions is not None:
                mrope_t3 = mrope_positions.squeeze(1).T.contiguous()
                if pad:
                    mrope_t3 = torch.cat([mrope_t3, mrope_t3.new_zeros((pad, mrope_t3.shape[1]))], dim=0)
                input_dict["mrope_positions"] = mrope_t3.to(self.device)
            multimodal_inputs = batch.get("multimodal_train_inputs")
            if multimodal_inputs:
                input_dict["multimodal_train_inputs"] = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in multimodal_inputs.items()
                }
            with self.parallelism.activate_spmd():
                prepared.append(
                    self.model_parts[0].preprocess_inputs(
                        input_dict,
                        parallelism_context=self.parallelism,
                        parallelism=self.config.parallelism,
                        max_num_documents=None,
                        max_context_length=self.config.training.max_context_length,
                    )
                )
        return prepared

    def _bypass_schedule_probe(self, *, has_backward: bool) -> None:
        if self._pipeline_will_infer_metadata(has_backward=has_backward):
            routing_replay.bypass_schedule_initialization(self.model_parts)

    def _pipeline_will_infer_metadata(self, *, has_backward: bool) -> bool:
        schedule = self.engine.pp_schedule
        if isinstance(schedule, PipelineScheduleSingle):
            forward_initialized = schedule._stage_forward_initialized
            backward_initialized = schedule._stage_backward_initialized
        else:
            forward_initialized = schedule._stages_forward_initialized
            backward_initialized = schedule._stages_backward_initialized
        return not forward_initialized or has_backward != backward_initialized

    def _pipeline_microbatches(self, prepared: list[tuple]) -> dict:
        return dict(
            arg_mbs=[(inputs,) for inputs, *_ in prepared] if self.engine.pp_has_first_stage else None,
            kwarg_mbs=[model_kwargs for _, _, model_kwargs, _ in prepared],
            target_mbs=[labels for _, labels, _, _ in prepared] if self.engine.pp_has_last_stage else None,
            losses=[] if self.engine.pp_has_last_stage else None,
            return_outputs=False,
        )

    def _valid_token_masks(self, batches: list) -> list[torch.Tensor | None]:
        has_capped = any(
            isinstance(m, AllGatherTokenDispatcher) and m.capacity_factor is not None
            for part in self.model_parts
            for m in part.modules()
        )
        if not has_capped:
            return [None] * len(batches)
        return [
            self.align_token_side_channel(torch.ones(batch["tokens"].numel(), dtype=torch.bool), pad_value=0).to(
                self.device
            )
            for batch in batches
        ]

    @contextlib.contextmanager
    def _pp_valid_token_masks(self, valid_masks: list[torch.Tensor | None], *, has_probe: bool):
        if all(m is None for m in valid_masks):
            yield
            return
        handles = []
        active_cm: dict[int, contextlib.AbstractContextManager] = {}
        for part in self.model_parts:
            part_id = id(part)
            state = {"idx": 0, "skip_probe": has_probe}

            def pre_hook(_mod, _args, _part_id=part_id, _state=state):
                if _state["skip_probe"]:
                    _state["skip_probe"] = False
                    mask = valid_masks[0]
                else:
                    mask = valid_masks[_state["idx"] % len(valid_masks)]
                    _state["idx"] += 1
                cm = valid_token_mask(mask)
                cm.__enter__()
                active_cm[_part_id] = cm

            def post_hook(_mod, _args, _out, _part_id=part_id):
                cm = active_cm.pop(_part_id, None)
                if cm is not None:
                    cm.__exit__(None, None, None)

            handles.append(part.register_forward_pre_hook(pre_hook))
            handles.append(part.register_forward_hook(post_hook))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            for cm in active_cm.values():
                cm.__exit__(None, None, None)

    def run_forward_backward(self, batches, loss_closure: Callable) -> list[dict]:
        batches = list(batches)
        self.loss_fn.arm(batches, loss_closure, is_training=True)
        prepared = self._microbatch_inputs(batches)
        valid_masks = self._valid_token_masks(batches)
        try:
            with routing_replay.consumption_guard(self.model_parts, len(batches)), self.parallelism.activate_spmd():
                if self.parallelism.pp_enabled:
                    has_probe = self._pipeline_will_infer_metadata(has_backward=True)
                    self._bypass_schedule_probe(has_backward=True)
                    microbatches = self._pipeline_microbatches(prepared)
                    with self._pp_valid_token_masks(valid_masks, has_probe=has_probe):
                        self.engine.pp_schedule.step(**microbatches)
                    for loss in microbatches["losses"] or []:
                        self.engine.loss += loss.detach()
                else:
                    for index, (inputs, labels, model_kwargs, _) in enumerate(prepared):
                        self._defer_gradient_reduction(is_last_microbatch=index == len(prepared) - 1)
                        with valid_token_mask(valid_masks[index]):
                            pred = self.model_parts[0](inputs, **model_kwargs)
                        loss, _ = self.loss_fn(pred, labels)
                        del pred
                        with spmd.no_typecheck():
                            loss.backward()
                        self.engine.loss += loss.detach()
        finally:
            self._release_frozen_towers()
        return self.loss_fn.collect() if self.has_last_stage() else []

    def run_forward(self, batches, compute: Callable) -> list:
        batches = list(batches)
        self.loss_fn.arm(batches, compute, is_training=False)
        prepared = self._microbatch_inputs(batches)
        valid_masks = self._valid_token_masks(batches)
        try:
            with routing_replay.consumption_guard(self.model_parts, len(batches)), self.parallelism.activate_spmd():
                if self.parallelism.pp_enabled:
                    has_probe = self._pipeline_will_infer_metadata(has_backward=False)
                    self._bypass_schedule_probe(has_backward=False)
                    with self._pp_valid_token_masks(valid_masks, has_probe=has_probe):
                        self.engine.pp_schedule.eval(**self._pipeline_microbatches(prepared))
                else:
                    for index, (inputs, labels, model_kwargs, _) in enumerate(prepared):
                        with valid_token_mask(valid_masks[index]):
                            pred = self.model_parts[0](inputs, **model_kwargs)
                        self.loss_fn(pred, labels)
                    self._reshard_kept_params()
        finally:
            self._release_frozen_towers()
        return self.loss_fn.collect() if self.has_last_stage() else []

    def _defer_gradient_reduction(self, *, is_last_microbatch: bool) -> None:
        # as TrainingEngine's own loop does: params stay gathered and grads local until the last microbatch
        root = self.model_parts[0]
        if self.config.parallelism.fsdp_defer_gradient_reduction and isinstance(root, FSDPModule):
            root.set_is_last_backward(is_last_microbatch)
            root.set_reshard_after_backward(is_last_microbatch)
            root.set_requires_gradient_sync(is_last_microbatch)

    def _reshard_kept_params(self) -> None:
        # params a forward-only pass left gathered (fsdp_reshard_after_forward="never") are freed once at its end
        if self.config.parallelism.fsdp_reshard_after_forward != "never":
            return
        for module in self.model_parts[0].modules():
            if isinstance(module, FSDPModule):
                module.reshard()

    def zero_grad(self) -> None:
        self.optimizers.zero_grad(set_to_none=True)
        self.engine.loss = torch.zeros((), device=self.device)

    def apply_optimizer_step(self) -> StepMetrics:
        grad_norm = self.engine.optim_step()
        return StepMetrics(
            grad_norm=float(grad_norm.item()), extra_metrics=self.engine.optim.lr_schedulers.get_metrics()
        )

    def configure_loss_reduction(self, *, gather_cp_logits: bool) -> None:
        dims = self.parallelism
        self.loss_fn.set_gradient_scale(1.0 / (dims.dp_replicate * dims.dp_shard * dims.cp))
        if not dims.cp_enabled:
            return
        torch._dynamo.config.recompile_limit = max(
            torch._dynamo.config.recompile_limit,
            2 * (self.config.training.max_context_length // _CP_LENGTH_BUCKET + 1),
        )
        self.loss_fn.set_context_parallel(self.parallelism.get_mesh("cp"), gather_cp_logits=gather_cp_logits)

    def configure_fixed_shape_compile(self, *, num_passes: int) -> None:
        """Each pass compiles once for the fixed shape; fullgraph blocks fail past dynamo's recompile limit."""
        if platforms.current_platform.dynamic_shapes:
            return
        # a second length would otherwise make dynamo mark the dimension dynamic, which the backend rejects
        torch._dynamo.config.automatic_dynamic_shapes = False
        # imported here: config imports this module
        from miles.backends.torchtitan_utils.config import TpuFlashInnerAttention

        # blocks of one class share a forward, and a class can guard on a per-block flag (DeepSeek-V3-style dense
        # first layers before MoE ones), so each class may hold two graphs per pass; true on-policy blocks share one
        # forward over three graphs: the first block, and the later ones with a gated-delta-net or an attention;
        # each attention window (full or sliding) is another kernel, so another graph of the same forward
        windows = {
            module.window_size
            for model in self.model_parts
            for module in model.modules()
            if isinstance(module, TpuFlashInnerAttention)
        }
        num_graphs = (3 if self.config.true_on_policy else 2) * max(len(windows), 1) * num_passes
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, num_graphs)
        if self.parallelism.ep_enabled:
            # RoutedExperts.forward pushes and pops the EP mesh on a Python list inside the compiled checkpointed
            # block; a compiled checkpoint refuses that write unless its recompute skips it
            torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True

    def has_last_stage(self) -> bool:
        return (not self.parallelism.pp_enabled) or self.engine.pp_has_last_stage

    def step_runner(self) -> "TrainerStepRunner":
        return TrainerStepRunner(self)


class TrainerStepRunner:
    def __init__(self, trainer: TitanTrainer):
        self.trainer = trainer

    def forward_only_step(self, batches, compute: Callable) -> list:
        return self.trainer.run_forward(batches, compute)

    def forward_backward_step(self, batches, loss_closure: Callable) -> list[dict]:
        return self.trainer.run_forward_backward(batches, loss_closure)

    def zero_grad(self) -> None:
        self.trainer.zero_grad()

    def apply_step(self) -> StepMetrics:
        return self.trainer.apply_optimizer_step()
