import logging
import os
from contextlib import contextmanager, nullcontext
from functools import partial

import torch
import torch.distributed as dist

from miles.backends.fsdp_utils import checkpoint
from miles.backends.fsdp_utils.adaptations import routing_replay
from miles.backends.fsdp_utils.adaptations.packing import keep_packing_kwargs_out_of_vision
from miles.backends.fsdp_utils.adaptations.trie.attention import (
    FLASH_ATTN_MODULES,
    TrieAttentionArgs,
    register_trie_attention,
    trie_attn_implementation,
    validate_trie_model,
)
from miles.backends.fsdp_utils.adaptations.trie.linear_attention import install_trie_linear_attention
from miles.backends.fsdp_utils.config import FsdpArgsNamespace
from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.training_utils.checkpoint.pending_save import PendingSave
from miles.backends.training_utils.metrics import train_token_reporter
from miles.backends.training_utils.parallel import get_parallel_state, set_parallel_state
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.backends.training_utils.torch_native.step_runner import LinearStepRunner, StepMetrics
from miles.platforms import current_platform
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.context_utils import with_defer
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.profile_utils import TrainProfiler
from miles.utils.replay_base import routing_replay_manager
from miles.utils.timer import Timer
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.workers.rpc.common.wire_types import Pickled

from .adaptations.config_checks import validate_hf_config
from .adaptations.precision import apply_fp32_master, default_precision_policy, precision_forward_context
from .adaptations.specs import resolve_arch_adapter
from .hf_weight_iterator import FSDPHfWeightIterator
from .lr_scheduler import get_lr_scheduler
from .parallel import create_fsdp_parallel_state
from .plugins.hf_kernels import HubKernels

logger = logging.getLogger(__name__)


class FSDPTrainRayActor(TorchNativeTrainRayActor):
    backend_name = "fsdp"

    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: MegatronCkptLoadConfig | None = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int | None:  # type: ignore[override]
        assert ckpt_load_config is None
        assert isinstance(args.backend, FsdpArgsNamespace)
        super()._init_common(args, role, with_ref, with_opd_teacher=with_opd_teacher)

        # Unsupported
        assert recv_ckpt_src_rank is None
        assert indep_dp_info.quorum_id == 0
        assert indep_dp_store_addr is None

        if args.dumper_enable:
            from sglang.srt.debug_utils.dumper import dumper

            dumper.apply_source_patches()

        # Setup ParallelState for both CP and non-CP cases
        set_parallel_state(create_fsdp_parallel_state(args))

        torch.manual_seed(args.backend.seed)

        if self.args.debug_rollout_only:
            return 0

        self.optimizer_cpu_offload = self.args.backend.optimizer_cpu_offload
        # argument parsing turns offload-train off: CPU offload already keeps the state on the host
        assert not (self.args.offload_train and self.optimizer_cpu_offload)

        if dist.get_rank() == 0:
            init_tracking(args, primary=False)

        if self.args.start_rollout_id is None:
            self.args.start_rollout_id = 0

        self.prof = TrainProfiler(args)

        self.load_hf_assets(with_processor=True)

        self.arch_adapter = resolve_arch_adapter(self.hf_config)
        validate_hf_config(self.hf_config, verified=self.arch_adapter.verified, rank=dist.get_rank())
        if args.trie_packing:
            self._prepare_trie_packing(args)
        self.precision_policy = self.arch_adapter.resolve_precision(default_precision_policy(args), args)

        routing_replay.enable(args)

        self.arch_adapter.patch_classes(args)

        # Collective across all ranks; inert unless --kernel-backend hub.
        self.hub_kernels = HubKernels.prepare(self.args)

        # backend-level true-on-policy setup (batch-invariant ops)
        self._enable_true_on_policy_optimizations(args)

        model = self._load_hf_model(self.args.hf_checkpoint, keep_fp32_master=self.precision_policy.keep_fp32_master)
        routing_replay.install(model, self.arch_adapter.routing_replay)

        model.train()

        full_state = model.state_dict()

        model = apply_fsdp2(
            model,
            mesh=get_parallel_state().get_mesh("fsdp"),
            cpu_offload=self.optimizer_cpu_offload,
            args=self.args,
            param_dtype=self.precision_policy.param_dtype,
            reduce_dtype=self.precision_policy.reduce_dtype,
        )

        model = self._fsdp2_load_full_state_dict(
            model,
            full_state,
            get_parallel_state().get_mesh("fsdp"),
            cpu_offload=True if self.optimizer_cpu_offload else None,
        )

        self.model = model

        if args.backend.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        if args.backend.optimizer == "adam":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=args.backend.lr,
                betas=(args.backend.adam_beta1, args.backend.adam_beta2),
                eps=args.backend.adam_eps,
                weight_decay=args.backend.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {args.backend.optimizer}. Supported options: 'adam'")

        # Initialize LR scheduler
        self.lr_scheduler = get_lr_scheduler(args, self.optimizer)

        self.global_step = 0
        self.micro_step = 0
        self._async_save_groups = (
            {dirname: dist.new_group(backend="gloo") for dirname in checkpoint.DCP_DIRNAMES}
            if args.backend.async_save
            else None
        )

        checkpoint_payload = checkpoint.load(self)

        # Create separate ref model if needed (kept in CPU until needed)
        self.ref_model = None
        if with_ref:
            self.ref_model = self._create_ref_model(args.ref_load)
            self.ref_runner = LinearStepRunner(partial(self._logprob_forward, self.ref_model))
        self.model_parts = [self.model]
        self.optimizers = [self.optimizer]

        self.weight_updater = self._build_weight_updater(self.model, FSDPHfWeightIterator.build)

        checkpoint.finalize_load(self, checkpoint_payload)

        self.max_tokens_per_gpu = args.max_tokens_per_gpu

        if self.args.offload_train:
            self.sleep()

        self._restore_published_weight_version(int(self.args.start_rollout_id))

        self.prof.on_init_end()

        return int(self.args.start_rollout_id)

    def _has_image_text_to_text_impl(self) -> bool:
        if not hasattr(
            self.hf_config, "vision_config"
        ):  # config-access-exempt: HF text-only configurations omit vision_config
            return False
        auto_map = getattr(
            self.hf_config, "auto_map", None
        )  # config-access-exempt: HF configurations without custom auto classes omit auto_map
        return not auto_map or "AutoModelForImageTextToText" in auto_map

    def _prepare_trie_packing(self, args) -> None:
        """Register trie attention for --trie-packing, refusing a model or setup it cannot run."""
        # trie attention takes the place of the configured attention implementation and calls flash-attn's kernels
        # itself: sliding windows on the flash-attn the configured one names, full attention on FlashAttention 4. So
        # refuse an implementation that names no flash-attn rather than silently override it
        if args.backend.attn_implementation not in FLASH_ATTN_MODULES:
            raise ValueError(
                "--trie-packing calls flash-attn's kernels for attention (sliding windows on the flash-attn that "
                "attn_implementation names, full attention on FlashAttention 4), so attn_implementation must be one "
                f"of {sorted(FLASH_ATTN_MODULES)}; got {args.backend.attn_implementation!r}"
            )
        register_trie_attention(args.backend.attn_implementation)
        validate_trie_model(self.hf_config.get_text_config())

    def _get_model_cls(self):
        if self._has_image_text_to_text_impl():
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText
        else:
            import transformers
            from transformers import AutoModelForCausalLM
            from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

            # Resolve natively-supported archs by model_type string: AutoConfig/AutoModel registries can
            # be re-registered at runtime (sglang vendors a nemotron_h config whose hybrid_override_pattern
            # parsing mis-places the attention layers), which would silently train a mis-shaped model.
            native_cls_name = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(
                getattr(self.hf_config, "model_type", "")
            )  # config-access-exempt: model-family schemas differ in optional model_type metadata
            if native_cls_name is not None:
                return getattr(
                    transformers, native_cls_name
                )  # config-access-exempt: attribute selected at runtime from native_cls_name
            return AutoModelForCausalLM

    def _load_hf_model(self, checkpoint_path: str, *, keep_fp32_master: bool) -> torch.nn.Module:
        """Build the HF model and apply the architecture's corrections; shared by the actor and ref model."""
        model, n = self._build_model_with_attn_bridge(checkpoint_path, self._get_init_weight_context_manager())
        if n > 0:
            logger.info(
                f"[Rank {dist.get_rank()}] Applied triton attention patch to {n} layer(s) of {checkpoint_path}"
            )

        self.arch_adapter.patch_model(model, self.args)
        self.hub_kernels.bind(model)
        if self.args.trie_packing:
            keep_packing_kwargs_out_of_vision(model)
            install_trie_linear_attention(model)
        if keep_fp32_master:
            model = apply_fp32_master(model, self.precision_policy.sync_dtype_resolver)
        return model

    def _build_model_with_attn_bridge(self, checkpoint_path: str, init_context):
        """Build HF model and optionally apply Triton attention bridge patch."""
        if SNAPSHOT_TESTING_ENABLED:
            ConfigSnapshotDumper.dump(
                stage="checkpoint_load", config={"args": self.args, "load": checkpoint_path, "format": "hf"}
            )
        # ROCm-only: on other platforms "triton" falls through to from_pretrained, which rejects
        # it exactly as it did before this path existed.
        use_triton_bridge = self.args.backend.attn_implementation == "triton" and torch.version.hip is not None
        effective_attn = "eager" if use_triton_bridge else self.args.backend.attn_implementation
        if self.args.trie_packing:
            effective_attn = trie_attn_implementation(self.hf_config, effective_attn)

        with init_context():
            model = self._get_model_cls().from_pretrained(
                checkpoint_path,
                trust_remote_code=True,
                attn_implementation=effective_attn,
            )

        patched_layers = 0
        if use_triton_bridge:
            from .sglang_attn_bridge.hf_sglang_triton_patch import apply_sglang_triton_attention_patch

            patched_layers = apply_sglang_triton_attention_patch(model)
        return model, patched_layers

    def _enable_true_on_policy_optimizations(self, args):
        """Backend-level true-on-policy setup (batch-invariant ops), gated on the run mode."""
        if args.true_on_policy_mode:
            from sglang.srt.batch_invariant_ops import enable_batch_invariant_mode

            logger.info("FSDPTrainRayActor call enable_batch_invariant_mode for true-on-policy")
            enable_batch_invariant_mode(
                # In Qwen3, rope `inv_freq_expanded.float() @ position_ids_expanded.float()` uses bmm
                # and disabling it will make it aligned
                enable_bmm=False,
            )

    def _get_init_weight_context_manager(self):
        """Context manager for model init: meta device (no allocation) on non-rank-0, EXCEPT when
        tie_word_embeddings=True (meta tensors hang there) -- then full CPU load on all ranks.

        Ref: verl/utils/fsdp_utils.py::get_init_weight_context_manager
        """
        from accelerate import init_empty_weights

        use_meta_tensor = not self.hf_config.tie_word_embeddings

        def cpu_init_weights():
            return torch.device("cpu")

        if use_meta_tensor:
            # Rank 0: CPU, others: meta device (memory efficient for large models)
            return init_empty_weights if dist.get_rank() != 0 else cpu_init_weights
        else:
            logger.info(f"[Rank {dist.get_rank()}] tie_word_embeddings=True, loading full model to CPU on all ranks")
            return cpu_init_weights

    def _fsdp2_load_full_state_dict(self, model, full_state, device_mesh, cpu_offload):
        """Load the full state dict into the FSDP2 model, broadcasting rank-0 weights to all ranks
        (so only rank 0 reads from disk).

        Ref: verl/utils/fsdp_utils.py::fsdp2_load_full_state_dict
        """
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

        # Rank 0: move with weights, others: allocate empty tensors on device
        if dist.get_rank() == 0:
            model = model.to(device=current_platform.current_device(), non_blocking=True)
        else:
            # to_empty creates tensors on device without initializing memory
            model = model.to_empty(device=current_platform.current_device())

        is_cpu_offload = cpu_offload is not None
        options = StateDictOptions(full_state_dict=True, cpu_offload=is_cpu_offload, broadcast_from_rank0=True)

        set_model_state_dict(model, full_state, options=options)

        # set_model_state_dict will not broadcast buffers, so we need to broadcast them manually.
        for _name, buf in model.named_buffers():
            dist.broadcast(buf, src=0)

        if is_cpu_offload:
            model.to("cpu", non_blocking=True)
            for buf in model.buffers():
                buf.data = buf.data.to(current_platform.current_device())

        return model

    def _save_checkpoint(self, rollout_id: int, *, save_root: str) -> PendingSave | None:
        return checkpoint.save(self, rollout_id, save_root=save_root, async_save_groups=self._async_save_groups)

    @contextmanager
    def _ref_context(self):
        if self.ref_model is None:
            yield
            return

        if not self.optimizer_cpu_offload:
            self.model.cpu()
            torch.accelerator.empty_cache()
            dist.barrier(group=get_gloo_group())
        self.ref_model.eval()
        try:
            yield
        finally:
            torch.accelerator.empty_cache()
            dist.barrier(group=get_gloo_group())
            if not self.optimizer_cpu_offload:
                self.model.to(current_platform.current_device())
                dist.barrier(group=get_gloo_group())

    def _logprob_forward(self, model: torch.nn.Module, batch: dict) -> torch.Tensor:
        """No-grad forward. Logits stay in native bf16; the loss path upcasts
        per-response chunks, which avoids a full-vocab fp32 tensor."""
        model_args = self._get_model_inputs_args(batch)
        with precision_forward_context(self.precision_policy):
            return model(**model_args).logits

    def _step_runner(self) -> LinearStepRunner:
        return LinearStepRunner(self._forward, self._zero_grad, self._apply_step)

    def _before_train(self) -> None:
        if SNAPSHOT_TESTING_ENABLED and not self._config_snapshot_train_recorded:
            ConfigSnapshotDumper.dump(stage="train_first_step", config={"args": self.args, "role": self.role})
            self._config_snapshot_train_recorded = True

    def _after_rollout(self, rollout_id: int, rollout_data) -> None:
        train_token_reporter.report_train_tokens(self.args, rollout_id=rollout_id, rollout_data=rollout_data)

        if (
            self.args.ref_update_interval is not None
            and (rollout_id + 1) % self.args.ref_update_interval == 0
            and self.ref_model is not None
        ):
            if dist.get_rank() == 0:
                logger.info(f"Updating ref model at rollout_id {rollout_id}")
            actor_state = self.model.state_dict()
            self.ref_model.load_state_dict(actor_state)
            self.ref_model.cpu()

    def _forward(self, batch: dict) -> torch.Tensor:
        """The training pass brackets each real forward in ``replay_forward`` so
        activation-checkpoint recompute keeps the backward cursor to itself."""
        model_args = self._get_model_inputs_args(batch)
        replaying = routing_replay_manager.stage == routing_replay.REPLAY_BACKWARD
        replay_stage = routing_replay.stage(routing_replay.REPLAY_FORWARD) if replaying else nullcontext()
        with replay_stage, precision_forward_context(self.precision_policy):
            return self.model(**model_args).logits

    def _zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def _apply_step(self) -> StepMetrics:
        clip_grad = self.args.backend.clip_grad
        if clip_grad > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)
        else:  # Megatron's convention: a limit of 0 or below disables clipping.
            grad_norm = torch.nn.utils.get_total_norm(p.grad for p in self.model.parameters() if p.grad is not None)
        grad_norm = grad_norm.full_tensor()
        self.optimizer.step()
        self.lr_scheduler.step()
        return StepMetrics(
            grad_norm=float(grad_norm.item()),
            extra_metrics={f"lr-pg_{i}": group["lr"] for i, group in enumerate(self.optimizer.param_groups)},
        )

    def _create_ref_model(self, ref_load_path: str | None):
        """Create a separate FSDP2 ref model. ALWAYS uses CPUOffloadPolicy (regardless of the actor's
        offload setting) to save memory. Raises if ``ref_load_path`` is None or not a directory."""
        if ref_load_path is None:
            raise ValueError("ref_load_path must be provided when loading reference model")

        if os.path.isdir(ref_load_path):
            logger.info(f"[Rank {dist.get_rank()}] Creating separate ref model from {ref_load_path}")

            # The ref model never trains, so it keeps fp32 weights only when fp32 is also the compute dtype.
            ref_model = self._load_hf_model(
                ref_load_path,
                keep_fp32_master=self.precision_policy.keep_fp32_master
                and self.precision_policy.param_dtype is torch.float32,
            )
            full_state = ref_model.state_dict()

            # Always use CPUOffloadPolicy for reference, let FSDP2 handle the offload. It is faster than model.cpu().
            ref_model = apply_fsdp2(
                ref_model,
                mesh=get_parallel_state().get_mesh("fsdp"),
                cpu_offload=True,
                args=self.args,
                param_dtype=self.precision_policy.param_dtype,
                reduce_dtype=self.precision_policy.reduce_dtype,
            )
            ref_model = self._fsdp2_load_full_state_dict(
                ref_model,
                full_state,
                get_parallel_state().get_mesh("fsdp"),
                cpu_offload=True,
            )

            logger.info(f"[Rank {dist.get_rank()}] Reference model created with FSDP2 CPUOffloadPolicy")
            return ref_model
        else:
            raise NotImplementedError(f"Loading from checkpoint file {ref_load_path} not yet implemented")

    def _get_model_inputs_args(self, batch: dict) -> dict:
        if self.args.trie_packing:
            return {
                "input_ids": batch["tokens"],
                "position_ids": batch["position_ids"],
                # trie attention masks itself; its registered mask function builds none
                "attention_mask": None,
                "use_cache": False,
                "miles_trie_attn_args": TrieAttentionArgs(batch["trie_layout"], batch["tokens"].device),
                # only the rows that predict a response, back to back (response_only_logits)
                "logits_to_keep": batch["logits_to_keep"],
                **(batch.get("multimodal_train_inputs") or {}),
            }
        model_args = {
            "input_ids": batch["tokens"],
            "position_ids": batch["position_ids"],
            "attention_mask": None,
            # the ref model would otherwise cache, and NemotronH's packed-document reset skips cached forwards
            "use_cache": False,
        }

        model_args.update(
            self.arch_adapter.packing_kwargs(
                cu_seqlens=batch["cu_seqlens"],
                cu_seqlens_host=batch["cu_seqlens_host"],
                max_seqlen=batch["max_seqlen"],
                num_documents=len(batch["unconcat_tokens"]),
            )
        )

        if batch.get("response_only_logits"):
            # only the rows that predict a response, back to back (--response-only-logits)
            model_args["logits_to_keep"] = batch["logits_to_keep"]

        if batch.get("multimodal_train_inputs"):
            model_args.update(batch["multimodal_train_inputs"])

        return model_args


@torch.no_grad()
def apply_fsdp2(model, mesh=None, cpu_offload=False, *, args, param_dtype=None, reduce_dtype=None):
    """Apply FSDP2 (fully_shard) to the model.

    ``cpu_offload`` offloads params/grads/optimizer to CPU (the optimizer step runs on CPU).
    ``param_dtype``/``reduce_dtype`` are the MixedPrecisionPolicy dtypes; None falls back to the
    args-based default (bf16 / fp32, or fp16 param when args.backend.fp16).

    Ref: https://github.com/volcengine/verl/blob/main/verl/utils/fsdp_utils.py
    """
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    offload_policy = CPUOffloadPolicy() if cpu_offload else None

    layer_cls_to_wrap = model._no_split_modules
    assert len(layer_cls_to_wrap) > 0 and next(iter(layer_cls_to_wrap)) is not None

    modules = [
        module
        for name, module in model.named_modules()
        if module.__class__.__name__ in layer_cls_to_wrap
        or (isinstance(module, torch.nn.Embedding) and not model.config.tie_word_embeddings)
    ]

    if param_dtype is None:
        param_dtype = torch.float16 if args.backend.fp16 else torch.bfloat16
    if reduce_dtype is None:
        reduce_dtype = torch.float32

    logger.info(f"FSDP MixedPrecision Policy: param_dtype={param_dtype}, reduce_dtype={reduce_dtype}")

    fsdp_kwargs = {
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
        ),
        "offload_policy": offload_policy,
        "mesh": mesh,
    }

    # fully_shard each layer first, then the root model
    for module in modules:
        fully_shard(module, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)

    return model
