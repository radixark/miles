# Adapt from https://github.com/NVIDIA/Megatron-LM/blob/b1efb3c7126ef7615e8c333432d76e08038e17ff/pretrain_gpt.py
import inspect
import logging
from contextlib import nullcontext
from typing import Literal

import torch
from megatron.core import tensor_parallel
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.transformer.spec_utils import import_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import core_transformer_config_from_args

from miles.backends.training_utils.model_companion import ModelCompanionInstallationUtils
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.witness.module import install_witness
from miles.utils.function_registry import load_function
from miles.utils.megatron_bridge_utils import load_auto_bridge
from miles.utils.mxfp4_fake_qat import validate_moe_expert_fake_quant_config
from miles.utils.replay_base import routing_replay_manager

logger = logging.getLogger(__name__)


def _apply_bridge_runtime_config(provider, args: TrainerConfig) -> None:
    """Copy the runtime config from args onto a bridge-built provider.

    Bridge mode builds the model from the HF checkpoint and skips
    core_transformer_config_from_args, so command-line args never reach the
    provider. We copy only some fields, not all of args: the provider already
    holds the right values from the HF checkpoint, while args only has default
    values for model shape, dtype, and fields the provider set on purpose.
    Copying those would quietly break the model -- the bridge only logs a
    warning and keeps going, it does not fail. So we copy just the training,
    parallelism, memory, and numerics settings that really come from args. Put
    new training flags here, not spread across the code.
    """
    # imported here: conftest's apply_bridge_runtime_config fixture execs this function without the module's imports
    from miles.utils.megatron_bridge_utils import apply_dsa_backend_args, apply_pipeline_layout, apply_precision_args

    # Bridge providers may default to frozen parts (Qwen3-VL MoE freezes the language model and ViT);
    # start from fully trainable and let miles args freeze parts below.
    for freeze_field in ("freeze_language_model", "freeze_vision_model", "freeze_vision_projection"):
        if hasattr(
            provider, freeze_field
        ):  # config-access-exempt: external bridge providers expose model-specific freeze fields
            setattr(provider, freeze_field, False)

    # parallelism / sharding
    provider.tensor_model_parallel_size = args.backend.tensor_model_parallel_size
    provider.pipeline_model_parallel_size = args.backend.pipeline_model_parallel_size
    provider.expert_model_parallel_size = args.backend.expert_model_parallel_size
    provider.expert_tensor_parallel_size = args.backend.expert_tensor_parallel_size
    provider.sequence_parallel = args.backend.sequence_parallel
    provider.context_parallel_size = args.backend.context_parallel_size

    # loss / sequence handling
    provider.calculate_per_token_loss = args.backend.calculate_per_token_loss  # CP>1 VL models assert this
    provider.variable_seq_lengths = args.backend.variable_seq_lengths
    # Forwarded only when set: the flag defaults to off, and copying that would disable the fusion
    # Megatron-Bridge providers enable by default.
    if args.backend.cross_entropy_loss_fusion:
        provider.cross_entropy_loss_fusion = True
        provider.cross_entropy_fusion_impl = args.backend.cross_entropy_fusion_impl

    # The non-bridge path reads it from args through core_transformer_config_from_args.
    provider.mtp_detach_heads = args.backend.mtp_detach_heads

    # numerics (training infra, not model-defining)
    provider.attention_softmax_in_fp32 = args.backend.attention_softmax_in_fp32
    provider.gradient_accumulation_fusion = args.backend.gradient_accumulation_fusion
    provider.fp32_residual_connection = args.backend.fp32_residual_connection
    provider.deterministic_mode = args.backend.deterministic_mode

    # activation recompute (silently dropped before -> no checkpointing -> OOM at long context)
    provider.recompute_granularity = args.backend.recompute_granularity
    provider.recompute_method = args.backend.recompute_method
    provider.recompute_num_layers = args.backend.recompute_num_layers
    provider.recompute_modules = args.backend.recompute_modules

    # activation / memory offload
    provider.cpu_offloading_num_layers = args.backend.cpu_offloading_num_layers
    provider.distribute_saved_activations = args.backend.distribute_saved_activations
    # cpu_offloading is derived, set only when cpu_offloading_num_layers>0; guard its presence.
    if hasattr(
        args.backend, "cpu_offloading"
    ):  # config-access-exempt: Megatron creates this flag only when CPU offload is enabled
        provider.cpu_offloading = args.backend.cpu_offloading

    # communication overlap
    provider.tp_comm_overlap = args.backend.tp_comm_overlap

    # before the fake-QAT check below, which reads fp8 / fp4
    apply_precision_args(provider, args)

    # attention kernel selection
    provider.attention_backend = args.backend.attention_backend

    # The HF checkpoint can contain an MTP module even when this run trains only
    # the target model. An explicit runtime value, including None, overrides it.
    provider.mtp_num_layers = args.backend.mtp_num_layers
    # One MTP layer applied at every depth; without this the bridge builds one layer per depth, which a
    # one-layer checkpoint cannot load.
    provider.mtp_use_repeated_layer = args.backend.mtp_use_repeated_layer

    # TEGroupedLinear rounds the routed-expert weights onto this format's grid once per forward-backward pass.
    provider.moe_expert_fake_quant = args.routed_expert_qat
    if provider.moe_expert_fake_quant is not None:
        validate_moe_expert_fake_quant_config(provider)

    # MoE token dispatcher (same-name, always present)
    provider.moe_token_dispatcher_type = args.backend.moe_token_dispatcher_type

    # MoE training knobs: override only when explicitly set, else keep the provider's value
    if args.backend.moe_router_bias_update_rate is not None:
        provider.moe_router_bias_update_rate = args.backend.moe_router_bias_update_rate
    if args.backend.moe_router_load_balancing_type is not None:
        provider.moe_router_load_balancing_type = args.backend.moe_router_load_balancing_type
    if args.backend.moe_aux_loss_coeff is not None:
        provider.moe_aux_loss_coeff = args.backend.moe_aux_loss_coeff
    if args.backend.moe_z_loss_coeff is not None:
        provider.moe_z_loss_coeff = args.backend.moe_z_loss_coeff
    # Most bridge MoE providers default the fusion on; only an explicit --no-moe-permute-fusion turns it off.
    if args.no_moe_permute_fusion:
        provider.moe_permute_fusion = False

    apply_pipeline_layout(provider, args)
    apply_dsa_backend_args(provider, args)


_ROCM_TE_BGRADB_WRAPPER_INSTALLED = False
def _install_rocm_te_bgradb_fallback() -> None:
    """Wrap TE's `tex.generic_gemm` so that the bias-fused wgrad GEMM
    (HIPBLASLT_EPILOGUE_BGRADB) transparently falls back to the unfused
    path when hipBLASLt has no algorithm for the (M, N, K) being issued.

    On ROCm/gfx950 (MI350-355) hipBLASLt's algorithm catalog has holes in
    the BGRADB epilogue for some shapes (e.g. Qwen2.5-0.5B's QKV wgrad:
    BF16, M ~ max_tokens_per_gpu, N=1152, K=896), raising
    `RuntimeError: Unable to find any suitable algorithms` from
    `tex.generic_gemm`. We catch that specific error when the call is a
    bias-fused wgrad (bias != None, grad == True), retry the GEMM with
    bias=None (default epilogue, which has working algorithms for every
    shape we've seen on gfx950), and compute the bias gradient ourselves
    via `grad_output.sum(dim=0)`. Mathematically identical to BGRADB; just
    not fused into the same kernel.

    This keeps the full TE module stack (LayerNormLinear, fused norm+linear
    forward, etc.) and only diverges from TE's behaviour for the specific
    catalog miss, so there are no model-parameter-name changes and no perf
    cost when hipBLASLt has the algorithm.

    The wrapper is a no-op on non-ROCm platforms.
    """
    global _ROCM_TE_BGRADB_WRAPPER_INSTALLED
    if _ROCM_TE_BGRADB_WRAPPER_INSTALLED:
        return
    if torch.version.hip is None:
        _ROCM_TE_BGRADB_WRAPPER_INSTALLED = True
        return

    try:
        import transformer_engine_torch as tex
    except ImportError:
        logger.warning(
            "transformer_engine_torch not importable; skipping ROCm BGRADB "
            "fallback install."
        )
        _ROCM_TE_BGRADB_WRAPPER_INSTALLED = True
        return

    if getattr(tex, "_miles_rocm_bgradb_wrapped", False):
        _ROCM_TE_BGRADB_WRAPPER_INSTALLED = True
        return

    original_generic_gemm = tex.generic_gemm

    # Index layout of positional args to tex.generic_gemm, mirrored from
    # transformer_engine/pytorch/cpp_extensions/gemm.py::general_gemm:
    #   0: A, 1: transa, 2: B, 3: transb, 4: out, 5: quantization_params,
    #   6: out_dtype, 7: bias, 8: bias_dtype, 9: gelu, 10: gelu_in,
    #   11: grad, 12: workspace, 13: workspace_size, 14: accumulate,
    #   15: use_split_accumulator
    _BIAS_IDX = 7
    _GRAD_IDX = 11
    _B_IDX = 2

    def wrapped_generic_gemm(*args, **kwargs):
        try:
            return original_generic_gemm(*args, **kwargs)
        except RuntimeError as e:
            if "Unable to find any suitable algorithms" not in str(e):
                raise
            # Only fall back when this is the bias-fused wgrad case.
            if len(args) <= _GRAD_IDX:
                raise
            bias = args[_BIAS_IDX]
            grad = args[_GRAD_IDX]
            if bias is None or not grad:
                raise
            logger.warning(
                "hipBLASLt has no algorithm for the bias-fused wgrad GEMM "
                "(HIPBLASLT_EPILOGUE_BGRADB) at this shape; retrying with "
                "bias=None and computing bias_grad via sum(dim=0)."
            )
            # Retry the GEMM without the bias-grad epilogue.
            new_args = list(args)
            new_args[_BIAS_IDX] = None
            out, _, gelu_input, extra_output = original_generic_gemm(*new_args, **kwargs)
            # TE issues this call with layout="NT" for wgrad: B is the
            # grad_output, shape (M, N). The BGRADB epilogue would have
            # computed bias_grad = B.sum over M -> (N,). Replicate that.
            B = args[_B_IDX]
            bias_dtype = bias.dtype if hasattr(bias, "dtype") else B.dtype
            bias_grad = B.sum(dim=0).to(dtype=bias_dtype)
            return out, bias_grad, gelu_input, extra_output

    tex.generic_gemm = wrapped_generic_gemm
    tex._miles_rocm_bgradb_wrapped = True
    _ROCM_TE_BGRADB_WRAPPER_INSTALLED = True
    logger.info(
        "Installed ROCm BGRADB fallback wrapper around "
        "transformer_engine_torch.generic_gemm."
    )


# Install the ROCm BGRADB fallback as soon as this module is imported, before
# any model is built so that TE backwards passes go through the wrapper.
_install_rocm_te_bgradb_fallback()


# Adapt from https://github.com/volcengine/verl/blob/c3b20575d2bc815fcccd84bddb4c0401fc4b632b/verl/models/llama/megatron/layers/parallel_linear.py#L82
class LinearForLastLayer(torch.nn.Linear):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        bias: bool = True,
    ) -> None:
        super().__init__(in_features=input_size, out_features=output_size, bias=bias)
        self.sequence_parallel = config.sequence_parallel
        if self.sequence_parallel:
            self.weight.sequence_parallel = True

        self.weight.data.normal_(mean=0.0, std=0.02)
        if bias:
            self.bias.data.zero_()

    def forward(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
    ) -> tuple[torch.Tensor, None]:
        logits = super().forward(input_)
        logits = logits.float()
        if self.sequence_parallel:
            logits = tensor_parallel.gather_from_sequence_parallel_region(logits, tensor_parallel_output_grad=False)
        return logits, None


def get_model_provider_func(
    args: TrainerConfig,
    role: Literal["actor", "critic"] = "actor",
):
    # Support custom model provider path (similar to --custom-rm-path for reward models)
    if (custom_model_provider_path := args.custom_model_provider_path) is not None:

        def wrapped_model_provider(
            pre_process: bool = True,
            post_process: bool = True,
            vp_stage: int | None = None,
            config: TransformerConfig | None = None,
            pg_collection=None,
        ) -> GPTModel:
            assert config is None, "miles builds the config from args, so it expects config to be None"
            custom_model_provider = load_function(custom_model_provider_path)
            # Check if the custom provider supports vp_stage parameter
            parameters = inspect.signature(custom_model_provider).parameters
            provider_kwargs = {}
            if "args" in parameters:
                fn_args = compute_custom_function_config(args, custom_model_provider_path)
                provider_kwargs["args"] = fn_args
            has_vp_stage = "vp_stage" in parameters
            if has_vp_stage:
                model = custom_model_provider(
                    pre_process=pre_process, post_process=post_process, vp_stage=vp_stage, **provider_kwargs
                )
            else:
                model = custom_model_provider(pre_process=pre_process, post_process=post_process, **provider_kwargs)
            # Apply critic output layer if needed
            if post_process and role == "critic":
                model.output_layer = LinearForLastLayer(
                    input_size=model.config.hidden_size, output_size=1, config=model.config
                )
            _maybe_install_witness(args, model, vp_stage=vp_stage)
            return model

        return wrapped_model_provider

    if args.megatron_to_hf_mode == "bridge":
        bridge = load_auto_bridge(args.hf_checkpoint)
        provider = bridge.to_megatron_provider(load_weights=False)
        _apply_bridge_runtime_config(provider, args)
        if role == "critic":
            provider.share_embeddings_and_output_weights = False
        provider.finalize()

        def wrapped_bridge_provider(
            pre_process: bool = True,
            post_process: bool = True,
            vp_stage: int | None = None,
            config: TransformerConfig | None = None,
            pg_collection=None,
        ) -> GPTModel:
            assert config is None, "miles builds the config from args, so it expects config to be None"
            # PP>1 paths in megatron.bridge providers (e.g. mamba_provider) read
            # self._pg_collection.pp during provide(); without forwarding the
            # caller's pg_collection here, those code paths hit AttributeError.
            if pg_collection is not None:
                provider._pg_collection = pg_collection
            model = provider.provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
            if post_process and role == "critic":
                model.output_layer = LinearForLastLayer(
                    input_size=model.config.hidden_size, output_size=1, config=model.config
                )
            assert not args.enable_witness, "Witness is not supported yet in this mode"
            ModelCompanionInstallationUtils.install(model=model, chunk_index=vp_stage or 0)
            # Gemma-4 forward returns (logits, loss_mask); keep logits only.
            _bridge_forward = model.forward

            def _logits_only_forward(*args, **kwargs):
                out = _bridge_forward(*args, **kwargs)
                return out[0] if isinstance(out, tuple) else out

            model.forward = _logits_only_forward
            return model

        return wrapped_bridge_provider

    def model_provider(
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
        config: TransformerConfig | None = None,
        pg_collection=None,
    ) -> GPTModel:
        """Builds the model.

        If you set the use_legacy_models to True, it will return the legacy GPT model and if not the mcore GPT model.

        Args:
            pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
            post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.


        Returns:
            Union[GPTModel, megatron.legacy.model.GPTModel]: The returned model
        """
        use_te = args.backend.transformer_impl == "transformer_engine"

        # Experimental loading arguments from yaml
        assert config is None, "miles builds the config from args, so it expects config to be None"
        config = core_transformer_config_from_args(args.backend)

        if args.backend.spec is not None:
            transformer_layer_spec = import_module(args.backend.spec)
            # Allow the spec to be a function so that user can use customized Megatron easier.
            if callable(transformer_layer_spec):
                transformer_layer_spec = transformer_layer_spec(args, config, vp_stage)
        else:
            if args.backend.num_experts:
                # Define the decoder block spec
                kwargs = {
                    "use_transformer_engine": use_te,
                }
                if vp_stage is not None:
                    kwargs["vp_stage"] = vp_stage
                transformer_layer_spec = get_gpt_decoder_block_spec(config, **kwargs)
            else:
                # Define the decoder layer spec
                if use_te:
                    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                        num_experts=args.backend.num_experts,
                        moe_grouped_gemm=args.backend.moe_grouped_gemm,
                        qk_layernorm=args.backend.qk_layernorm,
                        multi_latent_attention=args.backend.multi_latent_attention,
                    )
                else:
                    transformer_layer_spec = get_gpt_layer_local_spec(
                        num_experts=args.backend.num_experts,
                        moe_grouped_gemm=args.backend.moe_grouped_gemm,
                        qk_layernorm=args.backend.qk_layernorm,
                        multi_latent_attention=args.backend.multi_latent_attention,
                        normalization=args.backend.normalization,
                        use_kitchen=config.use_kitchen,
                        use_kitchen_attention=config.use_kitchen_attention,
                        kitchen_attention_backend=config.kitchen_attention_backend,
                    )

        build_model_context = nullcontext
        build_model_context_args = {}
        if args.backend.fp8_param_gather:
            try:
                from transformer_engine.pytorch import fp8_model_init

                build_model_context = fp8_model_init
                build_model_context_args["enabled"] = True

                # Check if fp8_model_init supports preserve_high_precision_init_val
                if "preserve_high_precision_init_val" in inspect.signature(fp8_model_init).parameters:
                    build_model_context_args["preserve_high_precision_init_val"] = True
            except Exception as e:
                raise RuntimeError(
                    "--fp8-param-gather requires `fp8_model_init` from TransformerEngine, but not found."
                ) from e

        kwargs = {
            "config": config,
            "transformer_layer_spec": transformer_layer_spec,
            "vocab_size": args.backend.padded_vocab_size,
            "max_sequence_length": args.backend.max_position_embeddings,
            "pre_process": pre_process,
            "post_process": post_process,
            "fp16_lm_cross_entropy": args.backend.fp16_lm_cross_entropy,
            "parallel_output": True,
            "share_embeddings_and_output_weights": role != "critic"
            and not args.backend.untie_embeddings_and_output_weights,
            "position_embedding_type": args.backend.position_embedding_type,
            "rotary_percent": args.backend.rotary_percent,
            "rotary_base": args.backend.rotary_base,
            "rope_scaling": args.backend.use_rope_scaling,
        }

        if vp_stage is not None:
            kwargs["vp_stage"] = vp_stage

        if args.backend.mtp_num_layers:
            from megatron.core.models.gpt.gpt_layer_specs import get_gpt_mtp_block_spec

            mtp_kwargs = {
                "use_transformer_engine": use_te,
            }
            if vp_stage is not None:
                mtp_kwargs["vp_stage"] = vp_stage

            # hard code here to skip r3 registration for mtp layers
            # getattr is required to avoid ckpt conversion errors
            if args.use_rollout_routing_replay:
                prev_routing_replay_enabled = routing_replay_manager.enabled
                routing_replay_manager.enabled = False
                logger.warning(
                    "Rollout routing replay is not applicable for MTP modules, so skipped replay registration"
                )
            mtp_block_spec = get_gpt_mtp_block_spec(config, transformer_layer_spec, **mtp_kwargs)
            kwargs["mtp_block_spec"] = mtp_block_spec
            if args.use_rollout_routing_replay:
                # restore instead of forcing True: the critic role keeps the manager disabled
                routing_replay_manager.enabled = prev_routing_replay_enabled

        with build_model_context(**build_model_context_args):
            model = GPTModel(**kwargs)

        _maybe_freeze_native_dsa_indexer(args, model)

        if post_process and role == "critic":
            model.output_layer = LinearForLastLayer(input_size=config.hidden_size, output_size=1, config=config)

        _maybe_install_witness(args, model, vp_stage=vp_stage)

        return model

    return model_provider


def _maybe_freeze_native_dsa_indexer(args: TrainerConfig, model: GPTModel) -> None:
    if args.dsa_impl == "megatron" and model.config.dsa_indexer_loss_coeff == 0:
        # Native DSA runs its indexer under no_grad without the auxiliary objective.
        # Exclude these unused parameters from DDP and optimizer weight decay.
        for name, parameter in model.named_parameters():
            if ".self_attention.core_attention.indexer." in name:
                parameter.requires_grad_(False)


def _maybe_install_witness(
    args: TrainerConfig,
    model: GPTModel,
    *,
    vp_stage: int | None,
) -> None:
    ModelCompanionInstallationUtils.install(model=model, chunk_index=vp_stage or 0)
    if args.enable_witness:
        install_witness(
            model,
            buffer_size=args.witness_buffer_size,
            sequence_parallel=getattr(
                model.config, "sequence_parallel", False
            ),  # config-access-exempt: third-party providers differ in sequence_parallel support
        )
