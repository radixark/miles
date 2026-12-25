from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.backends.megatron_utils.lora.bridge import _setup_lora_model_via_bridge
from miles.backends.megatron_utils.model_provider import _apply_bridge_runtime_config


class TestLoraBridgeBackendConfiguration:
    @pytest.mark.parametrize(
        "optimizer,multi_lora,use_distributed", [("adam", False, True), ("Muon", False, False), ("adam", True, False)]
    )
    def test_provider_and_ddp_construction_use_backend_owned_training_options(
        self, bridge_args: Namespace, bridge_provider: object, optimizer: str, multi_lora: bool, use_distributed: bool
    ) -> None:
        """LoRA model construction forwards backend options to its actual provider and DDP boundary."""
        bridge_args.backend.optimizer = optimizer
        bridge_args.multi_lora = multi_lora

        [provider] = _setup_lora_model_via_bridge(bridge_args)

        assert provider is bridge_provider
        for field in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "expert_model_parallel_size",
            "expert_tensor_parallel_size",
            "sequence_parallel",
            "virtual_pipeline_model_parallel_size",
            "context_parallel_size",
            "gradient_accumulation_fusion",
            "recompute_granularity",
            "recompute_method",
            "recompute_num_layers",
            "recompute_modules",
            "distribute_saved_activations",
            "attention_backend",
            "moe_router_dtype",
            "moe_router_use_torch_mm",
        ):
            assert vars(provider)[field] == vars(bridge_args.backend)[field]
        assert provider.bias_activation_fusion is True
        assert provider.apply_rope_fusion is False
        assert provider.num_layers_in_first_pipeline_stage == 2
        assert provider.num_layers_in_last_pipeline_stage == 3
        assert provider.dsa_kernel_backend == "flash_mla"
        assert provider.ddp_config.use_distributed_optimizer is use_distributed
        assert provider.ddp_config.grad_reduce_in_fp32 is True
        assert provider.ddp_config.finalized is True

    def test_provider_receives_the_full_parameter_launch_args(
        self, bridge_args: Namespace, bridge_provider: object
    ) -> None:
        """A launch arg the full-parameter Bridge path honors must not be dropped under LoRA."""
        full_parameter = SimpleNamespace(experimental_attention_variant="dsv4_hybrid")
        _apply_bridge_runtime_config(full_parameter, bridge_args)

        [provider] = _setup_lora_model_via_bridge(bridge_args)

        lora_overrides = {"moe_token_dispatcher_type": "alltoall", "mtp_num_layers": None}
        for field, value in vars(full_parameter).items():
            assert vars(provider)[field] == lora_overrides.get(field, value), field

    def test_provider_receives_the_precision_recipe(self, bridge_args: Namespace, bridge_provider: object) -> None:
        """A LoRA model built through the bridge must not drop the precision flags and train in BF16."""
        bridge_args.backend.fp4 = "e2m1"
        bridge_args.backend.fp8_param_gather = True
        bridge_args.backend.first_last_layers_bf16 = True

        [provider] = _setup_lora_model_via_bridge(bridge_args)

        assert provider.fp4 == "e2m1"
        assert provider.fp8_param is True
        assert provider.first_last_layers_bf16 is True
        assert provider.quant_recipe is None

    @pytest.mark.parametrize("disabled", [False, True])
    def test_only_no_moe_permute_fusion_turns_the_providers_fusion_off(
        self, bridge_args: Namespace, bridge_provider: object, disabled: bool
    ) -> None:
        """Bridge MoE providers default the fused permute on; leaving --moe-permute-fusion out keeps it."""
        bridge_provider.moe_permute_fusion = True
        bridge_args.no_moe_permute_fusion = disabled

        [provider] = _setup_lora_model_via_bridge(bridge_args)

        assert provider.moe_permute_fusion is not disabled
