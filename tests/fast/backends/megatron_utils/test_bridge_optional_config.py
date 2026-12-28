from types import SimpleNamespace

import pytest
from tests.fast.backends.megatron_utils.test_dsv4_bridge_runtime import _runtime_args

from miles.backends.megatron_utils.model_provider import _apply_bridge_runtime_config


class TestBridgeOptionalConfig:
    @pytest.mark.parametrize("explicit", [False, True])
    def test_only_explicit_pipeline_and_moe_overrides_replace_provider_defaults(self, explicit: bool) -> None:
        """Absent overrides preserve HF provider settings while explicit zero MoE coefficients remain meaningful."""
        provider = SimpleNamespace(
            num_layers_in_first_pipeline_stage=7,
            num_layers_in_last_pipeline_stage=8,
            pipeline_model_parallel_layout="Et*4|t*4L",
            moe_router_bias_update_rate=0.5,
            moe_aux_loss_coeff=0.6,
        )
        args = _runtime_args(
            decoder_first_pipeline_num_layers=2 if explicit else None,
            decoder_last_pipeline_num_layers=3 if explicit else None,
            pipeline_model_parallel_layout="Et*2|t*6L" if explicit else None,
            moe_router_bias_update_rate=0.0 if explicit else None,
            moe_aux_loss_coeff=0.0 if explicit else None,
        )

        _apply_bridge_runtime_config(provider, args)

        assert provider.num_layers_in_first_pipeline_stage == (2 if explicit else 7)
        assert provider.num_layers_in_last_pipeline_stage == (3 if explicit else 8)
        assert provider.pipeline_model_parallel_layout == ("Et*2|t*6L" if explicit else "Et*4|t*4L")
        assert provider.moe_router_bias_update_rate == (0.0 if explicit else 0.5)
        assert provider.moe_aux_loss_coeff == (0.0 if explicit else 0.6)

    @pytest.mark.parametrize("explicit", [False, True])
    def test_router_losses_replace_the_provider_values_only_when_stated(self, explicit: bool) -> None:
        """An omitted router-loss flag is None (miles nulls Megatron-LM's defaults), so it keeps the provider's value."""
        provider = SimpleNamespace(
            moe_router_load_balancing_type="global_aux_loss", moe_aux_loss_coeff=0.001, moe_z_loss_coeff=None
        )
        args = _runtime_args(
            moe_router_load_balancing_type="seq_aux_loss" if explicit else None,
            moe_aux_loss_coeff=0.01 if explicit else None,
            moe_z_loss_coeff=0.0001 if explicit else None,
        )

        _apply_bridge_runtime_config(provider, args)

        assert provider.moe_router_load_balancing_type == ("seq_aux_loss" if explicit else "global_aux_loss")
        assert provider.moe_aux_loss_coeff == (0.01 if explicit else 0.001)
        assert provider.moe_z_loss_coeff == (0.0001 if explicit else None)
