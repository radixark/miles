"""Megatron-LM defaults --moe-router-load-balancing-type to aux_loss and --moe-z-loss-coeff to None, which bridge
mode cannot tell from a stated value. miles leaves both None when omitted, and gives the raw path Megatron's default
back, so only bridge mode sees the difference: an omitted flag keeps the Bridge provider's value.
--moe-aux-loss-coeff keeps Megatron-LM's 0.0 in both modes, so an omitted flag never turns on an aux loss."""

from argparse import ArgumentParser

import pytest
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import add_megatron_arguments
from tests.fast.backends.megatron_utils.test_dsa_arguments import _args

from miles.backends.megatron_utils.arguments import set_default_megatron_args
from miles.utils.args.configs.custom_megatron_plugins import CustomMegatronPluginsConfig

_ROUTER_LOSS_ARGS = ("moe_router_load_balancing_type", "moe_aux_loss_coeff", "moe_z_loss_coeff")
_OMITTED_ROUTER_LOSSES = {"moe_router_load_balancing_type": None, "moe_aux_loss_coeff": 0.0, "moe_z_loss_coeff": None}


def _parse(argv: list[str]) -> dict[str, object]:
    parser = add_megatron_arguments(ArgumentParser())
    CustomMegatronPluginsConfig.add_arguments(parser)
    parsed, _ = parser.parse_known_args(argv)
    return {name: getattr(parsed, name) for name in _ROUTER_LOSS_ARGS}


class TestParsing:
    def test_an_omitted_router_loss_flag_is_none_but_the_aux_loss_coeff_stays_zero(self) -> None:
        assert _parse([]) == _OMITTED_ROUTER_LOSSES

    def test_a_stated_flag_keeps_megatrons_parsing(self) -> None:
        argv = [
            "--moe-router-load-balancing-type",
            "seq_aux_loss",
            "--moe-aux-loss-coeff",
            "0",
            "--moe-z-loss-coeff",
            "1e-3",
        ]
        assert _parse(argv) == {
            "moe_router_load_balancing_type": ["seq_aux_loss"],
            "moe_aux_loss_coeff": [0.0],
            "moe_z_loss_coeff": 1e-3,
        }

    def test_a_parser_without_megatrons_arguments_gains_none(self) -> None:
        parser = ArgumentParser()
        CustomMegatronPluginsConfig.add_arguments(parser)
        assert not set(_ROUTER_LOSS_ARGS) & set(vars(parser.parse_args([])))


def _megatron_args(mode: str, **router_losses: object):
    return _args(
        dsa_impl="miles",
        megatron_to_hf_mode=mode,
        multi_latent_attention=False,
        spec=None,
        optimizer="adam",
        fp16=False,
        seq_length=None,
        vocab_size=None,
        tokenizer_model=None,
        tokenizer_type=None,
        hf_checkpoint="/model",
        **(_OMITTED_ROUTER_LOSSES | router_losses),
    )


class TestDefaults:
    def test_the_raw_path_gets_megatrons_defaults_back(self) -> None:
        args = _megatron_args("raw")
        set_default_megatron_args(args)
        assert args.moe_router_load_balancing_type == TransformerConfig.moe_router_load_balancing_type == "aux_loss"
        assert args.moe_aux_loss_coeff == TransformerConfig.moe_aux_loss_coeff == 0.0
        assert args.moe_z_loss_coeff is TransformerConfig.moe_z_loss_coeff is None

    def test_bridge_mode_keeps_an_omitted_flag_none(self) -> None:
        args = _megatron_args("bridge")
        set_default_megatron_args(args)
        assert [getattr(args, name) for name in _ROUTER_LOSS_ARGS] == [None, 0.0, None]

    @pytest.mark.parametrize("mode", ["raw", "bridge"])
    def test_a_stated_value_is_kept(self, mode: str) -> None:
        args = _megatron_args(mode, moe_router_load_balancing_type="none", moe_aux_loss_coeff=0.5)
        set_default_megatron_args(args)
        assert (args.moe_router_load_balancing_type, args.moe_aux_loss_coeff) == ("none", 0.5)
