from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace
from unittest.mock import patch


import pytest

pytest.importorskip("sglang")

from sglang.srt.server_args import ServerArgs

import miles.backends.sglang_utils.arguments as sglang_arguments
from miles.backends.sglang_utils.arguments import (
    add_sglang_arguments,
    collect_eval_sglang_overrides,
    default_managed_engine_admin_api_key,
    validate_args,
)
from miles.utils.arguments import parse_args
from miles.utils.workers.argv_utils import _record_field_names


def _sglang_flags() -> set[str]:
    parser = add_sglang_arguments(argparse.ArgumentParser())
    return {option for action in parser._actions for option in action.option_strings}


def _parse_sglang_args(argv: list[str]) -> argparse.Namespace:
    return add_sglang_arguments(argparse.ArgumentParser()).parse_args(argv)


class TestSglangModelRoutersDefault:
    def test_parsing_without_model_routers_sets_none(self):
        """Parsing without multi-policy routers exposes a safe None default."""
        argv = ["pytest", "--train-backend", "fsdp", "--rollout-batch-size", "1", "--num-rollout", "1"]
        with patch.object(sys, "argv", argv):
            args = parse_args()

        assert args.sglang_model_routers is None


class TestAllocatorOwnedServerArgs:
    def test_the_launch_gate_port_is_not_exposed_on_the_cli(self):
        """The gate port comes from the addr allocator, so a flag for it could only point the engine elsewhere."""
        flags = _sglang_flags()

        assert "--sglang-gated-launch-port" not in flags
        assert "--eval-sglang-gated-launch-port" not in flags

    def test_a_tunable_server_arg_is_still_exposed(self):
        """The skip list must stay narrow: ordinary ServerArgs fields remain reachable from the cli."""
        assert "--sglang-mem-fraction-static" in _sglang_flags()

    def test_a_launch_gate_port_flag_is_a_hard_cli_error(self):
        """Passing a gate port on the command line must fail loudly instead of being accepted and ignored."""
        for flag in ("--sglang-gated-launch-port", "--eval-sglang-gated-launch-port"):
            with pytest.raises(SystemExit):
                _parse_sglang_args([flag, "13007"])

    def test_parsing_leaves_no_launch_gate_port_attribute_on_the_namespace(self):
        """The engine copies every args.sglang_<field> onto ServerArgs, so a parsed attribute would travel to it."""
        args = _parse_sglang_args([])

        assert not hasattr(args, "sglang_gated_launch_port")
        assert not hasattr(args, "eval_sglang_gated_launch_port")
        assert "gated_launch_port" not in collect_eval_sglang_overrides(args)

    def test_the_other_allocator_owned_server_args_stay_off_the_cli(self):
        """The gate port joins the existing skip list instead of replacing the endpoint entries already there."""
        flags = _sglang_flags()

        for flag in ("--sglang-port", "--sglang-nccl-port", "--sglang-base-gpu-id", "--eval-sglang-port"):
            assert flag not in flags

    def test_the_skipped_launch_gate_port_names_a_real_server_args_field(self):
        """A renamed upstream field would leave the skip entry stale and quietly re-expose the flag."""
        assert "gated_launch_port" in set(_record_field_names(ServerArgs))


@pytest.mark.parametrize("loss_type", ["score_centering", "policy_loss", "sft_loss", None])
@pytest.mark.parametrize("explicit_fp32", [False, True])
def test_score_centering_enables_fp32_lm_head(loss_type: str | None, explicit_fp32: bool) -> None:
    args = _parse_sglang_args(["--sglang-enable-fp32-lm-head"] if explicit_fp32 else [])
    args.loss_type = loss_type
    args.rollout_num_gpus_per_engine = 1
    args.true_on_policy_mode = False
    args.recompute_logprobs_via_prefill = False
    args.use_session_server = False
    args.sglang_router_policy = None
    args.sglang_router_ip = None

    validate_args(args)

    assert args.sglang_enable_fp32_lm_head is (explicit_fp32 or loss_type == "score_centering")


class TestManagedEngineAdminKey:
    def test_an_engine_miles_launches_gets_a_key_and_a_given_one_is_kept(self) -> None:
        """SGLang v1.0.0 refuses weight updates on a server without an admin key, so miles must not launch one."""
        generated = SimpleNamespace(sglang_admin_api_key=None, rollout_external=False)
        default_managed_engine_admin_api_key(generated)
        assert generated.sglang_admin_api_key

        for given in ("from-flag", ""):
            args = SimpleNamespace(sglang_admin_api_key=given, rollout_external=False)
            default_managed_engine_admin_api_key(args)
            assert args.sglang_admin_api_key == given

    def test_an_external_engine_keeps_the_key_it_was_started_with(self) -> None:
        """An external server's key is the operator's; a generated one would be refused by it."""
        args = SimpleNamespace(sglang_admin_api_key=None, rollout_external=True)
        default_managed_engine_admin_api_key(args)
        assert args.sglang_admin_api_key is None


class TestParserMethodRestoration:
    def test_later_parser_extensions_use_class_method_lookup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Registering SGLang flags must not hide later parser extensions behind a saved bound method."""
        parser = add_sglang_arguments(argparse.ArgumentParser())
        original = argparse.ArgumentParser.add_argument
        registered: list[str] = []

        def add_argument(self: argparse.ArgumentParser, name: str, **kwargs: object) -> argparse.Action:
            registered.append(name)
            return original(self, name, **kwargs)

        monkeypatch.setattr(argparse.ArgumentParser, "add_argument", add_argument)
        parser.add_argument("--later-extension", type=int)

        assert registered == ["--later-extension"]
        assert parser.parse_args(["--later-extension", "17"]).later_extension == 17


@pytest.mark.parametrize(
    ("platform_default", "flag", "expected"),
    [
        ("bfloat16", None, "bfloat16"),  # TPU: the engine's fp8 default is not used unless asked for
        ("bfloat16", "fp8_e4m3", "fp8_e4m3"),
        (None, None, "auto"),  # CUDA: the engine keeps its own choice
        (None, "fp8_e4m3", "fp8_e4m3"),
    ],
)
def test_rollout_kv_cache_dtype_defaults_to_the_platform_choice(
    monkeypatch: pytest.MonkeyPatch, platform_default: str | None, flag: str | None, expected: str
) -> None:
    """An explicit --sglang-kv-cache-dtype always wins; "auto" takes the platform's rollout default."""
    monkeypatch.setattr(sglang_arguments, "current_platform", SimpleNamespace(rollout_kv_cache_dtype=platform_default))
    args = _parse_sglang_args(["--sglang-kv-cache-dtype", flag] if flag else [])
    args.loss_type = None
    args.rollout_num_gpus_per_engine = 1
    args.true_on_policy_mode = False
    args.recompute_logprobs_via_prefill = False
    args.use_session_server = False
    args.sglang_router_policy = None
    args.sglang_router_ip = None

    validate_args(args)

    assert args.sglang_kv_cache_dtype == expected


@pytest.mark.parametrize(("prefix", "inherit"), [("sglang", False), ("eval-sglang", True)])
def test_deprecated_choice_to_flag_action_prefixes_targets_without_duplicate_default(
    monkeypatch: pytest.MonkeyPatch, prefix: str, inherit: bool
) -> None:
    """SGLang's DeprecatedChoiceToFlagAction passes its own default and writes the dests named in `flags`."""

    class DeprecatedChoiceToFlagAction(argparse.Action):
        def __init__(self, option_strings, dest, flags, **kwargs):
            self.flags = flags
            super().__init__(
                option_strings, dest, nargs=None, choices=list(flags), default=argparse.SUPPRESS, **kwargs
            )

        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.flags[values][0], True)

    def fake_add_cli_args(parser):
        parser.add_argument("--enable-foo", action="store_true")
        parser.add_argument(
            "--legacy-mode", action=DeprecatedChoiceToFlagAction, flags={"foo": ("enable_foo", "--enable-foo")}
        )

    monkeypatch.setattr(ServerArgs, "add_cli_args", staticmethod(fake_add_cli_args))
    parser = argparse.ArgumentParser()
    dest_prefix = prefix.replace("-", "_") + "_"
    sglang_arguments._add_prefixed_server_args(
        parser, flag_prefix=prefix, dest_prefix=dest_prefix, skipped_args=[], inherit=inherit
    )

    assert vars(parser.parse_args([f"--{prefix}-legacy-mode", "foo"])) == {f"{dest_prefix}enable_foo": True}
