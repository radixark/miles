import argparse
import copy
import json
import logging
import os
import re
import sys
import tempfile
from collections.abc import Callable
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.args_fixtures import parse_megatron_test_config, parser_defaults
from tests.fast.fixtures.megatron_config_fixtures import encode_megatron_config, write_megatron_config_trainers
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.fsdp_utils.arguments import build_fsdp_parser
from miles.backends.megatron_utils.arguments import set_default_megatron_args
from miles.backends.megatron_utils.megatron_config import (
    MegatronConfig,
    MegatronTrainerConfig,
    get_megatron_arg_parser,
)
from miles.backends.sglang_utils.arguments import add_sglang_arguments, collect_eval_sglang_overrides
from miles.backends.sglang_utils.arguments import validate_args as validate_sglang_args
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig
from miles.backends.torchtitan_utils.arguments import build_torchtitan_parser
from miles.backends.training_utils.data.token_space_media_process import RolloutEngineProcessorArgs
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.broadcast import UpdateWeightFromDistributed
from miles.router.backend import RouterKind
from miles.utils import arguments as arguments_module
from miles.utils.args.configs.router import RouterConfig
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.args.trainer_utils import compute_trainer_ckpt_load_config
from miles.utils.arguments import (
    CAKE_BACKEND_ARGS,
    FULLY_ASYNC_ROLLOUT_PATH,
    _check_multimodal_token_space_processing_args,
    _check_stop_token_replace_streaming_session,
    _compute_custom_inference_engine_provider_path,
    _compute_rollout_external,
    _disable_weight_update_check_on_trained_load,
    _maybe_apply_dumper_overrides,
    _resolve_api_server_port,
    _resolve_ft_components,
    _resolve_mini_ft_controller_enable,
    _resolve_rollout_functions,
    _resolve_run_uuid,
    _resolve_sample_ownership_check,
    _resolve_skip_actor_forward_only,
    _validate_deploy_component,
    _validate_fused_lm_head_lora_targets,
    _validate_rematerialize_param_from_master_weight,
    check_pd_weight_update,
    get_miles_extra_args_provider,
    hf_validate_args,
    miles_validate_args,
    parse_args_and_get_parser,
    resolve_rollout_function_paths,
    supports_partial_target_weight_update,
    validate_async_off_policy_correction,
    validate_compile_warmup,
    validate_external_engine_discovery_timeout,
    validate_log_probs_backend_args,
    validate_miles_ext_kernels_args,
    validate_skip_actor_forward_only,
)
from miles.utils.checkpoint_service.manifest import commit_step
from miles.utils.env_report.redaction import _SECRET_ARG_NAMES, _SECRET_ENV_VAR_PATTERN
from miles.utils.ft_utils.health_checker import SimpleHealthCheckerConfig
from miles.utils.function_registry import function_registry
from miles.utils.hf_utils.weight_mapping import HfWeightMapping
from miles.utils.object_store_config import compute_mooncake_init_kwargs_vanilla
from miles.utils.run_uuid import RUN_UUID_LENGTH, validate_run_uuid
from miles.utils.workers.naming import DEPLOY_INSTANCE_ID_MAX_LENGTH
from miles_plugins.models.deepseek_v4.arguments import DSV4_SPEC_MODULE

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

PATH_ARGS = ["--rollout-function-path", "--custom-generate-function-path", "--custom-inference-engine-provider-path"]
REQUIRED_ARGS = ["--rollout-batch-size", "64"]
_P2P_ARGS = ["--update-weight-transfer-mode", "p2p"]
DYNAMIC_BATCH_ARGS = ["--use-dynamic-batch-size", "--max-tokens-per-gpu", "1024"]

_MEGATRON_PARALLEL_SIZES: dict[str, int] = {
    "world_size": 8,
    "tensor_model_parallel_size": 2,
    "pipeline_model_parallel_size": 1,
    "context_parallel_size": 1,
}


# Megatron's defaults for the router arguments miles_validate_args reads, for parsers without Megatron's own.
_MEGATRON_ROUTER_DEFAULTS: dict[str, float | bool | None] = {
    "moe_aux_loss_coeff": 0.0,
    "moe_z_loss_coeff": None,
    "moe_router_enable_expert_bias": False,
    "moe_router_bias_update_rate": 1e-3,
    "dsa_indexer_loss_coeff": None,
}


def _set_megatron_parallel_sizes(args: argparse.Namespace) -> None:
    for name, size in _MEGATRON_PARALLEL_SIZES.items():
        setattr(args, name, size)
    for name, value in _MEGATRON_ROUTER_DEFAULTS.items():
        vars(args).setdefault(name, value)


def _megatron_and_miles_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    MegatronConfig.add_arguments(parser)
    get_miles_extra_args_provider()(parser)
    return parser


def _parse_megatron_args(extra: list[str]) -> argparse.Namespace:
    args = _megatron_and_miles_parser().parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
    _set_megatron_parallel_sizes(args)
    return args


# These name a dataset column, a metric or a prompt field, not a credential.
_NOT_ACTUALLY_SECRET_ARG_NAMES = frozenset(
    {
        "ci_metric_checker_key",
        "eval_input_key",
        "eval_label_key",
        "eval_reward_key",
        "eval_tool_key",
        "input_key",
        "label_key",
        "metadata_key",
        "opd_teacher_key",
        "reward_key",
        "router_allow_requests_without_routing_key",
        "tool_key",
    }
)
_SGLANG_ARG_PREFIXES = ("sglang_", "eval_sglang_")
_INHERITED_CREDENTIAL_PATTERN = re.compile(r"^(eval_)?(sglang|router)_(.*_)?(api_keys?|password)$")


def _clear_mooncake_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MOONCAKE_LOCAL_HOSTNAME",
        "MOONCAKE_TE_META_DATA_SERVER",
        "MOONCAKE_LOCAL_BUFFER_SIZE",
        "MOONCAKE_PROTOCOL",
        "MOONCAKE_DEVICE",
        "MOONCAKE_MASTER",
        "MOONCAKE_GLOBAL_SEGMENT_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)


def make_class_with_add_arguments():
    class MyFn:
        @classmethod
        def add_arguments(cls, parser):
            parser.add_argument("--my-custom-arg", type=int, default=42)

    return MyFn


def make_function_with_add_arguments():
    def my_fn():
        pass

    my_fn.add_arguments = lambda parser: parser.add_argument("--my-custom-arg", type=int, default=42)
    return my_fn


def make_function_without_add_arguments():
    def my_fn():
        pass

    return my_fn


@pytest.mark.parametrize("path_arg", PATH_ARGS)
class TestAddArgumentsSupport:

    @pytest.mark.parametrize("fn_factory", [make_class_with_add_arguments, make_function_with_add_arguments])
    def test_add_arguments_is_called_and_arg_is_parsed(self, path_arg, fn_factory):
        fn = fn_factory()
        with function_registry.temporary("test:fn", fn), patch.object(
            sys, "argv", ["test", path_arg, "test:fn", "--my-custom-arg", "100"] + REQUIRED_ARGS
        ):
            parser = argparse.ArgumentParser()
            get_miles_extra_args_provider()(parser)
            args, _ = parser.parse_known_args()
            assert args.my_custom_arg == 100

    def test_skips_function_without_add_arguments(self, path_arg):
        fn = make_function_without_add_arguments()
        with function_registry.temporary("test:fn", fn), patch.object(
            sys, "argv", ["test", path_arg, "test:fn"] + REQUIRED_ARGS
        ):
            parser = argparse.ArgumentParser()
            get_miles_extra_args_provider()(parser)


class TestRouterFlag:
    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            ([], RouterKind.SGLANG),
            (["--router", "miles"], RouterKind.MILES),
            (["--use-miles-router"], RouterKind.MILES),
        ],
        ids=["default", "router-flag", "alias"],
    )
    def test_the_alias_selects_the_same_router_as_the_flag(self, argv: list[str], expected: RouterKind):
        """Existing launchers pass --use-miles-router; it must land in the one field the backend reads."""
        assert parse_megatron_test_config(*argv).router is expected

    def test_an_unknown_router_is_rejected_at_parse_time(self):
        with pytest.raises(SystemExit):
            parse_megatron_test_config("--router", "unknown-router")

    @pytest.mark.parametrize(
        ("config", "expected"),
        [("use_miles_router: true", RouterKind.MILES), ("use_miles_router: false", RouterKind.SGLANG)],
        ids=["legacy-key", "legacy-key-off"],
    )
    def test_a_legacy_config_file_key_selects_the_router(self, tmp_path: Path, config: str, expected: RouterKind):
        """A config written before --router must not silently fall back to sgl-router."""
        path = tmp_path / "config.yaml"
        path.write_text(config)
        assert parse_megatron_test_config("--custom-config-path", str(path)).router is expected

    def test_an_unknown_router_in_a_config_file_is_rejected(self, tmp_path: Path):
        path = tmp_path / "config.yaml"
        path.write_text("router: unknown-router")
        with pytest.raises(ValueError, match="router"):
            parse_megatron_test_config("--custom-config-path", str(path))


class TestRemovedDashboardArgs:
    @pytest.mark.parametrize(
        ("config", "remedy"),
        [
            ("use_miles_dashboard: true", "MILES_DASHBOARD=1"),
            ("dashboard_flush_interval: 5", "MILES_DASHBOARD_FLUSH_INTERVAL"),
            ("dashboard_sglang_scrape_mode: router", "always scrapes each engine directly"),
        ],
        ids=["switch", "setting", "dropped"],
    )
    def test_a_config_file_that_sets_one_is_rejected(self, tmp_path: Path, config: str, remedy: str):
        """Nothing reads these keys any more, so an old config must not silently run without its dashboard settings."""
        path = tmp_path / "config.yaml"
        path.write_text(config)
        with pytest.raises(ValueError, match=remedy):
            parse_megatron_test_config("--custom-config-path", str(path))


class TestFullyAsyncDataBufferFlags:
    def test_a_fully_async_run_reaches_the_data_buffer_flags_through_its_rollout_function(self):
        """The flag sits beside --custom-async-data-buffer-path, so a fully async run parses it like any other."""
        argv = [
            "test",
            "--fully-async",
            "--custom-async-data-buffer-path-per-model",
            "solver=pkg.SolverBuffer",
        ] + REQUIRED_ARGS
        with patch.object(sys, "argv", argv):
            parser = argparse.ArgumentParser()
            get_miles_extra_args_provider()(parser)
            args, _ = parser.parse_known_args()

        assert args.custom_async_data_buffer_path_per_model == ["solver=pkg.SolverBuffer"]

    def test_a_run_that_is_not_fully_async_never_declares_the_flag(self):
        """The flag belongs to the fully async rollout function, so no other run should accept or expose it."""
        with patch.object(sys, "argv", ["test"] + REQUIRED_ARGS):
            parser = argparse.ArgumentParser()
            get_miles_extra_args_provider()(parser)
            args, _ = parser.parse_known_args()

        assert not hasattr(args, "custom_async_data_buffer_path_per_model")


class TestRolloutExternalDerivation:
    def test_static_addrs_imply_external_rollout(self):
        """Giving engine addresses is the whole point of external mode, so no separate flag is needed."""
        args = SimpleNamespace(
            rollout_external_engine_addrs=["host1:8000"], custom_inference_engine_provider_path=None
        )

        assert _compute_rollout_external(args) is True

    def test_a_custom_provider_path_implies_external_rollout(self):
        """A user-supplied provider means miles must not launch engines of its own."""
        args = SimpleNamespace(
            rollout_external_engine_addrs=None, custom_inference_engine_provider_path="my_pkg.my_provider"
        )

        assert _compute_rollout_external(args) is True

    def test_without_either_arg_rollout_stays_internal(self):
        """The default run keeps launching its own engines."""
        args = SimpleNamespace(rollout_external_engine_addrs=None, custom_inference_engine_provider_path=None)

        assert _compute_rollout_external(args) is False

    def test_the_standalone_external_flag_no_longer_exists(self):
        """--rollout-external was replaced by derivation, so the parser must not define it anymore."""
        with patch.object(sys, "argv", ["test"] + REQUIRED_ARGS):
            parser = argparse.ArgumentParser()
            get_miles_extra_args_provider()(parser)

        option_strings = {s for action in parser._actions for s in action.option_strings}
        assert "--rollout-external" not in option_strings
        assert "--rollout-external-engine-addrs" in option_strings
        assert "--custom-inference-engine-provider-path" in option_strings


class TestEngineProviderPathAutofill:
    def test_a_user_given_path_is_never_overwritten(self):
        """The custom hook is the escape hatch, so validation must not replace it with a builtin."""
        args = SimpleNamespace(
            rollout_external_engine_addrs=["host1:8000"],
            custom_inference_engine_provider_path="my_pkg.my_provider",
        )

        assert _compute_custom_inference_engine_provider_path(args) == "my_pkg.my_provider"

    def test_static_addrs_fill_in_the_discovery_provider(self):
        """Static addresses mean the built-in discovery provider, chosen once in arg validation."""
        args = SimpleNamespace(
            rollout_external_engine_addrs=["host1:8000"], custom_inference_engine_provider_path=None
        )

        assert _compute_custom_inference_engine_provider_path(args) == (
            "miles.ray.rollout.external_engine_provider.static_inference_engine_provider"
        )

    def test_an_internal_run_fills_in_the_backend_provider(self):
        """Without external args the backend keeps announcing the engines it launches itself."""
        args = SimpleNamespace(rollout_external_engine_addrs=None, custom_inference_engine_provider_path=None)

        assert _compute_custom_inference_engine_provider_path(args) == (
            "miles.ray.specs.inference.backend_inference_engine_provider"
        )


EXTERNAL_ARGS = [
    "--rollout-external-engine-addrs",
    "host1:8000",
    "--rollout-num-gpus",
    "1",
    "--rollout-num-gpus-per-engine",
    "1",
    "--num-rollout",
    "1",
]


class TestExternalRolloutValidation:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + REQUIRED_ARGS)

    def test_static_addrs_derive_both_external_and_the_discovery_provider(self):
        """The helpers are unit tested in isolation, so only the real chain proves the order they run in."""
        args = self._parse(EXTERNAL_ARGS)

        miles_validate_args(args)

        assert args.rollout_external is True
        assert args.custom_inference_engine_provider_path == (
            "miles.ray.rollout.external_engine_provider.static_inference_engine_provider"
        )

    def test_an_internal_run_derives_the_backend_provider(self):
        """Every existing run takes this path, and it must reach the provider the backend announces."""
        args = self._parse(["--num-rollout", "1"])

        miles_validate_args(args)

        assert args.rollout_external is False
        assert args.custom_inference_engine_provider_path == (
            "miles.ray.specs.inference.backend_inference_engine_provider"
        )

    def test_a_custom_provider_path_alone_is_external_and_is_kept(self):
        """A user-supplied provider means miles launches no engines, and its path must survive autofill."""
        args = self._parse(["--custom-inference-engine-provider-path", "my_pkg.my_provider", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.rollout_external is True
        assert args.custom_inference_engine_provider_path == "my_pkg.my_provider"

    def test_static_addrs_do_not_overrule_a_custom_provider_path(self):
        """Both args together are how a custom provider reads the address book miles parsed."""
        args = self._parse(EXTERNAL_ARGS + ["--custom-inference-engine-provider-path", "my_pkg.my_provider"])

        miles_validate_args(args)

        assert args.custom_inference_engine_provider_path == "my_pkg.my_provider"

    @pytest.mark.parametrize(
        "extra, message",
        [
            (["--prefill-num-servers", "1"], "prefill_num_servers cannot be set"),
            (["--eval-num-gpus", "1"], "eval_num_gpus cannot be set"),
        ],
    )
    def test_an_arg_that_declares_a_second_topology_is_rejected(self, extra, message):
        """Two topologies would size the placement group, the router and the weight-update group
        against different fleets."""
        args = self._parse(EXTERNAL_ARGS + extra)

        with pytest.raises(AssertionError, match=message):
            miles_validate_args(args)

    def test_an_sglang_config_is_rejected_with_external_engines(self, tmp_path):
        """The external topology comes from discovery, so a declared one could only disagree with it."""
        config = tmp_path / "sglang.yaml"
        config.write_text("sglang:\n  - name: default\n    server_groups:\n      - num_gpus: 1\n")
        args = self._parse(EXTERNAL_ARGS + ["--sglang-config", str(config)])

        with pytest.raises(AssertionError, match="sglang_config cannot be set"):
            miles_validate_args(args)

    def test_the_external_pd_router_flag_is_rejected_on_an_internal_run(self):
        """An internal run reads PD off its own config, so the flag could only contradict it."""
        args = self._parse(["--rollout-external-router-pd", "--num-rollout", "1"])

        with pytest.raises(AssertionError, match="rollout-external-router-pd"):
            miles_validate_args(args)

    def test_the_external_pd_router_flag_is_accepted_with_external_engines(self):
        """This is the only channel external PD has, so the guard must not close it."""
        args = self._parse(EXTERNAL_ARGS + ["--rollout-external-router-pd", "--pause-generation-mode", "in_place"])

        miles_validate_args(args)

        assert args.rollout_external_router_pd is True

    def test_the_same_args_stay_legal_on_an_internal_run(self):
        """The guards are about the combination, so each half alone must keep working."""
        args = self._parse(["--prefill-num-servers", "1", "--num-rollout", "1", "--pause-generation-mode", "in_place"])

        miles_validate_args(args)

        assert args.rollout_external is False


class TestEventDirectoryDefaults:
    @staticmethod
    def _parse(extra: list[str]) -> argparse.Namespace:
        parser = get_megatron_arg_parser()
        return parser.parse_args(["--num-rollout", "1", *extra, *REQUIRED_ARGS])

    def test_save_defaults_events_but_preserves_an_explicit_directory(self) -> None:
        """A checkpoint root supplies the event default without replacing an explicit event directory."""
        defaulted = self._parse(["--save", "/checkpoints/run"])
        explicit = self._parse(["--save", "/checkpoints/run", "--save-debug-event-data", "/audit/events"])

        miles_validate_args(defaulted)
        miles_validate_args(explicit)

        assert defaulted.save_debug_event_data == "/checkpoints/run/events"
        assert explicit.save_debug_event_data == "/audit/events"

    def test_an_explicit_event_directory_does_not_ask_for_engine_weight_checksums(self) -> None:
        """Nothing checks the checksums without the analyzer, so an event dump alone must not pay for them."""
        args = self._parse(["--save-debug-event-data", "/audit/events"])

        miles_validate_args(args)

        assert args.log_inference_engine_weight_checksums is False

    def test_the_save_event_directory_fallback_does_not_ask_for_engine_weight_checksums(self) -> None:
        """A checkpoint root alone must not make every weight update checksum all engine weights."""
        args = self._parse(["--save", "/checkpoints/run"])

        miles_validate_args(args)

        assert args.save_debug_event_data == "/checkpoints/run/events"
        assert args.log_inference_engine_weight_checksums is False

    def test_the_dump_details_event_directory_does_not_ask_for_engine_weight_checksums(self) -> None:
        """A dump root alone must not make every weight update checksum all engine weights."""
        args = self._parse(["--dump-details", "/debug/run"])

        miles_validate_args(args)

        assert args.save_debug_event_data == "/debug/run/events"
        assert args.log_inference_engine_weight_checksums is False

    def test_the_ci_event_directory_fallback_does_not_ask_for_engine_weight_checksums(self) -> None:
        """CI gets an event directory for sample ownership without the engine checksum allocation."""
        args = self._parse(["--ci-test", "--run-uuid", "0123456789abcdef"])

        miles_validate_args(args)

        assert args.save_debug_event_data is not None
        assert args.log_inference_engine_weight_checksums is False

    def test_ci_with_an_event_analyzer_collects_engine_weight_checksums(self) -> None:
        """The analyzer checks every publication's checksums, so it turns their collection on."""
        args = self._parse(["--ci-test", "--enable-event-analyzer"])

        miles_validate_args(args)

        assert args.log_inference_engine_weight_checksums is True

    def test_engine_weight_checksums_can_be_requested_explicitly_in_ci(self) -> None:
        """A harness that compares checksums itself asks for them with the flag."""
        args = self._parse(["--ci-test", "--run-uuid", "0123456789abcdef", "--log-inference-engine-weight-checksums"])

        miles_validate_args(args)

        assert args.log_inference_engine_weight_checksums is True

    def test_train_fault_tolerance_collects_engine_weight_checksums(self) -> None:
        """Train FT turns the analyzer on, so the checksum default must resolve after it or the analyzer runs blind."""
        args = _parse_megatron_args(["--use-fault-tolerance", "--ft-components", "train", *DYNAMIC_BATCH_ARGS])

        miles_validate_args(args)

        assert (args.enable_event_analyzer, args.log_inference_engine_weight_checksums) == (True, True)

    def test_dump_details_places_events_under_the_dump_root(self) -> None:
        """A dump root keeps audit events with its other debug artifacts even when checkpoints are saved."""
        args = self._parse(["--save", "/checkpoints/run", "--dump-details", "/debug/run"])

        miles_validate_args(args)

        assert args.save_debug_event_data == "/debug/run/events"


class TestSampleOwnershipCheckArguments:
    def test_enabled_checker_rejects_custom_converter(self) -> None:
        """Enabled checking rejects an unsupported custom converter."""
        args = self._checker_args(custom_convert_samples_to_train_data_path="custom.convert")

        with pytest.raises(AssertionError, match="incompatible with --custom-convert-samples-to-train-data-path"):
            _resolve_sample_ownership_check(args)

    @staticmethod
    def _parse(extra: list[str]) -> argparse.Namespace:
        parser = get_megatron_arg_parser()
        return parser.parse_args(["--num-rollout", "1", *extra, *REQUIRED_ARGS])

    def test_an_enabled_checker_without_an_event_directory_is_rejected(self) -> None:
        """An enabled checker outside CI refuses to launch without somewhere to record evidence."""
        args = self._parse(["--enable-sample-ownership-checker", "--run-uuid", "0123456789abcdef"])

        with pytest.raises(ValueError, match="needs an event directory"):
            miles_validate_args(args)

    def test_ci_falls_back_to_a_run_specific_temporary_event_directory(self) -> None:
        """CI records evidence under a run-specific temporary directory without enabling the GPU witness."""
        args = self._parse(["--ci-test", "--run-uuid", "0123456789abcdef"])

        miles_validate_args(args)

        assert args.enable_sample_ownership_checker is True
        assert args.enable_witness is False
        assert args.save_debug_event_data == os.path.join(
            tempfile.gettempdir(), "miles-ci", "0123456789abcdef", "events"
        )

    def test_ci_keeps_the_checkpoint_event_directory(self) -> None:
        """A checkpoint root supplies the event directory before the CI temporary fallback applies."""
        args = self._parse(["--ci-test", "--save", "/checkpoints/run", "--run-uuid", "0123456789abcdef"])

        miles_validate_args(args)

        assert args.save_debug_event_data == "/checkpoints/run/events"

    def test_the_checker_is_off_unless_it_is_requested(self) -> None:
        """A run that does not ask for checking leaves witness collection and event storage untouched."""
        args = self._parse([])

        miles_validate_args(args)

        assert args.enable_sample_ownership_checker is False
        assert args.enable_witness is False
        assert args.save_debug_event_data is None

    def test_the_checker_can_be_enabled_explicitly(self) -> None:
        """The command-line flag asks for checking."""
        assert self._parse(["--enable-sample-ownership-checker"]).enable_sample_ownership_checker is True

    def test_the_checker_can_be_disabled_explicitly(self) -> None:
        """An explicit opt-out overrides the CI default."""
        assert self._parse(["--no-enable-sample-ownership-checker"]).enable_sample_ownership_checker is False

    @pytest.mark.parametrize(
        "ci_test,requested,enabled",
        [(False, None, False), (False, False, False), (False, True, True), (True, None, True), (True, False, False)],
    )
    def test_ci_enables_the_checker_unless_it_is_requested_explicitly(
        self, ci_test: bool, requested: bool | None, enabled: bool
    ) -> None:
        """CI enables checking only where the tri-state flag was left unset."""
        args = self._checker_args(ci_test=ci_test, enable_sample_ownership_checker=requested)

        _resolve_sample_ownership_check(args)

        assert args.enable_sample_ownership_checker is enabled

    @pytest.mark.parametrize("ci_test,grace_steps", [(False, 10), (True, 2)])
    def test_ci_shortens_the_step_grace(self, ci_test: bool, grace_steps: int) -> None:
        """CI shortens the issued-sample grace while ordinary runs keep the longer default."""
        args = self._checker_args(ci_test=ci_test)

        _resolve_sample_ownership_check(args)

        assert args.sample_ownership_grace_steps == grace_steps

    def test_an_explicit_step_grace_is_preserved_in_ci(self) -> None:
        """CI defaults do not overwrite an explicitly configured grace period."""
        args = self._checker_args(ci_test=True, sample_ownership_grace_steps=7)

        _resolve_sample_ownership_check(args)

        assert args.sample_ownership_grace_steps == 7

    @staticmethod
    def _checker_args(**overrides) -> SimpleNamespace:
        values = dict(
            enable_sample_ownership_checker=True,
            custom_convert_samples_to_train_data_path=None,
            sample_ownership_grace_steps=None,
            ci_test=False,
            train_backend="megatron",
            num_critic_only_steps=0,
            lora_rank=0,
            lora_adapter_path=None,
            multi_lora=False,
            megatron_config=None,
            debug_train_only=False,
            debug_rollout_only=False,
            debug_disable_optimizer=False,
            enable_witness=False,
            save_debug_event_data="/audit/events",
            run_uuid="0123456789abcdef",
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    @pytest.mark.parametrize(
        "overrides,reason",
        [
            ({"train_backend": "fsdp"}, "the FSDP backend has no model companion info"),
            ({"lora_rank": 8}, "LoRA training has no model companion info"),
            ({"multi_lora": True}, "multi-LoRA training can replay samples"),
            ({"debug_train_only": True}, "train-only mode has no issuing data source"),
            ({"debug_rollout_only": True}, "rollout-only mode has no trainer model companion"),
            ({"debug_disable_optimizer": True}, "a disabled optimizer trains nothing"),
            ({"num_critic_only_steps": 1}, "critic-only warmup steps drop actor samples"),
        ],
    )
    def test_unsupported_modes_are_rejected(self, overrides: dict, reason: str) -> None:
        """Modes without one current single-policy model companion info refuse to launch with the checker on."""
        args = self._checker_args(**overrides)

        with pytest.raises(ValueError, match=reason):
            _resolve_sample_ownership_check(args)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"train_backend": "fsdp"},
            {"lora_rank": 8},
            {"multi_lora": True},
            {"debug_train_only": True},
            {"debug_rollout_only": True},
            {"debug_disable_optimizer": True},
            {"num_critic_only_steps": 1},
        ],
    )
    @pytest.mark.parametrize("enabled", [None, False])
    def test_unsupported_ci_modes_require_an_explicit_opt_out(self, overrides: dict, enabled: bool | None) -> None:
        """Unsupported CI modes must opt out rather than silently lose ownership coverage."""
        args = self._checker_args(enable_sample_ownership_checker=enabled, ci_test=True, **overrides)

        if enabled is None:
            with pytest.raises(ValueError, match="not supported here"):
                _resolve_sample_ownership_check(args)
        else:
            _resolve_sample_ownership_check(args)
            assert args.enable_sample_ownership_checker is False

    @pytest.mark.parametrize("enabled", [None, True])
    def test_multi_policy_is_rejected(self, monkeypatch: pytest.MonkeyPatch, enabled: bool | None) -> None:
        """Several actor lineages cannot share the single-policy current-witness checker."""
        monkeypatch.setattr(
            "miles.utils.arguments.resolve_megatron_config",
            lambda _args, *, base_args: SimpleNamespace(
                trainers=[
                    SimpleNamespace(role="actor"),
                    SimpleNamespace(role="actor"),
                ]
            ),
        )
        args = self._checker_args(megatron_config="config", ci_test=True, enable_sample_ownership_checker=enabled)

        with pytest.raises(ValueError, match="multi-policy training has separate model companion lineages"):
            _resolve_sample_ownership_check(args)

    def test_a_negative_step_grace_is_rejected(self) -> None:
        """A negative step grace cannot turn a required check into a dormant one."""
        args = self._checker_args(sample_ownership_grace_steps=-1)

        with pytest.raises(ValueError, match="--sample-ownership-grace-steps"):
            _resolve_sample_ownership_check(args)


class TestWeightTransferChecksumArguments:
    @pytest.mark.parametrize(
        "extra,enabled",
        [
            ([], False),
            (["--ci-test"], True),
            (["--check-weight-transfer-checksum"], True),
            (["--ci-test", "--no-check-weight-transfer-checksum"], False),
        ],
        ids=["default-off", "ci-default-on", "explicit-on", "ci-explicit-off"],
    )
    def test_ci_enables_the_check_unless_the_flag_says_otherwise(self, extra: list[str], enabled: bool) -> None:
        """Every P2P write is checked in CI by default, and an explicit flag wins either way."""
        parser = get_megatron_arg_parser()
        args = parser.parse_args(["--num-rollout", "1", "--run-uuid", "0123456789abcdef", *extra, *REQUIRED_ARGS])

        miles_validate_args(args)

        assert args.check_weight_transfer_checksum is enabled


class TestMaybeApplyDumperOverrides:
    def _make_args(
        self,
        *,
        dumper_enable: bool = False,
        use_fault_tolerance: bool = False,
        ft_components: list[str] | None = None,
        router_disable_health_check: bool = False,
        rollout_health_check_interval: float = 30.0,
        miles_router_health_check_failure_threshold: int = 3,
        miles_router_max_connections: int | None = 64,
        miles_router_timeout: float | None = None,
        start_rollout_id: int | None = None,
        num_rollout: int = 10,
        eval_interval: int | None = 5,
        save: str | None = "/tmp/checkpoint",
        save_interval: int | None = 5,
        save_retain_interval: int | None = 10,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            dumper_enable=dumper_enable,
            train_backend="megatron",
            use_fault_tolerance=use_fault_tolerance,
            ft_components=ft_components if ft_components is not None else [],
            mini_ft_controller_enable=None,
            router_disable_health_check=router_disable_health_check,
            rollout_health_check_interval=rollout_health_check_interval,
            miles_router_health_check_failure_threshold=miles_router_health_check_failure_threshold,
            miles_router_max_connections=miles_router_max_connections,
            miles_router_timeout=miles_router_timeout,
            start_rollout_id=start_rollout_id,
            num_rollout=num_rollout,
            eval_interval=eval_interval,
            save=save,
            save_interval=save_interval,
            save_retain_interval=save_retain_interval,
        )

    def test_noop_when_dumper_disabled(self) -> None:
        args = self._make_args(
            dumper_enable=False,
            use_fault_tolerance=True,
        )
        _maybe_apply_dumper_overrides(args)

        assert args.use_fault_tolerance is True
        assert args.router_disable_health_check is False
        assert args.num_rollout == 10
        assert args.eval_interval == 5
        assert args.save == "/tmp/checkpoint"
        assert args.save_interval == 5
        assert args.save_retain_interval == 10

    def test_disables_fault_tolerance_and_sglang_router_heartbeats(self) -> None:
        """Dumper mode turns off fault tolerance and the SGLang router health check."""
        args = _parse_megatron_args(
            ["--dumper-enable", "--use-fault-tolerance", "--update-weight-transfer-mode", "p2p"]
        )
        miles_validate_args(args)

        assert args.use_fault_tolerance is False
        assert args.router_disable_health_check is True

    def test_no_healing_loop_survives_dumper_mode(self) -> None:
        """It is resolved from ft_components, which dumper mode clears, so resolving it first
        would leave the loop polling a registry with nothing in it for the whole run."""
        args = _parse_megatron_args(
            [
                "--dumper-enable",
                "--use-fault-tolerance",
                "--update-weight-transfer-mode",
                "p2p",
                "--ft-components",
                "rollout",
            ]
        )

        miles_validate_args(args)

        assert _resolve_mini_ft_controller_enable(args) is False

    def test_the_selected_ft_components_go_with_the_flag(self) -> None:
        """ft_components is resolved from the flag long before this runs, so clearing the flag
        alone would leave every component selected and its probes still firing."""
        args = _parse_megatron_args(
            [
                "--dumper-enable",
                "--use-fault-tolerance",
                "--update-weight-transfer-mode",
                "p2p",
                "--use-dynamic-batch-size",
                "--max-tokens-per-gpu",
                "1024",
                "--ft-components",
                "rollout",
                "train",
            ]
        )

        miles_validate_args(args)

        assert args.ft_components == []

    def test_forces_single_rollout(self) -> None:
        args = self._make_args(dumper_enable=True, num_rollout=100)
        _maybe_apply_dumper_overrides(args)

        assert args.start_rollout_id == 0
        assert args.num_rollout == 1
        assert args.eval_interval is None
        assert args.save is None
        assert args.save_interval is None
        assert args.save_retain_interval is None

    def test_respects_start_rollout_id(self) -> None:
        args = self._make_args(dumper_enable=True, start_rollout_id=5, num_rollout=100)
        _maybe_apply_dumper_overrides(args)

        assert args.num_rollout == 6


def test_fully_async_eval_resolves_to_the_producer_itself():
    """Only the producer's own instance pauses on eval, and RolloutManager reuses one
    instance only when both paths match."""
    path = "miles.rollout.fully_async_rollout.FullyAsyncRolloutFn"
    default = SimpleNamespace(rollout_function_path=None, eval_function_path=None, fully_async=True)
    resolve_rollout_function_paths(default)
    assert (default.rollout_function_path, default.eval_function_path) == (path, path)

    override = SimpleNamespace(rollout_function_path=None, eval_function_path="pkg.CustomEval", fully_async=True)
    resolve_rollout_function_paths(override)
    assert (override.rollout_function_path, override.eval_function_path) == (path, "pkg.CustomEval")


def _fully_async_candidate_args(**overrides) -> SimpleNamespace:
    """A namespace shaped like the parsed args `_resolve_rollout_functions` reads."""
    defaults = dict(
        fully_async=False,
        multi_lora=False,
        rollout_function_path=None,
        eval_function_path=None,
        colocate=False,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        pause_generation_mode="retract",
        recompute_logprobs_via_prefill=False,
        rollout_all_samples_process_path=None,
        eval_num_gpus=0,
        over_sampling_batch_size=None,
        train_backend="megatron",
        ft_components=[],
    )
    return SimpleNamespace(**(defaults | overrides))


def test_naming_the_fully_async_class_enables_the_mode():
    """--rollout-function-path FullyAsyncRolloutFn selects what --fully-async selects, so it
    must reach the same validation and driver scheduling instead of passing as a plugin."""
    args = _fully_async_candidate_args(rollout_function_path=FULLY_ASYNC_ROLLOUT_PATH)

    _resolve_rollout_functions(args)

    assert args.fully_async is True
    assert args.rollout_function_path == FULLY_ASYNC_ROLLOUT_PATH
    assert args.eval_function_path == FULLY_ASYNC_ROLLOUT_PATH


def test_naming_the_fully_async_class_enforces_the_mode_constraints():
    """Selecting the class enforces the same FSDP colocation restriction as the flag."""
    args = _fully_async_candidate_args(
        rollout_function_path=FULLY_ASYNC_ROLLOUT_PATH, colocate=True, train_backend="fsdp"
    )

    with pytest.raises(AssertionError, match="FSDP updater"):
        _resolve_rollout_functions(args)


def test_the_flag_and_a_matching_path_agree():
    """Both spellings of one selection is redundant, not a conflict."""
    args = _fully_async_candidate_args(fully_async=True, rollout_function_path=FULLY_ASYNC_ROLLOUT_PATH)

    _resolve_rollout_functions(args)

    assert args.rollout_function_path == FULLY_ASYNC_ROLLOUT_PATH


def test_the_flag_still_rejects_a_different_rollout_function():
    """Two different selections remain a misconfiguration."""
    args = _fully_async_candidate_args(fully_async=True, rollout_function_path="pkg.CustomRolloutFn")

    with pytest.raises(AssertionError, match="pass only one"):
        _resolve_rollout_functions(args)


def test_an_ordinary_rollout_function_path_stays_untouched():
    args = _fully_async_candidate_args(rollout_function_path="pkg.CustomRolloutFn")

    _resolve_rollout_functions(args)

    assert args.fully_async is False
    assert args.rollout_function_path == "pkg.CustomRolloutFn"


def test_fully_async_rejects_abort_pause_mode():
    """Generation is always in flight, so aborting on every weight update would kill it."""
    args = _make_fully_async_args(colocate=False, pause_generation_mode="abort")

    with pytest.raises(AssertionError, match="pause-generation-mode abort"):
        _resolve_rollout_functions(args)

    args.pause_generation_mode = "retract"
    _resolve_rollout_functions(args)


def _make_fully_async_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        fully_async=True,
        multi_lora=False,
        rollout_function_path=None,
        eval_function_path=None,
        colocate=True,
        offload_rollout=True,
        offload_rollout_level=["kv_cache", "weight"],
        update_weights_interval=1,
        partial_rollout=False,
        pause_generation_mode="retract",
        namespaced_radix_cache=False,
        recompute_logprobs_via_prefill=False,
        rollout_all_samples_process_path=None,
        eval_num_gpus=0,
        over_sampling_batch_size=None,
        train_backend="megatron",
        ft_components=[],
    )
    return SimpleNamespace(**{**defaults, **overrides})


def test_fully_async_accepts_colocate():
    """The driver-orchestrated colocate path is allowed."""
    _resolve_rollout_functions(_make_fully_async_args())


def test_fully_async_colocate_rejects_fsdp_train_backend():
    """Only the megatron IPC updater lets the driver own the pause/continue window."""
    args = _make_fully_async_args(train_backend="fsdp")

    with pytest.raises(AssertionError, match="megatron IPC weight updater"):
        _resolve_rollout_functions(args)


def test_fully_async_colocate_rejects_in_place_pause_mode():
    """Colocate releases the KV cache, so in_place cannot keep its promise to preserve it."""
    args = _make_fully_async_args(pause_generation_mode="in_place")

    with pytest.raises(AssertionError, match="pause-generation-mode retract"):
        _resolve_rollout_functions(args)


def test_fully_async_colocate_rejects_rollout_fault_tolerance():
    """A cell replaced inside the training pause would serve without the pause or its KV cache."""
    args = _make_fully_async_args(ft_components=["rollout"])

    with pytest.raises(AssertionError, match="rollout fault tolerance"):
        _resolve_rollout_functions(args)


class TestClusterBackend:

    def _parse(self, extra):
        return _megatron_and_miles_parser().parse_args(extra + REQUIRED_ARGS)

    def test_defaults_to_ray(self):
        """Runs that do not mention the flag keep the ray-launched worker behaviour."""
        assert self._parse([]).cluster_backend == "ray"

    @pytest.mark.parametrize("backend", ["ray", "kubernetes"])
    def test_accepts_supported_backends(self, backend):
        """Both supported backends parse into the raw string."""
        assert self._parse(["--cluster-backend", backend]).cluster_backend == backend

    def test_rejects_unknown_backend(self):
        """An unsupported backend name fails at parse time instead of later."""
        with pytest.raises(SystemExit):
            self._parse(["--cluster-backend", "slurm"])

    def test_validation_accepts_kubernetes_now_that_it_provisions_workers(self):
        """The kubernetes backend observes platform-created workers, so validation must let a run reach it."""
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.cluster_backend == "kubernetes"

    def test_the_custom_config_file_still_decides_the_backend(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The config file overwrites args after the flags are parsed, so its backend must be the one that survives."""
        config = tmp_path / "override.yaml"
        config.write_text("cluster_backend: kubernetes\n")
        args = self._parse(["--custom-config-path", str(config), "--num-rollout", "1"])

        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert args.cluster_backend == "kubernetes"
        assert "--custom-config-path is deprecated" in caplog.text

    def test_a_kubernetes_run_is_moved_onto_the_mooncake_object_store(self):
        """A ray store reference can only be redeemed by a ray driver, and this run has none."""
        args = self._parse(["--cluster-backend", "kubernetes", "--object-store-backend", "ray", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.object_store_backend == "mooncake"

    def test_the_override_outlives_the_custom_config_file(self, tmp_path):
        """That file is applied late, so a ray store named there would otherwise survive the override."""
        config = tmp_path / "override.yaml"
        config.write_text("cluster_backend: kubernetes\nobject_store_backend: ray\n")
        args = self._parse(["--custom-config-path", str(config), "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.object_store_backend == "mooncake"

    def test_the_store_this_backend_chose_is_also_configured_by_it(self):
        """The launcher asserts these kwargs exist and rewrites their host to the master it starts, so
        a run that never asked for mooncake in the first place must not have to name them itself: with
        them unset, every kubernetes run using the defaults died before a single pod did any work."""
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1"])

        miles_validate_args(args)

        assert ":" in args.mooncake_store_init_kwargs["master_server_address"]
        assert set(args.mooncake_store_init_kwargs) == set(compute_mooncake_init_kwargs_vanilla())

    def test_a_named_store_configuration_is_left_alone(self):
        """A run that configured the store itself knows something the default cannot."""
        named = '{"master_server_address": "10.0.0.2:60000", "protocol": "rdma"}'
        args = self._parse(
            ["--cluster-backend", "kubernetes", "--mooncake-store-init-kwargs", named, "--num-rollout", "1"]
        )

        miles_validate_args(args)

        assert args.mooncake_store_init_kwargs == {"master_server_address": "10.0.0.2:60000", "protocol": "rdma"}

    def test_the_platform_environment_answers_the_store_defaults_of_a_kubernetes_run(self, monkeypatch):
        """The invented defaults outranked the variables the platform configures its pods through."""
        _clear_mooncake_env(monkeypatch)
        monkeypatch.setenv("MOONCAKE_MASTER", "10.1.1.2:50051")
        monkeypatch.setenv("MOONCAKE_PROTOCOL", "rdma")
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.mooncake_store_init_kwargs["master_server_address"] == "10.1.1.2:50051"
        assert args.mooncake_store_init_kwargs["protocol"] == "rdma"

    def test_a_field_the_platform_environment_leaves_alone_keeps_the_launcher_default(self, monkeypatch):
        """The launcher asserts every one of these kwargs exists, so none of them may go missing."""
        _clear_mooncake_env(monkeypatch)
        monkeypatch.setenv("MOONCAKE_MASTER", "10.1.1.2:50051")
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1"])

        miles_validate_args(args)

        assert set(args.mooncake_store_init_kwargs) == set(compute_mooncake_init_kwargs_vanilla())
        assert args.mooncake_store_init_kwargs["protocol"] == "tcp"

    def test_a_named_store_configuration_still_outranks_the_environment(self, monkeypatch):
        """A run that configured the store itself knows more than the pod's platform does."""
        _clear_mooncake_env(monkeypatch)
        monkeypatch.setenv("MOONCAKE_MASTER", "10.9.9.9:50051")
        named = '{"master_server_address": "10.0.0.2:60000"}'
        args = self._parse(
            ["--cluster-backend", "kubernetes", "--mooncake-store-init-kwargs", named, "--num-rollout", "1"]
        )

        miles_validate_args(args)

        assert args.mooncake_store_init_kwargs == {"master_server_address": "10.0.0.2:60000"}

    def test_a_ray_run_is_given_no_store_configuration_by_the_environment(self, monkeypatch):
        """The ray store reads none of these variables, and inventing kwargs would misreport the run."""
        _clear_mooncake_env(monkeypatch)
        monkeypatch.setenv("MOONCAKE_MASTER", "10.1.1.2:50051")
        args = self._parse(["--cluster-backend", "ray", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.mooncake_store_init_kwargs is None

    def test_a_ray_run_is_not_given_a_store_it_does_not_use(self):
        """The ray store needs none of this, and inventing kwargs would misreport what the run uses."""
        args = self._parse(["--cluster-backend", "ray", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.mooncake_store_init_kwargs is None

    def test_a_ray_run_may_keep_the_ray_object_store(self):
        """Every existing run takes this path, and nothing about it changed."""
        args = self._parse(["--cluster-backend", "ray", "--object-store-backend", "ray", "--num-rollout", "1"])

        miles_validate_args(args)

        assert args.object_store_backend == "ray"

    def test_refuses_a_kubernetes_run_that_posts_through_the_ray_cluster(self):
        """Distributed POST reads ray.nodes(), which answers nothing where there is no cluster."""
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1", "--use-distributed-post"])

        with pytest.raises(AssertionError, match="--use-distributed-post"):
            miles_validate_args(args)

    def test_a_colocated_kubernetes_run_defaults_to_same_pod(self):
        """The previous path is unmaintained, so a run lands on it only by naming it."""
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1", "--colocate"])

        miles_validate_args(args)

        assert args.kubernetes_colocate_mode == "same-pod"

    @pytest.mark.parametrize(
        "backend_args", [["--cluster-backend", "ray", "--colocate"], ["--cluster-backend", "kubernetes"]]
    )
    def test_refuses_a_colocate_mode_where_it_has_no_effect(self, backend_args: list[str]):
        """Only a colocated Kubernetes run reads the mode; elsewhere it would be a silent no-op."""
        args = self._parse([*backend_args, "--num-rollout", "1", "--kubernetes-colocate-mode", "pairing"])

        with pytest.raises(AssertionError, match="--kubernetes-colocate-mode pairing"):
            miles_validate_args(args)

    def test_a_debug_rollout_only_run_drops_the_colocate_mode_with_colocate(self):
        """That run has no trainer to share gpus with, and its command line is the training run's plus one flag."""
        args = self._parse(
            [
                "--cluster-backend",
                "kubernetes",
                "--num-rollout",
                "1",
                "--colocate",
                "--kubernetes-colocate-mode",
                "same-pod",
                "--debug-rollout-only",
            ]
        )

        miles_validate_args(args)

        assert (args.colocate, args.kubernetes_colocate_mode) == (False, None)

    @pytest.mark.parametrize("mode_args", [[], ["--kubernetes-colocate-mode", "same-pod"]])
    def test_refuses_a_same_pod_run_that_heals_trainer_cells(self, mode_args: list[str]):
        """Its engines run inside the trainer's pods, so a healed trainer cell would take live engines with it."""
        args = self._parse(
            [
                "--cluster-backend",
                "kubernetes",
                "--num-rollout",
                "1",
                "--colocate",
                "--use-fault-tolerance",
                "--ft-components",
                "train",
                *mode_args,
            ]
        )

        with pytest.raises(AssertionError, match="--colocate with train fault tolerance"):
            miles_validate_args(args)

    def test_a_kubernetes_run_may_use_the_output_store(self):
        """Its engines name the store their pod address and the in-cluster master, so it has nothing to refuse."""
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1", "--use-output-store"])

        miles_validate_args(args)

        assert args.use_output_store

    def test_refuses_a_kubernetes_run_that_drives_multi_lora(self, tmp_path: Path, monkeypatch) -> None:
        """The multi-LoRA controller calls into RayWorkerManager, which this backend never instantiates."""
        from transformers import Qwen3Config

        monkeypatch.setattr(
            "miles.backends.megatron_utils.lora.target_modules.check_fused_lora_selection", lambda *a, **k: None
        )
        Qwen3Config(num_hidden_layers=1).save_pretrained(tmp_path)
        args = self._parse(
            [
                "--cluster-backend",
                "kubernetes",
                "--num-rollout",
                "1",
                "--multi-lora-n-adapters",
                "2",
                "--lora-rank",
                "8",
                "--megatron-to-hf-mode",
                "bridge",
                "--target-modules",
                "q_proj",
                "--hf-checkpoint",
                str(tmp_path),
            ]
        )

        with pytest.raises(AssertionError, match="--multi-lora-n-adapters"):
            miles_validate_args(args)

    def test_refuses_these_modes_before_the_run_reaches_them(self):
        """Each of them failed deep inside a started run, after the launcher had reported success."""
        args = self._parse(["--cluster-backend", "kubernetes", "--num-rollout", "1", "--use-distributed-post"])

        with pytest.raises(AssertionError):
            miles_validate_args(args)

        assert args.use_distributed_post is True

    def test_a_ray_run_may_still_post_through_the_ray_cluster(self):
        """These are Ray-only modes, not modes a run may no longer have."""
        args = self._parse(["--cluster-backend", "ray", "--num-rollout", "1", "--use-distributed-post"])

        miles_validate_args(args)

        assert args.use_distributed_post is True


def test_recompute_logprobs_via_prefill_flag_is_parsed():
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)

    args = parser.parse_args(["--recompute-logprobs-via-prefill"] + REQUIRED_ARGS)

    assert args.recompute_logprobs_via_prefill is True


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--rollout-top-p", "0"], "--rollout-top-p must be in"),
        (["--rollout-top-k", "0"], "--rollout-top-k must be -1 or at least 1"),
        (
            ["--rollout-top-p", "0.95"],
            "--rollout-top-p below 1 requires a positive --rollout-top-k",
        ),
        (
            [
                "--rollout-top-p",
                "0.95",
                "--rollout-top-k",
                "32",
                "--true-on-policy-mode",
                "--recompute-logprobs-via-prefill",
            ],
            "sampling-support replay cannot be combined with --recompute-logprobs-via-prefill",
        ),
        (
            [
                "--rollout-top-p",
                "0.95",
                "--rollout-top-k",
                "32",
                "--kl-coef",
                "0.1",
            ],
            "cannot currently be combined with reference KL or teacher distillation",
        ),
        (
            [
                "--rollout-top-p",
                "0.95",
                "--rollout-top-k",
                "32",
                "--use-kl-loss",
            ],
            "cannot currently be combined with reference KL or teacher distillation",
        ),
        (
            [
                "--rollout-top-p",
                "0.95",
                "--rollout-top-k",
                "32",
                "--use-opd",
            ],
            "cannot currently be combined with reference KL or teacher distillation",
        ),
    ],
)
def test_sampling_support_arguments_fail_closed(extra, message):
    parser = get_megatron_arg_parser()
    args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    with pytest.raises(ValueError, match=message):
        miles_validate_args(args)


@pytest.mark.parametrize(
    ("extra", "vocab_size", "message"),
    [
        (["--true-on-policy-mode"], 151_936, "does not support --true-on-policy-mode"),
        (["--rollout-top-k", "32"], 151_936, "does not support sampling-support replay"),
        ([], None, "needs --vocab-size"),
    ],
    ids=["true_on_policy", "sampling_support_replay", "no_vocab_size"],
)
def test_fused_log_probs_backend_rejects_what_it_does_not_cover(extra, vocab_size, message):
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)
    args = parser.parse_args(["--log-probs-backend", "fused", "--num-rollout", "1"] + extra + REQUIRED_ARGS)
    args.vocab_size = vocab_size  # a Megatron flag, absent from this parser
    args.use_sampling_support_replay = "--rollout-top-k" in extra  # derived by miles_validate_args

    with pytest.raises(ValueError, match=message):
        validate_log_probs_backend_args(args)


def _discovery_timeout_args(timeout: float) -> SimpleNamespace:
    return SimpleNamespace(rollout_external_engine_discovery_timeout=timeout)


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_external_engine_discovery_timeout_must_be_positive_and_finite(timeout):
    """0 would probe once, NaN would retry forever, inf never gives up; none of them is a deadline."""
    with pytest.raises(ValueError, match="must be a positive, finite number of seconds"):
        validate_external_engine_discovery_timeout(_discovery_timeout_args(timeout))


def _fused_lm_head_args(extra):
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)
    args = parser.parse_args(["--log-probs-backend", "fused_lm_head", "--num-rollout", "1"] + extra + REQUIRED_ARGS)
    args.vocab_size = 151_936  # a Megatron flag, absent from this parser
    args.use_sampling_support_replay = False  # derived by miles_validate_args
    args.overlap_moe_expert_parallel_comm = False  # Megatron flags
    args.defer_embedding_wgrad_compute = False
    args.cross_entropy_loss_fusion = False
    args.cross_entropy_fusion_impl = "native"
    return args


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--true-on-policy-mode"], "fused_lm_head does not support --true-on-policy-mode"),
        (["--train-backend", "fsdp"], "needs --train-backend megatron"),
        (["--loss-type", "custom_loss"], "supports --loss-type policy_loss and sft_loss"),
        (["--loss-type", "score_centering"], "supports --loss-type policy_loss and sft_loss"),
        (["--multi-lora-n-adapters", "2"], "does not support multi-LoRA"),
    ],
    ids=["true_on_policy", "fsdp", "custom_loss", "score_centering", "multi_lora"],
)
def test_fused_lm_head_backend_rejects_what_it_does_not_cover(extra, message):
    with pytest.raises(ValueError, match=message):
        validate_log_probs_backend_args(_fused_lm_head_args(extra))


@pytest.mark.parametrize(
    ("megatron_flag", "message"),
    [
        ("overlap_moe_expert_parallel_comm", "does not support --overlap-moe-expert-parallel-comm"),
        ("defer_embedding_wgrad_compute", "does not support --defer-embedding-wgrad-compute"),
    ],
)
def test_fused_lm_head_backend_rejects_megatron_schedules_it_breaks(megatron_flag, message):
    args = _fused_lm_head_args(["--train-backend", "megatron"])
    setattr(args, megatron_flag, True)
    with pytest.raises(ValueError, match=message):
        validate_log_probs_backend_args(args)


@pytest.mark.parametrize(
    ("backend", "lora_rank", "targets", "rejected"),
    [
        ("fused_lm_head", 8, ["model.layers.*.self_attn.q_proj", "lm_head"], True),
        ("fused_lm_head", 8, ["model.layers.*.self_attn.q_proj"], False),
        ("fused_lm_head", 0, ["lm_head"], False),
        ("fused", 8, ["lm_head"], False),
    ],
    ids=["unembed_adapted", "no_unembed", "lora_off", "other_backend"],
)
def test_fused_lm_head_backend_rejects_lora_on_the_output_layer(backend, lora_rank, targets, rejected):
    args = SimpleNamespace(
        log_probs_backend=backend,
        lora_rank=lora_rank,
        lora_adapter_path=None,
        hf_lora_targets=targets,
        hf_checkpoint="unused",
    )
    hf_config = SimpleNamespace(to_dict=lambda: {"model_type": "qwen3"})
    with patch("miles.utils.arguments.load_hf_config", return_value=hf_config):
        if rejected:
            with pytest.raises(ValueError, match="does not support LoRA on the output layer"):
                _validate_fused_lm_head_lora_targets(args)
        else:
            _validate_fused_lm_head_lora_targets(args)


@pytest.mark.parametrize("loss_type", ["policy_loss", "sft_loss"])
def test_fused_lm_head_backend_accepts_policy_and_sft_losses_on_megatron(loss_type):
    validate_log_probs_backend_args(_fused_lm_head_args(["--loss-type", loss_type, "--train-backend", "megatron"]))


@pytest.mark.parametrize("mtp_training", [False, True])
def test_fused_lm_head_backend_warns_once_that_mtp_heads_keep_their_logits(mtp_training, caplog):
    extra = ["--train-backend", "megatron"] + (["--enable-mtp-training"] if mtp_training else [])
    with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
        validate_log_probs_backend_args(_fused_lm_head_args(extra))
    assert caplog.text.count("does not cover the MTP heads") == int(mtp_training)


def test_fused_lm_head_backend_does_not_warn_when_the_mtp_loss_skips_its_logits(caplog):
    args = _fused_lm_head_args(["--train-backend", "megatron", "--enable-mtp-training"])
    args.cross_entropy_loss_fusion = True
    args.cross_entropy_fusion_impl = "linear"
    with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
        validate_log_probs_backend_args(args)
    assert "does not cover the MTP heads" not in caplog.text


@pytest.mark.parametrize(
    ("sampling_args", "expected"),
    [
        ([], False),
        (["--rollout-top-k", "32"], True),
        (["--rollout-top-p", "0.95", "--rollout-top-k", "32"], True),
    ],
)
@pytest.mark.parametrize("candidate_count", [0, 64])
def test_sampling_replay_and_logprobs_mode_are_derived_from_rollout_filters(sampling_args, expected, candidate_count):
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        sampling_args + ["--num-rollout", "1", "--rollout-top-logprobs-num", str(candidate_count)] + REQUIRED_ARGS
    )

    miles_validate_args(args)
    assert args.use_sampling_support_replay is expected
    assert args.rollout_sampling_logprobs_mode == ("support" if expected else "selected")


def test_sglang_parallel_sizes_keep_server_args_destinations():
    parser = add_sglang_arguments(argparse.ArgumentParser())
    RouterConfig.add_arguments(parser)
    args = parser.parse_args(
        [
            "--sglang-tp-size",
            "6",
            "--sglang-attention-data-parallel-size",
            "2",
            "--sglang-pipeline-parallel-size",
            "3",
            "--sglang-expert-parallel-size",
            "4",
            "--sglang-attention-context-parallel-size",
            "5",
        ]
    )
    args.rollout_num_gpus_per_engine = 8 * args.sglang_pp_size
    args.true_on_policy_mode = False
    args.loss_type = "policy_loss"
    args.use_session_server = False
    args.recompute_logprobs_via_prefill = False

    validate_sglang_args(args)

    assert args.sglang_tp_size == 8
    assert args.sglang_attn_dp_size == 2
    assert args.sglang_pp_size == 3
    assert args.sglang_ep_size == 4
    assert args.sglang_attn_cp_size == 5


_SHARED_STORE_ARGS = [
    "--object-store-backend",
    "mooncake",
    "--mooncake-store-init-kwargs",
    '{"master_server_address": "the-master:50051"}',
]

_PRIMARY_ARGS = ["--deploy-component", "primary", "--trainer-controller-addrs", "actor=10.0.0.1:8000"]

_SPLIT_RUN_UUID_ARGS = ["--run-uuid", "0123456789abcdef"]

_RAY_RPC_ARGS = ["--cluster-backend", "ray", "--worker-comm-backend", "rpc"]

_RAY_ACTOR_ARGS = ["--cluster-backend", "ray", "--worker-comm-backend", "ray"]

_INFERENCE_ARGS = [
    "--deploy-component",
    "inference",
    "--deploy-instance-id",
    "dc1",
    "--inference-controller-addr",
    "controller:8000",
]


def _parse_deploy_args(extra, *, use_critic: bool = False, resolve_fault_tolerance: bool = False):
    parser = get_megatron_arg_parser()
    args = parser.parse_args(["--cluster-backend", "kubernetes", *extra, *REQUIRED_ARGS, "--num-rollout", "1"])
    args.use_critic = use_critic
    if resolve_fault_tolerance:
        args.ft_components = _resolve_ft_components(args)
        args.api_server_port = _resolve_api_server_port(args)
        args.mini_ft_controller_enable = _resolve_mini_ft_controller_enable(args)
    else:
        args.ft_components = []
        args.mini_ft_controller_enable = False
    return args


class TestDeployComponent:
    def _parse(self, extra):
        return _parse_deploy_args(extra)

    def _parse_validated(self, extra):
        return _parse_deploy_args(extra, resolve_fault_tolerance=True)

    def test_defaults_to_deploying_the_whole_run(self):
        """A run that does not mention the flag is one deployment, exactly as before the flag existed."""
        assert self._parse([]).deploy_component == "all"

    def test_rejects_a_component_that_names_no_part_of_a_run(self):
        """The values partition the run, so an unknown name would deploy an undefined subset."""
        with pytest.raises(SystemExit):
            self._parse(["--deploy-component", "rollout"])

    def test_rejects_an_instance_of_a_component_a_run_has_exactly_one_of(self):
        """Two primaries would be two orchestration scripts driving one run against each other."""
        with pytest.raises(AssertionError, match="--deploy-instance-id"):
            _validate_deploy_component(self._parse(["--deploy-component", "primary", "--deploy-instance-id", "west"]))

    def test_an_unsplit_run_is_validated_exactly_as_it_was_before_the_flag(self):
        """`all` must stay free of every split-only requirement, or it would break every existing launch."""
        _validate_deploy_component(self._parse([]))

    def test_a_trainer_deployment_needs_no_addresses(self):
        """It calls nobody: the orchestration script calls it, so it has nothing to be told."""
        _validate_deploy_component(self._parse(["--deploy-component", "trainer", *_SHARED_STORE_ARGS]))

    def test_an_inference_deployment_needs_no_shared_object_store(self):
        """Its engines are called over http and redeem no reference of the run, so nothing crosses stores."""
        _validate_deploy_component(_parse_deploy_args([*_INFERENCE_ARGS, "--object-store-backend", "ray"]))

    def test_a_trainer_deployment_has_to_share_an_object_store(self):
        """A ray reference is redeemable only inside the deployment that made it, and the data crosses deployments."""
        with pytest.raises(AssertionError, match="--object-store-backend"):
            _validate_deploy_component(self._parse(["--deploy-component", "trainer", "--object-store-backend", "ray"]))

    def test_a_trainer_deployment_has_to_be_told_where_the_store_master_is(self):
        """It runs no master of its own, so an unnamed one leaves it writing into a store nobody else reads."""
        with pytest.raises(AssertionError, match="master_server_address"):
            _validate_deploy_component(
                self._parse(["--deploy-component", "trainer", "--object-store-backend", "mooncake"])
            )

    def test_the_store_master_address_has_to_carry_a_port(self):
        """A host without a port cannot be dialed, and the failure would surface as a hang much later."""
        with pytest.raises(AssertionError, match="master_server_address"):
            _validate_deploy_component(
                self._parse(
                    [
                        "--deploy-component",
                        "trainer",
                        "--object-store-backend",
                        "mooncake",
                        "--mooncake-store-init-kwargs",
                        '{"master_server_address": "the-master"}',
                    ]
                )
            )

    def test_a_trainer_deployment_is_still_asked_where_the_store_master_is(self):
        """The kubernetes default that spares a whole run from naming its own store must not answer for a
        deployment that runs no master, or the assert above never fires again and the trainer quietly dials
        a master that is not there."""
        args = _parse_deploy_args(
            ["--deploy-component", "trainer", "--object-store-backend", "mooncake", *_SPLIT_RUN_UUID_ARGS]
        )

        with pytest.raises(AssertionError, match="master_server_address"):
            miles_validate_args(args)

    def test_a_primary_deployment_is_still_given_the_store_it_starts(self):
        """It runs the master itself, so the launcher's assert on these kwargs must still find them."""
        args = _parse_deploy_args([*_PRIMARY_ARGS, *_SPLIT_RUN_UUID_ARGS])

        miles_validate_args(args)

        assert set(args.mooncake_store_init_kwargs) == set(compute_mooncake_init_kwargs_vanilla())

    def test_a_primary_deployment_has_to_be_told_where_the_trainer_is(self):
        """Nothing derives another release's pod names, so an unnamed trainer is unreachable."""
        with pytest.raises(AssertionError, match="--trainer-controller-addrs"):
            _validate_deploy_component(self._parse(["--deploy-component", "primary", *_SHARED_STORE_ARGS]))

    def test_a_fully_addressed_primary_deployment_validates(self):
        """The address is what makes an orchestration script able to run without its own trainer."""
        _validate_deploy_component(self._parse([*_PRIMARY_ARGS, *_SHARED_STORE_ARGS]))

    def test_a_primary_deployment_shares_an_object_store_too(self):
        """It writes the rollout data the trainer deployment reads, which its own store alone cannot carry."""
        with pytest.raises(AssertionError, match="--object-store-backend"):
            _validate_deploy_component(self._parse([*_PRIMARY_ARGS, "--object-store-backend", "ray"]))

    @pytest.mark.parametrize("component", ["trainer", "all"])
    def test_refuses_a_static_address_for_the_trainer_this_launch_deploys_itself(self, component):
        """A static address describes what another launch deploys, so one for our own release is a contradiction."""
        with pytest.raises(AssertionError, match="--trainer-controller-addrs"):
            _validate_deploy_component(
                self._parse(
                    [
                        "--deploy-component",
                        component,
                        "--trainer-controller-addrs",
                        "10.0.0.1:8000",
                        *_SHARED_STORE_ARGS,
                    ]
                )
            )

    def test_refuses_a_split_primary_that_keeps_an_api_server_for_cells_it_does_not_deploy(self):
        """It watches cells another release owns, so an api server here would answer for nothing it can act on."""
        args = self._parse_validated([*_PRIMARY_ARGS, "--use-fault-tolerance", *_SHARED_STORE_ARGS])

        assert args.api_server_port
        with pytest.raises(AssertionError, match="--api-server-port 0"):
            _validate_deploy_component(args)

    def test_a_split_primary_that_turned_its_api_server_off_validates(self):
        """Passing 0 is what says the cells it watches are served by the deployments that own them."""
        args = self._parse_validated(
            [*_PRIMARY_ARGS, "--use-fault-tolerance", "--api-server-port", "0", *_SHARED_STORE_ARGS]
        )

        assert args.api_server_port == 0
        _validate_deploy_component(args)

    def test_a_trainer_deployment_keeps_the_fault_tolerance_of_its_own_cells(self):
        """Its controller watches its own ranks, and it serves them from an api server of its own."""
        _validate_deploy_component(
            self._parse_validated(
                [
                    "--deploy-component",
                    "trainer",
                    "--use-fault-tolerance",
                    "--ft-components",
                    "train",
                    *_SHARED_STORE_ARGS,
                ]
            )
        )

    def test_refuses_a_trainer_deployment_asked_to_answer_for_cells_it_does_not_deploy(self):
        """rollout defaults on, and its engines live in another release, which this launch cannot suspend."""
        with pytest.raises(AssertionError, match="--ft-components train"):
            _validate_deploy_component(
                self._parse_validated(["--deploy-component", "trainer", "--use-fault-tolerance", *_SHARED_STORE_ARGS])
            )

    def test_refuses_to_split_a_colocated_run(self):
        """Colocated trainers and engines share gpus, so they can only be installed as one unit."""
        with pytest.raises(AssertionError, match="--colocate"):
            _validate_deploy_component(self._parse(["--deploy-component", "trainer", "--colocate"]))

    @pytest.mark.parametrize("component", ["trainer", "primary"])
    def test_refuses_to_split_a_ray_run_whose_workers_are_actor_handles(self, component):
        """A ray-comm worker is reached by a handle of its own launch, so the other half could never dial it."""
        with pytest.raises(AssertionError, match="--worker-comm-backend ray"):
            _validate_deploy_component(
                self._parse([*_RAY_ACTOR_ARGS, "--deploy-component", component, *_SHARED_STORE_ARGS])
            )

    def test_splits_a_ray_run_whose_workers_speak_rpc(self):
        """Its trainer controllers listen on rpc ports, which a launch against another ray cluster can dial."""
        _validate_deploy_component(self._parse([*_RAY_RPC_ARGS, "--deploy-component", "trainer", *_SHARED_STORE_ARGS]))

    def test_the_dialing_half_of_a_ray_run_splits_too(self):
        """The primary half runs the script, and rpc is what lets it call a trainer it never deployed."""
        _validate_deploy_component(self._parse([*_RAY_RPC_ARGS, *_PRIMARY_ARGS, *_SHARED_STORE_ARGS]))

    def test_refuses_a_primary_deployment_that_leaves_one_of_its_roles_unaddressed(self):
        """Installing the release first and finding the critic missing at init leaves a broken run running."""
        args = self._parse([*_PRIMARY_ARGS, *_SHARED_STORE_ARGS])
        args.use_critic = True

        with pytest.raises(AssertionError, match=r"--trainer-controller-addrs must name each of .* exactly once"):
            _validate_deploy_component(args)

    def test_refuses_an_address_that_is_not_a_host_and_port(self):
        """An unparseable address is found by the launch that installs the release, not by the one that dials it."""
        with pytest.raises(AssertionError, match="host:port"):
            _validate_deploy_component(
                self._parse(
                    [
                        "--deploy-component",
                        "primary",
                        "--trainer-controller-addrs",
                        "actor=10.0.0.1",
                        *_SHARED_STORE_ARGS,
                    ]
                )
            )

    def test_rejects_an_instance_of_a_component_a_run_has_one_of(self):
        """Two primaries would be two orchestration scripts driving one run against each other."""
        with pytest.raises(AssertionError, match="--deploy-instance-id"):
            _validate_deploy_component(
                _parse_deploy_args(["--deploy-component", "primary", "--deploy-instance-id", "west"])
            )

    def test_rejects_an_instance_of_the_selector_for_all_components(self):
        """`all` is not a component, so there is no instance of it to deploy."""
        with pytest.raises(AssertionError, match="--deploy-instance-id"):
            _validate_deploy_component(_parse_deploy_args(["--deploy-instance-id", "west"]))

    def test_rejects_an_engine_group_name_that_cannot_name_a_release(self):
        """It names the release and the pool ids of its engines, and helm and kubernetes both refuse that name."""
        with pytest.raises(AssertionError, match="--deploy-instance-id"):
            _validate_deploy_component(_parse_deploy_args([*_INFERENCE_ARGS, "--deploy-instance-id", "DC 1"]))

    def test_rejects_an_engine_group_name_too_long_to_sit_inside_a_pool_id(self):
        """Every engine pool id of this deployment carries it, and kubernetes bounds those names."""
        with pytest.raises(AssertionError, match="characters"):
            _validate_deploy_component(
                _parse_deploy_args(
                    [*_INFERENCE_ARGS, "--deploy-instance-id", "a" * (DEPLOY_INSTANCE_ID_MAX_LENGTH + 1)]
                )
            )

    def test_takes_an_engine_group_name_that_can(self):
        """The lowercase dashed form is what the chart and the pool ids it namespaces both accept."""
        _validate_deploy_component(_parse_deploy_args([*_INFERENCE_ARGS, "--deploy-instance-id", "dc-1"]))

    def test_a_named_trainer_deployment_is_validated_as_a_trainer_deployment(self):
        """The instance names the release; nothing about the rules of a trainer deployment changes with it."""
        _validate_deploy_component(
            self._parse(["--deploy-component", "trainer", "--deploy-instance-id", "actor", *_SHARED_STORE_ARGS])
        )

    def test_rejects_a_trainer_deployment_whose_arguments_describe_several_trainers(self):
        """It carries one trainer, and arguments naming more mean it was handed the whole run's config."""
        with pytest.raises(AssertionError, match="describe 2"):
            _validate_deploy_component(
                self._parse(
                    [
                        "--deploy-component",
                        "trainer",
                        "--megatron-config",
                        encode_megatron_config("a", "b"),
                        *_SHARED_STORE_ARGS,
                    ]
                )
            )

    def test_rejects_a_trainer_deployment_that_grows_itself_a_critic(self):
        """--use-critic appends a second trainer, and this release carries exactly the one its config declares."""
        with pytest.raises(AssertionError, match="describe 2"):
            _validate_deploy_component(
                _parse_deploy_args(["--deploy-component", "trainer", *_SHARED_STORE_ARGS], use_critic=True)
            )

    def test_rejects_a_trainer_deployment_whose_config_declares_the_critic(self, tmp_path):
        """A run synthesizes its critic from --use-critic, so no deployment can be handed one to carry."""
        with pytest.raises(AssertionError, match="declares a critic"):
            _validate_deploy_component(
                self._parse(
                    [
                        "--deploy-component",
                        "trainer",
                        "--megatron-config",
                        write_megatron_config_trainers(tmp_path, [{"model_id": "a", "role": "critic"}]),
                        *_SHARED_STORE_ARGS,
                    ]
                )
            )

    def test_rejects_an_instance_that_is_not_the_trainer_its_config_declares(self):
        """The run reaches a trainer by the id its config declares, so a release named otherwise is unreachable."""
        with pytest.raises(AssertionError, match="actro"):
            _validate_deploy_component(
                self._parse(["--deploy-component", "trainer", "--deploy-instance-id", "actro", *_SHARED_STORE_ARGS])
            )

    def test_refuses_a_ray_trainer_deployment_that_debugs_the_rollout_alone(self):
        """It sizes the placement group for an inference side this deployment does not deploy."""
        with pytest.raises(AssertionError, match="--debug-rollout-only"):
            _validate_deploy_component(
                self._parse(
                    [*_RAY_RPC_ARGS, "--deploy-component", "trainer", "--debug-rollout-only", *_SHARED_STORE_ARGS]
                )
            )

    def test_a_ray_trainer_deployment_that_trains_normally_still_validates(self):
        """The refusal is about that one flag, and the split trainer itself is unchanged."""
        _validate_deploy_component(self._parse([*_RAY_RPC_ARGS, "--deploy-component", "trainer", *_SHARED_STORE_ARGS]))

    def test_a_kubernetes_trainer_deployment_is_not_refused_the_flag(self):
        """The empty layout is a ray placement group, which this backend builds none of."""
        _validate_deploy_component(
            self._parse(["--deploy-component", "trainer", "--debug-rollout-only", *_SHARED_STORE_ARGS])
        )

    def test_an_unsplit_ray_run_may_still_debug_the_rollout_alone(self):
        """It deploys the inference side itself, so the layout it sizes has the bundles it asks for."""
        _validate_deploy_component(self._parse([*_RAY_RPC_ARGS, "--debug-rollout-only"]))


class TestInitExpectedNumCells:
    def test_a_run_told_nothing_names_no_number_and_is_left_to_the_default(self):
        """A split run reaches its first rollout on one engine, so the flag is optional for the simplest split."""
        assert _parse_deploy_args([*_PRIMARY_ARGS, *_SHARED_STORE_ARGS]).init_expected_num_cells is None

    def test_a_run_deploying_its_own_engines_is_refused_the_flag(self):
        """It launches every cell it waits for, so a number here would contradict what it deploys."""
        with pytest.raises(AssertionError, match="--init-expected-num-cells"):
            _validate_deploy_component(_parse_deploy_args([*_INFERENCE_ARGS, "--init-expected-num-cells", "2"]))

    def test_a_run_waits_for_as_many_registered_cells_as_it_was_told_to(self):
        """Nothing here can derive the number: the engines are deployed by launches this one never sees."""
        args = _parse_deploy_args([*_PRIMARY_ARGS, *_SHARED_STORE_ARGS, "--init-expected-num-cells", "4"])

        assert args.init_expected_num_cells == 4

    def test_a_run_waiting_for_no_cell_at_all_is_refused(self):
        """It would start the first rollout against an empty fleet and fail on every request it routes."""
        with pytest.raises(AssertionError, match="--init-expected-num-cells"):
            _validate_deploy_component(
                _parse_deploy_args([*_PRIMARY_ARGS, *_SHARED_STORE_ARGS, "--init-expected-num-cells", "0"])
            )

    def test_a_split_trainer_deployment_is_refused_the_flag(self):
        """It instantiates no inference controller, so the number it was given is dropped on the floor."""
        with pytest.raises(AssertionError, match="--init-expected-num-cells"):
            _validate_deploy_component(
                _parse_deploy_args(
                    ["--deploy-component", "trainer", *_SHARED_STORE_ARGS, "--init-expected-num-cells", "2"]
                )
            )

    def test_an_unsplit_run_takes_the_flag_to_keep_its_configs_unchanged_while_it_scales(self):
        """Its derived default follows the engine count, so an elastic run pins it to keep every payload the same."""
        args = _parse_deploy_args(["--init-expected-num-cells", "2"])

        _validate_deploy_component(args)

        assert args.init_expected_num_cells == 2

    def test_the_refusal_names_the_deployments_that_do_take_the_flag(self):
        """Whoever launched the wrong half has to be told which deployments to move the flag to."""
        with pytest.raises(AssertionError, match="needs --deploy-component all or primary"):
            _validate_deploy_component(
                _parse_deploy_args(
                    ["--deploy-component", "trainer", *_SHARED_STORE_ARGS, "--init-expected-num-cells", "2"]
                )
            )

    def test_the_primary_deployment_still_takes_the_flag(self):
        """It is the one that waits for registrations, and nothing else can derive how many to wait for."""
        _validate_deploy_component(
            _parse_deploy_args([*_PRIMARY_ARGS, *_SHARED_STORE_ARGS, "--init-expected-num-cells", "4"])
        )


class TestEngineRegistrationArguments:
    def test_a_fully_told_engine_deployment_validates(self):
        """The controller address is all it needs; it redeems no object store reference of the run."""
        _validate_deploy_component(_parse_deploy_args([*_INFERENCE_ARGS]))

    def test_an_engine_deployment_has_to_be_given_an_instance_id(self):
        """It names the engine pools this deployment reports, and two unnamed ones would report the same pools."""
        with pytest.raises(AssertionError, match="--deploy-instance-id"):
            _validate_deploy_component(
                _parse_deploy_args(["--deploy-component", "inference", "--inference-controller-addr", "c:8000"])
            )

    def test_an_engine_deployment_has_to_be_told_which_controller_to_register_into(self):
        """It holds no controller, so an unnamed one leaves its engines announcing themselves to nobody."""
        with pytest.raises(AssertionError, match="--inference-controller-addr"):
            _validate_deploy_component(
                _parse_deploy_args(["--deploy-component", "inference", "--deploy-instance-id", "dc1"])
            )

    def _parse_with_controller_addr(self, addr):
        return _parse_deploy_args(
            ["--deploy-component", "inference", "--deploy-instance-id", "dc1", "--inference-controller-addr", addr]
        )

    def test_refuses_a_controller_address_that_names_no_port(self):
        """The reporter parses it inside the pods, so an unparseable one costs a whole installed release."""
        with pytest.raises(AssertionError, match="host:port"):
            _validate_deploy_component(self._parse_with_controller_addr("controller"))

    def test_refuses_a_controller_address_that_names_no_host(self):
        """A port on its own is dialable from nowhere, and the engines would register into nothing."""
        with pytest.raises(AssertionError, match="no host"):
            _validate_deploy_component(self._parse_with_controller_addr(":8000"))

    def test_refuses_a_bare_ipv6_controller_address(self):
        """Its own colons cannot be told from the port separator, which the reporter finds out too late."""
        with pytest.raises(AssertionError, match="ipv6"):
            _validate_deploy_component(self._parse_with_controller_addr("fd00::1:8000"))

    def test_takes_a_bracketed_ipv6_controller_address(self):
        """That is the spelling the reporter reads, and an engine deployment may well be given one."""
        _validate_deploy_component(self._parse_with_controller_addr("[fd00::1]:8000"))

    def test_takes_an_ordinary_host_and_port(self):
        """The check has to leave the addresses that already work exactly as they were."""
        _validate_deploy_component(self._parse_with_controller_addr("controller:8000"))

    @pytest.mark.parametrize("component", ["all", "primary", "trainer"])
    def test_only_an_engine_deployment_is_told_where_the_controller_is(self, component):
        """Every other component holds that controller in its own process, so an address contradicts it."""
        with pytest.raises(AssertionError, match="--inference-controller-addr"):
            _validate_deploy_component(
                _parse_deploy_args(
                    [
                        "--deploy-component",
                        component,
                        "--inference-controller-addr",
                        "controller:8000",
                        *_SHARED_STORE_ARGS,
                    ]
                )
            )


class TestAPrimaryTakesItsEnginesFromRegistrations:
    def test_a_primary_told_where_the_engines_already_are_is_refused(self):
        """The addresses are dropped for a primary, leaving it waiting an hour for registrations nobody sends."""
        with pytest.raises(AssertionError, match="--rollout-external-engine-addrs"):
            _validate_deploy_component(
                _parse_deploy_args(
                    [*_PRIMARY_ARGS, *_SHARED_STORE_ARGS, "--rollout-external-engine-addrs", "10.0.0.9:8000"]
                )
            )

    def test_a_primary_given_an_engine_provider_of_its_own_is_refused(self):
        """A primary reads its engines out of the registration hub, so the provider would never be asked."""
        with pytest.raises(AssertionError, match="--custom-inference-engine-provider-path"):
            _validate_deploy_component(
                _parse_deploy_args(
                    [*_PRIMARY_ARGS, *_SHARED_STORE_ARGS, "--custom-inference-engine-provider-path", "pkg.mod.fn"]
                )
            )

    def test_a_run_deploying_its_own_engines_still_takes_both(self):
        """An unsplit run runs the provider it is given, and this check must not narrow that."""
        _validate_deploy_component(
            _parse_deploy_args(["--rollout-external-engine-addrs", "10.0.0.9:8000", *_SHARED_STORE_ARGS])
        )


class TestRunUuidOfASplitRun:
    def _parse(self, extra):
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        return parser.parse_args([*extra, *REQUIRED_ARGS, "--num-rollout", "1"])

    def test_a_ray_split_launch_has_to_be_told_the_run_uuid(self):
        """Each launch would otherwise invent its own, and the handshake would refuse the other deployment."""
        args = self._parse([*_RAY_RPC_ARGS, "--deploy-component", "trainer"])

        with pytest.raises(AssertionError, match="--run-uuid"):
            _resolve_run_uuid(args)

    def test_a_ray_split_launch_that_was_told_one_keeps_it(self):
        """The two launches are joined by nothing else, so the value has to survive verbatim."""
        args = self._parse([*_RAY_RPC_ARGS, "--deploy-component", "trainer", "--run-uuid", "0123456789abcdef"])

        assert _resolve_run_uuid(args) == "0123456789abcdef"

    def test_an_unsplit_run_still_invents_its_own(self):
        """One launch is the whole run, so nothing else has to agree with it."""
        args = self._parse([])

        assert len(_resolve_run_uuid(args)) == RUN_UUID_LENGTH

    def test_a_kubernetes_split_launch_has_to_be_told_it_too(self):
        """Its launcher is given the uuid and stamps it on every part, so no backend mints one of its own."""
        args = self._parse(["--cluster-backend", "kubernetes", "--deploy-component", "trainer"])

        with pytest.raises(AssertionError, match="--run-uuid"):
            _resolve_run_uuid(args)


class TestEvalSglangOverrides:
    """Unset means "inherit --sglang-*", so an unset flag must leave no attribute at all."""

    def _parse(self, argv):
        # Like Megatron's parser: no prefix matching, so a flag SGLang dropped fails instead of hitting a longer one.
        return add_sglang_arguments(argparse.ArgumentParser(allow_abbrev=False)).parse_args(argv)

    def test_unset_flags_produce_no_overrides(self):
        args = self._parse(["--sglang-mem-fraction-static", "0.7"])

        assert collect_eval_sglang_overrides(args) == {}
        assert not hasattr(args, "eval_sglang_mem_fraction_static")

    def test_set_flag_becomes_an_override_without_touching_the_base_family(self):
        args = self._parse(["--sglang-mem-fraction-static", "0.7", "--eval-sglang-mem-fraction-static", "0.9"])

        assert collect_eval_sglang_overrides(args) == {"mem_fraction_static": 0.9}
        assert args.sglang_mem_fraction_static == 0.7

    def test_boolean_can_be_turned_back_off(self):
        args = self._parse(["--sglang-enable-torch-compile", "--no-eval-sglang-enable-torch-compile"])

        assert args.sglang_enable_torch_compile is True
        assert collect_eval_sglang_overrides(args) == {"enable_torch_compile": False}

    def test_parallel_sizes_keep_server_args_destinations(self):
        args = self._parse(["--eval-sglang-data-parallel-size", "2", "--eval-sglang-expert-parallel-size", "4"])

        assert collect_eval_sglang_overrides(args) == {"dp_size": 2, "ep_size": 4}

    def test_tp_size_is_not_exposed(self):
        """A second TP knob could move tp_size off the bundles --eval-num-gpus-per-engine placed."""
        with pytest.raises(SystemExit):
            self._parse(["--eval-sglang-tp-size", "2"])


def test_custom_megatron_post_save_hook_path_is_parsed():
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)

    args = parser.parse_args(["--custom-megatron-post-save-hook-path", "pkg.module.hook"] + REQUIRED_ARGS)

    assert args.custom_megatron_post_save_hook_path == "pkg.module.hook"


def test_custom_megatron_post_save_hook_path_requires_save():
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        ["--custom-megatron-post-save-hook-path", "pkg.module.hook", "--num-rollout", "1"] + REQUIRED_ARGS
    )

    with pytest.raises(
        AssertionError,
        match="'--save' is required when custom_megatron_post_save_hook_path is set.",
    ):
        miles_validate_args(args)


def test_dynamic_global_batch_size_requires_dynamic_batch_size():
    parser = get_megatron_arg_parser()
    args = parser.parse_args(["--use-dynamic-global-batch-size", "--num-rollout", "1"] + REQUIRED_ARGS)

    with pytest.raises(AssertionError, match="requires --use-dynamic-batch-size"):
        miles_validate_args(args)


def test_async_staleness_rejects_two_dynamic_steps_even_if_the_static_batch_matches():
    args = _parse_megatron_args(
        DYNAMIC_BATCH_ARGS
        + [
            "--use-dynamic-global-batch-size",
            "--dynamic-global-batch-steps",
            "2",
            "--fully-async",
            "--async-submit-within-staleness",
            "--max-weight-staleness",
            "1",
            "--n-samples-per-prompt",
            "2",
            "--global-batch-size",
            "128",
        ]
    )
    with pytest.raises(AssertionError, match="one optimizer step per rollout"):
        miles_validate_args(args)


def test_dynamic_global_batch_steps_require_rollout_trimming():
    args = _parse_megatron_args(
        DYNAMIC_BATCH_ARGS
        + ["--use-dynamic-global-batch-size", "--dynamic-global-batch-steps", "2", "--disable-rollout-trim-samples"]
    )
    with pytest.raises(AssertionError, match="--disable-rollout-trim-samples"):
        miles_validate_args(args)


def test_shared_actor_critic_ppo_rejects_indep_dp():
    """Multi-cell PPO used to pass validation and fail only at the first training step's external-data assert."""
    args = _parse_megatron_args(["--advantage-estimator", "ppo", "--indep-dp"] + DYNAMIC_BATCH_ARGS)

    with pytest.raises(AssertionError, match="does not support --indep-dp"):
        miles_validate_args(args)


class TestIndepDpBatchSchedule:
    def test_indep_dp_requires_dynamic_batch_size(self):
        """Static micro-batching cannot align once the live cell count stops dividing the global batch."""
        with pytest.raises(AssertionError, match="requires --use-dynamic-batch-size"):
            miles_validate_args(_parse_megatron_args(["--indep-dp"]))

    def test_train_fault_tolerance_inherits_the_dynamic_batch_size_requirement(self):
        """The train component implies indep_dp, so it must fail the same way instead of at the first fault."""
        with pytest.raises(AssertionError, match="requires --use-dynamic-batch-size"):
            miles_validate_args(_parse_megatron_args(["--use-fault-tolerance", "--ft-components", "train"]))

    def test_indep_dp_rejects_dynamic_global_batch_size(self):
        """The rollout side resolves that flag from a dp_size independent cells never advertise."""
        with pytest.raises(AssertionError, match="does not support --use-dynamic-global-batch-size"):
            miles_validate_args(
                _parse_megatron_args(["--indep-dp", "--use-dynamic-global-batch-size"] + DYNAMIC_BATCH_ARGS)
            )

    def test_indep_dp_with_dynamic_batch_size_passes(self):
        """The supported combination must keep validating, or every trainer FT run is rejected."""
        args = _parse_megatron_args(["--use-fault-tolerance", "--ft-components", "train"] + DYNAMIC_BATCH_ARGS)

        miles_validate_args(args)

        assert args.indep_dp
        assert args.use_dynamic_batch_size


class TestTrainerFaultToleranceMooncakeReplicas:
    @staticmethod
    def _parse(extra: list[str], *, tp: int = 2, pp: int = 1, cp: int = 1) -> argparse.Namespace:
        args = _parse_megatron_args(["--use-fault-tolerance", "--ft-components", "train", *extra, *DYNAMIC_BATCH_ARGS])
        args.tensor_model_parallel_size = tp
        args.pipeline_model_parallel_size = pp
        args.context_parallel_size = cp
        return args

    def test_single_pod_per_cell_kubernetes_requires_two_replicas(self) -> None:
        """One lost trainer pod drops its segment, so a single replica can lose stored rollout data."""
        with pytest.raises(AssertionError, match="--mooncake-replica-num 2 or more"):
            miles_validate_args(self._parse(["--cluster-backend", "kubernetes"]))

        miles_validate_args(self._parse(["--cluster-backend", "kubernetes", "--mooncake-replica-num", "2"]))

    def test_multi_pod_per_cell_kubernetes_requires_more_replicas_than_one_cell_holds(self) -> None:
        """Mooncake spreads replicas across segments without cell awareness, so two replicas can both land in one two-pod cell."""
        base = ["--cluster-backend", "kubernetes", "--actor-num-nodes", "4", "--actor-num-gpus-per-node", "8"]

        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            miles_validate_args(self._parse([*base, "--mooncake-replica-num", "2"], tp=8, pp=2))

        miles_validate_args(self._parse([*base, "--mooncake-replica-num", "3"], tp=8, pp=2))

    def test_kubernetes_counts_only_cells_the_controller_waits_for(self) -> None:
        # The second cell may still be pending when a one-cell startup gate opens.
        base = [
            "--cluster-backend",
            "kubernetes",
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "8",
            "--mooncake-replica-num",
            "2",
            "--trainer-init-expected-num-cells",
        ]
        with pytest.raises(AssertionError, match="leaves no store segment outside"):
            miles_validate_args(self._parse([*base, "1"], tp=8))
        miles_validate_args(self._parse([*base, "2"], tp=8))

    def test_zero_capacity_pods_do_not_count_toward_kubernetes_survival(self) -> None:
        base = [
            "--cluster-backend",
            "kubernetes",
            "--mooncake-replica-num",
            "2",
            "--mooncake-store-init-kwargs",
            '{"master_server_address":"master:50051", "global_segment_size":0}',
        ]
        with pytest.raises(AssertionError, match="0 segment"):
            miles_validate_args(self._parse(base))
        # A split client can rely on sibling trainers and must not inflate the per-cell replica floor.
        miles_validate_args(
            self._parse(
                [
                    *base,
                    "--deploy-component",
                    "trainer",
                    *_SPLIT_RUN_UUID_ARGS,
                    "--actor-num-nodes",
                    "2",
                    "--actor-num-gpus-per-node",
                    "8",
                ],
                tp=8,
                pp=2,
            )
        )

    def test_kubernetes_uses_the_pod_environment_for_partial_init_kwargs(self, monkeypatch):
        base = [
            "--cluster-backend",
            "kubernetes",
            "--mooncake-replica-num",
            "2",
            "--mooncake-store-init-kwargs",
            '{"master_server_address":"master:50051"}',
        ]
        key = "MOONCAKE_GLOBAL_SEGMENT_SIZE"
        monkeypatch.setenv(key, "0")
        miles_validate_args(self._parse(base), trainer_pod_env={})
        monkeypatch.delenv(key)
        with pytest.raises(AssertionError, match="0 segment"):
            miles_validate_args(self._parse(base), trainer_pod_env={key: "0"})
        miles_validate_args(
            self._parse([*base, "--train-env-vars", '{"MOONCAKE_GLOBAL_SEGMENT_SIZE":"1gb"}']),
            trainer_pod_env={key: "0"},
        )

    def test_single_cell_kubernetes_is_refused_even_with_two_replicas(self) -> None:
        """One cell holds every segment, so no replica count can keep a copy outside it."""
        with pytest.raises(AssertionError, match="leaves no store segment outside a lost trainer cell"):
            miles_validate_args(self._parse(["--cluster-backend", "kubernetes", "--mooncake-replica-num", "2"], tp=8))

    def test_ray_with_mooncake_enforces_two_replica_floor_without_rejecting_small_or_partial_nodes(self) -> None:
        """Ray node sizes and packing are only known after placement group creation, so parse time checks only >= 2."""
        ray_small_nodes = [
            "--cluster-backend",
            "ray",
            "--object-store-backend",
            "mooncake",
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "4",
        ]
        with pytest.raises(AssertionError, match="--mooncake-replica-num 2 or more") as exc_info:
            miles_validate_args(self._parse(ray_small_nodes, tp=4))
        assert "kubernetes always uses" not in str(exc_info.value)

        # Default --num-gpus-per-node is 8 (a rollout knob), so 2x4 on 4-GPU or partially occupied 8-GPU nodes must pass parse time.
        miles_validate_args(self._parse([*ray_small_nodes, "--mooncake-replica-num", "2"], tp=4))

        with pytest.raises(AssertionError, match="kubernetes always uses"):
            miles_validate_args(self._parse(["--cluster-backend", "kubernetes"]))

    def test_multi_policy_kubernetes_sizes_replicas_for_the_widest_cell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Losing one cell of the widest policy drops all of its pods, so replicas must clear that cell."""
        from megatron.training import arguments as megatron_arguments

        from miles.ray.specs.train import TrainerSpec
        from miles.utils.args.configs.scaling import ScalingConfig
        from miles.utils.arguments import _kubernetes_mooncake_segment_bounds

        config_path = write_megatron_config_trainers(
            tmp_path,
            [
                {
                    "model_id": "wide",
                    "overrides": {"tensor_model_parallel_size": 8, "pipeline_model_parallel_size": 2},
                },
                {
                    "model_id": "narrow",
                    "overrides": {"tensor_model_parallel_size": 4, "pipeline_model_parallel_size": 1},
                },
            ],
        )
        base = [
            "--cluster-backend",
            "kubernetes",
            "--actor-num-nodes",
            "4",
            "--actor-num-gpus-per-node",
            "8",
            "--megatron-config",
            config_path,
        ]
        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            miles_validate_args(self._parse([*base, "--mooncake-replica-num", "2"]))
        valid = self._parse([*base, "--mooncake-replica-num", "3"])
        miles_validate_args(valid)

        # Parse-time bounds must match TrainerSpec.scheduling for the same multi-policy config.
        monkeypatch.setattr(megatron_arguments, "get_device_arch_version", lambda: 10)
        all_config = parse_megatron_test_config(
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            *DYNAMIC_BATCH_ARGS,
            *base,
            "--num-layers",
            "2",
            "--num-attention-heads",
            "8",
            "--mooncake-replica-num",
            "3",
        )
        scaling = ScalingConfig.slice_from(all_config)
        spec_schedulings = [
            TrainerSpec.create(cfg).scheduling(scaling) for cfg in TrainerSpec.slice_configs(all_config)
        ]
        assert _kubernetes_mooncake_segment_bounds(valid, trainer_pod_env={}) == (
            sum(s.num_cells * s.pods_per_cell() for s in spec_schedulings),
            max(s.pods_per_cell() for s in spec_schedulings),
        )

    def test_split_primary_enforces_at_least_two_replicas_without_judging_unowned_trainer_nodes(self) -> None:
        """Primary deploys no trainers itself, so its own node count must not reject a remote multi-node Ray trainer."""
        base = [
            *_RAY_RPC_ARGS,
            *_PRIMARY_ARGS,
            *_SHARED_STORE_ARGS,
            *_SPLIT_RUN_UUID_ARGS,
            "--api-server-port",
            "0",
        ]
        with pytest.raises(AssertionError, match="--mooncake-replica-num 2 or more"):
            miles_validate_args(self._parse(base))
        miles_validate_args(self._parse([*base, "--mooncake-replica-num", "2"]))

    def test_split_trainer_defers_total_segments_while_enforcing_per_cell_replicas(self) -> None:
        """Sibling trainer deployments share one Mooncake master, so a single split trainer checks its per-cell bound only."""
        split_ray = [
            *_RAY_RPC_ARGS,
            "--deploy-component",
            "trainer",
            *_SHARED_STORE_ARGS,
            *_SPLIT_RUN_UUID_ARGS,
        ]
        with pytest.raises(AssertionError, match="--mooncake-replica-num 2 or more"):
            miles_validate_args(self._parse(split_ray, tp=4))
        miles_validate_args(self._parse([*split_ray, "--mooncake-replica-num", "2"], tp=4))

        split_k8s_one_cell = [
            "--cluster-backend",
            "kubernetes",
            "--deploy-component",
            "trainer",
            *_SHARED_STORE_ARGS,
            *_SPLIT_RUN_UUID_ARGS,
        ]
        with pytest.raises(AssertionError, match="--mooncake-replica-num 2 or more"):
            miles_validate_args(self._parse(split_k8s_one_cell, tp=8))
        miles_validate_args(self._parse([*split_k8s_one_cell, "--mooncake-replica-num", "2"], tp=8))

        split_k8s_two_pod_cell = [
            *split_k8s_one_cell,
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "8",
        ]
        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            miles_validate_args(self._parse([*split_k8s_two_pod_cell, "--mooncake-replica-num", "2"], tp=8, pp=2))
        miles_validate_args(self._parse([*split_k8s_two_pod_cell, "--mooncake-replica-num", "3"], tp=8, pp=2))


def test_rollout_fault_tolerance_rejects_a_dedicated_eval_fleet():
    """The eval fleet pins engine addresses once, so a healed eval cell would be skipped silently."""
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        ["--use-fault-tolerance", "--ft-components", "rollout", "--eval-num-gpus", "8", "--num-rollout", "1"]
        + _P2P_ARGS
        + REQUIRED_ARGS
    )

    with pytest.raises(AssertionError, match="dedicated eval fleet"):
        miles_validate_args(args)


class TestFaultToleranceResolutionOrder:
    def _validate(self, tmp_path: Path, extra: list[str], yaml_body: str) -> argparse.Namespace:
        config_path = tmp_path / "custom.yaml"
        config_path.write_text(yaml_body)
        args = _parse_megatron_args(extra + ["--custom-config-path", str(config_path)] + DYNAMIC_BATCH_ARGS)
        miles_validate_args(args)
        return args

    def test_the_config_file_can_turn_fault_tolerance_off(self, tmp_path):
        """Resolving ft_components before the file override left implicit healing on for a run that asked for none."""
        args = self._validate(tmp_path, ["--use-fault-tolerance"], "use_fault_tolerance: false\n")

        assert (args.ft_components, args.mini_ft_controller_enable, args.api_server_port) == ([], False, 0)

    def test_the_config_file_can_turn_fault_tolerance_on(self, tmp_path):
        """A file-only opt-in must reach the same defaults the flag would have produced."""
        args = self._validate(tmp_path, _P2P_ARGS, "use_fault_tolerance: true\n")

        assert (args.ft_components, args.mini_ft_controller_enable) == (["rollout", "weight_update"], True)

    def test_the_config_file_can_select_the_train_component(self, tmp_path):
        """Picking the component list after the derivations left a train-side run without the state it needs."""
        args = self._validate(tmp_path, ["--use-fault-tolerance"], "ft_components: [train]\n")

        assert args.ft_components == ["train"]
        assert (args.indep_dp, args.enable_witness, args.non_persistent_ckpt_type) == (True, True, "local")
        assert args.world_size == 2

    def test_the_config_file_can_cancel_the_train_component(self, tmp_path):
        """A file that switches fault tolerance off must also undo the per-cell world the train component implies."""
        args = self._validate(
            tmp_path, ["--use-fault-tolerance", "--ft-components", "train"], "use_fault_tolerance: false\n"
        )

        assert (args.ft_components, args.indep_dp, args.enable_witness) == ([], False, False)
        assert args.world_size == 8

    def test_the_config_file_keeps_an_explicit_api_server_port(self, tmp_path):
        """The implicit healing defaults must follow the port the file asks for, not the one the flag implied."""
        args = self._validate(tmp_path, _P2P_ARGS, "use_fault_tolerance: true\napi_server_port: 0\n")

        assert (args.ft_components, args.api_server_port, args.mini_ft_controller_enable) == (
            ["rollout", "weight_update"],
            0,
            False,
        )


class TestCustomConfigAppliedBeforeDerivedArgs:
    def _parse(self, tmp_path: Path, extra: list[str], yaml_body: str) -> argparse.Namespace:
        config_path = tmp_path / "custom.yaml"
        config_path.write_text(yaml_body)
        parser = get_megatron_arg_parser()
        return parser.parse_args(
            extra + ["--custom-config-path", str(config_path), "--num-rollout", "1"] + REQUIRED_ARGS
        )

    def test_score_centering_config_is_validated_at_startup(self, tmp_path: Path) -> None:
        config_path = tmp_path / "custom.yaml"
        config_path.write_text("loss_type: score_centering\nrollout_top_logprobs_num: 0\n")
        with pytest.raises(ValueError, match="--rollout-top-logprobs-num"):
            parse_megatron_test_config("--custom-config-path", str(config_path))

    def test_filtered_score_centering_enables_replay_at_startup(self, tmp_path: Path) -> None:
        args = self._parse(
            tmp_path,
            [
                "--rollout-top-p",
                "0.9",
                "--rollout-top-k",
                "64",
                "--rollout-top-logprobs-num",
                "128",
            ],
            "loss_type: score_centering\n",
        )
        miles_validate_args(args)
        assert args.use_sampling_support_replay is True
        assert args.rollout_sampling_logprobs_mode == "support"

    @pytest.mark.parametrize("filtered", [False, True])
    def test_sampling_logprobs_mode_uses_final_sampling_config(self, tmp_path: Path, filtered: bool) -> None:
        args = self._parse(
            tmp_path,
            ["--rollout-top-k", "32", "--rollout-top-logprobs-num", "64"],
            f"rollout_top_p: {0.9 if filtered else 1.0}\n"
            f"rollout_top_k: {32 if filtered else -1}\n"
            f"rollout_sampling_logprobs_mode: {'selected' if filtered else 'support'}\n",
        )
        miles_validate_args(args)
        assert args.rollout_sampling_logprobs_mode == ("support" if filtered else "selected")

    def test_eval_prompt_data_from_the_config_file_is_expanded_into_datasets(self, tmp_path):
        """Building the dataset list before the file override left the file's paths as an unparsed raw list."""
        args = self._parse(tmp_path, [], "eval_prompt_data: [/data/aime.jsonl]\n")
        miles_validate_args(args)

        assert [(dataset.name, dataset.path) for dataset in args.eval_datasets] == [("aime", "/data/aime.jsonl")]
        assert args.eval_prompt_data == ["aime", "/data/aime.jsonl"]


def test_stream_optimizer_state_to_disk_rejects_fault_tolerant_training():
    """Deriving indep_dp after the disk-stream asserts would have let an unsupported pair through."""
    args = _parse_megatron_args(
        ["--stream-optimizer-state-to-disk", "--use-fault-tolerance", "--ft-components", "train"] + DYNAMIC_BATCH_ARGS
    )
    args.optimizer = "adam"
    args.use_distributed_optimizer = True
    args.multi_lora = False
    args.optimizer_cpu_offload = False
    args.offload_optimizer_states = False
    args.use_precision_aware_optimizer = False
    _set_megatron_parallel_sizes(args)

    with pytest.raises(AssertionError, match="does not support --indep-dp"):
        miles_validate_args(args)


def test_debug_rollout_only_drops_the_disk_offload_target_of_the_trainer_it_skips():
    """A colocated disk-offload recipe reused for a rollout-only run failed on the trainer's offload target."""
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)
    args = parser.parse_args(
        [
            "--debug-rollout-only",
            "--colocate",
            "--offload-train-target",
            "disk",
            "--num-rollout",
            "1",
        ]
        + REQUIRED_ARGS
    )
    _set_megatron_parallel_sizes(args)

    miles_validate_args(args)

    assert args.offload_train is False
    assert args.offload_train_target == "cpu"


@pytest.mark.parametrize(
    ("megatron_args", "match"),
    [
        ({"fp16": True}, "does not support loss scaling"),
        ({"loss_scale": 1024.0}, "does not support loss scaling"),
        ({"log_num_zeros_in_grad": True}, "does not support --log-num-zeros-in-grad"),
        ({"enable_mtp_training": True}, "does not support --enable-mtp-training"),
    ],
)
def test_stream_optimizer_state_to_disk_rejects_reading_grads_outside_the_step(megatron_args, match):
    """The streamed params have fp32 gradients only inside the optimizer step."""
    parser = get_megatron_arg_parser()
    args = parser.parse_args(["--stream-optimizer-state-to-disk", "--num-rollout", "1"] + REQUIRED_ARGS)
    args.optimizer = "adam"
    args.use_distributed_optimizer = True
    args.fp16, args.loss_scale, args.log_num_zeros_in_grad = False, None, False
    vars(args).update(megatron_args)
    _set_megatron_parallel_sizes(args)

    with pytest.raises(AssertionError, match=match):
        miles_validate_args(args)


@pytest.mark.parametrize(
    ("extra", "megatron_args", "match"),
    [
        (["--stream-optimizer-state-page-cache-mb", "1024"], {}, "needs --stream-optimizer-state-to-disk"),
        (
            ["--stream-optimizer-state-to-disk", "--stream-optimizer-state-page-cache-mb", "1024"],
            {"train_backend": "torchtitan"},
            "not supported on other backends",
        ),
        (
            ["--stream-optimizer-state-to-disk", "--stream-optimizer-state-page-cache-mb", "-1"],
            {"optimizer": "adam"},
            "must be >= 0",
        ),
        (
            ["--stream-optimizer-state-to-disk", "--stream-optimizer-state-page-cache-mb", "1024"],
            {
                "optimizer": "dist_muon",
                "chunked_optimizer_state_offload": True,
                "optimizer_state_offload_fraction": 1.0,
            },
            "caps the Adam bucket store",
        ),
    ],
)
def test_stream_optimizer_state_page_cache_mb_reaches_only_the_adam_store(extra, megatron_args, match):
    """The cap is read only by the Adam bucket store, so anything else would make it a silent no-op."""
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)
    args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
    vars(args).update(megatron_args)
    _set_megatron_parallel_sizes(args)

    with pytest.raises(AssertionError, match=match):
        miles_validate_args(args)


class TestScoreUntrainedSamplesValidation:
    def _validate(self, extra):
        args = get_megatron_arg_parser().parse_args(
            ["--score-untrained-samples", "--num-rollout", "1"] + extra + REQUIRED_ARGS
        )
        _set_megatron_parallel_sizes(args)
        miles_validate_args(args)
        return args

    @pytest.mark.parametrize(
        "backend,build_parser", [("fsdp", build_fsdp_parser), ("torchtitan", build_torchtitan_parser)]
    )
    def test_torch_native_can_score_untrained_samples(self, backend, build_parser):
        parser = build_parser(extra_args_provider=get_miles_extra_args_provider())
        args = parser.parse_args(
            ["--train-backend", backend, "--score-untrained-samples", "--num-rollout", "1"]
            + DYNAMIC_BATCH_ARGS
            + REQUIRED_ARGS
        )
        miles_validate_args(args)
        assert args.score_untrained_samples

    @pytest.mark.parametrize(
        "backend,build_parser", [("fsdp", build_fsdp_parser), ("torchtitan", build_torchtitan_parser)]
    )
    def test_torch_native_rejects_partial_steps(self, backend, build_parser):
        parser = build_parser(extra_args_provider=get_miles_extra_args_provider())
        args = parser.parse_args(
            ["--train-backend", backend, "--allow-partial-train-step", "--num-rollout", "1"]
            + DYNAMIC_BATCH_ARGS
            + REQUIRED_ARGS
        )
        with pytest.raises(AssertionError, match="--allow-partial-train-step requires Megatron"):
            miles_validate_args(args)

    @pytest.mark.parametrize(
        "dynamic_shapes, pp, match",
        [(False, 1, "requires dynamic shapes"), (True, 2, "unsupported with pipeline parallelism")],
    )
    def test_torchtitan_rejects_score_only_without_rollout_scheduling(self, monkeypatch, dynamic_shapes, pp, match):
        monkeypatch.setattr(arguments_module.current_platform, "dynamic_shapes", dynamic_shapes)
        parser = build_torchtitan_parser(extra_args_provider=get_miles_extra_args_provider())
        args = parser.parse_args(
            ["--train-backend", "torchtitan", "--score-untrained-samples", "--num-rollout", "1"]
            + ["--pipeline-model-parallel-size", str(pp)]
            + DYNAMIC_BATCH_ARGS
            + REQUIRED_ARGS
        )
        with pytest.raises(AssertionError, match=match):
            miles_validate_args(args)

    def test_one_pipeline_stage_is_accepted(self):
        assert self._validate(DYNAMIC_BATCH_ARGS).score_untrained_samples

    @pytest.mark.parametrize(
        "extra, match",
        [
            ([], "without --use-dynamic-batch-size"),
            (DYNAMIC_BATCH_ARGS + ["--use-rollout-logprobs"], "forward-only pass is skipped"),
            (DYNAMIC_BATCH_ARGS + ["--skip-actor-forward-only"], "incompatible with: .*--score-untrained-samples"),
        ],
    )
    def test_a_run_where_the_flag_does_nothing_is_rejected(self, extra, match):
        with pytest.raises(AssertionError, match=match):
            self._validate(extra)

    def test_pipeline_parallelism_is_rejected(self):
        """Only the last stage holds the log-probs the forward-only micro-batches are scored against."""
        args = get_megatron_arg_parser().parse_args(
            ["--score-untrained-samples", "--num-rollout", "1"] + REQUIRED_ARGS
        )
        _set_megatron_parallel_sizes(args)
        args.pipeline_model_parallel_size = 2

        with pytest.raises(AssertionError, match="unsupported with pipeline parallelism"):
            miles_validate_args(args)


class TestRowsWithoutGradientValidation:
    def test_the_checker_that_ci_test_turns_on_keeps_every_row_under_the_delayed_split(self):
        """The delayed split may not drop rows the checker owns, and --ci-test turns the checker on by default."""
        args = get_megatron_arg_parser().parse_args(
            ["--ci-test", "--delay-split-train-data-by-dp", "--num-rollout", "1"] + DYNAMIC_BATCH_ARGS + REQUIRED_ARGS
        )
        _set_megatron_parallel_sizes(args)

        miles_validate_args(args)

        assert args.enable_sample_ownership_checker
        assert not args.sample_without_loss_has_no_gradient

    @pytest.mark.parametrize("mode", ["raw", "bridge"])
    def test_omitted_router_loss_flags_still_drop_rows_without_loss(self, mode):
        """Bridge mode leaves an omitted router-loss flag None for the provider to fill, and the checks run on those
        args, so they must read None as no router loss, as they read the raw path's Megatron defaults."""
        args = get_megatron_arg_parser().parse_args(
            ["--megatron-to-hf-mode", mode, "--num-rollout", "1"] + DYNAMIC_BATCH_ARGS + REQUIRED_ARGS
        )
        _set_megatron_parallel_sizes(args)
        set_default_megatron_args(args)

        miles_validate_args(args)

        assert args.sample_without_loss_has_no_gradient


class TestMtpTrainingValidation:
    """--mtp-num-layers describes the model; only --enable-mtp-training builds and trains the MTP layers."""

    def _validate(self, extra):
        parser = get_megatron_arg_parser()
        args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
        _set_megatron_parallel_sizes(args)
        miles_validate_args(args)
        return args

    @pytest.mark.parametrize("backend", ["megatron", "fsdp", "torchtitan"])
    def test_a_run_that_does_not_train_mtp_builds_no_mtp_layer(self, backend):
        """Megatron trains every MTP layer it builds, so the model script's layer count alone builds none."""
        assert self._validate(["--train-backend", backend, "--mtp-num-layers", "1"]).mtp_num_layers is None

    def test_an_explicit_zero_becomes_megatrons_no_mtp_value(self):
        """Megatron treats any non-None mtp_num_layers as an MTP model, so 0 must not reach it."""
        assert self._validate(["--mtp-num-layers", "0"]).mtp_num_layers is None

    def test_mtp_training_keeps_the_layers(self):
        assert self._validate(["--enable-mtp-training", "--mtp-num-layers", "1"]).mtp_num_layers == 1

    def test_mtp_training_needs_layers_to_train(self):
        with pytest.raises(AssertionError, match="needs --mtp-num-layers > 0"):
            self._validate(["--enable-mtp-training"])

    @pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
    def test_backends_that_build_no_mtp_layers_reject_mtp_training(self, backend):
        with pytest.raises(AssertionError, match=f"the {backend} backend builds no MTP layers"):
            self._validate(["--train-backend", backend, "--enable-mtp-training", "--mtp-num-layers", "1"])

    @pytest.mark.parametrize(("extra", "expect_warning"), [([], False), (["--no-mtp-detach-heads"], True)])
    def test_mtp_heads_are_detached_unless_the_user_opts_out(self, caplog, extra, expect_warning):
        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            args = self._validate(["--enable-mtp-training", "--mtp-num-layers", "1"] + extra)

        assert args.mtp_detach_heads is not expect_warning
        warned = any("MTP loss gradients flow back" in record.message for record in caplog.records)
        assert warned is expect_warning


class TestCriticSaveDerivation:
    def _validate(self, extra):
        parser = get_megatron_arg_parser()
        args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
        miles_validate_args(args)
        return args

    def test_derives_sibling_dir_from_save(self):
        args = self._validate(["--advantage-estimator", "ppo", "--save", "/ckpts/run1"])
        assert args.critic_save == "/ckpts/run1_critic"

    def test_trailing_slash_is_stripped(self):
        args = self._validate(["--advantage-estimator", "ppo", "--save", "/ckpts/run1/"])
        assert args.critic_save == "/ckpts/run1_critic"

    def test_explicit_critic_save_is_respected(self):
        args = self._validate(
            ["--advantage-estimator", "ppo", "--save", "/ckpts/run1", "--critic-save", "/elsewhere/critic"]
        )
        assert args.critic_save == "/elsewhere/critic"

    def test_stays_none_without_save(self):
        args = self._validate(["--advantage-estimator", "ppo"])
        assert args.critic_save is None


class TestCheckpointLoadFallbackWiring:
    def _validate(self, extra):
        parser = get_megatron_arg_parser()
        args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
        miles_validate_args(args)
        return args

    def test_a_fresh_ppo_run_starts_the_actor_and_its_critic_from_the_reference_weights(self, tmp_path):
        """Each role resolves missing checkpoints at runtime without rewriting launch configuration."""
        ref_load = tmp_path / "ref"
        ref_load.mkdir()

        args = parse_megatron_test_config(
            "--advantage-estimator", "ppo", "--load", str(tmp_path / "absent"), "--ref-load", str(ref_load)
        )

        assert args.load == str(tmp_path / "absent")
        assert args.critic_load is None
        assert [compute_trainer_ckpt_load_config(args, trainer).load for trainer in args.raw_megatron.trainers] == [
            str(ref_load),
            str(ref_load),
        ]

    def test_an_existing_checkpoint_is_left_alone(self, tmp_path):
        """A real resume must keep --load, which is also what the critic inherits."""
        load = tmp_path / "save"
        load.mkdir()
        (load / "latest_checkpointed_iteration.txt").write_text("10")

        args = parse_megatron_test_config(
            "--advantage-estimator", "ppo", "--load", str(load), "--ref-load", str(tmp_path)
        )

        assert args.load == str(load)
        assert args.critic_load is None
        assert [compute_trainer_ckpt_load_config(args, trainer).load for trainer in args.raw_megatron.trainers] == [
            str(load),
            str(load),
        ]


class TestSessionServerV2Validation:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    @pytest.mark.parametrize(
        ("extra", "flag"),
        [
            (["--group-rm"], "--group-rm"),
            (
                ["--true-on-policy-mode", "--recompute-logprobs-via-prefill"],
                "--recompute-logprobs-via-prefill",
            ),
        ],
    )
    def test_rejects_unsupported_list_consumers(self, extra, flag):
        args = self._parse(["--use-session-server", "v2", *extra])

        with pytest.raises(ValueError) as exc_info:
            miles_validate_args(args)

        assert str(exc_info.value) == (f"--use-session-server v2 does not support {flag}; v2 returns list[Sample]")


class TestSessionServerScalingArguments:
    def _parse(self, extra):
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_defaults_to_32_instances_and_an_auto_port(self):
        args = self._parse([])

        assert args.session_server_port is None
        assert args.session_server_workers == 32

    def test_parses_starting_port_and_instance_count(self):
        args = self._parse(["--session-server-port", "30000", "--session-server-workers", "4"])

        assert args.session_server_port == 30000
        assert args.session_server_workers == 4

    def test_rejects_the_removed_end_port_form(self):
        with pytest.raises(SystemExit):
            self._parse(["--session-server-port", "30000", "30004"])


class TestSessionMessageMatcherArgument:
    def _parse(self, extra):
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_defaults_to_strict(self):
        assert self._parse([]).session_message_matcher == "strict"

    @pytest.mark.parametrize(
        "selector",
        [
            "strict",
            "loose_tool_call",
            "role_content_only",
            "not_installed.matchers.same_message",
        ],
    )
    def test_preserves_selector_without_importing(self, selector):
        args = self._parse(["--session-message-matcher", selector])

        assert args.session_message_matcher == selector


class TestSessionServerPauseGenerationMode:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    @pytest.mark.parametrize("colocate", [False, True])
    def test_session_server_accepts_abort(self, colocate):
        extra = ["--use-session-server", "--pause-generation-mode", "abort"]
        if colocate:
            extra.append("--colocate")
        args = self._parse(extra)

        miles_validate_args(args)

    def test_abort_without_session_server_passes(self):
        miles_validate_args(self._parse(["--pause-generation-mode", "abort"]))

    @pytest.mark.parametrize("mode", ["retract", "in_place"])
    def test_session_server_accepts_non_abort_modes(self, mode):
        miles_validate_args(self._parse(["--use-session-server", "--pause-generation-mode", mode]))

    @pytest.mark.parametrize(
        "session_server_args",
        [["--use-session-server"], ["--use-session-server", "v1"], ["--use-session-server", "v2"]],
    )
    def test_session_server_rejects_partial_rollout(self, session_server_args):
        args = self._parse([*session_server_args, "--partial-rollout"])

        with pytest.raises(AssertionError, match="does not support --partial-rollout"):
            miles_validate_args(args)

    @pytest.mark.parametrize("version", ["v1", "v2"])
    @pytest.mark.parametrize("mode", ["abort", "in_place", "retract"])
    def test_r3_warns_only_retract_about_retracted_turns(self, caplog, version, mode):
        args = self._parse(
            ["--use-session-server", version, "--use-rollout-routing-replay", "--pause-generation-mode", mode]
        )

        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            miles_validate_args(args)

        warned = any("a turn retracted while decoding" in record.message for record in caplog.records)
        assert warned is (mode == "retract")
        assert not any("R3 payloads can become very large" in record.message for record in caplog.records)

    def test_r3_retract_warning_is_silent_with_forcing(self, caplog):
        args = self._parse(
            [
                "--use-session-server",
                "--use-rollout-routing-replay",
                "--use-rollout-routing-replay-forcing",
                "--pause-generation-mode",
                "retract",
            ]
        )

        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert not any("a turn retracted while decoding" in record.message for record in caplog.records)


class TestRoutingReplayForcingValidation:
    _R3_V1 = ["--use-rollout-routing-replay", "--use-session-server"]

    def _validate(self, extra):
        argv = ["--use-rollout-routing-replay-forcing", *extra, "--num-rollout", "1", *REQUIRED_ARGS]
        miles_validate_args(get_megatron_arg_parser().parse_args(argv))

    @pytest.mark.parametrize("session_version", [[], ["v1"], ["v2"]])
    @pytest.mark.parametrize("policy", [[], ["--sglang-router-policy", "consistent_hashing"]])
    def test_a_session_layout_that_pins_sessions_passes(self, session_version, policy):
        self._validate([*self._R3_V1, *session_version, *policy])

    @pytest.mark.parametrize(
        ("extra", "reason"),
        [
            (["--use-session-server"], "and --use-session-server"),
            (["--use-rollout-routing-replay"], "and --use-session-server"),
            ([*_R3_V1, "--router", "miles"], "pins a session to one engine"),
            ([*_R3_V1, "--sglang-router-policy", "round_robin"], "pins a session to one engine"),
        ],
    )
    def test_a_layout_forcing_cannot_serve_is_refused(self, extra, reason):
        with pytest.raises(ValueError, match=reason):
            self._validate(extra)


class TestSnapshotEvalValidation:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def _snapshot_eval_args(self, tmp_path, *extra):
        prompts = tmp_path / "eval.jsonl"
        prompts.write_text("{}\n")
        return self._parse(
            [
                "--eval-num-gpus",
                "1",
                "--eval-interval",
                "5",
                "--eval-hf-dir",
                str(tmp_path / "snapshots"),
                "--eval-prompt-data",
                "dummy",
                str(prompts),
                *extra,
            ]
        )

    def test_snapshot_eval_rejects_load_debug_rollout_data(self, tmp_path):
        """The replay path loads no rollout functions, so there is nothing to run the eval with."""
        args = self._snapshot_eval_args(tmp_path, "--load-debug-rollout-data", "/tmp/rollout_{rollout_id}.pt")
        with pytest.raises(AssertionError, match="load-debug-rollout-data"):
            miles_validate_args(args)

    def test_train_only_snapshot_eval_needs_its_own_eval_function(self, tmp_path):
        args = self._snapshot_eval_args(tmp_path, "--debug-train-only")
        with pytest.raises(AssertionError, match="eval-function-path"):
            miles_validate_args(args)

    def test_train_only_leaves_no_rollout_gpus_even_under_colocate(self):
        """The colocate normalization puts the actor's GPU count on rollout_num_gpus, which
        would claim rollout engines for a job that starts none."""
        args = self._parse(["--debug-train-only", "--colocate"])

        miles_validate_args(args)

        assert args.rollout_num_gpus == 0
        assert args.starts_inference_engines is False


class TestPartitionRadixCacheByRolloutCallResolution:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_it_is_unset_before_validation(self):
        """The flag is tri-state, so parsing alone must not decide it."""
        assert self._parse([]).namespaced_radix_cache is None

    def test_fully_async_with_in_place_pausing_turns_it_on(self, caplog):
        """in_place never flushes the cache, so the fully async producer gets the partition by default."""
        args = self._parse(["--fully-async", "--pause-generation-mode", "in_place"])

        with caplog.at_level(logging.INFO, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert args.namespaced_radix_cache is True
        assert any("--namespaced-radix-cache" in record.message for record in caplog.records)

    @pytest.mark.parametrize(
        argnames="extra",
        argvalues=[
            [],
            ["--pause-generation-mode", "in_place"],
            ["--fully-async"],
            ["--fully-async", "--pause-generation-mode", "retract"],
        ],
    )
    def test_every_other_configuration_leaves_it_off(self, caplog, extra):
        """Existing runs keep one shared radix cache, so nothing changes for them."""
        args = self._parse(extra)

        with caplog.at_level(logging.INFO, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert args.namespaced_radix_cache is False
        assert not any("--namespaced-radix-cache" in record.message for record in caplog.records)

    def test_an_explicit_yes_is_respected_outside_the_default_configuration(self):
        """A run that asks for the partition gets it even without fully async in_place pausing."""
        args = self._parse(["--namespaced-radix-cache"])

        miles_validate_args(args)

        assert args.namespaced_radix_cache is True

    def test_an_explicit_no_is_respected_inside_the_default_configuration(self):
        """The default is only a default: fully async in_place can still opt out."""
        args = self._parse(["--fully-async", "--pause-generation-mode", "in_place", "--no-namespaced-radix-cache"])

        miles_validate_args(args)

        assert args.namespaced_radix_cache is False

    @pytest.mark.parametrize("namespaced", [False, True])
    def test_legacy_rollout_rejects_only_enabled_namespaced_caches(
        self, monkeypatch: pytest.MonkeyPatch, namespaced: bool
    ) -> None:
        """Legacy rollout cannot silently accept cache isolation that its entrypoints do not implement."""
        monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
        args = self._parse(
            [
                "--pause-generation-mode",
                "in_place",
                "--namespaced-radix-cache" if namespaced else "--no-namespaced-radix-cache",
            ]
        )

        if namespaced:
            with pytest.raises(AssertionError, match="--namespaced-radix-cache requires the class-based rollout API"):
                miles_validate_args(args)
        else:
            miles_validate_args(args)
            assert args.namespaced_radix_cache is False
            assert args.rollout_function_path == "miles.rollout.sglang_rollout.generate_rollout"


class TestAllowTruncatedContinuationResolution:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_it_is_unset_before_validation(self):
        """The flag is tri-state, so parsing alone must not decide it."""
        assert self._parse(["--use-session-server"]).allow_truncated_continuation is None

    @pytest.mark.parametrize(
        ("tito_model", "expected"),
        [
            ("qwen3", True),
            ("deepseekv4", True),
            ("default", False),
            ("inkling", True),
            ("muse_spark", True),
            ("gemma4", True),
        ],
    )
    def test_an_omitted_flag_takes_the_family_default(self, caplog, tito_model, expected):
        """A family continues truncated turns by default exactly when it declares a closer."""
        args = self._parse(["--use-session-server", "--tito-model", tito_model])

        with caplog.at_level(logging.INFO, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert args.allow_truncated_continuation is expected
        verdict = "allowed" if expected else "rejected"
        assert any(
            record.getMessage()
            == f"Session server truncated-turn continuation {verdict} (--tito-model={tito_model} default)"
            for record in caplog.records
        )

    def test_an_explicit_no_wins_over_the_family_default(self):
        args = self._parse(["--use-session-server", "--tito-model", "qwen3", "--no-allow-truncated-continuation"])

        miles_validate_args(args)

        assert args.allow_truncated_continuation is False

    def test_a_family_without_a_closer_cannot_allow_it(self):
        args = self._parse(["--use-session-server", "--tito-model", "default", "--allow-truncated-continuation"])
        with pytest.raises(
            ValueError, match="--allow-truncated-continuation is not supported with --tito-model=default"
        ):
            miles_validate_args(args)

    @pytest.mark.parametrize("flag", ["--allow-truncated-continuation", "--no-allow-truncated-continuation"])
    def test_an_explicit_flag_requires_the_session_server(self, flag):
        """Without a session server nothing reads the flag, so setting it is refused instead of ignored."""
        args = self._parse([flag])
        with pytest.raises(ValueError, match="--allow-truncated-continuation requires --use-session-server"):
            miles_validate_args(args)

    def test_no_session_server_resolves_to_off(self):
        args = self._parse([])

        miles_validate_args(args)

        assert args.allow_truncated_continuation is False


class TestSessionFitMaxSeqLenValidation:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_it_is_accepted_with_session_server_v2_and_a_limit(self):
        args = self._parse(["--use-session-server", "v2", "--max-seq-len", "4096", "--session-fit-max-seq-len"])

        miles_validate_args(args)

        assert args.session_fit_max_seq_len is True

    @pytest.mark.parametrize(
        "extra",
        [
            ["--max-seq-len", "4096"],
            ["--use-session-server", "--max-seq-len", "4096"],
            ["--use-session-server", "v2"],
        ],
    )
    def test_it_requires_session_server_v2_and_a_limit(self, extra):
        args = self._parse([*extra, "--session-fit-max-seq-len"])
        with pytest.raises(ValueError, match="requires --use-session-server v2 and --max-seq-len"):
            miles_validate_args(args)


class TestAllowStopTokenReplaceResolution:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_it_is_unset_before_validation(self):
        """The flag is tri-state, so parsing alone must not decide it."""
        assert self._parse(["--use-session-server"]).allow_stop_token_replace is None

    @pytest.mark.parametrize(
        ("tito_model", "expected"),
        [("glm47", True), ("glm53", True), ("qwen3", False), ("default", False)],
    )
    def test_an_omitted_flag_takes_the_family_default(self, caplog, tito_model, expected):
        """Only GLM strips a sampled stop token, so only its families allow the replacement by default."""
        args = self._parse(["--use-session-server", "--tito-model", tito_model])

        with caplog.at_level(logging.INFO, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert args.allow_stop_token_replace is expected
        verdict = "allowed" if expected else "rejected"
        assert any(
            record.getMessage()
            == f"Session server stop-token replacement {verdict} (--tito-model={tito_model} default)"
            for record in caplog.records
        )

    @pytest.mark.parametrize(
        ("extra", "expected"),
        [
            (["--tito-model", "glm47", "--no-allow-stop-token-replace"], False),
            (["--tito-model", "qwen3", "--allow-stop-token-replace"], True),
        ],
    )
    def test_an_explicit_flag_wins_over_the_family_default(self, extra, expected):
        args = self._parse(["--use-session-server", *extra])

        miles_validate_args(args)

        assert args.allow_stop_token_replace is expected

    @pytest.mark.parametrize("flag", ["--allow-stop-token-replace", "--no-allow-stop-token-replace"])
    def test_an_explicit_flag_requires_the_session_server(self, flag):
        """Without a session server nothing reads the flag, so setting it is refused instead of ignored."""
        args = self._parse([flag])
        with pytest.raises(ValueError, match="--allow-stop-token-replace requires --use-session-server"):
            miles_validate_args(args)

    def test_no_session_server_resolves_to_off(self):
        args = self._parse([])

        miles_validate_args(args)

        assert args.allow_stop_token_replace is False

    @pytest.mark.parametrize("allowed", [False, True])
    @pytest.mark.parametrize("streaming", [False, True])
    def test_an_allowed_replacement_rejects_a_streaming_session(self, allowed, streaming):
        """A streaming session extends the engine's tokens append-only, which a replaced stop token breaks."""
        args = argparse.Namespace(allow_stop_token_replace=allowed, tito_model="glm47")
        sglang = make_sglang_config(enable_streaming_session=streaming)

        if allowed and streaming:
            with pytest.raises(ValueError, match="cannot be combined with --sglang-enable-streaming-session"):
                _check_stop_token_replace_streaming_session(args, sglang=sglang)
        else:
            _check_stop_token_replace_streaming_session(args, sglang=sglang)

    def test_a_server_group_override_enables_the_streaming_session_too(self):
        """A --sglang-config group override reaches the engine just like the CLI flag."""
        group = ServerGroupConfig(
            worker_type=WorkerType.REGULAR,
            num_gpus_per_engine=1,
            pp_size=1,
            overrides={"enable_streaming_session": True},
            needs_offload=False,
        )
        model = ModelConfig(name="default", model_path=None, server_groups=[group], update_weights=True)
        sglang = SglangConfig(models=[model], base_args={"enable_streaming_session": False})
        args = argparse.Namespace(allow_stop_token_replace=True, tito_model="glm47")

        with pytest.raises(ValueError, match="cannot be combined with --sglang-enable-streaming-session"):
            _check_stop_token_replace_streaming_session(args, sglang=sglang)


def test_the_full_parse_rejects_glm_with_a_streaming_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """The streaming-session check runs on the real parse path, after the SGLang config is resolved."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    argv = [
        "test",
        "--train-backend",
        "fsdp",
        "--rollout-batch-size",
        "2",
        "--num-rollout",
        "1",
        "--actor-num-gpus-per-node",
        "1",
        "--micro-batch-size",
        "1",
        "--rollout-max-response-len",
        "1024",
        "--use-session-server",
        "--tito-model",
        "glm47",
        "--sglang-enable-streaming-session",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="cannot be combined with --sglang-enable-streaming-session"):
        parse_args_and_get_parser()


class TestTitoFixedTemplateConfiguration:
    def _parse(self, extra):
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    def test_removed_role_flag_is_rejected(self):
        with pytest.raises(SystemExit):
            self._parse(["--tito-allowed-append-roles", "tool"])

    @pytest.mark.parametrize(
        ("extra", "expect_warning"),
        [
            (["--use-session-server"], True),
            ([], False),
            (["--use-session-server", "--tito-model", "qwen3"], False),
        ],
    )
    def test_warns_only_for_default_model_session(self, caplog, extra, expect_warning):
        args = self._parse(extra)

        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            miles_validate_args(args)

        target_records = [
            record
            for record in caplog.records
            if record.getMessage().startswith("--tito-model=default uses a best-effort four-role append surface.")
        ]
        assert len(target_records) == int(expect_warning)

    def test_named_family_requires_session_server(self):
        args = self._parse(["--tito-model", "qwen3"])
        with pytest.raises(ValueError, match="--tito-model=qwen3 requires --use-session-server"):
            miles_validate_args(args)

    def test_named_family_resolves_registered_template_and_kwargs(self):
        args = self._parse(["--use-session-server", "--tito-model", "qwen3"])
        miles_validate_args(args)
        assert args.chat_template_path.endswith("/qwen3_fixed.jinja")
        assert args.apply_chat_template_kwargs == {"clear_thinking": False}

    def test_muse_spark_resolves_family(self):
        args = self._parse(["--use-session-server", "--tito-model", "muse_spark"])
        miles_validate_args(args)
        assert args.chat_template_path.endswith("/muse_spark_fixed.jinja")
        assert args.sglang_chat_template == args.chat_template_path
        assert args.apply_chat_template_kwargs == {}

    def test_gemma4_resolves_family(self):
        args = self._parse(["--use-session-server", "--tito-model", "gemma4"])
        miles_validate_args(args)
        assert args.chat_template_path.endswith("/gemma4_fixed.jinja")
        assert args.sglang_chat_template == args.chat_template_path
        assert args.apply_chat_template_kwargs == {"preserve_thinking": True, "enable_thinking": True}
        assert args.sglang_reasoning_parser == "gemma4"
        assert args.sglang_tool_call_parser == "gemma4"

    @pytest.mark.parametrize(
        ("family", "template"),
        [("qwen35", "qwen3.5_fixed.jinja"), ("qwen36", "qwen3.6_fixed.jinja")],
    )
    def test_qwen35_and_qwen36_resolve_family_template(self, family, template):
        args = self._parse(["--use-session-server", "--tito-model", family])
        miles_validate_args(args)
        assert args.chat_template_path.endswith(f"/{template}")
        assert args.apply_chat_template_kwargs == {"preserve_thinking": True}

    @pytest.mark.parametrize("family", ["qwen38small", "qwen4exp"])
    @pytest.mark.parametrize("effort", [None, "low", "medium", "xhigh"])
    def test_qwen38_families_resolve_default_template(self, family, effort):
        extra = ["--use-session-server", "--tito-model", family]
        if effort is not None:
            extra += ["--apply-chat-template-kwargs", json.dumps({"reasoning_effort": effort})]
        args = self._parse(extra)
        miles_validate_args(args)
        assert args.chat_template_path.endswith("/qwen3.8_small_and_flash_next_fixed.jinja")
        expected = {"preserve_thinking": True}
        if effort is not None:
            expected["reasoning_effort"] = effort
        assert args.apply_chat_template_kwargs == expected

    @pytest.mark.parametrize(
        ("family", "model_type", "resolved", "template", "parsers"),
        [
            ("qwen4", "qwen4_moe", "qwen4", None, ("qwen4", "qwen4")),
            ("qwen4exp", "qwen4_moe", "qwen4", None, ("qwen4", "qwen4")),
            (
                "qwen4exp",
                "qwen4_exp",
                "qwen4exp",
                "qwen3.8_small_and_flash_next_fixed.jinja",
                ("qwen3", "qwen3_coder"),
            ),
        ],
    )
    def test_qwen4_checkpoint_moves_every_family_setting(self, family, model_type, resolved, template, parsers):
        args = self._parse(["--use-session-server", "--tito-model", family, "--hf-checkpoint", "/ckpt"])
        with patch("miles.utils.arguments.load_hf_config", return_value=SimpleNamespace(model_type=model_type)):
            miles_validate_args(args)
        assert args.tito_model == resolved
        assert (args.chat_template_path and os.path.basename(args.chat_template_path)) == template
        assert args.sglang_chat_template == args.chat_template_path
        assert (args.sglang_reasoning_parser, args.sglang_tool_call_parser) == parsers

    def test_glm53_uses_native_template(self):
        args = self._parse(["--use-session-server", "--tito-model", "glm53"])
        miles_validate_args(args)
        assert args.chat_template_path is None
        assert args.apply_chat_template_kwargs == {
            "clear_thinking": False,
            "enable_thinking": True,
        }

    def test_glm53_fixed_thinking_overrides_launch_value(self):
        args = self._parse(
            [
                "--use-session-server",
                "--tito-model",
                "glm53",
                "--apply-chat-template-kwargs",
                '{"enable_thinking": false}',
            ]
        )
        miles_validate_args(args)
        assert args.apply_chat_template_kwargs == {"clear_thinking": False, "enable_thinking": True}

    def test_kimi_k3_uses_native_encoder_and_keeps_launch_kwargs(self):
        args = self._parse(
            [
                "--use-session-server",
                "--tito-model",
                "kimi_k3",
                "--apply-chat-template-kwargs",
                '{"thinking_effort": "max"}',
            ]
        )
        miles_validate_args(args)
        assert args.chat_template_path is None
        assert args.apply_chat_template_kwargs == {"thinking_effort": "max"}

    @pytest.mark.parametrize(
        ("family", "parsers"),
        [
            ("qwen3", ("qwen3", "qwen")),
            ("qwen38small", ("qwen3", "qwen3_coder")),
            ("glm47", ("glm45", "glm47")),
            ("deepseekv41", ("deepseek-v41", "deepseekv41")),
        ],
    )
    def test_named_family_passes_its_parsers_to_the_engines(self, family, parsers):
        args = self._parse(["--use-session-server", "--tito-model", family])
        miles_validate_args(args)

        assert (args.sglang_reasoning_parser, args.sglang_tool_call_parser) == parsers
        base_args = SglangConfig.parse_args(args)[0].base_args
        assert (base_args["reasoning_parser"], base_args["tool_call_parser"]) == parsers

    @pytest.mark.parametrize(
        "flag, value",
        [("--sglang-reasoning-parser", "glm45"), ("--sglang-tool-call-parser", "glm47")],
    )
    def test_named_family_rejects_another_familys_parser(self, flag, value):
        args = self._parse(["--use-session-server", "--tito-model", "qwen38small", flag, value])
        with pytest.raises(ValueError, match=f"{flag}='{value}' disagrees with the parser"):
            miles_validate_args(args)

    @pytest.mark.parametrize("family", ["default", "kimi25", "inkling"])
    def test_family_without_parsers_keeps_the_launch_values(self, family):
        args = self._parse(["--use-session-server", "--tito-model", family, "--sglang-tool-call-parser", "qwen"])
        miles_validate_args(args)
        assert (args.sglang_reasoning_parser, args.sglang_tool_call_parser) == (None, "qwen")

    def test_named_family_rejects_custom_template(self):
        args = self._parse(
            [
                "--use-session-server",
                "--tito-model",
                "qwen3",
                "--chat-template-path",
                "/tmp/custom.jinja",
            ]
        )
        with pytest.raises(ValueError, match="cannot override the template registered"):
            miles_validate_args(args)

    def test_named_family_fixed_kwargs_override_launch_values(self):
        args = self._parse(
            [
                "--use-session-server",
                "--tito-model",
                "qwen3",
                "--apply-chat-template-kwargs",
                '{"clear_thinking": true}',
            ]
        )
        miles_validate_args(args)
        assert args.apply_chat_template_kwargs == {"clear_thinking": False}

    def test_named_family_accepts_same_registered_and_additional_kwargs(self):
        args = self._parse(
            [
                "--use-session-server",
                "--tito-model",
                "qwen3",
                "--apply-chat-template-kwargs",
                '{"clear_thinking": false, "enable_thinking": true}',
            ]
        )
        miles_validate_args(args)
        assert args.apply_chat_template_kwargs == {
            "clear_thinking": False,
            "enable_thinking": True,
        }


def test_bridge_mode_accepts_critic(tmp_path):
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        [
            "--advantage-estimator",
            "ppo",
            "--megatron-to-hf-mode",
            "bridge",
            "--hf-checkpoint",
            str(tmp_path),
            "--num-rollout",
            "1",
        ]
        + REQUIRED_ARGS
    )

    miles_validate_args(args)
    assert args.use_critic is True


def test_p2p_accepts_megatron_bridge(tmp_path):
    """Bridge gathers PP and p2p assigns senders over the gathered placement, so each rollout engine rank is written once."""
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        [
            "--update-weight-transfer-mode",
            "p2p",
            "--megatron-to-hf-mode",
            "bridge",
            "--hf-checkpoint",
            str(tmp_path),
            "--num-rollout",
            "1",
        ]
        + REQUIRED_ARGS
    )

    miles_validate_args(args)


def test_critic_is_accepted_on_the_only_trainer(tmp_path):
    """Shared actor/critic PPO used to be rejected on the cell based trainer, which is now the only one."""
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        ["--advantage-estimator", "ppo", "--hf-checkpoint", str(tmp_path), "--num-rollout", "1"] + REQUIRED_ARGS
    )

    miles_validate_args(args)

    assert args.use_critic is True


def test_critic_rejects_reward_level_kl(tmp_path):
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        [
            "--advantage-estimator",
            "ppo",
            "--kl-coef",
            "0.05",
            "--ref-load",
            str(tmp_path),
            "--hf-checkpoint",
            str(tmp_path),
            "--num-rollout",
            "1",
        ]
        + REQUIRED_ARGS
    )

    with pytest.raises(AssertionError, match="does not support reward-level KL"):
        miles_validate_args(args)


class TestDataSourceSelection:
    @pytest.mark.parametrize(
        ("extra", "expected"),
        [
            ([], "miles.rollout.data_source.RolloutDataSource"),
            (["--fully-async"], "miles.rollout.data_source.RolloutDataSource"),
            (["--partial-rollout"], "miles.rollout.data_source.LegacyRolloutDataSourceWithBuffer"),
            (["--partial-rollout", "--data-source-path", "custom.Source"], "custom.Source"),
        ],
    )
    def test_validation_selects_the_source_for_the_rollout_mode(self, extra: list[str], expected: str) -> None:
        """Only partial rollout needs the built-in source to retain aborted groups."""
        parser = get_megatron_arg_parser()
        args = parser.parse_args([*REQUIRED_ARGS, "--num-rollout", "1", *extra])

        miles_validate_args(args)

        assert args.data_source_path == expected

    def test_partial_rollout_logs_the_default_buffered_source(self, caplog) -> None:
        """Operators can see when partial rollout changes the default data source."""
        parser = get_megatron_arg_parser()
        args = parser.parse_args([*REQUIRED_ARGS, "--num-rollout", "1", "--partial-rollout"])

        with caplog.at_level(logging.INFO, logger="miles.utils.arguments"):
            miles_validate_args(args)

        assert "legacy buffered data source" in caplog.text


class TestMultiLoRAValidation:
    @pytest.fixture(autouse=True)
    def _bridge_selector(self, monkeypatch):
        self.fused_checks = []
        monkeypatch.setattr(
            "miles.backends.megatron_utils.lora.target_modules.check_fused_lora_selection",
            lambda checkpoint, targets, *, canonical: self.fused_checks.append((list(targets), canonical)),
        )
        monkeypatch.setattr(
            "miles.utils.lora.arguments.HfWeightMapping.from_config",
            lambda config: SimpleNamespace(parameter_names=frozenset()),
        )
        monkeypatch.setattr(
            "miles.utils.lora.arguments.load_hf_config",
            lambda path: SimpleNamespace(model_type="qwen3", to_dict=lambda: {"model_type": "qwen3"}),
        )
        monkeypatch.setattr(
            "miles.backends.megatron_utils.lora.target_modules.normalize_lora_targets_to_hf",
            lambda checkpoint, targets, **kwargs: list(targets),
        )

    def _parse(self, extra):
        return _megatron_and_miles_parser().parse_args(
            [
                "--multi-lora-n-adapters",
                "2",
                "--lora-rank",
                "8",
                "--megatron-to-hf-mode",
                "bridge",
                "--target-modules",
                "linear_qkv",
                "--num-rollout",
                "1",
            ]
            + extra
            + REQUIRED_ARGS
        )

    def test_hf_selection_does_not_resolve_through_bridge(self, monkeypatch):
        monkeypatch.setattr(
            "miles.utils.lora.arguments.HfWeightMapping.from_config",
            lambda config: SimpleNamespace(parameter_names=frozenset({"model.layers.0.self_attn.q_proj.weight"})),
        )

        def unexpected_bridge(*args, **kwargs):
            pytest.fail("HF selection must not initialize Bridge")

        monkeypatch.setattr(
            "miles.backends.megatron_utils.lora.target_modules.normalize_lora_targets_to_hf",
            unexpected_bridge,
        )
        args = self._parse(["--target-modules", "q_proj"])
        miles_validate_args(args)
        assert args.hf_lora_targets == ["q_proj"]
        assert args.target_modules == "q_proj"

    @pytest.mark.parametrize("exclusion", ["model.layers.*.self_attn.o_proj", "model.layers.0.self_attn.o_proj"])
    @pytest.mark.parametrize("targets", ["o_proj,down_proj", "attn,mlp", "all-linear"])
    def test_scoped_exclusion_resolves_without_bridge(self, monkeypatch, exclusion, targets):
        hf_mapping = HfWeightMapping(
            frozenset(
                f"model.layers.{layer}.{module}.weight"
                for layer in range(2)
                for module in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                )
            )
        )
        monkeypatch.setattr("miles.utils.lora.arguments.HfWeightMapping.from_config", lambda config: hf_mapping)

        def unexpected_bridge(*args, **kwargs):
            pytest.fail("HF exclusions must not initialize Bridge")

        monkeypatch.setattr(
            "miles.backends.megatron_utils.lora.target_modules.normalize_lora_targets_to_hf",
            unexpected_bridge,
        )
        args = self._parse(["--target-modules", targets, "--exclude-modules", exclusion])
        if targets == "o_proj,down_proj":
            with pytest.raises(AssertionError, match="overlap --exclude-modules"):
                miles_validate_args(args)
            return
        miles_validate_args(args)

        expected = {
            name.removesuffix(".weight")
            for name in hf_mapping.parameter_names
            if not fnmatchcase(name.removesuffix(".weight"), exclusion)
        }
        assert args.target_modules == targets
        assert args.exclude_modules == exclusion
        assert set(args.hf_lora_targets) == expected
        assert args.lora_adapter_targets == args.hf_lora_targets

    @pytest.mark.parametrize(
        "lora_type,served",
        [
            ("canonical_lora", ["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z", "out_proj"]),
            ("lora", ["in_proj_qkv", "in_proj_z", "out_proj"]),
        ],
    )
    def test_bridge_canonical_serves_gdn_in_proj_components(self, monkeypatch, lora_type, served):
        """Bridge's canonical adapters export Qwen3.5's GDN in_proj by component, as SGLang must load them."""
        prefix = "model.language_model.layers.0.linear_attn."
        monkeypatch.setattr(
            "miles.utils.lora.arguments.HfWeightMapping.from_config",
            lambda config: HfWeightMapping(
                frozenset(
                    f"{prefix}{leaf}.weight"
                    for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
                )
            ),
        )
        args = self._parse(["--target-modules", "in_proj_qkv,in_proj_z,out_proj", "--lora-type", lora_type])
        miles_validate_args(args)
        assert args.lora_adapter_targets == served

    @pytest.mark.parametrize(
        "lora_type,gdn_leaves",
        [
            ("lora", ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_b", "in_proj_a")),
            ("canonical_lora", ("in_proj_qkv", "in_proj_z", "out_proj")),
        ],
    )
    def test_bridge_attn_group_takes_the_fused_gdn_in_proj_whole_under_lora(self, monkeypatch, lora_type, gdn_leaves):
        """lora shares one lora_A across Qwen3.5's fused GDN in_proj, so attn adapts it whole; canonical_lora
        keeps official Tinker's q / k / v / z."""
        config = {
            "model_type": "qwen3_5_text",
            "layer_types": ["linear_attention"],
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 4,
        }
        monkeypatch.setattr(
            "miles.utils.lora.arguments.load_hf_config",
            lambda path: SimpleNamespace(model_type=config["model_type"], to_dict=lambda: config),
        )
        miles_validate_args(self._parse(["--target-modules", "attn", "--lora-type", lora_type]))
        targets = [f"model.layers.*.linear_attn.{leaf}" for leaf in gdn_leaves]
        assert self.fused_checks == [(targets, lora_type == "canonical_lora")]

    @pytest.mark.parametrize("lora_type", ["lora", "canonical_lora"])
    def test_bridge_checks_fused_modules_at_argument_time(self, lora_type):
        miles_validate_args(self._parse(["--target-modules", "q_proj", "--lora-type", lora_type]))
        assert self.fused_checks == [(["q_proj"], lora_type == "canonical_lora")]

    def test_bridge_canonical_serves_wildcard_gdn_targets_by_component(self, monkeypatch):
        """A target whose block is a wildcard still reaches the GDN modules Bridge splits into components."""
        prefix = "model.language_model.layers.0.linear_attn."
        monkeypatch.setattr(
            "miles.utils.lora.arguments.HfWeightMapping.from_config",
            lambda config: HfWeightMapping(
                frozenset(f"{prefix}{leaf}.weight" for leaf in ("in_proj_qkv", "in_proj_z"))
            ),
        )
        args = self._parse(["--target-modules", "*.in_proj_qkv,*.in_proj_z", "--lora-type", "canonical_lora"])
        miles_validate_args(args)
        assert args.lora_adapter_targets == [f"*.in_proj_{component}" for component in ("q", "k", "v", "z")]

    def test_bridge_canonical_refuses_a_partial_gdn_group(self, monkeypatch):
        monkeypatch.setattr(
            "miles.utils.lora.arguments.HfWeightMapping.from_config",
            lambda config: HfWeightMapping(frozenset({"model.language_model.layers.0.linear_attn.in_proj_b.weight"})),
        )
        args = self._parse(["--target-modules", "in_proj_b", "--lora-type", "canonical_lora"])
        with pytest.raises(AssertionError, match=r"\['in_proj_a', 'in_proj_b'\] selected together"):
            miles_validate_args(args)

    def test_rejects_multiple_tokenizer_workers(self):
        # Each sglang tokenizer worker holds its own LoRA registry, so per-step
        # upserts fail non-deterministically; fail at launch, not first push.
        args = self._parse(["--sglang-tokenizer-worker-num", "2"])

        with pytest.raises(AssertionError, match="sglang-tokenizer-worker-num 1"):
            miles_validate_args(args)

    def test_accepts_default_single_tokenizer_worker(self):
        args = self._parse([])

        miles_validate_args(args)

        assert args.multi_lora is True

    @pytest.mark.parametrize(
        "attention_dp",
        [["--sglang-attn-dp-size", "2"], ["--sglang-attention-data-parallel-size", "2"]],
        ids=["attn-dp-size", "attention-data-parallel-size"],
    )
    def test_rejects_sglang_attention_dp(self, attention_dp):
        """Attention DP serves only pinned adapters, which multi-LoRA could never swap out of its slots."""
        args = self._parse(attention_dp)

        with pytest.raises(AssertionError, match="Multi-LoRA cannot run on SGLang attention DP"):
            miles_validate_args(args)

    def test_rejects_non_adam_optimizer(self):
        # Per-slot optimizer isolation (state init, retirement cleanup, step
        # clocks) only implements Adam semantics. Muon has its own dedicated
        # rejection; anything else non-Adam trips the generic guard.
        args = self._parse([])
        args.optimizer = "muon"
        with pytest.raises(AssertionError, match="does not support Muon"):
            miles_validate_args(args)

        args = self._parse([])
        args.optimizer = "sgd"
        with pytest.raises(AssertionError, match="requires --optimizer adam"):
            miles_validate_args(args)

    def test_is_accepted_on_the_only_trainer(self):
        """Multi-LoRA used to be rejected on the cell based trainer, which is now the only one."""
        args = self._parse([])

        miles_validate_args(args)

    @pytest.mark.parametrize("cp_size", [2, 4])
    def test_accepts_context_parallelism(self, cp_size):
        # The Tinker losses shard their per-datum inputs with the native CP helpers.
        args = self._parse([])
        args.context_parallel_size = cp_size

        miles_validate_args(args)

    def test_rejects_allgather_cp(self):
        # get_batch cannot route adapter slots under the allgather CP layout; fail at launch.
        args = self._parse([])
        args.context_parallel_size = 2
        args.allgather_cp = True
        with pytest.raises(AssertionError, match="--allgather-cp"):
            miles_validate_args(args)

    def test_rejects_pipeline_parallelism(self):
        # Adapter routing is not recompute-safe under a pipelined schedule.
        args = self._parse([])
        args.pipeline_model_parallel_size = 2
        with pytest.raises(AssertionError, match="pipeline-model-parallel-size 1"):
            miles_validate_args(args)

    def test_rejects_bshd_qkv_format(self):
        # bshd interleaves samples in the sequence-major flattening the spans assume.
        args = self._parse([])
        args.qkv_format = "bshd"
        with pytest.raises(AssertionError, match="qkv-format thd"):
            miles_validate_args(args)

    def test_accepts_expert_leaf_targets_without_expert_tp_flag(self):
        # --expert-tensor-parallel-size stays None until Megatron's own validate_args;
        # comparing the raw value here rejected every run that omitted the flag.
        args = self._parse(["--target-modules", "gate_proj,up_proj,down_proj"])
        args.expert_tensor_parallel_size = None

        miles_validate_args(args)

        assert args.multi_lora is True


class TestResolveFtComponents:
    def test_disabled_with_no_components_returns_empty_without_warning(self, caplog) -> None:
        """use_fault_tolerance off and no ft_components yields an empty list and no warning."""
        args = SimpleNamespace(use_fault_tolerance=False, ft_components=None)
        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            result = _resolve_ft_components(args)

        assert result == []
        assert not any("--ft-components is ignored" in record.message for record in caplog.records)

    def test_disabled_with_components_returns_empty_and_warns(self, caplog) -> None:
        """use_fault_tolerance off but ft_components set returns empty list and logs an ignore warning."""
        args = SimpleNamespace(use_fault_tolerance=False, ft_components=["train"])
        with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
            result = _resolve_ft_components(args)

        assert result == []
        assert any(
            "--ft-components is ignored without --use-fault-tolerance" in record.message for record in caplog.records
        )

    def test_enabled_with_no_components_returns_default(self) -> None:
        """use_fault_tolerance on with no ft_components enables rollout and weight-update fault tolerance by default."""
        args = SimpleNamespace(use_fault_tolerance=True, ft_components=None)
        result = _resolve_ft_components(args)

        assert result == ["rollout", "weight_update"]

    @pytest.mark.parametrize("components", [["train"], ["rollout"], ["weight_update"], ["train", "rollout"]])
    def test_enabled_with_components_returns_distinct_copy(self, components: list[str]) -> None:
        """use_fault_tolerance on with ft_components returns an equal but distinct list copy."""
        args = SimpleNamespace(use_fault_tolerance=True, ft_components=components)
        result = _resolve_ft_components(args)

        assert result == components
        assert result is not components


class TestDebugUnifiedGradFusedLogprobArgument:
    @pytest.mark.parametrize(
        ("extra_args", "expected"),
        [([], False), (["--debug-unified-grad-fused-logprob"], True)],
    )
    def test_the_debug_grad_switch_defaults_off_and_can_be_enabled(
        self, extra_args: list[str], expected: bool
    ) -> None:
        """The fused-logprob debug path is opt-in and the command-line switch enables it."""
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)

        args = parser.parse_args(extra_args + REQUIRED_ARGS)

        assert args.debug_unified_grad_fused_logprob is expected


@pytest.mark.parametrize(
    ("parallel_args", "expected"),
    [
        ([], (1, 1, 1, 1)),
        (
            [
                "--sglang-tensor-parallel-size",
                "2",
                "--sglang-attention-data-parallel-size",
                "3",
                "--sglang-pipeline-parallel-size",
                "4",
                "--sglang-expert-parallel-size",
                "5",
            ],
            (2, 3, 4, 5),
        ),
        (
            [
                "--sglang-tp-size",
                "2",
                "--sglang-attn-dp-size",
                "3",
                "--sglang-pp-size",
                "4",
                "--sglang-ep-size",
                "5",
            ],
            (2, 3, 4, 5),
        ),
    ],
)
def test_sglang_parallel_sizes_use_short_namespace_fields(parallel_args, expected):
    parser = argparse.ArgumentParser()
    add_sglang_arguments(parser)
    RouterConfig.add_arguments(parser)
    args = parser.parse_args(parallel_args)

    assert (args.sglang_tp_size, args.sglang_attn_dp_size, args.sglang_pp_size, args.sglang_ep_size) == expected
    assert not hasattr(args, "sglang_tensor_parallel_size")
    assert not hasattr(args, "sglang_attention_data_parallel_size")
    assert not hasattr(args, "sglang_data_parallel_size")
    assert not hasattr(args, "sglang_pipeline_parallel_size")
    assert not hasattr(args, "sglang_expert_parallel_size")

    args.rollout_num_gpus_per_engine = 8 * args.sglang_pp_size
    args.true_on_policy_mode = False
    args.recompute_logprobs_via_prefill = False
    args.sglang_router_policy = None
    args.loss_type = "policy_loss"
    args.use_session_server = False

    validate_sglang_args(args)

    assert args.sglang_tp_size == 8
    assert (args.sglang_attn_dp_size, args.sglang_pp_size, args.sglang_ep_size) == expected[1:]


def test_sglang_parallel_size_aliases_keep_last_value():
    parser = argparse.ArgumentParser()
    add_sglang_arguments(parser)

    args = parser.parse_args(["--sglang-data-parallel-size", "2", "--sglang-dp-size", "3"])

    assert args.sglang_dp_size == 3


def _make_async_ppo_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        use_critic=True,
        use_rollout_logprobs=False,
        use_tis=False,
        keep_old_actor=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestValidateAsyncOffPolicyCorrection:
    def test_ppo_without_correction_is_rejected(self):
        with pytest.raises(AssertionError, match="behavior-policy correction"):
            validate_async_off_policy_correction(_make_async_ppo_args())

    @pytest.mark.parametrize("flag", ["use_rollout_logprobs", "use_tis", "keep_old_actor"])
    def test_ppo_with_any_correction_passes(self, flag):
        validate_async_off_policy_correction(_make_async_ppo_args(**{flag: True}))

    def test_non_ppo_estimators_are_unaffected(self):
        validate_async_off_policy_correction(_make_async_ppo_args(use_critic=False))


class TestValidateRematerializeParamFromMasterWeight:
    def _make_args(self, **overrides) -> SimpleNamespace:
        args = SimpleNamespace(
            rematerialize_param_from_master_weight=True,
            train_backend="megatron",
            lora_rank=0,
            lora_adapter_path=None,
            debug_disable_optimizer=False,
            indep_dp=False,
            colocate=True,
            offload_train=True,
            offload_train_target="cpu",
            use_distributed_optimizer=True,
            keep_old_actor=False,
            kl_coef=0,
            use_kl_loss=False,
            opd_teacher_load=None,
            use_precision_aware_optimizer=False,
            optimizer_cpu_offload=False,
            overlap_param_gather=False,
            compute_advantages_and_returns=True,
            num_critic_only_steps=0,
            debug_train_only=False,
            debug_rollout_only=False,
            ci_test=False,
            check_rematerialize_param_from_master_weight=False,
            disable_param_buffers_cpu_backup=False,
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_valid_config_forces_no_param_buffer_cpu_backup(self):
        args = self._make_args()
        _validate_rematerialize_param_from_master_weight(args)
        assert args.disable_param_buffers_cpu_backup is True

    def test_accepts_precision_aware_with_cpu_offload(self):
        args = self._make_args(use_precision_aware_optimizer=True, optimizer_cpu_offload=True)
        _validate_rematerialize_param_from_master_weight(args)
        assert args.disable_param_buffers_cpu_backup is True

    def test_ci_test_auto_enables_the_check(self):
        args = self._make_args(ci_test=True)
        _validate_rematerialize_param_from_master_weight(args)
        assert args.check_rematerialize_param_from_master_weight is True

    def test_check_stays_off_outside_ci(self):
        args = self._make_args()
        _validate_rematerialize_param_from_master_weight(args)
        assert args.check_rematerialize_param_from_master_weight is False

    def test_accepts_ref_and_teacher_tags(self):
        for overrides in ({"use_kl_loss": True}, {"kl_coef": 0.1}, {"opd_teacher_load": "/path/to/teacher"}):
            _validate_rematerialize_param_from_master_weight(self._make_args(**overrides))

    def test_debug_train_only_silently_disables(self):
        args = self._make_args(debug_train_only=True, colocate=False)
        _validate_rematerialize_param_from_master_weight(args)
        assert args.rematerialize_param_from_master_weight is False
        assert args.disable_param_buffers_cpu_backup is False

    def test_debug_rollout_only_silently_disables(self):
        # --debug-rollout-only has already turned colocate and offload_train off, which tripped the asserts.
        args = self._make_args(debug_rollout_only=True, colocate=False, offload_train=False)
        _validate_rematerialize_param_from_master_weight(args)
        assert args.rematerialize_param_from_master_weight is False
        assert args.disable_param_buffers_cpu_backup is False

    def test_noop_when_disabled(self):
        args = self._make_args(rematerialize_param_from_master_weight=False, colocate=False)
        _validate_rematerialize_param_from_master_weight(args)
        assert args.disable_param_buffers_cpu_backup is False

    @pytest.mark.parametrize(
        "overrides",
        [
            {"train_backend": "fsdp"},
            {"lora_rank": 8},
            {"lora_adapter_path": "/path/to/adapter"},
            {"debug_disable_optimizer": True},
            {"indep_dp": True},
            {"colocate": False},
            {"offload_train": False},
            {"offload_train_target": "disk"},
            {"use_distributed_optimizer": False},
            {"keep_old_actor": True},
            {"use_precision_aware_optimizer": True},
            {"overlap_param_gather": True},
            {"compute_advantages_and_returns": False},
            {"num_critic_only_steps": 2},
        ],
    )
    def test_rejects_unsupported_config(self, overrides):
        with pytest.raises(AssertionError):
            _validate_rematerialize_param_from_master_weight(self._make_args(**overrides))

    def test_backend_is_checked_before_megatron_only_args(self):
        # An fsdp Namespace has none of the megatron args the later asserts read.
        args = SimpleNamespace(
            rematerialize_param_from_master_weight=True,
            train_backend="fsdp",
            debug_train_only=False,
            debug_rollout_only=False,
        )
        with pytest.raises(AssertionError, match="Megatron"):
            _validate_rematerialize_param_from_master_weight(args)


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        ([], None),
        (["--skip-actor-forward-only"], True),
        (["--no-skip-actor-forward-only"], False),
    ],
)
def test_skip_actor_forward_only_flag_is_parsed(extra_args, expected):
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)

    args = parser.parse_args(extra_args + REQUIRED_ARGS)

    assert args.skip_actor_forward_only is expected


def test_skip_actor_forward_only_is_gated_during_miles_validation():
    parser = get_megatron_arg_parser()
    args = parser.parse_args(
        ["--skip-actor-forward-only", "--global-batch-size", "32", "--num-rollout", "1"] + REQUIRED_ARGS
    )
    vars(args).update(
        hidden_dropout=0.0,
        attention_dropout=0.0,
        lora_dropout=0.0,
        moe_input_jitter_eps=None,
        moe_router_force_biased=None,
        moe_router_force_load_balancing=False,
        moe_router_load_balancing_type="aux_loss",
    )

    with pytest.raises(AssertionError, match="--skip-actor-forward-only"):
        miles_validate_args(args)


def _make_skip_actor_forward_only_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        compute_advantages_and_returns=True,
        custom_megatron_before_log_prob_hook_path=None,
        dumper_enable=False,
        dumper_fwd_only=None,
        dumper_source_patcher_config_train=None,
        dump_details=None,
        dynamic_global_batch_steps=1,
        get_mismatch_metrics=False,
        global_batch_size=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        keep_old_actor=False,
        kl_coef=0.0,
        lora_dropout=0.0,
        log_correct_samples=False,
        loss_type="policy_loss",
        moe_input_jitter_eps=None,
        moe_router_force_biased=None,
        moe_router_force_load_balancing=False,
        moe_router_load_balancing_type="aux_loss",
        multi_lora=False,
        n_samples_per_prompt=8,
        num_steps_per_rollout=None,
        rollout_batch_size=8,
        save_debug_train_data=None,
        score_untrained_samples=False,
        train_backend="megatron",
        true_on_policy_mode=False,
        use_dynamic_global_batch_size=False,
        use_indexer_replay=False,
        use_opd=False,
        use_rollout_entropy=False,
        use_rollout_indexer_replay=False,
        use_rollout_logprobs=False,
        use_rollout_routing_replay=False,
        use_routing_replay=False,
        use_tis=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestResolveSkipActorForwardOnly:
    @staticmethod
    def _args(**overrides) -> SimpleNamespace:
        return _make_skip_actor_forward_only_args(
            **{
                "skip_actor_forward_only": None,
                "ci_test": False,
                "ci_disable_logprobs_checker": False,
                "debug_rollout_only": False,
                "allow_partial_train_step": False,
                "disable_rollout_trim_samples": False,
                "custom_model_provider_path": None,
                "custom_megatron_before_train_step_hook_path": None,
                "rollout_data_postprocess_path": None,
                **overrides,
            }
        )

    def test_an_unset_flag_skips_the_pass_when_it_is_redundant(self):
        """One optimizer step with nothing reading the pass: the training forward already yields its log-probs."""
        assert _resolve_skip_actor_forward_only(self._args()) is True

    @pytest.mark.parametrize("overrides", [{"global_batch_size": 32}, {"use_opd": True}, {"use_routing_replay": True}])
    def test_torchtitan_rejects_incompatible_explicit_skip(self, overrides):
        args = self._args(train_backend="torchtitan", skip_actor_forward_only=True, **overrides)
        with pytest.raises(AssertionError, match="--skip-actor-forward-only"):
            _resolve_skip_actor_forward_only(args)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"num_steps_per_rollout": 2},
            {"global_batch_size": 32},
            {"kl_coef": 0.1},
            {"hidden_dropout": 0.1},
            {"use_rollout_entropy": True},
            {"score_untrained_samples": True},
            {"loss_type": "custom_loss"},
            {"train_backend": "fsdp"},
        ],
    )
    def test_an_unset_flag_keeps_the_pass_wherever_a_requested_skip_is_rejected(self, overrides):
        """What rejects --skip-actor-forward-only must never be skipped silently."""
        args = self._args(**overrides)

        assert _resolve_skip_actor_forward_only(args) is False
        with pytest.raises(AssertionError, match="--skip-actor-forward-only"):
            validate_skip_actor_forward_only(args)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"use_dynamic_global_batch_size": True},
            {"multi_lora": True},
            {"allow_partial_train_step": True},
            {"disable_rollout_trim_samples": True},
        ],
    )
    def test_an_unset_flag_keeps_the_pass_when_one_optimizer_step_is_not_fixed_by_the_arguments(self, overrides):
        """An explicit request may rely on the trainer's runtime assert; an unrequested skip must not risk it."""
        args = self._args(**overrides)

        validate_skip_actor_forward_only(args)
        assert _resolve_skip_actor_forward_only(args) is False

    @pytest.mark.parametrize(
        "overrides",
        [
            {"custom_model_provider_path": "pkg.model_provider"},
            {"custom_megatron_before_train_step_hook_path": "pkg.hook"},
            {"rollout_data_postprocess_path": "pkg.postprocess"},
        ],
    )
    def test_an_unset_flag_keeps_the_pass_when_custom_code_reads_or_runs_the_forward(self, overrides):
        """Only an explicit request vouches that custom code neither changes the training forward nor reads the pass."""
        args = self._args(**overrides)

        validate_skip_actor_forward_only(args)
        assert _resolve_skip_actor_forward_only(args) is False

    def test_an_unset_flag_keeps_the_pass_the_ci_log_prob_checker_reads(self):
        """The checker compares rollout/log_probs and says nothing when that metric is missing."""
        assert _resolve_skip_actor_forward_only(self._args(ci_test=True)) is False
        assert _resolve_skip_actor_forward_only(self._args(ci_test=True, ci_disable_logprobs_checker=True)) is True

    def test_an_unset_flag_resolves_to_no_skip_in_a_run_without_a_trainer(self):
        assert _resolve_skip_actor_forward_only(self._args(debug_rollout_only=True)) is False

    def test_an_explicit_choice_is_kept(self):
        assert _resolve_skip_actor_forward_only(self._args(skip_actor_forward_only=False)) is False
        assert _resolve_skip_actor_forward_only(self._args(skip_actor_forward_only=True, ci_test=True)) is True

    def test_a_requested_skip_is_still_validated(self):
        with pytest.raises(AssertionError, match="--num-steps-per-rollout 2"):
            _resolve_skip_actor_forward_only(self._args(skip_actor_forward_only=True, num_steps_per_rollout=2))


class TestValidateSkipActorForwardOnly:
    def test_valid_single_step_configuration_passes(self):
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args())

    def test_zero_moe_input_jitter_passes(self):
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(moe_input_jitter_eps=0.0))

    def test_an_omitted_load_balancing_type_passes(self):
        # miles leaves an omitted --moe-router-load-balancing-type None in bridge mode.
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(moe_router_load_balancing_type=None))

    def test_tis_configuration_passes(self):
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(use_tis=True))

    def test_rollout_logprobs_configuration_passes(self):
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(use_rollout_logprobs=True))

    def test_rollout_logprobs_with_mismatch_metrics_passes(self):
        validate_skip_actor_forward_only(
            _make_skip_actor_forward_only_args(
                get_mismatch_metrics=True,
                use_rollout_logprobs=True,
            )
        )

    @pytest.mark.parametrize(
        "overrides",
        [
            {"dumper_enable": True},
            {"dumper_fwd_only": ["enable=true"]},
            {"dumper_enable": True, "dumper_fwd_only": ["enable=false"]},
            {"dump_details": "/tmp/details"},
            {
                "dump_details": "/tmp/details",
                "save_debug_train_data": "/tmp/details/train_data/{rollout_id}_{rank}.pt",
            },
        ],
    )
    def test_dumper_configuration_passes(self, overrides):
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(**overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"rollout_data_postprocess_path": "pkg.hook"},
            {"custom_megatron_before_train_step_hook_path": "pkg.hook"},
            {"custom_model_provider_path": "pkg.model_provider"},
        ],
    )
    def test_custom_module_configuration_passes(self, overrides):
        validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(**overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"train_backend": "fsdp"},
            {"loss_type": "custom_loss"},
            {"compute_advantages_and_returns": False},
            {"keep_old_actor": True},
            {"kl_coef": 0.1},
            {"use_opd": True},
            {"hidden_dropout": 0.1},
            {"attention_dropout": 0.1},
            {"lora_dropout": 0.1},
            {"moe_input_jitter_eps": 0.1},
            {"moe_router_force_load_balancing": True},
            {"moe_router_force_biased": 0.0},
            {"moe_router_load_balancing_type": ["sinkhorn"]},
            {"use_rollout_entropy": True},
            {"true_on_policy_mode": True},
            {"log_correct_samples": True},
            {"custom_megatron_before_log_prob_hook_path": "pkg.hook"},
            {"dumper_source_patcher_config_train": "patcher.yaml"},
            {"save_debug_train_data": "train-{rollout_id}.pt"},
            {"use_routing_replay": True},
            {"use_indexer_replay": True},
            {"num_steps_per_rollout": 2},
            {"global_batch_size": 32},
            {"use_dynamic_global_batch_size": True, "dynamic_global_batch_steps": 2},
        ],
    )
    def test_incompatible_configuration_is_rejected(self, overrides):
        with pytest.raises(AssertionError, match="--skip-actor-forward-only"):
            validate_skip_actor_forward_only(_make_skip_actor_forward_only_args(**overrides))

    @pytest.mark.parametrize(
        ("base_flag", "rollout_flag"),
        [
            ("use_routing_replay", "use_rollout_routing_replay"),
            ("use_indexer_replay", "use_rollout_indexer_replay"),
        ],
    )
    def test_rollout_replay_is_compatible(self, base_flag, rollout_flag):
        validate_skip_actor_forward_only(
            _make_skip_actor_forward_only_args(
                **{
                    base_flag: True,
                    rollout_flag: True,
                }
            )
        )

    def test_dynamic_global_batch_size_defers_step_count_to_runtime(self):
        validate_skip_actor_forward_only(
            _make_skip_actor_forward_only_args(
                global_batch_size=32,
                use_dynamic_global_batch_size=True,
            )
        )


class TestRunUuidResolution:
    def _parse(self, extra: list[str]):
        parser = get_megatron_arg_parser()
        return parser.parse_args(["--num-rollout", "1"] + extra + REQUIRED_ARGS)

    def test_unset_run_uuid_is_generated(self):
        """Every launch gets an identifier, so nothing has to cope with it being absent."""
        args = self._parse([])
        miles_validate_args(args)

        assert validate_run_uuid(args.run_uuid)

    def test_two_launches_do_not_share_a_run_uuid(self):
        """A colliding identifier would attribute one run's artifacts to another."""
        first, second = self._parse([]), self._parse([])
        miles_validate_args(first)
        miles_validate_args(second)

        assert first.run_uuid != second.run_uuid

    def test_an_explicit_run_uuid_is_kept(self):
        """Reproducing a run means being able to pin its identifier."""
        pinned = ("ab12cd34ef5678ab" * 4)[:RUN_UUID_LENGTH]
        args = self._parse(["--run-uuid", pinned])
        miles_validate_args(args)

        assert args.run_uuid == pinned

    def test_a_run_uuid_from_the_custom_config_file_is_validated_too(self, tmp_path):
        """The config file overwrites args after the flags are parsed, so it must not skip the check."""
        config = tmp_path / "override.yaml"
        config.write_text("run_uuid: my-experiment\n")
        args = self._parse(["--custom-config-path", str(config)])

        with pytest.raises(ValueError, match="invalid run uuid"):
            miles_validate_args(args)

    def test_a_run_uuid_blanked_by_the_custom_config_file_is_regenerated(self, tmp_path):
        """A null in the config file must not leave the identifier unset for the whole run."""
        config = tmp_path / "override.yaml"
        config.write_text("run_uuid: null\n")
        args = self._parse(["--custom-config-path", str(config)])
        miles_validate_args(args)

        assert validate_run_uuid(args.run_uuid)

    def test_a_malformed_explicit_run_uuid_fails_at_launch(self):
        """Rejecting it here beats corrupting every string that embeds it hours into a run."""
        args = self._parse(["--run-uuid", "my-experiment"])

        with pytest.raises(ValueError, match="invalid run uuid"):
            miles_validate_args(args)


class TestRolloutHealthCheckArguments:
    def _parse(self, extra: list[str]):
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        return parser.parse_args(extra + REQUIRED_ARGS)

    def test_the_rollout_defaults_survive_the_move_onto_the_shared_config(self):
        """The shared config carries the trainer's defaults, which are not the rollout ones."""
        args = self._parse([])

        assert args.rollout_health_check_interval == 30.0
        assert args.rollout_health_check_timeout == 30.0
        assert args.rollout_health_check_first_wait == 0.0
        assert args.rollout_health_check_failure_threshold == 1

    def test_the_first_wait_grace_period_is_still_tunable(self):
        """A first launch compiling deepgemm kernels needs a grace period, or it is killed while warming up."""
        assert self._parse(["--rollout-health-check-first-wait", "600"]).rollout_health_check_first_wait == 600.0

    def test_the_resolved_rollout_config_matches_the_parsed_arguments(self):
        """The config is what the checker actually runs on, so it must not diverge from the flags."""
        config = SimpleHealthCheckerConfig.from_args(
            self._parse(["--rollout-health-check-first-wait", "600"]), prefix="rollout_health_check"
        )

        assert (config.interval, config.timeout, config.first_wait) == (30.0, 30.0, 600.0)

    def test_a_rollout_cell_is_reported_unhealthy_on_the_very_first_failed_probe(self):
        """At a 30s interval the shared three-failure debounce would hide a dead engine for 90s."""
        assert self._parse([]).rollout_health_check_failure_threshold == 1

    def test_a_tuned_rollout_debounce_reaches_the_shared_config(self):
        """The failure threshold is what debounces transient blips, so the flag must reach the checker's config."""
        config = SimpleHealthCheckerConfig.from_args(
            self._parse(["--rollout-health-check-failure-threshold", "7"]), prefix="rollout_health_check"
        )

        assert config.failure_threshold == 7

    def test_the_trainer_heartbeat_keeps_its_own_debounce(self):
        """The rollout default must not be pushed down into the shared config: a trainer heartbeat
        shares an RPC channel with the train step, so one slow reply is a blip, not a dead cell."""
        assert self._parse([]).trainer_heartbeat_checker_failure_threshold == 3


class TestMiniFtControllerArguments:
    def _validate(self, extra: list[str]):
        parser = get_megatron_arg_parser()
        args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
        miles_validate_args(args)
        return args

    def test_fault_tolerance_alone_turns_the_healing_loop_on(self):
        """Asking for fault tolerance heals on its own, so the loop must come up without a second flag."""
        assert self._validate(["--use-fault-tolerance", *_P2P_ARGS]).mini_ft_controller_enable is True

    def test_the_negative_flag_turns_the_healing_loop_back_off(self):
        """A run that drives healing from outside needs a way to keep the health reporting without the loop."""
        args = self._validate(["--use-fault-tolerance", "--no-mini-ft-controller-enable", *_P2P_ARGS])

        assert args.mini_ft_controller_enable is False

    def test_asking_for_the_loop_without_a_port_is_rejected_at_launch(self):
        """The loop drives cells over the api server port, so a disabled port would fail every poll instead."""
        parser = get_megatron_arg_parser()
        args = parser.parse_args(
            ["--mini-ft-controller-enable", "--api-server-port", "0", "--num-rollout", "1"] + REQUIRED_ARGS
        )

        with pytest.raises(ValueError, match="requires --api-server-port to be set"):
            miles_validate_args(args)


class TestSessionServerArguments:
    def _parse(self, extra: list[str]):
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        return parser.parse_args(extra + REQUIRED_ARGS)

    def test_the_instance_count_and_base_port_come_from_the_flags(self):
        """A network policy whitelists a known range, so the base port is one scalar the instances offset from."""
        args = self._parse(["--session-server-workers", "3", "--session-server-port", "41000"])

        assert args.session_server_workers == 3
        assert args.session_server_port == 41000

    def test_an_unset_base_port_leaves_the_default_instances_dynamically_placed(self):
        """Without the flag the port stays unset so the placement allocates one, and the instance count is the default."""
        args = self._parse([])

        assert args.session_server_workers == 32
        assert args.session_server_port is None


class TestSecretArgumentsAreClassified:
    def _declared_names(self) -> set[str]:
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        # The eval sglang flags default to SUPPRESS, so parsing alone would not materialise them.
        return {action.dest for action in parser._actions}

    def test_every_secret_looking_miles_flag_is_either_redacted_or_declared_harmless(self):
        """The env report hashes args by an explicit list, so a new credential flag would leak until listed."""
        suspicious = {
            name
            for name in self._declared_names()
            if _SECRET_ENV_VAR_PATTERN.search(name) and not name.startswith(_SGLANG_ARG_PREFIXES)
        }

        assert suspicious - _SECRET_ARG_NAMES <= _NOT_ACTUALLY_SECRET_ARG_NAMES, (
            "an argument's name looks like a credential; add it to _SECRET_ARG_NAMES in env_report/redaction.py so the env "
            "report hashes it, or to _NOT_ACTUALLY_SECRET_ARG_NAMES here to say it names something else"
        )

    def test_every_credential_inherited_from_sglang_and_the_router_is_redacted(self):
        """sglang and the router contribute api keys and key passwords that land in the args dump verbatim."""
        credentials = {name for name in self._declared_names() if _INHERITED_CREDENTIAL_PATTERN.search(name)}

        assert credentials >= {"sglang_api_key", "eval_sglang_api_key", "router_api_key"}
        assert credentials <= _SECRET_ARG_NAMES


def test_a_run_without_a_policy_id_still_carries_the_attribute():
    """megatron declares no --trainer-model-id, so every log point relies on miles defaulting the attribute."""
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)

    args = parser.parse_args(REQUIRED_ARGS)

    assert args.trainer_model_id is None


def test_the_megatron_config_flag_defaults_to_none(tmp_path):
    """Without the flag a run is single policy, and the flag takes a path the whole run can read."""
    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)

    assert parser.parse_args(REQUIRED_ARGS).megatron_config is None
    assert parser.parse_args(["--megatron-config", str(tmp_path / "x.yaml")] + REQUIRED_ARGS).megatron_config == str(
        tmp_path / "x.yaml"
    )


class TestMilesValidateArgsCheckpointResolution:
    @staticmethod
    def _parse(extra, tmp_path):
        parser = get_megatron_arg_parser()
        return parser.parse_args(
            ["--hf-checkpoint", str(tmp_path), "--ref-load", str(tmp_path), "--num-rollout", "1"]
            + extra
            + REQUIRED_ARGS
        )

    def test_a_single_policy_run_defers_its_checkpoint_fallback_to_runtime(self, tmp_path):
        """Saving a checkpoint must not change the arguments used to render a persistent trainer Pod."""
        args = self._parse([], tmp_path)

        miles_validate_args(args)

        assert (args.load, args.finetune, args.start_rollout_id) == (None, False, None)

    def test_a_multi_policy_run_leaves_the_global_load_and_save_untouched(self, tmp_path):
        """Each trainer resolves its own fallback later; settling it globally would point every policy at one dir."""
        args = self._parse(["--megatron-config", encode_megatron_config("a", "b")], tmp_path)

        miles_validate_args(args)

        assert (args.load, args.finetune, args.start_rollout_id) == (None, False, None)

    def test_a_single_trainer_config_also_defers_the_fallback_to_the_overlay(self, tmp_path):
        """That trainer may override --ref-load, and a fallback settled before the overlay would ignore it."""
        args = self._parse(["--megatron-config", encode_megatron_config("a")], tmp_path)

        miles_validate_args(args)

        assert (args.load, args.finetune, args.start_rollout_id) == (None, False, None)

    @pytest.mark.parametrize(
        "backend,build_parser", [("fsdp", build_fsdp_parser), ("torchtitan", build_torchtitan_parser)]
    )
    @pytest.mark.parametrize("resume", [False, True])
    def test_other_backends_keep_their_checkpoint_selection(self, tmp_path, backend, build_parser, resume):
        parser = build_parser(extra_args_provider=get_miles_extra_args_provider())
        load = str(tmp_path / "resume") if resume else None
        args = parser.parse_args(
            ["--train-backend", backend, "--num-rollout", "1", "--ref-load", str(tmp_path / "reference")]
            + (["--load", load] if resume else [])
            + REQUIRED_ARGS
        )

        miles_validate_args(args)

        assert args.requested_load == args.load == load
        assert args.start_rollout_id is None
        assert not hasattr(args, "ckpt_step")
        assert not hasattr(args, "exit_on_missing_checkpoint")


class TestWeightTransferModeSelection:
    def _parse(self, extra=()):
        parser = get_megatron_arg_parser()
        return parser.parse_args(["--num-rollout", "1", *extra, *REQUIRED_ARGS])

    def test_broadcast_is_the_default_and_packed_is_an_explicit_choice(self):
        assert self._parse().update_weight_transfer_mode == "broadcast"
        args = self._parse(["--update-weight-transfer-mode", "broadcast_packed"])
        assert args.update_weight_transfer_mode == "broadcast_packed"

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(SystemExit):
            self._parse(["--update-weight-transfer-mode", "typo"])

    def test_packed_mode_from_yaml_overrides_cli_and_remains_observable(self, tmp_path):
        config = tmp_path / "custom.yaml"
        config.write_text("update_weight_transfer_mode: broadcast_packed\n")
        args = self._parse(["--custom-config-path", str(config), "--update-weight-transfer-mode", "broadcast"])
        _set_megatron_parallel_sizes(args)
        miles_validate_args(args)
        assert args.update_weight_transfer_mode == "broadcast_packed"

    @pytest.mark.parametrize(
        "body,extra,error",
        [
            ("update_weight_transfer_mode: typo\n", [], "Unknown --update-weight-transfer-mode"),
            ("update_weight_transfer_mode: broadcast_packed\n", ["--colocate"], "non-colocated weight transfer"),
        ],
    )
    def test_yaml_cannot_bypass_mode_validation(self, tmp_path, body, extra, error):
        config = tmp_path / "custom.yaml"
        config.write_text(body)
        args = self._parse(["--custom-config-path", str(config), *extra])
        with pytest.raises(ValueError, match=error):
            miles_validate_args(args)

    def test_the_replay_check_rejects_a_trainer_that_cannot_export_hf(self):
        args = self._parse(["--check-weight-update-replay-dir", "/shared/replay", "--train-backend", "fsdp"])
        with pytest.raises(AssertionError, match="only the Megatron trainer implements"):
            miles_validate_args(args)

    def test_the_replay_check_rejects_colocate_which_it_has_not_been_run_on(self):
        args = self._parse(["--check-weight-update-replay-dir", "/shared/replay", "--colocate"])
        _set_megatron_parallel_sizes(args)
        with pytest.raises(AssertionError, match="untested with --colocate"):
            miles_validate_args(args)

    def _parse_custom(self, extra=()):
        argv = ["--update-weight-transfer-mode", "custom", "--custom-weight-transfer-protocol-path", "test:protocol"]
        with patch.object(sys, "argv", ["test", "--num-rollout", "1", *argv, *extra, *REQUIRED_ARGS]):
            args = get_megatron_arg_parser().parse_args()
        _set_megatron_parallel_sizes(args)
        return args

    def test_a_custom_protocol_declares_its_own_flags_and_validates_them(self):
        """The plugin's validate_args is the only place that knows which of its flag values are unsupported."""

        class PluginConfig(BaseConfig):
            plugin_frame_bytes: A[int, Arg()] = 4

        class PluginProtocol(WeightTransferProtocol):
            config_class = PluginConfig

            @classmethod
            def validate_args(cls, args):
                if args.plugin_frame_bytes % 4:
                    raise ValueError(f"--plugin-frame-bytes {args.plugin_frame_bytes} must be a multiple of 4")

        with function_registry.temporary("test:protocol", PluginProtocol):
            miles_validate_args(self._parse_custom(["--plugin-frame-bytes", "8"]))
            with pytest.raises(ValueError, match="--plugin-frame-bytes 6 must be a multiple of 4"):
                miles_validate_args(self._parse_custom(["--plugin-frame-bytes", "6"]))

    def test_a_custom_protocol_that_declares_partial_targets_can_run_under_rollout_fault_tolerance(self):
        """Fault-tolerance eligibility follows the protocol's declaration, not the mode name."""

        class WholeTargetProtocol(WeightTransferProtocol):
            pass

        class PartialTargetProtocol(WeightTransferProtocol):
            supports_partial_target = True

        with function_registry.temporary("test:protocol", PartialTargetProtocol):
            args = self._parse_custom(["--use-fault-tolerance"])
            miles_validate_args(args)
            assert args.ft_components == ["rollout", "weight_update"]
        with function_registry.temporary("test:protocol", WholeTargetProtocol):
            with pytest.raises(AssertionError, match="needs a partial-target weight update"):
                miles_validate_args(self._parse_custom(["--use-fault-tolerance"]))

    def test_custom_protocol_capabilities_are_validated_against_backend(self):
        class BgAndPartialProtocol(WeightTransferProtocol):
            supports_background_sync = True
            supports_partial_target = True

        class BgProtocol(WeightTransferProtocol):
            supports_background_sync = True

        class ReceiptProtocol(WeightTransferProtocol):
            def make_receipt(self, *, attempt_id, weight_version, snapshot_cell_id_to_hashes):
                return {"attempt_id": attempt_id}

        class LocalExpertProtocol(WeightTransferProtocol):
            yields_rank_local_experts = True

        class ModelConfigProtocol(WeightTransferProtocol):
            @classmethod
            def validate_model_config(cls, args, model_config):
                pass

        with function_registry.temporary("test:protocol", BgAndPartialProtocol):
            with pytest.raises(AssertionError, match="cannot combine supports_background_sync"):
                miles_validate_args(self._parse_custom(["--train-backend", "torchtitan"]))
        with function_registry.temporary("test:protocol", BgProtocol):
            with pytest.raises(AssertionError, match="only supported by torch_native backends"):
                miles_validate_args(self._parse_custom(["--train-backend", "megatron"]))
        with function_registry.temporary("test:protocol", ReceiptProtocol):
            with pytest.raises(AssertionError, match="receipt hooks"):
                miles_validate_args(self._parse_custom(["--train-backend", "megatron"]))
        with function_registry.temporary("test:protocol", LocalExpertProtocol):
            with pytest.raises(AssertionError, match="torchtitan weight iterator"):
                miles_validate_args(self._parse_custom(["--train-backend", "fsdp"]))
        with function_registry.temporary("test:protocol", ModelConfigProtocol):
            for backend in ("megatron", "fsdp"):
                with pytest.raises(AssertionError, match="overrides validate_model_config"):
                    miles_validate_args(self._parse_custom(["--train-backend", backend]))
            miles_validate_args(self._parse_custom(["--train-backend", "torchtitan"]))

    @pytest.mark.parametrize(
        "extra",
        [
            ["--update-weight-transfer-mode", "custom"],
            ["--custom-weight-transfer-protocol-path", "test:protocol"],
        ],
    )
    def test_custom_mode_and_the_protocol_path_are_rejected_without_each_other(self, extra):
        with function_registry.temporary("test:protocol", WeightTransferProtocol):
            with patch.object(sys, "argv", ["test", "--num-rollout", "1", *extra, *REQUIRED_ARGS]):
                args = get_megatron_arg_parser().parse_args()
            with pytest.raises(ValueError, match="must be set together"):
                miles_validate_args(args)

    @pytest.mark.parametrize("mode", ["broadcast", "p2p", "disk-delta"])
    def test_mxfp4_routed_experts_cross_nccl_only_in_packed_buckets(self, mode):
        """NCCL rejects float8_e8m0fnu, so the MXFP4 scales can only travel as bucket bytes."""
        with pytest.raises(ValueError, match="use --update-weight-transfer-mode broadcast_packed"):
            miles_validate_args(
                self._parse(["--rollout-routed-expert-format", "mxfp4", "--update-weight-transfer-mode", mode])
            )

        for extra in (["--colocate"], ["--update-weight-transfer-mode", "broadcast_packed"]):
            args = self._parse(["--rollout-routed-expert-format", "mxfp4", *extra])
            _set_megatron_parallel_sizes(args)
            miles_validate_args(args)


def test_fully_async_warns_that_over_sampling_batch_size_is_ignored(caplog):
    """Fully-async never reads --over-sampling-batch-size; passing it silently does nothing."""
    args = _fully_async_candidate_args(fully_async=True, over_sampling_batch_size=32)

    with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
        _resolve_rollout_functions(args)

    assert "--over-sampling-batch-size has no effect under --fully-async" in caplog.text


def test_fully_async_without_over_sampling_batch_size_does_not_warn(caplog):
    args = _fully_async_candidate_args(fully_async=True)

    with caplog.at_level(logging.WARNING, logger="miles.utils.arguments"):
        _resolve_rollout_functions(args)

    assert "over-sampling-batch-size" not in caplog.text


class TestCheckWeightUpdateSelectorDefault:
    """reset_tensors scrambles every tensor the checker covers, so by default it covers what the sync rewrites."""

    def _validate(self, extra):
        parser = get_megatron_arg_parser()
        args = parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)
        _set_megatron_parallel_sizes(args)
        miles_validate_args(args)
        return args

    @pytest.mark.parametrize(
        ("extra", "selector"),
        [
            ([], "target"),
            (["--enable-mtp-training", "--mtp-num-layers", "1"], "all"),
            (["--sglang-speculative-algorithm", "EAGLE"], "target"),
            (["--sglang-speculative-algorithm", "EAGLE", "--enable-mtp-training", "--mtp-num-layers", "1"], "all"),
            (["--sglang-speculative-algorithm", "EAGLE", "--check-weight-update-selector", "draft"], "draft"),
        ],
        ids=["no_draft", "no_draft_with_mtp", "frozen_draft", "trained_draft", "explicit"],
    )
    def test_the_checker_covers_what_the_sync_rewrites_unless_narrowed(self, extra, selector):
        assert self._validate(extra).check_weight_update_selector == selector


class TestMilesValidateArgsDiskDeltaResume:
    @staticmethod
    def _parse(load_dir, tmp_path):
        # the parser is shared across callers
        parser = copy.deepcopy(get_megatron_arg_parser())
        parser.set_defaults(finetune=False)
        return parser.parse_args(
            [
                "--update-weight-transfer-mode",
                "disk-delta",
                "--update-weight-disk-dir",
                str(tmp_path / "shared"),
                "--update-weight-local-checkpoint-dir",
                str(tmp_path / "local"),
                "--hf-checkpoint",
                str(tmp_path),
                "--ref-load",
                str(tmp_path),
                "--load",
                str(load_dir),
                "--num-rollout",
                "1",
            ]
            + REQUIRED_ARGS
        )

    @pytest.mark.parametrize("ckpt_step", [None, 0, 7])
    def test_resuming_from_a_training_checkpoint_is_accepted(self, tmp_path, ckpt_step):
        """The first sync of a resumed run starts a new stream against the HF base, like any first sync."""
        load_dir = tmp_path / "ckpt"
        load_dir.mkdir()
        if ckpt_step is None:
            (load_dir / "latest_checkpointed_iteration.txt").write_text("10")
        else:
            (load_dir / f"iter_{ckpt_step:07d}").mkdir()
        args = self._parse(load_dir, tmp_path)
        args.ckpt_step = ckpt_step

        miles_validate_args(args)

    def test_a_load_directory_without_a_checkpoint_still_starts(self, tmp_path):
        """A fresh run points --load at a directory megatron has not written yet, and that is the supported shape."""
        load_dir = tmp_path / "ckpt"
        load_dir.mkdir()

        miles_validate_args(self._parse(load_dir, tmp_path))

    @pytest.mark.parametrize(
        "backend,build_parser", [("fsdp", build_fsdp_parser), ("torchtitan", build_torchtitan_parser)]
    )
    def test_native_disk_delta_validates_without_a_megatron_step_selector(
        self, tmp_path: Path, backend: str, build_parser: Callable[..., argparse.ArgumentParser]
    ) -> None:
        """Native disk-delta validation preserves its namespace without a Megatron checkpoint selector."""
        parser = build_parser(extra_args_provider=get_miles_extra_args_provider())
        args = parser.parse_args(
            [
                "--train-backend",
                backend,
                "--num-rollout",
                "1",
                "--update-weight-transfer-mode",
                "disk-delta",
                "--update-weight-disk-dir",
                str(tmp_path / "shared"),
                "--update-weight-local-checkpoint-dir",
                str(tmp_path / "local"),
                "--hf-checkpoint",
                str(tmp_path),
            ]
            + REQUIRED_ARGS
        )

        miles_validate_args(args)

        assert args.requested_load is None
        assert "ckpt_step" not in vars(args)


class TestMilesValidateArgsHttpLora:
    """http-lora passes miles_validate_args' transfer-mode allow-list, not only the protocol factory's."""

    @staticmethod
    def _parse(tmp_path, extra: list[str]) -> argparse.Namespace:
        # LoRA target resolution reads the HF config of --hf-checkpoint.
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        parser = copy.deepcopy(get_megatron_arg_parser())
        parser.set_defaults(finetune=False)
        return parser.parse_args(
            [
                "--update-weight-transfer-mode",
                "http-lora",
                "--lora-rank",
                "16",
                "--hf-checkpoint",
                str(tmp_path),
                "--num-rollout",
                "1",
            ]
            + extra
            + REQUIRED_ARGS
        )

    def test_default_tensors_mode_validates_without_a_staging_directory(self, tmp_path):
        miles_validate_args(self._parse(tmp_path, []))

    def test_path_mode_validates_with_a_staging_directory(self, tmp_path):
        args = self._parse(tmp_path, ["--http-lora-ship", "path", "--update-weight-disk-dir", str(tmp_path / "stage")])

        miles_validate_args(args)

    def test_path_mode_requires_a_staging_directory(self, tmp_path):
        with pytest.raises(AssertionError, match="requires --update-weight-disk-dir"):
            miles_validate_args(self._parse(tmp_path, ["--http-lora-ship", "path"]))

    def test_path_mode_refuses_check_lora_weight_equal(self, tmp_path):
        extra = ["--http-lora-ship", "path", "--update-weight-disk-dir", str(tmp_path / "stage")]
        with pytest.raises(AssertionError, match="check-lora-weight-equal"):
            miles_validate_args(self._parse(tmp_path, extra + ["--check-lora-weight-equal"]))

    def test_tensors_mode_accepts_check_lora_weight_equal(self, tmp_path):
        miles_validate_args(self._parse(tmp_path, ["--check-lora-weight-equal"]))


class TestWeightUpdateDeadlines:
    def _parse(self, extra: list[str]) -> argparse.Namespace:
        parser = get_megatron_arg_parser()
        return parser.parse_args(["--num-rollout", "1"] + extra + REQUIRED_ARGS)

    def test_every_weight_update_deadline_defaults_to_a_finite_value(self):
        """An unbounded default would let one hung engine or trainer cell stall the run forever."""
        args = self._parse([])

        assert args.update_weights_timeout == 600.0
        assert args.update_weight_engine_request_timeout == 300.0

    @pytest.mark.parametrize("flag", ["--update-weights-timeout", "--update-weight-engine-request-timeout"])
    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_a_non_positive_deadline_is_refused(self, flag: str, value: str):
        """A zero or negative deadline would give up on every update before it even started."""
        args = self._parse([flag, value])

        with pytest.raises(AssertionError, match=re.escape(flag)):
            miles_validate_args(args)


class TestSupportsPartialTargetWeightUpdate:
    @pytest.mark.parametrize(
        "colocate, transfer_mode, expected",
        [
            (False, "p2p", True),
            (False, "broadcast", False),
            (True, "p2p", False),
            (True, "broadcast", False),
        ],
    )
    def test_only_a_disaggregated_p2p_run_can_split_the_targets(
        self, colocate: bool, transfer_mode: str, expected: bool
    ) -> None:
        """A broadcast reaches every engine at once and cannot be cut per target, and a colocated run has one sender."""
        args = SimpleNamespace(
            colocate=colocate,
            update_weight_transfer_mode=transfer_mode,
            train_backend="megatron",
            custom_weight_transfer_protocol_path=None,
        )

        assert supports_partial_target_weight_update(args) is expected


class TestRolloutFaultToleranceNeedsAPartialTargetWeightUpdate:
    def _parse(self, extra: list[str]) -> argparse.Namespace:
        parser = get_megatron_arg_parser()
        return parser.parse_args(extra + ["--num-rollout", "1"] + REQUIRED_ARGS)

    _MESSAGE = "rollout fault tolerance needs a partial-target weight update"

    def test_p2p_without_colocate_is_accepted(self) -> None:
        """A rollout cell stopped mid update is survivable only when each engine pulls its own weights."""
        args = self._parse(["--use-fault-tolerance", *_P2P_ARGS])

        miles_validate_args(args)

        assert args.ft_components == ["rollout", "weight_update"]
        assert supports_partial_target_weight_update(args)

    def test_the_default_broadcast_transfer_mode_is_rejected(self) -> None:
        """A broadcast blocks on every engine, so losing one during the update hangs the trainer."""
        args = self._parse(["--use-fault-tolerance"])

        with pytest.raises(AssertionError, match=self._MESSAGE) as exc_info:
            miles_validate_args(args)

        assert "--update-weight-transfer-mode p2p" in str(exc_info.value)
        assert "a rollout cell may be stopped during a weight update" in str(exc_info.value)

    def test_p2p_with_colocate_is_rejected(self) -> None:
        """Colocate hands weights over by CUDA IPC from ranks that share the engine's gpus."""
        args = self._parse(["--use-fault-tolerance", *_P2P_ARGS, "--colocate"])

        with pytest.raises(AssertionError, match=self._MESSAGE) as exc_info:
            miles_validate_args(args)

        assert "no --colocate" in str(exc_info.value)

    def test_the_disk_delta_transfer_mode_is_rejected(self) -> None:
        """Only p2p is a partial-target update; every other mode fails the same way broadcast does."""
        args = self._parse(["--use-fault-tolerance", "--update-weight-transfer-mode", "disk-delta"])

        with pytest.raises(AssertionError, match=self._MESSAGE):
            miles_validate_args(args)

    def test_an_explicitly_requested_rollout_component_is_checked_too(self) -> None:
        """The check reads the resolved component list, not the flag that happened to imply it."""
        args = self._parse(["--use-fault-tolerance", "--ft-components", "rollout"])

        with pytest.raises(AssertionError, match=self._MESSAGE):
            miles_validate_args(args)

    def test_a_mixed_component_list_containing_rollout_is_rejected(self) -> None:
        """Adding the trainer component must not buy the rollout component an exemption."""
        args = self._parse(["--use-fault-tolerance", "--ft-components", "rollout", "train"])

        with pytest.raises(AssertionError, match=self._MESSAGE):
            miles_validate_args(args)

    def test_trainer_only_fault_tolerance_keeps_the_broadcast_transfer_mode(self) -> None:
        """Trainer cells are healed between updates, so the transfer mode is none of this check's business."""
        args = _parse_megatron_args(["--use-fault-tolerance", "--ft-components", "train"] + DYNAMIC_BATCH_ARGS)

        miles_validate_args(args)

        assert args.ft_components == ["train"]
        assert args.update_weight_transfer_mode == "broadcast"

    def test_trainer_only_fault_tolerance_keeps_colocate(self) -> None:
        """The colocated half of the constraint is equally scoped to the rollout component."""
        args = _parse_megatron_args(
            ["--use-fault-tolerance", "--ft-components", "train", "--colocate"] + DYNAMIC_BATCH_ARGS
        )

        miles_validate_args(args)

        assert (args.ft_components, args.colocate) == (["train"], True)

    def test_a_run_without_fault_tolerance_is_unconstrained(self) -> None:
        """Nothing stops a cell mid update when no healing loop exists to stop it."""
        args = self._parse(["--colocate"])

        miles_validate_args(args)

        assert args.ft_components == []

    def test_a_config_file_that_turns_rollout_fault_tolerance_on_is_checked(self, tmp_path) -> None:
        """The check runs after the file override, so a file-only opt-in cannot slip past it."""
        config_path = tmp_path / "custom.yaml"
        config_path.write_text("use_fault_tolerance: true\n")
        args = self._parse(["--custom-config-path", str(config_path)])

        with pytest.raises(AssertionError, match=self._MESSAGE):
            miles_validate_args(args)

    def test_the_eval_fleet_check_still_runs_for_an_otherwise_valid_rollout_run(self) -> None:
        """The new assertion must not shadow the one that follows it."""
        args = self._parse(["--use-fault-tolerance", *_P2P_ARGS, "--eval-num-gpus", "8"])

        with pytest.raises(AssertionError, match="dedicated eval fleet"):
            miles_validate_args(args)


class TestWeightUpdateFaultToleranceSupport:
    def test_megatron_p2p_accepts_explicit_weight_update_ft(self) -> None:
        """Weight-update fault tolerance can be selected without either cell-healing component."""
        args = _parse_megatron_args(["--use-fault-tolerance", "--ft-components", "weight_update", *_P2P_ARGS])

        miles_validate_args(args)

        assert args.ft_components == ["weight_update"]

    @pytest.mark.parametrize(
        "backend,colocate,transfer",
        [("fsdp", False, "p2p"), ("megatron", True, "p2p"), ("megatron", False, "broadcast")],
    )
    def test_unsupported_weight_update_ft_is_rejected(self, backend: str, colocate: bool, transfer: str) -> None:
        """Unsupported transports and trainers must reject partial-target failure handling."""
        args = _parse_megatron_args(["--use-fault-tolerance", "--ft-components", "weight_update", *_P2P_ARGS])
        args.train_backend = backend
        args.colocate = colocate
        args.update_weight_transfer_mode = transfer

        with pytest.raises(AssertionError, match="weight_update FT requires Megatron"):
            miles_validate_args(args)


class TestMilesExtKernels:
    def _parse(self, argv: list[str]) -> argparse.Namespace:
        with patch.object(sys, "argv", ["test", *argv, *REQUIRED_ARGS]):
            parser = argparse.ArgumentParser()
            get_miles_extra_args_provider()(parser)
            return parser.parse_args()

    @pytest.mark.parametrize("name", CAKE_BACKEND_ARGS)
    def test_a_cake_backend_requires_the_flag(self, name: str) -> None:
        args = self._parse([])
        setattr(args, name, "cake")

        with pytest.raises(ValueError, match=f"--{name.replace('_', '-')} cake requires --use-miles-ext-kernels"):
            validate_miles_ext_kernels_args(args)

    def test_the_flag_registers_and_validates_the_ext_arguments(self) -> None:
        import miles_ext_kernels

        with patch.object(miles_ext_kernels, "add_arguments") as add_arguments:
            args = self._parse(["--use-miles-ext-kernels"])
        add_arguments.assert_called_once()

        args.linear_attention_backend = "cake"
        with patch.object(miles_ext_kernels, "validate_args") as validate_args:
            validate_miles_ext_kernels_args(args)
        validate_args.assert_called_once_with(args)

    def test_without_the_flag_the_ext_arguments_are_not_registered(self) -> None:
        import miles_ext_kernels

        with patch.object(miles_ext_kernels, "add_arguments") as add_arguments:
            args = self._parse([])
        add_arguments.assert_not_called()
        assert args.use_miles_ext_kernels is False


@pytest.mark.parametrize("backend", ["megatron", "fsdp", "torchtitan"])
def test_dumper_retention_override_is_only_added_for_megatron(backend: str) -> None:
    """Dumper mode cannot introduce a Megatron-only checkpoint field into native backend arguments."""
    args = TestMaybeApplyDumperOverrides()._make_args(dumper_enable=True)
    args.train_backend = backend
    del args.save_retain_interval

    _maybe_apply_dumper_overrides(args)

    assert args.save is None
    assert args.save_interval is None
    assert args.num_rollout == 1
    assert ("save_retain_interval" in vars(args)) is (backend == "megatron")
    if backend == "megatron":
        assert args.save_retain_interval is None


def test_checkpoint_decay_rejects_megatron_save_retain_interval() -> None:
    """Megatron's retention deletes on its own schedule, so the steps decay keeps or pins would not survive it."""
    decay_args = ["--save", "/checkpoints/run", "--save-interval", "20"]
    decay_args += ["--keep-recent-checkpoints", "2", "--keep-checkpoint-every", "40"]

    miles_validate_args(_parse_megatron_args(decay_args))
    with pytest.raises(AssertionError, match="cannot be combined with --save-retain-interval"):
        miles_validate_args(_parse_megatron_args(decay_args + ["--save-retain-interval", "20"]))


def test_session_server_auth_requires_session_server_and_token_file_enables_it() -> None:
    """Auth flags must fail fast without --use-session-server, and a token file enables auth on its own."""
    with pytest.raises(ValueError, match="--session-server-auth requires --use-session-server"):
        miles_validate_args(_parse_megatron_args(["--session-server-auth"]))
    with pytest.raises(ValueError, match="--session-server-auth requires --use-session-server"):
        miles_validate_args(_parse_megatron_args(["--session-server-auth-token-file", "/run/secrets/token"]))

    args = _parse_megatron_args(
        [
            "--use-session-server",
            "--hf-checkpoint",
            "/fake/model",
            "--session-server-auth-token-file",
            "/run/secrets/token",
        ]
    )
    miles_validate_args(args)
    assert args.session_server_auth is True


def test_async_save_without_the_persistent_worker_is_refused() -> None:
    """Megatron would silently turn async saving off, making every save block training."""
    with pytest.raises(ValueError, match="--async-save requires --use-persistent-ckpt-worker"):
        parse_megatron_test_config("--save", "/checkpoints/run", "--async-save")


@pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
@pytest.mark.parametrize("detach_heads", [True, False])
def test_native_backends_own_the_mtp_detach_heads_argument(
    monkeypatch: pytest.MonkeyPatch, backend: str, detach_heads: bool
) -> None:
    """Native backend parsing preserves the MTP option without an unowned argument error."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    argv = [
        "test",
        "--train-backend",
        backend,
        "--rollout-batch-size",
        "2",
        "--num-rollout",
        "1",
        "--actor-num-gpus-per-node",
        "1",
        "--micro-batch-size",
        "1",
        "--rollout-max-response-len",
        "1024",
    ]
    if not detach_heads:
        argv.append("--no-mtp-detach-heads")
    monkeypatch.setattr(sys, "argv", argv)

    args, _ = parse_args_and_get_parser()

    native_args = args.raw_fsdp if backend == "fsdp" else args.raw_torchtitan
    assert native_args is not None
    assert native_args.mtp_detach_heads is detach_heads
    assert "mtp_detach_heads" not in args.model_fields


_V4_MILES_ARGS = ["--spec", DSV4_SPEC_MODULE, "get_dsv4_spec", "--dsv4-impl", "miles"]


@pytest.mark.parametrize("packing", [["--micro-batch-size", "2"], DYNAMIC_BATCH_ARGS])
def test_v4_rollout_indexer_replay_rejects_packed_thd(packing):
    argv = [*_V4_MILES_ARGS, "--qkv-format", "thd"]
    parse_megatron_test_config(*argv, *packing, "--use-indexer-replay")
    with pytest.raises(AssertionError, match="DeepSeek-V4 rollout indexer replay"):
        parse_megatron_test_config(*argv, *packing, "--use-rollout-indexer-replay")


def test_v4_rollout_indexer_replay_uses_final_batch_size(tmp_path):
    config = tmp_path / "override.yaml"
    argv = [*_V4_MILES_ARGS, "--use-rollout-indexer-replay", "--custom-config-path", str(config)]
    config.write_text("micro_batch_size: 2\n")
    with pytest.raises(AssertionError, match="DeepSeek-V4 rollout indexer replay"):
        parse_megatron_test_config(*argv, "--qkv-format", "thd")
    parse_megatron_test_config(*argv, "--qkv-format", "bshd")
    config.write_text("micro_batch_size: 1\n")
    parse_megatron_test_config(*argv, "--qkv-format", "thd", "--micro-batch-size", "2")


def test_v4_rollout_indexer_replay_checks_trainer_spec(tmp_path):
    trainer = {"model_id": "solo", "overrides": {"spec": [DSV4_SPEC_MODULE, "get_dsv4_spec"]}}
    config = write_megatron_config_trainers(tmp_path, [trainer])
    argv = ["--megatron-config", config, "--dsv4-impl", "miles", "--qkv-format", "thd"]
    with pytest.raises(AssertionError, match="DeepSeek-V4 rollout indexer replay"):
        parse_megatron_test_config(*argv, "--micro-batch-size", "2", "--use-rollout-indexer-replay")


def _dsv41_thd_args(**overrides) -> SimpleNamespace:
    args = dict(
        model_name="deepseekv41",
        context_parallel_size=1,
        allgather_cp=True,
        qkv_format="thd",
        use_dynamic_batch_size=False,
        micro_batch_size=1,
        use_indexer_replay=False,
        use_rollout_indexer_replay=False,
    )
    return SimpleNamespace(**(args | overrides))


@pytest.mark.parametrize("flag", ["use_indexer_replay", "use_rollout_indexer_replay"])
@pytest.mark.parametrize("use_dynamic_batch_size,micro_batch_size", [(True, 1), (False, 2)])
def test_hf_validate_args_rejects_indexer_replay_on_packed_thd_for_deepseek_v41(
    flag, use_dynamic_batch_size, micro_batch_size
) -> None:
    # One replay entry covers a micro-batch's rows, while the DeepSeek-V4.1 attention selects each packed sample on
    # its own.
    hf_config = SimpleNamespace(model_type="deepseek_v41")
    args = _dsv41_thd_args(use_dynamic_batch_size=use_dynamic_batch_size, micro_batch_size=micro_batch_size)
    hf_validate_args(args, hf_config)
    setattr(args, flag, True)
    with pytest.raises(AssertionError, match="indexer replay cannot run on packed samples"):
        hf_validate_args(args, hf_config)
    args.use_dynamic_batch_size, args.micro_batch_size = False, 1
    hf_validate_args(args, hf_config)
    args.qkv_format, args.use_dynamic_batch_size = "bshd", True
    hf_validate_args(args, hf_config)


@pytest.mark.parametrize(
    ("num_layers", "dsa_layers", "expected_streams"),
    [
        (4, [4], 1),
        (4, [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93], 1),
        (93, [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93], 24),
    ],
)
def test_resolve_dsa_indexer_args_sizes_kimi_k31_streams(num_layers, dsa_layers, expected_streams) -> None:
    from miles.utils.arguments import _resolve_dsa_indexer_args

    hf_config = SimpleNamespace(
        model_type="kimi_k31",
        text_config=SimpleNamespace(
            num_hidden_layers=num_layers,
            dsa_config={"dsa_layers": dsa_layers, "index_topk": 2048},
        ),
    )
    args = SimpleNamespace(
        indexer_rope_interleave=True,
        rollout_indexer_topk_num_streams=None,
        rollout_indexer_topk_width=None,
    )
    _resolve_dsa_indexer_args(args, hf_config)
    assert args.indexer_rope_interleave is False
    assert args.rollout_indexer_topk_num_streams == expected_streams
    assert args.rollout_indexer_topk_width == 2048


def test_rollout_indexer_replay_under_cp_rejects_non_megatron_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    argv = [
        "test",
        "--train-backend",
        "torchtitan",
        "--rollout-batch-size",
        "2",
        "--num-rollout",
        "1",
        "--actor-num-gpus-per-node",
        "2",
        "--rollout-max-response-len",
        "1024",
        "--context-parallel-size",
        "2",
        "--use-rollout-indexer-replay",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(AssertionError, match="Megatron zigzag CP"):
        parse_args_and_get_parser()


class TestLoRATypeResolution:
    """--lora-type defaults to what each backend trains: native gives every HF projection its own lora_A."""

    @pytest.fixture(autouse=True)
    def _no_bridge(self, monkeypatch):
        monkeypatch.setattr(
            "miles.backends.megatron_utils.lora.target_modules.check_fused_lora_selection", lambda *a, **k: None
        )

    def _parse(self, tmp_path, extra):
        from transformers import Qwen3Config

        Qwen3Config(num_hidden_layers=1).save_pretrained(tmp_path)
        args = get_megatron_arg_parser().parse_args(
            ["--lora-rank", "8", "--target-modules", "q_proj", "--hf-checkpoint", str(tmp_path), "--num-rollout", "1"]
            + extra
            + REQUIRED_ARGS
        )
        miles_validate_args(args)
        return args

    @pytest.mark.parametrize("mode,lora_type", [("raw", "canonical_lora"), ("bridge", "lora")])
    def test_default_follows_the_backend(self, tmp_path, mode, lora_type):
        assert self._parse(tmp_path, ["--megatron-to-hf-mode", mode]).lora_type == lora_type

    def test_native_refuses_shared_a_lora(self, tmp_path):
        from miles.utils.lora.arguments import validate_lora_args_after_megatron

        args = self._parse(tmp_path, ["--megatron-to-hf-mode", "raw", "--lora-type", "lora"])
        with pytest.raises(AssertionError, match="--lora-type lora shares one lora_A"):
            validate_lora_args_after_megatron(args)


def _compile_warmup_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        train_backend="torchtitan",
        use_dynamic_batch_size=True,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
    )
    return SimpleNamespace(**{**parser_defaults(), **defaults, **overrides})


class TestWeightUpdateCheckOnTrainedLoad:
    """The engines compare the first weight sync with the HF weights they load, which a trained checkpoint is not."""

    @staticmethod
    def _trainer(model_id: str | None = None) -> MegatronTrainerConfig:
        return MegatronTrainerConfig(
            trainer_id=model_id or "actor", model_id=model_id, role="actor", actor_index=0, overrides={}
        )

    @staticmethod
    def _args(load: Path | None, **overrides) -> SimpleNamespace:
        defaults = dict(
            check_weight_update_equal=True,
            requested_load=None if load is None else str(load),
            ckpt_step=None,
            lora_rank=0,
            lora_adapter_path=None,
            lora_train_only=False,
            lora_sync_sends_base=True,
        )
        return SimpleNamespace(**(defaults | overrides))

    def _check_enabled_after(
        self, load: Path | None, *, trainers: list[MegatronTrainerConfig], ckpt_step=None
    ) -> bool:
        args = self._args(load, ckpt_step=ckpt_step)
        _disable_weight_update_check_on_trained_load(args, trainers=trainers)
        return args.check_weight_update_equal

    @pytest.mark.parametrize("tracker", [None, "release"])
    def test_a_trainer_starting_from_hf_weights_keeps_the_check(self, tmp_path: Path, tracker: str | None):
        """No checkpoint yet, or a converted HF checkpoint, still loads the weights the engines hold."""
        if tracker is not None:
            (tmp_path / "latest_checkpointed_iteration.txt").write_text(tracker)

        assert self._check_enabled_after(tmp_path, trainers=[self._trainer()])
        assert self._check_enabled_after(None, trainers=[self._trainer()])

    @pytest.mark.parametrize("ckpt_step", [None, 0])
    def test_a_trainer_loading_a_training_checkpoint_turns_the_check_off(self, tmp_path: Path, ckpt_step):
        if ckpt_step is None:
            (tmp_path / "latest_checkpointed_iteration.txt").write_text("1")
        else:
            (tmp_path / f"iter_{ckpt_step:07d}").mkdir()

        assert not self._check_enabled_after(tmp_path, trainers=[self._trainer()], ckpt_step=ckpt_step)

    def test_one_resumed_policy_turns_the_check_off_for_the_run(self, tmp_path: Path):
        """The engines snapshot and scramble at startup, before any trainer restores, so the flag is run-wide."""
        resumed = tmp_path / "trainers" / "b"
        resumed.mkdir(parents=True)
        (resumed / "latest_checkpointed_iteration.txt").write_text("7")

        assert self._check_enabled_after(tmp_path, trainers=[self._trainer("a")])
        assert not self._check_enabled_after(tmp_path, trainers=[self._trainer("a"), self._trainer("b")])

    def test_a_colocated_lora_sync_stops_resending_the_base_once_the_check_is_off(self, tmp_path: Path):
        """The check made every sync rewrite the frozen base; without it the engines keep their own copy."""
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("1")
        args = self._args(tmp_path, lora_rank=8, colocate=True, offload_rollout=True, lora_base_cpu_backup=True)

        _disable_weight_update_check_on_trained_load(args, trainers=[self._trainer()])

        assert not args.lora_sync_sends_base

    @pytest.mark.parametrize("step", [0, 25])
    def test_a_torchtitan_checkpoint_turns_the_check_off(self, tmp_path: Path, step: int):
        step_dir = tmp_path / "torchtitan" / "actor" / "checkpoint" / f"step-{step}"
        step_dir.mkdir(parents=True)
        (step_dir / ".metadata").touch()

        assert not self._check_enabled_after(tmp_path, trainers=[self._trainer()])

    def test_a_torchtitan_incomplete_or_non_actor_step_keeps_the_check(self, tmp_path: Path):
        """DCP writes .metadata last, so a partial step dir or a ref dir is not a resumable actor checkpoint."""
        (tmp_path / "torchtitan" / "actor" / "checkpoint" / "step-25").mkdir(parents=True)
        (tmp_path / "torchtitan" / "actor" / "checkpoint" / "step-tmp").mkdir(parents=True)
        (tmp_path / "torchtitan" / "actor" / "checkpoint" / "step-tmp" / ".metadata").touch()
        ref_step = tmp_path / "torchtitan" / "ref" / "checkpoint" / "step-1"
        ref_step.mkdir(parents=True)
        (ref_step / ".metadata").touch()

        assert self._check_enabled_after(tmp_path, trainers=[self._trainer()])

    def test_a_torchtitan_parse_path_turns_the_check_off_for_inplace_and_checkpoint_service_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(torch, "__version__", "2.14.0")  # the backend's floor; CI's torch is older

        def parse(load_dir: Path, extra: list[str] | None = None):
            argv = [
                "test",
                "--train-backend",
                "torchtitan",
                "--rollout-batch-size",
                "2",
                "--num-rollout",
                "1",
                "--actor-num-gpus-per-node",
                "1",
                "--rollout-max-response-len",
                "1024",
                "--check-weight-update-equal",
                "--load",
                str(load_dir),
                *(extra or []),
            ]
            monkeypatch.setattr(sys, "argv", argv)
            args, _ = parse_args_and_get_parser()
            return args

        inplace = tmp_path / "inplace"
        assert parse(inplace).check_weight_update_equal

        step_dir = inplace / "torchtitan" / "actor" / "checkpoint" / "step-25"
        step_dir.mkdir(parents=True)
        (step_dir / ".metadata").touch()
        assert not parse(inplace).check_weight_update_equal

        # With the checkpoint service, prepare_checkpointer_args resolves --load to the committed attempt dir
        # before requested_load is captured, so the same check disables the equality check on resume.
        svc_root = tmp_path / "svc"
        attempt = svc_root / "step_000000025" / "run-000"
        svc_step = attempt / "torchtitan" / "actor" / "checkpoint" / "step-25"
        svc_step.mkdir(parents=True)
        (svc_step / ".metadata").touch()
        commit_step(svc_root, step=25, attempt="run-000", run_uuid="run", parts=["rollout", "actor"], files={})

        plugin_args = [
            "--save",
            str(svc_root),
            "--custom-checkpointer-path",
            "miles.utils.checkpoint_service.plugin.create_checkpointer",
        ]
        assert not parse(svc_root, extra=plugin_args).check_weight_update_equal


class TestValidateCompileWarmup:
    def test_the_torchtitan_parse_path_reads_every_argument_it_checks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch, "__version__", "2.14.0")  # the backend's floor; CI's torch is older
        argv = ["test", "--train-backend", "torchtitan", "--rollout-batch-size", "2", "--num-rollout", "1"]
        argv += ["--actor-num-gpus-per-node", "1", "--rollout-max-response-len", "1024"]
        argv += ["--use-dynamic-batch-size", "--max-tokens-per-gpu", "4096", "--compile-warmup"]
        monkeypatch.setattr(sys, "argv", argv)

        args, _ = parse_args_and_get_parser()

        assert args.compile_warmup

    @pytest.mark.parametrize(
        ("overrides", "flag"),
        [
            ({"train_backend": "fsdp"}, "--train-backend torchtitan"),
            ({"use_dynamic_batch_size": False}, "--use-dynamic-batch-size"),
            ({"colocate": True}, "--colocate"),
            ({"pipeline_model_parallel_size": 2}, "--pipeline-model-parallel-size"),
            ({"multimodal_token_space_processing": True}, "--multimodal-token-space-processing"),
            ({"use_critic": True}, "--use-critic"),
            ({"custom_convert_samples_to_train_data_path": "x.py"}, "--custom-convert-samples-to-train-data-path"),
            ({"custom_reward_post_process_path": "x.py"}, "--custom-reward-post-process-path"),
            ({"use_routing_replay": True}, "--use-routing-replay without --use-rollout-routing-replay"),
        ],
    )
    def test_a_run_the_synthetic_batch_cannot_mirror_is_refused(self, overrides: dict, flag: str) -> None:
        validate_compile_warmup(_compile_warmup_args())

        with pytest.raises(ValueError, match=re.escape(flag)):
            validate_compile_warmup(_compile_warmup_args(**overrides))

    def test_rollout_routing_replay_is_accepted(self) -> None:
        """The warmup shard carries routing rows, so its steps compile the replay programs."""
        validate_compile_warmup(_compile_warmup_args(use_rollout_routing_replay=True, use_routing_replay=True))


class TestMultimodalTokenSpaceProcessingArgs:
    """The trainer rebuilds the rollout engines' media features, so it must reject settings it cannot follow."""

    _SUPPORTED = {
        "enable_token_space_processor": True,
        "rl_on_policy_target": None,
        "true_on_policy_contract": None,
        "decrypted_config_file": None,
        "tokenizer_path": None,
        "tokenizer_mode": "auto",
        "tokenizer_backend": "huggingface",
        "revision": None,
        "model_config_parser": "auto",
        "json_model_override_args": "{}",
        "image_processor_backend": "auto",
        "mm_process_config": None,
        "token_space_preprocess_cache_dir": None,
        "mm_attention_backend": None,
    }

    @pytest.mark.parametrize(
        ("engine_overrides", "external_engines", "match"),
        [
            ({"enable_token_space_processor": False}, None, "--sglang-enable-token-space-processor"),
            ({}, ["10.0.0.1:30000"], "external engines"),
            ({"rl_on_policy_target": "fsdp"}, None, "--sglang-rl-on-policy-target"),
            ({"true_on_policy_contract": "qwen3_dense_v1"}, None, "--sglang-true-on-policy-contract"),
            ({"decrypted_config_file": "/ckpt/override.json"}, None, "--sglang-decrypted-config-file"),
            ({"mm_attention_backend": "triton_attn"}, None, "--sglang-mm-attention-backend"),
        ],
    )
    def test_settings_the_trainer_cannot_follow_are_rejected(self, engine_overrides, external_engines, match):
        args = SimpleNamespace(
            multimodal_token_space_processing=True,
            inline_media=False,
            rollout_external_engine_addrs=external_engines,
            trainer_mm_processor_worker_num=1,
            trainer_mm_io_worker_num=0,
            hf_checkpoint="/ckpt",
            train_backend="megatron",
        )
        sglang = make_sglang_config(**{**self._SUPPORTED, **engine_overrides})

        with pytest.raises(ValueError, match=match):
            _check_multimodal_token_space_processing_args(args, sglang=sglang)

    def test_a_trainer_that_never_consumes_the_rebuilt_features_is_rejected(self):
        """torchtitan has no consumer of multimodal_train_inputs, so it would train on placeholder tokens alone."""
        args = SimpleNamespace(
            multimodal_token_space_processing=True,
            inline_media=False,
            rollout_external_engine_addrs=None,
            hf_checkpoint="/ckpt",
            train_backend="torchtitan",
        )

        with pytest.raises(ValueError, match="Megatron and FSDP backends only"):
            _check_multimodal_token_space_processing_args(args, sglang=make_sglang_config(**self._SUPPORTED))

    @pytest.mark.parametrize("train_backend", ["megatron", "fsdp"])
    def test_supported_settings_pass(self, train_backend):
        args = SimpleNamespace(
            multimodal_token_space_processing=True,
            inline_media=False,
            rollout_external_engine_addrs=None,
            trainer_mm_processor_worker_num=1,
            trainer_mm_io_worker_num=0,
            hf_checkpoint="/ckpt",
            train_backend=train_backend,
        )

        _check_multimodal_token_space_processing_args(args, sglang=make_sglang_config(**self._SUPPORTED))

    @pytest.mark.parametrize(
        ("token_space", "shared_media_dir", "match"),
        [(False, None, "set --multimodal-token-space-processing"), (True, "/shared", "are alternatives")],
    )
    def test_inline_media_needs_token_space_and_no_shared_dir(self, token_space, shared_media_dir, match):
        args = SimpleNamespace(
            multimodal_token_space_processing=token_space,
            inline_media=True,
            shared_media_dir=shared_media_dir,
            rollout_external_engine_addrs=None,
            trainer_mm_processor_worker_num=1,
            trainer_mm_io_worker_num=0,
            hf_checkpoint="/ckpt",
            train_backend="megatron",
        )

        with pytest.raises(ValueError, match=match):
            _check_multimodal_token_space_processing_args(args, sglang=make_sglang_config(**self._SUPPORTED))

    def test_inline_media_with_token_space_passes(self):
        args = SimpleNamespace(
            multimodal_token_space_processing=True,
            inline_media=True,
            shared_media_dir=None,
            rollout_external_engine_addrs=None,
            trainer_mm_processor_worker_num=1,
            trainer_mm_io_worker_num=0,
            hf_checkpoint="/ckpt",
            train_backend="megatron",
        )

        _check_multimodal_token_space_processing_args(args, sglang=make_sglang_config(**self._SUPPORTED))

    def test_a_frozen_model_may_use_its_own_processor_settings_without_token_space(self):
        """A reward model with another tokenizer and token space off neither fails the check nor leaks into the
        processor the trainer builds for the actor engines' samples."""
        args = SimpleNamespace(
            multimodal_token_space_processing=True,
            inline_media=False,
            rollout_external_engine_addrs=None,
            trainer_mm_processor_worker_num=1,
            trainer_mm_io_worker_num=0,
            hf_checkpoint="/ckpt",
            train_backend="megatron",
        )
        actor_group = ServerGroupConfig(
            worker_type=WorkerType.REGULAR,
            num_gpus_per_engine=1,
            pp_size=1,
            needs_offload=False,
            overrides={"model_path": "/ckpt"},
        )
        reward_group = ServerGroupConfig(
            worker_type=WorkerType.REGULAR,
            num_gpus_per_engine=1,
            pp_size=1,
            needs_offload=False,
            overrides={
                "model_path": "/reward",
                "tokenizer_path": "/reward-tokenizer",
                "json_model_override_args": '{"num_hidden_layers": 2}',
                "enable_token_space_processor": False,
            },
        )
        sglang = SglangConfig(
            models=[
                ModelConfig(name="actor", model_path=None, server_groups=[actor_group], update_weights=True),
                ModelConfig(name="reward", model_path="/reward", server_groups=[reward_group], update_weights=False),
            ],
            base_args=self._SUPPORTED,
        )

        _check_multimodal_token_space_processing_args(args, sglang=sglang)
        rollout_engine_args = RolloutEngineProcessorArgs.from_sglang_config(sglang, hf_checkpoint="/ckpt")

        assert (rollout_engine_args.model_path, rollout_engine_args.tokenizer_path) == ("/ckpt", "/ckpt")
        assert rollout_engine_args.model_override_args_json == "{}"

    def test_engine_groups_that_disagree_on_a_processor_setting_are_rejected_at_startup(self):
        """The trainer builds one processor, so two engine groups with different settings cannot both be mirrored."""
        args = SimpleNamespace(
            multimodal_token_space_processing=True,
            inline_media=False,
            rollout_external_engine_addrs=None,
            trainer_mm_processor_worker_num=1,
            trainer_mm_io_worker_num=0,
            hf_checkpoint="/ckpt",
            train_backend="megatron",
        )
        groups = [
            ServerGroupConfig(
                worker_type=WorkerType.REGULAR,
                num_gpus_per_engine=1,
                pp_size=1,
                needs_offload=False,
                overrides={"model_path": "/ckpt", "image_processor_backend": backend},
            )
            for backend in ("pil", "auto")
        ]
        actor = ModelConfig(name="actor", model_path=None, server_groups=groups, update_weights=True)

        with pytest.raises(AssertionError, match="Field 'image_processor_backend' differs"):
            _check_multimodal_token_space_processing_args(
                args, sglang=SglangConfig(models=[actor], base_args=self._SUPPORTED)
            )


class TestNonGpuWholeHostArgValidation:
    """Whole-host non-GPU topology checks run at parse time for disk-delta so invalid runs fail before Ray starts."""

    @staticmethod
    def _torchtitan_argv(tmp_path: Path, *extra: str, mode: str = "disk-delta") -> list[str]:
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 2}))
        mode_args = (
            [
                "--update-weight-disk-dir",
                str(tmp_path / "shared"),
                "--update-weight-local-checkpoint-dir",
                str(tmp_path / "local"),
            ]
            if mode == "disk-delta"
            else []
        )
        return [
            "test",
            "--train-backend",
            "torchtitan",
            "--hf-checkpoint",
            str(tmp_path),
            "--rollout-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
            "--seq-length",
            "4096",
            "--update-weight-transfer-mode",
            mode,
            *mode_args,
            *extra,
        ]

    @pytest.mark.parametrize(
        ("rollout_num_gpus", "yaml_body"),
        [
            ("8", None),
            (
                "16",
                "sglang:\n"
                "  - name: default\n"
                "    server_groups:\n"
                "      - worker_type: placeholder\n"
                "        num_gpus: 8\n"
                "        num_gpus_per_engine: 4\n"
                "      - worker_type: regular\n"
                "        num_gpus: 8\n"
                "        num_gpus_per_engine: 8\n",
            ),
        ],
    )
    def test_full_parse_accepts_valid_tpu_disk_delta_whole_host_layouts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rollout_num_gpus: str, yaml_body: str | None
    ) -> None:
        extra = [
            "--actor-num-nodes",
            "1",
            "--actor-num-gpus-per-node",
            "8",
            "--num-gpus-per-node",
            "8",
            "--rollout-num-gpus",
            rollout_num_gpus,
            "--rollout-num-gpus-per-engine",
            "8",
        ]
        if yaml_body is not None:
            sglang_cfg = tmp_path / "sglang_valid.yaml"
            sglang_cfg.write_text(yaml_body)
            extra.extend(["--sglang-config", str(sglang_cfg)])

        monkeypatch.setattr(torch, "__version__", "2.14.0")
        monkeypatch.setattr(arguments_module.current_platform, "ray_accelerator_resource", "TPU")
        monkeypatch.setattr(sys, "argv", self._torchtitan_argv(tmp_path, *extra))

        config, _ = parse_args_and_get_parser()
        assert config.update_weight_transfer_mode == "disk-delta"
        if yaml_body is not None:
            assert config.sglang_scaling.group(model_name="default", group_index=0).num_gpus == 8
            assert config.sglang_scaling.group(model_name="default", group_index=1).gpu_offset == 8

    @pytest.mark.parametrize(
        ("extra", "yaml_body", "error_match"),
        [
            (
                [
                    "--actor-num-nodes",
                    "1",
                    "--actor-num-gpus-per-node",
                    "8",
                    "--num-gpus-per-node",
                    "8",
                    "--rollout-num-gpus",
                    "8",
                    "--rollout-num-gpus-per-engine",
                    "4",
                ],
                None,
                "Whole-slice TPU inference",
            ),
            (
                [
                    "--actor-num-nodes",
                    "1",
                    "--actor-num-gpus-per-node",
                    "8",
                    "--num-gpus-per-node",
                    "8",
                    "--rollout-num-gpus",
                    "16",
                    "--rollout-num-gpus-per-engine",
                    "8",
                ],
                "sglang:\n"
                "  - name: default\n"
                "    server_groups:\n"
                "      - worker_type: placeholder\n"
                "        num_gpus: 4\n"
                "      - worker_type: regular\n"
                "        num_gpus: 8\n"
                "        num_gpus_per_engine: 8\n"
                "      - worker_type: placeholder\n"
                "        num_gpus: 4\n",
                r"server group 'default'\[0\] \(placeholder\) slots \(num_gpus=4, gpu_offset=0\)",
            ),
        ],
    )
    def test_full_parse_rejects_invalid_tpu_disk_delta_layouts_before_ray(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        extra: list[str],
        yaml_body: str | None,
        error_match: str,
    ) -> None:
        args = list(extra)
        if yaml_body is not None:
            sglang_cfg = tmp_path / "sglang_unaligned.yaml"
            sglang_cfg.write_text(yaml_body)
            args.extend(["--sglang-config", str(sglang_cfg)])

        monkeypatch.setattr(torch, "__version__", "2.14.0")
        monkeypatch.setattr(arguments_module.current_platform, "ray_accelerator_resource", "TPU")
        monkeypatch.setattr(sys, "argv", self._torchtitan_argv(tmp_path, *args))

        with pytest.raises(ValueError, match=error_match):
            parse_args_and_get_parser()

    def test_full_parse_skips_whole_host_checks_for_gpu_and_tpu_ici(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(torch, "__version__", "2.14.0")
        # On GPU, sub-slice disk-delta engines remain allowed.
        monkeypatch.setattr(arguments_module.current_platform, "ray_accelerator_resource", "GPU")
        monkeypatch.setattr(
            sys,
            "argv",
            self._torchtitan_argv(
                tmp_path,
                "--actor-num-nodes",
                "1",
                "--actor-num-gpus-per-node",
                "8",
                "--num-gpus-per-node",
                "8",
                "--rollout-num-gpus",
                "8",
                "--rollout-num-gpus-per-engine",
                "4",
            ),
        )
        config, _ = parse_args_and_get_parser()
        assert config.rollout_num_gpus_per_engine == 4

        # On TPU with ICI shared-slice, sub-slice engines remain allowed.
        monkeypatch.setattr(arguments_module.current_platform, "ray_accelerator_resource", "TPU")
        monkeypatch.setattr(
            sys,
            "argv",
            self._torchtitan_argv(
                tmp_path,
                "--actor-num-nodes",
                "1",
                "--actor-num-gpus-per-node",
                "4",
                "--num-gpus-per-node",
                "4",
                "--rollout-num-gpus",
                "4",
                "--rollout-num-gpus-per-engine",
                "2",
                "--custom-weight-transfer-protocol-path",
                "test_plugins.CustomProtocol",
                mode="custom",
            ),
        )
        with function_registry.temporary("test_plugins.CustomProtocol", UpdateWeightFromDistributed):
            custom_config, _ = parse_args_and_get_parser()
        assert custom_config.update_weight_transfer_mode == "custom"


class _UndeclaredProtocol(UpdateWeightFromDistributed):
    supports_pd = False


class TestPdWeightUpdateValidation:
    """Weight updates of prefill and decode engines: the protocol declares support, and the pause must be in place."""

    PD = (WorkerType.PREFILL, WorkerType.DECODE)
    IN_PLACE = ["--pause-generation-mode", "in_place"]

    @staticmethod
    def _parse(tmp_path: Path, *extra: str, frozen_pd: bool = False):
        pd_groups = (
            "      - {worker_type: prefill, num_gpus: 1, num_gpus_per_engine: 1}\n"
            "      - {worker_type: decode, num_gpus: 1, num_gpus_per_engine: 1}\n"
        )
        models = "sglang:\n"
        if frozen_pd:
            models += "  - name: default\n    server_groups:\n      - {worker_type: regular, num_gpus: 1, num_gpus_per_engine: 1}\n"
            models += f"  - name: reward\n    model_path: /frozen\n    update_weights: false\n    server_groups:\n{pd_groups}"
        else:
            models += f"  - name: default\n    server_groups:\n{pd_groups}"
        config = tmp_path / "engines.yaml"
        config.write_text(models)
        return parse_megatron_test_config(
            "--rollout-num-gpus", "3" if frozen_pd else "2", "--rollout-num-gpus-per-engine", "1",
            "--sglang-config", str(config), *extra,
        )  # fmt: skip

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            (["--update-weight-transfer-mode", "p2p", *IN_PLACE], "UpdateWeightP2P .* does not support"),
            (["--update-weight-transfer-mode", "broadcast"], "--pause-generation-mode in_place"),
        ],
        ids=["protocol", "pause_mode"],
    )
    def test_startup_checks_the_server_groups_of_the_updated_model(self, tmp_path, options, message):
        with pytest.raises(AssertionError, match=message):
            self._parse(tmp_path, *options)

    def test_startup_accepts_a_supported_update_and_ignores_a_frozen_pd_model(self, tmp_path):
        self._parse(tmp_path, "--update-weight-transfer-mode", "broadcast_packed", *self.IN_PLACE)
        self._parse(tmp_path, "--update-weight-transfer-mode", "p2p", frozen_pd=True)

    @pytest.mark.parametrize("topology", [["--prefill-num-servers", "1"], ["--rollout-external-router-pd"]])
    def test_every_way_to_configure_pd_is_checked(self, topology):
        gpus = ["--rollout-num-gpus", "2", "--rollout-num-gpus-per-engine", "1"]
        engines = EXTERNAL_ARGS if topology == ["--rollout-external-router-pd"] else gpus
        with pytest.raises(AssertionError, match="--pause-generation-mode in_place"):
            parse_megatron_test_config(*engines, *topology)

    def test_external_pd_engines_are_checked_unless_multi_lora_keeps_their_base_frozen(self):
        args = self._args(
            deploy_component="all", rollout_external_router_pd=True, pause_generation_mode="retract", multi_lora=True
        )
        sglang = SimpleNamespace(weight_receiver_types=set())
        arguments_module._check_pd_weight_update_args(args, sglang=sglang)

        args.multi_lora = False
        with pytest.raises(AssertionError, match="--pause-generation-mode in_place"):
            arguments_module._check_pd_weight_update_args(args, sglang=sglang)

    @staticmethod
    def _args(**overrides) -> argparse.Namespace:
        values = dict(
            colocate=False,
            custom_weight_transfer_protocol_path=None,
            debug_rollout_only=False,
            debug_skip_weight_update=False,
            debug_train_only=False,
            pause_generation_mode="in_place",
            update_weight_transfer_mode="broadcast",
        )
        return argparse.Namespace(**(values | overrides))

    @pytest.mark.parametrize("mode", ["p2p", "disk-delta", "http-lora"])
    def test_a_built_in_mode_that_does_not_declare_pd_is_rejected(self, mode):
        args = self._args(update_weight_transfer_mode=mode, http_lora_ship="tensors")
        with pytest.raises(AssertionError, match="does not support prefill-decode disaggregation"):
            check_pd_weight_update(args, self.PD)

    def test_a_custom_protocol_is_accepted_only_if_it_declares_pd(self):
        args = self._args(update_weight_transfer_mode="custom", custom_weight_transfer_protocol_path="test.protocol")
        with function_registry.temporary("test.protocol", UpdateWeightFromDistributed):
            check_pd_weight_update(args, self.PD)
        with function_registry.temporary("test.protocol", _UndeclaredProtocol):
            with pytest.raises(AssertionError, match="declares supports_pd = True"):
                check_pd_weight_update(args, self.PD)

    def test_colocated_runs_are_judged_by_cuda_ipc_not_by_the_unused_mode(self):
        check_pd_weight_update(self._args(colocate=True, update_weight_transfer_mode="p2p"), self.PD)

    @pytest.mark.parametrize("mode", ["retract", "abort"])
    def test_the_pause_mode_matters_only_when_weights_are_updated(self, mode):
        with pytest.raises(AssertionError, match="--pause-generation-mode in_place"):
            check_pd_weight_update(self._args(pause_generation_mode=mode), self.PD)
        check_pd_weight_update(self._args(pause_generation_mode=mode, debug_skip_weight_update=True), self.PD)

    @pytest.mark.parametrize("flag", ["debug_rollout_only", "debug_train_only"])
    def test_runs_that_send_no_weights_are_not_checked(self, flag):
        check_pd_weight_update(self._args(update_weight_transfer_mode="disk-delta", **{flag: True}), self.PD)

    def test_an_inference_only_deployment_ignores_its_unused_transfer_options(self, tmp_path):
        args = self._args(
            deploy_component="inference", rollout_external_router_pd=False, pause_generation_mode="retract"
        )
        sglang = SimpleNamespace(weight_receiver_types=set(self.PD))
        arguments_module._check_pd_weight_update_args(args, sglang=sglang)


class TestPerEngineStartupChecks:
    """Server groups may override a setting, so a startup check looks at every group that receives the weights."""

    @pytest.fixture(autouse=True)
    def _platform_reports_prefill_versions(self, monkeypatch):
        monkeypatch.setattr(arguments_module.current_platform, "prefill_weight_versions", True)

    @staticmethod
    def _sglang(prefill: dict | None = None, decode: dict | None = None, **base: object) -> SglangConfig:
        groups = [
            ServerGroupConfig(
                worker_type=worker_type,
                num_gpus_per_engine=1,
                pp_size=1,
                needs_offload=False,
                overrides=overrides or {},
            )
            for worker_type, overrides in [(WorkerType.PREFILL, prefill), (WorkerType.DECODE, decode)]
        ]
        model = ModelConfig(name="default", model_path=None, server_groups=groups, update_weights=True)
        return SglangConfig(models=[model], base_args=base)

    @staticmethod
    def _two_engine_argv(tmp_path: Path, models: list[dict]) -> list[str]:
        config_path = tmp_path / "sglang.yaml"
        config_path.write_text(json.dumps({"sglang": models}))
        return ["--sglang-config", str(config_path), "--rollout-num-gpus", "2", "--rollout-num-gpus-per-engine", "1"]

    @pytest.mark.parametrize("dummy", ["prefill", "decode"])
    def test_a_replay_refuses_dummy_weights_in_any_group(self, monkeypatch, dummy):
        monkeypatch.delenv("MILES_SGLANG_DUMMY_LOAD", raising=False)
        args = argparse.Namespace(check_weight_update_replay_dir="/tmp/replay")
        check = arguments_module._check_weight_update_replay_load_format
        check(args, sglang=self._sglang(decode={"load_format": "safetensors"}, load_format="auto"))
        with pytest.raises(ValueError, match="dummy"):
            check(args, sglang=self._sglang(**{dummy: {"load_format": "dummy"}}, load_format="auto"))

    @staticmethod
    def _require_prefill_versions(sglang: SglangConfig, **overrides: object) -> bool:
        values = dict(debug_rollout_only=False, debug_skip_weight_update=False, lora_rank=0, lora_adapter_path=None)
        args = argparse.Namespace(**(values | overrides))
        return arguments_module._resolve_require_prefill_weight_versions(args, sglang=sglang)

    @pytest.mark.parametrize("enabled", [True, False])
    def test_only_the_engines_that_run_prompts_decide_the_prefill_version_requirement(self, enabled):
        name = "enable_prefill_weight_versions"
        sglang = self._sglang(prefill={name: enabled}, decode={name: not enabled}, **{name: False})
        assert self._require_prefill_versions(sglang) is enabled

    @pytest.mark.parametrize("enabled", [True, False])
    def test_a_frozen_model_does_not_decide_the_prefill_version_requirement(self, tmp_path, enabled):
        def model(name: str, *, update_weights: bool, value: bool) -> dict:
            group = {"worker_type": "regular", "num_gpus": 1, "overrides": {"enable_prefill_weight_versions": value}}
            return {"name": name, "update_weights": update_weights, "server_groups": [group]}

        models = [
            model("default", update_weights=True, value=enabled),
            model("ref", update_weights=False, value=not enabled),
        ]
        config = parse_megatron_test_config(*self._two_engine_argv(tmp_path, models))
        assert config.require_prefill_weight_versions is enabled

    def test_prompt_engines_that_disagree_are_refused_unless_versions_are_not_checked(self):
        name = "enable_prefill_weight_versions"
        sglang = self._sglang(prefill={name: True}, **{name: False})
        [model] = sglang.models
        regular = model.server_groups[1].model_copy(update={"worker_type": WorkerType.REGULAR})
        groups = [model.server_groups[0], regular]
        mixed = sglang.model_copy(update={"models": [model.model_copy(update={"server_groups": groups})]})
        with pytest.raises(ValueError, match="must be the same for every engine that runs prompts"):
            self._require_prefill_versions(mixed)
        assert self._require_prefill_versions(mixed, lora_rank=8) is False

    def test_an_sglang_without_the_option_never_requires_prefill_versions(self):
        assert self._require_prefill_versions(self._sglang()) is False

    def test_a_platform_that_does_not_report_prefill_versions_never_requires_them(self, monkeypatch):
        monkeypatch.setattr(arguments_module.current_platform, "prefill_weight_versions", False)
        sglang = self._sglang(prefill={"enable_prefill_weight_versions": True}, enable_prefill_weight_versions=False)
        assert self._require_prefill_versions(sglang) is False
