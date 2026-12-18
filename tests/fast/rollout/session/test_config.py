from __future__ import annotations

from argparse import Namespace

import pytest
from pydantic import ValidationError
from tests.fast.fixtures.args_fixtures import sglang_router_args
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.megatron_utils.megatron_config import MegatronConfig
from miles.rollout.session.config import SessionServerConfig, compute_session_server_config
from miles.utils.output_store.config import output_store_backend_config

_ARGS_TO_CONFIG_FIELD = {
    "miles_router_timeout": "timeout",
    "hf_checkpoint": "hf_checkpoint",
    "chat_template_path": "chat_template_path",
    "tito_model": "tito_model",
    "allow_stop_token_replace": "allow_stop_token_replace",
    "allow_truncated_continuation": "allow_truncated_continuation",
    "apply_chat_template_kwargs": "apply_chat_template_kwargs",
    "use_rollout_routing_replay": "use_rollout_routing_replay",
    "use_rollout_routing_replay_forcing": "use_rollout_routing_replay_forcing",
    "use_rollout_indexer_replay": "use_rollout_indexer_replay",
    "rollout_indexer_topk_num_streams": "rollout_indexer_topk_num_streams",
    "replay_layer_splits": "replay_layer_splits",
    "use_sampling_support_replay": "use_sampling_support_replay",
    "sglang_speculative_algorithm": "sglang_speculative_algorithm",
    "num_layers": "num_layers",
    "moe_router_topk": "moe_router_topk",
    "save_debug_trajectory_data": "save_debug_trajectory_data",
    "lora_rank": "lora_rank",
    "lora_adapter_path": "lora_adapter_path",
    "lora_train_only": "lora_train_only",
    "use_session_server": "use_session_server",
    "session_server_auth_token_file": "session_server_auth_token_file",
    "session_message_matcher": "session_message_matcher",
    "pause_generation_mode": "pause_generation_mode",
    "session_sample_picker_path": "session_sample_picker_path",
    "session_sample_postprocessor_path": "session_sample_postprocessor_path",
    "rollout_top_logprobs_num": "rollout_top_logprobs_num",
    "rollout_sampling_logprobs_mode": "rollout_sampling_logprobs_mode",
    "rollout_temperature": "rollout_temperature",
    "multimodal_token_space_processing": "multimodal_token_space_processing",
    "shared_media_dir": "shared_media_dir",
    "inline_media": "inline_media",
}

_CALL_SITE_FIELDS = ("host", "port", "instance_id", "backend_url")
# Derived from several args, tested on their own below.
_DERIVED_FIELDS = ("output_store_backend_config", "session_server_auth")
_ROUTER_DERIVED_FIELDS = ("routing_key_header",)

_DISTINCT_ARGS_VALUES = dict(
    miles_router_timeout=31.5,
    hf_checkpoint="/fake/model",
    chat_template_path="/fake/chat_template.jinja",
    tito_model="tito-xyz",
    allow_stop_token_replace=True,
    allow_truncated_continuation=True,
    apply_chat_template_kwargs={"enable_thinking": True},
    use_rollout_routing_replay=True,
    use_rollout_routing_replay_forcing=True,
    use_rollout_indexer_replay=True,
    rollout_indexer_topk_num_streams=11,
    replay_layer_splits=[12, 24, 36],
    use_sampling_support_replay=True,
    sglang_speculative_algorithm="EAGLE",
    num_layers=61,
    moe_router_topk=8,
    save_debug_trajectory_data="/fake/traj",
    lora_rank=32,
    lora_adapter_path="/fake/adapters/x",
    lora_train_only=True,
    use_session_server="v2",
    session_server_auth=False,
    session_server_auth_token_file="/fake/session_token",
    session_message_matcher="fake.matcher",
    pause_generation_mode="in_place",
    session_sample_picker_path="fake.picker",
    session_sample_postprocessor_path="fake.postprocessor",
    rollout_top_logprobs_num=32,
    rollout_sampling_logprobs_mode="support",
    rollout_temperature=0.7,
    multimodal_token_space_processing=True,
    shared_media_dir="/fake/media",
    inline_media=True,
    use_output_store=False,
    **sglang_router_args("manual"),
)


def _make_args(**overrides) -> Namespace:
    values = {**_DISTINCT_ARGS_VALUES, "use_output_store": False, **overrides}
    speculative_algorithm = values.pop("sglang_speculative_algorithm")
    moe_router_topk = values.pop("moe_router_topk")
    return Namespace(
        **values,
        sglang=make_sglang_config(speculative_algorithm=speculative_algorithm),
        raw_megatron=MegatronConfig(trainers=[], base_args={"moe_router_topk": moe_router_topk}),
    )


class TestComputeSessionServerConfig:
    def test_every_config_field_has_a_known_source(self):
        """Adding a config field without extending this test's mapping must fail here."""
        covered = (
            set(_CALL_SITE_FIELDS)
            | set(_ARGS_TO_CONFIG_FIELD.values())
            | set(_DERIVED_FIELDS)
            | set(_ROUTER_DERIVED_FIELDS)
        )
        assert covered == set(SessionServerConfig.model_fields)

    def test_a_frozen_primary_serves_sessions_with_its_own_speculation_settings(self):
        args = _make_args(sglang_speculative_algorithm=None)
        primary = args.sglang.models[0]
        group = primary.server_groups[0].model_copy(update={"overrides": {"speculative_algorithm": "EAGLE"}})
        evaluation = primary.model_copy(update={"name": "eval", "update_weights": False, "server_groups": [group]})
        args.sglang = args.sglang.model_copy(update={"models": [evaluation]})

        config = compute_session_server_config(
            args, host="10.0.0.1", port=5001, instance_id="abc", backend_url="http://10.0.0.2:3000"
        )

        assert config.sglang_speculative_algorithm == "EAGLE"
        assert args.sglang.actor_speculative_algorithm() is None

    def test_call_site_fields_are_copied(self):
        """Host, port, instance id, and backend url come from the caller, not from args."""
        config = compute_session_server_config(
            _make_args(), host="10.0.0.1", port=5001, instance_id="abc", backend_url="http://10.0.0.2:3000"
        )
        assert config.host == "10.0.0.1"
        assert config.port == 5001
        assert config.instance_id == "abc"
        assert config.backend_url == "http://10.0.0.2:3000"

    @pytest.mark.parametrize("args_attr,config_field", sorted(_ARGS_TO_CONFIG_FIELD.items()))
    def test_each_args_field_is_copied(self, args_attr: str, config_field: str):
        """Every args-derived field maps one-to-one, using values no hardcoded default would produce."""
        config = compute_session_server_config(
            _make_args(), host="10.0.0.1", port=5001, instance_id="abc", backend_url="http://10.0.0.2:3000"
        )
        assert getattr(config, config_field) == _DISTINCT_ARGS_VALUES[args_attr]

    @pytest.mark.parametrize("flag_value", [True, False])
    def test_a_boolean_session_server_flag_reaches_the_config_unchanged(self, flag_value: bool):
        """A bare --use-session-server (True) and an omitted one (False) both survive the launch-time config build."""
        config = compute_session_server_config(
            _make_args(use_session_server=flag_value),
            host="10.0.0.1",
            port=5001,
            instance_id="abc",
            backend_url="http://10.0.0.2:3000",
        )
        assert config.use_session_server is flag_value

    def test_the_output_store_config_deletes_only_and_leaves_the_host_to_the_server(self):
        store_args = dict(
            use_output_store=True,
            mooncake_store_init_kwargs={"master_server_address": "10.0.0.1:50051", "local_hostname": "10.0.0.2"},
            output_store_local_buffer_size="64mb",
            mooncake_replica_num=1,
            run_uuid="abcd",
        )
        config = compute_session_server_config(
            _make_args(**store_args), host="10.0.0.1", port=5001, instance_id="abc", backend_url="http://x:1"
        )
        off = compute_session_server_config(
            _make_args(), host="10.0.0.1", port=5001, instance_id="abc", backend_url="http://x:1"
        )

        assert config.output_store_backend_config == output_store_backend_config(_make_args(**store_args))
        assert config.output_store_backend_config["local_buffer_size"] == 0
        assert config.output_store_backend_config["local_hostname"] is None
        assert off.output_store_backend_config is None

    @pytest.mark.parametrize(
        "router, policy, expected",
        [("sglang", "manual", "X-SMG-Routing-Key"), ("sglang", "round_robin", None), ("miles", "manual", None)],
        ids=["sgl-router-manual", "sgl-router-round-robin", "miles-router"],
    )
    def test_the_routing_key_header_is_set_only_when_the_router_routes_by_key(
        self, router: str, policy: str, expected: str | None, caplog: pytest.LogCaptureFixture
    ):
        """A header the router ignores would pin nothing; losing session affinity is reported, not rejected."""
        with caplog.at_level("WARNING"):
            config = compute_session_server_config(
                _make_args(router=router, sglang_router_policy=policy),
                host="10.0.0.1",
                port=5001,
                instance_id="abc",
                backend_url="http://10.0.0.2:3000",
            )
        assert config.routing_key_header == expected
        assert ("does not route by session" in caplog.text) is (expected is None)

    @pytest.mark.parametrize(
        ("flag", "token_file", "expected_auth"),
        [
            (False, None, False),
            (True, None, True),
            (False, "/run/secrets/session-token", True),
        ],
        ids=["off", "flag_only", "token_file_implies_auth"],
    )
    def test_auth_is_enabled_by_flag_or_token_file(self, flag: bool, token_file: str | None, expected_auth: bool):
        """Setting a token file enables authentication even when --session-server-auth was not passed separately."""
        config = compute_session_server_config(
            _make_args(session_server_auth=flag, session_server_auth_token_file=token_file),
            host="10.0.0.1",
            port=5001,
            instance_id="abc",
            backend_url="http://10.0.0.2:3000",
        )
        assert config.session_server_auth is expected_auth
        assert config.session_server_auth_token_file == token_file

    def test_older_args_default_rollout_temperature(self) -> None:
        """Older session inputs retain the default temperature after owner migration."""
        args = _make_args()
        del args.rollout_temperature
        config = compute_session_server_config(
            args, host="127.0.0.1", port=5001, instance_id=None, backend_url="http://127.0.0.1:3000"
        )
        assert config.rollout_temperature == 1.0


_COMPLETE_CONFIG_KWARGS = dict(
    host="127.0.0.1",
    port=5001,
    instance_id=None,
    backend_url="http://127.0.0.1:3000",
    routing_key_header=None,
    timeout=None,
    hf_checkpoint=None,
    chat_template_path=None,
    tito_model="default",
    allow_stop_token_replace=False,
    allow_truncated_continuation=False,
    apply_chat_template_kwargs=None,
    use_rollout_routing_replay=False,
    use_rollout_routing_replay_forcing=False,
    use_rollout_indexer_replay=False,
    rollout_indexer_topk_num_streams=None,
    use_sampling_support_replay=False,
    sglang_speculative_algorithm=None,
    num_layers=None,
    moe_router_topk=None,
    save_debug_trajectory_data=None,
    lora_rank=0,
    lora_adapter_path=None,
    lora_train_only=False,
    use_session_server=None,
    session_server_auth=False,
    session_server_auth_token_file=None,
    session_message_matcher="strict",
    pause_generation_mode=None,
    session_sample_picker_path=None,
    session_sample_postprocessor_path=None,
    rollout_top_logprobs_num=0,
    rollout_sampling_logprobs_mode="selected",
    rollout_temperature=1.0,
    output_store_backend_config=None,
    multimodal_token_space_processing=False,
    shared_media_dir=None,
    inline_media=False,
    replay_layer_splits=[],
)


class TestSessionServerConfig:
    def test_complete_kwargs_cover_every_field(self):
        """The per-field omission cases are only meaningful if the full kwargs validate."""
        assert set(_COMPLETE_CONFIG_KWARGS) == set(SessionServerConfig.model_fields)
        assert SessionServerConfig(**_COMPLETE_CONFIG_KWARGS).port == 5001

    def test_the_bare_session_server_flag_is_accepted(self):
        """--use-session-server written without a version arrives as True, which used to fail validation."""
        config = SessionServerConfig(**{**_COMPLETE_CONFIG_KWARGS, "use_session_server": True})

        assert config.use_session_server is True

    def test_the_omitted_session_server_flag_is_accepted(self):
        """Leaving --use-session-server off yields False, which the str-only annotation used to reject."""
        config = SessionServerConfig(**{**_COMPLETE_CONFIG_KWARGS, "use_session_server": False})

        assert config.use_session_server is False

    @pytest.mark.parametrize("version", ["v1", "v2"])
    def test_a_named_session_server_version_stays_a_string(self, version: str):
        """Widening the flag to accept booleans must not turn a named version into a bool."""
        config = SessionServerConfig(**{**_COMPLETE_CONFIG_KWARGS, "use_session_server": version})

        assert config.use_session_server == version

    @pytest.mark.parametrize("value", [3.5, ["v2"], {"version": "v2"}])
    def test_a_session_server_flag_of_another_type_is_rejected(self, value: object):
        """The flag accepts only booleans and version strings, so other types must still fail validation."""
        with pytest.raises(ValidationError):
            SessionServerConfig(**{**_COMPLETE_CONFIG_KWARGS, "use_session_server": value})

    @pytest.mark.parametrize("missing", sorted(SessionServerConfig.model_fields))
    def test_every_field_is_required(self, missing: str):
        """Omitting any single field must fail, so none can be silently defaulted."""
        kwargs = {name: value for name, value in _COMPLETE_CONFIG_KWARGS.items() if name != missing}
        with pytest.raises(ValidationError):
            SessionServerConfig(**kwargs)

    def test_unknown_field_is_rejected(self):
        """An unrecognized keyword must fail validation instead of being silently ignored."""
        with pytest.raises(ValidationError):
            SessionServerConfig(**_COMPLETE_CONFIG_KWARGS, unknown_field="whatever")

    def test_field_assignment_is_rejected(self):
        """The config is frozen, so assigning to a field after construction must fail."""
        config = SessionServerConfig(**_COMPLETE_CONFIG_KWARGS)
        with pytest.raises(ValidationError):
            config.port = 5002

    def test_token_file_without_auth_is_rejected(self):
        """A token file without auth enabled would silently run unauthenticated."""
        with pytest.raises(ValidationError, match="session_server_auth"):
            SessionServerConfig(**{**_COMPLETE_CONFIG_KWARGS, "session_server_auth_token_file": "/fake/token"})


class TestOptionalBackendRoutingMetadata:
    def test_missing_raw_router_topk_does_not_read_a_stale_flat_value(self) -> None:
        """A backend without MoE routing metadata keeps session top-k unset despite stale flat fields."""
        args = _make_args()
        args.raw_megatron = MegatronConfig(trainers=[], base_args={})
        args.moe_router_topk = 99

        config = compute_session_server_config(
            args=args, host="127.0.0.1", port=5001, instance_id=None, backend_url="http://127.0.0.1:3000"
        )

        assert config.moe_router_topk is None
