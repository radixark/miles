import json
import shlex

import pytest

from miles.utils.env_report.redaction import (
    _redact,
    redact_arg,
    redact_argv,
    redact_command,
    redact_env_vars,
    redact_server_info,
)
from miles.utils.workers.env_vars import HOSTED_LAYOUT_ENV_VAR, WORKER_METADATA_ENV_VAR


class TestRedactArgv:
    def test_hides_the_value_of_a_secret_flag(self) -> None:
        """A hashed wandb_key in args is pointless while the same key sits in argv verbatim."""
        argv = redact_argv(["train.py", "--wandb-key", "s3cret", "--reward-key", "reward"])
        assert "s3cret" not in argv
        assert argv[:2] == ["train.py", "--wandb-key"]
        assert argv[-2:] == ["--reward-key", "reward"]

    def test_hides_the_value_of_an_inline_secret_flag(self) -> None:
        argv = redact_argv(["train.py", "--wandb-key=s3cret"])
        assert "s3cret" not in argv[1]
        assert argv[1].startswith("--wandb-key=redacted-sha256:")

    def test_keeps_an_argv_without_secrets_unchanged(self) -> None:
        argv = ["train.py", "--reward-key", "reward", "--lr=1e-4"]
        assert redact_argv(argv) == argv

    def test_a_trailing_secret_flag_hides_nothing_that_follows(self) -> None:
        assert redact_argv(["train.py", "--wandb-key"]) == ["train.py", "--wandb-key"]

    def test_hides_every_value_of_a_multi_valued_secret_flag(self) -> None:
        """The router takes its control-plane keys as a list, so hiding only the first leaks the rest."""
        argv = redact_argv(["train.py", "--router-control-plane-api-keys", "k1:n:r:s1", "k2:n:r:s2", "--lr", "1"])

        assert "s1" not in " ".join(argv) and "s2" not in " ".join(argv)
        assert argv[-2:] == ["--lr", "1"]

    def test_hides_the_secrets_inside_an_environment_valued_flag(self) -> None:
        """--train-env-vars carries a whole environment, and a credential in it is not a secret arg by name."""
        argv = redact_argv(["train.py", "--train-env-vars", '{"WANDB_API_KEY": "hunter2", "NCCL_DEBUG": "INFO"}'])

        assert "hunter2" not in argv[2]
        assert "INFO" in argv[2]

    def test_hides_the_credentials_of_a_proxy_url(self) -> None:
        """An authenticated proxy carries a password, and --http-proxy is not a secret flag by name."""
        argv = redact_argv(["train.py", "--http-proxy", "http://alice:hunter2@proxy:7897"])

        assert "hunter2" not in argv[2] and "alice" not in argv[2]
        assert argv[2].endswith("@proxy:7897")

    def test_keeps_a_proxy_url_without_credentials_unchanged(self) -> None:
        """The host and port are the part an audit reads back, and no secret is hiding in them."""
        assert redact_argv(["train.py", "--http-proxy=http://proxy:7897"]) == [
            "train.py",
            "--http-proxy=http://proxy:7897",
        ]


class TestRedactCommand:
    @pytest.mark.parametrize(
        "command, redacted",
        [
            ("python train.py --wandb-key 's3cret' --lr 1e-4", "python train.py --wandb-key {} --lr 1e-4"),
            ('python train.py --wandb-key="s3cret" --lr 1', "python train.py --wandb-key={} --lr 1"),
            (
                "cd /w && python train.py --wandb-key s3cret; echo done",
                "cd /w && python train.py --wandb-key {}; echo done",
            ),
            (
                "train.py --router-control-plane-api-keys s3cret s3cret --lr 1",
                "train.py --router-control-plane-api-keys {} {} --lr 1",
            ),
            (
                "python train.py --wandb-key s3cret 2>&1 | tee log",
                "python train.py --wandb-key {} 2>&1 | tee log",
            ),
            (
                "python train.py --wandb-key s3cret\npython eval.py --lr 1",
                "python train.py --wandb-key {}\npython eval.py --lr 1",
            ),
        ],
    )
    def test_hides_only_the_values_of_secret_flags(self, command: str, redacted: str) -> None:
        digest = _redact("s3cret")
        assert redact_command(command) == redacted.format(digest, digest)

    @pytest.mark.parametrize(
        "value",
        [
            shlex.quote("s3cret'tail"),
            '"s3cret\\"tail"',
            "$'s3cret'",
            '$"s3cret"',
            "s3cret'tail'",
            "'s3cret'tail",
            "'s3cret'\"tail\"",
            "s3cret\\;tail",
            "s3cret\\&tail",
            "s3cret\\(tail",
            "s3cret\\'tail",
            "\\\ns3cret",
        ],
    )
    @pytest.mark.parametrize("separator", [" ", "="])
    def test_hides_what_redact_argv_hides_however_the_shell_quotes_the_value(self, separator: str, value: str) -> None:
        """One value can be several quoted and escaped pieces, and hiding only the first of them leaks the rest."""
        command = f"python train.py --router-oracle-password{separator}{value} --lr 1"

        redacted = redact_command(command)

        assert "s3cret" not in redacted and "tail" not in redacted
        assert shlex.split(redacted) == redact_argv(shlex.split(command))

    @pytest.mark.parametrize(
        "command",
        [
            "bash -c " + shlex.quote("python train.py --wandb-key 's3cret' --lr 1"),
            'bash -c "python train.py --wandb-key \\"s3cret\\" --lr 1"',
        ],
    )
    def test_hides_a_secret_inside_a_command_quoted_as_one_argument(self, command: str) -> None:
        assert "s3cret" not in redact_command(command)

    def test_hides_the_secrets_inside_an_environment_valued_flag(self) -> None:
        command = """python train.py --train-env-vars '{"WANDB_API_KEY": "hunter2", "NCCL_DEBUG": "INFO"}' --lr 1"""

        redacted = redact_command(command)

        assert "hunter2" not in redacted
        assert "NCCL_DEBUG" in redacted and redacted.endswith(" --lr 1")

    @pytest.mark.parametrize(
        "payload",
        [
            shlex.quote(json.dumps({"NOTE": "don't", "WANDB_API_KEY": "s3cret"})),
            '"{\\"NOTE\\": \\"kept\\", \\"WANDB_API_KEY\\": \\"s3cret\\"}"',
        ],
    )
    def test_hides_the_secrets_inside_an_environment_valued_flag_however_its_json_is_quoted(
        self, payload: str
    ) -> None:
        command = f"python train.py --train-env-vars {payload} --lr 1"

        redacted = redact_command(command)

        assert "s3cret" not in redacted
        assert shlex.split(redacted) == redact_argv(shlex.split(command))

    def test_hides_the_secrets_in_the_runtime_environment_of_a_ray_job(self) -> None:
        """A launcher's extra_env_vars reach ``ray job submit`` in this flag, and some carry WANDB_API_KEY."""
        runtime_env = json.dumps({"env_vars": {"WANDB_API_KEY": "s3cret", "NCCL_DEBUG": "INFO"}})
        command = f"ray job submit --runtime-env-json={shlex.quote(runtime_env)} -- python3 train.py --lr 1"

        redacted = redact_command(command)

        assert "s3cret" not in redacted
        assert "INFO" in redacted and redacted.endswith(" -- python3 train.py --lr 1")

    @pytest.mark.parametrize(
        "command",
        [
            "python train.py --reward-key reward --lr=1e-4",
            "python train.py --wandb-key-file /keys/wandb",
            "train.py --wandb-key",
        ],
    )
    def test_keeps_a_command_without_secret_values_unchanged(self, command: str) -> None:
        assert redact_command(command) == command


class TestRedactArg:
    def test_hides_the_credentials_the_structured_args_carry(self) -> None:
        """process.args is persisted next to process.argv, so redacting one alone leaks the other."""
        redacted = redact_arg("http_proxy", "http://alice:hunter2@proxy:7897")

        assert "hunter2" not in redacted and redacted.endswith("@proxy:7897")

    @pytest.mark.parametrize("value", ['{"HF_TOKEN":', '["secret"]'])
    def test_a_malformed_or_non_object_environment_value_is_redacted_wholesale(self, value: str) -> None:
        """An environment value that cannot be safely inspected must be hashed as one opaque secret."""
        argv = redact_argv(["train.py", "--train-env-vars", value])

        assert argv[2] == _redact(value)
        assert value not in argv


class TestRedact:
    def test_same_secret_hashes_to_same_digest(self) -> None:
        """Skew auditing needs to compare secrets across processes without revealing them."""
        assert _redact("hunter2") == _redact("hunter2")
        assert _redact("hunter2") != _redact("hunter3")
        assert "hunter2" not in _redact("hunter2")


class TestRedactEnvVars:
    @pytest.mark.parametrize(
        "name",
        [
            "WANDB_API_KEY",
            "HF_TOKEN",
            "MY_SECRET",
            "DB_PASSWORD",
            "PG_PASSWD",
            "GCP_CREDENTIALS",
            "hf_token",
            "NEON_DATABASE_URL",
        ],
    )
    def test_redacts_a_secret_named_variable(self, name: str) -> None:
        """Every secret-ish name suffix is redacted, whatever its case."""
        assert "s3cret" not in redact_env_vars({name: "s3cret"})[name]

    @pytest.mark.parametrize(
        "name", ["TOKENIZERS_PARALLELISM", "KEYRING_PATH", "SSH_KEY_FILE", "CUDA_VISIBLE_DEVICES"]
    )
    def test_keeps_a_variable_that_merely_contains_a_secret_word(self, name: str) -> None:
        """Hashing every name containing 'key' would erase exactly the values an audit reads."""
        assert redact_env_vars({name: "plain"})[name] == "plain"

    def test_sorts_and_keeps_every_variable(self) -> None:
        """The report dumps all env vars, so redaction must never drop one."""
        redacted = redact_env_vars({"ZZZ": "z", "HF_TOKEN": "t", "RANK": "3"})
        assert list(redacted.keys()) == ["HF_TOKEN", "RANK", "ZZZ"]
        assert redacted["RANK"] == "3"


class TestRedactServerInfo:
    def test_redacts_the_keys_repeated_inside_every_internal_state(self) -> None:
        """Each internal state is a whole ServerArgs, so the credentials appear once per scheduler."""
        redacted = redact_server_info(
            {"internal_states": [{"api_key": "a", "waiting_queue": 0}, {"ssl_keyfile_password": "c"}]}
        )

        assert redacted["internal_states"][0]["api_key"].startswith("redacted-sha256:")
        assert redacted["internal_states"][0]["waiting_queue"] == 0
        assert redacted["internal_states"][1]["ssl_keyfile_password"].startswith("redacted-sha256:")

    def test_redacts_an_internal_state_that_carries_no_environment(self) -> None:
        """An engine too old to answer with env_vars still repeats its ServerArgs in every state."""
        redacted = redact_server_info({"internal_states": [{"api_key": "a"}]})

        assert redacted["internal_states"][0]["api_key"].startswith("redacted-sha256:")

    def test_redacts_the_engine_keys_that_arrive_without_a_miles_prefix(self) -> None:
        """The engine reports its own ServerArgs, whose names lack the sglang_ prefix miles args carry."""
        redacted = redact_server_info(
            {"api_key": "a", "admin_api_key": "b", "ssl_keyfile_password": "c", "model_path": "/models/qwen"}
        )

        assert all(redacted[name].startswith("redacted-sha256:") for name in ("api_key", "admin_api_key"))
        assert redacted["ssl_keyfile_password"].startswith("redacted-sha256:")
        assert redacted["model_path"] == "/models/qwen"

    def test_redacts_the_environment_of_every_scheduler(self) -> None:
        """internal_states holds one entry per DP scheduler, and each carries a whole environment."""
        redacted = redact_server_info(
            {
                "internal_states": [
                    {"env_vars": {"HF_TOKEN": "t0", "RANK": "0"}},
                    {"env_vars": {"WANDB_API_KEY": "k1"}},
                ]
            }
        )

        assert redacted["internal_states"][0]["env_vars"]["HF_TOKEN"].startswith("redacted-sha256:")
        assert redacted["internal_states"][0]["env_vars"]["RANK"] == "0"
        assert redacted["internal_states"][1]["env_vars"]["WANDB_API_KEY"].startswith("redacted-sha256:")

    def test_keeps_an_internal_state_that_carries_no_environment(self) -> None:
        """An engine built before the env var gate existed reports no env_vars key at all."""
        server_info = {"internal_states": [{"waiting_queue": 0}], "version": "0.5.0"}
        assert redact_server_info(server_info) == server_info

    def test_leaves_the_caller_copy_untouched(self) -> None:
        """The raw response is the engine's answer, and redaction must not rewrite it under the caller."""
        server_info = {"api_key": "a", "internal_states": [{"env_vars": {"HF_TOKEN": "t"}}]}

        redact_server_info(server_info)

        assert server_info["api_key"] == "a"
        assert server_info["internal_states"][0]["env_vars"]["HF_TOKEN"] == "t"

    def test_ignores_an_internal_states_shape_it_does_not_know(self) -> None:
        """The engine's schema is not miles's to control, and an unexpected shape must not raise."""
        assert redact_server_info({"internal_states": None}) == {"internal_states": None}
        assert redact_server_info({"internal_states": ["opaque"]}) == {"internal_states": ["opaque"]}


class TestNormalizedRouterSecrets:
    def test_unprefixed_router_credentials_are_redacted_without_hiding_regular_fields(self) -> None:
        """Normalized router dictionaries cannot expose credentials after their CLI prefixes are removed."""
        from miles.utils.env_report.redaction import redact_config_values

        original = {
            "router_args": {
                "oracle_password": "oracle-secret",
                "control_plane_api_keys": ["key-secret"],
                "policy": "random",
            }
        }

        result = redact_config_values(original)

        assert result["router_args"]["oracle_password"] == _redact("oracle-secret")
        assert result["router_args"]["control_plane_api_keys"] == [_redact("key-secret")]
        assert result["router_args"]["policy"] == "random"
        assert original["router_args"]["oracle_password"] == "oracle-secret"


class TestSerializedConfigSecrets:
    @pytest.mark.parametrize("flag", ["--config", "--config-json", "--orchestrator-config"])
    @pytest.mark.parametrize("inline", [False, True])
    def test_every_config_entrypoint_redacts_nested_secrets_and_preserves_safe_values(
        self, flag: str, inline: bool
    ) -> None:
        """Serialized payloads preserve audit settings while hiding nested credentials at every entry point."""
        payload = json.dumps(
            {
                "backend": {"wandb_key": "wandb-secret"},
                "workers": [{"env_vars": {"HF_TOKEN": "hf-secret", "RANK": "2"}}],
                "lr": 0.25,
            }
        )
        original = [f"{flag}={payload}"] if inline else [flag, payload]

        result = redact_argv([*original, "--lr", "0.5"])
        restored = json.loads(result[0].partition("=")[2] if inline else result[1])

        assert restored["backend"]["wandb_key"] == _redact("wandb-secret")
        assert restored["workers"][0]["env_vars"]["HF_TOKEN"] == _redact("hf-secret")
        assert restored["workers"][0]["env_vars"]["RANK"] == "2"
        assert restored["lr"] == 0.25
        assert result[-2:] == ["--lr", "0.5"]
        assert "wandb-secret" in payload

    @pytest.mark.parametrize("payload", ['{"secret":', '["secret"]', '"secret"', "null"])
    def test_uninspectable_config_payloads_are_redacted_wholesale(self, payload: str) -> None:
        """Malformed or non-object configuration payloads cannot leak through the audit command line."""
        result = redact_argv(["--config-json", payload])

        assert result == ["--config-json", _redact(payload)]


class TestWorkerMetadataEnvironment:
    @pytest.mark.parametrize("payload", ['{"static_meta":', '["synthetic-secret"]', '"synthetic-secret"', "null"])
    def test_uninspectable_metadata_is_redacted_without_dropping_the_environment(self, payload: str) -> None:
        """Malformed or non-object worker metadata cannot escape the environment redactor."""
        ordinary = '{"api_key": "opaque-user-value"}'
        original = {WORKER_METADATA_ENV_VAR: payload, "CUSTOM_METADATA": ordinary, "RANK": "3"}

        result = redact_env_vars(original)

        assert result == {WORKER_METADATA_ENV_VAR: _redact(payload), "CUSTOM_METADATA": ordinary, "RANK": "3"}
        assert original[WORKER_METADATA_ENV_VAR] == payload

    def test_the_engine_keys_a_colocated_trainer_pod_carries_are_redacted(self) -> None:
        """That pod's layout holds the metadata of every engine it hosts, and with it their SGLang api keys."""
        static_meta = {"values": {"sglang_api_key": "engine-secret", "sglang_admin_api_key": "admin-secret"}}
        layout = json.dumps({"gpus_per_trainer_pod": 2, "pools": [{"worker_metadata": {"static_meta": static_meta}}]})

        result = json.loads(redact_env_vars({HOSTED_LAYOUT_ENV_VAR: layout})[HOSTED_LAYOUT_ENV_VAR])

        values = result["pools"][0]["worker_metadata"]["static_meta"]["values"]
        assert values == {"sglang_api_key": _redact("engine-secret"), "sglang_admin_api_key": _redact("admin-secret")}
        assert result["gpus_per_trainer_pod"] == 2
