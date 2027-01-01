"""Host-local rollout: what the executor sends, what it accepts back, and what the companion refuses."""

import asyncio
import socket
from argparse import Namespace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tests.fast.fixtures.args_fixtures import parser_defaults
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config
from tests.fast.rollout.inference_rollout.conftest import make_state

from miles.rollout.base_types import GenerateFnOutput, RolloutFnTrainInput
from miles.rollout.filter_hub.base_types import MetricGatherer
from miles.rollout.inference_rollout import host_local, host_local_companion, host_local_workers
from miles.rollout.inference_rollout.host_local import (
    PROTOCOL_VERSION,
    REPLY_FIELDS,
    ROLLOUT_ROUTE,
    EngineHost,
    HostLocalRollout,
    HostLocalRolloutError,
    assign_groups,
    check_fresh_groups,
    check_generated_at,
    check_scored_group,
    compute_contract_digest,
    compute_engine_hosts,
    decode_input_sample,
    encode_input_sample,
    find_engine_host,
    overlay_computed_fields,
)
from miles.rollout.inference_rollout.host_local_companion import HostLocalCompanion, create_app
from miles.rollout.inference_rollout.host_local_workers import (
    HostLocalWorkerError,
    HostLocalWorkers,
    _frame,
    _serve,
    _Worker,
)
from miles.rollout.session.samples.codec import decode_samples_and_merge_input_sample, encode_samples
from miles.utils.arguments import (
    HOST_LOCAL_ROLLOUT_PATH,
    INFERENCE_ROLLOUT_PATH,
    _check_rollout_host_local_args,
    resolve_rollout_function_paths,
)
from miles.utils.http_utils import _build_httpx_status_error
from miles.utils.types import RewardSpec, Sample, SampleLineage, WeightVersionSpan, WeightVersionsPerCall

TOKEN = "host-local-test-token"
ENGINES = ["10.0.0.1:30000", "10.0.0.1:30001", "10.0.0.2:30000"]
SAMPLING_PARAMS = {"temperature": 1.0, "max_new_tokens": 8}


def make_args(tmp_path, **overrides) -> Namespace:
    token_file = tmp_path / "token"
    token_file.write_text(f"{TOKEN}\n")
    values = parser_defaults() | dict(
        rollout_external_engine_addrs=ENGINES,
        rollout_host_local_port=31500,
        rollout_host_local_auth_token_file=str(token_file),
        rollout_function_path=HOST_LOCAL_ROLLOUT_PATH,
        rollout_batch_size=3,
        over_sampling_batch_size=3,
        n_samples_per_prompt=2,
        hf_checkpoint="Qwen/Qwen3-0.6B",
        rm_type="math",
        ft_components=[],
    )
    return Namespace(
        **(values | overrides), sglang=make_sglang_config(api_key=None, enable_deterministic_inference=False)
    )


def make_groups(num_groups: int, *, n: int = 2) -> list[list[Sample]]:
    return [
        [
            Sample(group_index=g, index=g * n + i, prompt=f"What is 1+{g}?", label=str(1 + g), metadata={"row": g})
            for i in range(n)
        ]
        for g in range(num_groups)
    ]


def fill_generation(sample: Sample, *, version: str = "3", response: str | None = None) -> Sample:
    """What the generate path leaves on a sample: two prompt and two response tokens at one weight version."""
    sample.tokens = [11, 12, 13, 14]
    sample.response = response if response is not None else f"\\boxed{{{sample.label}}}"
    sample.response_length = 2
    sample.rollout_log_probs = [-0.5, -0.25]
    sample.status = Sample.Status.COMPLETED
    sample.weight_versions = [
        WeightVersionsPerCall(
            spans=[WeightVersionSpan(version=version, abs_start=2, abs_end=4)], output_start=2, prompt_tokens=2
        )
    ]
    return sample


class TestEngineHosts:
    def test_engines_are_grouped_by_the_host_their_address_names(self):
        args = SimpleNamespace(
            rollout_external_engine_addrs=[*ENGINES, "http://[::1]:30002", "node-a:30003", "[0:0::1]:30004"]
        )

        hosts = compute_engine_hosts(args)

        assert [(host.host, host.engine_urls) for host in hosts] == [
            ("10.0.0.1", ("http://10.0.0.1:30000", "http://10.0.0.1:30001")),
            ("10.0.0.2", ("http://10.0.0.2:30000",)),
            ("::1", ("http://[::1]:30002", "http://[::1]:30004")),
            ("node-a", ("http://node-a:30003",)),
        ]
        assert hosts[2].companion_url(31500) == "http://[::1]:31500"

    @pytest.mark.parametrize("spelling, expected", [("10.0.0.2", "10.0.0.2"), ("[::1]", "::1"), ("0:0::1", "::1")])
    def test_a_companion_finds_its_host_however_it_is_spelled(self, spelling, expected):
        hosts = compute_engine_hosts(SimpleNamespace(rollout_external_engine_addrs=[*ENGINES, "[::1]:30002"]))

        assert find_engine_host(hosts, spelling).host == expected

    def test_a_host_without_engines_is_refused(self):
        hosts = compute_engine_hosts(SimpleNamespace(rollout_external_engine_addrs=ENGINES))

        with pytest.raises(ValueError, match="serves none of the engines"):
            find_engine_host(hosts, "10.0.0.3")

    def test_whole_groups_are_dealt_in_proportion_to_the_engines_of_each_host(self):
        hosts = (EngineHost(host="a", engine_urls=("a0", "a1")), EngineHost(host="b", engine_urls=("b0",)))
        groups = make_groups(7)

        assigned = assign_groups(groups, hosts)

        assert [[group[0].group_index for group in host_groups] for host_groups in assigned] == [
            [0, 1, 3, 4, 6],
            [2, 5],
        ]
        assert sorted(id(group) for host_groups in assigned for group in host_groups) == sorted(map(id, groups))


class TestInputSamples:
    def test_the_input_fields_round_trip_and_nothing_computed_crosses(self):
        sample = make_groups(1)[0][1]
        sample.reward_spec = RewardSpec(rm_type="f1")
        sample.max_response_len = 4
        sample.kv_cache_namespace = "train:-:7"
        sample.train_metadata = {"loss": "x"}

        decoded = decode_input_sample(encode_input_sample(sample))

        assert (decoded.index, decoded.group_index, decoded.prompt, decoded.label) == (1, 0, "What is 1+0?", "1")
        assert decoded.reward_spec == RewardSpec(rm_type="f1")
        assert (decoded.max_response_len, decoded.kv_cache_namespace, decoded.metadata) == (4, "train:-:7", {"row": 0})
        assert decoded.train_metadata is None and decoded.status == Sample.Status.PENDING

    def test_a_request_with_other_fields_is_refused(self):
        fields = encode_input_sample(Sample(index=0)) | {"tokens": [1, 2]}

        with pytest.raises(ValueError, match="input sample fields"):
            decode_input_sample(fields)

    @pytest.mark.parametrize(
        "change",
        [
            dict(response="partial"),
            dict(status=Sample.Status.ABORTED),
            dict(generate_function_path="my.generate"),
            dict(multimodal_inputs={"images": ["x.png"]}),
            dict(trainer_model_id="solver"),
        ],
    )
    def test_only_fresh_text_samples_of_the_run_s_generate_path_are_sent(self, change):
        groups = make_groups(2)
        for name, value in change.items():
            setattr(groups[1][0], name, value)

        with pytest.raises(HostLocalRolloutError, match="not a fresh text sample"):
            check_fresh_groups(groups, n_samples_per_prompt=2)

    def test_a_group_of_the_wrong_size_is_refused(self):
        with pytest.raises(HostLocalRolloutError, match="expected one group of 2"):
            check_fresh_groups(make_groups(1, n=3), n_samples_per_prompt=2)


class TestReturnedSamples:
    def test_a_sample_generated_at_the_requested_version_passes(self):
        check_generated_at(fill_generation(Sample(index=0)), weight_version=3)

    def test_a_sample_from_a_stale_engine_fails(self):
        with pytest.raises(HostLocalRolloutError, match=r"weight versions \['2'\], not 3"):
            check_generated_at(fill_generation(Sample(index=0), version="2"), weight_version=3)

    def test_a_prompt_prefilled_under_older_weights_fails(self):
        sample = fill_generation(Sample(index=0))
        sample.weight_versions[0].prefill_spans = [WeightVersionSpan(version="2", abs_start=0, abs_end=2)]

        with pytest.raises(HostLocalRolloutError, match="not 3"):
            check_generated_at(sample, weight_version=3)

    def test_response_tokens_without_a_reported_version_fail(self):
        sample = fill_generation(Sample(index=0))
        sample.weight_versions[0].spans = []

        with pytest.raises(HostLocalRolloutError, match="no weight version"):
            check_generated_at(sample, weight_version=3)

    def test_a_sample_truncated_before_any_generation_passes(self):
        check_generated_at(Sample(index=0, status=Sample.Status.TRUNCATED), weight_version=3)

    def test_an_aborted_or_ungraded_group_fails_and_a_graded_one_is_counted(self, tmp_path):
        args = make_args(tmp_path)
        group = [fill_generation(sample) for sample in make_groups(1)[0]]
        metrics = MetricGatherer()
        for sample in group:
            sample.reward = 1.0
        check_scored_group(args, group, weight_version=3, metric_gatherer=metrics)
        assert metrics.collect() == {"rollout/raw_reward": 1.0}

        group[1].reward = None
        with pytest.raises(HostLocalRolloutError, match="group_has_missing_reward"):
            check_scored_group(args, group, weight_version=3, metric_gatherer=MetricGatherer())
        group[1].status = Sample.Status.ABORTED
        with pytest.raises(HostLocalRolloutError, match="came back aborted"):
            check_scored_group(args, group, weight_version=3, metric_gatherer=MetricGatherer())

    def test_the_computed_fields_are_overlaid_and_the_identity_stays_the_executor_s(self):
        sample = make_groups(1)[0][1]
        sample.train_metadata = {"loss": "x"}
        computed = fill_generation(Sample(index=99, prompt="other", label="other", metadata={"extra": 1}))
        computed.reward = 0.5

        overlay_computed_fields(sample, computed)

        assert (sample.index, sample.prompt, sample.label, sample.train_metadata) == (
            1,
            "What is 1+0?",
            "1",
            {"loss": "x"},
        )
        assert (sample.tokens, sample.response_length, sample.reward) == ([11, 12, 13, 14], 2, 0.5)
        assert sample.metadata == {"row": 0, "extra": 1}
        assert sample.lineage == SampleLineage(source_sample_index=1, output_index=0, output_count=1)


class TestContract:
    def test_the_digest_follows_the_settings_that_decide_generation_and_grading(self, tmp_path):
        base = compute_contract_digest(make_args(tmp_path), sampling_params=SAMPLING_PARAMS)

        assert compute_contract_digest(make_args(tmp_path), sampling_params=dict(SAMPLING_PARAMS)) == base
        assert compute_contract_digest(make_args(tmp_path), sampling_params={**SAMPLING_PARAMS, "top_p": 0.9}) != base
        assert compute_contract_digest(make_args(tmp_path, rm_type="f1"), sampling_params=SAMPLING_PARAMS) != base
        engines = make_args(tmp_path, rollout_external_engine_addrs=ENGINES[:2])
        assert compute_contract_digest(engines, sampling_params=SAMPLING_PARAMS) != base


class TestArguments:
    def test_the_port_selects_the_host_local_rollout_function_for_rollout_and_eval(self):
        args = Namespace(rollout_function_path=None, eval_function_path=None, fully_async=False)

        resolve_rollout_function_paths(selected := Namespace(**vars(args), rollout_host_local_port=31500))
        resolve_rollout_function_paths(unset := Namespace(**vars(args), rollout_host_local_port=None))
        resolve_rollout_function_paths(
            custom := Namespace(**(vars(args) | {"rollout_function_path": "my.Rollout"}), rollout_host_local_port=1)
        )

        assert (selected.rollout_function_path, selected.eval_function_path) == (HOST_LOCAL_ROLLOUT_PATH,) * 2
        assert unset.rollout_function_path == INFERENCE_ROLLOUT_PATH
        assert custom.rollout_function_path == "my.Rollout"

    def test_a_supported_run_is_accepted(self, tmp_path):
        args = make_args(tmp_path)

        _check_rollout_host_local_args(args, sglang=args.sglang)

    @pytest.mark.parametrize(
        "overrides, refused",
        [
            (dict(rollout_host_local_auth_token_file=None), "requires --rollout-host-local-auth-token-file"),
            (dict(rollout_host_local_port=0), "must be in"),
            (dict(rollout_external_engine_addrs=None), "engines not listed"),
            (dict(rollout_function_path="my.Rollout"), "a rollout function other than the built-in one"),
            (dict(colocate=True), "--colocate"),
            (dict(use_distributed_post=True), "--use-distributed-post"),
            (dict(custom_generate_function_path="my.generate"), "custom generate or agent functions"),
            (dict(over_sampling_batch_size=6), "oversampling or sample filters"),
            (dict(dynamic_sampling_filter_path="my.filter"), "oversampling or sample filters"),
            (dict(use_rollout_routing_replay=True), "rollout side outputs"),
            (dict(ft_components=["rollout"]), "rollout fault tolerance"),
            (dict(debug_rollout_only=True), "debug modes"),
        ],
    )
    def test_settings_the_companions_do_not_carry_are_refused(self, tmp_path, overrides, refused):
        args = make_args(tmp_path, **overrides)

        with pytest.raises(ValueError, match=refused):
            _check_rollout_host_local_args(args, sglang=args.sglang)

    def test_engines_that_require_an_api_key_are_refused(self, tmp_path):
        args = make_args(tmp_path)

        with pytest.raises(ValueError, match="--sglang-api-key"):
            _check_rollout_host_local_args(args, sglang=make_sglang_config(api_key="secret"))


class TestExecutorDispatch:
    """The executor's side of one rollout, against a stand-in for the companions' replies."""

    def _run(self, monkeypatch, tmp_path, *, corrupt=lambda request, samples: None, version: str = "3"):
        args = make_args(tmp_path)
        rollout = HostLocalRollout(args, sampling_params=SAMPLING_PARAMS)
        groups = make_groups(3)
        requests = []

        async def fake_post_buffer_no_retry(url, request, *, timeout, headers):
            assert headers == {"Authorization": f"Bearer {TOKEN}"} and timeout is None
            requests.append((url, request))
            samples = [decode_input_sample(fields) for group in request["groups"] for fields in group]
            for sample in samples:
                fill_generation(sample, version=version).reward = 1.0
            metadata = {key: request[key] for key in ("protocol", "host", "rollout_id", "weight_version")}
            metadata["indices"] = [sample.index for sample in samples]
            corrupt(metadata, samples)
            return encode_samples(samples, metadata, fields=REPLY_FIELDS)

        monkeypatch.setattr(host_local, "post_buffer_no_retry", fake_post_buffer_no_retry)
        output = asyncio.run(
            rollout.generate(
                RolloutFnTrainInput(rollout_id=7, weight_version=3),
                lambda num_groups: groups[:num_groups],
                kv_cache_namespace="train:-:7",
            )
        )
        return output, groups, requests

    def test_one_request_per_host_carries_whole_groups_and_the_replies_are_overlaid(self, monkeypatch, tmp_path):
        output, groups, requests = self._run(monkeypatch, tmp_path)

        assert [(url, [[s["index"] for s in g] for g in request["groups"]]) for url, request in requests] == [
            (f"http://10.0.0.1:31500{ROLLOUT_ROUTE}", [[0, 1], [2, 3]]),
            (f"http://10.0.0.2:31500{ROLLOUT_ROUTE}", [[4, 5]]),
        ]
        request = requests[0][1]
        assert (request["protocol"], request["rollout_id"], request["weight_version"]) == (PROTOCOL_VERSION, 7, 3)
        assert request["groups"][0][0]["kv_cache_namespace"] == "train:-:7"
        assert output.samples == groups
        assert all(
            sample.reward == 1.0 and sample.response == f"\\boxed{{{sample.label}}}" for g in groups for sample in g
        )
        assert output.metrics == {"rollout/raw_reward": 1.0}

    @pytest.mark.parametrize(
        "corrupt, message",
        [
            (lambda metadata, samples: metadata.update(rollout_id=6), "answered"),
            (lambda metadata, samples: metadata.update(weight_version=2), "answered"),
            (lambda metadata, samples: metadata["indices"].reverse(), "missing, duplicate or reordered"),
            (lambda metadata, samples: (metadata["indices"].pop(), samples.pop()), "missing, duplicate or reordered"),
            (
                lambda metadata, samples: (metadata["indices"].append(samples[0].index), samples.append(samples[0])),
                "missing, duplicate or reordered",
            ),
            (lambda metadata, samples: setattr(samples[0], "reward", None), "group_has_missing_reward"),
        ],
    )
    def test_a_reply_that_does_not_match_the_request_fails_the_rollout(self, monkeypatch, tmp_path, corrupt, message):
        with pytest.raises(HostLocalRolloutError, match=message):
            self._run(monkeypatch, tmp_path, corrupt=corrupt)

    def test_a_stale_reply_fails_the_rollout(self, monkeypatch, tmp_path):
        with pytest.raises(HostLocalRolloutError, match="not 3"):
            self._run(monkeypatch, tmp_path, version="2")

    def test_a_failed_host_fails_the_rollout_only_after_every_host_has_answered(self, monkeypatch, tmp_path):
        args = make_args(tmp_path)
        rollout = HostLocalRollout(args, sampling_params=SAMPLING_PARAMS)
        answered = []

        async def fake_post_buffer_no_retry(url, request, *, timeout, headers):
            if "10.0.0.1" in url:
                raise ConnectionError("companion unreachable")
            await asyncio.sleep(0.05)
            answered.append(url)
            raise RuntimeError("the other host also failed late")

        monkeypatch.setattr(host_local, "post_buffer_no_retry", fake_post_buffer_no_retry)
        with pytest.raises(ConnectionError, match="companion unreachable"):
            asyncio.run(
                rollout.generate(
                    RolloutFnTrainInput(rollout_id=0, weight_version=3), make_groups, kv_cache_namespace=None
                )
            )
        assert answered == [f"http://10.0.0.2:31500{ROLLOUT_ROUTE}"]

    def test_a_rollout_without_a_published_weight_version_is_refused(self, tmp_path):
        rollout = HostLocalRollout(make_args(tmp_path), sampling_params=SAMPLING_PARAMS)

        with pytest.raises(HostLocalRolloutError, match="published weight version"):
            asyncio.run(rollout.generate(RolloutFnTrainInput(rollout_id=0), make_groups, kv_cache_namespace=None))


class _ExitedProcess:
    pid = -1

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return False


class TestWorkers:
    @pytest.mark.parametrize("count", [0, 3])
    def test_each_worker_must_own_an_engine(self, count):
        with pytest.raises(ValueError, match=r"--workers must be in \[1, 2\]"):
            asyncio.run(HostLocalWorkers.start([], ("http://a:1", "http://a:2"), count))

    def test_an_error_that_pickles_but_cannot_be_rebuilt_comes_back_and_keeps_the_worker(self, monkeypatch):
        # The generate path re-raises an httpx.HTTPStatusError once its 5xx retries run out; it pickles but does not
        # unpickle. The worker must send something the companion can rebuild, and stay usable afterwards.
        url = "http://engine:1"

        async def failing_generate(input, url=None):
            raise _build_httpx_status_error("POST", f"{url}/generate", 503, [], b"overloaded")

        monkeypatch.setattr(host_local_workers, "generate", failing_generate)

        async def scenario():
            parent, child = socket.socketpair()
            serve = asyncio.create_task(_serve(child, state=None))
            worker = _Worker(index=0, engine_urls=(url,), process=_ExitedProcess(), sock=parent)
            await worker.connect()
            errors = []
            for index in range(2):
                with pytest.raises(Exception) as caught:
                    await worker.generate(url, Sample(index=index, prompt="What is 1+1?"), {"max_new_tokens": 4})
                errors.append(caught.value)
            alive, failure = not serve.done(), worker._failure
            await worker.close()
            await asyncio.wait_for(serve, 10)
            return errors, alive, failure

        errors, alive, failure = asyncio.run(scenario())
        assert not any(isinstance(error, HostLocalWorkerError) for error in errors), errors
        assert alive and failure is None

    def test_a_request_sent_after_the_worker_died_fails_with_host_local_worker_error(self):
        # The worker's end of the socket is closed, but the companion's reader has not seen EOF yet.
        url = "http://engine:1"

        async def scenario():
            parent, child = socket.socketpair()
            child.sendall(_frame(("ready", None, None)))
            worker = _Worker(index=0, engine_urls=(url,), process=_ExitedProcess(), sock=parent)
            await worker.connect()
            child.close()
            try:
                with pytest.raises(HostLocalWorkerError):
                    await worker.generate(url, Sample(index=0, prompt="x"), {})
            finally:
                await worker.close()

        asyncio.run(scenario())


class TestCompanion:
    """The companion's HTTP surface, with the run's generate path stood in for by a fake engine call."""

    @pytest.fixture
    def companion(self, monkeypatch, tmp_path):
        args = make_args(tmp_path)

        def fake_generate_state(state_args):
            state = make_state(None, args=state_args)
            state.sampling_params = dict(SAMPLING_PARAMS)
            return state

        monkeypatch.setattr(host_local_companion, "GenerateState", fake_generate_state)
        companion = HostLocalCompanion(args, compute_engine_hosts(args)[0], token=TOKEN)
        return SimpleNamespace(
            companion=companion,
            client=TestClient(create_app(companion)),
            contract=compute_contract_digest(args, sampling_params=SAMPLING_PARAMS),
        )

    @staticmethod
    def _request(contract: str, *, host: str = "10.0.0.1", groups: list[list[Sample]] | None = None) -> dict:
        groups = groups if groups is not None else make_groups(2)
        return dict(
            protocol=PROTOCOL_VERSION,
            host=host,
            rollout_id=7,
            weight_version=3,
            contract=contract,
            groups=[[encode_input_sample(sample) for sample in group] for group in groups],
        )

    def _post(self, env, request: dict, *, token: str | None = TOKEN):
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        return env.client.post(ROLLOUT_ROUTE, json=request, headers=headers)

    def test_a_batch_runs_on_the_least_busy_local_engines_and_comes_back_graded_in_order(self, companion, monkeypatch):
        urls = []

        async def fake_generate(input, url=None):
            urls.append(url)
            await asyncio.sleep(0.01)
            return GenerateFnOutput(samples=fill_generation(input.sample))

        monkeypatch.setattr(host_local_companion, "generate", fake_generate)
        response = self._post(companion, self._request(companion.contract))

        assert response.status_code == 200
        reply = decode_samples_and_merge_input_sample(response.content, Sample(), fields=REPLY_FIELDS)
        assert reply.session_metadata == dict(
            protocol=PROTOCOL_VERSION, host="10.0.0.1", rollout_id=7, weight_version=3, indices=[0, 1, 2, 3]
        )
        assert [sample.reward for sample in reply.samples] == [1, 1, 1, 1]
        assert sorted(urls) == ["http://10.0.0.1:30000/generate"] * 2 + ["http://10.0.0.1:30001/generate"] * 2

    @pytest.mark.parametrize("token", [None, "wrong-token"])
    def test_a_request_without_the_token_is_refused(self, companion, token):
        assert self._post(companion, self._request(companion.contract), token=token).status_code == 401

    @pytest.mark.parametrize("change", [dict(host="10.0.0.2"), dict(contract="0" * 64), dict(protocol=0)])
    def test_a_request_built_for_another_host_or_configuration_is_refused(self, companion, change):
        response = self._post(companion, self._request(companion.contract) | change)

        assert response.status_code == 400 and "start the companion with the run's own arguments" in response.text

    def test_a_second_batch_while_one_runs_is_refused(self, companion):
        companion.companion._running = True

        assert self._post(companion, self._request(companion.contract)).status_code == 409

    def test_a_failed_batch_reports_its_cause(self, companion, monkeypatch):
        async def failing_generate(input, url=None):
            raise RuntimeError("engine went away")

        monkeypatch.setattr(host_local_companion, "generate", failing_generate)
        response = self._post(companion, self._request(companion.contract))

        assert response.status_code == 500 and "RuntimeError: engine went away" in response.text
        assert not companion.companion._running
