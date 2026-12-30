"""Host-local rollout end to end on CPU: the executor, a companion per host, and mock engines on two hosts.

Linux routes all of 127.0.0.0/8 to the loopback device, so 127.0.0.1 and 127.0.0.2 stand in for two engine hosts,
each with its own companion on the same port. No router runs: every generate request a mock engine records came
from the companion of its host.
"""

import asyncio
import json
import socket
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnTrainInput, RolloutFnTrainOutput
from miles.rollout.inference_rollout import host_local, host_local_companion
from miles.rollout.inference_rollout.compatibility import call_rollout_function, load_rollout_function
from miles.rollout.inference_rollout.host_local import (
    ROLLOUT_ROUTE,
    HostLocalRolloutError,
    compute_engine_hosts,
    find_engine_host,
    read_auth_token,
)
from miles.rollout.inference_rollout.host_local_companion import HostLocalCompanion, create_app, prepare_rollout_args
from miles.rollout.inference_rollout.host_local_workers import HostLocalWorkerError, HostLocalWorkers
from miles.utils.arguments import HOST_LOCAL_ROLLOUT_PATH, parse_args
from miles.utils.async_utils import run
from miles.utils.function_registry import load_function
from miles.utils.http_utils import PostStatusError, close_rollout_clients, find_available_port
from miles.utils.misc import SingletonMeta
from miles.utils.test_utils.mock_sglang_server import (
    MockSGLangServer,
    ProcessResult,
    ProcessResultMetaInfo,
    default_process_fn,
    with_mock_server,
)
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample

register_cpu_ci(est_time=90, suite="stage-b-cpu", labels=["rollout"])

ENGINE_HOSTS = ("127.0.0.1", "127.0.0.1", "127.0.0.2")
DATA_ROWS = [{"input": f"What is 1+{n}?", "label": str(1 + n)} for n in range(4)]
WEIGHT_VERSION = 3
_PROXY_ENV = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    # No NO_PROXY list names 127.0.0.2: keep a developer's proxy from taking the second host's requests away.
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)


@dataclass(frozen=True)
class HostLocalEnv:
    args: object
    argv: list[str]
    data_source: object
    engines: list[MockSGLangServer]
    port: int


def _engine_process_fn(weight_version: str):
    def process(prompt: str) -> ProcessResult:
        answer = default_process_fn(prompt)
        return ProcessResult(text=answer.text, meta_info=ProcessResultMetaInfo(weight_version=weight_version))

    return process


def _parse(argv: list[str]):
    with patch("sys.argv", argv):
        return parse_args()


class _CompanionServer(UvicornThreadServer):
    """A companion binds its port once its workers are up, which takes longer than the default wait."""

    def _wait_for_port_open(self) -> None:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            with socket.socket() as sock:
                if sock.connect_ex((self.host, self.port)) == 0:
                    return
            time.sleep(0.2)
        raise RuntimeError(f"the companion on {self.url} did not start")


def _start_companion(argv: list[str], host: str, *, port: int, num_workers: int = 0) -> UvicornThreadServer:
    """What ``host_local_companion.main`` does, on a thread of this process."""
    run_args = _parse(argv)
    engine_host = find_engine_host(compute_engine_hosts(run_args), host)
    companion = HostLocalCompanion(
        prepare_rollout_args(run_args, engine_count=len(engine_host.engine_urls)),
        engine_host,
        token=read_auth_token(run_args.rollout_host_local_auth_token_file),
        num_workers=min(num_workers, len(engine_host.engine_urls)),
        train_argv=argv[1:],
    )
    server = _CompanionServer(create_app(companion), host=host, port=port)
    server.start()
    return server


@contextmanager
def host_local_env(
    tmp_path: Path,
    *,
    engine_versions: tuple[str, ...] = ("3", "3", "3"),
    companion_argv: tuple[str, ...] = (),
    num_workers: int = 0,
) -> Iterator[HostLocalEnv]:
    SingletonMeta.clear_all_instances()
    data_path = tmp_path / "data.jsonl"
    data_path.write_text("".join(json.dumps(row) + "\n" for row in DATA_ROWS))
    token_file = tmp_path / "token"
    token_file.write_text("host-local-e2e-token\n")
    with ExitStack() as stack:
        engines = [
            stack.enter_context(with_mock_server(host=host, process_fn=_engine_process_fn(version), latency=0.05))
            for host, version in zip(ENGINE_HOSTS, engine_versions, strict=True)
        ]
        port = find_available_port(31500)
        argv = [
            *("pytest", "--train-backend", "fsdp", "--ci-test", "--no-enable-sample-ownership-checker"),
            *("--rollout-batch-size", "4", "--n-samples-per-prompt", "2", "--num-rollout", "1"),
            *("--rollout-num-gpus", "3", "--rollout-num-gpus-per-engine", "1"),
            *("--hf-checkpoint", "Qwen/Qwen3-0.6B", "--prompt-data", str(data_path)),
            *("--input-key", "input", "--label-key", "label", "--rm-type", "math", "--rollout-max-response-len", "16"),
            *("--rollout-external-engine-addrs", *[f"{engine.host}:{engine.port}" for engine in engines]),
            *("--rollout-host-local-port", str(port), "--rollout-host-local-auth-token-file", str(token_file)),
        ]
        args = _parse(argv)
        for host in sorted(set(ENGINE_HOSTS)):
            companion = _start_companion([*argv, *companion_argv], host, port=port, num_workers=num_workers)
            stack.callback(companion.stop)
        try:
            data_source = load_function(args.data_source_path)(args)
            yield HostLocalEnv(args=args, argv=argv, data_source=data_source, engines=engines, port=port)
        finally:
            run(close_rollout_clients())
    SingletonMeta.clear_all_instances()


def _call_train(env: HostLocalEnv) -> RolloutFnTrainOutput:
    path = env.args.rollout_function_path
    function_args = _compute_rollout_function_config(env.args, path)
    fn = load_rollout_function(RolloutFnConstructorInput(args=function_args, data_source=env.data_source), path)
    return call_rollout_function(fn, RolloutFnTrainInput(rollout_id=0, weight_version=WEIGHT_VERSION))


def test_each_host_generates_and_grades_its_groups_on_its_own_engines(tmp_path, monkeypatch):
    sent = []
    post_buffer_no_retry = host_local.post_buffer_no_retry

    async def recording_post_buffer_no_retry(url, payload, **kwargs):
        sent.append(url)
        return await post_buffer_no_retry(url, payload, **kwargs)

    monkeypatch.setattr(host_local, "post_buffer_no_retry", recording_post_buffer_no_retry)
    with host_local_env(tmp_path) as env:
        assert env.args.rollout_function_path.path == HOST_LOCAL_ROLLOUT_PATH
        output = _call_train(env)

    assert sorted(sent) == [f"http://127.0.0.{n}:{env.port}{ROLLOUT_ROUTE}" for n in (1, 2)]
    samples = [sample for group in output.samples for sample in group]
    assert [[sample.index for sample in group] for group in output.samples] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert all(sample.status == Sample.Status.COMPLETED and sample.reward == 1 for sample in samples)
    assert all(sample.response == f"\\boxed{{{sample.label}}}" for sample in samples)
    assert {span.version for sample in samples for span in sample.all_weight_version_spans} == {str(WEIGHT_VERSION)}
    assert all(sample.lineage.source_sample_index == sample.index for sample in samples)
    assert output.metrics == {"rollout/raw_reward": 1.0}
    # Groups 0, 1 and 3 belong to the host with two engines and group 2 to the other; both local engines serve.
    first, second, other = (len(engine.request_log) for engine in env.engines)
    assert (first + second, other) == (6, 2) and first and second


def test_a_stale_engine_fails_the_rollout(tmp_path):
    with host_local_env(tmp_path, engine_versions=("3", "3", "2")) as env:
        with pytest.raises(HostLocalRolloutError, match="generated under weight versions"):
            _call_train(env)


def test_a_companion_started_with_other_sampling_settings_refuses_the_batch(tmp_path):
    with host_local_env(tmp_path, companion_argv=("--rollout-temperature", "0.5")) as env:
        with pytest.raises(PostStatusError, match="run configuration") as raised:
            _call_train(env)

    assert raised.value.status == 400
    assert not any(engine.request_log for engine in env.engines)


def test_a_companion_with_another_token_refuses_the_batch(tmp_path):
    other_token = tmp_path / "other-token"
    other_token.write_text("another-token\n")
    with host_local_env(tmp_path, companion_argv=("--rollout-host-local-auth-token-file", str(other_token))) as env:
        with pytest.raises(PostStatusError) as raised:
            _call_train(env)

    assert raised.value.status == 401
    assert not any(engine.request_log for engine in env.engines)


def test_worker_processes_run_the_generate_calls_of_the_engines_they_own(tmp_path, monkeypatch):
    async def generate_in_the_companion(input, url=None):
        raise AssertionError("with --workers the companion process runs no generate call itself")

    monkeypatch.setattr(host_local_companion, "generate", generate_in_the_companion)
    with host_local_env(tmp_path, num_workers=2) as env:
        output = _call_train(env)

    samples = [sample for group in output.samples for sample in group]
    assert all(sample.reward == 1 and sample.response == f"\\boxed{{{sample.label}}}" for sample in samples)
    assert {span.version for sample in samples for span in sample.all_weight_version_spans} == {str(WEIGHT_VERSION)}
    first, second, other = (len(engine.request_log) for engine in env.engines)
    assert (first + second, other) == (6, 2) and first and second


def test_a_worker_that_dies_fails_the_requests_of_its_engines_only(tmp_path):
    with host_local_env(tmp_path) as env:
        engine_urls = tuple(f"http://{engine.host}:{engine.port}" for engine in env.engines[:2])

        async def scenario():
            workers = await HostLocalWorkers.start(env.argv[1:], engine_urls, 2)
            try:
                params = {"max_new_tokens": 16, "temperature": 1.0}
                sample = await workers.generate(engine_urls[0], Sample(index=0, prompt="What is 1+7?"), params)
                assert sample.response == "\\boxed{8}" and sample.status == Sample.Status.COMPLETED
                workers._owner[engine_urls[0]].process.kill()
                with pytest.raises(HostLocalWorkerError, match="exited or broke its connection"):
                    await workers.generate(engine_urls[0], Sample(index=1, prompt="What is 1+7?"), params)
                sample = await workers.generate(engine_urls[1], Sample(index=2, prompt="What is 1+8?"), params)
                assert sample.response == "\\boxed{9}"
            finally:
                await workers.close()

        asyncio.run(scenario())

    assert (len(env.engines[0].request_log), len(env.engines[1].request_log)) == (1, 1)
