"""Companion of host-local rollout: generates and grades the training batches of one engine host.

Run one companion on every host that serves engines of ``--rollout-external-engine-addrs``, from the same Miles
installation as the job and with the run's own arguments after ``--``::

    python -m miles.rollout.inference_rollout.host_local_companion --host 10.0.1.10 -- <train.py arguments>

It listens on ``<host>:<--rollout-host-local-port>`` and runs one batch at a time for the rollout executor
(``miles.rollout.inference_rollout.host_local``). A batch goes through the run's own generate path, with each
``/generate`` sent straight to the least busy engine of this host, and through the run's own reward function; the
reply carries the computed fields. ``--workers N`` runs the generate calls in N worker processes that share the
host's engines (``miles.rollout.inference_rollout.host_local_workers``). Requests must carry the token of
``--rollout-host-local-auth-token-file``. The wire has no TLS, so keep the port on a network private to the job.
"""

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response

from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub.single_turn import generate
from miles.rollout.inference_rollout.host_local import (
    PROTOCOL_VERSION,
    REPLY_FIELDS,
    ROLLOUT_ROUTE,
    EngineHost,
    compute_contract_digest,
    compute_engine_hosts,
    decode_input_sample,
    find_engine_host,
    read_auth_token,
)
from miles.rollout.inference_rollout.host_local_workers import HostLocalWorkers
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.session.auth import extract_request_token, tokens_match
from miles.rollout.session.samples.codec import encode_samples
from miles.utils.args.component_rollout import InferenceRuntimeMutState
from miles.utils.arguments import parse_args
from miles.utils.http_utils import close_rollout_clients, init_http_client
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


class CompanionBusyError(RuntimeError):
    """The companion is still running a batch; the executor sends one batch per host at a time."""


@dataclass(frozen=True)
class HostLocalBatch:
    """An accepted request: what the reply echoes, and the prompt groups to generate and grade."""

    identity: dict[str, Any]
    groups: list[list[Sample]]


class LocalEngines:
    """The engines of this host; each request goes to the one with the fewest requests in flight."""

    def __init__(self, engine_urls: tuple[str, ...]) -> None:
        self._in_flight = dict.fromkeys(engine_urls, 0)

    @contextmanager
    def acquire(self) -> Iterator[str]:
        url = min(self._in_flight, key=self._in_flight.__getitem__)
        self._in_flight[url] += 1
        try:
            yield url
        finally:
            self._in_flight[url] -= 1


class HostLocalCompanion:
    """Runs the batches of one engine host with the run's generate path and reward function."""

    def __init__(
        self, args, engine_host: EngineHost, *, token: str, num_workers: int = 0, train_argv: list[str] = ()
    ) -> None:
        self._engine_host = engine_host
        self._token = token
        self._num_workers = num_workers
        self._train_argv = list(train_argv)
        self._workers: HostLocalWorkers | None = None
        self._state = GenerateState(args)
        engines = LocalEngines(engine_host.engine_urls)

        async def generate_on_local_engine(input: GenerateFnInput) -> GenerateFnOutput:
            with engines.acquire() as url:
                if self._workers is not None:
                    sample = await self._workers.generate(url, input.sample, input.sampling_params)
                    return GenerateFnOutput(samples=sample)
                return await generate(input, url=f"{url}/generate")

        # The run's generate path, sent to this host's engines instead of the router.
        self._state.generate_function = generate_on_local_engine
        self._contract = compute_contract_digest(args, sampling_params=self._state.sampling_params)
        self._running = False

    async def start(self) -> None:
        if self._num_workers:
            self._workers = await HostLocalWorkers.start(
                self._train_argv, self._engine_host.engine_urls, self._num_workers
            )

    async def close(self) -> None:
        if self._workers is not None:
            await self._workers.close()

    def authorized(self, headers: Mapping[str, str]) -> bool:
        return tokens_match(extract_request_token(headers), self._token)

    def accept(self, request: dict[str, Any]) -> HostLocalBatch:
        """Check that a request was built for this host and run configuration, and decode its samples."""
        expected = dict(protocol=PROTOCOL_VERSION, host=self._engine_host.host, contract=self._contract)
        if {key: request.get(key) for key in expected} != expected:
            raise ValueError(
                f"this companion serves {self._engine_host.host} with protocol {PROTOCOL_VERSION}, and the request "
                "was built for another host, protocol or run configuration; start the companion with the run's "
                "own arguments"
            )
        return HostLocalBatch(
            identity={key: request[key] for key in ("protocol", "host", "rollout_id", "weight_version")},
            groups=[[decode_input_sample(fields) for fields in group] for group in request["groups"]],
        )

    async def run_batch(self, batch: HostLocalBatch) -> bytes:
        """Generate and grade one batch; the reply lists the samples in the order they were sent."""
        if self._running:
            raise CompanionBusyError(f"the companion on {self._engine_host.host} is still running a batch")
        self._running = True
        try:
            samples = [sample for group in await self._generate_and_grade(batch.groups) for sample in group]
            metadata = batch.identity | {"indices": [sample.index for sample in samples]}
            return await asyncio.to_thread(encode_samples, samples, metadata, fields=REPLY_FIELDS)
        finally:
            self._running = False

    async def _generate_and_grade(self, groups: list[list[Sample]]) -> list[list[Sample]]:
        tasks = [
            asyncio.create_task(
                generate_and_rm_group(self._state, group, sampling_params=self._state.sampling_params.copy())
            )
            for group in groups
        ]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            # A failed group fails the batch: cancel the others and let them settle, so no generation outlives it.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise


def create_app(companion: HostLocalCompanion) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await companion.start()
        try:
            yield
        finally:
            await companion.close()
            await close_rollout_clients()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.post(ROLLOUT_ROUTE)
    async def rollout(request: Request) -> Response:
        if not companion.authorized(request.headers):
            raise HTTPException(status_code=401, detail="missing or wrong host-local rollout token")
        try:
            batch = companion.accept(json.loads(await request.body()))
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        try:
            reply = await companion.run_batch(batch)
        except CompanionBusyError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except Exception as error:
            logger.exception("Host-local batch failed")
            raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}"[:2000]) from error
        return Response(content=reply, media_type="application/octet-stream")

    return app


def parse_run_args(train_argv: list[str]):
    """Parse the run's train.py arguments in this process."""
    sys.argv = [sys.argv[0], *train_argv]
    return parse_args()


def prepare_rollout_args(run_args, *, engine_count: int):
    """The rollout-function arguments of a process that sends ``/generate`` to ``engine_count`` engines.

    It sizes the generate semaphore and the rollout HTTP client to those engines, as the executor does to all.
    """
    run_args.inference_runtime_mut_state.set_(InferenceRuntimeMutState(engine_count=engine_count))
    init_http_client(run_args)
    return _compute_rollout_function_config(run_args, run_args.rollout_function_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve host-local rollout batches for the engines of one host.")
    parser.add_argument(
        "--host",
        required=True,
        help="This host as --rollout-external-engine-addrs spells it; the companion listens on that address.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes that run the generate calls, each owning a share of this host's engines; "
        "0 runs them in the companion process.",
    )
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="--, then the run's train.py arguments")
    cli = parser.parse_args(argv)
    if cli.train_args[:1] != ["--"]:
        parser.error("put the run's train.py arguments after --")
    train_argv = cli.train_args[1:]
    run_args = parse_run_args(train_argv)
    if run_args.rollout_host_local_port is None:
        parser.error("the run's arguments do not set --rollout-host-local-port")
    engine_host = find_engine_host(compute_engine_hosts(run_args), cli.host)
    if not 0 <= cli.workers <= len(engine_host.engine_urls):
        parser.error(f"--workers must be in [0, {len(engine_host.engine_urls)}], the engines of this host")
    companion = HostLocalCompanion(
        prepare_rollout_args(run_args, engine_count=len(engine_host.engine_urls)),
        engine_host,
        token=read_auth_token(run_args.rollout_host_local_auth_token_file),
        num_workers=cli.workers,
        train_argv=train_argv,
    )
    logger.info(f"Host-local companion for {engine_host.host} serves engines {list(engine_host.engine_urls)}")
    uvicorn.run(create_app(companion), host=engine_host.host, port=run_args.rollout_host_local_port, access_log=False)


if __name__ == "__main__":
    main()
