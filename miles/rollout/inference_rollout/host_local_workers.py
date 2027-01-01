"""Worker processes of a host-local companion (``host_local_companion --workers N``).

Without workers a companion runs the generate call of every sample on its own event loop: prompt tokenization,
the ``/generate`` exchange and response parsing. With ``--workers N`` it starts N spawned processes, each with
its own event loop and rollout HTTP client, and gives each a share of the host's engines: engine ``i`` belongs to
worker ``i % N``. The companion still picks the least busy engine for each sample and grades it; only the
generate call moves, to the worker that owns the chosen engine. A worker that dies fails the requests of its
engines, and nothing falls back to generating in the companion.

Messages between the companion and its own workers are pickles behind an 8-byte length, over a socket pair.
"""

import asyncio
import itertools
import logging
import multiprocessing
import pickle
import signal
import socket
import struct
from typing import Any

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_hub.single_turn import generate
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState
from miles.utils.http_utils import close_rollout_clients
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

_FRAME_HEADER = struct.Struct("!Q")
# A worker parses the run's arguments and loads the tokenizer before it is ready.
_READY_TIMEOUT_S = 600.0
_JOIN_TIMEOUT_S = 10.0


class HostLocalWorkerError(RuntimeError):
    """A worker process exited or broke its connection; the requests of its engines fail."""


def _frame(message: tuple) -> bytes:
    data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    return _FRAME_HEADER.pack(len(data)) + data


async def _read_frame(reader: asyncio.StreamReader) -> tuple:
    (size,) = _FRAME_HEADER.unpack(await reader.readexactly(_FRAME_HEADER.size))
    return pickle.loads(await reader.readexactly(size))


def _picklable(error: Exception) -> Exception:
    try:
        pickle.loads(pickle.dumps(error))  # some exceptions pickle but cannot be rebuilt, e.g. httpx.HTTPStatusError
        return error
    except Exception:
        return RuntimeError(f"generate failed in a host-local worker: {error!r}")


def _worker_main(sock: socket.socket, train_argv: list[str], engine_urls: tuple[str, ...], index: int) -> None:
    """Entry point of a spawned worker: the run's generate path for the engines it owns."""
    # Local: the companion module imports this one; the spawned interpreter needs the companion's setup.
    from miles.rollout.inference_rollout.host_local_companion import parse_run_args, prepare_rollout_args

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the companion stops its workers by closing their connection
    args = prepare_rollout_args(parse_run_args(train_argv), engine_count=len(engine_urls))
    configure_logger_raw(f"host-local-worker-{index}")
    asyncio.run(_serve(sock, GenerateState(args)))


async def _serve(sock: socket.socket, state: GenerateState) -> None:
    reader, writer = await asyncio.open_unix_connection(sock=sock)
    tasks: dict[int, asyncio.Task] = {}

    async def run(request_id: int, url: str, sample: Sample, sampling_params: dict[str, Any]) -> None:
        try:
            input = GenerateFnInput(state=state, sample=sample, sampling_params=sampling_params, evaluation=False)
            message = ("done", request_id, (await generate(input, url=f"{url}/generate")).samples)
        except Exception as error:
            message = ("error", request_id, _picklable(error))
        finally:
            tasks.pop(request_id, None)
        writer.write(_frame(message))
        try:
            await writer.drain()
        except ConnectionError:
            pass  # the companion is gone; the read loop sees EOF and stops this worker

    writer.write(_frame(("ready", None, None)))
    await writer.drain()
    try:
        while True:
            try:
                kind, request_id, payload = await _read_frame(reader)
            except (asyncio.IncompleteReadError, ConnectionError):
                break  # the companion closed the connection or exited
            if kind == "generate":
                tasks[request_id] = asyncio.create_task(run(request_id, *payload))
            elif kind == "cancel" and (task := tasks.get(request_id)) is not None:
                task.cancel()  # closes the engine connection, as cancelling an in-process request does
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        await close_rollout_clients()
        writer.close()


class _Worker:
    """The companion's end of one worker process."""

    def __init__(self, *, index: int, engine_urls: tuple[str, ...], process, sock: socket.socket) -> None:
        self.index = index
        self.engine_urls = engine_urls
        self.process = process
        self._sock = sock
        self._writer: asyncio.StreamWriter | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._request_ids = itertools.count()
        self._reader_task: asyncio.Task | None = None
        self._failure: str | None = None
        self._closing = False

    async def connect(self) -> None:
        reader, self._writer = await asyncio.open_unix_connection(sock=self._sock)
        try:
            ready = await asyncio.wait_for(_read_frame(reader), _READY_TIMEOUT_S)
        except (asyncio.IncompleteReadError, ConnectionError, TimeoutError) as error:
            raise HostLocalWorkerError(f"{self} did not start: {error!r}") from error
        if ready[0] != "ready":
            raise HostLocalWorkerError(f"{self} sent {ready[0]!r} instead of ready")
        self._reader_task = asyncio.create_task(self._read_replies(reader))

    async def generate(self, url: str, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
        if self._failure is not None:
            raise HostLocalWorkerError(self._failure)
        request_id = next(self._request_ids)
        future = self._pending[request_id] = asyncio.get_running_loop().create_future()
        try:
            self._writer.write(_frame(("generate", request_id, (url, sample, sampling_params))))
            await self._writer.drain()
        except ConnectionError as error:  # the worker died before the reply reader saw EOF
            self._pending.pop(request_id, None)
            self._fail(f"exited or broke its connection ({error!r})")
            raise HostLocalWorkerError(self._failure) from error
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            raise
        try:
            return await future
        except asyncio.CancelledError:
            if self._pending.pop(request_id, None) is not None and self._failure is None:
                self._writer.write(_frame(("cancel", request_id, None)))
            raise

    async def _read_replies(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                kind, request_id, value = await _read_frame(reader)
                future = self._pending.pop(request_id, None)
                if future is None or future.done():
                    continue  # cancelled here after the worker had answered
                if kind == "done":
                    future.set_result(value)
                else:
                    future.set_exception(value)
        except asyncio.CancelledError:
            self._fail("was shut down")
            raise
        except Exception as error:  # EOF once the worker exits or is killed, or a broken frame
            self._fail(f"exited or broke its connection ({error!r})")

    def _fail(self, reason: str) -> None:
        if self._failure is None:
            self._failure = f"{self} {reason}; the requests of engines {list(self.engine_urls)} fail"
            if not self._closing:
                logger.error(self._failure)
        for future in self._pending.values():
            if not future.done():
                future.set_exception(HostLocalWorkerError(self._failure))
        self._pending.clear()

    async def close(self) -> None:
        self._closing = True
        if self._reader_task is not None:
            self._reader_task.cancel()
            await asyncio.gather(self._reader_task, return_exceptions=True)
        (self._writer or self._sock).close()  # EOF tells the worker to stop
        await asyncio.to_thread(self.process.join, _JOIN_TIMEOUT_S)
        if self.process.is_alive():
            logger.warning(f"{self} did not stop; terminating it")
            self.process.terminate()
            await asyncio.to_thread(self.process.join, _JOIN_TIMEOUT_S)
            if self.process.is_alive():
                self.process.kill()
                await asyncio.to_thread(self.process.join)

    def __str__(self) -> str:
        return f"host-local worker {self.index} (pid {self.process.pid})"


class HostLocalWorkers:
    """A companion's worker processes, and which worker owns each engine of the host."""

    def __init__(self, workers: list[_Worker]) -> None:
        self._workers = workers
        self._owner = {url: worker for worker in workers for url in worker.engine_urls}

    @classmethod
    async def start(cls, train_argv: list[str], engine_urls: tuple[str, ...], count: int) -> "HostLocalWorkers":
        if not 1 <= count <= len(engine_urls):
            raise ValueError(f"--workers must be in [1, {len(engine_urls)}], one engine or more each; got {count}")
        context = multiprocessing.get_context("spawn")  # never fork: the companion runs threads and a loop
        workers = []
        try:
            for index in range(count):
                parent, child = socket.socketpair()
                owned = engine_urls[index::count]
                process = context.Process(
                    target=_worker_main,
                    args=(child, train_argv, owned, index),
                    name=f"host-local-worker-{index}",
                    daemon=True,
                )
                process.start()
                child.close()  # the worker holds the other end, so its exit is EOF on ours
                workers.append(_Worker(index=index, engine_urls=owned, process=process, sock=parent))
            await asyncio.gather(*(worker.connect() for worker in workers))
        except BaseException:
            await asyncio.gather(*(worker.close() for worker in workers), return_exceptions=True)
            raise
        for worker in workers:
            logger.info(f"{worker} serves engines {list(worker.engine_urls)}")
        return cls(workers)

    async def generate(self, url: str, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
        """Run the generate call of ``sample`` on engine ``url`` in the worker that owns the engine."""
        return await self._owner[url].generate(url, sample, sampling_params)

    async def close(self) -> None:
        await asyncio.gather(*(worker.close() for worker in self._workers))
