"""Client for controller-managed sidecar discovery admission, with incarnation-bound grants.

Requires Dynamo's deferred-registration/admission build.
Native SGLang pause/update/resume still owns execution safety for in-flight requests.
"""

import asyncio
import enum
from dataclasses import dataclass
from typing import ClassVar

import httpx

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType
from miles.router.dynamo.config import Address
from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.workers.worker_provider.base import BaseWorkerProvider


class _AdmissionState(enum.Enum):
    NOT_ATTEMPTED = enum.auto()
    MAY_BE_PUBLISHED = enum.auto()
    WITHDRAWN = enum.auto()


@dataclass(frozen=True)
class DynamoServingRegistryFactory:
    provider: BaseWorkerProvider
    timeout_seconds: float
    require_trainer_version: bool = True

    def for_worker(self, *, worker_name: str, api_key: str | None) -> "DynamoServingRegistry":
        return DynamoServingRegistry(
            provider=self.provider,
            worker_name=worker_name,
            api_key=api_key,
            timeout_seconds=self.timeout_seconds,
            require_trainer_version=self.require_trainer_version,
        )


@dataclass
class DynamoServingRegistry:
    withdraw_before_update: ClassVar[bool] = True
    provider: BaseWorkerProvider
    worker_name: str
    api_key: str | None
    timeout_seconds: float
    require_trainer_version: bool = True
    _session: str | None = None
    _admission_state: _AdmissionState = _AdmissionState.NOT_ATTEMPTED

    @property
    def needs_cleanup(self) -> bool:
        return self._admission_state is _AdmissionState.MAY_BE_PUBLISHED

    async def _endpoint(self) -> str:
        address = (await self.provider.get_addrs(worker_name=self.worker_name))["dynamo_system"]
        return Address(host=address.host.strip("[]"), port=address.port).url

    async def _post(self, endpoint: str, action: str, payload: dict, *, deadline: asyncio.Timeout) -> dict:
        last_error = None
        try:
            while True:
                try:
                    response = await GeneralHttpClientProvider.client().post(
                        f"{endpoint}/engine/admission/{action}", json=payload, timeout=self.timeout_seconds
                    )
                    response.raise_for_status()
                    break
                except httpx.HTTPStatusError as error:
                    last_error = httpx.HTTPStatusError(
                        f"Dynamo admission {action}: {error}; response: {error.response.text[:2000]}",
                        request=error.request,
                        response=error.response,
                    )
                    status = error.response.status_code
                    # Legacy sidecars also report permanent protocol rejections as 500.
                    # Only read-only status queries retry that ambiguous response.
                    retryable = status in (408, 429, 502, 503, 504) or (status == 500 and action == "status")
                    initial_route = status == 404 and action == "status" and self._session is None
                    if not (retryable or initial_route):
                        raise last_error from error
                except httpx.TransportError as error:
                    last_error = error
                # Exact retries preserve session/revision, including when a mutation's reply was lost.
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            if deadline.expired() and last_error is not None:
                raise TimeoutError(f"Dynamo admission {action} timed out; last failure: {last_error}") from last_error
            raise
        result = response.json()
        if result.get("status") != "ok" or result.get("shutting_down"):
            raise RuntimeError(f"sidecar admission {action} failed: {result}")
        if self._session is None:
            self._session = result["session"]
        elif self._session != result["session"]:
            raise RuntimeError("sidecar restarted; the cell must be reconciled before readmission")
        return result

    async def _change_admission(self, *, admit: bool, expected_version: str | None = None) -> None:
        async with asyncio.timeout(self.timeout_seconds) as deadline:
            endpoint = await self._endpoint()
            status = await self._post(endpoint, "status", {}, deadline=deadline)
            if admit:
                while (
                    not status.get("engine_ready")
                    or status.get("observed") is None
                    or status["observed"]["weight_version"] != expected_version
                ):
                    await asyncio.sleep(0.1)
                    status = await self._post(endpoint, "status", {}, deadline=deadline)
                observed = status["observed"]
            command = {"session": status["session"], "revision": status["revision"] + 1}
            if admit:
                command["expected"] = {**observed, "weight_version": expected_version}
            await self._post(endpoint, "admit" if admit else "withdraw", command, deadline=deadline)
            while True:
                status = await self._post(endpoint, "status", {}, deadline=deadline)
                if status["session"] != command["session"] or status["revision"] != command["revision"]:
                    raise RuntimeError("sidecar restarted or admission command was superseded")
                if status.get("last_error"):
                    raise RuntimeError(f"sidecar admission failed: {status['last_error']}")
                if status["applied_revision"] == command["revision"] and status["published"] is admit:
                    if admit and (not status["admitted"] or status["expected"] != command["expected"]):
                        raise RuntimeError("sidecar admission was revoked")
                    return
                await asyncio.sleep(0.1)

    async def register(
        self,
        *,
        worker_url: str,
        worker_type: WorkerType,
        bootstrap_port: int | None,
        weight_version: str | None = None,
    ) -> None:
        # The sidecar discovers its role and bootstrap address via the local gRPC listener.
        if worker_type not in (WorkerType.REGULAR, WorkerType.PREFILL, WorkerType.DECODE):
            raise ValueError(f"Unsupported Dynamo worker role: {worker_type}")
        if weight_version is None:
            if self.require_trainer_version:
                raise ValueError("Dynamo admission requires the trainer's completed weight version")
            # Only frozen models and explicit rollout-only runs have no trainer commit.
            async with asyncio.timeout(self.timeout_seconds):
                weight_version = await SGLangApiClient(
                    server_url=worker_url, api_key=self.api_key
                ).get_weight_version()
        if not isinstance(weight_version, str) or not weight_version:
            raise ValueError("SGLang must publish a non-empty weight version before admission")
        # A failed/lost admit reply can still have published the worker. Revoke that uncertainty here.
        self._admission_state = _AdmissionState.MAY_BE_PUBLISHED
        try:
            await self._change_admission(admit=True, expected_version=weight_version)
        except BaseException as error:
            try:
                await self.unregister(worker_url=worker_url)
            except Exception as cleanup_error:
                error.add_note(f"Dynamo admission withdrawal after failed registration also failed: {cleanup_error!r}")
            raise

    async def unregister(self, *, worker_url: str) -> None:
        if self._admission_state is _AdmissionState.WITHDRAWN:
            return
        await self._change_admission(admit=False)
        self._admission_state = _AdmissionState.WITHDRAWN

    async def check_health(self, *, worker_url: str, serving: bool) -> None:
        async with asyncio.timeout(self.timeout_seconds) as deadline:
            status = await self._post(await self._endpoint(), "status", {}, deadline=deadline)
        if not status["engine_ready"]:
            raise RuntimeError("sidecar lost its healthy engine observation")
        if serving and (not status["admitted"] or status["published"] is not True):
            raise RuntimeError("sidecar serving grant was revoked")
