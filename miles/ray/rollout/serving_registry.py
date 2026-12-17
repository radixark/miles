from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Protocol

from miles.backends.sglang_utils.sglang_api_client import WorkerType

if TYPE_CHECKING:
    from miles.backends.sglang_utils.sglang_router_api_client import SGLangRouterApiClient


class ServingRegistry(Protocol):
    withdraw_before_update: bool

    @property
    def needs_cleanup(self) -> bool: ...

    async def register(
        self,
        *,
        worker_url: str,
        worker_type: WorkerType,
        bootstrap_port: int | None,
        weight_version: str | None = None
    ) -> None: ...

    async def unregister(self, *, worker_url: str) -> None: ...

    async def check_health(self, *, worker_url: str, serving: bool) -> None: ...


class ServingRegistryFactory(Protocol):
    def for_worker(self, *, worker_name: str, api_key: str | None) -> ServingRegistry: ...


@dataclass(frozen=True)
class SGLangServingRegistry:
    withdraw_before_update: ClassVar[bool] = False
    needs_cleanup: ClassVar[bool] = False
    client: "SGLangRouterApiClient"
    api_key: str | None = field(default=None, repr=False)

    def for_worker(self, *, worker_name: str, api_key: str | None) -> "SGLangServingRegistry":
        if api_key == self.api_key:
            return self
        return SGLangServingRegistry(client=self.client, api_key=api_key)

    async def register(
        self,
        *,
        worker_url: str,
        worker_type: WorkerType,
        bootstrap_port: int | None,
        weight_version: str | None = None
    ) -> None:
        kwargs: dict[str, object] = dict(
            worker_url=worker_url,
            worker_type=worker_type,
            bootstrap_port=bootstrap_port,
        )
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key
        await self.client.add_worker(**kwargs)

    async def unregister(self, *, worker_url: str) -> None:
        await self.client.remove_worker(worker_url=worker_url)

    async def check_health(self, *, worker_url: str, serving: bool) -> None:
        pass
