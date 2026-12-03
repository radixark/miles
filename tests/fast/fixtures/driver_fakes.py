import asyncio
from collections import defaultdict
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from miles.utils.data import RolloutDataPack
from miles.utils.ft_utils.api_server.models import SavedLoopSettings
from miles.utils.object_store import (
    BaseObjectStore,
    ObjectStoreGetResult,
    StoreObjectRef,
    ValueSpec,
    _MooncakeStoreObjectRef,
)

TAKE_OVER_GATE_EVENTS = ["rollout_components", "training_models", "inference_take_over"]


class FakeRemoteMethod:
    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)


class FakeWorkerManager:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.killed: list[object] = []
        self.shutdown = SimpleNamespace(remote=self._shutdown)

    async def _shutdown(self) -> None:
        self.events.append("manager_shutdown")

    def kill(self, handle: object) -> None:
        self.killed.append(handle)
        self.events.append("manager_kill")


class FakeRolloutExecutor:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self._disposed = False
        self.generation_gates: dict[int, asyncio.Event] = {}
        self.generation_errors: list[BaseException | None] = []
        self.generation_packs: list[RolloutDataPack] = []
        self.get = FakeRemoteMethod(self._get)
        self.eval = FakeRemoteMethod(self._eval)
        self.save = FakeRemoteMethod(self._save)
        self.saved_loop_settings: dict[int, SavedLoopSettings | None] = {}
        self.read_loop_settings = FakeRemoteMethod(self._read_loop_settings)
        self.report_eval_skip = FakeRemoteMethod(self._report_eval_skip)
        self.released: list[int] = []
        self.release = FakeRemoteMethod(self._release)

    async def _get(self, rollout_id: int) -> RolloutDataPack:
        self.events.append(f"generate_start:{rollout_id}")
        if (gate := self.generation_gates.get(rollout_id)) is not None:
            await gate.wait()
        if self.generation_errors and (error := self.generation_errors.pop(0)) is not None:
            self.events.append(f"generate_failed:{rollout_id}")
            raise error
        pack = self.generation_packs.pop(0) if self.generation_packs else RolloutDataPack()
        self.events.append(f"generate_done:{rollout_id}")
        return pack

    async def _eval(self, rollout_id: int, **_kwargs: Any) -> None:
        self.events.append(f"eval:{rollout_id}")

    async def _save(
        self,
        rollout_id: int,
        completed_rollout_ids: dict[str, int] | None = None,
        *,
        loop_settings: SavedLoopSettings | None,
    ) -> None:
        self.events.append(f"executor_save:{rollout_id}")
        self.saved_loop_settings[rollout_id] = loop_settings

    async def _read_loop_settings(self, rollout_id: int, *, load: str | None) -> SavedLoopSettings | None:
        return self.saved_loop_settings.get(rollout_id) if load is not None else None

    async def _release(self, rollout_id: int) -> None:
        self.released.append(rollout_id)

    async def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        await self._dispose()

    async def _dispose(self) -> None:
        self.events.append("executor_dispose")

    async def _report_eval_skip(self, rollout_id: int, reason: str) -> None:
        self.events.append(f"eval_skip:{rollout_id}:{reason}")


class FakeInferenceController:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.check_weights_calls: list[dict[str, Any]] = []

    async def prepare_rollout(self, rollout_id: int) -> None:
        self.events.append(f"prepare_rollout:{rollout_id}")

    async def prepare_eval(self) -> None:
        self.events.append("prepare_eval")

    async def check_weights(self, **kwargs: Any) -> None:
        self.check_weights_calls.append(kwargs)
        self.events.append("check_weights")

    async def onload_kv(self) -> None:
        self.events.append("onload_kv")

    async def onload_weights(self) -> None:
        self.events.append("onload_weights")

    async def offload(self, tags: list[str]) -> None:
        self.events.append(f"offload:{','.join(tags)}")

    async def dispose(self) -> None:
        self.events.append("inference_dispose")


class FakeTrainingModel:
    def __init__(self, events: list[str], role: str) -> None:
        self.events = events
        self.role = role
        self.trained: list[int] = []
        self.saved: list[int] = []
        self.profile_refusals: list[str] = []
        self.external_data: dict[int, Any] = {}
        self.train_outputs: dict[int, Any] = {}
        self.train_started: dict[int, asyncio.Event] = defaultdict(asyncio.Event)
        self.consume_external_data: Callable[[Any], None] | None = None

    async def train(self, rollout_id: int, rollout_data: Any, external_data: Any = None) -> Any:
        self.events.append(f"{self.role}_train:{rollout_id}")
        self.trained.append(rollout_id)
        self.external_data[rollout_id] = external_data
        if (consume := self.consume_external_data) is not None:
            consume(external_data)
        self.train_started[rollout_id].set()
        return self.train_outputs.get(rollout_id, f"{self.role}-values-{rollout_id}")

    async def request_profile(self, request: Any) -> list[str]:
        self.events.append(f"{self.role}_request_profile:{request.target}")
        return self.profile_refusals

    async def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        self.events.append(f"{self.role}_save:{rollout_id}")
        self.saved.append(rollout_id)

    async def export_hf(self, rollout_id: int, path: str) -> None:
        self.events.append(f"{self.role}_export_hf:{rollout_id}")

    async def offload(self) -> None:
        self.events.append(f"{self.role}_offload")

    async def onload(self) -> None:
        self.events.append(f"{self.role}_onload")

    async def clear_memory(self) -> None:
        self.events.append(f"{self.role}_clear_memory")

    async def dispose(self) -> None:
        self.events.append(f"{self.role}_dispose")


class FakeObjectStore(BaseObjectStore):
    def __init__(self) -> None:
        self._values: dict[StoreObjectRef, Any] = {}
        self.consumed: list[StoreObjectRef] = []

    def put(self, value: Any, value_spec: dict[str, ValueSpec] | None = None) -> StoreObjectRef:
        ref = _MooncakeStoreObjectRef(payload=f"fake-object-{len(self._values)}")
        self._values[ref] = value
        return ref

    def get(self, ref: StoreObjectRef) -> ObjectStoreGetResult:
        value = self._values[ref]
        self.consumed.append(ref)
        return ObjectStoreGetResult(value=value, release_fn=lambda _value: None)

    def remove(self, ref: StoreObjectRef) -> None:
        del self._values[ref]

    def contains(self, ref: StoreObjectRef) -> bool:
        return ref in self._values
