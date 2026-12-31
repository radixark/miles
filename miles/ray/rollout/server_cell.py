import asyncio
import dataclasses
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import Field
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType, probe_server_healthy
from miles.backends.sglang_utils.sglang_engine import build_server_url
from miles.ray.rollout.cell_state import (
    CellAddrInfo,
    CellState,
    StateDisposed,
    StateErrored,
    StateInitializing,
    StatePendingWeights,
    StateServing,
    StateUninitialized,
)
from miles.ray.rollout.engine_env_reporter import EngineEnvReporter
from miles.ray.rollout.serving_registry import ServingRegistry
from miles.utils.ft_utils.api_server.models import CellCondition, CellStatus, TriState
from miles.utils.ft_utils.health_checker import (
    ActiveAndEpoch,
    BaseHealthChecker,
    NoopHealthChecker,
    SimpleHealthChecker,
    SimpleHealthCheckerConfig,
)
from miles.utils.lora.utils import lora_base_cpu_backup_enabled
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.retry_utils import retry_until_deadline
from miles.utils.workers.launch_gate import GATE_PORT_NAME, activate_launch_gate
from miles.utils.workers.worker_provider.base import BaseWorkerProvider

logger = logging.getLogger(__name__)

SHUTDOWN_TIMEOUT = 30
UNREGISTER_FROM_ROUTER_TIMEOUT = 120
INITIALIZING_TIMEOUT_SECONDS = 1800.0
ABORT_REQUEST_TIMEOUT_SECONDS = 30.0
STARTUP_PROBE_WAIT_PER_TICK_SECONDS = 5.0
STARTUP_PROBE_CLIENT_MARGIN_SECONDS = 5.0
STARTUP_PROBE_CONNECT_TIMEOUT_SECONDS = 5.0


class ServerCellMetadata(FrozenStrictBaseModel):
    model_id: str
    worker_type: WorkerType
    cell_id: str
    num_gpus_per_engine: int
    gpu_offset: int
    # keys are kept out of repr, which tracebacks and validation errors print
    sglang_api_key: str | None = Field(repr=False)
    # an engine miles launches: the flag it is launched with; an external engine: also SGLANG_ADMIN_API_KEY
    sglang_admin_api_key: str | None = Field(default=None, repr=False)
    worker_name: str
    needs_offload: bool
    update_weights: bool
    health_check_timeout_seconds: float
    workers_hash: str


@dataclass
class ServerCell:
    args: Any
    meta: ServerCellMetadata
    serving_registry: ServingRegistry
    provider: BaseWorkerProvider
    health_checker_activeness: Callable[[], ActiveAndEpoch] = lambda: ActiveAndEpoch(active=True, epoch=0)
    _health_checker: BaseHealthChecker = dataclasses.field(init=False)
    _env_reporter: EngineEnvReporter = dataclasses.field(init=False)
    _state: CellState = dataclasses.field(default_factory=StateUninitialized)
    kv_released: bool = dataclasses.field(default=False, init=False)
    _driver_paused: bool = dataclasses.field(default=False, init=False)
    _startup_probe: asyncio.Task[bool] | None = dataclasses.field(default=None, init=False)

    def __post_init__(self) -> None:
        self._env_reporter = EngineEnvReporter(interval_seconds=self.args.env_report_interval_seconds)
        self._health_checker = create_rollout_cell_health_checker(
            args=self.args,
            name=f"rollout-cell-{self.meta.cell_id}",
            get_api_client=lambda: self.api_client,
            get_activeness=self._get_health_checker_active_and_epoch,
            check_serving=self._check_serving_health,
        )
        self._health_checker.start()

    def _get_health_checker_active_and_epoch(self) -> ActiveAndEpoch:
        controller_active_and_epoch = self.health_checker_activeness()
        cell_active = isinstance(self._state, (StatePendingWeights, StateServing))
        return ActiveAndEpoch(
            active=cell_active and controller_active_and_epoch.active, epoch=controller_active_and_epoch.epoch
        )

    async def _check_serving_health(self) -> None:
        await self.serving_registry.check_health(worker_url=self.server_url, serving=self.is_serving)

    def __del__(self) -> None:
        assert isinstance(self._state, StateDisposed), (
            f"ServerCell {self.meta.cell_id} was garbage collected without dispose() ({self._state=}); "
            "every cell must be disposed so its health checker task is stopped"
        )

    def cell_status(self) -> CellStatus:
        match self._state:
            case StateUninitialized() | StateInitializing():
                return compute_pending_rollout_cell_status(
                    past_startup_deadline=self.is_initializing_past_deadline, workers_hash=self.meta.workers_hash
                )

            case StatePendingWeights() | StateServing():
                return CellStatus(
                    phase="Running",
                    conditions=[
                        CellCondition.allocated(TriState.TRUE),
                        CellCondition.from_health_checker_status(self._health_checker.status),
                        CellCondition.serving(TriState.TRUE if self.is_serving else TriState.FALSE),
                    ],
                    workers_hash=self.meta.workers_hash,
                )

            case StateErrored():
                return CellStatus(
                    phase="Running",
                    conditions=[
                        CellCondition.allocated(TriState.TRUE),
                        CellCondition.healthy(TriState.FALSE, reason="CellErrored"),
                        CellCondition.serving(TriState.FALSE),
                    ],
                    workers_hash=self.meta.workers_hash,
                )

            case StateDisposed():
                return CellStatus(
                    phase="Suspended",
                    conditions=[CellCondition.allocated(TriState.FALSE)],
                    workers_hash=self.meta.workers_hash,
                )

            case _:
                raise NotImplementedError(f"Unknown state: {self._state}")

    @property
    def is_uninitialized(self) -> bool:
        return isinstance(self._state, StateUninitialized)

    @property
    def is_initializing(self) -> bool:
        return isinstance(self._state, StateInitializing)

    @property
    def is_pending_weights_or_serving(self) -> bool:
        return isinstance(self._state, (StatePendingWeights, StateServing))

    @property
    def is_pending_weights(self) -> bool:
        return isinstance(self._state, StatePendingWeights)

    @property
    def is_serving(self) -> bool:
        return isinstance(self._state, StateServing)

    @property
    def is_errored(self) -> bool:
        return isinstance(self._state, StateErrored)

    @property
    def is_initializing_past_deadline(self) -> bool:
        return self.is_initializing and time.monotonic() - self._state.start_time >= INITIALIZING_TIMEOUT_SECONDS

    @property
    def addr_info(self) -> CellAddrInfo:
        assert isinstance(self._state, (StateInitializing, StatePendingWeights, StateServing))
        return self._state.addr_info

    @property
    def server_url(self) -> str:
        return self.addr_info.server_url

    def _build_api_client(self, server_url: str) -> SGLangApiClient:
        return SGLangApiClient(
            server_url=server_url, api_key=self.meta.sglang_api_key, admin_api_key=self.meta.sglang_admin_api_key
        )

    @property
    def api_client(self) -> SGLangApiClient:
        return self._build_api_client(self.server_url)

    async def init(self) -> None:
        assert isinstance(self._state, StateUninitialized), f"{self._state=}"
        addr_info = await self._compute_addr_info()
        if addr_info.gate_url is not None:
            await activate_launch_gate(resolve_gate_url=self._compute_gate_url, worker_name=self.meta.worker_name)
            # The pod may have been recreated at a new address while its gate was awaited.
            addr_info = await self._compute_addr_info()
        self._change_state(
            "init", StateUninitialized, StateInitializing(addr_info=addr_info, start_time=time.monotonic())
        )

    async def tick(self) -> None:
        if isinstance(self._state, StateInitializing):
            await self._tick_when_initializing()
        await self._report_env_if_due()

    async def _report_env_if_due(self) -> None:
        if not self.is_pending_weights_or_serving:
            return
        await self._env_reporter.report_if_due(
            cell_id=self.meta.cell_id,
            workers_hash=self.meta.workers_hash,
            server_url=self.server_url,
            api_client=self.api_client,
        )

    async def _tick_when_initializing(self) -> None:
        addr_info = self._state.addr_info
        if not await self._probe_startup_health(addr_info):
            return

        if self.args.check_weight_update_equal and self.meta.update_weights and not self._state.weights_snapshotted:
            await self.check_weights(
                action="snapshot",
                allow_quant_error=False,
                selector=self.args.check_weight_update_selector,
                skip_list=None,
            )
            self._change_state(
                "record_weight_snapshot",
                StateInitializing,
                self._state.model_copy(update={"weights_snapshotted": True}),
            )

        if self.meta.needs_offload:
            api_client = self._build_api_client(addr_info.server_url)
            if lora_base_cpu_backup_enabled(self.args):
                # Pausing the weights would copy the whole base into the engine's host backup while
                # the sleeping trainer holds its own; they are resumed right after anyway.
                await api_client.release_memory_occupation(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])
            else:
                await api_client.release_memory_occupation()
                await api_client.resume_memory_occupation(tags=[GPU_MEMORY_TYPE_WEIGHTS])

            self.kv_released = True

        serve_without_weight_update: bool = not self.meta.update_weights or self.args.debug_rollout_only
        if not serve_without_weight_update and self.args.check_weight_update_equal:
            await self.check_weights(
                action="reset_tensors",
                allow_quant_error=False,
                selector=self.args.check_weight_update_selector,
                skip_list=self.args.check_weight_update_skip_list,
            )

        if serve_without_weight_update:
            await self._register_with_router(addr_info=addr_info)

        self._change_state("mark_pending_weights", StateInitializing, StatePendingWeights(addr_info=addr_info))

        if serve_without_weight_update:
            self._mark_serving()

    async def _probe_startup_health(self, addr_info: CellAddrInfo) -> bool:
        # Each /health_generate is a request the engine must finish, so only one is in flight at a time.
        if self._startup_probe is None:
            self._startup_probe = asyncio.create_task(
                probe_server_healthy(
                    server_url=addr_info.server_url,
                    api_key=self.meta.sglang_api_key,
                    timeout=httpx.Timeout(
                        self.meta.health_check_timeout_seconds + STARTUP_PROBE_CLIENT_MARGIN_SECONDS,
                        connect=STARTUP_PROBE_CONNECT_TIMEOUT_SECONDS,
                    ),
                )
            )
        done, _ = await asyncio.wait({self._startup_probe}, timeout=STARTUP_PROBE_WAIT_PER_TICK_SECONDS)
        if not done:
            return False
        probe, self._startup_probe = self._startup_probe, None
        return probe.result()

    async def mark_weights_ready(self, *, weight_version: str | None = None) -> None:
        assert isinstance(self._state, StatePendingWeights), f"{self._state=}"
        if self.serving_registry.withdraw_before_update and (self.kv_released or self._driver_paused):
            # Keep the version private until the driver restores memory and resumes generation.
            if weight_version is None:
                raise ValueError("Deferred admission requires a completed weight version")
            self._change_state(
                "defer_admission",
                StatePendingWeights,
                self._state.model_copy(update={"pending_admission_version": weight_version}),
            )
            return
        if self.args.use_rollout_routing_replay_forcing:
            await self._check_routed_experts_forcing_capability()
        await self._register_with_router(addr_info=self._state.addr_info, weight_version=weight_version)
        self._mark_serving()

    async def _check_routed_experts_forcing_capability(self) -> None:
        """Refuse to publish an engine without forcing: Miles drops launch args an older SGLang does not know."""
        capability = (await self.api_client.get_server_info()).get("routed_experts_forcing")
        if (capability or {}).get("version", 0) < 1:
            raise RuntimeError(
                f"--use-rollout-routing-replay-forcing: engine {self.server_url} (cell {self.meta.cell_id}) reports "
                f"no routed_experts_forcing capability in /server_info (got {capability!r}); it needs an SGLang "
                "with routed-experts forcing, launched with --enable-routed-experts-forcing"
            )

    async def prepare_weight_update(self) -> None:
        if self.serving_registry.withdraw_before_update:
            await self.serving_registry.unregister(worker_url=self.server_url)
            if self.is_serving:
                self._change_state(
                    "withdraw_for_weight_update", StateServing, StatePendingWeights(addr_info=self._state.addr_info)
                )

    async def _register_with_router(self, addr_info: CellAddrInfo, *, weight_version: str | None = None) -> None:
        await self.serving_registry.register(
            worker_url=addr_info.server_url,
            worker_type=self.meta.worker_type,
            bootstrap_port=addr_info.bootstrap_port,
            weight_version=weight_version,
        )

    async def mark_errored(self) -> None:
        if isinstance(self._state, (StateErrored, StateDisposed)):
            return
        await self._leave_service()
        self._change_state(
            "mark_errored", (StatePendingWeights, StateServing), StateErrored(addr_info=self._state.addr_info)
        )

    async def dispose(self) -> None:
        try:
            await self._leave_service()
        except Exception:
            logger.warning(
                f"Unregistering cell {self.meta.cell_id} from the router failed, disposing anyway", exc_info=True
            )
            self._health_checker.stop()
        if self._startup_probe is not None:
            self._startup_probe.cancel()
        self._change_state(
            "dispose",
            (StateUninitialized, StateInitializing, StatePendingWeights, StateServing, StateErrored, StateDisposed),
            StateDisposed(),
        )

    async def _leave_service(self) -> None:
        if self.is_serving or self.serving_registry.needs_cleanup:
            await self._unregister_from_router()
        self._health_checker.stop()

    async def _unregister_from_router(self) -> None:
        await retry_until_deadline(
            lambda _: self.serving_registry.unregister(worker_url=self.server_url),
            total_seconds=UNREGISTER_FROM_ROUTER_TIMEOUT,
            attempt_seconds=SHUTDOWN_TIMEOUT,
            retry_on=Exception,
            log_fields={"cell": self.meta.cell_id},
        )

    async def _compute_addr_info(self) -> CellAddrInfo:
        master_addrs = await self.provider.get_addrs(worker_name=self.meta.worker_name)
        primary = master_addrs["primary"]
        gate = master_addrs.get(GATE_PORT_NAME)
        return CellAddrInfo(
            server_url=build_server_url(host=primary.host, port=primary.port),
            bootstrap_port=x.port if (x := master_addrs.get("disaggregation_bootstrap")) else None,
            gate_url=build_server_url(host=gate.host, port=gate.port) if gate else None,
        )

    async def _compute_gate_url(self) -> str:
        gate_url = (await self._compute_addr_info()).gate_url
        assert gate_url is not None, f"{self.meta.worker_name} no longer publishes a gate port"
        return gate_url

    def _mark_serving(self) -> None:
        self._change_state("mark_serving", StatePendingWeights, StateServing(addr_info=self.addr_info))

    # TODO: unify w/ trainer `change_state`
    def _change_state(
        self,
        debug_name: str,
        old_state_cls: type[CellState] | tuple[type[CellState], ...],
        new_state: CellState,
    ) -> None:
        logger.info(f"Cell {self.meta.cell_id} {debug_name} start old={self._state}")
        assert isinstance(self._state, old_state_cls), f"{self._state=}"
        self._state = new_state
        logger.info(f"Cell {self.meta.cell_id} {debug_name} end new={self._state}")

    async def offload(self, tags: list[str] | None):
        result = await self.api_client.release_memory_occupation(tags=tags)
        if not tags or GPU_MEMORY_TYPE_KV_CACHE in tags:
            self.kv_released = True
        return result

    async def onload(self, tags: list[str] | None):
        result = await self.api_client.resume_memory_occupation(tags=tags)
        if not tags or GPU_MEMORY_TYPE_KV_CACHE in tags:
            self.kv_released = False
            await self._maybe_admit()
        return result

    async def _maybe_admit(self) -> None:
        if self.kv_released or self._driver_paused or not isinstance(self._state, StatePendingWeights):
            return
        if (version := self._state.pending_admission_version) is not None:
            try:
                await self.mark_weights_ready(weight_version=version)
            except BaseException:
                await self.mark_errored()
                raise

    async def pause_generation(self, mode: str):
        if self.meta.update_weights:
            await self.prepare_weight_update()
        result = await self.api_client.pause_generation(mode=mode)
        self._driver_paused = True
        return result

    async def continue_generation(self):
        result = await self.api_client.continue_generation()
        self._driver_paused = False
        await self._maybe_admit()
        return result

    async def flush_cache(self):
        return await self.api_client.flush_cache()

    async def upsert_lora_adapter(self, lora_name: str, lora_path: str):
        # bounded: the caller holds the controller lock, which the health tick needs to replace a hung engine
        return await self.api_client.load_lora_adapter(lora_name, lora_path, upsert=True, timeout=300.0)

    async def abort_all(self):
        return await self.api_client.abort_all_requests(timeout=ABORT_REQUEST_TIMEOUT_SECONDS)

    async def check_weights(self, action: str, allow_quant_error: bool, selector: str, skip_list: list[str] | None):
        return await self.api_client.check_weights(
            action=action, allow_quant_error=allow_quant_error, selector=selector, skip_list=skip_list
        )


def compute_nodes_per_engine(*, num_gpus_per_engine: int, num_gpus_per_node: int) -> int:
    return max(1, num_gpus_per_engine // num_gpus_per_node)


def create_rollout_cell_health_checker(
    *,
    args: Any,
    name: str,
    get_api_client: Callable[[], SGLangApiClient],
    get_activeness: Callable[[], ActiveAndEpoch],
    check_serving: Callable[[], Awaitable[None]] | None = None,
) -> BaseHealthChecker:
    if "rollout" not in args.ft_components:
        return NoopHealthChecker()

    config = SimpleHealthCheckerConfig.from_args(args, prefix="rollout_health_check")

    async def _check() -> None:
        await get_api_client().health_generate(timeout=config.timeout)
        if check_serving is not None:
            await check_serving()

    return SimpleHealthChecker(name=name, check_fn=_check, get_activeness=get_activeness, config=config)


def compute_pending_rollout_cell_status(*, workers_hash: str, past_startup_deadline: bool = False) -> CellStatus:
    return CellStatus(
        phase="Pending",
        conditions=[
            CellCondition.allocated(TriState.TRUE),
            *(
                [CellCondition.healthy(TriState.FALSE, reason="StartupDeadlineExceeded")]
                if past_startup_deadline
                else []
            ),
        ],
        workers_hash=workers_hash,
    )
