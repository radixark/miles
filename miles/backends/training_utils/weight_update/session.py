"""Engine-side RPCs for a weight-update session.

The session frame is: pause -> begin -> (transfer) -> end -> set version ->
resume. Callers gate driver-only calls (typically global rank 0) themselves.
"""

import asyncio
import logging
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from typing import Any

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
from miles.utils import async_utils
from miles.utils.arguments import driver_owns_generation_pause

logger = logging.getLogger(__name__)


def _partition_pd_updaters(
    cell_updaters: Sequence[_RolloutCellUpdater],
) -> tuple[list[_RolloutCellUpdater], list[_RolloutCellUpdater]]:
    """Split updaters into (prefill/regular, decode) so PD pause/resume runs Prefill before Decode."""
    prefill_and_other = [u for u in cell_updaters if u.worker_type != WorkerType.DECODE]
    decode = [u for u in cell_updaters if u.worker_type == WorkerType.DECODE]
    return prefill_and_other, decode


def _run_pd_ordered(
    cell_updaters: Sequence[_RolloutCellUpdater],
    submit_fn: Callable[[_RolloutCellUpdater], Future[Any]],
) -> None:
    """Run Prefill/regular updaters to completion before Decode; still issue Decode if the first phase fails."""
    first_error: Exception | None = None
    for phase_updaters in _partition_pd_updaters(cell_updaters):
        if not phase_updaters:
            continue
        try:
            async_utils.wait_futures([submit_fn(updater) for updater in phase_updaters])
        except Exception as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def maybe_pause_engines(args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater]) -> None:
    """Quiesce the engines for a weight write (Prefill before Decode in PD mode).

    in_place pausing freezes requests and resumes them against their existing
    KV cache, so flushing would discard exactly what that mode preserves.
    """
    if driver_owns_generation_pause(args):
        return
    mode = args.pause_generation_mode
    _run_pd_ordered(cell_updaters, lambda updater: updater.submit_client_call("pause_generation", mode=mode))
    if mode != "in_place":
        _run_pd_ordered(cell_updaters, lambda updater: updater.submit_client_call("flush_cache"))


def pause_pipeline_parallel_engines(args: Namespace, engines: Sequence[SGLangApiClient]) -> list[SGLangApiClient]:
    """Pause the pipeline-parallel engines before they join a weight-update group; return those paused.

    A PP engine agrees on a weight-update control request across its stages: the stage that takes the
    group init blocks in that collective, while the next stage blocks receiving an in-flight micro-batch
    and never reaches it. Pausing first leaves no micro-batch in flight. Each engine reports its own
    ``pp_size``, so eval, reference and external engines with another PP are handled per engine. If a
    pause fails, the engines already paused are resumed before the error is raised.
    """
    if not engines or driver_owns_generation_pause(args):
        return []
    infos = async_utils.wait_futures([async_utils.submit(engine.get_server_info()) for engine in engines])
    pipelined = [engine for engine, info in zip(engines, infos, strict=True) if int(info.get("pp_size") or 1) > 1]
    if not pipelined:
        return []

    async def pause_all() -> list[object]:
        calls = [engine.pause_generation(mode=args.pause_generation_mode) for engine in pipelined]
        return await asyncio.gather(*calls, return_exceptions=True)

    results = async_utils.run(pause_all())
    failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        paused = [
            engine for engine, result in zip(pipelined, results, strict=True) if not isinstance(result, BaseException)
        ]
        resume_engines(paused, raise_errors=False)
        raise failures[0]
    return pipelined


def resume_engines(engines: Sequence[SGLangApiClient], *, raise_errors: bool = True) -> None:
    """Resume ``engines``. With ``raise_errors=False`` a failed resume is only logged, so it cannot hide the
    error that led here (an engine that died in the join also fails its resume)."""
    if not engines:
        return

    async def resume_all() -> list[object]:
        return await asyncio.gather(*(engine.continue_generation() for engine in engines), return_exceptions=True)

    failures = []
    for engine, result in zip(engines, async_utils.run(resume_all()), strict=True):
        if isinstance(result, BaseException):
            logger.error("continue_generation failed on %s", engine.server_url, exc_info=result)
            failures.append(result)
    if failures and raise_errors:
        raise failures[0]


def _lost_pd_role(cell_updaters: Sequence[_RolloutCellUpdater]) -> bool:
    roles = {WorkerType.PREFILL, WorkerType.DECODE}
    return roles.issubset(u.worker_type for u in cell_updaters) and not roles.issubset(
        u.worker_type for u in cell_updaters if not u.is_errored
    )


def maybe_resume_engines(args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater]) -> None:
    """Resume generation after a weight write (Prefill before Decode so decode rebootstrap sees a live prefill)."""
    # Publishing the version can lose the last receiver of a role after a successful close.
    if driver_owns_generation_pause(args) or _lost_pd_role(cell_updaters):
        return
    _run_pd_ordered(cell_updaters, lambda updater: updater.submit_client_call("continue_generation"))


def weight_update_selector(*, speculative_algorithm: str | None, enable_mtp_training: bool, p2p: bool = False) -> str:
    """Engine runners a weight sync covers. A speculative draft is synced only when the
    trainer trains its MTP layers (--enable-mtp-training); any other draft keeps its startup weights."""
    # A separately deployed P2P engine can run a draft that the local launch configuration does not describe.
    if (speculative_algorithm or p2p) and not enable_mtp_training:
        return "target"
    return "all"


def begin_weight_update(
    cell_updaters: Sequence[_RolloutCellUpdater], selector: str = "all", *, sync_base: bool = True
) -> None:
    """Open a weight-update session on the selected engines. ``sync_base=False``
    declares an adapter-only session: no quant unpack, base tensors rejected."""
    async_utils.wait_futures(
        [
            updater.submit_client_call("begin_weight_update", selector=selector, sync_base=sync_base)
            for updater in cell_updaters
        ]
    )


def end_weight_update(
    cell_updaters: Sequence[_RolloutCellUpdater], *, expected_lora_checksums: Mapping | None = None
) -> None:
    """Close the session: re-finalize base weights (sync_base sessions) and apply
    the streamed LoRA stash (optionally verified against a sha256 manifest)."""
    results = async_utils.wait_futures(
        [
            updater.submit_client_call("end_weight_update", expected_lora_checksums=expected_lora_checksums)
            for updater in cell_updaters
        ]
    )
    for updater, result in zip(cell_updaters, results, strict=True):
        if isinstance(result, Mapping) and result.get("success") is False:
            updater.mark_errored(
                RuntimeError(f"end_weight_update failed on a rollout engine: {result.get('message')}")
            )

    # A partial transfer may lose a replica, but publishing only one half of a PD session
    # would make the new version visible before the controller could reject the result.
    if _lost_pd_role(cell_updaters):
        for updater in cell_updaters:
            if not updater.is_errored:
                updater.mark_errored(RuntimeError("PD session lost all receivers of one role before publication"))


def register_lora_adapter(
    rollout_engines: Sequence[SGLangApiClient], *, lora_name: str, lora_config: Mapping, pinned: bool = False
) -> None:
    """Create-or-refresh an adapter's identity and config on every engine
    (weights zeroed; the bytes follow in the update stream)."""
    futures = [
        async_utils.submit(
            client.register_lora_adapter(lora_name=lora_name, config_dict=dict(lora_config), pinned=pinned)
        )
        for client in rollout_engines
    ]
    check_weight_sync_results(async_utils.wait_futures(futures), is_lora=True)


def set_weight_version(cell_updaters: Sequence[_RolloutCellUpdater], weight_version: int) -> None:
    async_utils.wait_futures(
        [
            updater.submit_client_call("update_weight_version", weight_version=str(weight_version))
            for updater in cell_updaters
        ]
    )


def check_weight_sync_results(results: list, *, is_lora: bool) -> None:
    """Raise if any engine reported a failed weight-sync RPC."""
    sync_type = "LoRA" if is_lora else "Base model"
    for result in results:
        if isinstance(result, Mapping):
            success = result.get("success")
            error_msg = result.get("error_message") or result.get("error") or "unknown error"
        elif hasattr(
            result, "success"
        ):  # config-access-exempt: weight-update transports return different result schemas
            success = result.success
            error_msg = getattr(
                result, "error_message", "unknown error"
            )  # config-access-exempt: weight-update transports return different result schemas
        else:
            continue

        if success is False:
            raise RuntimeError(
                f"{sync_type} weight sync failed on rollout engine: {error_msg}. "
                f"Check SGLang version compatibility."
            )
