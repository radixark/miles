"""Engine-side RPCs for a weight-update session.

The session frame is: pause -> begin -> (transfer) -> end -> set version ->
resume. Callers gate driver-only calls (typically global rank 0) themselves.
"""

import asyncio
import logging
from argparse import Namespace
from collections.abc import Collection, Mapping, Sequence

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
from miles.utils import async_utils
from miles.utils.arguments import driver_owns_generation_pause

logger = logging.getLogger(__name__)


def maybe_pause_engines(args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater]) -> None:
    """Quiesce the engines for a weight write.

    in_place pausing freezes requests and resumes them against their existing
    KV cache, so flushing would discard exactly what that mode preserves.
    """
    if driver_owns_generation_pause(args):
        return
    mode = args.pause_generation_mode
    async_utils.wait_futures([updater.submit_client_call("pause_generation", mode=mode) for updater in cell_updaters])
    if mode != "in_place":
        async_utils.wait_futures([updater.submit_client_call("flush_cache") for updater in cell_updaters])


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


def maybe_resume_engines(args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater]) -> None:
    if driver_owns_generation_pause(args):
        return
    async_utils.wait_futures([updater.submit_client_call("continue_generation") for updater in cell_updaters])


def weight_update_selector(*, enable_mtp_training: bool) -> str:
    """Engine runners a weight sync covers. A speculative draft is synced only when the
    trainer trains its MTP layers (--enable-mtp-training); any other draft keeps its startup weights.
    An engine without a draft runs only the target, so both selectors cover the same weights there."""
    return "all" if enable_mtp_training else "target"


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


def can_publish(publish_groups: Sequence[frozenset[str]], failed_cell_ids: Collection[str]) -> bool:
    """Whether every publish group has a cell that received the update. A request passes through one cell of each
    group, so a version that reached only some of them would serve it with two sets of weights."""
    return all(group.difference(failed_cell_ids) for group in publish_groups)


def publish_and_resume(
    args: Namespace,
    cell_updaters: Sequence[_RolloutCellUpdater],
    *,
    weight_version: int,
    publish_groups: Sequence[frozenset[str]],
) -> None:
    """Publish the version of a closed session and resume generation, or fail every cell if a group has lost all of
    its own. The controller sees the same groups and rejects the update."""

    def reached_every_group() -> bool:
        return can_publish(publish_groups, [updater.cell_id for updater in cell_updaters if updater.is_errored])

    if not reached_every_group():
        for updater in cell_updaters:
            if not updater.is_errored:
                updater.mark_errored(RuntimeError("no cell of another publish group received the weights"))
        return
    set_weight_version(cell_updaters, weight_version)
    # Publishing can lose the last cell of a group too; the others must then not resume with the new version.
    if reached_every_group():
        maybe_resume_engines(args, cell_updaters)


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
