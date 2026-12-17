"""SGLang hooks; register request types before IPC receive loops start."""

import sys

from miles_gpu_delta.receiver import io  # noqa: F401


def register():
    """The sglang.srt.plugins entry point, run early in every SGLang process."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.init_request_dispatcher",
        _after_init_request_dispatcher,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.managers.tokenizer_control_mixin.TokenizerControlMixin.init_communicators",
        _after_init_communicators,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.managers.tokenizer_control_mixin.TokenizerControlMixin.update_control_communicator_fan_out",
        _after_update_control_communicator_fan_out,
        HookType.AFTER,
    )


def _after_init_request_dispatcher(result, scheduler):
    scheduler._request_dispatcher = with_gpu_delta_controls(scheduler, scheduler._request_dispatcher)


def _after_init_communicators(result, manager):
    from sglang.srt.runtime_context import get_parallel

    init_tokenizer_control(manager, get_parallel().num_dp_ranks)
    # Hooked here rather than in http_server so the scheduler processes never import it; absent in an offline Engine,
    # which serves no HTTP. One tokenizer manager per process: GPU delta refuses multiple tokenizer workers.
    http_server = sys.modules.get("sglang.srt.entrypoints.http_server")
    if http_server is not None:
        register_gpu_delta_routes(http_server.app, http_server.get_global_state)


def _after_update_control_communicator_fan_out(result, manager, worker_count):
    update_tokenizer_fan_out(manager, worker_count)


def with_gpu_delta_controls(scheduler, dispatcher):
    from miles_gpu_delta.receiver.scheduler import with_gpu_delta_controls

    return with_gpu_delta_controls(scheduler, dispatcher)


def init_tokenizer_control(manager, worker_count):
    from miles_gpu_delta.receiver.tokenizer import GpuDeltaTokenizerControl

    manager.gpu_delta = GpuDeltaTokenizerControl(manager, worker_count)


def update_tokenizer_fan_out(manager, worker_count):
    manager.gpu_delta.communicator.set_fan_out(worker_count)


def register_gpu_delta_routes(app, get_global_state):
    from miles_gpu_delta.receiver.http import register_gpu_delta_routes

    register_gpu_delta_routes(app, get_global_state)
