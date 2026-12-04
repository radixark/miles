"""HTTP integration for the GPU-delta control plane."""

from collections.abc import Callable
from http import HTTPStatus
from typing import Annotated

from fastapi import Body, FastAPI
from fastapi.responses import ORJSONResponse

from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
from miles.backends.sglang_utils.gpu_delta.io import (
    ClearGpuDeltaStateReqInput,
    GetGpuDeltaInfoReqInput,
    UpdateWeightsFromGpuDeltaReqInput,
)

_GPU_DELTA_AUTH_LEVELS = (
    ("/update_weights_from_gpu_delta", AuthLevel.ADMIN_FORCE),
    ("/clear_gpu_delta_state", AuthLevel.ADMIN_FORCE),
    ("/get_gpu_delta_info", AuthLevel.ADMIN_OPTIONAL),
)


def register_gpu_delta_routes(app: FastAPI, get_global_state: Callable):
    """Use the app's route class and resolve its tokenizer manager per request."""
    for path, level in _GPU_DELTA_AUTH_LEVELS:
        AUTH_LEVELS.setdefault(path, level)

    async def dispatch(obj):
        content = await get_global_state().tokenizer_manager.gpu_delta.request(obj)
        return ORJSONResponse(
            content,
            status_code=HTTPStatus.OK if content["success"] else HTTPStatus.CONFLICT,
        )

    @app.post("/update_weights_from_gpu_delta")
    async def update_weights_from_gpu_delta(
        obj: Annotated[UpdateWeightsFromGpuDeltaReqInput, Body()],
    ):
        return await dispatch(obj)

    @app.post("/clear_gpu_delta_state")
    async def clear_gpu_delta_state(
        obj: Annotated[ClearGpuDeltaStateReqInput, Body()],
    ):
        return await dispatch(obj)

    @app.post("/get_gpu_delta_info")
    async def get_gpu_delta_info(
        obj: Annotated[GetGpuDeltaInfoReqInput, Body()],
    ):
        return await dispatch(obj)
