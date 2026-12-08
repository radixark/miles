"""Compatibility shim for mbridge on Megatron-LM >= 0.22.0.

Megatron-LM 0.22.0 removed ``megatron.core.distributed.custom_fsdp``, replaced the class
``megatron.core.distributed.fsdp.FullyShardedDataParallel`` with a factory function in
``mcore_fsdp_adapter``, and stopped re-exporting it from ``megatron.core.distributed.fsdp``.
``mbridge.core.util`` still imports ``FullyShardedDataParallel`` from
``megatron.core.distributed.fsdp`` and puts it in ``ALL_MODULE_WRAPPER_CLASSNAMES`` for
``isinstance(..., ALL_MODULE_WRAPPER_CLASSNAMES)`` checks.

Binding ``megatron.core.distributed.fsdp.FullyShardedDataParallel`` to the concrete wrapper
class tuple ``(FullyShardedDataParallelV1, FullyShardedDataParallelV2)`` satisfies both the
import and Python's nested-tuple ``isinstance`` checks.
"""

from __future__ import annotations


def _install_mbridge_fsdp_compat() -> None:
    try:
        import megatron.core.distributed.fsdp as mcore_fsdp
    except ImportError:
        return

    if hasattr(mcore_fsdp, "FullyShardedDataParallel"):
        return

    try:
        from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
            FullyShardedDataParallelV1,
            FullyShardedDataParallelV2,
        )
    except ImportError:
        return

    mcore_fsdp.FullyShardedDataParallel = (FullyShardedDataParallelV1, FullyShardedDataParallelV2)


_install_mbridge_fsdp_compat()
