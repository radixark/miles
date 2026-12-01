from __future__ import annotations

import threading
import uuid
from typing import Any

from miles.utils.ft_utils.api_server.models import RunOperation, RunOperationKind


# Requests of these kinds carry parameters, so two of them cannot be folded into one execution.
_ONE_AT_A_TIME_KINDS: frozenset[RunOperationKind] = frozenset({"profile"})


class OperationUnavailableError(Exception):
    pass


class RunOperationStore:
    """Requests the api server takes for the orchestration script, which carries each one out at the point of its
    loop where the run's state allows it. The two sides run on different threads and event loops."""

    def __init__(self, *, unavailable_reasons: dict[RunOperationKind, str]) -> None:
        self._unavailable_reasons = unavailable_reasons
        self._lock = threading.Lock()
        self._operations: dict[str, RunOperation] = {}

    def submit(self, kind: RunOperationKind, *, spec: dict[str, Any] | None = None) -> RunOperation:
        if (reason := self._unavailable_reasons.get(kind)) is not None:
            raise OperationUnavailableError(reason)
        operation = RunOperation(id=uuid.uuid4().hex, kind=kind, phase="Pending", spec=spec)
        with self._lock:
            if kind in _ONE_AT_A_TIME_KINDS and (unfinished := self._unfinished(kind)):
                raise OperationUnavailableError(
                    f"{kind} operation {unfinished[0].id} has not finished, and the run carries out one at a time"
                )
            self._operations[operation.id] = operation
        return operation

    def _unfinished(self, kind: RunOperationKind) -> list[RunOperation]:
        return [
            operation
            for operation in self._operations.values()
            if operation.kind == kind and operation.phase in ("Pending", "Running")
        ]

    def get(self, operation_id: str) -> RunOperation:
        with self._lock:
            return self._operations[operation_id]

    def list(self) -> list[RunOperation]:
        with self._lock:
            return list(self._operations.values())

    def claim_pending(self, kind: RunOperationKind) -> list[RunOperation]:
        with self._lock:
            claimed = [
                operation.model_copy(update={"phase": "Running"})
                for operation in self._operations.values()
                if operation.kind == kind and operation.phase == "Pending"
            ]
            self._operations.update({operation.id: operation for operation in claimed})
        return claimed

    def mark_succeeded(self, operations: list[RunOperation], *, result: dict[str, Any]) -> None:
        with self._lock:
            for operation in operations:
                assert self._operations[operation.id].phase == "Running", f"operation {operation.id} was not claimed"
                self._operations[operation.id] = operation.model_copy(update={"phase": "Succeeded", "result": result})

    def mark_failed(self, operations: list[RunOperation], *, message: str) -> None:
        with self._lock:
            for operation in operations:
                assert self._operations[operation.id].phase == "Running", f"operation {operation.id} was not claimed"
                self._operations[operation.id] = operation.model_copy(update={"phase": "Failed", "message": message})
