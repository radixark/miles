from __future__ import annotations

import threading
import uuid
from typing import Any

from miles.utils.ft_utils.api_server.models import RunOperation, RunOperationOp


class OperationUnavailableError(Exception):
    pass


class RunOperationStore:
    """Requests the api server takes for the orchestration script, which carries each one out at the point of its
    loop where the run's state allows it. The two sides run on different threads and event loops."""

    def __init__(
        self, *, unavailable_reasons: dict[RunOperationOp, str], num_trainer_ranks: int | None = None
    ) -> None:
        assert (
            num_trainer_ranks is not None or "profile" in unavailable_reasons
        ), "a store that takes profiles must know the trainer ranks"
        self._unavailable_reasons = unavailable_reasons
        self._num_trainer_ranks = num_trainer_ranks
        self._lock = threading.Lock()
        self._operations: dict[str, RunOperation] = {}

    def submit(self, op: RunOperationOp, *, spec: dict[str, Any] | None = None) -> RunOperation:
        if (reason := self._unavailable_reasons.get(op)) is not None:
            raise OperationUnavailableError(reason)
        if op == "profile" and (missing_ranks := sorted(set(spec["ranks"]) - set(range(self._num_trainer_ranks)))):
            raise OperationUnavailableError(
                f"ranks {missing_ranks} are not among the {self._num_trainer_ranks} trainer ranks"
            )
        operation = RunOperation(id=uuid.uuid4().hex, op=op, phase="Pending", spec=spec)
        with self._lock:
            # a profile request carries parameters, so two of them cannot share one recording
            if op == "profile" and (unfinished := self._unfinished(op)):
                raise OperationUnavailableError(
                    f"{op} operation {unfinished[0].id} has not finished, and the run carries out one at a time"
                )
            self._operations[operation.id] = operation
        return operation

    def _unfinished(self, op: RunOperationOp) -> list[RunOperation]:
        return [
            operation
            for operation in self._operations.values()
            if operation.op == op and operation.phase in ("Pending", "Running")
        ]

    def get(self, operation_id: str) -> RunOperation:
        with self._lock:
            return self._operations[operation_id]

    def list(self) -> list[RunOperation]:
        with self._lock:
            return list(self._operations.values())

    def claim_pending(self, op: RunOperationOp) -> list[RunOperation]:
        with self._lock:
            claimed = [
                operation.model_copy(update={"phase": "Running"})
                for operation in self._operations.values()
                if operation.op == op and operation.phase == "Pending"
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
