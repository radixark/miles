from __future__ import annotations

try:
    from enum import StrEnum
except ImportError:
    from backports.strenum import StrEnum

from typing import Any, Literal

from pydantic import Field

from miles.utils.pydantic_utils import FrozenStrictBaseModel, StrictBaseModel

CELL_TYPE_LABEL: str = "miles.io/cell-type"


class TriState(StrEnum):
    """K8s condition status: ``"True"``, ``"False"``, or ``"Unknown"``."""

    TRUE = "True"
    FALSE = "False"
    UNKNOWN = "Unknown"


class _OkResponse(StrictBaseModel):
    status: str = "ok"


class CellCondition(StrictBaseModel):
    type: Literal["Allocated", "Healthy", "Serving"]
    status: TriState
    reason: str | None = None
    message: str | None = None
    lastTransitionTime: str | None = None

    @classmethod
    def allocated(cls, status: TriState) -> CellCondition:
        return cls(type="Allocated", status=status)

    @classmethod
    def healthy(cls, status: TriState, *, reason: str | None = None) -> CellCondition:
        return cls(type="Healthy", status=status, reason=reason)

    @classmethod
    def serving(cls, status: TriState) -> CellCondition:
        return cls(type="Serving", status=status)

    @classmethod
    def from_health_checker_status(cls, status: TriState) -> CellCondition:
        match status:
            case TriState.FALSE:
                return cls.healthy(TriState.FALSE, reason="HealthCheckFailed")
            case TriState.UNKNOWN:
                return cls.healthy(TriState.UNKNOWN, reason="HealthCheckUnknown")
            case TriState.TRUE:
                return cls.healthy(TriState.TRUE)


class CellStatus(StrictBaseModel):
    phase: Literal["Pending", "Running", "Suspended"]
    conditions: list[CellCondition]
    workers_hash: str


class CellSpec(StrictBaseModel):
    suspend: bool = False


class CellMetadata(StrictBaseModel):
    name: str
    labels: dict[str, str]


class Cell(StrictBaseModel):
    apiVersion: Literal["miles.io/v1"] = "miles.io/v1"
    kind: Literal["Cell"] = "Cell"
    metadata: CellMetadata
    spec: CellSpec
    status: CellStatus


class CellList(StrictBaseModel):
    apiVersion: Literal["miles.io/v1"] = "miles.io/v1"
    kind: Literal["CellList"] = "CellList"
    items: list[Cell]


class CellPatchSpec(StrictBaseModel):
    suspend: bool | None = None


class CellPatch(StrictBaseModel):
    spec: CellPatchSpec | None = None


RunOperationOp = Literal["checkpoint", "profile"]


class RunOperation(StrictBaseModel):
    apiVersion: Literal["miles.io/v1"] = "miles.io/v1"
    kind: Literal["RunOperation"] = "RunOperation"
    op: RunOperationOp
    id: str
    phase: Literal["Pending", "Running", "Succeeded", "Failed"]
    spec: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    message: str | None = None


class RunOperationList(StrictBaseModel):
    apiVersion: Literal["miles.io/v1"] = "miles.io/v1"
    kind: Literal["RunOperationList"] = "RunOperationList"
    items: list[RunOperation]


class LoopSettings(FrozenStrictBaseModel):
    save_interval: int | None
    eval_interval: int | None


class SavedLoopSettings(FrozenStrictBaseModel):
    """What a checkpoint keeps of the loop settings: the run's launch values beside the ones in force, so a relaunch
    can tell a patch it should keep from a value its own arguments change."""

    launch: LoopSettings
    current: LoopSettings


class LoopSettingsPatch(StrictBaseModel):
    """A field left out keeps its value; an interval cannot be switched off here."""

    save_interval: int | None = Field(default=None, gt=0)
    eval_interval: int | None = Field(default=None, gt=0)


class K8sStatus(StrictBaseModel):
    apiVersion: Literal["v1"] = "v1"
    kind: Literal["Status"] = "Status"
    status: Literal["Failure"] = "Failure"
    message: str
    reason: str
    code: int
