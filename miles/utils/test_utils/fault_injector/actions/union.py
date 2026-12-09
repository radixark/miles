from typing import Annotated

from pydantic import Discriminator

from miles.utils.test_utils.fault_injector.actions.cell import (
    RestartRolloutCellAction,
    StartCellAction,
    StopCellAction,
)
from miles.utils.test_utils.fault_injector.actions.frozen import SleepAction, SleepForeverAction
from miles.utils.test_utils.fault_injector.actions.process import (
    DeadlockThreadAction,
    ExitProcessAction,
    FreezeProcessAction,
    KillProcessAction,
    ObserveAction,
    SegfaultProcessAction,
    StopProcessAction,
)
from miles.utils.test_utils.fault_injector.actions.remote import ApiServerFaultAction, ApiServerSuspendCellAction

FaultAction = Annotated[
    ObserveAction
    | KillProcessAction
    | StopProcessAction
    | ExitProcessAction
    | SegfaultProcessAction
    | FreezeProcessAction
    | DeadlockThreadAction
    | StopCellAction
    | StartCellAction
    | RestartRolloutCellAction
    | SleepAction
    | SleepForeverAction
    | ApiServerFaultAction
    | ApiServerSuspendCellAction,
    Discriminator("kind"),
]
