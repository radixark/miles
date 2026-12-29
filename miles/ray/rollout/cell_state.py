from miles.utils.pydantic_utils import FrozenStrictBaseModel


class CellAddrInfo(FrozenStrictBaseModel):
    server_url: str
    bootstrap_port: int | None
    gate_url: str | None


class StateUninitialized(FrozenStrictBaseModel):
    pass


class StateInitializing(FrozenStrictBaseModel):
    addr_info: CellAddrInfo
    start_time: float
    weights_snapshotted: bool = False


class StatePendingWeights(FrozenStrictBaseModel):
    addr_info: CellAddrInfo
    pending_admission_version: str | None = None


class StateServing(FrozenStrictBaseModel):
    addr_info: CellAddrInfo


class StateErrored(FrozenStrictBaseModel):
    addr_info: CellAddrInfo


class StateDisposed(FrozenStrictBaseModel):
    pass


CellState = StateUninitialized | StateInitializing | StatePendingWeights | StateServing | StateErrored | StateDisposed
