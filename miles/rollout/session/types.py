from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt, field_validator, model_validator

from miles.utils.pydantic_utils import FrozenStrictBaseModel, StrictBaseModel


class CreateSessionRequest(StrictBaseModel):
    extra_key: str | None = None
    priority: StrictInt | None = None
    evaluation: StrictBool = False
    # v2 only: each turn's prompt and reply must fit it. None = turns are not fitted.
    max_seq_len: StrictInt | None = Field(default=None, ge=1)
    # the caller resolves rollout/eval/dataset values; the session only fills fields a request omits
    temperature: StrictFloat | None = None
    top_p: StrictFloat | None = None
    top_k: StrictInt | None = None

    @field_validator("top_k", mode="before")
    @classmethod
    def _integral_float_as_int(cls, value):
        # an eval dataset YAML may spell top_k as 40.0; a fractional top_k stays an error
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value


class SessionServerInstance(FrozenStrictBaseModel):
    """One session-server instance as the driver published it."""

    # ``host:port`` the driver dials.
    addr: str
    # ``host:port`` a peer outside the cluster dials; defaults to ``addr`` (filled in below).
    external_addr: str = ""
    instance_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_external_addr_to_addr(cls, values: dict) -> dict:
        if isinstance(values, dict) and not values.get("external_addr"):
            values = {**values, "external_addr": values.get("addr")}
        return values

    @property
    def url(self) -> str:
        return f"http://{self.addr}"

    @property
    def external_url(self) -> str:
        return f"http://{self.external_addr}"


def is_aborted_choice(choice: dict) -> bool:
    """Whether SGLang aborted this chat choice, by its OpenAI ``finish_reason`` or its own ``meta_info`` type.

    A chat wire may rename the OpenAI value: the Kimi-K3 wire reports an abort as ``server_interrupted``.
    """
    finish_reason = (choice.get("meta_info") or {}).get("finish_reason")
    return choice.get("finish_reason") == "abort" or (
        isinstance(finish_reason, dict) and finish_reason.get("type") == "abort"
    )


class SessionRecord(BaseModel):
    timestamp: float
    request_timestamp: float | None = None
    method: str
    path: str
    request: dict
    response: dict
    status_code: int


class GetSessionResponse(BaseModel):
    session_id: str
    records: list[SessionRecord]
    metadata: dict = Field(default_factory=dict)
