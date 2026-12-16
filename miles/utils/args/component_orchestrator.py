from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.pydantic_utils import FrozenStrictBaseModel


class LoadRequest(FrozenStrictBaseModel):
    """--load, --critic-load and --ckpt-step as given, before an installed checkpointer resolves them."""

    load: str | None
    critic_load: str | None
    ckpt_step: int | None


class OrchestratorOnlyConfig(BaseConfig):
    load: A[str | None, Arg(reset=True)] = None
    requested_load: str | None
    # a Kubernetes orchestrator restarts from the launcher's arguments and resolves this again (newer steps may exist)
    load_request: LoadRequest | None = None
    # Derived in miles_validate_args: dumped rollouts name their media, and --load-debug-rollout-data reads it again.
    keep_run_media: bool = False
