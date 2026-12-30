"""Error types for the session module.

Hierarchy
---------
SessionError (base)
├── SessionNotFoundError       → 404  session does not exist
├── MessageValidationError     → 400  messages structure/content invalid
├── TruncatedGenerationError   → 409  extending a length-truncated generation that is not continued
├── TokenizationError          → 500  TITO tokenizer / prefix mismatch
├── UpstreamResponseError      → 502  SGLang response invalid or unexpected
├── UpstreamGenerationAbortedError → 503  SGLang aborted the generation
│   └── RoutingReplayForcingRefusedError → 503  routing replay forcing refused the turn
└── SessionContractError       → 424  a contract the rollout depends on is broken; the rollout stops
    ├── OutputStoreContractError          output store contract broken
    ├── SGLangOutputContractError         SGLang responses lack an output a launch-time feature needs
    └── RoutingReplayForcingContractError routing replay forcing never reached a forcing engine
"""


class SessionError(Exception):
    """Base class for all session-related errors."""

    status_code: int = 500


class SessionNotFoundError(SessionError):
    """Raised when the requested session ID does not exist."""

    status_code: int = 404


class MessageValidationError(SessionError):
    """Raised when request messages fail structural validation.

    Examples: user message after assistant, messages not append-only,
    rollback failed (no assistant checkpoint in matched prefix).
    """

    status_code: int = 400


class TruncatedGenerationError(SessionError):
    """Raised when a request extends a generation that ended with
    finish_reason='length' and the run does not continue truncated turns:
    the TITO family declares no closer, or --no-allow-truncated-continuation."""

    status_code: int = 409


class TokenizationError(SessionError):
    """Raised when TITO tokenization invariants are violated.

    Examples: pretokenized prefix mismatch between stored and new token IDs.
    """

    status_code: int = 500


class UpstreamResponseError(SessionError):
    """Raised when the upstream SGLang response is invalid or unexpected.

    Examples: missing meta_info, assistant content is None,
    output_token_logprobs length mismatch.
    """

    status_code: int = 502


class UpstreamGenerationAbortedError(SessionError):
    """Raised when upstream aborts a generation without an HTTP error."""

    status_code: int = 503


class SessionContractError(SessionError):
    """A contract the rollout depends on is broken, so every later session fails the same way.

    The session client raises a ``NonRetryableError`` on this status, and the rollout stops.
    """

    status_code: int = 424


class OutputStoreContractError(SessionContractError):
    """Raised for a ``StorePlanError``: the output store contract is broken, so retrying cannot fix it."""


class SGLangOutputContractError(SessionContractError):
    """Raised for a ``MissingSGLangOutputError``: the engine or router build does not return an output the run's
    features need, so every later session fails the same way."""


class RoutingReplayForcingContractError(SessionContractError):
    """Raised when a keyed turn shows routing replay forcing never reached a forcing engine.

    A router that drops ``routed_experts_session_key``, or an engine started without forcing, refuses
    every turn, so dropping each sample would only spin the rollout.
    """


class RoutingReplayForcingRefusedError(UpstreamGenerationAbortedError):
    """Raised when routing replay forcing refused a turn or left some of it unforced; the session yields no sample."""


# Session metadata key: how many of a session's turns routing replay forcing refused.
FORCING_REFUSED_TURNS_KEY = "forcing_refused_turns"
