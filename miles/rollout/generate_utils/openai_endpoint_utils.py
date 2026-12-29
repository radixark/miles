"""
Utilities for the OpenAI endpoint
"""

import asyncio
import logging
import math
import random
from argparse import Namespace

from miles.rollout.generate_utils.sampling_mask import should_return_sampling_mask
from miles.rollout.session.auth import bearer_auth_headers, resolve_control_token_cached, session_server_auth_enabled
from miles.rollout.session.errors import SessionContractError
from miles.rollout.session.samples.codec import (
    COMPUTED_FIELDS,
    COMPUTED_FIELDS_V2,
    ROLLOUT_SAMPLING_MASK_FIELDS,
    SamplesReply,
    decode_samples_and_merge_input_sample,
)
from miles.rollout.session.types import CreateSessionRequest
from miles.utils.http_utils import PostStatusError, post, post_buffer_no_retry
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# The samples op of a long image session (320 turns, 40 screenshots per leaf) took 160 to 190 s on
# 2026-10-13; at 120 s the client gave up and the episode was dropped with its group.
_SESSION_REQUEST_TIMEOUT = 300.0


def _validate_request_timeout(timeout_s: float) -> float:
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, int | float)
        or not (math.isfinite(timeout_s) and timeout_s > 0)
    ):
        raise ValueError(f"session_request_timeout must be a finite positive number of seconds, got {timeout_s!r}")
    return float(timeout_s)


class OpenAIEndpointTracer:
    def __init__(
        self,
        router_url: str,
        session_id: str,
        session_server_instance_id: str | None = None,
        samples_wire_fields: tuple[str, ...] = COMPUTED_FIELDS,
        agent_router_url: str | None = None,
        api_key: str | None = None,
        control_token: str | None = None,
        request_timeout: float = _SESSION_REQUEST_TIMEOUT,
    ):
        self.request_timeout = _validate_request_timeout(request_timeout)
        self.router_url = router_url
        self.session_id = session_id
        self.base_url = f"{router_url}/sessions/{session_id}"
        # The agent may run outside the cluster; the driver's own calls stay on base_url.
        self.agent_base_url = f"{agent_router_url or router_url}/sessions/{session_id}"
        self.session_server_instance_id = session_server_instance_id
        self.api_key = api_key
        self._control_token = control_token
        # The samples-wire allowlist must match the server's encode: v1 default,
        # extended under --use-session-server v2 (create() selects from args;
        # direct constructions keep v1).
        self.samples_wire_fields = samples_wire_fields

    @property
    def session_server_id(self) -> str:
        """``ip:port`` of the instance owning this session, as recorded in sample metadata."""
        return self.router_url.removeprefix("http://")

    @staticmethod
    async def create(
        args: Namespace,
        *,
        evaluation: bool = False,
        sampling_params: dict | None = None,
        extra_key: str | None = None,
        priority: int | None = None,
        max_seq_len: int | None = None,
    ):
        instances = args.session_server_instances
        if not instances:
            raise RuntimeError(
                "session_server_instances is not set. Pass --use-session-server to start the session server."
            )
        request_timeout = _validate_request_timeout(args.session_request_timeout)
        # The only routing decision in the system: pick the owning instance once
        # per session; every later touch of the session reuses this URL.
        instance = random.choice(instances)
        session_url = instance.url
        # Drop engine-only sampling fields before validating the session creation body.
        session_params = {
            key: value for key, value in (sampling_params or {}).items() if key in CreateSessionRequest.model_fields
        }
        # Under --session-fit-max-seq-len the session fits each turn to the sample's limit.
        fit_max_seq_len = max_seq_len if max_seq_len is not None and args.session_fit_max_seq_len else None
        body = CreateSessionRequest.model_validate(
            {
                **session_params,
                "evaluation": evaluation,
                "extra_key": extra_key,
                "priority": priority,
                "max_seq_len": fit_max_seq_len,
            }
        )
        use_v2 = args.use_session_server == "v2"
        samples_wire_fields = COMPUTED_FIELDS_V2 if use_v2 else COMPUTED_FIELDS
        if should_return_sampling_mask(args, sampling_params, evaluation=evaluation):
            samples_wire_fields += ROLLOUT_SAMPLING_MASK_FIELDS
        auth_enabled = session_server_auth_enabled(args)
        control_token = resolve_control_token_cached(args.session_server_auth_token_file) if auth_enabled else None
        auth_headers = bearer_auth_headers(control_token)
        post_kwargs = {"headers": auth_headers} if auth_headers else {}
        response = await post(
            f"{session_url}/sessions", body.model_dump(exclude_none=True), action="post", **post_kwargs
        )
        session_id = response["session_id"]
        api_key = response.get("api_key")
        if auth_enabled and not api_key:
            raise RuntimeError("session server did not return an api_key for an authenticated session")
        return OpenAIEndpointTracer(
            router_url=session_url,
            session_id=session_id,
            session_server_instance_id=instance.instance_id,
            samples_wire_fields=samples_wire_fields,
            agent_router_url=instance.external_url,
            api_key=api_key,
            control_token=control_token,
            request_timeout=request_timeout,
        )

    async def collect_samples(
        self, input_sample: Sample, *, max_seq_len: int | None, agent_metadata: dict | None = None
    ) -> SamplesReply:
        """Fetch server-assembled training samples for this session."""
        timeout_s = self.request_timeout
        body: dict = {"max_seq_len": max_seq_len}
        if agent_metadata is not None:
            body["metadata"] = agent_metadata
        auth_headers = bearer_auth_headers(self._control_token)
        request_kwargs = {"headers": auth_headers} if auth_headers else {}
        reply = None
        try:
            # Timeouts and transport errors propagate after cleanup, for `generate` to handle.
            payload = await post_buffer_no_retry(
                f"{self.base_url}/samples",
                body,
                timeout=timeout_s,
                **request_kwargs,
            )
            reply = await asyncio.to_thread(
                decode_samples_and_merge_input_sample,
                payload,
                input_sample,
                fields=self.samples_wire_fields,
            )
        except PostStatusError as exc:
            if exc.status == SessionContractError.status_code:
                # Raised again here so the rollout stops, as for a StorePlanError on /generate.
                raise NonRetryableError(f"session {self.session_id}: {exc.body}") from exc
            raise
        finally:
            # Without a decoded reply, the session's DELETE also deletes the objects it handed over.
            delete_url = self.base_url if reply is not None else f"{self.base_url}?samples_received=false"
            try:
                await asyncio.wait_for(
                    post(delete_url, {}, action="delete", **request_kwargs),
                    timeout=timeout_s,
                )
            except Exception as e:
                logger.warning(f"Failed to delete session {self.session_id} after collecting samples: {e}")

        return reply
