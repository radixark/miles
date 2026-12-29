import argparse
from typing import ClassVar

from miles.rollout.session.types import SessionServerInstance
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizerType


class SessionConfig(BaseConfig):
    _mutable_fields: ClassVar[frozenset[str]] = frozenset({"session_server_instances"})

    session_server_instances: list[SessionServerInstance] | None = None
    use_session_server: A[
        str | bool,
        Arg(
            type_parser=None,
            nargs="?",
            const=True,
            help="Start a standalone session server for TITO/session support. "
            "Requires --hf-checkpoint. A named --tito-model resolves its registered template; "
            "--tito-model=default uses the checkpoint-native or explicit --chat-template-path template. "
            "Bare flag (or 'v1') selects the append-only linear v1 server; "
            "'--use-session-server v2' selects the tree-serving v2 "
            "(multi-lineage trajectories, always-branch).",
        ),
    ] = False
    session_server_workers: A[int, Arg(help="Number of session server instances.")] = 32
    session_server_ip: A[
        str | None,
        Arg(
            help=(
                "Address the session servers bind to, e.g. 0.0.0.0 to accept traffic from outside "
                "the cluster. Peers still reach them on the address their worker was placed on. "
                "Defaults to that placed address."
            )
        ),
    ] = None
    session_server_external_host: A[
        str | None,
        Arg(
            help=(
                "Host that peers outside the cluster, such as agents in a sandbox, reach every session "
                "server on. Setting it keeps all session servers on the head node, so it must reach the head. "
                "Leave it unset when each node sets MILES_NODE_EXTERNAL_IP to its own reachable address, or "
                "when the placed addresses already route from outside."
            )
        ),
    ] = None
    session_server_port: A[
        int | None,
        Arg(
            help=(
                "Base port for the session servers, so a network policy can whitelist a known range. "
                "Instance i listens on this port plus i. Defaults to a dynamically allocated port."
            )
        ),
    ] = None
    session_server_auth: A[
        bool,
        Arg(
            help=(
                "Require authentication on session servers. Control routes (session lifecycle, "
                "samples, health, raw proxy) require a control token read on each node from "
                "--session-server-auth-token-file, MILES_SESSION_SERVER_AUTH_TOKEN, or "
                "MILES_SESSION_SERVER_AUTH_TOKEN_FILE; inference routes require the per-session "
                "API key returned by POST /sessions."
            )
        ),
    ] = False
    session_server_auth_token_file: A[
        str | None,
        Arg(
            help=(
                "Path to a file readable on every node containing the session server control token. "
                "Setting this implies --session-server-auth."
            )
        ),
    ] = None
    tito_model: A[
        str,
        Arg(
            choices=[t.value for t in TITOTokenizerType],
            help="TITO tokenizer type for pretokenized prefix reuse. "
            "Controls how token IDs are computed for messages appended after "
            "the pretokenized prefix in multi-turn agentic sessions.",
        ),
    ] = "default"
    allow_stop_token_replace: A[
        bool | None,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether the session server may replace the stop token the model sampled with the first "
                "token of the appended render, as GLM does when it stops at <|observation|> but the next "
                "message is not a tool message. Allowed replacements log a warning; with "
                "--no-allow-stop-token-replace such a request is rejected with HTTP 400. Defaults to the "
                "--tito-model family's setting (allowed for glm47 and glm53, rejected otherwise). "
                "Allowing it cannot be combined with --sglang-enable-streaming-session."
            ),
        ),
    ] = None
    allow_truncated_continuation: A[
        bool | None,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether the session server continues a turn that ended with finish_reason=length. "
                "When allowed, the next request's prompt first closes that turn's open reasoning and "
                "tool-call blocks and ends the turn; with --no-allow-truncated-continuation such a "
                "request is rejected with HTTP 409. Defaults to the --tito-model family's setting "
                "(allowed for every family that declares a closer; default declares none and cannot "
                "allow it)."
            ),
        ),
    ] = None
    session_fit_max_seq_len: A[
        bool,
        Arg(
            help=(
                "v2 only. Have the session server lower each turn's max_tokens so prompt and reply fit the "
                "sample's limit (--max-seq-len, or its dataset's lower max_seq_len), and refuse with HTTP 400 "
                "a turn whose prompt leaves no room for a reply."
            ),
        ),
    ] = False
    session_message_matcher: A[
        str,
        Arg(
            help=(
                "Process-wide session history matcher: strict (default), "
                "loose_tool_call, role_content_only, or a trusted dotted import "
                "path. role_content_only is a high-risk opt-in that can collapse "
                "different tool-call lineages and does not reconcile call IDs."
            )
        ),
    ] = "strict"
    session_sample_picker_path: A[
        str,
        Arg(
            help=(
                "v2 only. Import path of the sample-pick hook for the "
                "session samples op: fn(leaf_samples, session_metadata) -> "
                "list[Sample], a pure selection over the per-leaf raw samples. "
                "Runs synchronously inside the session server process; long CPU "
                "work stalls every session on the instance. Default: drop_same_prompt_retries, "
                "which trims identical re-sends, including a re-sent first turn; "
                "drop_rolled_back_leaves also trims a leaf whose later sibling sent a "
                "different request."
            )
        ),
    ] = "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries"
    session_sample_postprocessor_path: A[
        str,
        Arg(
            help=(
                "v2 only. Import path of the post-process hook for the "
                "session samples op: fn(leaf_samples, session_metadata) -> "
                "list[Sample], finalizing loss masks / rewards over the picked "
                "samples. Runs synchronously inside the session server process. "
                "Default: exactly-once completion masking + rewards keyed by "
                "response id."
            )
        ),
    ] = "miles.rollout.session.v2.postprocessor_hub.default_postprocess"
    session_request_timeout: A[
        float,
        Arg(
            help=(
                "Seconds allowed for each session-server /samples and DELETE request when collecting "
                "a finished session."
            )
        ),
    ] = 300.0
