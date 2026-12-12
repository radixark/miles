"""Startup checks for rollout paths not yet supported by the Dynamo adapter."""

from argparse import Namespace

from miles.utils.environ import use_legacy_rollout_v1
from miles.utils.rollout_data_config import load_rollout_data_config


def validate_rollout_args(args: Namespace) -> None:
    if args.dynamo_config is None:
        return
    if use_legacy_rollout_v1():
        raise ValueError("Dynamo requires the standard rollout; unset MILES_USE_LEGACY_ROLLOUT_V1")
    if args.use_session_server:
        raise ValueError("Dynamo does not yet support --use-session-server or agentic_tool_call")
    if args.eval_num_gpus > 0 or args.eval_uses_snapshots:
        raise ValueError("Dynamo does not yet support dedicated evaluation engines or evaluation snapshots")
    if args.recompute_logprobs_via_prefill:
        raise ValueError("Dynamo does not yet support --recompute-logprobs-via-prefill")
    if args.use_opd and args.opd_type == "sglang" and args.opd_log_prob_top_k > 0:
        # Top-k OPD needs student logprobs or student prefill scoring, both unsupported here.
        raise ValueError("Dynamo does not yet support top-k OPD student scoring; use --opd-log-prob-top-k=0")

    paths = [args.custom_generate_function_path.path] if args.custom_generate_function_path is not None else []
    paths += [
        dataset.custom_generate_function_path.path
        for dataset in args.eval_datasets or []
        if dataset.custom_generate_function_path is not None
    ]
    if args.rollout_data_yaml_config is not None:
        paths += [
            dataset.custom_generate_function_path
            for dataset in load_rollout_data_config(args.rollout_data_yaml_config)
            if dataset.custom_generate_function_path is not None
        ]
    if any(path.startswith("miles.rollout.generate_hub.agentic_tool_call.") for path in paths):
        raise ValueError("Dynamo does not yet support agentic_tool_call; use single_turn or multi_turn")
