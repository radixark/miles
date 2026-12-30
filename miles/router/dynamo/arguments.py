"""Startup checks for rollout paths not yet supported by the Dynamo adapter."""

from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.router.backend import RouterKind
from miles.router.dynamo.config import load_dynamo_config

from miles.utils.environ import use_legacy_rollout_v1
from miles.utils.rollout_data_config import load_rollout_data_config

if TYPE_CHECKING:
    from miles.backends.sglang_utils.sglang_config import SglangConfig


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


def validate_frontend_args(args: Namespace, *, sglang: "SglangConfig") -> None:
    if args.dynamo_config is None:
        if args.router == RouterKind.DYNAMO:
            raise ValueError("--router dynamo requires --dynamo-config")
        return
    if args.router != RouterKind.DYNAMO:
        raise ValueError("--dynamo-config requires --router dynamo")
    args.dynamo_config = load_dynamo_config(Path(args.dynamo_config))
    if args.rollout_external:
        raise ValueError("Dynamo requires Miles-managed inference engines")
    if len(sglang.models) != 1:
        raise ValueError("Dynamo requires exactly one model")
    pools = sglang.models[0].server_groups
    roles = {pool.worker_type for pool in pools}
    if roles != {WorkerType.REGULAR}:
        if len(pools) != 2 or roles != {WorkerType.PREFILL, WorkerType.DECODE}:
            raise ValueError("Dynamo requires aggregated engines or one prefill pool and one decode pool")
        if args.fully_async or args.colocate:
            raise ValueError("Dynamo PD requires synchronous training with dedicated rollout GPUs")
        if args.dynamo_config.sidecar.env.get("SGLANG_RUST_SERVER") != "1":
            raise ValueError("Dynamo PD requires SGLANG_RUST_SERVER=1 in --dynamo-config sidecar.env")
    if args.fully_async and args.colocate:
        raise ValueError("Dynamo fully-async colocation needs admission deferred until the driver's resume")
    if args.colocate and args.update_weights_interval > 1:
        raise ValueError("Dynamo colocation requires --update-weights-interval 1 to readmit workers after offload")
    if args.sglang_router_policy is not None:
        raise ValueError("--sglang-router-policy does not apply to Dynamo; configure frontend.router_mode instead")
    if args.debug_skip_weight_update:
        raise ValueError("Dynamo does not support --debug-skip-weight-update; use --debug-rollout-only")
    for model in sglang.models:
        for group in model.server_groups:
            for name in ("grpc_mode", "sidecar_args", "grpc_port", "kv_events_config"):
                if sglang.get_value(name, group=group):
                    raise ValueError(f"Dynamo owns --sglang-{name.replace('_', '-')}; use --dynamo-config")
            if sglang.get_value("sidecar", group=group) not in (None, "dynamo.sglang.sidecar"):
                raise ValueError("--dynamo-config owns the SGLang sidecar provider")
