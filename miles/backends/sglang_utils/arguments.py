import argparse

from sglang.srt.server_args import ServerArgs

from miles.platforms import current_platform
from miles.utils.args.utils import config_values
from miles.utils.http_utils import wrap_ipv6
from miles.utils.output_store.config import SGLANG_OUTPUT_STORE_FIELDS


_SKIPPED_SERVER_ARGS = [
    "model_path",
    "config",
    "trust_remote_code",
    "random_seed",
    # memory
    "enable_memory_saver",
    # distributed
    # tp_size stays exposed: scripts pass --sglang-tp-size, but the value is
    # overridden from --rollout-num-gpus-per-engine in validate_args below.
    "port",
    "nnodes",
    "node_rank",
    "dist_init_addr",
    "gpu_id_step",
    "base_gpu_id",
    "nccl_port",
    "gated_launch_port",
    "skip_server_warmup",
    "enable_return_routed_experts",
    "enable_return_indexer_topk",
    *SGLANG_OUTPUT_STORE_FIELDS,
    "enable_routed_experts_forcing",
]

# tp_size comes from --eval-num-gpus-per-engine, which also places the engines.
_EVAL_SKIPPED_SERVER_ARGS = _SKIPPED_SERVER_ARGS + ["tp_size"]


def _add_prefixed_server_args(parser, *, flag_prefix: str, dest_prefix: str, skipped_args: list[str], inherit: bool):
    """Register ``ServerArgs.add_cli_args`` as ``--{flag_prefix}-*`` -> ``args.{dest_prefix}*``.

    ``inherit=True`` defaults to SUPPRESS, so an unset flag leaves no attribute to inherit over.
    """
    old_add_argument = parser.add_argument

    def new_add_argument_wrapper(*name_or_flags, **kwargs):
        """
        Add arguments to the parser, ensuring that the server arguments are prefixed and skippable.
        """
        # Determine the canonical name for skip check (e.g., "model_path")
        canonical_name_for_skip_check = None
        if "dest" in kwargs:
            canonical_name_for_skip_check = kwargs["dest"]
        else:
            for flag_name_candidate in name_or_flags:
                if isinstance(flag_name_candidate, str) and flag_name_candidate.startswith("--"):
                    # Derive from first long flag: --foo-bar -> foo_bar
                    stem = flag_name_candidate[2:]
                    canonical_name_for_skip_check = stem.replace("-", "_")
                    break
            # If no long flag and no dest, skip logic might not catch it unless short flags imply a dest.

        if canonical_name_for_skip_check and canonical_name_for_skip_check in skipped_args:
            return  # Skip this entire argument definition

        # If not skipped, proceed to prefix flags and dest
        new_name_or_flags_list = []
        for item_flag in name_or_flags:
            if isinstance(item_flag, str) and item_flag.startswith("-"):
                original_flag_stem = item_flag.lstrip("-")  # "foo-bar" from "--foo-bar", or "f" from "-f"
                prefixed_item = f"--{flag_prefix}-{original_flag_stem}"
                new_name_or_flags_list.append(prefixed_item)
            else:
                # Positional arguments or non-string items
                new_name_or_flags_list.append(item_flag)

        # Prepare kwargs for the actual add_argument call.
        # Make a copy to avoid modifying the original kwargs dict.
        final_kwargs = kwargs.copy()

        # If 'dest' is explicitly provided and is a string, prefix it.
        # This ensures the attribute on the args namespace becomes, e.g., args.sglang_dest_name.
        if "dest" in final_kwargs and isinstance(final_kwargs["dest"], str):
            original_dest = final_kwargs["dest"]
            # Avoid double prefixing if dest somehow already starts with the prefix
            if not original_dest.startswith(dest_prefix):
                final_kwargs["dest"] = f"{dest_prefix}{original_dest}"
        elif "dest" not in final_kwargs:
            # argparse derives dest from the first alias, so store parallel sizes under SGLang's short field names.
            for item_flag in name_or_flags:
                if not isinstance(item_flag, str) or not item_flag.startswith("--"):
                    continue
                canonical_dest = item_flag[2:].replace("-", "_")
                if canonical_dest in ("tp_size", "dp_size", "pp_size", "ep_size"):
                    final_kwargs["dest"] = f"{dest_prefix}{canonical_dest}"
                    break

        action = final_kwargs.get("action")
        # SGLang's DeprecatedChoiceToFlagAction (matched by name: sglang-miles lacks it) sets the dests named in
        # `flags` and passes its own default=SUPPRESS, so prefix those dests and flags and add no default.
        is_deprecated_choice_map = isinstance(action, type) and action.__name__ == "DeprecatedChoiceToFlagAction"
        if is_deprecated_choice_map:
            final_kwargs["flags"] = {
                choice: (f"{dest_prefix}{target_dest}", f"--{flag_prefix}-{new_flag.lstrip('-')}")
                for choice, (target_dest, new_flag) in final_kwargs["flags"].items()
            }

        if inherit and not is_deprecated_choice_map:
            final_kwargs["default"] = argparse.SUPPRESS
            if action in ("store_true", "store_false"):
                # store_true can only turn a field on; an override must also turn one off.
                final_kwargs["action"] = argparse.BooleanOptionalAction
                final_kwargs.pop("const", None)
                final_kwargs.pop("nargs", None)

        old_add_argument(*new_name_or_flags_list, **final_kwargs)

    parser.add_argument = new_add_argument_wrapper
    ServerArgs.add_cli_args(parser)
    del parser.add_argument


def collect_eval_sglang_overrides(args) -> dict:
    """``ServerArgs`` fields set via ``--eval-sglang-*``; absent means inherit ``--sglang-*``."""
    return {
        key.removeprefix("eval_sglang_"): value
        for key, value in config_values(args).items()
        if key.startswith("eval_sglang_")
    }


def sglang_attention_dp_enabled(*, attn_dp_size: int) -> bool:
    return attn_dp_size > 1


def sglang_num_dp_ranks(*, dp_size: int, attn_dp_size: int) -> int:
    """Schedulers per engine, one per data-parallel rank: SGLang's ``num_dp_ranks``."""
    return dp_size * attn_dp_size


def add_sglang_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    from miles.backends.sglang_utils.sglang_config import SglangConfig

    SglangConfig.add_arguments(parser)
    return parser


def validate_args(args):
    args.sglang_tp_size = args.rollout_num_gpus_per_engine // args.sglang_pp_size

    # "auto" given explicitly counts as unset: on TPU it would mean fp8, which needs an explicit fp8_e4m3
    if args.sglang_kv_cache_dtype == "auto" and current_platform.rollout_kv_cache_dtype is not None:
        args.sglang_kv_cache_dtype = current_platform.rollout_kv_cache_dtype

    if args.loss_type == "score_centering":
        # Score centering forces the base LM-head setting on, overriding the parsed
        # value to avoid lower-precision logits rounding before rollout probabilities.
        # This trades serving compute/memory for precision; per-engine overrides still win.
        args.sglang_enable_fp32_lm_head = True

    if args.true_on_policy_mode:
        # True on-policy mode overrides the parsed setting to keep inference deterministic.
        args.sglang_enable_deterministic_inference = True
        if args.sglang_speculative_algorithm is not None:
            # Speculative verify samples from an fp32 softmax with tree rejection sampling,
            # not the bf16 log-softmax the trainer reproduces, so bitwise parity cannot hold.
            raise ValueError(
                "--true-on-policy-mode does not support speculative decoding "
                f"(--sglang-speculative-algorithm {args.sglang_speculative_algorithm})"
            )

    if args.recompute_logprobs_via_prefill:
        # Prefill logprob recomputation overrides both parsed settings for deterministic scoring.
        args.sglang_enable_prefill_only_deterministic_inference = True
        args.sglang_enable_deterministic_inference = True

    # SGLang runs dp_size replicas of tp_size * pp_size GPUs each, but an engine holds only
    # --rollout-num-gpus-per-engine GPUs.
    assert args.sglang_dp_size == 1, (
        f"--sglang-dp-size {args.sglang_dp_size} asks SGLang for data-parallel replicas inside one engine, "
        "which miles does not launch; use --sglang-attn-dp-size for attention DP"
    )

    # An explicit engine load-balancing policy must receive requests without a router-selected DP rank.
    if (
        sglang_attention_dp_enabled(attn_dp_size=args.sglang_attn_dp_size)
        and args.sglang_load_balance_method == "auto"
    ):
        args.router_dp_aware = True

    if args.sglang_router_policy is None and args.use_session_server:
        args.sglang_router_policy = "manual"
        if args.router_assignment_mode == "random":
            args.router_assignment_mode = "min_load"

    if args.sglang_router_ip:
        args.sglang_router_ip = wrap_ipv6(args.sglang_router_ip)
