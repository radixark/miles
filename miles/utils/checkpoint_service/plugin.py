"""The checkpoint service, installed with ``--custom-checkpointer-path
miles.utils.checkpoint_service.plugin.create_checkpointer``: every save writes a fresh attempt directory, and a
step exists once its manifest is committed (miles.utils.checkpoint_service.manifest)."""

import logging
import os
from argparse import Namespace

from miles.ray.checkpointer import CheckpointerContext
from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.checkpoint_service.committer import CheckpointCommitter
from miles.utils.checkpoint_service.manifest import (
    compute_attempt_dir,
    compute_step_dir,
    find_damaged_files,
    resolve_committed_attempt,
)
from miles.utils.checkpoint_service.upload.download import resolve_remote_load
from miles.utils.checkpoint_service.upload.object_store import is_remote_uri, split_uri
from miles.utils.lora.utils import is_lora_enabled
from miles.utils.workers.types import ClusterBackend, DeployComponent

logger = logging.getLogger(__name__)


class CheckpointServiceConfig(BaseConfig):
    save_engine_weights_interval: A[
        int | None,
        Arg(
            help=(
                "Every N rollouts, the weight update also writes the weights it streams to the rollout engines into "
                "that step's checkpoint (weights/: an HF checkpoint in the engines' format, quantized ones included), "
                "so an eval service can start from committed steps. "
                "Must be a multiple of --save-interval and --update-weights-interval. Off when unset."
            )
        ),
    ] = None
    save_upload_uri: A[
        str | None,
        Arg(
            help=(
                "s3://bucket/prefix or gs://bucket/prefix: upload every committed checkpoint step there from the "
                "driver, in the background. Off when unset."
            )
        ),
    ] = None
    save_upload_max_lag_hours: A[
        float | None,
        Arg(
            help=(
                "Stop the run right after the next local commit when the oldest committed step not yet uploaded "
                "is older than this. Off when unset."
            )
        ),
    ] = None
    save_upload_allow_user_credentials: A[
        bool,
        Arg(help="Allow uploading with SSO or long-term user credentials instead of a workload identity."),
    ] = False
    save_upload_drain_timeout_s: A[
        float,
        Arg(help="After the last rollout, wait at most this long for queued uploads to finish."),
    ] = 1800
    load_download_dir: A[
        str | None,
        Arg(help="Local directory a remote --load (s3:// or gs://) downloads its committed step into."),
    ] = None


def create_checkpointer(args: Namespace, context: CheckpointerContext) -> CheckpointCommitter:
    config: CheckpointServiceConfig = args.custom_checkpointer_path.config
    return CheckpointCommitter(
        args, context, save_engine_weights_interval=config.save_engine_weights_interval, upload_config=config
    )


def prepare_args(args: Namespace) -> None:
    """Refuse options that save outside a step's attempt directory or that this service does not run, then download
    a remote --load, so resolve_load sees a local directory."""
    for flag, path in (("--save", args.save), ("--critic-save", args.critic_save)):
        if is_remote_uri(path):
            raise ValueError(
                f"{flag} {path} is remote, but checkpoints are written to a local directory. Set {flag} to a local "
                "directory and --save-upload-uri to the remote prefix the committed steps are uploaded to."
            )
    if args.megatron_config is not None:
        raise ValueError(
            "The checkpoint service does not support --megatron-config: its trainers save in place under "
            "<save>/trainers/<trainer_id>, outside the attempt directory of a step."
        )
    if args.train_backend == "megatron" and args.save_retain_interval is not None:
        raise ValueError(
            "The checkpoint service cannot be combined with --save-retain-interval, which deletes checkpoints by the "
            "tracker in --save. Drop it: --keep-recent-checkpoints / --keep-checkpoint-every prune committed steps."
        )
    if args.custom_megatron_post_save_hook_path is not None:
        raise ValueError(
            "The checkpoint service does not run --custom-megatron-post-save-hook-path: the hook would see a step "
            "before it commits. Read committed steps from <save>/_manifests instead."
        )
    _validate_engine_weights_export_args(args)
    _validate_checkpoint_upload_args(args)
    _download_remote_load(args)


def resolve_load(request: LoadRequest) -> LoadRequest:
    """Point a --load that holds manifests at a committed attempt: the newest step, or the one --ckpt-step names.
    Every reader then sees a plain checkpoint root; a --load without manifests is left as given."""
    committed = resolve_committed_attempt(request.load, step=request.ckpt_step)
    if committed is None:
        return request
    roots = {"save": request.load}
    if request.critic_load is not None:
        # critic step dir present: a missing attempt is damage
        if compute_step_dir(request.critic_load, step=committed.step).is_dir():
            roots["critic_save"] = request.critic_load
        elif committed.files.get("critic_save"):
            raise ValueError(
                f"Committed step {committed.step} saved a critic, but --critic-load {request.critic_load} has no "
                f"step {committed.step}. Point --critic-load at the --critic-save of the run that committed it."
            )
    for label, root in roots.items():
        damaged = find_damaged_files(
            root, step=committed.step, attempt=committed.attempt, files=committed.files.get(label, [])
        )
        if damaged:
            raise ValueError(
                f"Committed step {committed.step} under {root} is damaged: {len(damaged)} files are missing or "
                f"truncated (e.g. {damaged[:3]}). Resume from an earlier step with --ckpt-step."
            )
    attempt_dirs = {
        label: str(compute_attempt_dir(root, step=committed.step, attempt=committed.attempt))
        for label, root in roots.items()
    }
    logger.info(f"Resuming from committed step {committed.step}: --load {attempt_dirs['save']}")
    return request.model_copy(
        update={"load": attempt_dirs["save"], "critic_load": attempt_dirs.get("critic_save", request.critic_load)}
    )


def _validate_engine_weights_export_args(args: Namespace) -> None:
    interval = args.save_engine_weights_interval
    if interval is None:
        return
    if interval <= 0:
        raise ValueError(f"--save-engine-weights-interval must be positive, got {interval}.")
    if args.save_interval is None or interval % args.save_interval != 0:
        raise ValueError(
            f"--save-engine-weights-interval {interval} must be a multiple of --save-interval {args.save_interval}: "
            "the engine weights are a part of a checkpoint step."
        )
    if interval % args.update_weights_interval != 0:
        raise ValueError(
            f"--save-engine-weights-interval {interval} must be a multiple of --update-weights-interval "
            f"{args.update_weights_interval}: the export writes the weights a weight update streams."
        )
    if args.hf_checkpoint is None or not os.path.isdir(args.hf_checkpoint):
        raise ValueError(
            "--save-engine-weights-interval copies the config and tokenizer files of --hf-checkpoint next to the "
            f"exported weights, so --hf-checkpoint must be a local directory, got {args.hf_checkpoint!r}."
        )
    if is_lora_enabled(args):
        raise ValueError(
            "--save-engine-weights-interval does not support LoRA: the export would hold the base weights without "
            "the adapter."
        )
    if (refusal := _engine_weights_export_refusal(args)) is not None:
        raise ValueError(f"--save-engine-weights-interval: {refusal}.")
    # --load-debug-rollout-data sets --debug-train-only only after this check
    for flag, enabled in [
        ("--debug-train-only", args.debug_train_only),
        ("--load-debug-rollout-data", args.load_debug_rollout_data is not None),
        ("--debug-rollout-only", args.debug_rollout_only),
        ("--debug-skip-weight-update", args.debug_skip_weight_update),
    ]:
        if enabled:
            raise ValueError(f"--save-engine-weights-interval writes during weight updates; {flag} runs none.")


def _engine_weights_export_refusal(args: Namespace) -> str | None:
    """WeightUpdater._export_refusal, decided from the flags: every rank must stream every bucket."""
    mode = args.update_weight_transfer_mode
    # colocated (cuda_ipc) and ici updates gather the pipeline stages; Megatron's bridge iterator always does
    megatron_bridge = args.train_backend == "megatron" and args.megatron_to_hf_mode == "bridge"
    if not (args.colocate or mode == "ici" or megatron_bridge):
        return (
            f"non-colocated {mode!r} weight transfer leaves each pipeline stage its own buckets, so every export "
            "would fail; use --colocate, or --megatron-to-hf-mode bridge on Megatron"
        )
    if args.train_backend == "torchtitan" and mode == "ici":
        return "'ici' weight transfer on torchtitan streams each rank's own experts, so a split export drops experts"
    return None


def _validate_checkpoint_upload_args(args: Namespace) -> None:
    if args.save_upload_uri is None:
        if args.save_upload_max_lag_hours is not None or args.save_upload_allow_user_credentials:
            raise ValueError(
                "--save-upload-max-lag-hours and --save-upload-allow-user-credentials need --save-upload-uri."
            )
        return
    if args.save is None:
        raise ValueError("--save-upload-uri uploads the steps committed under --save: set --save.")
    split_uri(args.save_upload_uri)
    if is_lora_enabled(args):
        raise ValueError(
            "--save-upload-uri does not upload LoRA checkpoints yet: their iter_N/adapter is a symlink, which the "
            "manifest does not record, so a resumed run would not find the adapter."
        )
    if args.save_upload_max_lag_hours is not None and args.save_upload_max_lag_hours <= 0:
        raise ValueError(f"--save-upload-max-lag-hours must be positive, got {args.save_upload_max_lag_hours}.")
    if args.save_upload_drain_timeout_s < 0:
        raise ValueError(f"--save-upload-drain-timeout-s must be >= 0, got {args.save_upload_drain_timeout_s}.")


def _download_remote_load(args: Namespace) -> None:
    if is_remote_uri(args.load):
        if DeployComponent(args.deploy_component).is_split():
            raise ValueError(
                f"--load {args.load} is remote, and --deploy-component {args.deploy_component} splits the run into "
                "deployments that each parse these arguments, so each would pick and download its own step. "
                "Download the step once and pass its local directory as --load."
            )
        if ClusterBackend(args.cluster_backend) is ClusterBackend.KUBERNETES:
            raise ValueError(
                f"--load {args.load} is remote, and a Kubernetes launcher parses these arguments on its own machine, "
                "so it would download the step there. Download the step once and pass its local directory as --load."
            )
    resolve_remote_load(args)


create_checkpointer.config_class = CheckpointServiceConfig
create_checkpointer.prepare_args = prepare_args
create_checkpointer.resolve_load = resolve_load
