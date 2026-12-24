"""The checkpoint service, installed with ``--custom-checkpointer-path
miles.utils.checkpoint_service.plugin.create_checkpointer``: every save writes a fresh attempt directory, and a
step exists once its manifest is committed (miles.utils.checkpoint_service.manifest)."""

import logging
from argparse import Namespace
from pathlib import Path

from miles.backends.training_utils.checkpoint.tracker import CHECKPOINT_TRACKER_FILENAME
from miles.ray.checkpointer import CheckpointerContext
from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.checkpoint_service.adapter import (
    is_adapter_checkpoint,
    local_base_paths,
    resolve_rl_adapter,
    validate_adapter_critic,
)
from miles.utils.checkpoint_service.committer import CheckpointCommitter
from miles.utils.checkpoint_service.manifest import (
    STEP_DIRNAME,
    CommittedAttempt,
    committed_steps,
    compute_attempt_dir,
    compute_step_dir,
    find_damaged_files,
    resolve_committed_attempt,
)
from miles.utils.checkpoint_service.upload.download import resolve_remote_load
from miles.utils.checkpoint_service.upload.object_store import (
    DEFAULT_DOWNLOAD_RANGE_CONCURRENCY,
    is_remote_uri,
    split_uri,
)
from miles.utils.lora.utils import is_lora_enabled
from miles.utils.workers.types import ClusterBackend, DeployComponent

logger = logging.getLogger(__name__)


class CheckpointServiceConfig(BaseConfig):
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
        Arg(help="Download a remote --load or --lora-adapter-path (s3:// or gs://) into this directory."),
    ] = None
    load_download_range_concurrency: A[
        int | None,
        Arg(
            help=(
                "Concurrent byte-range GET streams shared across files when downloading an S3 checkpoint "
                f"(default: {DEFAULT_DOWNLOAD_RANGE_CONCURRENCY})."
            )
        ),
    ] = None


def create_checkpointer(args: Namespace, context: CheckpointerContext) -> CheckpointCommitter:
    config: CheckpointServiceConfig = args.custom_checkpointer_path.config
    return CheckpointCommitter(
        args, context, save_engine_weights_interval=args.save_engine_weights_interval, upload_config=config
    )


def _is_adapter_output_load(args: Namespace) -> bool:
    """Launchers can name an adapter run as --load while the backend initializes from separate weights."""
    adapter = args.lora_adapter_path
    if not adapter or not args.load or is_remote_uri(args.load):
        return False
    if args.train_backend == "megatron":
        if not args.ref_load and not (args.hf_checkpoint and args.megatron_to_hf_mode == "bridge"):
            return False
    elif args.train_backend != "torchtitan" or not args.hf_checkpoint:
        return False
    load = Path(args.load).resolve()
    output = args.save and load == Path(args.save).resolve()
    if not output and (is_remote_uri(adapter) or not Path(adapter).resolve().is_relative_to(load)):
        return False
    # With a direct adapter, an explicit selector belongs to the base.
    if vars(args).get("ckpt_step") is not None and not is_remote_uri(adapter) and not committed_steps(adapter):
        return False
    committed = resolve_committed_attempt(args.load, step=None)
    if committed is None:
        return False
    root = compute_attempt_dir(args.load, step=committed.step, attempt=committed.attempt)
    return not (root / CHECKPOINT_TRACKER_FILENAME).exists() and is_adapter_checkpoint(
        root, committed.step, committed.files.get("save", [])
    )


def _cleanup_can_remove(root: Path, inputs: set[Path]) -> bool:
    if root in inputs and committed_steps(root):
        return True
    # Cleanup also removes attempts under a step, even if this run has no manifest for it.
    for path in inputs:
        if path.is_relative_to(root):
            parts = path.relative_to(root).parts
            if parts and STEP_DIRNAME.fullmatch(parts[0]):
                return True
    return False


def prepare_args(args: Namespace) -> None:
    """Refuse options that save outside a step's attempt directory or that this service does not run, then resolve
    remote checkpoints and adapter roots before the trainer reads its arguments."""
    if _is_adapter_output_load(args):
        args.load = None  # keep the backend's reference or HF initialization
    bases = {path for _, path in local_base_paths(args)} if is_lora_enabled(args) else set()
    for flag, path in (("--save", args.save), ("--critic-save", args.critic_save)):
        if is_remote_uri(path):
            raise ValueError(
                f"{flag} {path} is remote, but checkpoints are written to a local directory. Set {flag} to a local "
                "directory and --save-upload-uri to the remote prefix the committed steps are uploaded to."
            )
        if bases and path is not None and _cleanup_can_remove(Path(path).resolve(), bases):
            raise ValueError(f"Use a separate {flag} directory for LoRA. Retention could prune the frozen base.")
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
    _validate_checkpoint_upload_args(args)
    _prepare_load(args)


def resolve_load(request: LoadRequest) -> LoadRequest:
    """Point a --load that holds manifests at a committed attempt: the newest step, or the one --ckpt-step names.
    Every reader then sees a plain checkpoint root; a --load without manifests is left as given."""
    committed = resolve_committed_attempt(request.load, step=request.ckpt_step)
    if committed is None:
        return request
    resolved = _resolve_attempt_roots(request, committed)
    if is_adapter_checkpoint(Path(resolved.load), committed.step, committed.files.get("save", [])):
        raise ValueError(f"Step {committed.step} of {request.load} is a LoRA checkpoint. Use --lora-adapter-path.")
    return resolved


def _resolve_attempt_roots(request: LoadRequest, committed: CommittedAttempt) -> LoadRequest:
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
    logger.info(f"Resuming from committed step {committed.step} at {attempt_dirs['save']}")
    return request.model_copy(
        update={"load": attempt_dirs["save"], "critic_load": attempt_dirs.get("critic_save", request.critic_load)}
    )


def _validate_checkpoint_upload_args(args: Namespace) -> None:
    if args.save_upload_uri is None:
        if args.save_upload_max_lag_hours is not None or args.save_upload_allow_user_credentials:
            raise ValueError(
                "--save-upload-max-lag-hours and --save-upload-allow-user-credentials need --save-upload-uri."
            )
        return
    if args.save is None:
        raise ValueError("--save-upload-uri uploads the steps committed under --save: set --save.")
    destination = split_uri(args.save_upload_uri)
    if is_lora_enabled(args) and is_remote_uri(args.load) and destination == split_uri(args.load):
        raise ValueError(
            "Use a separate --save-upload-uri for LoRA. Uploading adapters to the frozen base's --load prefix "
            "would mix checkpoints and could prune the base."
        )
    if args.save_upload_max_lag_hours is not None and args.save_upload_max_lag_hours <= 0:
        raise ValueError(f"--save-upload-max-lag-hours must be positive, got {args.save_upload_max_lag_hours}.")
    if args.save_upload_drain_timeout_s < 0:
        raise ValueError(f"--save-upload-drain-timeout-s must be >= 0, got {args.save_upload_drain_timeout_s}.")


def _prepare_load(args: Namespace) -> None:
    adapter = args.lora_adapter_path
    remote_adapter = is_remote_uri(adapter)
    if remote_adapter and is_remote_uri(args.load):
        raise ValueError("A remote --lora-adapter-path needs a local base model. Download --load separately.")
    if remote_adapter or is_remote_uri(args.load):
        source = "--lora-adapter-path" if remote_adapter else "--load"
        if DeployComponent(args.deploy_component).is_split():
            raise ValueError(
                f"{source} is remote, and --deploy-component {args.deploy_component} splits the run into "
                "deployments that each parse these arguments. Download the step once and pass its local path."
            )
        if ClusterBackend(args.cluster_backend) is ClusterBackend.KUBERNETES:
            raise ValueError(
                f"{source} is remote, and a Kubernetes launcher would download the step on its own machine. "
                "Download the step once and pass its local path."
            )
    if adapter is not None and not remote_adapter:
        _resolve_local_adapter(args, adapter)
    resolve_remote_load(args, adapter_uri=adapter if remote_adapter else None)


def _resolve_local_adapter(args: Namespace, adapter: str) -> None:
    # A direct adapter path (including a PEFT warm start) leaves --ckpt-step with the base model.
    step = vars(args).get("ckpt_step")
    committed = resolve_committed_attempt(adapter, step=step)
    if committed is None:
        return
    # Only the base load request is replayed on restart. Split launchers choose their steps independently.
    if (
        ClusterBackend(args.cluster_backend) is ClusterBackend.KUBERNETES
        or DeployComponent(args.deploy_component).is_split()
    ):
        raise ValueError(
            "Kubernetes and split deployments cannot resolve a LoRA service root consistently. "
            "Pass a specific iter_N/adapter directory as --lora-adapter-path."
        )
    validate_adapter_critic(committed.step, committed.files, advantage_estimator=args.advantage_estimator)
    if args.advantage_estimator == "ppo" and args.critic_load is None:
        raise ValueError(
            f"LoRA step {committed.step} saved a critic. Set --critic-load to that run's --critic-save root."
        )
    critic = args.critic_load if committed.files.get("critic_save") else None
    request = LoadRequest(load=adapter, critic_load=critic, ckpt_step=step)
    resolved = _resolve_attempt_roots(request, committed)
    # A fork cleans up both output trees using only the new actor's manifests.
    if args.save and Path(args.save).resolve() != Path(adapter).resolve():
        inputs = {Path(resolved.load).resolve()}
        outputs = [Path(args.save).resolve()]
        if args.advantage_estimator == "ppo":
            inputs.add(Path(resolved.critic_load).resolve())
            if args.critic_save:
                outputs.append(Path(args.critic_save).resolve())
        if any(_cleanup_can_remove(root, inputs) for root in outputs):
            raise ValueError(
                "Fork into separate --save and --critic-save roots. Cleanup could delete original attempts."
            )
    args.lora_adapter_path = str(
        resolve_rl_adapter(Path(resolved.load), committed.step, committed.files.get("save", []))
    )
    args.resolved_adapter_step = committed.step
    if critic is not None:
        args.critic_load = resolved.critic_load
    args.ckpt_step = None  # the adapter consumed the step, the frozen base has its own iteration


create_checkpointer.config_class = CheckpointServiceConfig
create_checkpointer.prepare_args = prepare_args
create_checkpointer.resolve_load = resolve_load
