import logging
import re
import shutil
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.utils import unwrap_model

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import get_checkpoint_name, get_loaded_iteration
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from torch.serialization import safe_globals

from miles.backends.megatron_utils.lora.native.modules.linear import adapters_hidden_context
from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace, has_hf_checkpoint
from miles.backends.training_utils.checkpoint.tracker import (
    CHECKPOINT_TRACKER_FILENAME,
    find_tracked_checkpoint,
    tracked_checkpoint_dir,
)
from miles.backends.training_utils.model_companion import (
    ModelCompanionInstallationUtils,
    ModelCompanionSampleConsumptionUtils,
)
from miles.utils import megatron_bridge_utils
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.file_utils import fsync_path
from miles.utils.msc_utils import is_msc_path, storage_is_dir, storage_path, storage_reader
from miles_plugins.models.deepseek_v4.arguments import assert_checkpoint_is_current, is_dsv4_model
from miles_plugins.models.muse_glimmer import MODEL_PROVIDER as GLIMMER_PROVIDER

from .model_provider import LinearForLastLayer
from .msc import assert_megatron_msc_enabled, reject_msc_hf_checkpoint

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint", "load_checkpoint", "has_checkpoint_files"]


class _CheckpointLoadResult(NamedTuple):
    iteration: int
    restored_trained_iteration: bool


def load_checkpoint(
    ddp_model: Sequence[torch.nn.Module],
    optimizer: Any | None,
    opt_param_scheduler: Any | None,
    checkpointing_context: dict[str, Any] | None,
    skip_load_to_model_and_opt: bool,
    *,
    args: TrainerConfig,
) -> _CheckpointLoadResult:
    # ref: how megatron `load_checkpoint` gets directory

    load_path = args.backend.load
    ckpt_step = args.backend.ckpt_step

    has_local_checkpoint_manager = "local_checkpoint_manager" in (checkpointing_context or {})
    if has_local_checkpoint_manager:
        logger.info("Skipping disk path validation: using in-memory checkpoint via local_checkpoint_manager")
    elif not has_checkpoint_files(load_path):
        raise FileNotFoundError(
            f"Checkpoint {load_path!r} does not exist or is an empty directory. Check the path on this worker."
        )

    if SNAPSHOT_TESTING_ENABLED:
        ConfigSnapshotDumper.dump(
            stage="checkpoint_load",
            config={"args": args, "load": load_path, "local_checkpoint_manager": has_local_checkpoint_manager},
        )

    if has_local_checkpoint_manager or ckpt_step is not None or _is_megatron_checkpoint(load_path):
        checkpoint_path = (
            get_checkpoint_name(load_path, ckpt_step, return_base_dir=True) if ckpt_step is not None else load_path
        )
        if not has_local_checkpoint_manager and is_dsv4_model(args.backend):
            assert_checkpoint_is_current(checkpoint_path)
        if not has_local_checkpoint_manager and _has_linear_attention(ddp_model):
            assert_linear_attn_checkpoint_is_current(checkpoint_path)
        if not has_local_checkpoint_manager:
            assert_megatron_msc_enabled(load_path)
        with safe_globals([MegatronArgsNamespace]), args.backend.mutable():
            result_iteration, _ = _load_checkpoint_megatron(
                ddp_model=ddp_model,
                optimizer=optimizer,
                opt_param_scheduler=opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=skip_load_to_model_and_opt,
            )
        if is_msc_path(load_path) and not has_local_checkpoint_manager and get_loaded_iteration() == -1:
            raise RuntimeError(
                f"Megatron found no checkpoint tracker under {load_path} although Miles did; MSC reads it with "
                "an error-swallowing is_file(), so a storage error here would otherwise train from random weights."
            )
        if ckpt_step is not None and not args.backend.finetune and result_iteration != ckpt_step:
            raise ValueError(f"Requested checkpoint step {ckpt_step}, but Megatron loaded step {result_iteration}")
        restored_trained_iteration = not args.backend.finetune
    else:
        # The HF loaders read local paths only; validate_msc_checkpoint_args rejects this at launch already.
        reject_msc_hf_checkpoint("--load", load_path)
        if args.backend.exit_on_missing_checkpoint and not has_hf_checkpoint(load_path):
            raise FileNotFoundError(f"No checkpoint found under --load={load_path!r}")
        result_iteration, _ = _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )
        restored_trained_iteration = False

    ModelCompanionSampleConsumptionUtils.clear_for_finetune(ddp_model, args=args.backend)

    return _CheckpointLoadResult(iteration=result_iteration, restored_trained_iteration=restored_trained_iteration)


def fsync_save_metadata(save_root: str, iteration: int) -> None:
    """Call on rank 0 once a save finished. Megatron's rank 0 writes the tracker and the iteration's small
    files (metadata.json, the integrity manifest) without fsync; with --ckpt-format torch_dist the .distcp writers
    fsync their own, other formats' shards are not fsynced."""
    iteration_dir = Path(get_checkpoint_name(save_root, iteration, return_base_dir=True))
    files = [path for path in iteration_dir.iterdir() if path.is_file() and path.suffix != ".distcp"]
    for path in [*files, Path(save_root) / CHECKPOINT_TRACKER_FILENAME]:
        fsync_path(path)
    fsync_path(iteration_dir)
    fsync_path(save_root)


def publish_as_release(save_dir: str) -> None:
    """Rename this run's iteration directory to ``release``, replacing an earlier conversion.

    ``shutil.move`` into an existing directory nests rather than replaces, which would leave the
    previous conversion's weights in place behind a tracker that says the new one is there.
    """
    source_dir = get_checkpoint_name(save_dir, 1, False, return_base_dir=True)
    target_dir = get_checkpoint_name(save_dir, -1, True, return_base_dir=True)
    shutil.rmtree(target_dir, ignore_errors=True)
    shutil.move(source_dir, target_dir)


LINEAR_ATTN_LAYOUT_KEY = "weight_layout_version"


def _has_linear_attention(ddp_model) -> bool:
    return any(LINEAR_ATTN_LAYOUT_KEY in name for chunk in ddp_model for name, _ in chunk.named_buffers())


def assert_linear_attn_checkpoint_is_current(load_dir: str) -> None:
    """Reject torch_dist checkpoints written before the shared linear-attention layer (group-major GDN
    q/k/v and conv rows, Kimi-K3 KDA under linear_attn.*). Megatron skips tensors a checkpoint lacks, so
    such a checkpoint would load scrambled or half-initialized instead of failing."""
    path = tracked_checkpoint_dir(load_dir)
    if not storage_is_dir(path):
        return
    if not any(
        key.endswith(LINEAR_ATTN_LAYOUT_KEY) for key in storage_reader(str(path)).read_metadata().state_dict_metadata
    ):
        raise ValueError(
            f"{load_dir} was written before the shared linear-attention layer's weight layout and would load "
            "scrambled. Re-convert it from the HuggingFace checkpoint (tools/convert_hf_to_torch_dist.py)."
        )


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return find_tracked_checkpoint(path) is not None or bool(re.fullmatch(r"iter_\d{7}", Path(path).name))


@contextmanager
def _hide_critic_value_head_from_hf_load(ddp_model):
    value_heads = [
        (chunk, name, head)
        for chunk in unwrap_model(ddp_model)
        for name, head in chunk.named_children()
        if isinstance(head, LinearForLastLayer)
    ]
    for chunk, name, _ in value_heads:
        delattr(chunk, name)
    try:
        yield
    finally:
        for chunk, name, head in value_heads:
            setattr(chunk, name, head)


def create_mbridge_for_model(model, hf_path: str):
    """An mbridge bridge for ``hf_path`` that loads into ``model``, which miles built rather than mbridge."""
    import miles_plugins.mbridge  # noqa: F401
    from mbridge import AutoBridge

    # the built model's rows, not Megatron's padded_vocab_size: Inkling builds unpadded
    model_vocab_rows = unwrap_model(model)[0].vocab_size
    # any non-None value turns on mbridge's pad on load
    bridge = AutoBridge.from_pretrained(hf_path, trust_remote_code=True, make_vocab_size_divisible_by=model_vocab_rows)
    text_config = bridge.hf_config.get_text_config()
    # the checkpoint's embedding rows: Inkling's config reports the unpadded vocab as
    # vocab_size and the rows it stores as padded_vocab_size
    hf_vocab_size = (
        getattr(text_config, "padded_vocab_size", None) or text_config.vocab_size
    )  # config-access-exempt: only checkpoints that store a padded embedding declare it
    assert (
        model_vocab_rows >= hf_vocab_size
    ), f"the model was built with fewer vocab rows ({model_vocab_rows}) than {hf_path} holds ({hf_vocab_size})"
    # mbridge sets these only in its own model provider
    bridge.vocab_size, bridge.padded_vocab_size = hf_vocab_size, model_vocab_rows
    return bridge


def _load_hf_weights_with_mbridge(ddp_model, args, load_path: str) -> None:
    """Raw-mode HF load through mbridge for models Megatron-Bridge lacks; staging copies bypass the memory saver."""
    if args.offload_train:
        from torch_memory_saver import torch_memory_saver

        bypass = torch_memory_saver.disable()
        # mbridge's state_dict() would re-allocate expert_bias as fp32 inside the bypass,
        # leaving that persistent buffer outside the saver
        for chunk in unwrap_model(ddp_model):
            for module in chunk.modules():
                if isinstance(module, TopKRouter):
                    module._maintain_float32_expert_bias()
    else:
        bypass = nullcontext()
    logger.info(f"Load checkpoint from HuggingFace model into Megatron via mbridge (path={load_path})")
    slots = _plain_tensor_slots(ddp_model) if args.offload_train else []
    with (
        ModelCompanionInstallationUtils.hide(ddp_model),
        _hide_critic_value_head_from_hf_load(ddp_model),
        adapters_hidden_context(ddp_model),
        bypass,
    ):
        bridge = create_mbridge_for_model(ddp_model, load_path)
        bridge.load_weights(ddp_model, load_path, memory_efficient=True)
    # a tensor reallocated or rebound during the load (the MoE router rebuilds its FP32 expert bias whenever
    # mbridge calls state_dict) lives in the bypass pool, outside the memory saver: it is never paused and has
    # no host backup, and the colocated LoRA weight sync reads that backup, so copy it back under the saver
    for container, name, address in slots:
        current = container.get(name)
        if (
            current is not None
            and type(current.data) is torch.Tensor
            and current.is_cuda
            and current.data_ptr() != address
        ):
            current.data = current.data.clone()
    torch.cuda.synchronize()


def _plain_tensor_slots(ddp_model) -> list[tuple[dict[str, torch.Tensor | None], str, int | None]]:
    """(container, name, data_ptr) for every CUDA plain-tensor or unset parameter/buffer slot."""
    return [
        (container, name, None if tensor is None else tensor.data_ptr())
        for chunk in unwrap_model(ddp_model)
        for module in chunk.modules()
        for container in (module._parameters, module._buffers)
        for name, tensor in container.items()
        if tensor is None or (type(tensor.data) is torch.Tensor and tensor.is_cuda)
    ]


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    # Glimmer uses NVIDIA Bridge for the base checkpoint even when native LoRA exports in raw mode.
    provider = args.custom_model_provider_path
    native_glimmer = args.megatron_to_hf_mode == "raw" and provider is not None and provider.path == GLIMMER_PROVIDER
    if args.megatron_to_hf_mode != "bridge" and not native_glimmer:
        _load_hf_weights_with_mbridge(ddp_model, args, load_path)
    else:
        logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")

        with (
            megatron_bridge_utils.patch_megatron_model(ddp_model),
            _hide_critic_value_head_from_hf_load(ddp_model),
            adapters_hidden_context(ddp_model) if native_glimmer else nullcontext(),
        ):
            bridge = megatron_bridge_utils.load_auto_bridge(load_path)
            bridge.load_hf_weights(ddp_model)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.backend.fp16 or args.backend.bf16) and optimizer is not None:
        assert not args.backend.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def has_checkpoint_files(load_dir: str | None) -> bool:
    if not load_dir:
        return False
    path = storage_path(load_dir)
    return storage_is_dir(path) and any(path.iterdir())
