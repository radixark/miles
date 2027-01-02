import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import PretrainedConfig, PreTrainedTokenizerBase

from miles import platforms
from miles.backends.training_utils.checkpoint.pending_save import PendingSave
from miles.backends.training_utils.data.rollout import (
    DataIterator,
    get_batch,
    get_data_iterator,
    get_num_rollouts,
    get_rollout_data,
    prepare_rollout_data,
)
from miles.backends.training_utils.loss.hub.logit_processors import get_rollout_topk_mismatch
from miles.backends.training_utils.loss.hub.response_layout import response_layout_type
from miles.backends.training_utils.loss.objective import (
    compute_advantages_and_returns,
    count_loss_tokens,
    loss_function,
)
from miles.backends.training_utils.metrics import train_dump
from miles.backends.training_utils.metrics.checks import check_grad_norm
from miles.backends.training_utils.metrics.log_utils import (
    aggregate_forward_results,
    aggregate_train_losses,
    log_perf_data,
    log_rollout_data,
    log_train_step,
    train_rollout_logprob_abs_diffs,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.backends.training_utils.replay import routing_replay
from miles.backends.training_utils.torch_native.offload import move_train_state
from miles.backends.training_utils.torch_native.step_runner import StepRunner
from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.rollout.train_data_conversion import process_rollout_data_shard
from miles.ray.train_actor import TrainRayActor, WeightUpdateOutput
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.file_utils import atomic_write_text, fsync_path, mkdir_durable
from miles.utils.lora.utils import build_lora_config, lora_rollout_enabled
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.object_store import StoreObjectRef
from miles.utils.profile_utils import TrainProfiler
from miles.utils.timer import Timer, inverse_timer, timer

logger = logging.getLogger(__name__)

FORWARD_ONLY_KEYS = [
    "tokens",
    "loss_masks",
    "multimodal_train_inputs",
    "total_lengths",
    "response_lengths",
    "max_seq_lens",
]
ROLLOUT_TOPK_KEYS = ["rollout_topk_token_ids", "rollout_topk_lengths", "rollout_topk_log_probs"]
TRAIN_KEYS = FORWARD_ONLY_KEYS + [
    "log_probs",
    "advantages",
    "returns",
    "ref_log_probs",
    "rollout_log_probs",
    "opd_reverse_kl",
    *ROLLOUT_TOPK_KEYS,
    "token_loss_weights",
]
SAMPLING_MASK_KEYS = ["rollout_sampling_mask_ids", "rollout_sampling_mask_offsets"]


class TorchNativeTrainRayActor(TrainRayActor):
    backend_name: ClassVar[str]
    model_parts: Sequence[torch.nn.Module]
    optimizers: Sequence[torch.optim.Optimizer]
    weight_updater: WeightUpdater
    prof: TrainProfiler
    hf_config: PretrainedConfig
    tokenizer: PreTrainedTokenizerBase
    ref_runner: StepRunner | None = None
    align_token_side_channel: Callable[[torch.Tensor, int], torch.Tensor] | None = None
    # every rank holds its own slice of the rollout; a backend whose CP peers share one sets this on one of them
    dumps_train_data: bool = True
    # the most samples one microbatch may pack; a backend whose step holds a fixed number of sequences sets it
    max_samples_per_microbatch: int | None = None
    _pending_save: PendingSave | None = None
    _pending_verify_version: tuple[Sequence, int] | None = None
    _pending_update: tuple[int, object | None] | None = None
    _pending_update_error: BaseException | None = None

    def _step_runner(self) -> StepRunner:
        raise NotImplementedError

    def _ref_context(self) -> AbstractContextManager:
        return nullcontext()

    def _before_train(self) -> None:
        pass

    def _after_rollout(self, rollout_id: int, rollout_data: dict) -> None:
        pass

    @property
    def train_parallel_config(self) -> TrainParallelConfig:
        state = get_parallel_state()
        # Uninitialized actors and minimal debug test namespaces may omit args or schedule flags.
        args = getattr(self, "args", None)  # config-access-exempt: tests may query before init()
        trie_packing = getattr(args, "trie_packing", False)  # config-access-exempt: minimal test namespaces omit it
        use_dynamic_batch_size = getattr(
            args, "use_dynamic_batch_size", False
        )  # config-access-exempt: minimal test namespaces omit it
        balance_by_flops = getattr(
            args, "balance_by_flops", False
        )  # config-access-exempt: minimal test namespaces omit it
        log_correct_samples = getattr(
            args, "log_correct_samples", False
        )  # config-access-exempt: minimal test namespaces omit it
        # Under --use-dynamic-batch-size, rollout packing uses first-fit decreasing, which respects max_tokens_per_gpu
        # so a fixed-shape trainer can pad each bin to --seq-length. --balance-by-flops ignores the token cap,
        # static --micro-batch-size requires exact divisibility by dp_size * micro_batch_size, and
        # --log-correct-samples indexes uneven local shards with the unpartitioned global raw_reward, so fixed-shape
        # platforms keep training-side packing outside plain dynamic batching.
        allows_precomputed = platforms.current_platform.dynamic_shapes or (
            use_dynamic_batch_size and not balance_by_flops and not trie_packing and not log_correct_samples
        )
        return state.train_parallel_config(
            supports_precomputed_schedule=(
                allows_precomputed and state.pp.size == 1 and self.max_samples_per_microbatch is None
            ),
            share_prefix_min_tokens=1 if trie_packing else 0,
        )

    def _build_weight_updater(self, model, iterator_factory: Callable) -> WeightUpdater:
        model_name = self.args.model_name
        if model_name is None:
            model_name = type(self.hf_config).__name__.lower()
        is_lora = lora_rollout_enabled(self.args)
        return WeightUpdater(
            self.args,
            model,
            weights_getter=lambda: None,
            model_name=model_name,
            quantization_config=getattr(
                self.hf_config, "quantization_config", None
            ),  # config-access-exempt: unquantized HF checkpoints omit quantization_config
            iterator_factory=iterator_factory,
            parallel_state=get_parallel_state(),
            is_lora=is_lora,
            lora_sync_config=(
                build_lora_config(self.args, target_modules=self.args.lora_adapter_targets) if is_lora else None
            ),
        )

    def save_model(self, rollout_id: int, force_sync: bool = False, save_subdir: str | None = None) -> None:
        if self.args.debug_rollout_only or self.args.backend.save is None:
            return
        # one save in flight at a time
        self.finalize_save(wait=True)
        save_root = self._save_root(save_subdir)
        if dist.get_rank() == 0:
            _write_published_weight_version(
                save_root, rollout_id=rollout_id, weight_version=self._published_weight_version
            )
        self._pending_save = self._save_checkpoint(rollout_id, save_root=save_root)
        if force_sync:
            self.finalize_save(wait=True)

    def _restore_published_weight_version(self, start_rollout_id: int) -> None:
        """Continue the version counter of the checkpoint the resumed rollout state was saved with."""
        self._published_weight_version = 0
        if self.args.backend.load is None or start_rollout_id == 0:
            return
        path = _published_weight_version_path(self.args.backend.load, rollout_id=start_rollout_id - 1)
        if not path.exists():
            # only checkpoints saved before the version was persisted lack the whole directory
            assert not path.parent.exists(), (
                f"{path} is missing although {path.parent} exists: the checkpoint was saved with a published "
                "weight version, and resuming without it would tag new weights below the restored samples"
            )
            logger.warning(f"{path.parent} not found: the published weight version restarts at 0")
            return
        self._published_weight_version = int(path.read_text())
        logger.info(f"Restored the published weight version {self._published_weight_version} from {path}")

    def _save_checkpoint(self, rollout_id: int, *, save_root: str) -> PendingSave | None:
        """Save, or with --async-save start saving; returns the save still being written, if any."""
        raise NotImplementedError

    def finalize_save(self, wait: bool = False) -> bool:
        pending = self._pending_save
        if pending is None:
            return True
        # every rank must answer alike: publishing runs collectives
        if not wait and not _true_on_every_rank(all(future.done() for future in pending.futures)):
            return False
        self._pending_save = None
        error = next((e for future in pending.futures if (e := future.exception()) is not None), None)
        if not _true_on_every_rank(error is None):
            raise RuntimeError(
                "an async checkpoint write failed on at least one rank; the step was not published"
            ) from error
        pending.publish()
        return True

    def wait_pending_weight_update(self) -> None:
        if self.weight_updater is None:
            return
        if self._pending_update_error is not None:
            error, self._pending_update_error = self._pending_update_error, None
            raise error
        pending_verify, self._pending_verify_version = self._pending_verify_version, None
        pending_update, self._pending_update = self._pending_update, None
        self.weight_updater.wait_pending_sync()
        if pending_verify is not None and self.args.ci_test:
            rollout_engines, weight_version = pending_verify
            self.weight_updater.verify_engine_version(rollout_engines, weight_version=weight_version)
        if pending_update is not None:
            pending_version, pending_receipt = pending_update
            self._published_weight_version = pending_version
            self.weight_updater.protocol.record_candidate_receipt(pending_receipt)

    @timer
    def sleep(self) -> None:
        try:
            self.wait_pending_weight_update()
        except BaseException as error:
            self._pending_update_error = error
            raise
        if self.args.offload_train:
            self._move_train_state(to_host=True)

    @timer
    def wake_up(self) -> None:
        if self.args.offload_train:
            self._move_train_state(to_host=False)

    def _move_train_state(self, *, to_host: bool) -> None:
        where = "host" if to_host else "device"
        print_memory(f"before moving the model to {where}")
        move_train_state(self.model_parts, self.optimizers, to_host=to_host)
        clear_memory()
        dist.barrier(group=get_gloo_group())
        print_memory(f"after moving the model to {where}")

    def train(
        self,
        rollout_id: int,
        rollout_data_ref: StoreObjectRef | list[StoreObjectRef],
        witness_info: WitnessInfo | None = None,
        attempt: int = 0,
        external_data: TrainStepOutput | None = None,
    ) -> TrainStepOutput:
        assert witness_info is None and attempt == 0
        assert (
            external_data is None
        ), f"the {self.backend_name} backend trains no critic, so it is never handed critic values"
        self._before_train()
        self._heartbeat.bump()
        if self.args.offload_train:
            self.wake_up()

        with inverse_timer("train_wait"), timer("train"):
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store=self.output_store,
                witness_info=None,
                train_parallel_config=self.train_parallel_config,
                sample_device=response_layout_type(self.args).sample_device,
                token_space_processor=self.token_space_processor,
            )
            with store_get_result:
                if self.args.debug_rollout_only:
                    return TrainStepOutput(outcome=TrainStepOutcome.NORMAL)
                try:
                    self._train_core(rollout_id=rollout_id, rollout_data=rollout_data)
                finally:
                    # Before the shard is released, on failure too: the replay fills still read it.
                    routing_replay.reset()

        log_perf_data(
            rollout_id=rollout_id,
            args=self.args,
            compute_total_fwd_flops=self._fwd_tflops,
            compute_total_train_flops=self._train_tflops,
            extra_metrics=self.weight_updater.pop_metrics() if self.weight_updater is not None else {},
        )
        self._heartbeat.bump()
        return TrainStepOutput(outcome=TrainStepOutcome.NORMAL)

    def _compile_warmup_passes(self, shard: dict[str, Any]) -> None:
        """Run the per-rollout passes on a synthetic shard (as the rollout side packages one), leaving the weights
        alone, so their programs are compiled before rollout 0 arrives (--compile-warmup)."""
        rollout_data = prepare_rollout_data(
            self.args,
            process_rollout_data_shard(self.args, shard),
            sample_device=response_layout_type(self.args).sample_device,
        )
        # rollout 0's perf metrics read every timer: keep the passes' timers out
        timers = dict(Timer().timers)
        try:
            runner = self._step_runner()
            data_iterator, num_microbatches = self._score_rollout(runner, rollout_data)
            with routing_replay.stage(routing_replay.REPLAY_BACKWARD):
                # without the optimizer step the weights stay as rollout 0 was generated with
                self._forward_backward_steps(
                    runner, data_iterator, num_microbatches, finish_step=lambda step_id, losses_reduced: None
                )
            routing_replay.reset()
        finally:
            Timer().timers = timers

    def _train_core(self, rollout_id: int, rollout_data: dict) -> None:
        runner = self._step_runner()
        data_iterator, num_microbatches = self._score_rollout(runner, rollout_data)
        log_rollout_data(rollout_id, self.args, rollout_data)

        with routing_replay.stage(routing_replay.REPLAY_BACKWARD), timer("actor_train"):
            self._optimizer_steps(runner, data_iterator, num_microbatches, rollout_id)

        self.prof.step(rollout_id=rollout_id)
        if self.dumps_train_data:
            train_dump.save_debug_train_data(self.args, rollout_id=rollout_id, rollout_data=rollout_data)
        self._after_rollout(rollout_id, rollout_data)

    def _score_rollout(self, runner: StepRunner, rollout_data: dict) -> tuple[DataIterator, list[int]]:
        """The passes before the optimizer steps: ref and actor log-probs, then advantages."""
        data_iterators, num_microbatches = get_data_iterator(
            self.args, self.model_parts, rollout_data, max_samples_per_microbatch=self.max_samples_per_microbatch
        )
        assert num_microbatches, f"empty microbatch schedule for micro_batch_size={self.args.micro_batch_size}"
        skip_actor_forward_only = self.args.skip_actor_forward_only
        if skip_actor_forward_only:
            option = "--skip-actor-forward-only"
            assert len(num_microbatches) == 1, f"{option} requires 1 optimizer step, got {len(num_microbatches)}"
            assert rollout_data.get("log_probs") is None, f"{option} requires rollout data without actor log probs"
        routing_replay.attach(
            self.args,
            data_iterators,
            num_microbatches,
            rollout_data,
            output_store=self.output_store,
            align=self.align_token_side_channel,
        )
        data_iterator = data_iterators[0]
        num_score_only = rollout_data.get("num_score_only_microbatches", 0)
        scored_microbatches = num_microbatches + ([num_score_only] if num_score_only else [])

        if self.ref_runner is not None:
            with routing_replay.stage(routing_replay.FALLTHROUGH), self._ref_context():
                rollout_data.update(self._log_probs(self.ref_runner, data_iterator, scored_microbatches, "ref_"))
        if not skip_actor_forward_only:
            with routing_replay.stage(routing_replay.log_prob_stage(self.args)):
                rollout_data.update(self._log_probs(runner, data_iterator, scored_microbatches))
                if self.args.score_untrained_samples and "rollout_log_probs" in rollout_data:
                    rollout_data["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diffs(rollout_data)
            routing_replay.rewind()

        # PaddedRows keeps the per-sample tensors on the host, so their whitening reduces over the gloo group
        on_host = response_layout_type(self.args).sample_device is not None
        whiten_group = get_parallel_state().effective_dp.gloo_group if on_host else None
        compute_advantages_and_returns(self.args, rollout_data, whiten_group=whiten_group)
        return data_iterator, num_microbatches

    @torch.no_grad()
    def _log_probs(
        self, runner: StepRunner, data_iterator: DataIterator, num_microbatches: list[int], store_prefix: str = ""
    ) -> dict[str, list[torch.Tensor]]:
        args = self.args
        forward_store: list[dict] = []
        data_iterator.reset()
        use_rollout_sampling_mask = store_prefix == "" and args.use_sampling_support_replay
        keys = FORWARD_ONLY_KEYS + SAMPLING_MASK_KEYS if use_rollout_sampling_mask else FORWARD_ONLY_KEYS
        # Scored here, with the weights that generated the rollout: after the first optimizer step they differ.
        check_rollout_topk = (
            store_prefix == "" and args.ci_test and args.true_on_policy_mode and args.rollout_top_logprobs_num > 0
        )
        if check_rollout_topk:
            keys = keys + ROLLOUT_TOPK_KEYS

        layout_type = response_layout_type(args)

        def compute(logits: torch.Tensor, batch: dict) -> dict:
            result = layout_type.build(args, batch, logits).forward_log_probs(
                logits, with_entropy=(store_prefix == ""), use_sampling_mask=use_rollout_sampling_mask
            )
            entry = {f"{store_prefix}log_probs": result["log_probs"]}
            if "entropy" in result:
                entry["entropy"] = result["entropy"]
            if check_rollout_topk:
                entry.update(get_rollout_topk_mismatch(logits, args=args, batch=batch))
            return entry

        with timer(f"{store_prefix}log_probs"):
            for microbatches in num_microbatches:
                progress = tqdm(range(microbatches), desc=f"{store_prefix}log_probs", disable=dist.get_rank() != 0)
                batches = self._fetch_batches(self.prof.iterate_train_log_probs(progress), data_iterator, keys)
                forward_store.extend(runner.forward_only_step(batches, compute))
            # PaddedRows only started each microbatch's device-to-host copies; it waits for all of them once
            forward_store = layout_type.finish_forward_pass(forward_store)

        return aggregate_forward_results(forward_store, data_iterator, args, store_prefix)

    def _optimizer_steps(
        self, runner: StepRunner, data_iterator: DataIterator, num_microbatches: list[int], rollout_id: int
    ) -> None:
        args = self.args
        state = get_parallel_state()

        trained_rollouts = (
            None if args.backend.calculate_per_token_loss else data_iterator.rollout_data.get("num_trained_rollouts")
        )

        def apply_step(step_id: int, losses_reduced: list[dict]) -> None:
            metrics = runner.apply_step()
            if args.ci_test:
                check_grad_norm(
                    args=args,
                    grad_norm=metrics.grad_norm,
                    rollout_id=rollout_id,
                    step_id=step_id,
                    role="actor",
                    rank=state.intra_dp_cp.rank,
                )
            log_train_step(
                args=args,
                loss_dict=aggregate_train_losses(
                    losses_reduced, None if trained_rollouts is None else trained_rollouts[step_id]
                ),
                grad_norm=metrics.grad_norm,
                rollout_id=rollout_id,
                step_id=step_id,
                num_steps_per_rollout=len(num_microbatches),
                role="actor",
                extra_metrics=metrics.extra_metrics,
                should_log=state.is_metrics_rank,
            )

        self._forward_backward_steps(runner, data_iterator, num_microbatches, finish_step=apply_step)

    def _forward_backward_steps(
        self,
        runner: StepRunner,
        data_iterator: DataIterator,
        num_microbatches: list[int],
        *,
        finish_step: Callable[[int, list[dict]], None],
    ) -> None:
        args = self.args
        num_rollouts = get_num_rollouts(args, data_iterator.rollout_data, len(num_microbatches))
        num_step_tokens = _count_step_loss_tokens(data_iterator, num_microbatches)
        data_iterator.reset()
        keys = TRAIN_KEYS + SAMPLING_MASK_KEYS if args.use_sampling_support_replay else TRAIN_KEYS

        if "num_rollouts" in data_iterator.rollout_data:
            keys = [*keys, "rollout_mask_sums"]

        for step_id, (microbatches, step_rollouts) in enumerate(zip(num_microbatches, num_rollouts, strict=True)):
            runner.zero_grad()
            progress = tqdm(range(microbatches), desc="actor_train", disable=dist.get_rank() != 0)
            batches = self._fetch_batches(self.prof.iterate_train_actor(progress), data_iterator, keys)
            losses_reduced = runner.forward_backward_step(
                batches, partial(_step_loss, args, microbatches, step_rollouts, num_step_tokens[step_id])
            )
            finish_step(step_id, losses_reduced)
        # free the last step's gradients before the log-prob passes and the weight sync hold device memory
        runner.zero_grad()

    def _fetch_batches(self, progress, data_iterator: DataIterator, keys: list[str]) -> Iterator[dict]:
        for _ in progress:
            yield get_batch(
                data_iterator,
                keys,
                self.args.data_pad_size_multiplier,
                self.args.qkv_format,
                get_position_ids=True,
                response_only_logits=self.args.response_only_logits,
                trie_packing=self.args.trie_packing,
            )

    @timer
    def update_weights(
        self,
        info: UpdatableEngines,
        debug_weight_update_id: str,
        rollout_id: int | None,
        export_dir: str | None = None,
    ) -> WeightUpdateOutput:
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return WeightUpdateOutput(weight_version=None, failed_cell_ids=())
        self.wait_pending_weight_update()
        self.weight_updater.reconnect_if_needed(info)
        self.weight_updater.protocol.prepare_attempt(
            published_receipt=info.published_protocol_receipt,
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
        )
        print_memory("before update_weights")
        version = self._published_weight_version
        published_receipt = None
        updated = self.weight_updater.update_weights(
            weight_version=version + 1, export_dir=export_dir, kv_offloaded_cell_ids=info.kv_offloaded_cell_ids
        )
        has_pending_sync = self.weight_updater.has_pending_sync
        if has_pending_sync:
            protocol = self.weight_updater.protocol
            assert protocol.supports_background_sync, (
                f"{type(protocol).__name__} returned has_pending_sync=True without declaring "
                "supports_background_sync=True."
            )
        if updated:
            version += 1
            published_receipt = self.weight_updater.protocol.make_receipt(
                attempt_id=debug_weight_update_id,
                weight_version=version,
                snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
            )
            if has_pending_sync:
                # Commit the version and candidate receipt only once wait_pending_weight_update() succeeds.
                self._pending_update = (version, published_receipt)
        print_memory("after update_weights")

        if self.args.ci_test and version > 0:
            if has_pending_sync:
                self._pending_verify_version = (info.rollout_engines, version)
            else:
                self.weight_updater.verify_engine_version(info.rollout_engines, weight_version=version)
        if updated and not has_pending_sync:
            self._published_weight_version = version
            self.weight_updater.protocol.record_candidate_receipt(published_receipt)
        # only a colocated engine, which onloads its KV cache next, needs the memory the sync left cached
        if self.args.colocate:
            clear_memory()
        return WeightUpdateOutput(
            weight_version=version,
            failed_cell_ids=(),
            published_receipt=published_receipt,
            pending_weight_update=has_pending_sync,
        )


def _published_weight_version_path(directory: str, *, rollout_id: int) -> Path:
    return Path(directory) / "published_weight_version" / str(rollout_id)


def _write_published_weight_version(directory: str, *, rollout_id: int, weight_version: int) -> None:
    # durable here: another node's commit cannot fsync what this node wrote
    path = _published_weight_version_path(directory, rollout_id=rollout_id)
    mkdir_durable(path.parent)
    atomic_write_text(path, str(weight_version))
    fsync_path(path.parent)


def _count_step_loss_tokens(data_iterator: DataIterator, num_microbatches: list[int]) -> torch.Tensor:
    """Each step's loss-token count summed over DP, needed before backward to normalize the per-token loss."""
    if "num_step_tokens" in data_iterator.rollout_data:
        precomputed = data_iterator.rollout_data["num_step_tokens"]
        if len(precomputed) != len(num_microbatches):
            raise ValueError(
                f"num_step_tokens length ({len(precomputed)}) != num_microbatches length ({len(num_microbatches)})"
            )
        return torch.tensor(precomputed, dtype=torch.int64, device=platforms.current_platform.current_device())
    data_iterator.reset()
    local_counts = []
    for microbatches in num_microbatches:
        step_loss_masks = []
        for _ in range(microbatches):
            step_loss_masks.extend(data_iterator.get_next(["loss_masks"])["loss_masks"])
        local_counts.append(count_loss_tokens(step_loss_masks))
    # PaddedRows keeps loss masks on the host, and the DP group reduces device tensors
    counts = torch.stack(local_counts).to(platforms.current_platform.current_device())
    dist.all_reduce(counts, group=get_parallel_state().intra_dp.group)
    return counts


def _step_loss(
    args, num_microbatches: int, num_rollouts: int, num_step_tokens: torch.Tensor, logits: torch.Tensor, batch: dict
) -> tuple[torch.Tensor, dict]:
    loss, _normalizer, log_dict = loss_function(
        args=args,
        batch=batch,
        num_microbatches=num_microbatches,
        logits=logits,
        num_rollouts=num_rollouts,
        apply_megatron_loss_scaling=False,
        num_step_tokens=num_step_tokens,
    )
    return loss, log_dict


def _true_on_every_rank(flag: bool) -> bool:
    value = torch.tensor([int(flag)], dtype=torch.int32)
    dist.all_reduce(value, op=dist.ReduceOp.MIN, group=get_gloo_group())
    return bool(value.item())
