import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from miles.backends.training_utils.data.trie.batch import trie_schedule_keys
from miles.rollout.generate_utils.rollout_topk_logprobs import validate_rollout_topk_logprobs_sample
from miles.rollout.reward_shaping import (
    apply_length_penalty,
    is_correct_reward,
    reward_group_segments,
    rollout_segments,
)
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.dp_schedule import TrainParallelConfig, build_dp_schedule, rows_left_out
from miles.utils.lora.utils import is_multi_lora_enabled
from miles.utils.media_refs import has_media
from miles.utils.object_store import ValueSpec
from miles.utils.output_store.dropped import has_inline_replay
from miles.utils.output_store.plan import FIELDS, SamplingMaskSegments, StorePlanError
from miles.utils.rollout_topk_logprobs import requests_support_logprobs
from miles.utils.seqlen_balancing import get_seqlen_balanced_partitions
from miles.utils.timer import Timer
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

ROLLOUT_DATA_TENSOR_DTYPES = {
    "tokens": "int32",
    "target_tokens": "int32",
    "loss_masks": "int32",
    "rollout_log_probs": "float32",
    "rollout_topk_token_ids": "int32",
    "rollout_topk_lengths": "int32",
    "rollout_topk_log_probs": "float32",
    "rollout_sampling_mask_ids": "int32",
    "rollout_sampling_mask_offsets": "int64",
    "teacher_log_probs": "float32",
    "opd_reverse_kl": "float32",
    "token_loss_weights": "float32",
    "rollout_routed_experts": "int32",
    "rollout_indexer_topk": "int32",
}

ROLLOUT_DATA_VALUE_SPEC: dict[str, ValueSpec] = {
    **{field: ValueSpec(codec="typed_ragged") for field in ROLLOUT_DATA_TENSOR_DTYPES},
    "partition": ValueSpec(codec="ndarray", dtype="int64"),
    "seq_witness_ids": ValueSpec(codec="ndarray", dtype="int64"),
    "response_lengths": ValueSpec(codec="ndarray", dtype="int64"),
    "rewards": ValueSpec(codec="ndarray", dtype="float32"),
    "truncated": ValueSpec(codec="ndarray", dtype="int64"),
    "round_number": ValueSpec(codec="ndarray", dtype="int64"),
    "sample_indices": ValueSpec(codec="ndarray", dtype="int64"),
    "lineage_source_sample_indices": ValueSpec(codec="ndarray", dtype="int64"),
    "lineage_output_indices": ValueSpec(codec="ndarray", dtype="int64"),
    "lineage_output_counts": ValueSpec(codec="ndarray", dtype="int64"),
    "rollout_ids": ValueSpec(codec="ndarray", dtype="int64"),
    "rollout_mask_sums": ValueSpec(codec="ndarray", dtype="int64"),
    "multimodal_train_inputs": ValueSpec(codec="ragged_tensor_dict"),
    "multimodal_inputs": ValueSpec(codec="msgpack_ragged"),
    "prompt": ValueSpec(codec="msgpack_ragged"),
    "metadata": ValueSpec(codec="msgpack_ragged"),
    "weight_versions": ValueSpec(codec="msgpack_ragged"),
    "rollout_store_plan": ValueSpec(codec="msgpack_ragged"),
    "raw_reward": ValueSpec(codec="auto"),
    "total_lengths": ValueSpec(codec="auto"),
    "dynamic_global_batch_size": ValueSpec(codec="auto"),
    "num_microbatches": ValueSpec(codec="auto"),
    "micro_batch_indices": ValueSpec(codec="auto"),
    "num_rollouts": ValueSpec(codec="auto"),
    "num_trained_rollouts": ValueSpec(codec="auto"),
    "num_step_tokens": ValueSpec(codec="auto"),
    "num_score_only_microbatches": ValueSpec(codec="auto"),
    "num_scored_rollouts": ValueSpec(codec="auto"),
    "trained_seq_lens": ValueSpec(codec="auto"),
    "num_local_rows_per_step": ValueSpec(codec="auto"),
}


def convert_samples_to_train_data(
    args,
    samples: list[Sample] | list[list[Sample]],
    metadata: dict[str, Any],
    custom_convert_samples_to_train_data_func,
    custom_reward_post_process_func,
):
    """
    Convert inference generated samples to training data.
    """
    if (f := custom_convert_samples_to_train_data_func) is not None:
        fn_args = compute_custom_function_config(args, args.custom_convert_samples_to_train_data_path)
        return f(fn_args, samples)

    # Finalize masks before shaping: only tokens used by the training loss count.
    loss_masks = []
    for sample in samples:
        if sample.loss_mask is None:
            sample.loss_mask = [1] * sample.response_length
        assert (
            len(sample.loss_mask) == sample.response_length
        ), f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
        if sample.remove_sample:
            sample.loss_mask = [0] * sample.response_length
        loss_masks.append(sample.loss_mask)

    raw_rewards, rewards = _post_process_rewards(
        args,
        samples,
        custom_reward_post_process_func=custom_reward_post_process_func,
        prompt_group_sizes=metadata.get("prompt_group_sizes"),
    )

    assert len(raw_rewards) == len(samples)
    assert len(rewards) == len(samples)

    sample_identity_columns = (
        _get_training_sample_identity_columns(samples) if args.enable_sample_ownership_checker else {}
    )

    train_data = {
        "tokens": [sample.tokens for sample in samples],
        "response_lengths": [sample.response_length for sample in samples],
        # some reward model, e.g. remote rm, may return multiple rewards,
        # we could use key to select the reward.
        "rewards": rewards,
        "raw_reward": raw_rewards,
        "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
        "sample_indices": [sample.index for sample in samples],
        **sample_identity_columns,
        "rollout_ids": [s.rollout_id if s.rollout_id is not None else s.index for s in samples],
    }

    train_data["loss_masks"] = loss_masks

    train_data["rollout_mask_sums"] = _compute_rollout_mask_sums(train_data["rollout_ids"], loss_masks)

    # overwriting the raw reward
    if samples[0].metadata and "raw_reward" in samples[0].metadata:
        train_data["raw_reward"] = [sample.metadata["raw_reward"] for sample in samples]

    # For rollout buffer
    if samples[0].metadata and "round_number" in samples[0].metadata:
        train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

    # Add rollout log probabilities for off-policy correction
    if samples[0].rollout_log_probs is not None:
        train_data["rollout_log_probs"] = [sample.rollout_log_probs for sample in samples]

    has_store_plan = any(sample.rollout_store_plan is not None for sample in samples)
    if has_store_plan:
        _check_store_plans(args, samples)
        train_data["rollout_store_plan"] = [sample.rollout_store_plan.to_dict() for sample in samples]
    elif args.use_output_store and any(has_inline_replay(sample) for sample in samples):
        # The switch only reaches requests built by compute_request_payload or the session server.
        raise StorePlanError(
            "--use-output-store is set, but the samples carry inline replay arrays and no output store plan: "
            "the generate function builds its own SGLang requests"
        )

    if k := args.rollout_top_logprobs_num:
        # Support mode with the output store: the trainer builds the candidates from the stored mask.
        store_support = has_store_plan and requests_support_logprobs(args)
        candidate_fields = () if store_support else ("rollout_topk_token_ids", "rollout_topk_log_probs")
        for sample in samples:
            for field in (*candidate_fields, "rollout_log_probs"):
                if (
                    getattr(sample, field) is None
                ):  # config-access-exempt: sample field name is selected from the explicit rollout probability fields
                    raise ValueError(
                        f"Rollout top-k logprobs collection requires {field}; "
                        f"sample_index={sample.index}. Custom rollout producers must record probabilities during generation."
                    )
        if not store_support:
            if args.ci_test:
                for sample in samples:
                    validate_rollout_topk_logprobs_sample(sample, k)
            train_data["rollout_topk_token_ids"] = [sample.rollout_topk_token_ids for sample in samples]
            train_data["rollout_topk_log_probs"] = [sample.rollout_topk_log_probs for sample in samples]

    has_sampling_mask = any(sample.rollout_sampling_mask is not None for sample in samples)
    if has_sampling_mask:
        sampling_mask_ids = []
        sampling_mask_offsets = []
        for position, sample in enumerate(samples):
            sample.validate()
            if sample.rollout_sampling_mask is None:
                raise ValueError(
                    "sampling-mask data must be present for every training sample; "
                    f"missing at position={position}, sample_index={sample.index}, status={sample.status}"
                )
            ids, offsets = sample.rollout_sampling_mask._as_tensors()

            sampling_mask_ids.append(ids)
            sampling_mask_offsets.append(offsets)

        train_data["rollout_sampling_mask_ids"] = sampling_mask_ids
        train_data["rollout_sampling_mask_offsets"] = sampling_mask_offsets
        compact_score_centering_candidates(args, train_data)

    if samples[0].rollout_routed_experts is not None:
        train_data["rollout_routed_experts"] = [sample.rollout_routed_experts for sample in samples]
    elif args.use_rollout_routing_replay and not has_store_plan:
        raise ValueError(
            "--use-rollout-routing-replay is set but the rollout samples carry no "
            "rollout_routed_experts: the engine response meta_info lacked 'routed_experts'."
        )

    if samples[0].rollout_indexer_topk is not None:
        train_data["rollout_indexer_topk"] = [sample.rollout_indexer_topk for sample in samples]
    elif args.use_rollout_indexer_replay and not has_store_plan:
        raise ValueError(
            "--use-rollout-indexer-replay is set but the rollout samples carry no "
            "rollout_indexer_topk: the engine response meta_info lacked 'indexer_topk'."
        )

    if samples[0].train_metadata is not None:
        train_data["metadata"] = [sample.train_metadata for sample in samples]

    if any(sample.multimodal_train_inputs is not None for sample in samples):
        train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]
    if any(has_media(sample.multimodal_inputs) for sample in samples) and args.multimodal_token_space_processing:
        # The trainer rebuilds the processor tensors from these references.
        train_data["multimodal_inputs"] = [sample.multimodal_inputs for sample in samples]

    if any(sample.weight_versions for sample in samples):
        train_data["weight_versions"] = [[call.to_dict() for call in sample.weight_versions] for sample in samples]

    if samples[0].teacher_log_probs is not None:
        train_data["teacher_log_probs"] = [sample.teacher_log_probs for sample in samples]

    if (prompt_group_sizes := metadata.get("prompt_group_sizes")) is not None:
        train_data["prompt_group_sizes"] = prompt_group_sizes

    if samples[0].opd_reverse_kl is not None:
        train_data["opd_reverse_kl"] = [sample.opd_reverse_kl for sample in samples]

    has_token_loss_weights = [sample.token_loss_weights is not None for sample in samples]
    if any(has_token_loss_weights):
        assert args.loss_type == "sft_loss" and all(
            has_token_loss_weights
        ), "Sample.token_loss_weights is read only by --loss-type sft_loss, and then every sample must carry it"
        train_data["token_loss_weights"] = [sample.token_loss_weights for sample in samples]

    x = metadata.get("dynamic_global_batch_size")
    assert args.use_dynamic_global_batch_size == (x is not None)
    if x is not None:
        train_data["dynamic_global_batch_size"] = x

    return train_data


def _check_store_plans(args, samples: list[Sample]) -> None:
    """Every sample has a plan matching its rows; all plans have the same fields, including the flag-required ones."""
    for position, sample in enumerate(samples):
        if sample.rollout_store_plan is None:
            raise StorePlanError(
                "output store plans must be present for every training sample; "
                f"missing at position={position}, sample_index={sample.index}, status={sample.status}"
            )
        # Nothing else checks a store-path sample's row counts before the trainer.
        sample.validate()
    names = samples[0].rollout_store_plan.fields.keys()
    for sample in samples:
        if sample.rollout_store_plan.fields.keys() != names:
            raise StorePlanError(
                f"output store plans must have the same fields: sample_index={samples[0].index} has {sorted(names)}, "
                f"sample_index={sample.index} has {sorted(sample.rollout_store_plan.fields)}"
            )
    for field in FIELDS:
        # The fields are the same on every plan, so the first plan speaks for all.
        if (
            field.required_by and getattr(args, field.required_by, False) and field.name not in names
        ):  # config-access-exempt: each replay field names the launch flag that requires it
            raise StorePlanError(
                f"--{field.required_by.replace('_', '-')} is set but the samples' output store plans have no {field.name}."
            )
    if requests_support_logprobs(args):
        if SamplingMaskSegments.name not in names:
            raise StorePlanError(
                "Support-mode rollout top-k logprobs are built from the stored sampling mask; "
                "the samples' output store plans have none."
            )


def compact_score_centering_candidates(args, data: dict) -> None:
    """Score centering trains on support-mode candidates compacted onto the sampling mask's ids."""
    if requests_support_logprobs(args) and args.loss_type == "score_centering":
        _compact_candidate_ids(data)


def _compact_one_sample(dense: Any, logps: Any, support: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor | None:
    """Validate one sample against support order and return its row counts, or None."""
    dense, logps = torch.as_tensor(dense), torch.as_tensor(logps)
    if dense.ndim != 2 or dense.shape != logps.shape or dense.size(0) != offsets.numel() - 1:
        return None
    if dense.size(0) == 0:
        return torch.empty(0, dtype=torch.int32)
    valid = dense >= 0
    if dense.size(1) > 1 and bool((valid[:, 1:] & ~valid[:, :-1]).any()):
        return None
    if not torch.is_floating_point(dense):
        if dense.numel() > 0 and int(dense.min()) < -1:
            return None
    elif not bool((dense[~valid] == -1).all()):
        return None
    count = valid.sum(-1, dtype=torch.int32)
    row_lens = offsets.diff()
    non_zero = count > 0
    if bool(non_zero.all()):
        if not bool((count == row_lens).all()):
            return None
        expected_support = support
    else:
        if not bool((count[non_zero] == row_lens[non_zero]).all()):
            return None
        if not bool(torch.isneginf(logps[~non_zero]).all()):
            return None
        expected_support = support[torch.repeat_interleave(non_zero, row_lens)]
    if not torch.equal(dense[valid], expected_support):
        return None
    return count


def _compact_candidate_ids(data: dict) -> None:
    """Share ordered support IDs in training batches; preserve other producer layouts."""
    items = list(
        zip(
            data["rollout_topk_token_ids"],
            data["rollout_topk_log_probs"],
            data["rollout_sampling_mask_ids"],
            data["rollout_sampling_mask_offsets"],
            strict=True,
        )
    )
    # Bound thread count so ThreadPool x OpenMP never oversubscribes the host.
    workers = max(1, min(8, len(items), (os.cpu_count() or 1) // max(1, torch.get_num_threads())))
    if workers <= 1:
        lengths = [_compact_one_sample(*item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            lengths = list(pool.map(lambda item: _compact_one_sample(*item), items))
    if any(count is None for count in lengths):
        return
    data["rollout_topk_lengths"] = lengths
    del data["rollout_topk_token_ids"]


def _get_training_sample_identity_columns(samples: list[Sample]) -> dict[str, list[int]]:
    return {
        "lineage_source_sample_indices": [
            x.source_sample_index if (x := sample.lineage) is not None else sample.index for sample in samples
        ],
        "lineage_output_indices": [x.output_index if (x := sample.lineage) is not None else 0 for sample in samples],
        "lineage_output_counts": [x.output_count if (x := sample.lineage) is not None else 1 for sample in samples],
    }


def _compute_rollout_mask_sums(rollout_ids: list[int], loss_masks: list[list[int]]) -> list[int]:
    """Whole-rollout loss-mask total per sample: every sibling of one rollout carries
    the sum over all of that rollout's samples, so the loss reducer reconstructs one
    token-weighted mean per rollout even when siblings land in different micro-batches."""
    totals: dict[int, int] = {}
    for rid, mask in zip(rollout_ids, loss_masks, strict=True):
        totals[rid] = totals.get(rid, 0) + sum(mask)
    return [totals[rid] for rid in rollout_ids]


def _normalize_rewards_by_rollout(
    args: Any,
    samples: list[Sample],
    raw_rewards: list[float],
    prompt_group_sizes: list[int] | None,
    *,
    unshaped_rewards: list[float] | None = None,
) -> list[float]:
    """Normalize one shared reward per rollout, then broadcast it to siblings."""
    if not samples:
        return []

    normalized_rewards = torch.empty(len(raw_rewards), dtype=torch.float)
    for prompt_segments in reward_group_segments(args, samples, prompt_group_sizes):
        rollout_segment_groups = rollout_segments(samples, prompt_segments)
        shared_rewards: list[float] = []
        for sibling_rows in rollout_segment_groups:
            sibling_rewards = [raw_rewards[segment_index] for segment_index in sibling_rows]
            if any(reward != sibling_rewards[0] for reward in sibling_rewards[1:]):
                raise ValueError(
                    "all samples in a rollout must share one reward; "
                    f"rows {sibling_rows} have rewards {sibling_rewards}"
                )
            shared_rewards.append(sibling_rewards[0])

        rollout_rewards = torch.tensor(shared_rewards, dtype=torch.float)
        normalized_rollout_rewards = rollout_rewards - rollout_rewards.mean()
        # In all-correct groups the only signal is length. Standardizing it would
        # amplify arbitrarily small penalties into full-strength advantages.
        length_only = unshaped_rewards is not None and all(
            is_correct_reward(unshaped_rewards[row]) for row in prompt_segments
        )
        if (
            args.advantage_estimator in ["grpo", "gspo"]
            and args.grpo_std_normalization
            and len(rollout_rewards) > 1
            and not length_only
        ):
            rollout_std = rollout_rewards.std()
            if rollout_std > 0:
                normalized_rollout_rewards = normalized_rollout_rewards / (rollout_std + 1e-6)

        for sibling_rows, normalized_reward in zip(
            rollout_segment_groups, normalized_rollout_rewards.tolist(), strict=True
        ):
            for segment_index in sibling_rows:
                normalized_rewards[segment_index] = normalized_reward

    return normalized_rewards.tolist()


def _post_process_rewards(
    args,
    samples: list[Sample] | list[list[Sample]],
    custom_reward_post_process_func,
    prompt_group_sizes: list[int] | None = None,
):
    if (f := custom_reward_post_process_func) is not None:
        fn_args = compute_custom_function_config(args, args.custom_reward_post_process_path)
        return f(fn_args, samples)

    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    rewards = raw_rewards
    if args.length_penalty_coeff > 0:
        rewards = apply_length_penalty(
            args, samples, raw_rewards, reward_group_segments(args, samples, prompt_group_sizes), log_penalties=True
        )
    if args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"] and args.rewards_normalization:
        normalized_rewards = _normalize_rewards_by_rollout(
            args, samples, rewards, prompt_group_sizes, unshaped_rewards=raw_rewards
        )
        return raw_rewards, normalized_rewards

    return raw_rewards, rewards


def split_train_data_by_dp(
    args: Any, data: dict[str, Any], train_parallel_config: TrainParallelConfig | None
) -> list[dict[str, Any]]:
    """Split the train data across DP ranks.

    When the training backend can consume a rollout-side schedule, the shards
    also carry the precomputed micro-batch layout; otherwise this falls back to
    the legacy split (the training side schedules locally)."""
    refusal = compute_dp_schedule_refusal(args, data, train_parallel_config)
    if refusal is None:
        return split_train_data_by_dp_scheduled_raw(args, data, train_parallel_config=train_parallel_config)
    if args.trie_packing:
        raise ValueError(
            f"--trie-packing requires a precomputed DP schedule with a full batch of text or token-space rollouts: "
            f"{refusal}"
        )
    # The training side counts rows, so it would split a rollout's rows across steps and average by rows.
    rollout_ids = data.get("rollout_ids", [])
    num_rollouts = len(set(rollout_ids))
    if num_rollouts < len(rollout_ids):
        raise ValueError(
            f"a compact batch ({len(rollout_ids)} rows over {num_rollouts} rollouts) trains only through the "
            f"rollout-side DP schedule, which refused it: {refusal}"
        )
    if "dynamic_global_batch_size" in data and data["dynamic_global_batch_size"] % train_parallel_config.dp_size != 0:
        raise ValueError(
            f"--use-dynamic-global-batch-size gave {data['dynamic_global_batch_size']} rollouts, which do not "
            f"divide over dp_size={train_parallel_config.dp_size}; only the rollout-side DP schedule trains such a "
            f"batch, which refused it: {refusal}"
        )
    logger.info(f"Training-side DP schedule: the rollout side cannot schedule this batch: {refusal}")
    return split_train_data_by_dp_raw(
        args,
        data,
        dp_size=train_parallel_config.dp_size,
        rows_multiple_of=train_parallel_config.micro_batch_alignment,
    )


def compute_dp_schedule_refusal(
    args: Any, data: dict[str, Any], train_parallel_config: TrainParallelConfig | None
) -> str | None:
    """Why the rollout side cannot precompute the full DP/mbs schedule, or None when it can."""
    if train_parallel_config is None:
        return "the training backend advertises no train parallel config"
    if not train_parallel_config.supports_precomputed_schedule:
        return "the training backend does not support a precomputed schedule"
    if is_multi_lora_enabled(args):
        return "multi-LoRA batches keep their per-adapter shapes"
    # token-space media refs are sliced per row and their tokens arrive expanded; only raw processor tensors
    # change the lengths the schedule packs
    if "multimodal_train_inputs" in data:
        return "the batch carries multimodal_train_inputs, processor tensors whose lengths the schedule cannot know"
    if "rollout_ids" not in data:
        return "the batch carries no rollout_ids"
    global_batch_size = data.get("dynamic_global_batch_size", args.global_batch_size)
    num_rollouts = len(set(data["rollout_ids"]))
    if num_rollouts < global_batch_size:
        return f"{num_rollouts} distinct rollouts are fewer than the global batch size {global_batch_size}"
    return None


def split_train_data_by_dp_scheduled_raw(
    args: Any, data: dict[str, Any], *, train_parallel_config: TrainParallelConfig
) -> list[dict[str, Any]]:
    """DP split with the micro-batch schedule precomputed on the rollout side."""
    total_lengths = [len(t) for t in data["tokens"]]
    data["total_lengths"] = total_lengths

    global_batch_size = data.get("dynamic_global_batch_size", args.global_batch_size)
    rows_without_gradient = _rows_without_gradient(args, data)
    row_loss_tokens = (
        [_count_sample_loss_tokens(mask) for mask in data["loss_masks"]]
        if args.use_dynamic_batch_size and rows_without_gradient
        else None
    )
    schedule_tokens = trie_schedule_keys(data) if args.trie_packing else data["tokens"]
    schedule = build_dp_schedule(
        args,
        train_parallel_config,
        total_lengths,
        global_batch_size=global_batch_size,
        rollout_indices=data["rollout_ids"],
        tokens=schedule_tokens,
        rows_without_gradient=rows_without_gradient,
        score_rows_without_gradient=args.score_untrained_samples,
        row_loss_tokens=row_loss_tokens,
    )
    partitions = schedule.partitions
    trained_partitions = [
        [
            partitions[rank][i]
            for micro_batch in rank_micro_batches[: sum(schedule.num_microbatches)]
            for i in micro_batch
        ]
        for rank, rank_micro_batches in enumerate(schedule.micro_batch_indices)
    ]

    # score-only rows are never consumed by a training step, so they count as dropped
    _log_dp_schedule_trim(args=args, data=data, partitions=trained_partitions)

    num_scheduled_rows = sum(len(partition) for partition in partitions)
    num_trained_rows = sum(len(partition) for partition in trained_partitions)
    logger.info(
        f"Rollout-side DP schedule: num_samples={len(total_lengths)}, "
        f"rows_with_media={sum(has_media(refs) for refs in data.get('multimodal_inputs', ()))}, "
        f"num_rollouts={schedule.num_rollouts}, num_microbatches={schedule.num_microbatches}, "
        f"rows_without_gradient={len(rows_without_gradient)} "
        f"({sum(total_lengths[row] for row in rows_without_gradient)} tokens), "
        f"num_trained_rows={num_trained_rows}, num_trained_rollouts={schedule.num_trained_rollouts}, "
        f"num_score_only_rows={num_scheduled_rows - num_trained_rows}"
    )

    shards = _package_shards(args, data, partitions)
    for rank, shard in enumerate(shards):
        shard["num_microbatches"] = schedule.num_microbatches
        shard["micro_batch_indices"] = schedule.micro_batch_indices[rank]
        shard["num_rollouts"] = schedule.num_rollouts
        shard["num_trained_rollouts"] = schedule.num_trained_rollouts
        shard["num_score_only_microbatches"] = schedule.num_score_only_microbatches
        shard["num_scored_rollouts"] = schedule.num_scored_rollouts
        if num_trained_rows < len(total_lengths):
            shard["trained_seq_lens"] = [total_lengths[row] for partition in trained_partitions for row in partition]
            if schedule.num_step_tokens is not None:
                shard["num_step_tokens"] = schedule.num_step_tokens
    return shards


def _count_sample_loss_tokens(loss_mask: Any) -> int:
    """Match ``objective.count_loss_tokens`` for one sample: supervised tokens, with a fully masked sample as 1."""
    if isinstance(loss_mask, torch.Tensor):
        return max(int(loss_mask.sum().item()), 1)
    return max(int(sum(loss_mask)), 1)


def _rows_without_gradient(args: Any, data: dict[str, Any]) -> frozenset[int]:
    """Rows whose loss is identically zero, so training on them cannot change the gradient."""
    if not args.sample_without_loss_has_no_gradient:
        return frozenset()
    # the ownership checker needs every output of a source trained, or every one dropped
    if args.enable_sample_ownership_checker and any(count > 1 for count in data["lineage_output_counts"]):
        return frozenset()
    rows = {row for row, loss_mask in enumerate(data["loss_masks"]) if not any(loss_mask)}
    # An "advantages" column replaces the reward as the advantage.
    if args.zero_advantage_has_no_gradient and "advantages" not in data:
        rows |= {row for row, reward in enumerate(data["rewards"]) if reward == 0}
    return frozenset(rows)


def _log_dp_schedule_trim(*, args, data: dict[str, Any], partitions: list[list[int]]) -> None:
    if not args.enable_sample_ownership_checker:
        return

    retained_rows = {index for partition in partitions for index in partition}
    retained_sources = {data["lineage_source_sample_indices"][index] for index in retained_rows}
    dropped_sources = [
        source_index
        for index, source_index in enumerate(data["lineage_source_sample_indices"])
        if index not in retained_rows and source_index not in retained_sources
    ]
    SampleOwnershipRecorder.log_dropped_source_sample_indices(
        args=args, source_sample_indices=dropped_sources, reason="dp_schedule_trim"
    )


def split_train_data_by_dp_raw(
    args, data: dict[str, Any], *, dp_size: int, rows_multiple_of: int | None = None
) -> list[dict[str, Any]]:
    """Split the train data by data parallel size. ``rows_multiple_of`` (default ``dp_size``) is the multiple the
    trained row count keeps, so every rank still fills its micro-batch groups."""
    total_lengths = [len(t) for t in data["tokens"]]
    data["total_lengths"] = total_lengths

    rows = _rows_of_training_side_schedule(args, data, multiple_of=rows_multiple_of or dp_size)
    if args.balance_data:
        partitions = get_seqlen_balanced_partitions([total_lengths[row] for row in rows], dp_size, equal_size=True)
    else:
        partitions = [range(i, len(rows), dp_size) for i in range(dp_size)]
    partitions = [[rows[i] for i in partition] for partition in partitions]

    # Multi-LoRA: sort partitions by adapter slot so each microbatch is
    # contiguous-by-slot (required by the per-adapter token-count math).
    adapter_slots = data.get("adapter_slots")
    if adapter_slots is not None:
        partitions = [sorted(p, key=lambda i: adapter_slots[i]) for p in partitions]

    shards = _package_shards(args, data, partitions)
    if len(rows) < len(total_lengths):
        _log_dp_schedule_trim(args=args, data=data, partitions=partitions)
        num_step_tokens = [sum(_count_sample_loss_tokens(mask) for mask in data["loss_masks"])]
        logger.info(
            f"Training-side DP schedule: num_samples={len(total_lengths)}, num_trained_rows={len(rows)}, "
            f"rows_left_out={len(total_lengths) - len(rows)} "
            f"({sum(total_lengths) - sum(total_lengths[row] for row in rows)} tokens)"
        )
        for shard in shards:
            shard["num_local_rows_per_step"] = len(rows) // dp_size
            shard["num_trained_rollouts"] = [len(rows)]
            shard["num_step_tokens"] = num_step_tokens
            shard["trained_seq_lens"] = [total_lengths[row] for row in rows]
    return shards


def _rows_of_training_side_schedule(args: Any, data: dict[str, Any], *, multiple_of: int) -> list[int]:
    """Rows the trainers schedule themselves: every row, less the rows that cannot change the gradient.

    The trainer cuts its shard into steps of equal row counts, so rows only leave a rollout that is one
    optimizer step, and the shortest of them stay to keep the count a multiple of ``multiple_of``.
    Fixed-shape trainers compile per micro-batch (padded to ``--seq-length``) and already vary the
    micro-batch count per step under ``--use-dynamic-batch-size``."""
    num_rows = len(data["tokens"])
    every_row = list(range(num_rows))
    if (
        # a fixed micro-batch size cannot repack a smaller step
        not args.use_dynamic_batch_size
        # Multi-LoRA batches keep their per-adapter shapes
        or "adapter_slots" in data
        # the left-out rows are only scored through the rollout-side schedule
        or args.score_untrained_samples
        or num_rows != data.get("dynamic_global_batch_size", args.global_batch_size)
    ):
        return every_row
    left_out = rows_left_out(
        every_row,
        _rows_without_gradient(args, data),
        lengths=[len(t) for t in data["tokens"]],
        multiple_of=multiple_of,
    )
    return [row for row in every_row if row not in left_out]


def _package_shards(args, data: dict[str, Any], partitions) -> list[dict[str, Any]]:
    """Package one rollout_data shard per DP rank from precomputed partitions."""
    shards = []

    for i in range(len(partitions)):
        rollout_data = {}
        partition = partitions[i]
        rollout_data["partition"] = partition
        for key in [
            "tokens",
            "multimodal_train_inputs",
            "multimodal_inputs",
            "response_lengths",
            "rewards",
            "truncated",
            "loss_masks",
            "round_number",
            "sample_indices",
            "lineage_source_sample_indices",
            "lineage_output_indices",
            "lineage_output_counts",
            "rollout_ids",
            "rollout_mask_sums",
            "rollout_log_probs",
            "rollout_topk_token_ids",
            "rollout_topk_lengths",
            "rollout_topk_log_probs",
            "rollout_sampling_mask_ids",
            "rollout_sampling_mask_offsets",
            "rollout_routed_experts",
            "rollout_indexer_topk",
            "rollout_store_plan",
            "prompt",
            "teacher_log_probs",
            "opd_reverse_kl",
            "token_loss_weights",
            "seq_witness_ids",
            "weight_versions",
            "adapter_slots",
            "loss_weights",
            "advantages",
            "target_tokens",
        ]:
            if key not in data:
                continue
            val = [data[key][j] for j in partition]
            rollout_data[key] = val
        # keys that need to be splited at train side
        for key in [
            "raw_reward",
            "total_lengths",
            "dynamic_global_batch_size",
            "prompt_group_sizes",
            "loss_fn",
            "loss_fn_config",
        ]:
            if key not in data:
                continue
            rollout_data[key] = data[key]
        if "adapter_slots" in rollout_data:
            rollout_data["n_adapters"] = args.multi_lora_n_adapters
        shards.append(rollout_data)
    return shards


def process_rollout_data_shard(args, rollout_data):
    """Train-side completion of the DP split: drop the ``partition`` key and
    reorder the batch-global ``total_lengths`` into this shard's row order."""
    partition = rollout_data.pop("partition")
    total_lengths = rollout_data["total_lengths"]

    # the perf metrics count the tokens trained on; present only when the split left rows out
    Timer().seq_lens = rollout_data.pop("trained_seq_lens", total_lengths)
    rollout_data["total_lengths"] = [total_lengths[i] for i in partition]

    return rollout_data
