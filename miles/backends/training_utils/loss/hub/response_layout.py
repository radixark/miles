"""Where a microbatch's response tokens sit, so that each loss is written once for every platform.

A loss reads its per-token inputs as one row tensor (`rows`), scores the logits (`score`), and reduces with
the layout's `sum_of_sample_mean`; only the layout knows which rows exist. The layout is chosen once per run
(`response_layout_type`):

- `PackedSlices`, on a platform with dynamic shapes: the rows are the responses, each sliced out of the packed
  logits and concatenated, `[sum(R)]` on this CP rank.
- `PaddedRows`, on a platform without dynamic shapes with the torchtitan trainer, or with FSDP where the platform
  opts in (`Platform.fsdp_padded_rows`). Such a platform compiles every eager op per input shape, and
  RL responses rarely repeat a length, so slicing compiles thousands of programs per step. The rows are the `[T]`
  rows of the padded microbatch, which the trainer rounds to a few lengths:
  prompt and padding rows are masked out, and a per-row divisor reproduces the per-sample mean and its
  gradient. Per-sample tensors stay on the host and reach the device in one copy each; a forward-only pass
  copies its results back without waiting and reads them once, after its last microbatch.

Features that need per-sample tensors (`per_sample`) keep dynamic shapes, so `validate_response_layout_args`
refuses them at startup with `PaddedRows` instead of letting a run take thousands of compiles.
"""

import functools
import logging
from argparse import Namespace
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol

import torch
import torch.distributed as dist

try:
    from torch.distributed._functional_collectives import all_gather_single_autograd
except ImportError:  # torch 2.11 has it under its older name, which later versions deprecate
    from torch.distributed._functional_collectives import all_gather_tensor_autograd as all_gather_single_autograd

from miles import platforms
from miles.backends.training_utils.data.context_parallel import (
    allgather_cp_redistribute,
    get_local_response_loss_masks,
    get_sum_of_sample_mean,
    slice_log_prob_with_cp,
)
from miles.backends.training_utils.data.sampling_mask import get_rollout_sampling_masks
from miles.backends.training_utils.loss.hub.logit_processors import _iter_response_chunks, get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.math_utils import (
    _safe_exp_neg_ppo_kl,
    calculate_log_probs_and_entropy,
    compute_ess_ratio_contribution,
)
from miles.backends.training_utils.loss.hub.row_log_prob import RowLogProb
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.lora.utils import is_multi_lora_enabled
from miles.utils.types import RolloutBatch

logger = logging.getLogger(__name__)

# chunks a padded microbatch is scored in, whatever its length
ROW_CHUNKS = 8
_PADDED_ROWS_LOSS_TYPES = ("policy_loss", "score_centering")
_PADDED_ROWS_ADVANTAGE_ESTIMATORS = ("grpo", "reinforce_plus_plus", "reinforce_plus_plus_baseline")
# what PaddedRows assumes about the run: without PP every padded row is a whole packed sample (under CP, PaddedRows
# all-gathers the per-row results of the CP ranks' shares)
_PADDED_ROWS_REQUIREMENTS: dict[str, Callable[[Namespace], bool]] = {
    "--qkv-format thd": lambda args: args.qkv_format == "thd",
    # FSDP has no pipeline parallelism, so no such option
    "--pipeline-model-parallel-size 1": lambda args: args.train_backend == "fsdp"
    or args.pipeline_model_parallel_size == 1,
    f"--advantage-estimator in {_PADDED_ROWS_ADVANTAGE_ESTIMATORS}": lambda args: args.advantage_estimator
    in _PADDED_ROWS_ADVANTAGE_ESTIMATORS,
}
# features whose code reads per-sample tensors, or that PaddedRows does not score
_UNSUPPORTED_FEATURES: dict[str, Callable[[Namespace], bool]] = {
    "--log-probs-backend fused": lambda args: args.log_probs_backend == "fused",
    "--allgather-cp": lambda args: args.allgather_cp,
    "--use-sampling-support-replay": lambda args: args.use_sampling_support_replay,
    "--use-opsm": lambda args: args.use_opsm,
    "--use-tis with --custom-tis-function-path": lambda args: args.use_tis
    and args.custom_tis_function_path is not None,
    "--get-mismatch-metrics": lambda args: args.get_mismatch_metrics,
    "--custom-pg-loss-reducer-function-path": lambda args: args.custom_pg_loss_reducer_function_path is not None,
    "--dump-details": lambda args: args.dump_details is not None,
    "multi-LoRA": is_multi_lora_enabled,
    # on padded rows, true on-policy scoring is implemented only for the torchtitan trainer
    "--true-on-policy-mode with --train-backend fsdp": lambda args: args.train_backend == "fsdp"
    and args.true_on_policy_mode,
}

# fn(chunk logits [n, V], targets [n], per-row side input [n, ...] or None) -> named per-row results
RowFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], dict[str, torch.Tensor]]
# side(sample index, positions of its rows in the response [n]) -> host values for those rows [n, ...]
SideFn = Callable[[int, torch.Tensor], torch.Tensor]


class ResponseLayout(Protocol):
    """The rows a loss works on; `PackedSlices` and `PaddedRows` are the implementations."""

    # where get_rollout_data puts per-sample tensors; None is the accelerator
    sample_device: ClassVar[torch.device | None]
    # scores a CP rank's share of the logit rows (the microbatch's "logit_row_group") and gathers only the results
    scores_logit_row_shards: ClassVar[bool]
    device: torch.device
    chunk_size: int  # rows a log-prob call scores at a time; -1 is a whole response

    @classmethod
    def build(
        cls,
        args: Namespace,
        batch: RolloutBatch,
        logits: torch.Tensor,
        sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> "ResponseLayout":
        """The layout of one microbatch."""

    @staticmethod
    def finish_forward_pass(results: list[dict]) -> list[dict]:
        """A forward-only pass's results as per-sample values, after its last microbatch."""

    def rows(self, per_sample: Sequence[torch.Tensor], *, fill: float = 0) -> torch.Tensor:
        """Per-sample values on this rank's response rows -> one row tensor on the device."""

    def rows_at_positions(self, side: SideFn, *, fill: float = 0) -> torch.Tensor:
        """Per-sample values built from each row's position in its full response -> one row tensor."""

    def per_sample(self, rows: torch.Tensor) -> list[torch.Tensor]:
        """A row tensor back to per-sample values; only the refused features read these."""

    def loss_masks(self) -> torch.Tensor:
        """This rank's loss masks on the rows; prompt and padding rows are 0."""

    def score(
        self, logits: torch.Tensor, *, with_entropy: bool, entropy_requires_grad: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Log-probs (and entropy) of the response tokens, on the rows."""

    def map_logit_rows(
        self, logits: torch.Tensor, fn: RowFn, side: SideFn | None = None, *, side_fill: float = 0
    ) -> dict[str, torch.Tensor]:
        """`fn(logits, targets, side rows)` over the response rows; results on the rows.

        `PackedSlices` calls it once per response, `PaddedRows` once on all rows (`chunk_size` bounds the
        work `fn` does at a time). `side_fill` fills the side input of rows outside any response.
        """

    def sum_of_sample_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Reduce a row tensor like `get_sum_of_sample_mean` reduces the concatenated responses."""

    def reducer(self, loss_masks: Sequence[torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
        """`sum_of_sample_mean` with other per-sample loss masks and the same denominators."""

    def ess_ratio(self, ppo_kl: torch.Tensor) -> torch.Tensor:
        """`compute_ess_ratio_contribution` of a row tensor of per-token log-ratios."""

    def forward_log_probs(self, logits: torch.Tensor, *, with_entropy: bool, use_sampling_mask: bool) -> dict:
        """A forward-only pass's per-sample results, or handles `finish_forward_pass` reads.

        `use_sampling_mask` scores over the rollout's sampling support; the reference pass does not.
        """


def fsdp_fixed_shapes(args: Namespace) -> bool:
    """Whether this run is FSDP on a platform that opted in to its fixed-shape path (`Platform.fsdp_padded_rows`).
    `dynamic_shapes = False` alone does not select the path."""
    platform = platforms.current_platform
    return not platform.dynamic_shapes and platform.fsdp_padded_rows and args.train_backend == "fsdp"


def padded_rows_enabled(args: Namespace) -> bool:
    """Whether losses run on `PaddedRows`: torchtitan pads every microbatch on a platform without dynamic shapes, and
    FSDP does where the platform opts in (`fsdp_fixed_shapes`)."""
    return (
        not platforms.current_platform.dynamic_shapes
        and (args.train_backend == "torchtitan" or fsdp_fixed_shapes(args))
        and args.loss_type in _PADDED_ROWS_LOSS_TYPES
    )


def _fsdp_pads_to_one_length(args: Namespace) -> bool:
    """Whether every FSDP microbatch within --max-tokens-per-gpu pads to one length, --data-pad-size-multiplier."""
    return bool(
        args.use_dynamic_batch_size
        and args.max_tokens_per_gpu is not None
        and args.data_pad_size_multiplier >= args.max_tokens_per_gpu
    )


# RowLogProb compiles one program per padded length, and torch._dynamo fails a step past its recompile limit
_FSDP_ONE_LENGTH = "--use-dynamic-batch-size with --data-pad-size-multiplier >= --max-tokens-per-gpu"


def _scores_with_row_log_prob(args: Namespace) -> bool:
    """Whether `PaddedRows` scores with `RowLogProb`. True on-policy mode scores with its own op; RowLogProb has no
    entropy gradient and needs the whole vocabulary on this rank."""
    return not args.true_on_policy_mode and args.entropy_coef == 0 and get_parallel_state().tp.size == 1


def checks_one_padded_length(args: Namespace) -> bool:
    """Whether `check_one_padded_length` runs on this run's microbatches: FSDP on `PaddedRows` (a platform that
    opts in) scoring with `RowLogProb` (--entropy-coef 0). It reads the platform first, so a run on a platform that
    has not opted in reads no argument here."""
    return fsdp_fixed_shapes(args) and padded_rows_enabled(args) and _scores_with_row_log_prob(args)


def _one_padded_length_remedy(args: Namespace) -> str:
    return (
        f"FSDP's compiled log-prob op runs one padded length, --data-pad-size-multiplier "
        f"{args.data_pad_size_multiplier}, and a sample longer than --max-tokens-per-gpu {args.max_tokens_per_gpu} "
        "would compile another; raise both to at least the longest prompt plus --rollout-max-response-len, or drop "
        "longer prompts with --rollout-max-prompt-len"
    )


def check_one_padded_length(args: Namespace, num_rows: int) -> None:
    """Refuse an FSDP microbatch whose padded length is not --data-pad-size-multiplier, before RowLogProb compiles it.
    `refuse_one_padded_length_on_every_rank` refuses it first, on every DP rank; this check is the backstop."""
    if args.train_backend == "fsdp" and num_rows != args.data_pad_size_multiplier:
        raise ValueError(
            f"a padded microbatch of {num_rows} rows on {platforms.current_platform.device_type}: "
            f"{_one_padded_length_remedy(args)}"
        )


def refuse_one_padded_length_on_every_rank(
    args: Namespace,
    microbatches: Sequence[Sequence[Sequence[int]]],
    all_reduce_max: Callable[[list[int]], list[int]],
) -> None:
    """Refuse on every DP rank, before any forward, the microbatches `check_one_padded_length` would refuse.
    `microbatches[step]` holds the sample lengths of each microbatch this rank scheduled for the step;
    `all_reduce_max` reduces one flag per step over the DP ranks, so every rank must call this function."""
    # miles.utils.data imports ray, which the loss hub must import without
    from miles.utils.data import padded_token_count

    pad = args.data_pad_size_multiplier
    local = [
        (step, lengths)
        for step, step_microbatches in enumerate(microbatches)
        for lengths in step_microbatches
        if padded_token_count(sum(lengths), pad) != pad
    ]
    flagged = {step for step, _ in local}
    flags = all_reduce_max([int(step in flagged) for step in range(len(microbatches))])
    refused = [step for step, flag in enumerate(flags) if flag]
    if not refused:
        return
    seen = "; ".join(
        f"step {step}: samples of {list(lengths)} tokens, {sum(lengths)} in all, padded to "
        f"{padded_token_count(sum(lengths), pad)} rows"
        for step, lengths in local
    )
    raise ValueError(
        f"a padded microbatch longer than {pad} rows in steps {refused} on a DP rank on "
        f"{platforms.current_platform.device_type}, refused on every rank before the forwards (this rank: "
        f"{seen or 'none'}): {_one_padded_length_remedy(args)}"
    )


def validate_response_layout_args(args: Namespace) -> None:
    """On a platform without dynamic shapes, refuse at startup a run `PaddedRows` cannot score.

    The per-sample path it would otherwise need compiles a program per response length on such a platform,
    so the run would be impractically slow rather than wrong. A loss not written on the layout takes that
    path, which is only warned about. FSDP with --entropy-coef 0 needs one padded length (`_FSDP_ONE_LENGTH`);
    FSDP on a platform that has not opted in (`fsdp_fixed_shapes`) is not checked.
    """
    if platforms.current_platform.dynamic_shapes:
        return
    if args.train_backend == "fsdp" and not fsdp_fixed_shapes(args):
        return
    if not padded_rows_enabled(args):
        logger.warning(
            f"--loss-type {args.loss_type} with --train-backend {args.train_backend} on "
            f"{platforms.current_platform.device_type} takes the per-sample loss path, which compiles a program "
            "per response length"
        )
        return
    problems = []
    missing = [name for name, met in _PADDED_ROWS_REQUIREMENTS.items() if not met(args)]
    if args.train_backend == "fsdp" and args.entropy_coef == 0 and not _fsdp_pads_to_one_length(args):
        missing.append(f"{_FSDP_ONE_LENGTH} (one padded length for the compiled log-prob op)")
    if missing:
        problems.append(f"needs {', '.join(missing)}")
    if unsupported := [name for name, enabled in _UNSUPPORTED_FEATURES.items() if enabled(args)]:
        problems.append(f"does not implement {', '.join(unsupported)}")
    if problems:
        raise ValueError(
            f"--loss-type {args.loss_type} on {platforms.current_platform.device_type} scores padded "
            f"microbatches, which {' and '.join(problems)}"
        )


def response_layout_type(args: Namespace) -> type[ResponseLayout]:
    return PaddedRows if padded_rows_enabled(args) else PackedSlices


def response_layout(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> ResponseLayout:
    """The layout of one microbatch; `sum_of_sample_mean` is the dispatcher's reducer, which `PackedSlices` reuses."""
    return response_layout_type(args).build(args, batch, logits, sum_of_sample_mean)


@dataclass(frozen=True)
class PackedSlices:
    """Rows are this rank's response tokens, concatenated sample by sample: `[sum(R)]` without CP."""

    args: Namespace
    batch: RolloutBatch
    device: torch.device
    dispatcher_sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor] | None

    # get_rollout_data puts per-sample tensors on the accelerator
    sample_device: ClassVar[torch.device | None] = None
    scores_logit_row_shards: ClassVar[bool] = False

    @classmethod
    def build(cls, args, batch, logits, sum_of_sample_mean=None) -> "PackedSlices":
        return cls(args, batch, logits.device, sum_of_sample_mean)

    @functools.cached_property
    def local_loss_masks(self) -> list[torch.Tensor]:
        """Per sample, the loss mask of this rank's rows (its CP slice)."""
        batch = self.batch
        return get_local_response_loss_masks(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["loss_masks"],
            self.args.qkv_format,
            batch.get("max_seq_lens"),
        )

    @staticmethod
    def finish_forward_pass(results: list[dict]) -> list[dict]:
        return results

    def rows(self, per_sample, *, fill=0):
        return torch.cat([value.to(self.device) for value in per_sample], dim=0)

    def rows_at_positions(self, side, *, fill=0):
        return self.rows([side(i, positions) for i, positions in enumerate(self._local_positions())], fill=fill)

    def per_sample(self, rows):
        return list(rows.split([mask.size(0) for mask in self.local_loss_masks], dim=0))

    def loss_masks(self):
        return torch.cat(self.local_loss_masks, dim=0).to(device=self.device)

    def score(self, logits, *, with_entropy, entropy_requires_grad):
        result = get_log_probs_and_entropy(
            logits,
            args=self.args,
            unconcat_tokens=self.batch["unconcat_tokens"],
            total_lengths=self.batch["total_lengths"],
            response_lengths=self.batch["response_lengths"],
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            max_seq_lens=self.batch.get("max_seq_lens"),
            rollout_sampling_mask=self._sampling_masks(),
            lm_head=self.batch.get("lm_head"),
        )
        entropy = torch.cat(result["entropy"], dim=0) if with_entropy else None
        return torch.cat(result["log_probs"], dim=0), entropy

    def map_logit_rows(self, logits, fn, side=None, *, side_fill=0):
        args, batch = self.args, self.batch
        results: dict[str, list[torch.Tensor]] = {}
        chunks = _iter_response_chunks(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            max_seq_lens=batch.get("max_seq_lens"),
            include_response_indices=side is not None,
        )
        for i, (chunk, tokens, positions) in enumerate(chunks):
            extra = None if side is None else side(i, torch.as_tensor(list(positions), dtype=torch.long))
            for key, value in fn(chunk, tokens, None if extra is None else extra.to(logits.device)).items():
                results.setdefault(key, []).append(value)
        if args.allgather_cp and get_parallel_state().cp.size > 1:
            allgather_cp_redistribute(
                results,
                logits=logits,
                args=args,
                total_lengths=batch["total_lengths"],
                response_lengths=batch["response_lengths"],
                max_seq_lens=batch.get("max_seq_lens"),
            )
        return {key: torch.cat(values, dim=0) for key, values in results.items()}

    @functools.cached_property
    def _sum_of_sample_mean(self) -> Callable[[torch.Tensor], torch.Tensor]:
        if self.dispatcher_sum_of_sample_mean is not None:
            return self.dispatcher_sum_of_sample_mean
        return self.reducer(self.batch["loss_masks"])

    def sum_of_sample_mean(self, x):
        return self._sum_of_sample_mean(x)

    def reducer(self, loss_masks):
        args, batch = self.args, self.batch
        return get_sum_of_sample_mean(
            batch["total_lengths"],
            batch["response_lengths"],
            loss_masks,
            args.backend.calculate_per_token_loss,
            args.qkv_format,
            batch.get("max_seq_lens"),
            denominators=batch.get("rollout_mask_sums"),
        )

    def ess_ratio(self, ppo_kl):
        args, batch = self.args, self.batch
        return compute_ess_ratio_contribution(
            ppo_kl=ppo_kl,
            loss_masks=batch["loss_masks"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            qkv_format=args.qkv_format,
            max_seq_lens=batch.get("max_seq_lens"),
            calculate_per_token_loss=args.backend.calculate_per_token_loss,
        )

    def forward_log_probs(self, logits, *, with_entropy, use_sampling_mask):
        return get_log_probs_and_entropy(
            logits=logits,
            args=self.args,
            unconcat_tokens=self.batch["unconcat_tokens"],
            total_lengths=self.batch["total_lengths"],
            response_lengths=self.batch["response_lengths"],
            with_entropy=with_entropy,
            max_seq_lens=self.batch.get("max_seq_lens"),
            rollout_sampling_mask=get_rollout_sampling_masks(self.batch) if use_sampling_mask else None,
        )

    def _sampling_masks(self):
        return get_rollout_sampling_masks(self.batch) if self.args.use_sampling_support_replay else None

    def _local_positions(self) -> list[torch.Tensor]:
        """Per sample, the response position of each of this rank's rows."""
        args, batch = self.args, self.batch
        max_seq_lens = batch.get("max_seq_lens")
        return [
            slice_log_prob_with_cp(
                torch.arange(response),
                total,
                response,
                args.qkv_format,
                None if max_seq_lens is None else max_seq_lens[i],
            )
            for i, (total, response) in enumerate(zip(batch["total_lengths"], batch["response_lengths"], strict=True))
        ]

    @property
    def chunk_size(self) -> int:
        return self.args.log_probs_chunk_size


@dataclass(frozen=True)
class PaddedRows:
    """Rows are the `[T]` rows of the padded microbatch's `[1, T, V]` logits.

    Row t predicts packed token t + 1, so the response of sample i fills rows
    `[end_i - response_i - 1, end_i - 1)`, where `end_i` is the sample's end in the packed microbatch
    (`get_batch`'s `cu_seqlens_host`).

    Under context parallelism the logits are this rank's contiguous `[1, T / cp, V]` share of the rows, and the
    microbatch names the CP group (`logit_row_group`): the vocab-wide work stays on the share, and only its per-row
    results are all-gathered, so no rank holds `[T, V]` logits.
    """

    args: Namespace
    batch: RolloutBatch
    device: torch.device
    row_index: torch.Tensor  # [sum(R)] int64 on the host: the row of every response token, in sample order
    response_lengths: list[int]
    num_rows: int
    row_group: dist.ProcessGroup | None  # the ranks holding the other shares of the logit rows

    # the padded path keeps per-sample tensors on the host until a microbatch lays them out on its rows
    sample_device: ClassVar[torch.device | None] = torch.device("cpu")
    scores_logit_row_shards: ClassVar[bool] = True

    @classmethod
    def build(cls, args, batch, logits, sum_of_sample_mean=None) -> "PaddedRows":
        assert logits.dim() == 3 and logits.size(0) == 1, f"thd logits are [1, T, V], got {logits.shape}"
        response_lengths = batch["response_lengths"]
        row_group = batch.get("logit_row_group")
        num_rows = logits.size(1) * (1 if row_group is None else row_group.size())
        # the packer's sample ends; a trailing entry, when present, closes the microbatch's padding
        ends = batch["cu_seqlens_host"][1 : len(response_lengths) + 1]
        if ends and ends[-1] > num_rows:
            raise ValueError(f"{ends[-1]} packed tokens do not fit {num_rows} logit rows")
        row_index = torch.cat(
            [torch.arange(end - response - 1, end - 1) for end, response in zip(ends, response_lengths, strict=True)]
        )
        if row_index.numel() and row_index[0] < 0:
            raise ValueError("the first sample of a microbatch needs at least one prompt token")
        return cls(args, batch, logits.device, row_index, list(response_lengths), num_rows, row_group)

    @staticmethod
    def finish_forward_pass(results: list[dict]) -> list[dict]:
        """The pass's per-sample host results, after one synchronize for all of its copies."""
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
        return [
            {key: value.per_sample() if isinstance(value, HostRows) else value for key, value in result.items()}
            for result in results
        ]

    @property
    def chunk_size(self) -> int:
        # A fixed number of chunks, not a fixed size: each chunk all-reduces over TP, and on torch_tpu every rank
        # must issue the same number of collectives, while data-parallel ranks pad to different buckets.
        num_local_rows = self._local_rows.stop - self._local_rows.start
        return -(-num_local_rows // ROW_CHUNKS)

    def rows(self, per_sample, *, fill=0):
        """Host per-sample `[R_i, ...]` values -> `[T, ...]` rows on the device (`fill` elsewhere), in one copy."""
        packed = torch.cat([torch.as_tensor(value).to("cpu") for value in per_sample])
        values = torch.full((self.num_rows, *packed.shape[1:]), fill, dtype=packed.dtype)
        values[self.row_index] = packed
        return values.to(self.device)

    def rows_at_positions(self, side, *, fill=0):
        return self.rows([side(i, torch.arange(length)) for i, length in enumerate(self.response_lengths)], fill=fill)

    def per_sample(self, rows):
        return list(rows[self.row_index.to(rows.device)].split(self.response_lengths))

    def loss_masks(self):
        return self._loss_masks

    def score(self, logits, *, with_entropy, entropy_requires_grad):
        # Decided by the run's arguments, so the old and new log-probs of a run come from one function.
        if self.args.true_on_policy_mode:
            return self._true_on_policy_score(logits.squeeze(0), with_entropy=with_entropy)
        targets = self._targets[self._local_rows]
        if _scores_with_row_log_prob(self.args):
            check_one_padded_length(self.args, self.num_rows)
            log_probs, entropy = RowLogProb.apply(
                logits.squeeze(0), targets, self.args.rollout_temperature, with_entropy
            )
        else:
            log_probs, entropy = calculate_log_probs_and_entropy(
                logits.squeeze(0),
                targets,
                get_parallel_state().tp.group,
                with_entropy=with_entropy,
                entropy_requires_grad=entropy_requires_grad,
                chunk_size=self.chunk_size,
                vocab_size=None,
                temperature=self.args.rollout_temperature,
                debug_unified_grad_fused_logprob=self.args.debug_unified_grad_fused_logprob,
            )
            log_probs = log_probs.squeeze(-1)
        return self._gather_rows(log_probs), None if entropy is None else self._gather_rows(entropy)

    def _true_on_policy_score(self, logits, *, with_entropy):
        """The rollout engine's own log-prob kernel; entropy, for the logs only, from RowLogProb without a gradient."""
        # TPU only (padded rows run on a static-shape platform, and the mode is validated for TPU at startup)
        from miles.backends.torchtitan_utils import true_on_policy

        log_probs = true_on_policy.log_probs(logits, self._targets, self.args.rollout_temperature)
        entropy = None
        if with_entropy:
            with torch.no_grad():
                _, entropy = RowLogProb.apply(logits, self._targets, self.args.rollout_temperature, True)
        return log_probs, entropy

    def map_logit_rows(self, logits, fn, side=None, *, side_fill=0):
        extra = None if side is None else self.rows_at_positions(side, fill=side_fill)[self._local_rows]
        results = fn(logits.squeeze(0), self._targets[self._local_rows], extra)
        return {name: self._gather_rows(rows) for name, rows in results.items()}

    def sum_of_sample_mean(self, x):
        return (x * self._loss_masks / self._denominators).sum()

    def reducer(self, loss_masks):
        masks = self.rows(loss_masks)
        denominators = self._mean_denominators(loss_masks)
        return lambda x: (x * masks / denominators).sum()

    def ess_ratio(self, ppo_kl):
        """`compute_ess_ratio_contribution` on rows: per-sample sums land in a `[T]` buffer indexed by sample."""
        sample_ids = self.rows([torch.full((length,), i) for i, length in enumerate(self.response_lengths)])
        num_valid = torch.ones(self.num_rows)
        num_valid[: len(self.response_lengths)] = torch.stack(
            [torch.clamp_min(mask.to("cpu", torch.float32).sum(), 1) for mask in self.batch["loss_masks"]]
        )
        num_valid = num_valid.to(self.device)

        is_weights = _safe_exp_neg_ppo_kl(ppo_kl.detach()) * self._loss_masks
        sum_w = torch.zeros_like(is_weights).index_add_(0, sample_ids, is_weights)
        sum_w2 = torch.zeros_like(is_weights).index_add_(0, sample_ids, is_weights * is_weights)
        ess_ratio = (sum_w * sum_w) / (num_valid * torch.clamp_min(sum_w2, 1e-8))
        return (ess_ratio * num_valid).sum() if self.args.backend.calculate_per_token_loss else ess_ratio.sum()

    def forward_log_probs(self, logits, *, with_entropy, use_sampling_mask):
        assert not use_sampling_mask, "validate_response_layout_args refuses sampling-support replay"
        log_probs, entropy = self.score(logits, with_entropy=with_entropy, entropy_requires_grad=False)
        result = {"log_probs": self._to_host(log_probs)}
        if with_entropy:
            result["entropy"] = self._to_host(entropy)
        return result

    @functools.cached_property
    def _local_rows(self) -> slice:
        """The rows this rank's logits hold."""
        if self.row_group is None:
            return slice(0, self.num_rows)
        size = self.num_rows // self.row_group.size()
        start = dist.get_rank(self.row_group) * size
        return slice(start, start + size)

    def _gather_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """This rank's per-row results -> all `[T, ...]` rows; the backward sums the CP ranks' gradients."""
        if self.row_group is None:
            return rows
        return all_gather_single_autograd(rows.contiguous(), 0, self.row_group)

    def _to_host(self, rows: torch.Tensor) -> "HostRows":
        return HostRows(rows.detach().to("cpu", non_blocking=True), self.row_index, self.response_lengths)

    @functools.cached_property
    def _targets(self) -> torch.Tensor:
        """The token each row predicts: the response tokens on response rows, 0 elsewhere."""
        responses = [
            tokens[tokens.numel() - length :]
            for tokens, length in zip(self.batch["unconcat_tokens"], self.response_lengths, strict=True)
        ]
        return self.rows(responses)

    @functools.cached_property
    def _loss_masks(self) -> torch.Tensor:
        return self.rows(self.batch["loss_masks"])

    @functools.cached_property
    def _denominators(self) -> torch.Tensor:
        return self._mean_denominators(self.batch["loss_masks"])

    def _mean_denominators(self, loss_masks: Sequence[torch.Tensor]) -> torch.Tensor:
        """`[T]` divisors that make `(x * loss_masks / d).sum()` reduce like `get_sum_of_sample_mean`.

        A response row gets its sample's `max(loss_mask.sum(), 1)` (or of `rollout_mask_sums`), every other
        row 1; per-token sums divide by 1. Dividing each row, rather than each sample's sum, keeps the gradient
        of every row exactly what the per-sample reduction gives it.
        """
        if self.args.backend.calculate_per_token_loss:
            return torch.ones(self.num_rows, device=self.device)
        denominators = self.batch.get("rollout_mask_sums")
        if denominators is None:
            denominators = [mask.sum() for mask in loss_masks]
        per_sample = [
            torch.clamp_min(denominator.to("cpu", torch.float32), 1).expand(length)
            for denominator, length in zip(denominators, self.response_lengths, strict=True)
        ]
        return self.rows(per_sample, fill=1)


@dataclass(frozen=True)
class HostRows:
    """`[T]` results on their way to the host; read them only after `finish_forward_pass` synchronized."""

    values: torch.Tensor
    row_index: torch.Tensor
    response_lengths: list[int]

    def per_sample(self) -> list[torch.Tensor]:
        return list(self.values[self.row_index].split(self.response_lengths))
