"""Each loss gives the same log-probs, entropy, loss, metrics and gradients on `PackedSlices` and `PaddedRows`.

The padded side gets the same packed samples followed by rows of garbage logits.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import re
import threading
from argparse import Namespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from tests.fast.backends.fsdp_utils.conftest import fsdp_debug_actor, fsdp_three_rank_state
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean
from miles.backends.training_utils.loss.hub import advantages, response_layout
from miles.backends.training_utils.loss.hub.advantages import normalize_advantages
from miles.backends.training_utils.loss.hub.losses import policy_loss_function
from miles.backends.training_utils.loss.hub.response_layout import (
    PackedSlices,
    PaddedRows,
    check_one_padded_length,
    padded_rows_enabled,
    validate_response_layout_args,
)
from miles.backends.training_utils.loss.hub.row_log_prob import RowLogProb
from miles.backends.training_utils.loss.hub.score_centering_loss import score_centering_loss_function
from miles.backends.training_utils.parallel import GroupInfo, get_parallel_state, set_parallel_state
from miles.platforms.neuron import NeuronPlatform
from miles.utils.seqlen_balancing import get_seqlen_balanced_partitions

from .loss_test_utils import make_args, make_batch, make_inputs, make_parallel_state

__all__ = ["fsdp_debug_actor", "fsdp_three_rank_state"]

PROMPT_LENS = [7, 30, 3]
RESPONSE_LENS = [25, 2, 40]
VOCAB = 64
PADDED_ROWS = 128  # > sum(PROMPT_LENS + RESPONSE_LENS) = 107
TOP_K = 5


@pytest.fixture(scope="module", autouse=True)
def process_group(tmp_path_factory):
    if dist.is_initialized():
        yield
        return
    rendezvous = tmp_path_factory.mktemp("response-layout") / "process-group"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _args(**overrides):
    defaults = dict(
        true_on_policy_mode=False,
        observe_training_entropy=False,
        log_probs_chunk_size=32,
        eps_clip_c=None,
    )
    return make_args(**{**defaults, **overrides})


def _padded(logits: torch.Tensor) -> torch.Tensor:
    """The packed `[1, N, V]` logits followed by garbage rows up to PADDED_ROWS."""
    pad = torch.full((1, PADDED_ROWS - logits.size(1), logits.size(2)), 1e4)
    return torch.cat([logits, pad], dim=1)


def _inputs(args, seed: int = 0, *, response_lens: list[int] = RESPONSE_LENS):
    make_parallel_state()
    inputs = make_inputs(
        seed=seed,
        batch_size=len(PROMPT_LENS),
        prompt_lens=PROMPT_LENS,
        response_lens=response_lens,
        vocab_size=VOCAB,
        args=args,
    )
    # Partial loss masks exercise the per-sample denominators.
    inputs["loss_masks"][0][::3] = 0
    # rows outside the responses score token 0 at log-prob ~ -200, which overflows an unmasked k3 KL
    response_rows = set()
    start = 0
    for total, response in zip(inputs["total_lens"], inputs["response_lens"], strict=True):
        response_rows.update(range(start + total - response - 1, start + total - 1))
        start += total
    for row in set(range(start)) - response_rows:
        inputs["policy_logits"][0, row, 0] = -200.0
    return inputs


def _batch(inputs: dict, loss_type: str) -> dict:
    """`make_batch` plus the boundaries `get_batch` records: samples back to back, then padding to PADDED_ROWS."""
    batch = make_batch(inputs, loss_type)
    batch["cu_seqlens_host"] = (*itertools.accumulate(inputs["total_lens"], initial=0), PADDED_ROWS)
    return batch


def _reducer(args, batch):
    return get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.backend.calculate_per_token_loss,
        args.qkv_format,
        None,
        denominators=batch.get("rollout_mask_sums"),
    )


def _assert_both_layouts_match(monkeypatch, loss_function, args, inputs, batch_of):
    """`loss_function` on PackedSlices (the CPU default) and on PaddedRows agrees on loss, metrics and gradients."""
    logits = inputs["policy_logits"].clone().requires_grad_(True)
    batch = batch_of(inputs)
    want_loss, want_metrics = loss_function(args, batch, logits, _reducer(args, batch))
    want_loss.backward()

    monkeypatch.setattr(response_layout, "padded_rows_enabled", lambda args: True)
    padded = _padded(inputs["policy_logits"]).requires_grad_(True)
    batch = batch_of(inputs)
    got_loss, got_metrics = loss_function(args, batch, padded, _reducer(args, batch))
    got_loss.backward()

    assert torch.isfinite(want_loss)
    torch.testing.assert_close(got_loss, want_loss, rtol=1e-6, atol=1e-7)
    assert set(got_metrics) == set(want_metrics)
    for key, want in want_metrics.items():
        torch.testing.assert_close(got_metrics[key], want, rtol=1e-5, atol=1e-6, msg=key)
    num_packed = sum(inputs["total_lens"])
    torch.testing.assert_close(padded.grad[:, :num_packed], logits.grad, rtol=1e-5, atol=1e-8)
    assert torch.count_nonzero(padded.grad[:, num_packed:]) == 0


@pytest.mark.parametrize("log_probs_chunk_size", [-1, 32, 4096])
def test_every_bucket_is_scored_in_the_same_number_of_chunks(log_probs_chunk_size):
    """Each chunk all-reduces over TP; data-parallel ranks on different buckets must issue as many collectives."""
    args = _args(log_probs_chunk_size=log_probs_chunk_size)
    batch = _batch(_inputs(args), "policy_loss")
    num_chunks = set()
    for num_rows in (PADDED_ROWS, 1024, 8192):
        chunk_size = PaddedRows.build(args, batch, torch.empty(1, num_rows, 1)).chunk_size
        num_chunks.add((num_rows - 1) // chunk_size + 1)  # how calculate_log_probs_and_entropy splits the rows
    assert num_chunks == {response_layout.ROW_CHUNKS}


@pytest.mark.parametrize("entropy_coef", [0.01, 0.0], ids=["torch-scorer", "row-log-prob"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_forward_log_probs_and_entropy_match(temperature, entropy_coef):
    args = _args(rollout_temperature=temperature, entropy_coef=entropy_coef)
    inputs = _inputs(args)
    batch = _batch(inputs, "policy_loss")
    common = dict(with_entropy=True, use_sampling_mask=False)
    expected = PackedSlices.build(args, batch, inputs["policy_logits"]).forward_log_probs(
        inputs["policy_logits"].clone(), **common
    )
    padded = _padded(inputs["policy_logits"])
    (actual,) = PaddedRows.finish_forward_pass(
        [PaddedRows.build(args, batch, padded).forward_log_probs(padded, **common)]
    )
    for key in ("log_probs", "entropy"):
        assert len(actual[key]) == len(expected[key])
        for got, want in zip(actual[key], expected[key], strict=True):
            # RowLogProb multiplies by 1 / temperature where the torch scorer divides: fp32 rounding apart
            torch.testing.assert_close(got.reshape(-1), want.reshape(-1).cpu(), rtol=1e-6, atol=1e-6)


# PackedSlices always scores with the torch path; PaddedRows takes RowLogProb when --entropy-coef is 0
@pytest.mark.parametrize("entropy_coef", [0.01, 0.0], ids=["torch-scorer", "row-log-prob"])
@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(observe_training_entropy=True),
        dict(use_kl_loss=True, kl_loss_coef=0.05, kl_loss_type="low_var_kl"),
        dict(use_kl_loss=True, kl_loss_coef=0.05, use_unbiased_kl=True),
        dict(use_kl_loss=True, kl_loss_coef=0.05, kl_loss_type="k3"),
        dict(use_rollout_logprobs=True),
        dict(calculate_per_token_loss=True),
        dict(rollout_temperature=0.7),
        dict(rollout_mask_sums=True),
        dict(use_tis=True, tis_clip=1.5, tis_clip_low=0.5),
        dict(opd_reverse_kl=True),
    ],
    ids=[
        "default",
        "observe-entropy",
        "kl",
        "unbiased-kl",
        "k3-kl",
        "rollout-logprobs",
        "per-token",
        "temp",
        "rollout-mask-sums",
        "tis",
        "opd",
    ],
)
def test_policy_loss_matches(monkeypatch, overrides, entropy_coef):
    overrides = dict(overrides)  # shared by both entropy_coef cases
    use_rollout_mask_sums = overrides.pop("rollout_mask_sums", False)
    use_opd_reverse_kl = overrides.pop("opd_reverse_kl", False)
    args = _args(entropy_coef=entropy_coef, **overrides)

    def batch_of(inputs):
        batch = _batch(inputs, "policy_loss")
        if use_rollout_mask_sums:
            # the denominators the rollout fixed before any rejection, here larger than the masks' own sums
            batch["rollout_mask_sums"] = torch.tensor([float(mask.numel()) for mask in batch["loss_masks"]])
        if use_opd_reverse_kl:
            # OPD folds the teacher's reverse KL into the advantages beforehand; the loss only reports it
            generator = torch.Generator().manual_seed(1)
            batch["opd_reverse_kl"] = [torch.randn(len(mask), generator=generator) for mask in batch["loss_masks"]]
        return batch

    _assert_both_layouts_match(monkeypatch, policy_loss_function, args, _inputs(args), batch_of)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_row_log_prob_matches_log_softmax(temperature):
    """Log-probs, entropy and the bf16 logits' gradient match the fp32 log-softmax."""
    torch.manual_seed(0)
    logits = (torch.randn(PADDED_ROWS, VOCAB) * 3).to(torch.bfloat16).requires_grad_(True)
    targets = torch.randint(0, VOCAB, (PADDED_ROWS,))
    weights = torch.randn(PADDED_ROWS)

    log_probs, entropy = RowLogProb.apply(logits, targets, temperature, True)
    (log_probs * weights).sum().backward()
    got_grad, logits.grad = logits.grad, None

    log_softmax = torch.log_softmax(logits.float() / temperature, -1)
    want = log_softmax.gather(-1, targets[:, None]).squeeze(-1)
    (want * weights).sum().backward()

    assert log_probs.dtype == torch.float32 and got_grad.dtype == torch.bfloat16
    torch.testing.assert_close(log_probs, want, atol=1e-5, rtol=0)
    torch.testing.assert_close(entropy, -(log_softmax.exp() * log_softmax).sum(-1).detach(), atol=1e-4, rtol=0)
    torch.testing.assert_close(got_grad.float(), logits.grad.float(), atol=1e-6, rtol=0)


def test_unbiased_kl_keeps_tokens_outside_the_loss_mask_out_of_the_gradient():
    """A token outside the loss mask may carry any old log-prob; where exp(log_probs - old_log_probs) overflows
    there, the masked-out KL must not turn the logits' gradient into 0 * inf = NaN."""
    args = _args(use_kl_loss=True, kl_loss_coef=0.05, use_unbiased_kl=True)
    inputs = _inputs(args)
    inputs["log_probs"][0][::3] = -1e4  # the tokens _inputs masks out
    logits = inputs["policy_logits"].clone().requires_grad_(True)
    batch = make_batch(inputs, "policy_loss")
    loss, _ = policy_loss_function(args, batch, logits, _reducer(args, batch))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_host_advantages_whiten_over_the_given_group(monkeypatch):
    """PaddedRows keeps advantages on the host, so the statistics must reduce over the group the actor passes in."""
    whiten_groups = []

    def fake_whiten(values, masks, *, process_group, shift_mean):
        whiten_groups.append(process_group)
        return values

    monkeypatch.setattr(advantages, "distributed_masked_whiten", fake_whiten)
    args = _args(normalize_advantages=True)
    batch = _batch(_inputs(args), "policy_loss")
    gloo_group = object()
    normalize_advantages(
        args,
        batch["advantages"],
        batch["loss_masks"],
        batch["total_lengths"],
        batch["response_lengths"],
        whiten_group=gloo_group,
    )
    assert whiten_groups == [gloo_group]


def _score_centering_args(**overrides):
    defaults = dict(
        loss_type="score_centering",
        score_centering_is="none",
        score_centering_tis_clip=2.0,
        score_centering_mis_low=0.5,
        score_centering_mis_high=5.0,
        rollout_top_logprobs_num=TOP_K,
        entropy_coef=0.0,
    )
    return _args(**{**defaults, **overrides})


def _score_centering_batch(inputs: dict) -> dict:
    """`make_batch` plus rollout top-k candidates: distinct ids, short rows padded with -1 / -inf."""
    generator = torch.Generator().manual_seed(1)
    ids, log_probs = [], []
    for length in inputs["response_lens"]:
        sample_ids = torch.rand((length, VOCAB), generator=generator).argsort(dim=-1)[:, :TOP_K]
        sample_log_probs = -torch.rand((length, TOP_K), generator=generator) * 4
        sample_ids[1::4, 3:] = -1
        sample_log_probs[1::4, 3:] = -torch.inf
        ids.append(sample_ids.numpy().astype(np.int32))
        log_probs.append(sample_log_probs.numpy())
    batch = _batch(inputs, "score_centering")
    batch["rollout_topk_token_ids"] = ids
    batch["rollout_topk_log_probs"] = log_probs
    # rows outside the loss mask may carry NaN; both layouts must mask them before use
    batch["rollout_log_probs"][0][::3] = torch.nan
    batch["advantages"][0][::3] = torch.nan
    return batch


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(score_centering_is="tis"),
        dict(score_centering_is="mis"),
        dict(entropy_coef=0.01),
        dict(observe_training_entropy=True),
        dict(use_kl_loss=True, kl_loss_coef=0.05, kl_loss_type="low_var_kl"),
        dict(use_kl_loss=True, kl_loss_coef=0.05, use_unbiased_kl=True),
        dict(calculate_per_token_loss=True),
        dict(rollout_temperature=0.7),
        dict(log_probs_chunk_size=-1),
    ],
    ids=["none", "tis", "mis", "entropy", "observe-entropy", "kl", "unbiased-kl", "per-token", "temp", "unchunked"],
)
def test_score_centering_loss_matches(monkeypatch, overrides):
    args = _score_centering_args(**overrides)
    _assert_both_layouts_match(monkeypatch, score_centering_loss_function, args, _inputs(args), _score_centering_batch)


def test_score_centering_loss_matches_with_an_empty_response(monkeypatch):
    """A sample with no response tokens (e.g. aborted before its first token) scores no rows."""
    args = _score_centering_args()
    inputs = _inputs(args, response_lens=[25, 0, 40])
    _assert_both_layouts_match(monkeypatch, score_centering_loss_function, args, inputs, _score_centering_batch)


def _startup_args(**overrides) -> Namespace:
    values = dict(
        train_backend="torchtitan",
        loss_type="policy_loss",
        qkv_format="thd",
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        advantage_estimator="grpo",
        true_on_policy_mode=False,
        log_probs_backend="torch",
        allgather_cp=False,
        use_sampling_support_replay=False,
        use_opsm=False,
        use_tis=False,
        custom_tis_function_path=None,
        get_mismatch_metrics=False,
        custom_pg_loss_reducer_function_path=None,
        dump_details=None,
        multi_lora=False,
        entropy_coef=0.0,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=2048,
        data_pad_size_multiplier=2048,
    )
    return Namespace(**{**values, **overrides})


@pytest.fixture
def static_shapes(monkeypatch):
    # TpuPlatform's value; importing it would import torch_tpu
    monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", False)


@pytest.fixture
def on_neuron(monkeypatch):
    """The process platform takes the NeuronPlatform facts the layout reads: no dynamic shapes, and FSDP's opt-in."""
    for fact in ("dynamic_shapes", "fsdp_padded_rows"):
        monkeypatch.setattr(response_layout.platforms.current_platform, fact, getattr(NeuronPlatform, fact))


@pytest.mark.parametrize(
    "overrides,enabled",
    [
        (dict(), True),
        (dict(loss_type="score_centering"), True),
        (dict(loss_type="sft_loss"), False),
        (dict(train_backend="fsdp"), False),  # FSDP pads only where the platform opts in
        (dict(train_backend="megatron"), False),
    ],
    ids=["policy-loss", "score-centering", "sft-loss", "fsdp", "megatron"],
)
def test_a_static_shape_platform_pads_the_losses_written_on_the_layout(static_shapes, overrides, enabled):
    assert padded_rows_enabled(_startup_args(**overrides)) is enabled


@pytest.mark.parametrize(
    "overrides,refused",
    [
        (dict(use_tis=True, custom_tis_function_path="pkg.tis"), "--use-tis with --custom-tis-function-path"),
        (dict(loss_type="score_centering", use_sampling_support_replay=True), "--use-sampling-support-replay"),
        (dict(advantage_estimator="gspo"), "--advantage-estimator"),
        (dict(log_probs_backend="fused"), "--log-probs-backend fused"),
    ],
)
def test_a_static_shape_platform_refuses_what_padded_rows_cannot_score(static_shapes, overrides, refused):
    """It would otherwise take the per-sample path, which compiles a program per response length."""
    with pytest.raises(ValueError, match=re.escape(refused)):
        validate_response_layout_args(_startup_args(**overrides))


def test_a_supported_run_and_every_dynamic_shape_run_pass_startup(static_shapes, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=response_layout.__name__):
        validate_response_layout_args(_startup_args())
        validate_response_layout_args(_startup_args(context_parallel_size=2))  # PaddedRows gathers the CP rows
        validate_response_layout_args(_startup_args(use_tis=True))
        # the custom TIS function is never called without --use-tis
        validate_response_layout_args(_startup_args(custom_tis_function_path="pkg.tis"))
        validate_response_layout_args(_startup_args(use_opd=True))  # its advantages and metric are per token
        validate_response_layout_args(_startup_args(true_on_policy_mode=True))  # torchtitan's own scorer
        assert not caplog.records
        validate_response_layout_args(_startup_args(loss_type="sft_loss", use_tis=True))  # not on the layout
        assert "per-sample loss path" in caplog.text
        caplog.clear()
        monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", True)
        validate_response_layout_args(_startup_args(loss_type="sft_loss", use_tis=True))
        assert not caplog.records


def _cp_worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    response_layout.padded_rows_enabled = lambda args: True
    # the vocab is not split: each rank is its own TP group
    own_group, _ = dist.new_subgroups_by_enumeration([[r] for r in range(world_size)])
    rows = slice(rank * PADDED_ROWS // world_size, (rank + 1) * PADDED_ROWS // world_size)

    # the policy loss scores through `score`; score centering through `map_logit_rows` and its side rows
    for loss_function, args, batch_of in (
        (policy_loss_function, _args(), lambda inputs: _batch(inputs, "policy_loss")),
        (policy_loss_function, _args(entropy_coef=0.0), lambda inputs: _batch(inputs, "policy_loss")),
        (score_centering_loss_function, _score_centering_args(), _score_centering_batch),
    ):
        inputs = _inputs(args)
        set_parallel_state(dataclasses.replace(get_parallel_state(), tp=GroupInfo(rank=0, size=1, group=own_group)))

        full = _padded(inputs["policy_logits"]).requires_grad_(True)
        batch = batch_of(inputs)
        want_loss, want_metrics = loss_function(args, batch, full, _reducer(args, batch))
        want_loss.backward()
        want_log_probs = PaddedRows.build(args, batch, full).forward_log_probs(
            full.detach(), with_entropy=True, use_sampling_mask=False
        )

        shard = full.detach()[:, rows].clone().requires_grad_(True)
        batch = {**batch_of(inputs), "logit_row_group": dist.group.WORLD}
        got_loss, got_metrics = loss_function(args, batch, shard, _reducer(args, batch))
        got_loss.backward()
        got_log_probs = PaddedRows.build(args, batch, shard).forward_log_probs(
            shard.detach(), with_entropy=True, use_sampling_mask=False
        )

        torch.testing.assert_close(got_loss, want_loss, rtol=1e-6, atol=1e-7)
        assert set(got_metrics) == set(want_metrics)
        for key, want in want_metrics.items():
            torch.testing.assert_close(got_metrics[key], want, rtol=1e-5, atol=1e-6, msg=key)
        # every rank computes the whole loss, so the gather's backward hands each rank its rows' gradient
        # world_size times; the torchtitan trainer divides the loss by the CP size
        torch.testing.assert_close(shard.grad, world_size * full.grad[:, rows], rtol=1e-5, atol=1e-8)
        (want_log_probs,) = PaddedRows.finish_forward_pass([want_log_probs])
        (got_log_probs,) = PaddedRows.finish_forward_pass([got_log_probs])
        for key in ("log_probs", "entropy"):
            for got, want in zip(got_log_probs[key], want_log_probs[key], strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_padded_rows_on_a_cp_share_of_the_logits_match_the_whole_logits():
    """Four CP ranks (32 rows each): the last response straddles the third boundary, the fourth rank ends in padding."""
    run_multiprocess(_cp_worker, world_size=4)


@pytest.mark.parametrize(
    "flags,refused",
    [
        (["--advantage-estimator", "gspo"], "--advantage-estimator"),
        (["--rollout-top-k", "10"], "--use-sampling-support-replay"),
    ],
)
def test_fsdp_where_the_platform_opts_in_refuses_at_parsing_what_padded_rows_cannot_score(on_neuron, flags, refused):
    """Miles' own parser, not a namespace: FSDP's argument validation runs the layout's startup check."""
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    with pytest.raises(ValueError, match=re.escape(refused)):
        parse_fsdp_test_config(*flags)


def test_fsdp_with_true_on_policy_mode_is_refused_where_the_platform_opts_in(on_neuron):
    """On padded rows, true on-policy scoring is implemented only for the torchtitan trainer."""
    with pytest.raises(ValueError, match=re.escape("--true-on-policy-mode with --train-backend fsdp")):
        validate_response_layout_args(_startup_args(train_backend="fsdp", true_on_policy_mode=True))


def test_fsdp_on_neuron_scores_its_losses_on_padded_rows(on_neuron):
    args = _startup_args(train_backend="fsdp")
    assert response_layout.fsdp_fixed_shapes(args) and padded_rows_enabled(args)
    assert response_layout.response_layout_type(args) is PaddedRows


def test_fsdp_where_the_platform_opts_in_takes_no_rollout_side_schedule(
    on_neuron, fsdp_three_rank_state, fsdp_debug_actor, monkeypatch
):
    """A rollout-side schedule skips the count rounds and the refusal on every rank, so the trainer takes none here."""
    set_parallel_state(fsdp_three_rank_state)
    assert response_layout.fsdp_fixed_shapes(_startup_args(train_backend="fsdp"))
    assert not fsdp_debug_actor.train_parallel_config.supports_precomputed_schedule
    monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", True)  # the control
    assert fsdp_debug_actor.train_parallel_config.supports_precomputed_schedule


def test_neuron_opts_fsdp_in_and_torchtitan_does_not_read_the_opt_in(static_shapes, monkeypatch):
    assert NeuronPlatform.fsdp_padded_rows and not NeuronPlatform.dynamic_shapes
    for opted_in in (False, True):
        monkeypatch.setattr(response_layout.platforms.current_platform, "fsdp_padded_rows", opted_in)
        assert padded_rows_enabled(_startup_args(train_backend="fsdp")) is opted_in
        assert response_layout.response_layout_type(_startup_args(train_backend="fsdp")) is (
            PaddedRows if opted_in else PackedSlices
        )
        assert padded_rows_enabled(_startup_args())  # torchtitan: no dynamic shapes, as before
        assert not padded_rows_enabled(_startup_args(train_backend="megatron"))
    monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", True)
    assert not padded_rows_enabled(_startup_args(train_backend="fsdp"))  # the opt-in alone does not pad


# a recipe of dynamic batches under a 2048-token cap at the default pad multiple, which the opted-in platform refuses
_SMALL_PAD = dict(train_backend="fsdp", data_pad_size_multiplier=128)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(use_dynamic_batch_size=False, max_tokens_per_gpu=None),
        dict(advantage_estimator="gspo"),
        dict(true_on_policy_mode=True),
        dict(log_probs_backend="fused"),
        dict(loss_type="sft_loss"),
    ],
    ids=["small-pad", "fixed-micro-batches", "gspo", "true-on-policy", "fused", "sft-loss"],
)
def test_fsdp_keeps_its_path_on_a_fixed_shape_platform_that_has_not_opted_in(static_shapes, caplog, overrides):
    """`dynamic_shapes = False` alone leaves FSDP as it is: PackedSlices, no refusal, no warning, no length check."""
    args = _startup_args(**{**_SMALL_PAD, **overrides})
    assert not response_layout.fsdp_fixed_shapes(args)
    assert response_layout.response_layout_type(args) is PackedSlices
    assert not response_layout.checks_one_padded_length(args)
    with caplog.at_level(logging.WARNING, logger=response_layout.__name__):
        validate_response_layout_args(args)
    assert not caplog.records


@pytest.mark.parametrize(
    "flags",
    [
        ("--advantage-estimator", "grpo"),  # fixed micro-batches of 1 sample
        ("--advantage-estimator", "grpo", "--use-dynamic-batch-size", "--max-tokens-per-gpu", "2048"),  # pad 128
        ("--advantage-estimator", "gspo"),
        ("--rollout-top-k", "10"),
    ],
    ids=["fixed-micro-batches", "small-pad", "gspo", "top-k"],
)
def test_fsdp_parses_on_a_fixed_shape_platform_that_has_not_opted_in(static_shapes, flags):
    """Miles' own parser: each run the opted-in platform refuses parses here."""
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    assert parse_fsdp_test_config(*flags).train_backend == "fsdp"


_ONE_LENGTH_FLAGS = ("--use-dynamic-batch-size", "--max-tokens-per-gpu", "2048", "--data-pad-size-multiplier", "2048")


def test_fsdp_where_the_platform_opts_in_parses_a_run_padded_rows_scores(on_neuron):
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    config = parse_fsdp_test_config("--advantage-estimator", "grpo", *_ONE_LENGTH_FLAGS)
    assert config.train_backend == "fsdp"


@pytest.mark.parametrize(
    "overrides",
    [
        dict(use_dynamic_batch_size=False, max_tokens_per_gpu=None),
        dict(data_pad_size_multiplier=128),
        dict(max_tokens_per_gpu=4096),
        dict(max_tokens_per_gpu=None),
    ],
    ids=["fixed-micro-batches", "small-pad", "cap-above-pad", "no-cap"],
)
def test_fsdp_with_the_compiled_log_prob_op_refuses_more_than_one_padded_length(on_neuron, overrides):
    """RowLogProb compiles one program per padded length; past torch._dynamo's recompile limit a step fails."""
    with pytest.raises(ValueError, match=re.escape(response_layout._FSDP_ONE_LENGTH)):
        validate_response_layout_args(_startup_args(train_backend="fsdp", **overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(data_pad_size_multiplier=4096),
        dict(entropy_coef=0.01, data_pad_size_multiplier=128),  # the eager chunked path, not RowLogProb
        dict(train_backend="torchtitan", data_pad_size_multiplier=128),  # pads every microbatch to --seq-length
    ],
    ids=["pad-equals-cap", "pad-above-cap", "entropy-coef", "torchtitan"],
)
def test_one_padded_length_or_no_compiled_log_prob_op_passes_startup(on_neuron, overrides):
    validate_response_layout_args(_startup_args(**{"train_backend": "fsdp", **overrides}))


def test_fsdp_refuses_at_parsing_a_run_with_more_than_one_padded_length(on_neuron):
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    with pytest.raises(ValueError, match=re.escape(response_layout._FSDP_ONE_LENGTH)):
        parse_fsdp_test_config("--advantage-estimator", "grpo")  # fixed micro-batches of 1 sample
    with pytest.raises(ValueError, match=re.escape(response_layout._FSDP_ONE_LENGTH)):
        parse_fsdp_test_config(
            "--advantage-estimator", "grpo", "--use-dynamic-batch-size", "--max-tokens-per-gpu", "2048"
        )  # the default --data-pad-size-multiplier 128: up to 16 padded lengths


def _fsdp_args(**overrides):
    args = _args(entropy_coef=0.0)
    for name, value in {
        "train_backend": "fsdp",
        "data_pad_size_multiplier": PADDED_ROWS,
        "max_tokens_per_gpu": PADDED_ROWS,
        **overrides,
    }.items():
        setattr(args, name, value)
    return args


def test_fsdp_scores_one_padded_length_with_the_compiled_log_prob_op():
    """PaddedRows refuses, before RowLogProb compiles it, a microbatch padded beyond --data-pad-size-multiplier."""
    common = dict(with_entropy=True, use_sampling_mask=False)
    for args, refused in ((_fsdp_args(), False), (_fsdp_args(data_pad_size_multiplier=PADDED_ROWS // 2), True)):
        inputs = _inputs(args)
        batch = _batch(inputs, "policy_loss")
        padded = _padded(inputs["policy_logits"])
        layout = PaddedRows.build(args, batch, padded)
        if refused:
            with pytest.raises(ValueError, match=f"a padded microbatch of {PADDED_ROWS} rows"):
                layout.forward_log_probs(padded, **common)
        else:
            layout.forward_log_probs(padded, **common)


@pytest.mark.parametrize("seed", range(20))
def test_fsdp_microbatches_of_an_accepted_run_pad_to_one_length_unless_a_sample_exceeds_the_cap(seed):
    """Through Miles' own fixed-shape scheduling and get_batch's padding, with the cap equal to the pad."""
    from miles.backends.training_utils.data.rollout import _num_microbatches_within_cap
    from miles.utils.data import padded_token_count
    from miles.utils.seqlen_balancing import get_seqlen_balanced_partitions

    rng = np.random.default_rng(seed)
    cap = pad = 2048
    args = _fsdp_args(data_pad_size_multiplier=pad, max_tokens_per_gpu=cap)
    lengths = [int(x) for x in rng.integers(20, cap + 1, size=int(rng.integers(1, 40)))]
    for oversized in (False, True):
        if oversized:
            lengths = [*lengths, int(rng.integers(cap + 1, 4 * cap))]
        num = _num_microbatches_within_cap(lengths, cap)
        padded = {
            padded_token_count(sum(lengths[i] for i in part), pad)
            for part in get_seqlen_balanced_partitions(lengths, num, equal_size=False)
        }
        if not oversized:
            assert padded == {pad}
            check_one_padded_length(args, pad)
        else:
            assert max(padded) > pad
            with pytest.raises(ValueError, match="FSDP's compiled log-prob op runs one padded length"):
                for rows in padded:
                    check_one_padded_length(args, rows)


# rank 0 needs 9 microbatches and rank 1 needs 10; rank 0's balanced partition into 10 puts 2059 tokens in one
_RANK0 = [
    858,
    1111,
    1055,
    861,
    539,
    1005,
    449,
    1358,
    642,
    471,
    555,
    958,
    876,
    1008,
    162,
    866,
    1041,
    812,
    1165,
    602,
    482,
    901,
]
_RANK1 = [1500] * 10 + [10] * 12


def _largest_partition(lengths: list[int], num_partitions: int) -> int:
    partitions = get_seqlen_balanced_partitions(lengths, num_partitions, equal_size=False)
    return max(sum(lengths[i] for i in partition) for partition in partitions)


class _ThreadDPGroup:
    """GeneralPGUtil for DP ranks run as threads: each all_reduce takes the MAX over the ranks, a barrier per call (a
    rank that skips a collective leaves its peer waiting until the barrier times out, as a stalled run would)."""

    def __init__(self, world_size: int):
        self.local = threading.local()
        self.barrier = threading.Barrier(world_size, timeout=10)
        self.inputs = [None] * world_size
        self.calls = [0] * world_size

    def create(self, group):
        return self

    def all_reduce(self, tensor, group, op):
        assert op == dist.ReduceOp.MAX
        rank = self.local.rank
        self.calls[rank] += 1
        self.inputs[rank] = tensor.clone()
        self.barrier.wait()
        result = torch.stack(self.inputs).amax(0)
        self.barrier.wait()
        tensor.copy_(result)

    def run_on_every_rank(self, run_rank):
        """`run_rank(rank)` on each DP rank, a thread; per rank what it returned or raised."""
        outcomes = [None] * len(self.inputs)

        def run(rank):
            self.local.rank = rank
            try:
                outcomes[rank] = run_rank(rank)
            except Exception as error:  # the test reads what each rank raised
                outcomes[rank] = error

        threads = [threading.Thread(target=run, args=(rank,)) for rank in range(len(outcomes))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        return outcomes


def test_dp_ranks_raise_the_count_until_every_rank_fits_the_token_cap(monkeypatch):
    """Without a sample cap too: two ranks end on the same counts after the same collectives, within the token cap."""
    from miles.backends.training_utils.data import rollout

    cap = 2048
    ranks = [[_RANK0, _RANK1], [_RANK1, _RANK0]]  # two steps per rank
    first = [max(rollout._num_microbatches_within_cap(rank[step], cap) for rank in ranks) for step in range(2)]
    assert first == [10, 10] and _largest_partition(_RANK0, 10) > cap
    group = _ThreadDPGroup(2)
    monkeypatch.setattr(rollout, "GeneralPGUtil", group)
    counts = group.run_on_every_rank(
        lambda rank: rollout._agree_on_counts_within_caps(
            torch.tensor(first), ranks[rank], cap, None, dp_group=None
        ).tolist()
    )
    assert counts[0] == counts[1] and group.calls[0] == group.calls[1] >= 2, (counts, group.calls)
    for rank in range(2):
        for step in range(2):
            assert _largest_partition(ranks[rank][step], counts[rank][step]) <= cap, (rank, step, counts)


def _schedule_on_dp_ranks(monkeypatch, args, rank_lengths):
    """get_data_iterator on each DP rank (a thread with its own samples); per rank its counts or what it raised, and the
    all-reduces each rank ran."""
    from miles.backends.training_utils.data import rollout
    from miles.backends.training_utils.parallel import GroupInfo, ParallelState

    trivial = GroupInfo(rank=0, size=1, group=None)
    dp = GroupInfo(rank=0, size=len(rank_lengths), group=None)
    state = ParallelState(
        intra_dp=dp, intra_dp_cp=dp, cp=trivial, tp=trivial, pp=trivial, ep=trivial, etp=trivial, indep_dp=trivial
    )
    group = _ThreadDPGroup(len(rank_lengths))
    monkeypatch.setattr(rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(response_layout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(rollout, "GeneralPGUtil", group)
    monkeypatch.setattr(rollout.current_platform, "current_device", lambda: torch.device("cpu"))
    outcomes = group.run_on_every_rank(
        lambda rank: rollout.get_data_iterator(args, None, {"total_lengths": rank_lengths[rank]})[1]
    )
    return outcomes, group.calls


def _fsdp_schedule_args(**overrides) -> Namespace:
    values = dict(
        train_backend="fsdp",
        multimodal_token_space_processing=False,
        use_dynamic_global_batch_size=False,
        backend=Namespace(global_batch_size=4),  # two DP ranks of two samples, one step
    )
    return _startup_args(**{**values, **overrides})


@pytest.mark.parametrize(
    "dynamic_shapes,opted_in",
    [(False, True), (False, False), (True, False)],
    ids=["fixed-shapes", "fixed-shapes-no-opt-in", "dynamic-shapes"],
)
def test_a_fixed_shape_schedule_keeps_every_rank_within_the_token_cap(monkeypatch, dynamic_shapes, opted_in):
    """Two DP ranks with no sample cap: the ranks raise the DP-wide count only where the platform opts FSDP in."""
    monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", dynamic_shapes)
    monkeypatch.setattr(response_layout.platforms.current_platform, "fsdp_padded_rows", opted_in)
    args = _fsdp_schedule_args(backend=Namespace(global_batch_size=44))  # two DP ranks of 22 samples, one step
    outcomes, calls = _schedule_on_dp_ranks(monkeypatch, args, [_RANK0, _RANK1])
    assert outcomes[0] == outcomes[1] and calls[0] == calls[1], (outcomes, calls)
    (count,) = outcomes[0]
    if not opted_in:
        assert calls == [1, 1]
        assert dynamic_shapes or count == 10  # the DP-wide count, which puts 2059 tokens in a microbatch of rank 0
    else:
        assert count > 10 and calls[0] >= 3, (count, calls)
        assert all(_largest_partition(lengths, count) <= args.max_tokens_per_gpu for lengths in (_RANK0, _RANK1))


@pytest.mark.parametrize("opted_in", [False, True], ids=["no-opt-in", "opted-in"])
def test_torchtitan_keeps_the_dp_wide_count_on_a_fixed_shape_platform(static_shapes, monkeypatch, opted_in):
    """The count rounds without a sample cap are FSDP's: torchtitan runs the DP-wide count at each opt-in value."""
    monkeypatch.setattr(response_layout.platforms.current_platform, "fsdp_padded_rows", opted_in)
    args = _fsdp_schedule_args(train_backend="torchtitan", backend=Namespace(global_batch_size=44))
    outcomes, calls = _schedule_on_dp_ranks(monkeypatch, args, [_RANK0, _RANK1])
    assert outcomes == [[10], [10]] and calls == [1, 1], (outcomes, calls)


@pytest.mark.parametrize("dynamic_shapes", [False, True], ids=["fixed-shapes-no-opt-in", "dynamic-shapes"])
def test_the_schedule_reads_no_layout_argument_where_fsdp_has_not_opted_in(monkeypatch, dynamic_shapes):
    """A caller with no --train-backend and no --loss-type keeps its schedule: the gates read the platform first."""
    monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", dynamic_shapes)
    args = Namespace(
        backend=Namespace(global_batch_size=4),  # two DP ranks of two samples, one step
        qkv_format="thd",
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=2048,
        multimodal_token_space_processing=False,
    )
    outcomes, calls = _schedule_on_dp_ranks(monkeypatch, args, [[2048, 1000], [1500, 1500]])
    assert outcomes == [[2], [2]] and calls == [1, 1], (outcomes, calls)


@pytest.mark.parametrize(
    "overrides,checked",
    [
        (dict(), True),
        (dict(loss_type="score_centering"), True),
        (dict(entropy_coef=0.01), False),  # the eager chunked path, not RowLogProb
        (dict(true_on_policy_mode=True), False),  # its own scoring op, not RowLogProb
        (dict(train_backend="torchtitan"), False),  # pads every microbatch to --seq-length
        (dict(loss_type="sft_loss"), False),  # PackedSlices
    ],
    ids=["policy-loss", "score-centering", "entropy-coef", "true-on-policy", "torchtitan", "sft-loss"],
)
def test_the_dp_wide_refusal_applies_where_the_loss_checks_one_padded_length(on_neuron, overrides, checked):
    make_parallel_state()
    assert response_layout.checks_one_padded_length(_startup_args(**{"train_backend": "fsdp", **overrides})) is checked


def test_no_dp_wide_refusal_on_a_dynamic_shape_platform():
    make_parallel_state()
    assert not response_layout.checks_one_padded_length(_startup_args(train_backend="fsdp"))


# with cap = pad = 2048: rank 0's 2049-token sample pads its microbatch to 4096 rows; rank 1's pad to 2048
_OVERSIZED_ON_RANK_0 = [[2049, 1000], [1500, 1500]]


def test_a_microbatch_beyond_the_pad_on_one_rank_is_refused_on_every_rank_before_a_forward(on_neuron, monkeypatch):
    """Both ranks refuse the step after the same collectives; rank 1 has no oversized sample."""
    outcomes, calls = _schedule_on_dp_ranks(monkeypatch, _fsdp_schedule_args(), _OVERSIZED_ON_RANK_0)
    assert all(isinstance(outcome, ValueError) for outcome in outcomes), outcomes
    for outcome in outcomes:
        assert "refused on every rank before the forwards" in str(outcome)
        assert "FSDP's compiled log-prob op runs one padded length" in str(outcome)
    assert "samples of [2049] tokens, 2049 in all, padded to 4096 rows" in str(outcomes[0])
    assert "this rank: none" in str(outcomes[1])
    assert calls[0] == calls[1], calls


@pytest.mark.parametrize(
    "overrides,dynamic_shapes,opted_in,rank_lengths",
    [
        (dict(), False, True, [[2048, 1000], [1500, 1500]]),  # every microbatch within the pad
        (dict(entropy_coef=0.01), False, True, _OVERSIZED_ON_RANK_0),  # the eager path compiles no fixed length
        (dict(), True, False, _OVERSIZED_ON_RANK_0),  # PackedSlices, as on CUDA
        (dict(), False, False, _OVERSIZED_ON_RANK_0),  # PackedSlices: the platform has not opted FSDP in
    ],
    ids=["within-the-pad", "entropy-coef", "dynamic-shapes", "fixed-shapes-no-opt-in"],
)
def test_no_rank_refuses_a_schedule_the_loss_accepts(monkeypatch, overrides, dynamic_shapes, opted_in, rank_lengths):
    monkeypatch.setattr(response_layout.platforms.current_platform, "dynamic_shapes", dynamic_shapes)
    monkeypatch.setattr(response_layout.platforms.current_platform, "fsdp_padded_rows", opted_in)
    outcomes, calls = _schedule_on_dp_ranks(monkeypatch, _fsdp_schedule_args(**overrides), rank_lengths)
    assert outcomes[0] == outcomes[1] == [2], outcomes
    if not opted_in:
        assert calls == [1, 1]  # the DP-wide count alone, as before the fixed-shape rounds


_RECOMPILE_PROBE = """
import torch
from miles import platforms

platforms.current_platform.dynamic_shapes = False
platforms.current_platform.compile_backend = "eager"
from miles.backends.training_utils.loss.hub.row_log_prob import RowLogProb

def step(rows):
    logits = torch.randn(rows, 64).to(torch.bfloat16).requires_grad_(True)
    targets = torch.randint(0, 64, (rows,))
    log_probs, _ = RowLogProb.apply(logits, targets, 1.0, False)
    log_probs.sum().backward()

lengths = [128 * k for k in range(1, int(__import__("sys").argv[1]) + 1)]
for rows in lengths:
    step(rows)
print("ok", len(lengths))
"""


@pytest.mark.parametrize("lengths,fails", [(1, False), (8, False), (9, True)])
def test_the_compiled_log_prob_op_fails_past_the_recompile_limit(lengths, fails):
    """Why one padded length: the ninth length fails the step (torch._dynamo's recompile limit, 8 in torch 2.14)."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", _RECOMPILE_PROBE, str(lengths)], capture_output=True, text=True, timeout=600
    )
    if fails:
        assert result.returncode != 0 and "Hard failure due to fullgraph=True" in result.stderr, result.stderr[-2000:]
    else:
        assert result.returncode == 0 and f"ok {lengths}" in result.stdout, result.stderr[-2000:]
