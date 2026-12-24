"""Snapshot-based regression tests for loss functions.

Verifies that loss function outputs are bitwise identical to saved snapshots.
Use --snapshot to capture known-good outputs, --compare to validate against them.

Usage:
    # Capture snapshots from current code
    python -m pytest tests/fast/backends/training_utils/loss/test_loss_snapshot.py --snapshot -v

    # Validate current code against saved snapshots
    python -m pytest tests/fast/backends/training_utils/loss/test_loss_snapshot.py --compare -v
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci

from miles.backends.training_utils.loss.hub.corrections import icepop_function, vanilla_tis_function
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy, get_values
from miles.backends.training_utils.loss.hub.losses import policy_loss_function, sft_loss_function, value_loss_function
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns, loss_function

from .loss_test_utils import (
    args_from_dict,
    assert_outputs_equal,
    deep_clone,
    ensure_snapshot_dir,
    load_snapshot,
    make_args,
    make_batch,
    make_inputs,
    make_parallel_state,
    make_rollout_data,
    save_snapshot,
)

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["algorithm", "precision"])

SNAPSHOT_DIR = Path(__file__).parent / "loss_snapshots"
VOCAB_SIZE = 128
SEED = 42

# ---------------------------------------------------------------------------
# Test configurations: (name, args_overrides, batch_size, prompt_lens, response_lens)
# ---------------------------------------------------------------------------

CONFIGS = [
    ("grpo_b3", dict(advantage_estimator="grpo", loss_type="policy_loss"), 3, [20, 64, 40], [10, 48, 32]),
    (
        "grpo_tis_b3",
        dict(advantage_estimator="grpo", loss_type="policy_loss", use_tis=True, get_mismatch_metrics=True),
        3,
        [20, 64, 40],
        [10, 48, 32],
    ),
    ("gspo_b1", dict(advantage_estimator="gspo", loss_type="policy_loss"), 1, [32], [16]),
    (
        "reinforce_pp_baseline_b2",
        dict(advantage_estimator="reinforce_plus_plus_baseline", loss_type="policy_loss"),
        2,
        [50, 80],
        [30, 60],
    ),
    ("value_loss_b2", dict(advantage_estimator="grpo", loss_type="value_loss"), 2, [30, 50], [15, 35]),
    ("sft_loss_b2", dict(advantage_estimator="grpo", loss_type="sft_loss"), 2, [64, 128], [32, 64]),
    (
        "grpo_kl_loss_b2",
        dict(advantage_estimator="grpo", loss_type="policy_loss", use_kl_loss=True, kl_loss_coef=0.1),
        2,
        [40, 60],
        [20, 40],
    ),
    # chunked non-true-on-policy path (fused vocab-parallel CE)
    (
        "grpo_chunked_temp_b2",
        dict(
            advantage_estimator="grpo",
            loss_type="policy_loss",
            true_on_policy_mode=False,
            log_probs_chunk_size=8,
            rollout_temperature=0.7,
        ),
        2,
        [40, 60],
        [20, 40],
    ),
    (
        "sft_chunked_b2",
        dict(loss_type="sft_loss", true_on_policy_mode=False, log_probs_chunk_size=8),
        2,
        [64, 128],
        [32, 64],
    ),
    # bshd format (padded sequences)
    (
        "grpo_bshd_b3",
        dict(advantage_estimator="grpo", loss_type="policy_loss", qkv_format="bshd"),
        3,
        [20, 64, 40],
        [10, 48, 32],
    ),
    ("sft_bshd_b2", dict(advantage_estimator="grpo", loss_type="sft_loss", qkv_format="bshd"), 2, [64, 128], [32, 64]),
    (
        "value_bshd_b2",
        dict(advantage_estimator="grpo", loss_type="value_loss", qkv_format="bshd"),
        2,
        [30, 50],
        [15, 35],
    ),
]

# ---------------------------------------------------------------------------
# pytest hooks & fixtures
# ---------------------------------------------------------------------------


# The non-true-on-policy configs reach collectives (fused CE); give them a 1-rank group.
@pytest.fixture(scope="module", autouse=True)
def process_group(tmp_path_factory):
    if dist.is_initialized():
        yield
        return

    rendezvous = tmp_path_factory.mktemp("loss-snapshot") / "process-group"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.fixture
def mode(request):
    snapshot = request.config.getoption("--snapshot", default=False)
    compare = request.config.getoption("--compare", default=False)
    assert not (snapshot and compare), "Cannot use --snapshot and --compare together"
    if snapshot:
        return "snapshot"
    # Default to compare mode (CI runs `pytest tests/fast` without flags)
    return "compare"


# ---------------------------------------------------------------------------
# Runners: call each function and collect outputs
# ---------------------------------------------------------------------------


def _get_sum_of_sample_mean(batch, args, parallel_state):
    from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean

    return get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.backend.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens", None),
    )


def run_compute_advantages_and_returns(args, parallel_state, inputs):
    rollout_data = make_rollout_data(inputs)
    compute_advantages_and_returns(args, rollout_data)
    return {"advantages": rollout_data["advantages"], "returns": rollout_data["returns"]}


def run_mismatch_helpers(args, inputs):
    total_response = sum(inputs["response_lens"])
    pg_loss = torch.randn(total_response, generator=torch.Generator().manual_seed(SEED + 1))
    # the helpers reweight pg_loss only under --use-tis; the snapshots record the reweighted loss
    tis_args = copy.copy(args)
    tis_args.use_tis = True

    def _call(fn):
        return fn(
            args=tis_args,
            pg_loss=pg_loss.clone(),
            train_log_probs=deep_clone(inputs["log_probs"]),
            rollout_log_probs=deep_clone(inputs["rollout_log_probs"]),
            loss_masks=deep_clone(inputs["loss_masks"]),
        )

    return {"vanilla_tis": _call(vanilla_tis_function), "icepop": _call(icepop_function)}


def run_get_log_probs_and_entropy(args, parallel_state, inputs):
    return get_log_probs_and_entropy(
        deep_clone(inputs["policy_logits"]),
        args=args,
        unconcat_tokens=deep_clone(inputs["unconcat_tokens"]),
        total_lengths=list(inputs["total_lens"]),
        response_lengths=list(inputs["response_lens"]),
        with_entropy=True,
        max_seq_lens=inputs.get("max_seq_lens"),
    )


def run_get_values(args, parallel_state, inputs):
    return get_values(
        deep_clone(inputs["value_logits"]),
        args=args,
        unconcat_tokens=deep_clone(inputs["unconcat_tokens"]),
        total_lengths=list(inputs["total_lens"]),
        response_lengths=list(inputs["response_lens"]),
        max_seq_lens=inputs.get("max_seq_lens"),
    )


def run_loss_fn(args, parallel_state, inputs):
    loss_type = args.loss_type
    batch = make_batch(inputs, loss_type)
    logits = deep_clone(inputs["policy_logits"] if loss_type != "value_loss" else inputs["value_logits"])
    logits.requires_grad_(True)
    som = _get_sum_of_sample_mean(batch, args, parallel_state)
    fn = {"policy_loss": policy_loss_function, "value_loss": value_loss_function, "sft_loss": sft_loss_function}[
        loss_type
    ]
    loss, metrics = fn(args, batch, logits, som)
    loss.backward()
    result = {"loss": loss.detach(), "metrics": {k: v.detach() for k, v in metrics.items()}}
    result["logits_grad"] = logits.grad.clone()
    return result


def run_loss_function_dispatcher(args, parallel_state, inputs):
    loss_type = args.loss_type
    batch = make_batch(inputs, loss_type)
    logits = deep_clone(inputs["policy_logits"] if loss_type != "value_loss" else inputs["value_logits"])
    logits.requires_grad_(True)
    loss, normalizer, log_dict = loss_function(args, batch, 1, logits)
    loss.backward()
    result = {
        "loss": loss.detach(),
        "normalizer": normalizer.detach() if isinstance(normalizer, torch.Tensor) else normalizer,
        "log_dict_keys": log_dict["keys"],
        "log_dict_values": log_dict["values"].detach(),
        "logits_grad": logits.grad.clone(),
    }
    return result


def run_all(args, parallel_state, inputs):
    outputs = {}
    outputs["compute_advantages_and_returns"] = run_compute_advantages_and_returns(args, parallel_state, inputs)
    outputs["mismatch_helpers"] = run_mismatch_helpers(args, inputs)
    outputs["get_log_probs_and_entropy"] = run_get_log_probs_and_entropy(args, parallel_state, inputs)
    outputs["get_values"] = run_get_values(args, parallel_state, inputs)
    outputs["loss_fn"] = run_loss_fn(args, parallel_state, inputs)
    outputs["loss_function_dispatcher"] = run_loss_function_dispatcher(args, parallel_state, inputs)
    return outputs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", CONFIGS, ids=[c[0] for c in CONFIGS])
class TestLossSnapshot:

    def _snapshot_path(self, config):
        return SNAPSHOT_DIR / f"{config[0]}.pt"

    def _build(self, config):
        name, args_overrides, batch_size, prompt_lens, response_lens = config
        args = make_args(global_batch_size=batch_size, **args_overrides)
        parallel_state = make_parallel_state()
        inputs = make_inputs(
            seed=SEED,
            batch_size=batch_size,
            prompt_lens=prompt_lens,
            response_lens=response_lens,
            vocab_size=VOCAB_SIZE,
            args=args,
        )
        return args, parallel_state, inputs

    def test_loss_snapshot(self, config, mode):
        args, parallel_state, inputs = self._build(config)

        if mode == "snapshot":
            path = self._snapshot_path(config)
            outputs = run_all(args, parallel_state, inputs)
            save_snapshot(path, inputs, outputs)

        elif mode == "compare":
            snapshot_dir = ensure_snapshot_dir(SNAPSHOT_DIR)
            path = snapshot_dir / f"{config[0]}.pt"
            assert path.exists(), f"Snapshot not found: {path}"
            saved_inputs, saved_outputs = load_snapshot(path)
            saved_args = args_from_dict(saved_inputs["args_dict"])
            outputs = run_all(saved_args, parallel_state, saved_inputs)
            assert_outputs_equal(outputs, saved_outputs)
