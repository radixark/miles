"""CPU checks for the Future-KL scan, detached PPO hook and packed context-parallel layout."""

import argparse
import math
import random
from dataclasses import asdict, replace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn
import yaml
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_batch, make_inputs

from miles.backends.training_utils.data.context_parallel import (
    get_sum_of_sample_mean,
    slice_log_prob_with_cp,
    slice_with_cp,
)
from miles.backends.training_utils.loss.hub import losses
from miles.backends.training_utils.loss.hub.fipo import (
    FIPO_DEFAULT_GAMMA,
    FIPO_VALID_KL_MODES,
    FipoConfig,
    compute_discounted_future_kl,
    compute_fipo_influence,
    compute_fipo_influence_per_sample,
    compute_fipo_token_kl,
    half_life_to_gamma,
    validate_fipo_args,
)
from miles.backends.training_utils.loss.hub.math_utils import compute_approx_kl, compute_policy_loss
from miles.backends.training_utils.loss.objective import count_loss_tokens, loss_function
from miles.backends.training_utils.parallel import GroupInfo, get_parallel_state
from miles.utils.args.configs.algo import AlgoConfig

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_METRICS = {
    "fipo_future_kl",
    "fipo_influence_weight",
    "fipo_clipfrac",
    "fipo_safety_keep_ratio",
    "fipo_participating_frac",
}


@pytest.fixture(scope="module", autouse=True)
def _eager_cpu():
    # Keep tiny matrix products single-threaded and avoid compiling the shared PPO helpers for every shape.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.compiler.set_stance("force_eager"):
            yield
    finally:
        torch.set_num_threads(previous)


def _matrix_reference(delta, active, participating, gamma):
    indices = torch.arange(delta.size(-1))
    distance = indices[None, :] - indices[:, None]
    decay = torch.pow(torch.tensor(gamma, dtype=torch.float64), distance.clamp_min(0)).triu()
    suffix = torch.where(active & participating, delta.double(), 0.0) @ decay.T
    return torch.where(active, suffix, 0.0)


@pytest.mark.parametrize("length", [1, 2, 7, 127, 128, 129, 257])
@pytest.mark.parametrize("batched", [False, True])
def test_scan_matches_dense_triangle(length, batched):
    generator = torch.Generator().manual_seed(length)
    shape = (3, length) if batched else (length,)
    delta = torch.randn(shape, dtype=torch.float64, generator=generator)
    mask = torch.rand(shape, generator=generator) > 0.25
    participation = torch.rand(shape, generator=generator) > 0.2
    for gamma in (0.0, FIPO_DEFAULT_GAMMA, 1.0):
        expected = _matrix_reference(delta, mask, participation, gamma)
        for chunk in (1, 3, 16, 128, 512):
            actual = compute_discounted_future_kl(delta, mask, gamma, participation, chunk)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("length", [4096, 8192])
def test_long_scan_is_independent_of_block_width(length):
    generator = torch.Generator().manual_seed(42)
    delta = torch.randn(length, dtype=torch.float64, generator=generator)
    mask = torch.rand(length, generator=generator) > 0.1
    expected = []
    carry = 0.0
    for value, active in reversed(list(zip(delta.tolist(), mask.tolist(), strict=True))):
        carry = (value if active else 0.0) + FIPO_DEFAULT_GAMMA * carry
        expected.append(carry if active else 0.0)
    reference = torch.tensor(expected[::-1], dtype=torch.float64)
    integers = delta.round().masked_fill(~mask, 0)
    exact = integers.flip(0).cumsum(0).flip(0).masked_fill(~mask, 0)
    for width in (17, 128, 512):
        actual = compute_discounted_future_kl(delta, mask, FIPO_DEFAULT_GAMMA, chunk_size=width)
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
        assert torch.equal(compute_discounted_future_kl(integers, mask, 1, chunk_size=width), exact)


@pytest.mark.parametrize("inactive,excluded", [(100, 200), (math.nan, math.inf), (-math.inf, math.nan)])
def test_gaps_advance_time_and_exclusions_do_not_reset_the_carry(inactive, excluded):
    delta = torch.tensor([1.0, inactive, excluded, 8.0])
    active = torch.tensor([1, 0, 1, 1])
    participating = torch.tensor([1, 1, 0, 1])
    for gamma, expected in [(0, [1, 0, 0, 8]), (0.5, [2, 0, 4, 8]), (1, [9, 0, 8, 8])]:
        actual = compute_discounted_future_kl(delta, active, gamma, participating, chunk_size=2)
        assert actual.tolist() == expected


@pytest.mark.parametrize("mode", FIPO_VALID_KL_MODES)
def test_estimator_sign_and_on_policy_identity(mode):
    ratio = torch.tensor([-20.0, -1.5, 0.0, 0.5, 20.0])
    old = torch.zeros_like(ratio)
    actual = compute_fipo_token_kl(ratio, mode)
    torch.testing.assert_close(actual, compute_approx_kl(ratio, old, mode))
    if mode == "k1":
        assert torch.equal(actual, ratio)
    else:
        assert (actual >= 0).all()
    weight, stats = compute_fipo_influence(ratio, ratio, old, torch.ones_like(old), FipoConfig(kl_mode=mode))
    assert not stats["future_kl"].any()
    assert (weight == 1).all()


def test_k3_preserves_small_positive_divergence():
    delta = torch.tensor([1e-5, -1e-5])
    expected = (-delta.double()).expm1() + delta.double()
    torch.testing.assert_close(compute_fipo_token_kl(delta, "k3"), expected.float(), atol=0, rtol=0.01)


def _influence(log_ratio, advantages, config, eps_clip_c=None):
    lp = torch.tensor(log_ratio, dtype=torch.float64, requires_grad=True)
    return compute_fipo_influence(
        lp, torch.zeros_like(lp), torch.tensor(advantages), torch.ones_like(lp), config, eps_clip_c=eps_clip_c
    )


@pytest.mark.parametrize(
    "low,high,expected",
    [
        (1.0, 1.2, [1, 1.2]),
        (0.8, 1.2, [0.8, 1.2]),
        (None, None, [0.5, 2]),
        (None, 1.3, [0.5, 1.3]),
        (0.9, None, [0.9, 2]),
    ],
)
def test_range_clipping(low, high, expected):
    config = FipoConfig(gamma=0, clip_low=low, clip_high=high)
    weight, stats = _influence([-math.log(2), math.log(2)], [1, 1], config)
    assert weight.tolist() == pytest.approx(expected)
    assert stats["clipped"].tolist() == [low is not None, high is not None]


def test_safety_cap_is_asymmetric_and_applies_after_clipping():
    config = FipoConfig(gamma=0)
    ratios = [math.log(3)] * 2
    weight, stats = _influence(ratios, [-1, 1], config)
    assert weight.tolist() == [1, 1.2]
    assert stats["safety_triggered"].tolist() == [True, False]
    disabled, _ = _influence(ratios, [-1, 1], replace(config, safety_threshold=None))
    assert disabled.tolist() == [1.2, 1.2]
    # A later negative shift can attenuate even a high-ratio token.
    low, _ = _influence([math.log(3), -5], [-1, 1], FipoConfig(gamma=1, clip_low=None))
    assert low[0] == 0.8


def test_dual_clip_excludes_only_the_outlier_from_future_kl():
    config = FipoConfig(gamma=0.5)
    values = [0.0, 2.0, 0.5]
    _, stats = _influence(values, [1, -1, 1], config, eps_clip_c=3)
    assert stats["participating"].tolist() == [True, False, True]
    assert stats["future_kl"].tolist() == [0.125, 0.25, 0.5]
    for cfg, limit in [(config, None), (replace(config, dual_clip_participation_mask=False), 3)]:
        _, stats = _influence(values, [1, -1, 1], cfg, eps_clip_c=limit)
        assert stats["future_kl"].tolist() == [1.125, 2.25, 0.5]


def test_thresholds_are_inclusive_and_precede_estimator_clamping():
    for threshold in (3, 1e10):
        limit = math.log(threshold)
        _, stats = _influence(
            [limit, limit + 1], [-1, -1], FipoConfig(safety_threshold=threshold), eps_clip_c=threshold
        )
        assert stats["participating"].tolist() == [True, False]
        assert stats["safety_triggered"].tolist() == [False, True]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("mode", FIPO_VALID_KL_MODES)
def test_extremes_and_nonfinite_rows_under_autocast(dtype, mode):
    config = FipoConfig(gamma=0, alpha=10, kl_mode=mode, max_future_kl=100, clip_low=None, clip_high=None)
    lp = torch.tensor([[1e4, -1e4, math.nan, math.inf, -math.inf]] * 2, dtype=dtype, requires_grad=True)
    mask = torch.tensor([[1] * 5, [0] * 5])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        weight, stats = compute_fipo_influence(lp, torch.zeros_like(lp), lp, mask, config)
    assert weight.dtype == dtype and not weight.requires_grad
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert stats["influence_weight"].dtype == stats["future_kl"].dtype == compute_dtype
    expected = torch.tensor([[20, -20, 0, 0, 0], [0] * 5], dtype=compute_dtype)
    torch.testing.assert_close(stats["future_kl"], compute_fipo_token_kl(expected, mode))
    assert torch.isfinite(weight).all() and (weight[1] == 1).all()
    ceiling = 0.5 * math.log(min(torch.finfo(dtype).max, torch.finfo(compute_dtype).max))
    assert weight[0, 0].item() == pytest.approx(math.exp(min(100, ceiling)), rel=0.005)
    assert all(torch.isfinite(v).all() and not v.requires_grad for v in stats.values())
    assert not stats["clipped"].any()


def test_finite_python_limits_above_compute_range():
    config = FipoConfig(alpha=1e100, gamma=0, max_future_kl=1e100, clip_high=1e100)
    lp = torch.tensor([-1, 0, 1], dtype=torch.float16)
    weight, stats = compute_fipo_influence(lp, torch.zeros_like(lp), lp, torch.ones_like(lp), config)
    assert weight[1] == 1 and torch.isfinite(weight).all()
    assert torch.isfinite(stats["influence_weight"]).all()


@pytest.mark.parametrize("shape", [(0,), (0, 4), (3, 0)])
def test_empty_responses(shape):
    x = torch.empty(shape)
    weight, stats = compute_fipo_influence(x, x, x, x, FipoConfig())
    assert weight.shape == shape and all(t.shape == shape for t in stats.values())


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_empty_microbatch_preserves_device_and_dtype(device):
    flat, stats = compute_fipo_influence_per_sample([], [], [], [], FipoConfig(), device=device, dtype=torch.float64)
    assert flat.dtype == stats["future_kl"].dtype == torch.float64
    assert flat.shape == (0,) and flat.device.type == device
    assert set(stats) == {"future_kl", "influence_weight", "participating", "safety_triggered", "clipped"}
    assert all(t.device == flat.device and t.shape == flat.shape for t in stats.values())


def test_seeded_random_configs():
    rng = random.Random(23)
    gen = torch.Generator().manual_seed(23)
    for _ in range(25):
        shape = (rng.randint(1, 5), rng.randint(1, 99))
        dtype = rng.choice(_DTYPES)
        config = FipoConfig(
            gamma=rng.choice([0, 1, rng.random()]),
            alpha=rng.uniform(0, 2),
            kl_mode=rng.choice(FIPO_VALID_KL_MODES),
            clip_low=rng.choice([None, 0.75, 1.0]),
            clip_high=rng.choice([None, 1.3]),
            safety_threshold=rng.choice([None, 1.5]),
            dual_clip_participation_mask=rng.choice([True, False]),
            chunk_size=rng.randint(1, 40),
        )
        lp, old, adv = [torch.randn(shape, generator=gen, dtype=dtype, requires_grad=True) for _ in range(3)]
        mask = torch.rand(shape, generator=gen) > 0.2
        weight, stats = compute_fipo_influence(lp, old, adv, mask, config, eps_clip_c=2)
        assert torch.isfinite(weight).all() and not weight.requires_grad
        assert all(not t.requires_grad and torch.isfinite(t).all() for t in stats.values())
        assert torch.equal(torch.autograd.grad((weight * lp).sum(), lp)[0], weight)
        assert (weight[~mask] == 1).all()
        diff = lp.detach().double() - old.detach().double()
        participating = mask & (diff.exp() <= 2) if config.dual_clip_participation_mask else mask
        assert torch.equal(stats["participating"], participating)
        expected = _matrix_reference(compute_fipo_token_kl(diff, config.kl_mode), mask, participating, config.gamma)
        torch.testing.assert_close(stats["future_kl"].double(), expected, rtol=2e-5, atol=2e-5)
        if config.clip_low is not None:
            assert (weight >= config.clip_low).all()
        if config.clip_high is not None:
            assert (weight <= config.clip_high).all()
        capped = weight[stats["safety_triggered"]]
        assert ((capped >= config.safety_min_weight) & (capped <= 1)).all()


def _args(**overrides):
    defaults = {f"fipo_{k}": v for k, v in asdict(FipoConfig()).items()}
    defaults.update(loss_type="fipo_loss", entropy_coef=0.0, observe_training_entropy=False, global_batch_size=2)
    return make_args(**(defaults | overrides))


def _inputs(args, responses=(9, 2), prompts=(7, 7)):
    inputs = make_inputs(
        seed=37,
        batch_size=len(responses),
        prompt_lens=list(prompts),
        response_lens=list(responses),
        vocab_size=5,
        args=args,
    )
    batch = make_batch(inputs, args.loss_type)
    if responses[0] > 3:
        batch["loss_masks"][0][2] = 0
    return batch, inputs["policy_logits"]


def _reducer(args, batch):
    return get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.backend.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens"),
    )


def _run(args, batch, logits):
    logits = logits.detach().clone().requires_grad_()
    loss, metrics = losses.get_loss_function(args)(args, batch, logits, _reducer(args, batch))
    loss.backward()
    return loss.detach(), metrics, logits.grad


@pytest.mark.parametrize("qkv_format", ["thd", "bshd"])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("rollout_baseline", [False, True])
def test_alpha_zero_is_bit_exact_with_policy_loss(native_single_rank, qkv_format, per_token, rollout_baseline):
    options = dict(
        qkv_format=qkv_format,
        calculate_per_token_loss=per_token,
        use_rollout_logprobs=rollout_baseline,
        use_tis=True,
        get_mismatch_metrics=True,
        use_opsm=True,
        use_kl_loss=True,
        use_unbiased_kl=True,
        kl_loss_coef=0.1,
        entropy_coef=0.02,
        observe_training_entropy=True,
        eps_clip_c=3.0,
    )
    args = _args(fipo_alpha=0, **options)
    assert losses.get_loss_function(args) is losses.fipo_loss_function
    batch, logits = _inputs(args)
    baseline = make_args(**options)
    loss, metrics, grad = _run(args, batch, logits)
    expected, reference, expected_grad = _run(baseline, batch, logits)
    assert torch.equal(loss, expected) and torch.equal(grad, expected_grad)
    assert metrics.keys() - reference.keys() == _METRICS
    assert {
        "loss",
        "pg_loss",
        "pg_clipfrac",
        "ppo_kl",
        "entropy_loss",
        "kl_loss",
        "ess_ratio",
        "tis",
        "ois",
        "opsm_clipfrac",
    } <= reference.keys()
    for key, value in reference.items():
        assert torch.equal(metrics[key], value), key
    assert metrics["fipo_influence_weight"] == (10 if per_token else 2)
    weights, _ = _influence([10.0, -20, 0], [-1, 1, 0], FipoConfig(alpha=0))
    assert (weights == 1).all()


@pytest.mark.parametrize("qkv_format", ["thd", "bshd"])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("megatron", [False, True])
def test_dispatch_and_scaling(native_single_rank, qkv_format, per_token, megatron):
    args = _args(
        qkv_format=qkv_format,
        calculate_per_token_loss=per_token,
        use_rollout_logprobs=True,
        use_tis=True,
        get_mismatch_metrics=True,
        use_opsm=True,
        use_kl_loss=True,
        use_unbiased_kl=True,
        kl_loss_coef=0.05,
        observe_training_entropy=True,
        entropy_coef=0.01,
    )
    batch, logits = _inputs(args)
    base, metrics, grad = _run(args, batch, logits)
    tokens = count_loss_tokens(batch["loss_masks"])
    logits.requires_grad_()
    loss, normalizer, log = loss_function(
        args, batch, num_microbatches=3, logits=logits, apply_megatron_loss_scaling=megatron, num_step_tokens=tokens
    )
    loss.backward()
    if per_token:
        scale = 1 if megatron else 1 / tokens
    else:
        scale = (3 if megatron else 1) / args.backend.global_batch_size
    assert normalizer == (tokens if per_token else 1)
    torch.testing.assert_close(loss, base * scale)
    torch.testing.assert_close(logits.grad, grad * scale)
    assert _METRICS <= set(log["keys"])
    assert torch.isfinite(log["values"]).all()
    for key, value in zip(log["keys"], log["values"][1:], strict=True):
        torch.testing.assert_close(value, metrics[key])


def test_dual_clip_ppo_and_signed_safety_interact(native_single_rank):
    args = _args(eps_clip_c=3.0, fipo_gamma=0.5)
    batch, logits = _inputs(args, (3,), (1,))
    logits.zero_()
    # The excluded middle token is dual-clipped by PPO, and its own future boost is capped at one.
    log_ratio = torch.tensor([0.0, 2.0, 0.5])
    batch["log_probs"] = [-math.log(5) - log_ratio]
    batch["advantages"] = [torch.tensor([1.0, -1.0, 1.0])]
    loss, stats, grad = _run(args, batch, logits)
    assert loss.item() == pytest.approx((-math.exp(0.125) + 3 - 1.2 * 1.2) / 3)
    assert stats["fipo_participating_frac"].item() == pytest.approx(2 / 3)
    assert stats["fipo_safety_keep_ratio"].item() == pytest.approx(2 / 3)
    assert not grad[0, 1].any()


@pytest.mark.parametrize("mode", ["k2", "k3"])
def test_estimator_in_policy_loss_with_extreme_ratios(native_single_rank, mode):
    args = _args(fipo_kl_mode=mode, fipo_gamma=0)
    batch, logits = _inputs(args, (3,), (1,))
    logits.zero_()
    logits[0, 0, batch["unconcat_tokens"][0][1]] = -1e4
    batch["log_probs"] = [torch.tensor([-1.0, -math.log(5) - 0.1, -1e4])]
    batch["advantages"] = [torch.ones(3)]
    loss, metrics, grad = _run(args, batch, logits)
    shifts = torch.tensor([-20.0, 0.1, 20.0], dtype=torch.float64)
    signal = shifts.square() / 2 if mode == "k2" else (-shifts).expm1() + shifts
    weights = signal.clamp_max(math.log(1.2)).exp()
    expected = -(weights * shifts.exp().clamp_max(1.2)).mean()
    assert loss.item() == pytest.approx(expected.item())
    assert metrics["fipo_future_kl"].item() == pytest.approx(signal.mean().item())
    assert metrics["fipo_influence_weight"].item() == pytest.approx(weights.mean().item())
    assert torch.isfinite(grad).all() and grad[0, 1].any()


def test_stop_gradient_against_frozen_weight_finite_differences(native_single_rank):
    args = _args(fipo_clip_low=None, fipo_clip_high=None)
    batch, logits = _inputs(args, (3,), (1,))
    logits = logits.double()
    targets = batch["unconcat_tokens"][0][1:]

    def scores(x):
        return x[0, :-1].log_softmax(-1).gather(1, targets[:, None]).flatten()

    old = scores(logits) - torch.tensor([0.02, -0.03, 0.09], dtype=torch.float64)
    adv = torch.tensor([0.5, 1.0, -1.0], dtype=torch.float64)
    batch.update(log_probs=[old], advantages=[adv])
    weight, _ = compute_fipo_influence(scores(logits), old, adv, torch.ones_like(adv), FipoConfig.from_args(args))
    assert not weight.requires_grad and (weight != 1).all()

    def frozen_loss(x):
        pg, _ = compute_policy_loss(old - scores(x), adv, args.eps_clip, args.eps_clip_high)
        return (weight * pg).mean()

    loss, _, grad = _run(args, batch, logits)
    logits.requires_grad_()
    expected = frozen_loss(logits)
    assert torch.equal(loss, expected)
    assert torch.equal(grad, torch.autograd.grad(expected, logits)[0])
    # Miles computes the PPO exponential in float32 even for double logits.
    assert torch.autograd.gradcheck(frozen_loss, (logits,), eps=1e-3, atol=5e-5, rtol=1e-3)


def test_no_cross_sample_influence_or_gradient(native_single_rank):
    args = _args(qkv_format="bshd")
    batch, logits = _inputs(args, (9, 5))
    batch["advantages"][1].zero_()

    def evaluate():
        lp = [
            row[6 : 6 + n].log_softmax(-1).gather(1, tokens[-n:, None]).flatten()
            for row, tokens, n in zip(logits, batch["unconcat_tokens"], batch["response_lengths"], strict=True)
        ]
        w, stats = compute_fipo_influence_per_sample(
            lp, batch["log_probs"], batch["advantages"], batch["loss_masks"], FipoConfig()
        )
        loss, _, grad = _run(args, batch, logits)
        assert not grad[1].any() and grad[0].any()
        return w[:9], stats["future_kl"][:9], loss, grad[0]

    original = evaluate()
    logits[1].mul_(-20)
    batch["log_probs"][1].fill_(-40)
    for before, after in zip(original, evaluate(), strict=True):
        assert torch.equal(before, after)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_nonfinite_old_scores_and_advantages_in_loss(native_single_rank, dtype):
    args = _args(fipo_clip_low=None, fipo_clip_high=None, fipo_max_future_kl=100, fipo_alpha=10, eps_clip_c=3)
    batch, logits = _inputs(args, (8, 8), (2, 2))
    batch.pop("rollout_log_probs")
    invalid = [math.nan, math.inf, -math.inf]
    batch["log_probs"] = [torch.tensor([*invalid, -1e4, 1e4, -2, -2, -2], dtype=dtype) for _ in range(2)]
    batch["advantages"] = [torch.tensor([1, -1, 1, 1, 1, *invalid], dtype=dtype) for _ in range(2)]
    batch["loss_masks"][0].fill_(1)
    batch["loss_masks"][1].zero_()
    loss, metrics, grad = _run(args, batch, logits.to(dtype))
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    assert all(torch.isfinite(v) for v in metrics.values())
    batch["loss_masks"][0].zero_()
    loss, metrics, grad = _run(args, batch, logits.to(dtype))
    assert loss == 0 and not grad.any() and all(v == 0 for v in metrics.values())


def _shard_responses(batch, values, qkv_format):
    totals, responses = batch["total_lengths"], batch["response_lengths"]
    limits = batch.get("max_seq_lens", [None] * len(totals))
    return [
        slice_log_prob_with_cp(x, total, length, qkv_format, limit)
        for x, total, length, limit in zip(values, totals, responses, limits, strict=True)
    ]


def _shard_logits(batch, logits, qkv_format):
    totals = batch["total_lengths"]
    limits = batch.get("max_seq_lens", [None] * len(totals))
    rows = logits[0].split(totals) if qkv_format == "thd" else logits.unbind()
    chunks = [slice_with_cp(row, 0, qkv_format, limit) for row, limit in zip(rows, limits, strict=True)]
    return torch.cat(chunks).unsqueeze(0) if qkv_format == "thd" else torch.stack(chunks)


def _dispatch(args, batch, logits):
    x = logits.detach().clone().requires_grad_()
    loss, _, log = loss_function(args, batch, num_microbatches=1, logits=x)
    loss.backward()
    metrics = dict(zip(log["keys"], log["values"][1:], strict=True))
    return loss.detach(), metrics, x.grad


def test_recompute_preserves_loss_metrics_and_gradients(native_single_rank):
    batch, logits = _inputs(_args())
    expected = _dispatch(_args(), batch, logits)
    actual = _dispatch(_args(recompute_loss_function=True), batch, logits)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_allgather_cp_matches_single_rank_with_zero_probabilities(native_single_rank, monkeypatch):
    args = _args()
    batch, logits = _inputs(args, (7,), (5,))
    batch.pop("rollout_log_probs")
    batch["loss_masks"][0].fill_(1)
    batch["log_probs"][0][1] = -math.inf
    targets = batch["unconcat_tokens"][0][-7:]
    logits[0, 8, targets[4]] = -math.inf
    expected, metrics, grad = _dispatch(args, batch, logits)
    assert torch.isfinite(expected) and torch.isfinite(grad).all()

    # Reconstruct the differentiable score collective from both contiguous rank contributions.
    args = _args(allgather_cp=True)
    state = get_parallel_state()
    logits.requires_grad_()
    scores = []
    monkeypatch.setattr(dist.nn, "all_reduce", lambda tensor, group: scores.append(tensor) or tensor)
    shards = []
    for rank, chunk in enumerate(logits.chunk(2, dim=1)):
        state.cp = GroupInfo(rank=rank, size=2, group=None)
        local = batch | {key: _shard_responses(batch, batch[key], "thd") for key in ("log_probs", "advantages")}
        shards.append((state.cp, local, chunk))
        losses.get_log_probs_and_entropy(
            chunk, args=args, unconcat_tokens=batch["unconcat_tokens"], total_lengths=[12], response_lengths=[7]
        )
    full_scores = sum(scores)
    full = torch.stack([full_scores.detach(), batch["log_probs"][0], batch["advantages"][0]], dim=-1)
    assert full[4, 0] == full[1, 1] == -math.inf
    # Check the actual zigzag contributions against the full response supplied to each rank.
    parts = []

    def all_reduce(tensor, group):
        if tensor.ndim == 1:
            return full_scores
        parts.append(tensor)
        return full

    monkeypatch.setattr(dist.nn, "all_reduce", all_reduce)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)  # ESS only
    results = []
    for cp, local, chunk in shards:
        state.cp = cp
        loss, _, log = loss_function(args, local, num_microbatches=1, logits=chunk)
        results.append((loss, dict(zip(log["keys"], log["values"][1:], strict=True))))
    torch.testing.assert_close(sum(parts), full, atol=0, rtol=0)
    total = sum(loss for loss, _ in results)
    total.backward()
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(logits.grad, grad)
    for key in _METRICS:
        torch.testing.assert_close(sum(values[key] for _, values in results), metrics[key])


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("qkv_format", ["thd", "bshd"])
def test_zigzag_empty_rank_and_cp_additivity(native_single_rank, monkeypatch, size, qkv_format):
    # Binary fractions make the sums exact despite rank-dependent reduction order.
    args = _args(
        qkv_format=qkv_format,
        fipo_gamma=1.0,
        fipo_clip_high=1.125,
        fipo_chunk_size=3,
        eps_clip_c=2,
        eps_clip_high=0.25,
    )
    batch, logits = _inputs(args, responses=(9, 1, 0), prompts=(7, 7, 8))
    logits.zero_()
    shifts = [torch.tensor([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.5]), torch.zeros(1), torch.empty(0)]
    batch["log_probs"] = [-math.log(5) - shift for shift in shifts]
    batch["advantages"] = [torch.where(shift > 1, -1.0, 1.0) for shift in shifts]
    batch.pop("rollout_log_probs")
    batch.pop("ref_log_probs")
    expected_loss, expected_metrics, expected_grad = _dispatch(args, batch, logits)
    baseline, _ = compute_fipo_influence_per_sample(
        [torch.full_like(x, -math.log(5)) for x in shifts],
        batch["log_probs"],
        batch["advantages"],
        batch["loss_masks"],
        FipoConfig.from_args(args),
        eps_clip_c=args.eps_clip_c,
    )
    assert baseline[0] > 1
    state = get_parallel_state()
    contributions = []
    expected_weights = baseline.split(batch["response_lengths"])
    shards = []
    for rank in range(size):
        state.cp = GroupInfo(rank=rank, size=size, group=None)
        local = batch | {key: _shard_responses(batch, batch[key], qkv_format) for key in ("log_probs", "advantages")}
        local_logits = _shard_logits(batch, logits, qkv_format)
        local_grad = _shard_logits(batch, expected_grad, qkv_format)
        local_weight = torch.cat(_shard_responses(batch, expected_weights, qkv_format))
        shards.append((state.cp, local, local_logits, local_grad, local_weight))
        # Record the real zero-padded gather inputs and ESS partials from every rank before replay.
        parts = []
        monkeypatch.setattr(dist.nn, "all_reduce", lambda tensor, group, parts=parts: parts.append(tensor) or tensor)
        monkeypatch.setattr(dist, "all_reduce", lambda tensor, parts=parts, **kwargs: parts.append(tensor))
        _dispatch(args, local, local_logits)
        assert [tuple(t.shape) for t in parts] == [(9, 3), (1, 3), (3, 2)]
        contributions.append(parts)

    assert any(local["advantages"][1].numel() == 0 for _, local, *_ in shards)
    totals = [sum(items) for items in zip(*contributions, strict=True)]
    observed = []
    original = losses.compute_fipo_influence_per_sample

    def capture_weights(**kwargs):
        result = original(**kwargs)
        observed.append(result[0])
        return result

    monkeypatch.setattr(losses, "compute_fipo_influence_per_sample", capture_weights)
    results = []
    for cp, local, local_logits, local_grad, local_weight in shards:
        state.cp = cp
        collective = iter(totals)
        monkeypatch.setattr(dist.nn, "all_reduce", lambda tensor, group, collective=collective: next(collective))
        monkeypatch.setattr(
            dist, "all_reduce", lambda tensor, collective=collective, **kwargs: tensor.copy_(next(collective))
        )
        loss, metrics, grad = _dispatch(args, local, local_logits)
        assert torch.equal(observed.pop(), local_weight)
        assert torch.equal(grad, local_grad)
        results.append((loss, metrics))
    assert torch.equal(sum(loss for loss, _ in results), expected_loss)
    for name in _METRICS:
        assert torch.equal(sum(metrics[name] for _, metrics in results), expected_metrics[name]), name


def test_ragged_input_contract(native_single_rank):
    xs = [torch.ones(1)]
    with pytest.raises(ValueError, match="sample counts"):
        compute_fipo_influence_per_sample(xs, [], xs, xs, FipoConfig())
    get_parallel_state().cp = GroupInfo(rank=0, size=2, group=None)
    with pytest.raises(ValueError, match="total_lengths and response_lengths"):
        compute_fipo_influence_per_sample(xs, xs, xs, xs, FipoConfig())
    with pytest.raises(ValueError, match="max_seq_lens"):
        compute_fipo_influence_per_sample(
            xs, xs, xs, xs, FipoConfig(), total_lengths=[2], response_lengths=[1], qkv_format="bshd"
        )


def test_zero_length_response_keeps_backward_connected(native_single_rank):
    args = _args()
    batch, logits = _inputs(args, (0,), (3,))
    logits[0, 0, 0] = -math.inf
    loss, metrics, grad = _run(args, batch, logits)
    assert loss == 0 and not grad.any() and all(v == 0 for v in metrics.values())


def test_cli_and_yaml_use_the_same_config():
    parser = argparse.ArgumentParser()
    AlgoConfig.add_arguments(parser)
    defaults = parser.parse_args([])
    assert defaults.loss_type == "policy_loss"
    assert FipoConfig.from_args(defaults) == FipoConfig()
    args = parser.parse_args(
        "--loss-type fipo_loss --fipo-gamma 0.65 --fipo-alpha 0.4 --fipo-kl-mode k3 "
        "--fipo-clip-low 0.75 --fipo-clip-high none --fipo-safety-threshold NONE "
        "--fipo-safety-min-weight 0.6 --no-fipo-dual-clip-participation-mask "
        "--fipo-max-future-kl 100 --fipo-chunk-size 17".split()
    )
    validate_fipo_args(args)
    expected = FipoConfig(
        gamma=0.65,
        alpha=0.4,
        kl_mode="k3",
        clip_low=0.75,
        clip_high=None,
        safety_threshold=None,
        safety_min_weight=0.6,
        dual_clip_participation_mask=False,
        max_future_kl=100,
        chunk_size=17,
    )
    assert FipoConfig.from_args(args) == expected
    parsed = AlgoConfig.model_validate(dict(vars(args), use_critic=False))
    assert FipoConfig.from_args(parsed) == expected
    for text in ("  none  ", " NuLl "):
        assert parser.parse_args(["--fipo-clip-low", text]).fipo_clip_low is None
    for text in ("NaN", "inf"):
        with pytest.raises(ValueError, match="clip_low"):
            validate_fipo_args(parser.parse_args(["--loss-type", "fipo_loss", "--fipo-clip-low", text]))
    yaml_args = yaml.safe_load("fipo_clip_low: null\nfipo_clip_high: null\nfipo_safety_threshold: null")
    config = AlgoConfig.model_validate(dict(use_critic=False, loss_type="fipo_loss", **yaml_args))
    assert FipoConfig.from_args(config) == FipoConfig(clip_low=None, clip_high=None, safety_threshold=None)
    with pytest.raises(ValueError, match="gspo"):
        validate_fipo_args(parser.parse_args(["--loss-type", "fipo_loss", "--advantage-estimator", "gspo"]))
    validate_fipo_args(argparse.Namespace(loss_type="policy_loss"))


def test_half_life():
    assert half_life_to_gamma(32) == FIPO_DEFAULT_GAMMA
    assert half_life_to_gamma(4) ** 4 == pytest.approx(0.5)
    for value in (False, True, -1, 0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="decay_rate"):
            half_life_to_gamma(value)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("gamma", [-0.1, 1.1]),
        ("alpha", [-1]),
        ("clip_low", [-1, 1.3]),
        ("clip_high", [-1, 0, 0.5]),
        ("safety_threshold", [-1, 0]),
        ("safety_min_weight", [-0.1, 1.1]),
        ("max_future_kl", [-1, 0]),
        ("chunk_size", [0, -1, 1.5]),
    ],
)
def test_invalid_numbers_fail_at_startup(field, invalid):
    for value in [True, False, math.nan, math.inf, -math.inf, *invalid]:
        with pytest.raises(ValueError, match=field):
            FipoConfig(**{field: value})
        with pytest.raises(ValueError, match=field):
            validate_fipo_args(_args(**{f"fipo_{field}": value}))


def test_invalid_modes_and_thresholds():
    with pytest.raises(ValueError, match="kl_mode"):
        FipoConfig(kl_mode="unknown")
    with pytest.raises(ValueError, match="kl_mode"):
        compute_fipo_token_kl(torch.ones(1), "unknown")
    with pytest.raises(ValueError, match="dual_clip_participation_mask"):
        FipoConfig(dual_clip_participation_mask=1)
    invalid = (True, False, -1, 0, math.nan, math.inf, -math.inf)
    for value in (*invalid, 0.5, 1):
        with pytest.raises(ValueError, match="eps-clip-c"):
            validate_fipo_args(_args(eps_clip_c=value))
        with pytest.raises(ValueError, match="eps-clip-c"):
            _influence([0], [1], FipoConfig(), eps_clip_c=value)
    config = FipoConfig(dual_clip_participation_mask=False)
    for value in invalid:
        with pytest.raises(ValueError, match="eps-clip-c"):
            _influence([0], [1], config, eps_clip_c=value)
    _influence([0], [1], config, eps_clip_c=0.5)
