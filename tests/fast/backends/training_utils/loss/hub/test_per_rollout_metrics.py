"""ess_ratio and opsm_clipfrac count a rollout once, however many samples it returned."""

import pytest
import torch
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args

from miles.backends.training_utils.loss.hub.math_utils import compute_opsm_mask
from miles.backends.training_utils.loss.hub.response_layout import PackedSlices, PaddedRows

pytestmark = pytest.mark.usefixtures("native_single_rank")

# rollout 0 returned three samples, rollout 1 one
_LOSS_MASKS = [torch.ones(4), torch.tensor([0.0, 1.0, 1.0]), torch.ones(2), torch.ones(6)]
_WHOLE = slice(None)
_ROLLOUT_TOTALS = torch.tensor([8.0, 8.0, 8.0, 6.0])


def _ess_ratio(layout, ppo_kl: list[torch.Tensor], *, rollout_totals=None, per_token: bool = False) -> float:
    lengths = [mask.numel() for mask in _LOSS_MASKS]
    batch = {
        "total_lengths": [1 + n for n in lengths],
        "response_lengths": lengths,
        "loss_masks": _LOSS_MASKS,
        "cu_seqlens_host": (0, 5, 9, 12, 19, 32),
    }
    if rollout_totals is not None:
        batch["rollout_mask_sums"] = rollout_totals
    rows = layout.build(make_args(calculate_per_token_loss=per_token), batch, torch.zeros(1, 32, 1))
    return rows.ess_ratio(rows.rows(ppo_kl)).item()


@pytest.fixture(params=[PackedSlices, PaddedRows])
def layout(request):
    return request.param


def test_on_policy_ess_adds_one_per_rollout(layout):
    ppo_kl = [torch.zeros(mask.numel()) for mask in _LOSS_MASKS]
    assert _ess_ratio(layout, ppo_kl, rollout_totals=_ROLLOUT_TOTALS) == pytest.approx(2.0)


def test_ess_of_a_rollout_is_the_token_weighted_mean_of_its_samples(layout):
    ppo_kl = [torch.linspace(-0.5, 0.5, mask.numel()) for mask in _LOSS_MASKS]
    want = 0.0
    for kl, mask, total in zip(ppo_kl, _LOSS_MASKS, _ROLLOUT_TOTALS, strict=True):
        weights = (-kl).exp()[mask.bool()]
        want += (weights.sum() ** 2 / (weights.numel() * (weights**2).sum()) * weights.numel() / total).item()
    assert _ess_ratio(layout, ppo_kl, rollout_totals=_ROLLOUT_TOTALS) == pytest.approx(want)


@pytest.mark.parametrize("per_token", [False, True])
def test_ess_of_one_sample_rollouts_is_unchanged(layout, per_token):
    ppo_kl = [torch.linspace(-0.5, 0.5, mask.numel()) for mask in _LOSS_MASKS]
    own_totals = torch.stack([mask.sum() for mask in _LOSS_MASKS])
    assert _ess_ratio(layout, ppo_kl, rollout_totals=own_totals, per_token=per_token) == pytest.approx(
        _ess_ratio(layout, ppo_kl, per_token=per_token)
    )


def _opsm_clipfrac(
    advantage: float, *, local: slice = _WHOLE, denominators=_ROLLOUT_TOTALS, per_token: bool = False
) -> float:
    _, clipfrac = compute_opsm_mask(
        args=make_args(opsm_delta=0.5, calculate_per_token_loss=per_token),
        full_log_probs=[torch.zeros(mask.numel()) for mask in _LOSS_MASKS],
        full_old_log_probs=[torch.ones(mask.numel()) for mask in _LOSS_MASKS],
        advantages=[torch.full_like(mask[local], advantage) for mask in _LOSS_MASKS],
        loss_masks=_LOSS_MASKS,
        local_loss_masks=[mask[local] for mask in _LOSS_MASKS],
        denominators=denominators,
    )
    return clipfrac.item()


def test_opsm_clipfrac_counts_a_masked_rollout_once():
    assert _opsm_clipfrac(-1.0) == pytest.approx(2.0)
    assert _opsm_clipfrac(1.0) == 0.0
    assert _opsm_clipfrac(-1.0, denominators=None) == pytest.approx(len(_LOSS_MASKS))


def test_opsm_clipfrac_counts_masked_tokens_when_the_loss_is_per_token():
    assert _opsm_clipfrac(-1.0, per_token=True) == sum(mask.sum() for mask in _LOSS_MASKS)


def test_opsm_clipfrac_adds_up_over_context_parallel_ranks():
    halves = (slice(None, 2), slice(2, None))
    assert sum(_opsm_clipfrac(-1.0, local=half) for half in halves) == pytest.approx(2.0)
