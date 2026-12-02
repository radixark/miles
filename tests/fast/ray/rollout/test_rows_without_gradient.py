from types import SimpleNamespace

import pytest

from miles.ray.rollout.train_data_conversion import _rows_without_gradient
from miles.utils.arguments import _zero_advantage_has_no_gradient


def _policy_gradient_args(**overrides) -> SimpleNamespace:
    values = dict(
        loss_type="policy_loss",
        advantage_estimator="grpo",
        kl_coef=0,
        use_opd=False,
        normalize_advantages=False,
        entropy_coef=0,
        use_kl_loss=False,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
        train_backend="fsdp",
    )
    return SimpleNamespace(**{**values, **overrides})


class TestZeroAdvantageHasNoGradient:
    def test_a_pure_policy_gradient_loss_ignores_a_zero_advantage_sample(self) -> None:
        assert _zero_advantage_has_no_gradient(_policy_gradient_args())

    @pytest.mark.parametrize(
        "override",
        [
            {"entropy_coef": 0.01},
            {"use_kl_loss": True},
            {"kl_coef": 0.1},
            {"use_opd": True},
            {"normalize_advantages": True},
            {"advantage_estimator": "ppo"},
            {"loss_type": "sft_loss"},
            {"custom_tis_function_path": "pkg.fn"},
            {"custom_pg_loss_reducer_function_path": "pkg.fn"},
            {"calculate_per_token_loss": True},
            {"train_backend": "megatron"},
        ],
    )
    def test_any_term_or_rescaling_outside_the_advantage_keeps_the_sample_in_training(self, override: dict) -> None:
        """Each of these gives a zero-advantage sample a gradient, changes what its advantage is, or changes
        the loss normalizer when the sample is left out."""
        assert not _zero_advantage_has_no_gradient(_policy_gradient_args(**override))


class TestRowsWithoutGradient:
    _DATA = {
        "loss_masks": [[1, 1], [0, 0], [1, 0], [1, 1]],
        "rewards": [0.5, 0.5, 0.0, -0.5],
    }

    def test_rows_with_no_loss_token_or_a_zero_advantage_are_left_out(self) -> None:
        args = SimpleNamespace(train_backend="fsdp", zero_advantage_has_no_gradient=True)

        assert _rows_without_gradient(args, self._DATA) == {1, 2}

    def test_a_loss_with_other_terms_only_leaves_out_rows_with_no_loss_token(self) -> None:
        args = SimpleNamespace(train_backend="fsdp", zero_advantage_has_no_gradient=False)

        assert _rows_without_gradient(args, self._DATA) == {1}

    def test_a_precomputed_advantage_column_overrides_the_reward(self) -> None:
        """With an "advantages" column the reward is no longer the advantage, so a zero reward proves nothing."""
        args = SimpleNamespace(train_backend="fsdp", zero_advantage_has_no_gradient=True)

        assert _rows_without_gradient(args, {**self._DATA, "advantages": [[1.0]] * 4}) == {1}

    def test_megatron_keeps_every_row(self) -> None:
        args = SimpleNamespace(train_backend="megatron", zero_advantage_has_no_gradient=True)

        assert _rows_without_gradient(args, self._DATA) == frozenset()
