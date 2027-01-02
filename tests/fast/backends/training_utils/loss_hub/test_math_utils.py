import pytest
import torch

from miles.backends.training_utils.loss.hub.math_utils import calculate_log_probs_and_entropy, true_vocab_size


@pytest.mark.parametrize("vocab_size", [-1, 0, 5])
def test_true_vocab_size_rejects_invalid_bounds(vocab_size):
    with pytest.raises(ValueError, match="vocabulary size"):
        true_vocab_size(vocab_size, shard_width=2, tp_size=2)


def test_true_vocab_size_counts_all_shards_and_excludes_padding():
    assert true_vocab_size(None, shard_width=2, tp_size=2) == 4
    assert true_vocab_size(3, shard_width=2, tp_size=2) == 3


class TestCalculateLogProbsAndEntropy:
    @pytest.mark.parametrize("temperature", [0.0, -1.0])
    def test_rejects_nonpositive_scaling_temperature(self, temperature, fused_cross_entropy_calls):
        with pytest.raises(AssertionError, match="scaling_temperature"):
            calculate_log_probs_and_entropy(torch.ones(1, 2), torch.tensor([0]), None, temperature=temperature)
        assert not fused_cross_entropy_calls

    @pytest.mark.parametrize(("chunk_size", "expected_calls"), [(-1, 1), (2, 2)])
    def test_calculate_log_probs_propagates_the_debug_grad_contract_with_and_without_chunking(
        self,
        chunk_size: int,
        expected_calls: int,
        fused_cross_entropy_calls: list[tuple[bool, bool]],
    ) -> None:
        """Debug stored log probabilities use the grad contract with and without chunking."""
        with torch.no_grad():
            log_probs, entropy = calculate_log_probs_and_entropy(
                torch.randn(3, 8),
                torch.tensor([1, 2, 3]),
                None,
                chunk_size=chunk_size,
                debug_unified_grad_fused_logprob=True,
            )

        assert fused_cross_entropy_calls == [(True, True)] * expected_calls
        assert not log_probs.requires_grad
        assert entropy is None
