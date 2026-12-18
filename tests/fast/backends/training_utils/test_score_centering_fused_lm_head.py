"""Forward and backward parity for ``score_candidates(..., lm_head=...)`` under ``fused_lm_head``."""

import pytest
import torch
import torch.nn.functional as F
from tests.fast.fixtures.score_centering_fixtures import _args

from miles.backends.training_utils import parallel
from miles.backends.training_utils.loss.hub.score_centering_loss import score_candidates
from miles.backends.training_utils.parallel import GroupInfo, ParallelState


@pytest.fixture
def single_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    singleton = GroupInfo(rank=0, size=1, group=None)
    monkeypatch.setattr(
        parallel,
        "_parallel_state",
        ParallelState(
            **{name: singleton for name in ("intra_dp", "intra_dp_cp", "cp", "tp", "pp", "ep", "etp", "indep_dp")}
        ),
    )


class _DummyLMHead:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.weight)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("replay", [False, True], ids=["full_vocab", "sampling_support"])
@pytest.mark.parametrize("use_kl_loss", [False, True], ids=["no_kl", "with_kl"])
def test_score_candidates_fused_lm_head_matches_materialized_logits(
    single_rank: None, dtype: torch.dtype, replay: bool, use_kl_loss: bool
) -> None:
    """Chunked checkpointed ``lm_head.project`` matches materialized logits in forward and backward."""
    torch.manual_seed(7)
    n_rows, hidden_dim, vocab_size, k_cand = 11, 16, 48, 5
    h_init = torch.randn(n_rows, hidden_dim, dtype=dtype)
    w_init = torch.randn(vocab_size, hidden_dim, dtype=dtype)

    # Build unique candidate ids per row with occasional -1 padding.
    ids = torch.stack([torch.randperm(vocab_size)[: 1 + k_cand] for _ in range(n_rows)], dim=0)
    ids[0, -1] = -1
    ids[4, -2:] = -1

    args = _args(
        rollout_temperature=0.8,
        entropy_coef=0.01,
        observe_training_entropy=True,
        use_sampling_support_replay=replay,
        use_kl_loss=use_kl_loss,
        vocab_size=vocab_size,
    )

    # Reference: materialized logits
    h_ref = h_init.clone().requires_grad_(True)
    w_ref = w_init.clone().requires_grad_(True)
    out_ref = score_candidates(args, F.linear(h_ref, w_ref), ids, chunk_size=4)
    loss_ref = (
        torch.where(torch.isfinite(out_ref["selected"]), out_ref["selected"], 0.0).sum() + out_ref["entropy"].sum()
    )
    if use_kl_loss:
        loss_ref = loss_ref + out_ref["kl_log_probs"].sum()
    loss_ref.backward()

    # Fused LM head: tiled projection inside checkpoint
    h_fused = h_init.clone().requires_grad_(True)
    w_fused = w_init.clone().requires_grad_(True)
    out_fused = score_candidates(args, h_fused, ids, chunk_size=4, lm_head=_DummyLMHead(w_fused))
    loss_fused = (
        torch.where(torch.isfinite(out_fused["selected"]), out_fused["selected"], 0.0).sum()
        + out_fused["entropy"].sum()
    )
    if use_kl_loss:
        loss_fused = loss_fused + out_fused["kl_log_probs"].sum()
    loss_fused.backward()

    atol = 1e-5 if dtype == torch.float32 else 1e-3
    rtol = 1e-5 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(out_fused["selected"], out_ref["selected"], atol=atol, rtol=rtol, equal_nan=True)
    torch.testing.assert_close(out_fused["entropy"], out_ref["entropy"], atol=atol, rtol=rtol)
    if use_kl_loss:
        torch.testing.assert_close(out_fused["kl_log_probs"], out_ref["kl_log_probs"], atol=atol, rtol=rtol)
    torch.testing.assert_close(h_fused.grad, h_ref.grad, atol=atol, rtol=rtol)
    if dtype == torch.float32:
        torch.testing.assert_close(w_fused.grad, w_ref.grad, atol=atol, rtol=rtol)
    else:
        # In bf16, accumulating dW across tiles rounds once per tile (1-2 bf16 ULPs).
        rel_l2 = (w_fused.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm().clamp_min(1e-6)
        assert rel_l2 < 1e-2, f"bf16 dW relative L2 drift too high: {rel_l2:.4e}"


@pytest.mark.parametrize("replay", [False, True], ids=["full_vocab", "sampling_support"])
def test_score_candidates_fused_lm_head_handles_empty_rows(single_rank: None, replay: bool) -> None:
    """Empty microbatch slices (0 rows) return well-shaped empty tensors without crashing."""
    hidden_dim, vocab_size, k_cand = 8, 24, 3
    h = torch.empty(0, hidden_dim, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=True)
    ids = torch.empty(0, 1 + k_cand, dtype=torch.long)

    args = _args(
        rollout_temperature=1.0,
        entropy_coef=0.01,
        observe_training_entropy=True,
        use_sampling_support_replay=replay,
        use_kl_loss=False,
        vocab_size=vocab_size,
    )

    out = score_candidates(args, h, ids, chunk_size=4, lm_head=_DummyLMHead(w))
    assert out["selected"].shape == (0, 1 + k_cand)
    assert out["entropy"].shape == (0,)
