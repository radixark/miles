"""Fast unit tests for QSA activation-recompute FIFO selection caching."""

from collections import deque

import torch


def _simulate_qsa_recompute_step(fifo: deque, ckpt: bool, grad_enabled: bool, compute_fn):
    """Mirror Qwen38NextAttention.forward's recompute-FIFO caching contract."""
    is_recompute = ckpt and grad_enabled
    is_ckpt_orig = ckpt and not grad_enabled
    if is_recompute and fifo:
        return fifo.popleft()
    result = compute_fn()
    if is_ckpt_orig:
        fifo.append(result)
    return result


def test_qsa_recompute_fifo_reuses_exact_selection_and_avoids_eval_leak():
    fifo: deque = deque()
    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return (torch.tensor([[calls, calls + 1]], dtype=torch.int32), (calls,))

    # 1. Checkpointed forward (no_grad): computes once and pushes to FIFO.
    sel_fwd, blk_fwd = _simulate_qsa_recompute_step(fifo, ckpt=True, grad_enabled=False, compute_fn=compute)
    assert calls == 1
    assert len(fifo) == 1

    # 2. Backward recompute (enable_grad): reuses exact cached tensors with 0 extra indexer calls.
    sel_rec, blk_rec = _simulate_qsa_recompute_step(fifo, ckpt=True, grad_enabled=True, compute_fn=compute)
    assert calls == 1
    assert len(fifo) == 0
    assert sel_rec is sel_fwd
    assert blk_rec is blk_fwd

    # 3. Non-checkpointed eval / ref_logp (ckpt=False, no_grad): never pushes to FIFO.
    _simulate_qsa_recompute_step(fifo, ckpt=False, grad_enabled=False, compute_fn=compute)
    assert calls == 2
    assert len(fifo) == 0
