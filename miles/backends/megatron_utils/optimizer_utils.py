from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    from miles.utils.args.runtime import TrainerConfig


def is_chunked_optimizer_state_offload_enabled(args: TrainerConfig) -> bool:
    """Return whether Megatron's chunked optimizer-state offloader is active."""
    backend = args.backend
    return bool(
        (backend.chunked_optimizer_state_offload or backend.offload_optimizer_states)
        and backend.optimizer_state_offload_fraction > 0.0
    )


def non_stub_optimizers(optimizer: MegatronOptimizer) -> Iterator[MegatronOptimizer]:
    """Yield each non-stub leaf sub-optimizer, flattening any ``ChainedOptimizer`` wrappers."""
    if hasattr(
        optimizer, "chained_optimizers"
    ):  # config-access-exempt: optimizer wrappers differ in chained_optimizers support
        for sub in optimizer.chained_optimizers:
            yield from non_stub_optimizers(sub)
    elif not getattr(
        optimizer, "is_stub_optimizer", False
    ):  # config-access-exempt: Megatron stub optimizers set is_stub_optimizer=True
        yield optimizer


def reset_optimizer_state(
    optimizer: MegatronOptimizer, *, stream_optimizer_state_to_disk: bool, chunked_optimizer_state_offload: bool
) -> None:
    # Lazy import so Megatron-free callers (e.g. lora/utils.py) can import non_stub_optimizers.
    from megatron.core.optimizer import USING_PYTORCH_OPTIMIZER
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    assert isinstance(optimizer, ChainedOptimizer)
    assert not optimizer.config.offload_optimizer_states
    assert (
        not chunked_optimizer_state_offload
    ), "--chunked-optimizer-state-offload keeps the canonical moments outside the optimizer state this clears"
    assert not optimizer.config.fp16, (
        "an fp16 optimizer keeps a loss scaler with a scale and a growth tracker beside the state this clears, so "
        "the reset would leave the trainer with the scaler of the rollouts it just discarded"
    )
    assert not stream_optimizer_state_to_disk, (
        "--stream-optimizer-state-to-disk keeps the moments in its own store rather than in the master optimizer "
        "state this walks, so the reset would clear nothing and the self-check would pass on an empty walk"
    )

    for sub_opt in non_stub_optimizers(optimizer):
        inner = sub_opt.optimizer
        inner.state.clear()
        for param_group in inner.param_groups:
            param_group.pop("step", None)

        if sub_opt.init_state_fn is not None and not USING_PYTORCH_OPTIMIZER:
            sub_opt.init_state_fn(inner, sub_opt.config)

        sub_opt.zero_grad(set_to_none=True)

    _check_optimizer_state_empty(optimizer, using_pytorch_optimizer=USING_PYTORCH_OPTIMIZER)


def _check_optimizer_state_empty(optimizer: MegatronOptimizer, *, using_pytorch_optimizer: bool) -> None:
    checked_optimizers = 0
    checked_params = 0
    checked_state_keys: set[str] = set()

    for sub_opt in non_stub_optimizers(optimizer):
        checked_optimizers += 1
        inner = sub_opt.optimizer
        for param_group in inner.param_groups:
            assert "step" not in param_group
            for param in param_group["params"]:
                checked_params += 1
                assert param.grad is None

        for state in inner.state.values():
            checked_state_keys |= set(state)
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    assert torch.count_nonzero(value) == 0
                else:
                    assert value == 0

    assert checked_optimizers > 0
    assert checked_params > 0
    # if you use a non-adam optimizer, add the asserts for its state keys here
    assert checked_state_keys == (set() if using_pytorch_optimizer else {"exp_avg", "exp_avg_sq"})
