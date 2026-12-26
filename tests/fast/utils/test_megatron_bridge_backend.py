from types import SimpleNamespace

import pytest

from miles.utils.megatron_bridge_utils import apply_dsa_backend_args


@pytest.mark.parametrize(
    "option,explicit,expected",
    [("tilelang", None, "tilelang"), ("megatron", None, "none"), ("tilelang", "cudnn", "cudnn")],
)
def test_kernel_only_bridge_provider_uses_backend_explicit_selection(
    option: str, explicit: str | None, expected: str
) -> None:
    """Kernel-only providers use backend explicit selection ahead of the Miles fallback."""
    provider = SimpleNamespace(dsa_kernel_backend="original")
    args = SimpleNamespace(
        backend=SimpleNamespace(dsa_kernel_backend=explicit),
        dsa_attention_backend=option,
        use_indexer_replay=False,
        use_rollout_indexer_replay=False,
    )

    apply_dsa_backend_args(provider, args)

    assert provider.dsa_kernel_backend == expected


def test_attention_capable_bridge_provider_preserves_separate_attention_selection() -> None:
    """An attention-capable provider receives the Miles selection without a kernel override."""
    provider = SimpleNamespace(dsa_kernel_backend="original", dsa_attention_backend="original")
    args = SimpleNamespace(
        backend=SimpleNamespace(dsa_kernel_backend="cudnn"),
        dsa_attention_backend="tilelang",
        use_indexer_replay=False,
        use_rollout_indexer_replay=False,
    )

    apply_dsa_backend_args(provider, args)

    assert provider.dsa_attention_backend == "tilelang"
    assert provider.dsa_kernel_backend == "original"


@pytest.mark.parametrize("replay_flag", ["use_indexer_replay", "use_rollout_indexer_replay"])
def test_bridge_megatron_dsa_backend_rejects_indexer_replay(replay_flag: str) -> None:
    """Native Megatron DSA on bridge providers does not register replay streams."""
    replay_kwargs = {
        "use_indexer_replay": replay_flag == "use_indexer_replay",
        "use_rollout_indexer_replay": replay_flag == "use_rollout_indexer_replay",
    }
    provider = SimpleNamespace(dsa_kernel_backend="original", dsa_attention_backend="original")
    args = SimpleNamespace(
        backend=SimpleNamespace(dsa_kernel_backend=None),
        dsa_attention_backend="megatron",
        **replay_kwargs,
    )

    with pytest.raises(ValueError, match="--dsa-attention-backend megatron does not support"):
        apply_dsa_backend_args(provider, args)

    for explicit_kernel in ("none", "cudnn"):
        kernel_only = SimpleNamespace(dsa_kernel_backend="original")
        explicit_args = SimpleNamespace(
            backend=SimpleNamespace(dsa_kernel_backend=explicit_kernel),
            dsa_attention_backend="tilelang",
            **replay_kwargs,
        )
        with pytest.raises(ValueError, match=f"--dsa-kernel-backend {explicit_kernel}"):
            apply_dsa_backend_args(kernel_only, explicit_args)

    dsv4_hybrid = SimpleNamespace(experimental_attention_variant="dsv4_hybrid", dsa_kernel_backend="original")
    dsv4_args = SimpleNamespace(
        backend=SimpleNamespace(dsa_kernel_backend=None),
        dsa_attention_backend="tilelang",
        **replay_kwargs,
    )
    with pytest.raises(ValueError, match="dsv4_hybrid"):
        apply_dsa_backend_args(dsv4_hybrid, dsv4_args)
