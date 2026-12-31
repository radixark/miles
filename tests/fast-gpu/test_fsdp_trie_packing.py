"""Trie attention on the real flash-attn kernels, full attention on FA4's masked kernel and sliding windows on each
installed one of FA2, FA3 and FA4: every segment of a trie row must attend over its ancestors and itself as the
plain-PyTorch reference does, outputs and gradients, and a row that many segments gather must get one fp32 sum of
its gradient copies.
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, suite="stage-b-2-gpu-h200", labels=["fsdp"], hardware=["hopper"], num_gpus=1)

import functools
import random
import sys

import pytest
import torch
from tests.fast.backends.fsdp_utils.test_trie_attention import random_trie_layout
from tests.fast.backends.training_utils.reference_trie_attention import reference_trie_attention

from miles.backends.fsdp_utils.adaptations.trie_attention import (
    _FORWARD_KEY_TILES,
    _KEY_TILES,
    FLASH_ATTN_MODULES,
    SLIDING_WINDOW_START_MULTIPLE,
    TrieAttentionArgs,
    trie_attention_forward,
)
from miles.backends.fsdp_utils.adaptations.trie_gather import gather_rows, trie_chains
from miles.backends.training_utils.data.trie_packing import build_trie_layout, pack_trie_bins

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_VOCAB = 512
_WINDOW = 24


def _samples(seed: int) -> dict:
    """Two prompts of three samples, a shared system prompt; prompts longer than the window plus flash-attn's
    128-key tile, so window gathers drop ancestors."""
    rng = random.Random(seed)
    system = [rng.randrange(1, _VOCAB) for _ in range(180)]
    tokens, total_lengths, response_lengths = [], [], []
    for _ in range(2):
        prompt = system + [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(10, 30))]
        for _ in range(3):
            response = [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(5, 20))]
            tokens.append(torch.tensor(prompt + response))
            total_lengths.append(len(prompt) + len(response))
            response_lengths.append(len(response))
    return {
        "tokens": tokens,
        # on the GPU, as the actor's rollout data is
        "loss_masks": [torch.ones(length, dtype=torch.int, device="cuda") for length in response_lengths],
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
    }


def test_gather_rows_sums_a_shared_rows_copies_in_fp32():
    """A row gathered by many segments gets one fp32 sum of its copies' gradients, rounded to bf16 once, where
    index_select's own backward rounds after every copy (CUDA's atomic bf16 adds) and lands far from the sum."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    source = torch.randn(4, 2, 64, device="cuda", generator=generator).bfloat16()
    rows = torch.tensor([0] * 2000 + [1, 2, 3], device="cuda")
    grad = torch.randn(len(rows), 2, 64, device="cuda", generator=generator).bfloat16()
    exact = torch.zeros(source.shape, dtype=torch.float64, device="cuda").index_add_(0, rows, grad.double())

    assert torch.equal(gather_rows(source, rows), source.index_select(0, rows))
    errors = {}
    for name, gather in (
        ("gather_rows", gather_rows),
        ("index_select", lambda leaf, rows: leaf.index_select(0, rows)),
    ):
        leaf = source.clone().requires_grad_()
        gather(leaf, rows).backward(grad)
        assert leaf.grad.dtype == torch.bfloat16
        errors[name] = ((leaf.grad.double() - exact).norm() / exact.norm()).item()
    # measured: gather_rows about 1.7e-3 (one bf16 rounding), index_select 28-40 times that
    assert errors["gather_rows"] < 2**-8, errors
    assert errors["index_select"] > 10 * errors["gather_rows"], errors


def _two_prompt_row():
    """Two prompts of three samples sharing a 180-token system prompt, padded to 128."""
    tokens = [sample.tolist() for sample in _samples(2)["tokens"]]
    (bin_trie,) = pack_trie_bins(tokens, max_bin_width=sum(len(sample) for sample in tokens))
    return build_trie_layout(bin_trie, pad_multiple=128)


# Rows for the kernels: GRPO-shaped ones, rows of random shape, and rows of unusual shape (one token, a fork at every
# token, many roots, samples sharing nothing) that put segment ends and tile edges everywhere.
_ROWS = {
    "two_prompts": _two_prompt_row,
    "grpo_large": lambda: random_trie_layout("grpo_large", pad_multiple=128),
    **{f"random_{seed}": functools.partial(random_trie_layout, seed) for seed in (3, 8, 17)},
    **{
        name: functools.partial(random_trie_layout, name)
        for name in ("one_token", "fork_at_every_token", "many_roots", "no_sharing")
    },
}


def _check_trie_attention(row, window, head_dim, value_head_dim, flash_attn_module, heads=4, kv_heads=2):
    """Outputs and gradients of trie attention over ``_ROWS[row]`` against the fp64 reference."""
    layout = _ROWS[row]()
    trie = TrieAttentionArgs(layout, torch.device("cuda"))
    if window is not None and int(layout.positions.max()) >= window + SLIDING_WINDOW_START_MULTIPLE:
        all_keys = trie_chains(layout.positions).key_index.numel()
        assert trie.window(window - 1).key_index.numel() < all_keys, "no window gather dropped an ancestor"
    generator = torch.Generator(device="cuda").manual_seed(0)
    q, k = (
        torch.randn(1, count, layout.num_tokens, head_dim, device="cuda", generator=generator)
        for count in (heads, kv_heads)
    )
    v = torch.randn(1, kv_heads, layout.num_tokens, value_head_dim, device="cuda", generator=generator)
    weight = torch.randn(layout.num_tokens, heads, value_head_dim, device="cuda", generator=generator)
    leaves = [tensor.bfloat16().requires_grad_() for tensor in (q, k, v)]

    got, _ = trie_attention_forward(
        None, *leaves, None, sliding_window=window, flash_attn_module=flash_attn_module, miles_trie_attn_args=trie
    )
    (got[0].float() * weight).sum().backward()

    exact = [leaf.detach()[0].transpose(0, 1).double().requires_grad_() for leaf in leaves]
    want = reference_trie_attention(*exact, layout, window_left=None if window is None else window - 1)
    (want * weight.double()).sum().backward()
    torch.testing.assert_close(got[0].double(), want.detach(), rtol=0, atol=2e-2)
    # each gradient's error relative to its fp64 norm, floored at 0.1% of the largest: a query that sees only itself
    # has no dq or dk in fp64 (its one weight is 1), where the kernel leaves rounding noise about 1e-7 of dv
    floor = 1e-3 * max(reference.grad.norm() for reference in exact)
    errors = [
        ((leaf.grad[0].transpose(0, 1).double() - reference.grad).norm() / max(reference.grad.norm(), floor)).item()
        for leaf, reference in zip(leaves, exact, strict=True)
    ]
    # measured: about 3e-3 for dq, dk and dv alike (bf16 rounding)
    assert max(errors) < 1e-2, errors


@pytest.mark.parametrize("head_dim", sorted(_KEY_TILES))
@pytest.mark.parametrize("row", sorted(_ROWS))
def test_full_trie_attention_matches_the_reference(row, head_dim):
    """Full attention runs on FA4's masked kernel, whichever flash-attn the sliding layers use, at every head dim it
    accepts."""
    pytest.importorskip("flash_attn.cute")
    _check_trie_attention(row, None, head_dim, head_dim, FLASH_ATTN_MODULES["flash_attention_2"])


@pytest.mark.parametrize(
    ("head_dim", "value_head_dim", "heads", "kv_heads"),
    [(64, 32, 4, 2), (128, 128, 8, 1), (256, 256, 2, 2)],
    ids=["narrower_values", "eight_queries_per_key", "one_query_per_key"],
)
def test_full_trie_attention_matches_the_reference_with_other_head_shapes(head_dim, value_head_dim, heads, kv_heads):
    pytest.importorskip("flash_attn.cute")
    _check_trie_attention(
        "two_prompts", None, head_dim, value_head_dim, FLASH_ATTN_MODULES["flash_attention_2"], heads, kv_heads
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_full_trie_attention_rounds_as_standard_packing_where_forks_fall_on_tiles(head_dim):
    """Full attention runs over the row with each chain starting on a key tile as its sample starts in standard packing
    (AlignedRow), so FA4 sums each query's keys in standard packing's tiles: where every fork falls on a tile, the trie
    row's outputs are standard packing's on FA4 bit for bit."""
    flash_attn_4 = pytest.importorskip("flash_attn.cute")
    tile, heads, kv_heads = _FORWARD_KEY_TILES[head_dim], 8, 2
    rng = random.Random(0)
    prompt = [rng.randrange(1, _VOCAB) for _ in range(20 * tile)]
    # three samples forking at 20 tiles (their first response tokens differ), one more forking off the first at 23
    responses = [[_VOCAB + sample] + [rng.randrange(1, _VOCAB) for _ in range(5 * tile - 1)] for sample in range(3)]
    tokens = [prompt + response for response in responses]
    tokens.append(tokens[0][: 23 * tile] + [2 * _VOCAB] + [rng.randrange(1, _VOCAB) for _ in range(2 * tile - 1)])
    (packed,) = pack_trie_bins(tokens, None)
    layout = build_trie_layout(packed, pad_multiple=128)
    paths = [path.cuda() for path in layout.sample_paths]
    generator = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(layout.num_tokens, count, head_dim, device="cuda", generator=generator).bfloat16()
        for count in (heads, kv_heads, kv_heads)
    )

    trie_out, _ = trie_attention_forward(
        None,
        *(tensor.transpose(0, 1)[None] for tensor in (q, k, v)),
        None,
        flash_attn_module=FLASH_ATTN_MODULES["flash_attention_4"],
        miles_trie_attn_args=TrieAttentionArgs(layout, torch.device("cuda")),
    )
    lengths = torch.tensor([0] + [len(path) for path in paths], device="cuda").cumsum(0).int()
    standard_out, _ = flash_attn_4.flash_attn_varlen_func(
        *(torch.cat([tensor[path] for path in paths]) for tensor in (q, k, v)),
        cu_seqlens_q=lengths,
        cu_seqlens_k=lengths,
        max_seqlen_q=max(map(len, paths)),
        max_seqlen_k=max(map(len, paths)),
        causal=True,
    )
    for path, standard in zip(paths, standard_out.split([len(path) for path in paths]), strict=True):
        assert torch.equal(trie_out[0, path], standard)


@pytest.mark.parametrize("window", [8, _WINDOW, 200])
@pytest.mark.parametrize("row", ["two_prompts", "grpo_large", "random_8", "fork_at_every_token", "many_roots"])
@pytest.mark.parametrize("attn_implementation", sorted(FLASH_ATTN_MODULES))
def test_sliding_trie_attention_matches_the_reference(attn_implementation, row, window):
    pytest.importorskip(FLASH_ATTN_MODULES[attn_implementation])
    _check_trie_attention(row, window, 64, 64, FLASH_ATTN_MODULES[attn_implementation])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
