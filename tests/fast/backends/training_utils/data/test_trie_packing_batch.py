"""A trie-packed micro-batch must reach the loss exactly as standard packing does."""

import random
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.data import token_space_media_process
from miles.backends.training_utils.data.trie_batch import (
    TRIE_ROW_KEYS,
    schedule_trie_micro_batches,
    trie_row_layout,
    trie_sample_fields,
)
from miles.backends.training_utils.data.trie_packing import MediaItem, pack_trie_row, trie_packing_keys
from miles.ray.rollout.train_data_conversion import _step_block_partitions
from miles.utils.arguments import validate_trie_packing_args
from miles.utils.output_store.plan import RoutedExpertsSegments


def _rollout(seed: int, num_prompts: int = 2, group_size: int = 3) -> dict:
    """GRPO-shaped samples: a shared system prompt, one prompt per group, then responses."""
    rng = random.Random(seed)
    system = [rng.randrange(1, 50) for _ in range(17)]
    tokens, total_lengths, response_lengths, loss_masks = [], [], [], []
    for _ in range(num_prompts):
        prompt = system + [rng.randrange(1, 50) for _ in range(rng.randrange(3, 9))]
        for _ in range(group_size):
            # a small alphabet, so responses often start alike and share their first tokens
            response = [rng.randrange(1, 4) for _ in range(rng.randrange(2, 7))]
            tokens.append(torch.tensor(prompt + response))
            total_lengths.append(len(prompt) + len(response))
            response_lengths.append(len(response))
            loss_masks.append(torch.tensor([rng.randrange(2) for _ in response], dtype=torch.int))
    return {
        "tokens": tokens,
        "loss_masks": loss_masks,
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
    }


@pytest.fixture
def on_cpu(monkeypatch):
    state = SimpleNamespace(cp=SimpleNamespace(rank=0, size=1), tp=SimpleNamespace(rank=0, size=1))
    monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)


def _trie_iterator(rollout: dict, micro_batch_indices: list[list[int]] | None = None) -> data_utils.DataIterator:
    micro_batch_indices = micro_batch_indices or [list(range(len(rollout["tokens"])))]
    return data_utils.DataIterator(rollout, micro_batch_indices=micro_batch_indices)


def _trie_batch(rollout: dict, iterator: data_utils.DataIterator | None = None, keys=None) -> dict:
    return data_utils.get_batch(
        iterator or _trie_iterator(rollout),
        list(rollout) if keys is None else keys,
        pad_multiplier=8,
        qkv_format="thd",
        trie_packing=True,
    )


def test_a_micro_batch_becomes_one_trie_row(on_cpu):
    rollout = _rollout(0)
    batch = _trie_batch(rollout)
    layout = batch["trie_layout"]

    assert batch["tokens"].shape == (1, layout.num_tokens) and layout.num_tokens % 8 == 0
    assert layout.num_tokens < sum(rollout["total_lengths"])
    assert torch.equal(batch["position_ids"][0], layout.positions)


def test_the_kept_logit_rows_predict_each_response(on_cpu):
    """Row ``p`` of a sample predicts its token ``p + 1``: the kept rows must be each response's, back to back,
    a row several samples share appearing once for each."""
    rollout = _rollout(1)
    batch = _trie_batch(rollout)
    layout, rows = batch["trie_layout"], batch["logits_to_keep"]
    lengths = rollout["response_lengths"]
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    assert batch["response_only_logits"]

    for path, tokens, total, length, start in zip(
        layout.sample_paths, rollout["tokens"], rollout["total_lengths"], lengths, starts, strict=True
    ):
        assert torch.equal(layout.tokens[path], tokens)
        assert torch.equal(layout.positions[path], torch.arange(total))
        assert torch.equal(rows[start : start + length], path[total - length - 1 : total - 1])
    assert len(set(rows.tolist())) < len(rows)


def test_every_pass_lays_out_each_micro_batch_alike(on_cpu):
    """The log-prob passes and the optimizer steps must score each micro-batch on the same row."""
    rollout = _rollout(2)
    num_samples = len(rollout["tokens"])
    halves = [list(range(num_samples // 2)), list(range(num_samples // 2, num_samples))]
    iterator = _trie_iterator(rollout, halves)
    first = [_trie_batch(rollout, iterator)["trie_layout"] for _ in halves]
    iterator.reset()

    for half, layout in zip(halves, first, strict=True):
        again = _trie_batch(rollout, iterator)["trie_layout"]
        assert torch.equal(again.tokens, layout.tokens) and torch.equal(again.subtree_ends, layout.subtree_ends)
        assert layout.num_tokens >= max(rollout["total_lengths"][i] for i in half)
        assert len(layout.sample_indices) == len(half)


def test_get_batch_fetches_the_fields_a_trie_row_needs(on_cpu):
    rollout = _rollout(6)
    batch = _trie_batch(rollout, keys=["tokens", "loss_masks"])

    assert batch["response_lengths"] == rollout["response_lengths"]
    assert batch["logits_to_keep"].numel() == sum(rollout["response_lengths"])


def test_a_sample_without_a_prompt_token_is_refused():
    with pytest.raises(ValueError, match="at least one prompt token"):
        pack_trie_row([[5, 6, 7]], [3], pad_multiple=1)


class _PeerMax:
    """``all_reduce(MAX)`` against one DP peer that packed ``peer_counts`` tries per step."""

    def __init__(self, peer_counts):
        self.peer_counts = peer_counts

    def all_reduce(self, tensor, group, op):
        tensor.copy_(torch.maximum(tensor, torch.tensor(self.peer_counts, dtype=tensor.dtype)))


def _schedule(monkeypatch, rollout, *, peer_counts, num_steps=1, max_tokens=10_000):
    monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(data_utils.GeneralPGUtil, "create", lambda group: _PeerMax(peer_counts))
    return schedule_trie_micro_batches(
        rollout,
        num_steps=num_steps,
        num_local_gbs=len(rollout["tokens"]) // num_steps,
        max_tokens_per_gpu=max_tokens,
        dp_group=None,
    )


def _row_sizes(rollout: dict, micro_batches: list[list[int]]) -> list[int]:
    """The tokens of each micro-batch's trie row, as ``get_batch`` lays it out."""
    return [
        trie_row_layout(
            {key: [rollout[key][i] for i in rows] for key in TRIE_ROW_KEYS if key in rollout}, pad_multiple=1
        ).num_tokens
        for rows in micro_batches
    ]


def test_a_step_packs_into_tries_within_the_token_budget(monkeypatch):
    rollout = _rollout(4, num_prompts=4)
    budget = max(rollout["total_lengths"]) + 10
    micro_batches, counts = _schedule(monkeypatch, rollout, peer_counts=[0], max_tokens=budget)

    assert counts == [len(micro_batches)] and len(micro_batches) > 1
    assert sorted(i for micro_batch in micro_batches for i in micro_batch) == list(range(len(rollout["tokens"])))
    assert max(_row_sizes(rollout, micro_batches)) <= budget


def test_tries_split_to_match_a_dp_peer_with_more_micro_batches(monkeypatch):
    rollout = _rollout(5, num_prompts=2)
    micro_batches, counts = _schedule(monkeypatch, rollout, peer_counts=[4])

    assert counts == [4] and len(micro_batches) == 4
    assert sorted(i for micro_batch in micro_batches for i in micro_batch) == list(range(len(rollout["tokens"])))


def test_each_step_keeps_its_samples_but_hands_each_rank_a_contiguous_block():
    num_samples, dp_size, global_batch_size = 21, 2, 8
    blocks = _step_block_partitions(num_samples, dp_size=dp_size, global_batch_size=global_batch_size)
    strided = [list(range(rank, num_samples, dp_size)) for rank in range(dp_size)]
    local = global_batch_size // dp_size

    for step in range(num_samples // global_batch_size):
        window = slice(step * local, (step + 1) * local)
        assert sorted(i for rank in blocks for i in rank[window]) == sorted(
            i for rank in strided for i in rank[window]
        )
        for rank in blocks:
            assert rank[window] == list(range(rank[window][0], rank[window][0] + local))
    assert sorted(i for rank in blocks for i in rank) == list(range(num_samples))


def _trie_args(**overrides):
    values = dict(
        train_backend="fsdp",
        qkv_format="thd",
        true_on_policy_mode=False,
        multi_lora=False,
        loss_type="policy_loss",
        enable_witness=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=8192,
        balance_data=False,
        use_rollout_routing_replay=False,
        use_output_store=False,
        multimodal_keys=None,
        multimodal_token_space_processing=False,
    )
    return SimpleNamespace(**(values | overrides))


@pytest.mark.parametrize(
    "overrides",
    [{}, {"multimodal_keys": {"image": "images"}, "multimodal_token_space_processing": True}],
    ids=["text", "media_in_token_space"],
)
def test_trie_packing_accepts_a_supported_run(overrides):
    validate_trie_packing_args(_trie_args(**overrides))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"train_backend": "megatron"}, "--train-backend"),
        ({"multi_lora": True}, "--multi-lora-n-adapters"),
        ({"enable_witness": True}, "--enable-witness"),
        ({"loss_type": "custom_loss"}, "custom_loss"),
        ({"use_dynamic_batch_size": False}, "--use-dynamic-batch-size"),
        ({"balance_data": True}, "--balance-data"),
        ({"multimodal_keys": {"image": "images"}}, "--multimodal-token-space-processing"),
    ],
)
def test_trie_packing_refuses_what_it_does_not_implement(override, message):
    with pytest.raises(ValueError, match=message):
        validate_trie_packing_args(_trie_args(**override))


_IMAGE = 99


def _rebuilt(inputs: dict[str, torch.Tensor], items: list[MediaItem]) -> Future:
    build = Future()
    build.set_result(token_space_media_process._SampleBuild(inputs, None, items))
    return build


def test_the_token_budget_holds_for_samples_whose_images_differ(monkeypatch):
    """Placeholders of different images have one id; the schedule must not count them as shared."""
    rng = random.Random(0)
    system = [rng.randrange(1, 50) for _ in range(10)]
    tokens, multimodal = [], []
    for _ in range(8):
        tokens.append(torch.tensor(system + [_IMAGE] * 8 + [rng.randrange(1, 50) for _ in range(6)]))
        multimodal.append({"pixel_values": torch.randn(8, 4), "image_grid_thw": torch.tensor([[1, 2, 4]])})
    # each sample's one image: its placeholders, and its rows of the sample's tensors
    spans, rows = ((len(system), len(system) + 8),), {"pixel_values": (0, 8), "image_grid_thw": (0, 1)}
    rollout = {
        "tokens": tokens,
        "total_lengths": [len(sample) for sample in tokens],
        "response_lengths": [3] * len(tokens),
        "loss_masks": [torch.ones(3, dtype=torch.int)] * len(tokens),
        # each sample's finished token-space build, one image its one item
        "multimodal_train_inputs": [
            _rebuilt(media, [MediaItem.from_rows(_IMAGE, spans, rows, media)]) for media in multimodal
        ],
    }
    rollout.update(trie_sample_fields(rollout))  # as get_data_iterator does
    assert rollout["trie_packing_keys"] == trie_packing_keys(tokens, media=rollout["trie_media_items"])
    budget = max(rollout["total_lengths"]) + 10
    micro_batches, _ = _schedule(monkeypatch, rollout, peer_counts=[0], max_tokens=budget)

    assert max(_row_sizes(rollout, micro_batches)) <= budget


def test_the_token_budget_holds_for_samples_whose_routing_differs(monkeypatch):
    """Samples their rollouts routed apart share no token; the schedule must not count those tokens as shared."""
    rng = random.Random(0)
    shared = torch.tensor([rng.randrange(1, 50) for _ in range(30)])
    tokens = [shared] * 8
    routed_experts = [torch.full((len(shared) - 1, 2, 2), sample) for sample in range(8)]
    rollout = {
        "tokens": tokens,
        "total_lengths": [len(sample) for sample in tokens],
        "response_lengths": [3] * len(tokens),
        "loss_masks": [torch.ones(3, dtype=torch.int)] * len(tokens),
        "rollout_routed_experts": routed_experts,
    }
    rollout.update(trie_sample_fields(rollout))  # as get_data_iterator does
    assert rollout["trie_packing_keys"] == trie_packing_keys(tokens, routed_experts=routed_experts)
    budget = 3 * len(shared)
    micro_batches, _ = _schedule(monkeypatch, rollout, peer_counts=[0], max_tokens=budget)

    assert max(_row_sizes(rollout, micro_batches)) <= budget


def test_text_samples_pack_on_tokens_without_inline_routing_rows():
    """Without routing replay, or with its rows in the output store (read per micro-batch), samples pack on tokens."""
    rollout = _rollout(4, num_prompts=2)
    assert trie_sample_fields(rollout) == {}
    segments = [RoutedExpertsSegments() for _ in rollout["tokens"]]
    assert trie_sample_fields(rollout | {"rollout_routed_experts": segments}) == {}
