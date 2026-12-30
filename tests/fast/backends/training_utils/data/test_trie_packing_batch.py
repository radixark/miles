"""A trie-packed micro-batch must reach the loss exactly as standard packing does."""

import random
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.data import token_space_media_process
from miles.backends.training_utils.data.trie.batch import trie_sample_fields
from miles.backends.training_utils.data.trie.layout import pack_trie_row
from miles.backends.training_utils.data.trie.media import MediaItem, trie_packing_keys
from miles.ray.rollout.train_data_conversion import split_train_data_by_dp
from miles.utils.arguments import validate_trie_packing_args
from miles.utils.dp_schedule import TrainParallelConfig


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
        balance_by_flops=False,
        use_rollout_routing_replay=False,
        use_output_store=False,
        multimodal_keys=None,
        multimodal_token_space_processing=False,
        trie_packing=True,
        data_pad_size_multiplier=4,
        allow_partial_train_step=False,
        sample_without_loss_has_no_gradient=False,
        enable_sample_ownership_checker=False,
        score_untrained_samples=False,
        zero_advantage_has_no_gradient=False,
    )
    return SimpleNamespace(**(values | overrides))


@pytest.mark.parametrize(
    "overrides",
    [{}, {"multimodal_keys": {"image": "images"}, "multimodal_token_space_processing": True}],
    ids=["text", "media_in_token_space"],
)
def test_trie_packing_accepts_a_supported_run(overrides):
    validate_trie_packing_args(_trie_args(balance_data=True, **overrides))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"train_backend": "megatron"}, "--train-backend"),
        ({"multi_lora": True}, "--multi-lora-n-adapters"),
        ({"enable_witness": True}, "--enable-witness"),
        ({"loss_type": "custom_loss"}, "custom_loss"),
        ({"use_dynamic_batch_size": False}, "--use-dynamic-batch-size"),
        ({"multimodal_keys": {"image": "images"}}, "--multimodal-token-space-processing"),
        ({"use_rollout_routing_replay": True, "use_output_store": True}, "--use-output-store"),
        ({"balance_by_flops": True}, "--balance-by-flops"),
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


def test_the_token_budget_holds_for_samples_whose_images_differ():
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
    shards = _shards(
        [row.tolist() for row in tokens],
        columns={"multimodal_inputs": [{"images": [f"/{i}.png"]} for i in range(len(tokens))]},
        multimodal_token_space_processing=True,
        max_tokens_per_gpu=budget,
    )
    for shard in shards:
        assert shard["num_microbatches"] == [4]
        for batch in shard["micro_batch_indices"]:
            rows = [shard["partition"][i] for i in batch]
            layout = pack_trie_row(
                [tokens[i].tolist() for i in rows],
                [3] * len(rows),
                pad_multiple=4,
                packing_keys=[rollout["trie_packing_keys"][i] for i in rows],
            )
            assert layout.num_tokens <= budget


def _shards(tokens, *, dp=2, masks=None, columns=None, **overrides):
    args = _trie_args(**({"global_batch_size": len(tokens), "max_tokens_per_gpu": 7} | overrides))
    parallel = TrainParallelConfig(
        dp_size=dp,
        cp_size=1,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
        share_prefix_min_tokens=1 if args.trie_packing else 0,
    )
    data = {"tokens": tokens, "rollout_ids": list(range(len(tokens)))}
    data.update(columns or {})
    if masks is not None:
        data["loss_masks"] = masks
    return split_train_data_by_dp(args, data, parallel)


@pytest.mark.parametrize("balance", [False, True])
def test_global_packing_groups_interleaved_prefixes_within_each_step(balance):
    tokens = [[1, 2, 3], [4, 5, 6], [1, 2, 7], [4, 5, 8]] * 2
    shards = _shards(tokens, global_batch_size=4, balance_data=balance)
    for shard in shards:
        assert shard["num_microbatches"] == [1, 1]
        assert shard["micro_batch_indices"] == [[0, 1], [2, 3]]
    for step in range(2):
        rows = [shard["partition"][2 * step : 2 * step + 2] for shard in shards]
        assert sorted(rows) == [[i, i + 2] for i in (4 * step, 4 * step + 1)]


def test_padding_limits_the_budget_for_training_and_scoring():
    tokens = [[1, 2, i] for i in range(8)]
    shards = _shards(
        tokens,
        dp=1,
        masks=[[1]] * 4 + [[0]] * 4,
        sample_without_loss_has_no_gradient=True,
        score_untrained_samples=True,
    )
    (shard,) = shards
    assert shard["num_microbatches"] == [2]
    assert shard["num_score_only_microbatches"] == 2
    for batch in shard["micro_batch_indices"]:
        layout = pack_trie_row([shard["tokens"][i] for i in batch], [1] * len(batch), pad_multiple=4)
        assert layout.num_tokens == 4
    assert shard["partition"] == list(range(8))


def test_padding_cannot_push_a_single_sample_over_budget():
    with pytest.raises(ValueError, match="usable width 4"):
        _shards([[1, 2, 3, 4, 5]], dp=1)


def test_dp_alignment_splits_a_single_trie():
    shards = _shards([[1, 2, i] for i in range(4)], max_tokens_per_gpu=8, balance_data=True)
    assert sorted(i for shard in shards for i in shard["partition"]) == list(range(4))
    assert all(shard["micro_batch_indices"] == [[0, 1]] for shard in shards)


def test_balance_data_weighs_distinct_tokens():
    tokens = [[n] * n for n in [8, 7, 6, 6, 5]]
    shards = _shards(tokens, balance_data=True, max_tokens_per_gpu=8)
    for shard in shards:
        assert shard["num_microbatches"] == [2]
        assert sum({len(row) for row in shard["tokens"]}) == 13


def test_trie_packing_refuses_a_training_side_schedule():
    with pytest.raises(ValueError, match="precomputed DP schedule"):
        split_train_data_by_dp(_trie_args(), {}, None)


def test_the_token_budget_holds_for_samples_whose_routing_differs():
    tokens = [[1, 2, 3, 4]] * 4
    experts = [torch.full((3, 2, 2), i, dtype=torch.int32) for i in (0, 1, 0, 1)]
    shards = _shards(tokens, columns={"rollout_routed_experts": [row.numpy() for row in experts]})
    assert sorted(shard["partition"] for shard in shards) == [[0, 2], [1, 3]]
    rollout = {"tokens": list(map(torch.tensor, tokens)), "rollout_routed_experts": experts}
    keys = trie_sample_fields(rollout)["trie_packing_keys"]
    assert keys == trie_packing_keys(rollout["tokens"], routed_experts=experts)
    assert keys[0] == keys[2] != keys[1]
