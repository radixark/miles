"""--response-only-logits: get_batch records the rows that predict each response, the FSDP actor has the model compute
only those, and startup refuses what cannot read them."""

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils import actor as actor_module
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.utils.arguments import validate_response_only_logits_args


@pytest.fixture
def one_rank(monkeypatch):
    state = SimpleNamespace(cp=SimpleNamespace(rank=0, size=1), tp=SimpleNamespace(rank=0, size=1))
    monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)
    monkeypatch.setattr(data_utils.current_platform, "current_device", lambda: torch.device("cpu"))


def _batch(lengths: list[int], responses: list[int]) -> dict:
    rollout = {
        "tokens": [torch.arange(100 * index, 100 * index + length) for index, length in enumerate(lengths)],
        "loss_masks": [torch.ones(response, dtype=torch.int) for response in responses],
        "total_lengths": lengths,
        "response_lengths": responses,
    }
    return data_utils.get_batch(
        data_utils.DataIterator(rollout, micro_batch_size=len(lengths)),
        list(rollout),
        pad_multiplier=7,
        qkv_format="thd",
        response_only_logits=True,
    )


def test_the_kept_rows_predict_each_response_token_in_order(one_rank):
    """Row ``r`` of the packed row predicts token ``r + 1``: the kept rows must predict the responses, back to
    back."""
    lengths, responses = [9, 6, 11, 5], [3, 0, 4, 4]  # an empty response, and one after a single prompt token
    batch = _batch(lengths, responses)

    assert batch["response_only_logits"]
    rows = batch["logits_to_keep"]
    predicted = batch["tokens"][0, rows + 1]
    expected = torch.cat(
        [
            tokens[len(tokens) - response :]
            for tokens, response in zip(batch["unconcat_tokens"], responses, strict=True)
        ]
    )
    assert torch.equal(predicted, expected)


def test_a_response_without_a_prompt_token_is_refused(one_rank):
    with pytest.raises(ValueError, match="at least one prompt token"):
        _batch([4, 3], [2, 3])


def _fsdp_actor():
    actor = object.__new__(actor_module.FSDPTrainRayActor)
    actor.args = SimpleNamespace(trie_packing=False)
    actor.arch_adapter = resolve_arch_adapter(SimpleNamespace(model_type="qwen3"))
    return actor


@pytest.mark.parametrize("response_only_logits", [False, True])
def test_the_fsdp_model_computes_logits_only_at_the_kept_rows(response_only_logits):
    cu_seqlens_host = (0, 3, 5)
    batch = {
        "tokens": torch.zeros(1, 5, dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1]]),
        "cu_seqlens": torch.tensor(cu_seqlens_host, dtype=torch.int32),
        "cu_seqlens_host": cu_seqlens_host,
        "max_seqlen": 3,
        "unconcat_tokens": [torch.zeros(3, dtype=torch.long), torch.zeros(2, dtype=torch.long)],
    }
    if response_only_logits:
        batch |= {"response_only_logits": True, "logits_to_keep": torch.tensor([1, 3])}

    model_args = _fsdp_actor()._get_model_inputs_args(batch)

    if response_only_logits:
        assert model_args["logits_to_keep"] is batch["logits_to_keep"]
    else:
        assert "logits_to_keep" not in model_args


def _args(**overrides) -> Namespace:
    values = dict(
        train_backend="fsdp",
        qkv_format="thd",
        true_on_policy_mode=False,
        multi_lora=False,
        enable_witness=False,
        loss_type="policy_loss",
    )
    return Namespace(**(values | overrides))


def test_an_fsdp_thd_run_takes_response_only_logits():
    validate_response_only_logits_args(_args())


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"train_backend": "megatron"}, "--train-backend fsdp"),
        ({"qkv_format": "bshd"}, "--qkv-format thd"),
        ({"true_on_policy_mode": True}, "--true-on-policy-mode"),
        ({"multi_lora": True}, "--multi-lora-n-adapters"),
        ({"enable_witness": True}, "--enable-witness"),
        ({"loss_type": "custom_loss"}, "custom_loss"),
    ],
)
def test_startup_refuses_what_cannot_read_response_only_logits(override, message):
    with pytest.raises(ValueError, match=message):
        validate_response_only_logits_args(_args(**override))
