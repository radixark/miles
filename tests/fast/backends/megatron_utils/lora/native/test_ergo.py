"""Ergo's packed wqkv adapter: TP-sharded B in MCore's per-group layout <-> the HF [q | k | v] packed lora_B."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.registry import MODEL_SPECS
from miles.backends.megatron_utils.lora.native.spec.attention import LoRAPackedQKV
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles_plugins.models.ergo import weight_mapping

NUM_HEADS, NUM_GROUPS, HEAD_DIM, HIDDEN, RANK = 8, 4, 16, 32, 4
PREFIX = "model.layers.0.attention."


class _Gather:
    """One rank's ParallelGather; `resolve_all` concatenates every rank's requests as the TP all-gather does."""

    def __init__(self):
        self.requests, self.resolved = [], {}

    def request(self, local, cat_dim):
        index = len(self.requests)
        self.requests.append((local, cat_dim))
        return lambda: self.resolved[index]


def _resolve_all(gathers):
    for index, (_, cat_dim) in enumerate(gathers[0].requests):
        full = torch.cat([gather.requests[index][0] for gather in gathers], dim=cat_dim)
        for gather in gathers:
            gather.resolved[index] = full


def _adapter(tp_size: int, tp_rank: int) -> LoRAPackedQKV:
    config = SimpleNamespace(
        num_attention_heads=NUM_HEADS, num_query_groups=NUM_GROUPS, kv_channels=HEAD_DIM, sequence_parallel=False
    )
    context = AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=8, dropout=0.0, target_modules=None),
        transformer_config=config,
        tp_size=tp_size,
        tp_rank=tp_rank,
        naming=None,
    )
    rows = (NUM_HEADS + 2 * NUM_GROUPS) * HEAD_DIM
    return LoRAPackedQKV(
        hf_prefix=PREFIX,
        projection=ProjectionSpec("wqkv", "qkv", ShardLayout.COLUMN),
        reference=torch.empty(rows // tp_size, HIDDEN),
        context=context,
        in_features=HIDDEN,
        out_features=rows // tp_size,
    )


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_packed_qkv_round_trips_and_matches_the_host_layout(tp_size):
    torch.manual_seed(0)
    full = {
        f"{PREFIX}wqkv.lora_A.weight": torch.randn(RANK, HIDDEN),
        f"{PREFIX}wqkv.lora_B.weight": torch.randn((NUM_HEADS + 2 * NUM_GROUPS) * HEAD_DIM, RANK),
    }
    adapters = [_adapter(tp_size, rank) for rank in range(tp_size)]
    # the host's rows are the checkpoint's wqkv regrouped per KV group, then TP-chunked
    host_layout = weight_mapping.ErgoShapes(NUM_HEADS, NUM_GROUPS, HEAD_DIM, RANK)
    host_b = weight_mapping.to_megatron(
        "decoder.layers.0.self_attention.linear_qkv.weight", full[f"{PREFIX}wqkv.lora_B.weight"], host_layout
    ).chunk(tp_size)
    for rank, adapter in enumerate(adapters):
        for parameter, tensor in adapter.load_plan(full.__getitem__):
            parameter.data.copy_(tensor)
        assert torch.equal(adapter.qkv_B.data, host_b[rank])

    gathers = [_Gather() for _ in adapters]
    plans = [adapter.export_plan(gather) for adapter, gather in zip(adapters, gathers, strict=True)]
    _resolve_all(gathers)
    for plan in plans:
        exported = {name: tensor() if callable(tensor) else tensor for name, tensor in plan}
        assert exported.keys() == full.keys()
        for name, tensor in exported.items():
            assert torch.equal(tensor, full[name]), name


def test_ergo_spec_adapts_attention_and_shared_expert_only():
    spec = MODEL_SPECS["ergo"]
    assert spec.attaches("model.layers.3.attention.wqkv") and spec.attaches("model.layers.3.attention.wo")
    assert spec.attaches("model.layers.1.feed_forward.shared_up_proj")
    assert spec.attaches("model.layers.1.feed_forward.shared_down_proj")
    assert not spec.attaches("model.layers.0.feed_forward.up")
    assert not spec.attaches("model.layers.1.feed_forward.up_proj")
