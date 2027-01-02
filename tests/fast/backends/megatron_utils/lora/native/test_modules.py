"""Unit tests for the native-LoRA adapter modules and forward hooks — no GPU."""

import argparse
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.lora import _require_grad_on_first_activation
from miles.backends.megatron_utils.lora.native.modules import moe as moe_modules
from miles.backends.megatron_utils.lora.native.modules.linear import (
    LoRADraw,
    LoRALinear,
    LoRASplitFC1,
    _GateUpSum,
    attach_adapter_forward,
    build_qkv_permutation,
    derive_lora_seed,
    new_lora_a_parameter,
)
from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC2, LoRASharedExpertsAdapter
from miles.backends.megatron_utils.lora.native.spec.attention import MLAAttentionSpec
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles.utils.args.configs.lora import LoraConfig


class TestBuildQkvPerm:
    def test_mha_single_group(self):
        perm = build_qkv_permutation(num_q_heads=1, num_groups=1, head_dim=2, device="cpu")
        assert perm.tolist() == [0, 1, 2, 3, 4, 5]

    def test_gqa_two_groups_matches_mcore_layout(self):
        perm = build_qkv_permutation(num_q_heads=4, num_groups=2, head_dim=1, device="cpu")
        assert perm.tolist() == [0, 1, 4, 6, 2, 3, 5, 7]

    def test_permutation_is_a_bijection(self):
        nq, ng, hd = 8, 4, 3
        perm = build_qkv_permutation(num_q_heads=nq, num_groups=ng, head_dim=hd, device="cpu")
        total = (nq + 2 * ng) * hd
        assert perm.numel() == total
        assert sorted(perm.tolist()) == list(range(total))

    def test_applied_to_delta_places_projections_per_group(self):
        nq, ng, hd = 4, 2, 1
        perm = build_qkv_permutation(num_q_heads=nq, num_groups=ng, head_dim=hd, device="cpu")
        plain = torch.tensor([[10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 30.0, 31.0]])
        out = plain.index_select(-1, perm)
        assert out.tolist() == [[10.0, 11.0, 20.0, 30.0, 12.0, 13.0, 21.0, 31.0]]

    def test_output_gate_deinterleaves_the_query_slices(self):
        perm = build_qkv_permutation(num_q_heads=2, num_groups=1, head_dim=1, device="cpu", output_gate=True)
        assert perm.tolist() == [0, 2, 1, 3, 4, 5]

    def test_output_gate_permutation_is_a_bijection(self):
        nq, ng, hd = 8, 2, 3
        perm = build_qkv_permutation(num_q_heads=nq, num_groups=ng, head_dim=hd, device="cpu", output_gate=True)
        total = (2 * nq + 2 * ng) * hd
        assert perm.numel() == total
        assert sorted(perm.tolist()) == list(range(total))

    def test_output_gate_applied_to_delta(self):
        perm = build_qkv_permutation(num_q_heads=4, num_groups=2, head_dim=1, device="cpu", output_gate=True)
        plain = torch.tensor([[10.0, 40.0, 11.0, 41.0, 12.0, 42.0, 13.0, 43.0, 20.0, 21.0, 30.0, 31.0]])
        out = plain.index_select(-1, perm)
        assert out.tolist() == [[10.0, 11.0, 40.0, 41.0, 20.0, 30.0, 12.0, 13.0, 42.0, 43.0, 21.0, 31.0]]


class TestFirstActivationGrad:
    """A frozen base plus recomputation is the case that silently trains nothing.

    Every adapter param sits inside a checkpointed block, so unless the block's
    input requires grad, autograd never enters the region and every adapter
    gradient comes back zero while all the sync checks still pass.
    """

    def test_a_frozen_embedding_output_has_no_graph_on_its_own(self):
        embedding = torch.nn.Embedding(4, 3)
        embedding.weight.requires_grad_(False)
        assert not embedding(torch.tensor([0, 1])).requires_grad

    def test_hook_makes_the_first_activation_require_grad(self):
        embedding = torch.nn.Embedding(4, 3)
        embedding.weight.requires_grad_(False)
        model = SimpleNamespace(embedding=embedding)
        assert _require_grad_on_first_activation(model) is embedding
        assert embedding(torch.tensor([0, 1])).requires_grad

    def test_eval_forward_stays_out_of_autograd(self):
        embedding = torch.nn.Embedding(4, 3)
        embedding.weight.requires_grad_(False)
        _require_grad_on_first_activation(SimpleNamespace(embedding=embedding))
        embedding.eval()
        assert not embedding(torch.tensor([0, 1])).requires_grad

    def test_stage_without_an_embedding_is_a_noop(self):
        assert _require_grad_on_first_activation(SimpleNamespace()) is None


class TestLoRAInitMethod:
    def test_cli_accepts_only_implemented_methods(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The production CLI preserves supported initialization methods and rejects others."""
        parser = argparse.ArgumentParser()
        LoraConfig.add_arguments(parser)
        assert parser.parse_args([]).lora_A_init_method == "xavier"
        assert parser.parse_args(["--lora-A-init-method", "kaiming"]).lora_A_init_method == "kaiming"
        with pytest.raises(SystemExit):
            parser.parse_args(["--lora-A-init-method", "orthogonal"])
        assert "invalid choice" in capsys.readouterr().err

    def test_each_method_draws_its_own_distribution(self):
        """A silently substituted method would leave kaiming/normal at xavier's scale."""
        reference = torch.empty(0)
        rank, fan_in = 64, 4096

        def draw(init):
            return new_lora_a_parameter(reference, (rank, fan_in), init=init, draw=LoRADraw("m"), seed=0)

        xavier, kaiming, normal = draw("xavier"), draw("kaiming"), draw("normal")
        assert xavier.abs().max() <= math.sqrt(6 / (rank + fan_in))
        assert kaiming.abs().max() <= 1 / math.sqrt(fan_in)
        assert kaiming.abs().max() > 0.9 / math.sqrt(fan_in)
        torch.testing.assert_close(normal.std().item(), 0.2, atol=5e-3, rtol=0)
        with pytest.raises(KeyError):
            draw("orthogonal")

    def test_an_a_matrix_starts_the_same_however_it_is_split(self):
        """Megatron seeds every TP and EP rank's default generator alike: a draw of the local shape repeated each
        shard's values and sized the fan by the shard (a stack of experts by torch's conv rule)."""
        reference, rank, fan_in, experts = torch.empty(0), 4, 64, 6
        whole = new_lora_a_parameter(reference, (rank, fan_in), init="xavier", draw=LoRADraw("o_proj"), seed=7)
        shards = [
            new_lora_a_parameter(
                reference, (rank, fan_in // 2), init="xavier", draw=LoRADraw("o_proj", shard=i, shards=2), seed=7
            )
            for i in range(2)
        ]
        torch.testing.assert_close(torch.cat(shards, dim=1), whole, rtol=0, atol=0)

        stack = new_lora_a_parameter(
            reference, (experts, rank, fan_in), init="xavier", draw=LoRADraw("experts.w2"), seed=7
        )
        per_rank = [
            new_lora_a_parameter(
                reference,
                (experts // 2, rank, fan_in),
                init="xavier",
                draw=LoRADraw("experts.w2", first_index=3 * i),
                seed=7,
            )
            for i in range(2)
        ]
        torch.testing.assert_close(torch.cat(per_rank), stack, rtol=0, atol=0)
        assert len({expert.detach().numpy().tobytes() for expert in stack}) == experts
        independent = torch.stack(
            [
                nn.init.xavier_uniform_(
                    torch.empty(rank, fan_in),
                    generator=torch.Generator().manual_seed(derive_lora_seed(7, "experts.w2", i)),
                )
                for i in range(experts)
            ]
        )
        torch.testing.assert_close(stack, independent, rtol=0, atol=0)

        served = new_lora_a_parameter(
            reference, (rank, 2 * fan_in), init="xavier", draw=LoRADraw("shared_experts.w2"), seed=7
        )
        sub_experts = [
            new_lora_a_parameter(
                reference,
                (2, rank, fan_in // 2),
                init="xavier",
                draw=LoRADraw("shared_experts.w2", shard=i, shards=2, column_blocks=True),
                seed=7,
            )
            for i in range(2)
        ]
        blocks = [torch.cat([shard[block] for shard in sub_experts], dim=1) for block in range(2)]
        torch.testing.assert_close(torch.cat(blocks, dim=1), served, rtol=0, atol=0)

    def test_adapters_wire_logical_a_draws(self, monkeypatch):
        """Production constructors wire TP-row, EP-grouped, and shared-sub-expert A draws consistently."""
        ref, fan_in, experts = torch.empty(0), 16, 4

        def ctx(tp_size: int = 1, tp_rank: int = 0) -> AttachContext:
            return AttachContext(
                lora=LoRAConfig(rank=4, alpha=8, dropout=0.0, target_modules=None, seed=7),
                transformer_config=SimpleNamespace(hidden_size=fan_in, sequence_parallel=False),
                tp_size=tp_size,
                tp_rank=tp_rank,
                naming=None,
            )

        proj = ProjectionSpec("o_proj", "o", ShardLayout.ROW)
        row_whole = LoRALinear(
            hf_prefix="layers.0.attn.",
            projection=proj,
            reference=ref,
            context=ctx(),
            in_features=fan_in,
            out_features=fan_in,
        )
        row_shards = [
            LoRALinear(
                hf_prefix="layers.0.attn.",
                projection=proj,
                reference=ref,
                context=ctx(2, r),
                in_features=fan_in // 2,
                out_features=fan_in,
            )
            for r in range(2)
        ]
        assert row_shards[1].o_A.lora_draw == LoRADraw("layers.0.attn.o_proj", shard=1, shards=2)
        torch.testing.assert_close(torch.cat([a.o_A for a in row_shards], dim=1), row_whole.o_A, rtol=0, atol=0)

        ep_whole = LoRAGroupedFC2(
            hf_prefix="layers.0.experts.",
            hf_leaf="w2",
            reference=ref,
            context=ctx(),
            num_local_experts=experts,
            moe_intermediate=fan_in,
            width=fan_in,
            is_ep=False,
        )
        ep_shards = []
        for ep_rank in range(2):
            monkeypatch.setattr(moe_modules, "_ep_rank", lambda r=ep_rank: r)
            ep_shards.append(
                LoRAGroupedFC2(
                    hf_prefix="layers.0.experts.",
                    hf_leaf="w2",
                    reference=ref,
                    context=ctx(),
                    num_local_experts=experts // 2,
                    moe_intermediate=fan_in,
                    width=fan_in,
                    is_ep=True,
                )
            )
        assert ep_shards[1].w2_A.lora_draw == LoRADraw("layers.0.experts.w2", first_index=experts // 2)
        torch.testing.assert_close(torch.cat([a.w2_A for a in ep_shards]), ep_whole.w2_A, rtol=0, atol=0)

        shared_whole = LoRASharedExpertsAdapter(
            hf_prefix="layers.0.shared.",
            fc1_reference=ref,
            fc2_reference=ref,
            context=ctx(),
            num_shared=2,
            local_intermediate=fan_in,
        )
        shared_shards = [
            LoRASharedExpertsAdapter(
                hf_prefix="layers.0.shared.",
                fc1_reference=ref,
                fc2_reference=ref,
                context=ctx(2, r),
                num_shared=2,
                local_intermediate=fan_in // 2,
            )
            for r in range(2)
        ]
        assert shared_shards[1].w2_A.lora_draw == LoRADraw("layers.0.shared.w2", shard=1, shards=2, column_blocks=True)
        for block in range(2):
            torch.testing.assert_close(
                torch.cat([a.w2_A[block] for a in shared_shards], dim=1),
                shared_whole.w2_A[block],
                rtol=0,
                atol=0,
            )

    def test_mla_projections_sharing_a_param_prefix_draw_distinct_a_matrices(self):
        """MLA's q_a/kv_a share param_prefix 'a' and q_b/kv_b share 'b' under the same hf_prefix."""
        by_leaf = {binding.projection.hf_leaf: binding.projection for binding in MLAAttentionSpec.layout.singles}
        context = AttachContext(
            lora=LoRAConfig(rank=4, alpha=8, dropout=0.0, target_modules=None, seed=7),
            transformer_config=SimpleNamespace(hidden_size=16, sequence_parallel=False),
            tp_size=1,
            tp_rank=0,
            naming=None,
        )
        reference = torch.empty(0)

        def adapter(leaf):
            return LoRALinear(
                hf_prefix="model.layers.0.self_attn.",
                projection=by_leaf[leaf],
                reference=reference,
                context=context,
                in_features=16,
                out_features=8,
            )

        assert not torch.equal(adapter("q_a_proj").a_A, adapter("kv_a_proj_with_mqa").a_A)
        assert not torch.equal(adapter("q_b_proj").b_A, adapter("kv_b_proj").b_A)


class _TELayerNormLinear(nn.Module):
    """TE LayerNormLinear's contract: a LayerNorm with bias here, so a recomputed RMSNorm cannot match."""

    def __init__(self, out_features, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.layer_norm_weight = nn.Parameter(torch.rand(in_features) + 0.5)
        self.layer_norm_bias = nn.Parameter(torch.randn(in_features))
        self.return_layernorm_output = False
        self.return_layernorm_output_gathered = False
        self.te_return_bias = False

    def normed(self, x):
        return F.layer_norm(x, x.shape[-1:], self.layer_norm_weight, self.layer_norm_bias)

    def forward(self, x):
        normed = self.normed(x)
        out = normed @ self.weight.t()
        return ((out, normed) if self.return_layernorm_output else out), None


def test_a_column_adapter_reads_its_fused_norm_hosts_own_norm_output():
    """The adapter must see exactly the activation the base GEMM sees, whatever the norm is."""
    host = _TELayerNormLinear(4, 6)
    context = AttachContext(
        lora=LoRAConfig(rank=2, alpha=2, dropout=0.0, target_modules=None),
        transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    adapter = LoRALinear(
        hf_prefix="model.layers.0.mlp.",
        projection=ProjectionSpec("up_proj", "up", ShardLayout.COLUMN),
        reference=host.weight,
        context=context,
        in_features=6,
        out_features=4,
    )
    with torch.no_grad():
        adapter.up_A.normal_()
        adapter.up_B.normal_()
    attach_adapter_forward(host, adapter)
    x = torch.randn(3, 6)

    out, bias = host(x)

    assert bias is None
    expected = host.normed(x) @ (host.weight + context.lora.scale * adapter.up_B @ adapter.up_A).t()
    torch.testing.assert_close(out, expected)
    assert host.return_layernorm_output and not host.return_layernorm_output_gathered


def _split_fc1(dtype, active=("gate", "up")):
    host = _TELayerNormLinear(10, 8).to(dtype).requires_grad_(False)
    context = AttachContext(
        lora=LoRAConfig(rank=3, alpha=4.875, dropout=0.0, target_modules=None),
        transformer_config=SimpleNamespace(hidden_size=8, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    adapter = LoRASplitFC1(
        hf_prefix="model.layers.0.mlp.",
        reference=host.weight,
        context=context,
        projections=tuple(ProjectionSpec(f"{name}_proj", name, ShardLayout.COLUMN) for name in active),
        inter_local=5,
    )
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.normal_()
    attach_adapter_forward(host, adapter)
    return host, adapter


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(8,), (0, 1, 8), (2, 8), (7, 2, 8)])
@pytest.mark.parametrize("recompute", [False, True])
def test_split_fc1_adds_both_projections_without_materializing_the_delta(dtype, shape, recompute, monkeypatch):
    host, adapter = _split_fc1(dtype)
    x = torch.randn(*shape, dtype=dtype, requires_grad=True)
    normed = host.normed(x)
    expected = adapter.add_delta(normed @ host.weight.t(), adapter(normed, host))
    grad = torch.randn(*expected.shape, 2, dtype=dtype)[..., 0]
    params = (x, *adapter.parameters())
    expected_grads = torch.autograd.grad(expected, params, grad)

    # Catch accidentally routing the attached adapter through the full-width concatenate again.
    monkeypatch.setattr(adapter, "project_up", lambda _: pytest.fail("materialized the delta"))
    actual, bias = checkpoint(host, x, use_reentrant=True) if recompute else host(x)
    assert bias is None
    actual.backward(grad)
    assert torch.equal(actual, expected)
    for param, reference in zip(params, expected_grads, strict=True):
        assert torch.equal(param.grad, reference)


@pytest.mark.parametrize("active", [("gate",), ("up",), ("gate", "up")])
def test_split_fc1_keeps_partial_projections_and_autocast_on_the_standard_path(active, monkeypatch):
    host, adapter = _split_fc1(torch.float32, active)
    monkeypatch.setattr(_GateUpSum, "apply", lambda *args: pytest.fail("unexpected fused sum"))
    x = torch.randn(4, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=len(active) == 2):
        normed = host.normed(x)
        expected = adapter.add_delta(normed @ host.weight.t(), adapter(normed, host))
        actual, _ = host(x)
    torch.testing.assert_close(actual, expected)


def test_split_fc1_preserves_hooks_registered_after_attachment():
    host, adapter = _split_fc1(torch.float32)
    x = torch.randn(4, 8, requires_grad=True)
    seen = []
    adapter.register_forward_hook(lambda module, inputs, delta: delta * 0)
    adapter.register_full_backward_hook(lambda module, grad_in, grad_out: seen.append(grad_out[0]))
    out, _ = host(x)
    torch.testing.assert_close(out, host.normed(x) @ host.weight.t())
    out.sum().backward()
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], torch.full_like(out, adapter.context.lora.scale))


def test_global_module_hooks_see_the_split_fc1_adapter():
    host, adapter = _split_fc1(torch.float32)
    seen = []
    with nn.modules.module.register_module_forward_hook(lambda module, inputs, output: seen.append(module)):
        host(torch.randn(4, 8))
    assert adapter in seen


def test_gate_up_sum_gradients():
    inputs = [
        torch.randn(*shape, dtype=torch.double, requires_grad=True) for shape in [(3, 8), (3, 4), (4, 2), (4, 2)]
    ]
    assert torch.autograd.gradcheck(_GateUpSum.apply, (*inputs, 1.625))
    assert torch.autograd.gradgradcheck(_GateUpSum.apply, (*inputs, 1.625))
