"""Weight syncs to an engine serving Ergo's MXFP4 release send each routed-expert slab in the release's layout and
every other weight as it converts."""

import pytest
import torch

from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace
from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf
from miles.backends.megatron_utils.megatron_to_hf.processors import quantize_params
from miles.utils.args.runtime import TrainerConfig
from miles.utils.mxfp4 import E2M1_MAX, E2M1_VALUES, MXFP4_GROUP_SIZE, dequantize_mxfp4

HIDDEN, EXPERT_WIDTH = 64, 96
MXFP4_CONFIG = {"quant_method": "mxfp4"}
ARGS = TrainerConfig.model_construct(
    backend=MegatronArgsNamespace(
        vocab_size=128, hidden_size=HIDDEN, num_attention_heads=2, num_query_groups=1, kv_channels=32
    )
)


def _mxfp4_representable(rows: int, cols: int) -> torch.Tensor:
    """E2M1 values times one power of two per 32-element block; each block reaches E2M1_MAX, so MXFP4 stores it
    exactly."""
    generator = torch.Generator().manual_seed(rows * cols)
    blocks = torch.tensor(E2M1_VALUES)[
        torch.randint(len(E2M1_VALUES), (rows, cols // MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE), generator=generator)
    ]
    blocks[..., 0] = E2M1_MAX
    signs = torch.randint(2, blocks.shape, generator=generator) * 2 - 1
    powers = torch.exp2(torch.randint(-8, 0, (rows, cols // MXFP4_GROUP_SIZE, 1), generator=generator).float())
    return (signs * blocks * powers).reshape(rows, cols).to(torch.bfloat16)


@pytest.mark.parametrize(
    ("linear", "stack", "shape"),
    [
        ("linear_fc1", "up_proj", (EXPERT_WIDTH, HIDDEN)),
        ("linear_fc2", "down_proj", (HIDDEN, EXPERT_WIDTH)),
    ],
)
def test_routed_expert_syncs_as_the_release_packs_it(linear, stack, shape):
    """Packed E2M1 [experts, out, in / 2] and UE8M0 scales [experts, out, in / 32] under `<stack>_scale[e:e+1]`,
    both uint8, decoding to the trainer's weight."""
    weight = _mxfp4_representable(*shape)

    converted = convert_to_hf(
        ARGS, "ergo", f"module.module.decoder.layers.1.mlp.experts.{linear}.weight3", weight, MXFP4_CONFIG
    )

    assert [name for name, _ in converted] == [
        f"layers.1.feed_forward.{stack}[3:4]",
        f"layers.1.feed_forward.{stack}_scale[3:4]",
    ]
    (_, packed), (_, scale) = converted
    out_features, in_features = shape
    assert packed.dtype == scale.dtype == torch.uint8
    assert packed.shape == (1, out_features, in_features // 2)
    assert scale.shape == (1, out_features, in_features // MXFP4_GROUP_SIZE)
    assert torch.equal(dequantize_mxfp4(packed, scale, MXFP4_GROUP_SIZE), weight.unsqueeze(0))


@pytest.mark.parametrize(
    ("megatron_name", "shape"),
    [
        ("decoder.layers.0.mlp.linear_fc1.weight", (2 * EXPERT_WIDTH, HIDDEN)),
        ("decoder.layers.1.mlp.shared_experts.linear_fc1.weight", (EXPERT_WIDTH, HIDDEN)),
        ("decoder.layers.1.self_attention.linear_proj.weight", (HIDDEN, HIDDEN)),
    ],
)
def test_other_weights_sync_as_converted(megatron_name, shape):
    weight = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    name = f"module.module.{megatron_name}"

    converted = convert_to_hf(ARGS, "ergo", name, weight, MXFP4_CONFIG)

    [(expected_name, expected)] = convert_to_hf(ARGS, "ergo", name, weight)
    [(actual_name, actual)] = converted
    assert actual_name == expected_name
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_routed_expert_outside_an_expert_slab_is_rejected():
    """A model whose routed experts are not Ergo slabs fails instead of sending bf16 experts to an MXFP4 engine."""
    weight = torch.zeros(EXPERT_WIDTH, HIDDEN, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="Not an Ergo expert slab"):
        quantize_params(
            ARGS,
            "module.module.decoder.layers.1.mlp.experts.linear_fc1.weight3",
            [("model.layers.1.mlp.experts.3.up_proj.weight", weight)],
            MXFP4_CONFIG,
        )
