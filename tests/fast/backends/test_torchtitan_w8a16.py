import json
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

pytest.importorskip("torchtitan")

from torchtitan.models.common.linear import GroupedLinear, Linear  # noqa: E402

from miles.backends.torchtitan_utils import w8a16  # noqa: E402
from miles.utils.hf_utils.weight_mapping import is_fp8_checkpoint  # noqa: E402

FP8 = torch.float8_e4m3fn


def _quantized(shape: tuple[int, ...], seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random FP8 values and block scales of a weight of ``shape``."""
    generator = torch.Generator().manual_seed(seed)
    qvalues = (torch.randn(shape, generator=generator) * 40).to(FP8)
    scale_inv = torch.rand(w8a16.scale_shape(shape), generator=generator) * 1e-2 + 1e-4
    return qvalues, scale_inv


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def _dequantize_by_block(qvalues: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """tools/fp8_cast_bf16.py's formula, one 2D block at a time."""
    out = torch.empty(qvalues.shape, dtype=torch.bfloat16)
    rows, cols = qvalues.shape
    for i in range(0, rows, w8a16.BLOCK_SIZE):
        for j in range(0, cols, w8a16.BLOCK_SIZE):
            block = qvalues[i : i + w8a16.BLOCK_SIZE, j : j + w8a16.BLOCK_SIZE].float()
            scale = scale_inv[i // w8a16.BLOCK_SIZE, j // w8a16.BLOCK_SIZE]
            out[i : i + w8a16.BLOCK_SIZE, j : j + w8a16.BLOCK_SIZE] = (block * scale).bfloat16()
    return out


@pytest.mark.parametrize("shape", [(256, 384), (300, 130), (64, 512)])
def test_dequantize_matches_the_cast_tool_formula_bit_for_bit(shape):
    qvalues, scale_inv = _quantized(shape)
    assert scale_inv.shape == (-(-shape[0] // 128), -(-shape[1] // 128))

    got = w8a16.dequantize(qvalues, scale_inv)

    assert got.dtype == torch.bfloat16
    assert torch.equal(_bits(got), _bits(_dequantize_by_block(qvalues, scale_inv)))
    # FSDP hands the projection the FP8 values in bf16, which holds each of them exactly
    assert torch.equal(_bits(w8a16.dequantize(qvalues.bfloat16(), scale_inv)), _bits(got))


def test_dequantize_keeps_leading_dims_of_stacked_and_grouped_weights():
    qvalues, scale_inv = _quantized((3, 2, 256, 128))

    got = w8a16.dequantize(qvalues, scale_inv)

    for e in range(3):
        for p in range(2):
            assert torch.equal(_bits(got[e, p]), _bits(_dequantize_by_block(qvalues[e, p], scale_inv[e, p])))


def test_w8a16_linear_computes_with_the_dequantized_weight():
    cls = w8a16.w8a16_class(Linear)
    assert cls is w8a16.w8a16_class(Linear) and cls.__name__ == "W8A16Linear"
    module = cls(cls.Config(in_features=384, out_features=256, bias=False))
    assert module.weight.dtype == FP8 and not module.weight.requires_grad
    assert module.weight_scale_inv is None and "weight_scale_inv" not in module.state_dict()
    qvalues, scale_inv = _quantized((256, 384))
    module.weight.data.copy_(qvalues)
    module.weight_scale_inv = scale_inv
    x = torch.randn(5, 384).bfloat16()

    # as FSDP does it: the unsharded weight arrives in bf16
    out = module._linear(x, module.weight.bfloat16(), None)

    assert torch.equal(_bits(out), _bits(F.linear(x, w8a16.dequantize(qvalues, scale_inv))))
    assert torch.equal(_bits(w8a16.effective_weight(module)), _bits(w8a16.dequantize(qvalues, scale_inv)))


def test_effective_weight_of_a_plain_projection_is_its_weight():
    module = Linear(Linear.Config(in_features=8, out_features=4, bias=False))

    assert w8a16.effective_weight(module) is module.weight


def test_w8a16_grouped_linear_dequantizes_before_the_grouped_matmul(monkeypatch):
    cls = w8a16.w8a16_class(GroupedLinear)
    module = cls(cls.Config(group_size=3, in_features=128, out_features=256, num_linears=2))
    assert module.weight.dtype == FP8 and module.weight.shape == (3, 2, 256, 128)
    qvalues, scale_inv = _quantized((3, 2, 256, 128))
    module.weight_scale_inv = scale_inv
    seen = {}

    def grouped_mm(self, *, input_RI, weight_EOI, offsets_E):
        seen["weight"] = weight_EOI
        return input_RI

    monkeypatch.setattr(GroupedLinear, "_grouped_mm", grouped_mm)

    module._grouped_mm(input_RI=torch.zeros(1, 128), weight_EOI=qvalues.bfloat16().flatten(1, -2), offsets_E=None)

    assert seen["weight"].shape == (3, 512, 128)
    assert torch.equal(_bits(seen["weight"]), _bits(w8a16.dequantize(qvalues, scale_inv).flatten(1, -2)))


class _Adapter:
    """Splits a grouped ``[E, 2, O, I]`` weight into per-expert gate / up tensors, for the experts a rank holds."""

    hf_experts_key_fragment = "mlp.experts"

    def __init__(self, local_experts: list[int] | None = None):
        self.local_experts = local_experts

    def to_hf(self, state_dict):
        ((key, value),) = state_dict.items()
        layer = key.split(".")[1]
        # a rank's own weight has only its experts' rows; a whole (index) tensor has every expert's
        experts = self.local_experts if value.shape[0] == len(self.local_experts or []) else range(value.shape[0])
        out = {}
        for row, expert in enumerate(experts):
            out[f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"] = value[row, 0]
            out[f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight"] = value[row, 1]
        return out


def test_load_scales_places_each_hf_scale_and_keeps_only_the_local_experts(tmp_path):
    num_experts, local = 4, [2, 3]
    scales = {
        f"model.layers.5.mlp.experts.{e}.{name}.weight_scale_inv": torch.full((2, 1), float(10 * e + p))
        for e in range(num_experts)
        for p, name in enumerate(("gate_proj", "up_proj"))
    }
    save_file(scales, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model-00001-of-00001.safetensors" for name in scales}})
    )
    assert is_fp8_checkpoint(str(tmp_path))
    cls = w8a16.w8a16_class(GroupedLinear)
    projection = cls(cls.Config(group_size=num_experts, in_features=128, out_features=256, num_linears=2))
    # what a rank holds under expert parallelism: its experts' rows only
    projection.weight = torch.nn.Parameter(torch.zeros(len(local), 2, 256, 128, dtype=FP8), requires_grad=False)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleDict({"5": torch.nn.ModuleDict({"w13": projection})})

    class _RankAdapter(_Adapter):
        def to_hf(self, state_dict):
            ((key, value),) = state_dict.items()
            return super().to_hf({key.replace(".w13", ""): value})

    w8a16.load_scales([model], _RankAdapter(local), str(tmp_path))

    scale = projection.weight_scale_inv
    assert scale.shape == (len(local), 2, 2, 1) and scale.dtype == torch.float32
    for row, expert in enumerate(local):
        assert torch.equal(scale[row, 0], torch.full((2, 1), float(10 * expert)))
        assert torch.equal(scale[row, 1], torch.full((2, 1), float(10 * expert + 1)))


def test_a_checkpoint_without_scales_is_not_fp8(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a.weight": "f"}}))

    assert not is_fp8_checkpoint(str(tmp_path))
    assert not is_fp8_checkpoint(str(tmp_path / "missing"))


def test_dequantize_refuses_scales_of_another_shape():
    qvalues, scale_inv = _quantized((256, 384))

    # part of the weight (a tensor-parallel shard, a row shard) or another number of experts
    with pytest.raises(ValueError, match="takes block scales of shape"):
        w8a16.dequantize(qvalues[:128], scale_inv)
    with pytest.raises(ValueError, match="takes block scales of shape"):
        w8a16.dequantize(qvalues.expand(2, -1, -1), scale_inv)


def test_dequantize_leaves_its_input_alone():
    qvalues, scale_inv = _quantized((128, 128))
    as_float = qvalues.float()
    before = as_float.clone()

    w8a16.dequantize(as_float, scale_inv)

    assert torch.equal(as_float, before)


def test_a_stacked_grouped_weight_is_dequantized_per_projection_when_rows_do_not_fill_blocks(monkeypatch):
    # 100 rows per projection: flattened to 200 rows, the second projection would start in the middle of a block
    cls = w8a16.w8a16_class(GroupedLinear)
    module = cls(cls.Config(group_size=2, in_features=128, out_features=100, num_linears=2))
    qvalues, scale_inv = _quantized((2, 2, 100, 128))
    assert scale_inv.shape == (2, 2, 1, 1)
    module.weight_scale_inv = scale_inv
    seen = {}
    monkeypatch.setattr(GroupedLinear, "_grouped_mm", lambda self, **kw: seen.update(kw))

    module._grouped_mm(input_RI=None, weight_EOI=qvalues.bfloat16().flatten(1, -2), offsets_E=None)

    expected = torch.stack(
        [torch.stack([_dequantize_by_block(qvalues[e, p], scale_inv[e, p]) for p in range(2)]) for e in range(2)]
    )
    assert torch.equal(_bits(seen["weight_EOI"]), _bits(expected.flatten(1, -2)))


def test_a_grouped_projection_refuses_a_gathered_weight_with_other_experts_than_its_scales():
    cls = w8a16.w8a16_class(GroupedLinear)
    module = cls(cls.Config(group_size=4, in_features=128, out_features=128))
    module.weight_scale_inv = torch.ones(2, 1, 1)

    with pytest.raises(ValueError, match="takes block scales of shape"):
        module._grouped_mm(input_RI=None, weight_EOI=torch.zeros(4, 128, 128).bfloat16(), offsets_E=None)


@pytest.mark.parametrize(
    ("mesh_dim_names", "mesh_shape", "refused"),
    [
        (("dp_shard",), (1,), False),
        (("dp_shard",), (4,), True),
        (("edp_shard", "ep"), (1, 4), False),
        (("edp_shard", "ep"), (2, 4), True),
        (("dp_replicate", "edp_shard", "ep"), (2, 1, 4), False),
    ],
)
def test_only_layouts_that_keep_whole_experts_per_rank_are_accepted(monkeypatch, mesh_dim_names, mesh_shape, refused):
    class _Sharded:
        device_mesh = SimpleNamespace(mesh_dim_names=mesh_dim_names, shape=mesh_shape)

    monkeypatch.setattr(w8a16, "DTensor", _Sharded)

    if refused:
        with pytest.raises(ValueError, match="each rank holds whole experts"):
            w8a16._require_whole_experts_per_rank("layers.3.w13", _Sharded())
    else:
        w8a16._require_whole_experts_per_rank("layers.3.w13", _Sharded())
    w8a16._require_whole_experts_per_rank("layers.3.w13", torch.zeros(1))


def test_an_hf_layout_that_does_not_split_along_whole_blocks_is_refused():
    class _Reshaping:
        def to_hf(self, state_dict):
            ((key, value),) = state_dict.items()
            return {"model.a.weight": value.reshape(-1)}

    class _Dropping:
        def to_hf(self, state_dict):
            ((key, value),) = state_dict.items()
            return {"model.a.weight": value[:1]}

    with pytest.raises(ValueError, match="does not split along whole blocks"):
        w8a16._logical_scale(_Reshaping(), "p", (256, 256), lambda name: torch.ones(2, 2))
    with pytest.raises(ValueError, match="exactly once"):
        w8a16._logical_scale(_Dropping(), "p", (256, 256), lambda name: torch.ones(1, 2))


def test_an_fp8_weight_loaded_by_a_plain_module_is_refused(tmp_path):
    name = "model.layers.5.mlp.gate_proj.weight"
    save_file({name + "_scale_inv": torch.ones(1, 1)}, str(tmp_path / "model.safetensors"))
    # no index file: the names come from the safetensors files themselves
    assert is_fp8_checkpoint(str(tmp_path))
    cls = w8a16.w8a16_class(Linear)
    model = torch.nn.Module()
    model.quantized = cls(cls.Config(in_features=128, out_features=128, bias=False))
    model.plain = Linear(Linear.Config(in_features=128, out_features=128, bias=False))

    class _OneToOne:
        def to_hf(self, state_dict):
            ((key, value),) = state_dict.items()
            return {name if key.startswith("plain") else "model.other.weight": value}

    with pytest.raises(ValueError, match="plain.weight loads the FP8 checkpoint weights"):
        w8a16.load_scales([model], _OneToOne(), str(tmp_path))


def test_a_checkpoint_format_other_than_e4m3_with_128_blocks_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"fmt": "e4m3", "weight_block_size": [32, 32]}})
    )

    with pytest.raises(ValueError, match="128 x 128 block scales"):
        w8a16._require_supported_format(str(tmp_path))

    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"fmt": "e4m3", "weight_block_size": [128, 128]}})
    )
    w8a16._require_supported_format(str(tmp_path))


def _fp8_dir(tmp_path) -> str:
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.mlp.gate_proj.weight_scale_inv": "f"}})
    )
    return str(tmp_path)


def test_an_fp8_checkpoint_without_lora_is_refused_before_the_model_is_built(tmp_path):
    from miles.backends.torchtitan_utils.config import build_trainer_config

    args = Namespace(backend=Namespace(optimizer="adam"))

    with pytest.raises(ValueError, match="only as a frozen LoRA base"):
        build_trainer_config(args, hf_assets_path=_fp8_dir(tmp_path), lr_total_steps=1, dump_subdir="x")


@pytest.mark.parametrize("sends_base", [True, False])
def test_a_run_whose_sync_sends_the_base_is_refused_with_an_fp8_trainer_checkpoint(tmp_path, monkeypatch, sends_base):
    from miles.backends.torchtitan_utils import arguments

    monkeypatch.setattr(arguments, "lora_sync_sends_base", lambda args: sends_base)
    args = Namespace(titan_train_hf_checkpoint=None, hf_checkpoint=_fp8_dir(tmp_path))

    if sends_base:
        with pytest.raises(ValueError, match="cannot export it"):
            arguments._validate_w8a16_base_is_not_synced(args)
    else:
        arguments._validate_w8a16_base_is_not_synced(args)
    # a bf16 copy for the trainer is not W8A16
    arguments._validate_w8a16_base_is_not_synced(
        Namespace(titan_train_hf_checkpoint=str(tmp_path / "bf16"), hf_checkpoint=_fp8_dir(tmp_path))
    )


class _TpShardedWeight:
    """A DTensor stand-in on a ``("dp_shard", "tp")`` mesh, held by TP rank 1 of 2."""

    def __init__(self, shape: tuple[int, ...], tp_placement):
        self.shape = shape
        self.ndim = len(shape)
        self.placements = (Shard(0), tp_placement)
        self.device_mesh = SimpleNamespace(
            mesh_dim_names=("dp_shard", "tp"), size=lambda axis: (4, 2)[axis], get_local_rank=lambda axis: (0, 1)[axis]
        )


@pytest.mark.parametrize(
    ("weight_shape", "tp_placement", "expected_slice"),
    [
        ((512, 256), Shard(0), (slice(2, 4), slice(None))),  # column-parallel wq_b / wkv_b
        ((256, 512), Shard(1), (slice(None), slice(2, 4))),  # row-parallel wo / w2
        ((2, 512, 256), Shard(1), (slice(None), slice(2, 4), slice(None))),  # stacked column-parallel w13
        ((576, 256), Replicate(), (slice(None), slice(None))),  # wkv_a: 576 rows do not fill 128-row blocks
    ],
)
def test_a_dense_projection_keeps_the_scales_of_its_own_tp_shard(
    monkeypatch, weight_shape, tp_placement, expected_slice
):
    monkeypatch.setattr(w8a16, "DTensor", _TpShardedWeight)
    scale_shape = w8a16.scale_shape(weight_shape)
    scale = torch.arange(torch.Size(scale_shape).numel(), dtype=torch.float32).reshape(scale_shape)

    got = w8a16._slice_tp_scale("layers.0.proj", _TpShardedWeight(weight_shape, tp_placement), scale)
    assert torch.equal(got, scale[expected_slice])


@pytest.mark.parametrize(
    ("tp_placement", "message"),
    [
        (Shard(0), "splits 128-element FP8 scale blocks"),  # 384 / 2 = 192 rows per rank
        (_StridedShard(0, split_factor=2), "only contiguous TP sharding"),
    ],
)
def test_a_tp_split_the_block_scales_cannot_follow_is_refused(monkeypatch, tp_placement, message):
    monkeypatch.setattr(w8a16, "DTensor", _TpShardedWeight)
    with pytest.raises(ValueError, match=message):
        w8a16._slice_tp_scale("layers.0.proj", _TpShardedWeight((384, 256), tp_placement), torch.ones(3, 2))
