import json

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("mbridge")
from miles_plugins.mbridge.ergo import _ErgoSafeTensorIO  # noqa: E402

NUM_EXPERTS = 8
STACKS = ("layers.1.feed_forward.up_proj", "layers.1.feed_forward.down_proj")
DENSE = "layers.0.attention.wo"


@pytest.fixture
def tensors():
    torch.manual_seed(0)
    weights = {stack: torch.randn(NUM_EXPERTS, 4, 6, dtype=torch.bfloat16) for stack in STACKS}
    weights[DENSE] = torch.randn(6, 4, dtype=torch.bfloat16)
    return weights


def _write_release_layout(path, tensors):
    """model.safetensors.index.json, each expert stack whole in one shard."""
    shards = {"model-00001.safetensors": [STACKS[0], DENSE], "model-00002.safetensors": [STACKS[1]]}
    for shard, names in shards.items():
        save_file({name: tensors[name].contiguous() for name in names}, path / shard)
    weight_map = {name: shard for shard, names in shards.items() for name in names}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _write_export_layout(path, tensors):
    """ergo_export_manifest.json, each expert stack split into two slabs in different shards."""
    half = NUM_EXPERTS // 2
    shards = {"a.safetensors": {DENSE: tensors[DENSE]}, "b.safetensors": {}}
    for stack in STACKS:
        shards["a.safetensors"][f"{stack}[0:{half}]"] = tensors[stack][:half]
        shards["b.safetensors"][f"{stack}[{half}:{NUM_EXPERTS}]"] = tensors[stack][half:]
    manifest = []
    for shard, content in shards.items():
        save_file({name: t.contiguous() for name, t in content.items()}, path / shard)
        manifest += [{"tensor": name, "shard": shard} for name in content]
    (path / "ergo_export_manifest.json").write_text(json.dumps({"shards": manifest}))


@pytest.fixture
def both_layouts(tmp_path, tensors):
    release, export = tmp_path / "release", tmp_path / "export"
    release.mkdir()
    export.mkdir()
    _write_release_layout(release, tensors)
    _write_export_layout(export, tensors)
    return _ErgoSafeTensorIO(str(release)), _ErgoSafeTensorIO(str(export))


def test_release_and_export_layouts_read_the_same_expert_slabs(both_layouts, tensors):
    release, export = both_layouts
    names = [f"{stack}[{e}:{e + 1}]" for stack in STACKS for e in range(NUM_EXPERTS)] + [f"{STACKS[0]}[5:7]", DENSE]
    from_release, from_export = release.load_some_hf_weight(names), export.load_some_hf_weight(names)
    for name in names:
        assert torch.equal(from_release[name], from_export[name]), name
    for e in range(NUM_EXPERTS):
        expected = tensors[STACKS[0]][e : e + 1]
        assert torch.equal(from_release[f"{STACKS[0]}[{e}:{e + 1}]"], expected)
        # the comparison resolves a one-expert offset
        assert not torch.equal(
            from_release[f"{STACKS[0]}[{e}:{e + 1}]"], tensors[STACKS[0]][(e + 1) % NUM_EXPERTS :][:1]
        )


def test_release_layout_rejects_a_slab_past_the_stack(both_layouts):
    release, _ = both_layouts
    with pytest.raises(AssertionError, match="exceeds"):
        release.load_some_hf_weight([f"{STACKS[0]}[{NUM_EXPERTS}:{NUM_EXPERTS + 1}]"])


def test_mxfp4_expert_slab_dequantizes_and_transposes_to_bridge_layout(tmp_path):
    from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4

    in_features, out_features = 64, 12
    torch.manual_seed(1)
    packed = torch.randint(0, 256, (NUM_EXPERTS, out_features, in_features // 2), dtype=torch.uint8)
    scales = torch.randint(120, 135, (NUM_EXPERTS, out_features, in_features // MXFP4_GROUP_SIZE), dtype=torch.uint8)
    shard = "model-00001.safetensors"
    save_file({STACKS[0]: packed, f"{STACKS[0]}_scale": scales}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {STACKS[0]: shard, f"{STACKS[0]}_scale": shard}})
    )

    io = _ErgoSafeTensorIO(str(tmp_path))
    loaded = io.load_some_hf_weight([f"{STACKS[0]}[2:5]"])[f"{STACKS[0]}[2:5]"]

    expected = dequantize_mxfp4(packed[2:5], scales[2:5], MXFP4_GROUP_SIZE).transpose(1, 2)
    assert loaded.dtype == torch.bfloat16
    assert loaded.shape == (3, in_features, out_features)
    assert torch.equal(loaded, expected)
