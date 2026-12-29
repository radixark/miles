import numpy as np
import pytest
import safetensors.numpy

from miles.utils.disk_delta import CheckpointIndex


def test_checkpoint_index_validates_and_reads_tensors(tmp_path):
    expected = np.arange(6, dtype=np.float16).reshape(2, 3)
    safetensors.numpy.save_file({"weight": expected}, tmp_path / "model.safetensors")
    index = CheckpointIndex(str(tmp_path))

    assert "weight" in index and "missing" not in index
    index.validate("weight", dtype="F16", shape=(2, 3), nbytes=12)
    with pytest.raises(ValueError, match="absent from the canonical checkpoint"):
        index.validate("missing", dtype="F16", shape=(2, 3), nbytes=12)
    with pytest.raises(ValueError, match="has dtype=F16; trainer emitted dtype=BF16"):
        index.validate("weight", dtype="BF16", shape=(2, 3), nbytes=12)
    with pytest.raises(ValueError, match=r"has shape=\(2, 3\); trainer emitted shape=\(3, 2\)"):
        index.validate("weight", dtype="F16", shape=(3, 2), nbytes=12)
    with pytest.raises(ValueError, match="has 12 bytes; its declared layout requires 24"):
        index.validate("weight", dtype="F16", shape=(2, 3), nbytes=24)

    np.testing.assert_array_equal(index.read("weight"), expected.view(np.uint8).reshape(-1))

    with open(tmp_path / "model.safetensors", "r+b") as f:
        f.truncate((tmp_path / "model.safetensors").stat().st_size - 1)
    with pytest.raises(ValueError, match="requires 12 bytes; read 11"):
        index.read("weight")
