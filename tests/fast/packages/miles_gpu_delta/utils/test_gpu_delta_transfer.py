"""Batched H2D copy admission without CUDA."""

import numpy as np
import pytest

from miles_gpu_delta.utils import transfer


@pytest.mark.parametrize("stream", [0, type("LegacyStream", (), {"cuda_stream": 0})()])
def test_batch_memcpy_rejects_the_legacy_null_stream_before_the_driver(monkeypatch, stream):
    monkeypatch.setattr(transfer, "_batch_memcpy_loader", lambda: pytest.fail("the driver must not be called"))
    spans = np.ones(1, dtype=np.uint64)
    with pytest.raises(ValueError, match="legacy NULL stream"):
        transfer.batch_memcpy_h2d_async(spans, spans, spans, 0, stream)
