from argparse import Namespace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from miles.backends.megatron_utils.update_weight.hf_weight_iterator import MegatronHfWeightIteratorBase
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement


class _Iterator(MegatronHfWeightIteratorBase):
    def _iter_hf_param_units(self, weights, *, materialize):
        yield from ([named] for named in weights.items())

    def _iter_pp_local_lora(self, adapter):
        return []


@pytest.mark.parametrize("mode,norm_dtype", [("disk-delta", torch.float32), ("broadcast", torch.bfloat16)])
def test_only_disk_delta_sends_weights_in_the_checkpoint_dtype(
    tmp_path: Path, mode: str, norm_dtype: torch.dtype
) -> None:
    """Qwen3.5 stores its linear-attention norms in FP32 beside BF16 weights, and disk-delta patches their bytes."""
    checkpoint = {
        "norm.weight": torch.ones(2, dtype=torch.float32),
        "proj.weight": torch.ones(2, dtype=torch.bfloat16),
        "expert.weight": torch.ones(2, dtype=torch.float32).to(torch.float8_e4m3fn),
    }
    save_file(checkpoint, tmp_path / "model.safetensors")
    iterator = _Iterator(
        Namespace(
            hf_checkpoint=str(tmp_path),
            update_weight_transfer_mode=mode,
            update_weight_buffer_size=1 << 20,
            backend=Namespace(q_lora_rank=None),
        ),
        model=[],
        placement=WeightUpdatePlacement(gather_pp=True),
        model_name="qwen3_5",
        quantization_config=None,
    )
    trained = {name: tensor.to(torch.bfloat16) for name, tensor in checkpoint.items() if name != "expert.weight"}

    [bucket] = iterator.iter_hf_weights(trained | {"expert.weight": checkpoint["expert.weight"]})

    assert {name: tensor.dtype for name, tensor in bucket} == {
        "norm.weight": norm_dtype,
        "proj.weight": torch.bfloat16,
        "expert.weight": torch.float8_e4m3fn,
    }
