from dataclasses import dataclass

import torch
from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear


class TpuGptOssGroupedLinear(GptOssGroupedLinear):
    """Expand routed biases with a static-shape gather on TPU."""

    @dataclass(kw_only=True, slots=True)
    class Config(GptOssGroupedLinear.Config):
        pass

    @staticmethod
    def _expand_grouped_bias(bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int) -> torch.Tensor:
        # Each row belongs to the first expert whose exclusive end exceeds it. Tail rows select the extra zero.
        padded_bias = torch.cat((bias_EO, bias_EO.new_zeros(1, bias_EO.shape[-1])))
        row_ids = torch.arange(output_rows, device=offsets_E.device, dtype=offsets_E.dtype)
        expert_idx = (row_ids[:, None] >= offsets_E[None, :]).sum(dim=-1, dtype=torch.int32)
        return padded_bias.index_select(0, expert_idx)
