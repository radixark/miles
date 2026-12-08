"""Avoid a GPU size synchronization when Megatron expands packed sequence IDs."""

from pathlib import Path


def patch(path: Path, old: str, new: str) -> None:
    source = path.read_text()
    assert source.count(old) == 1, f"Expected one sequence-index call in {path}"
    updated = source.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_text(updated)


root = Path("/root/Megatron-LM/megatron/core")
patch(
    root / "ssm/ops/causal_conv1d_varlen.py",
    "torch.arange(num_requests, device=x.device, dtype=torch.int32), seq_lengths\n        )",
    "torch.arange(num_requests, device=x.device, dtype=torch.int32), seq_lengths, output_size=total_tokens\n        )",
)
patch(
    root / "ssm/ops/causal_conv1d_varlen.py",
    "torch.repeat_interleave(cu_seqlens[:-1], seq_lengths).to(torch.int32)",
    "torch.repeat_interleave(cu_seqlens[:-1], seq_lengths, output_size=total_tokens).to(torch.int32)",
)
patch(
    root / "fusions/fused_pre_gated_delta_rule.py",
    "            seq_lengths,\n        )",
    "            seq_lengths,\n            output_size=total_tokens,\n        )",
)
