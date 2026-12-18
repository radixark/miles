"""Create a random, narrow Inkling2 policy for local TPU rollout, replay and weight transfer tests.

Run with a fresh output directory. This uses the official tokenizer and random weights, so the
losses exercise the training path only. Use the original BF16 slice for quality measurements.
"""

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from scripts.tpu.prepare_inkling2_bf16 import TOKENIZER_FILES, slice_config, write_assets
from torchtitan.config.parallelism import ParallelismConfig

from miles.backends.torchtitan_utils.models import inkling2


@torch.no_grad()
def prepare(root: Path, tokenizer_dir: Path | None):
    if tokenizer_dir is None:
        tokenizer_dir = Path(
            snapshot_download(
                "thinkingmachines/Inkling-2-Small",
                revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c",
                allow_patterns=["config.json", *TOKENIZER_FILES],
            )
        )
    cfg = slice_config(tokenizer_dir, narrow=True)
    spec = inkling2.build_model_config(
        "small", hf_config=cfg, parallelism=ParallelismConfig(), seq_len=2048, attn_backend="flex"
    )
    torch.random.default_generator.manual_seed(127)
    model = spec.build()
    for key, param in model.named_parameters():
        if "norm" not in key and "scale" not in key:
            param.normal_(std=0.02)
    for layer in model.layers.values():
        layer.mlp.gate.bias.normal_(std=0.025)
    state = inkling2.Inkling2Weights(spec, None).to_hf(model.state_dict())
    state = {k: v if k.endswith(".gate.bias") or ".attn_res." in k else v.bfloat16() for k, v in state.items()}

    write_assets(tokenizer_dir, root, cfg, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--tokenizer-dir", type=Path, help="Local copy of the tokenizer files and original config.json"
    )
    args = parser.parse_args()
    prepare(args.output, args.tokenizer_dir)
