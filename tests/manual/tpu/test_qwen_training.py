"""Train the text decoder from a local HF checkpoint on one TPU rank with true on-policy enabled.

Example with the Miles TPU environment and one visible chip:
    TORCH_TPU_JOB_DEVICE_IDS=0 SGLANG_TPU_ENABLE_TRUE_ON_POLICY=1 torchrun --standalone --nproc-per-node=1 \
        tests/manual/tpu/test_qwen_training.py Qwen3.5-35B-A3B /models/Qwen3.5-35B-A3B --layers 0 3 --offload
"""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.distributed.tensor import DTensor

from miles.backends.torchtitan_utils import compat
from miles.backends.torchtitan_utils import config as titan

_LENGTHS = (129, 254, 122)
_TOKENS = 512


def _build_config(args, output_dir):
    from torchtitan.models import qwen3, qwen3_5
    from torchtitan.models.common.attention.gdn import GDN

    family, flavor = args.model.split("-", 1)
    package = {"Qwen3": qwen3, "Qwen3.5": qwen3_5}[family]
    parallel = titan.ParallelismConfig()
    spec = package.build_model_config(flavor, parallelism=parallel, seq_len=_TOKENS, attn_backend="flex")
    if args.layers is not None:
        if sorted(set(args.layers)) != args.layers or args.layers[0] < 0:
            raise ValueError("--layers requires distinct, increasing, zero-based layer numbers")
        spec.layers = [spec.layers[i] for i in args.layers]
    if all(isinstance(layer.attention, GDN.Config) for layer in spec.layers):
        raise ValueError("Include a full attention layer for rotary embeddings")
    hf = json.loads((args.checkpoint / "config.json").read_text())
    spec.enable_weight_tying = hf.get(
        "tie_word_embeddings", hf.get("text_config", {}).get("tie_word_embeddings", False)
    )
    titan._disable_load_balancing(spec)
    titan._replace_inner_attention(spec)
    titan._prepare_blocks_for_compile(spec)
    adam = titan.AdamW.Config(pattern=r".*", lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    return titan.TitanTrainer.Config(
        model=titan._without_multimodal_encoders(spec),
        checkpoint_model=spec,
        hf_assets_path=str(args.checkpoint),
        output_dir=output_dir,
        parallelism=parallel,
        compile_backend="tpu",
        true_on_policy=True,
        training=titan.TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=_TOKENS,
            max_context_length=_TOKENS,
            steps=2,
            disable_cuda_graphs=True,
            enable_cpu_offload=args.offload,
        ),
        optim=titan.Optim.Config(
            optimizer=titan.OptimizersContainer.Config(optimizers=[adam]),
            lr_scheduler=titan.LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=1.0),
            max_norm=1.0,
        ),
        activation_remat=titan.FullActivationRematConfig(),
        loss=titan.RLLossAdapter.Config(),
        debug=titan.DebugConfig(seed=42, distinct_seed_mesh_axes=["pp", "dp_shard"]),
    )


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def _load(trainer, args):
    config = trainer.config.checkpoint_model
    indices = range(len(config.layers)) if args.layers is None else args.layers
    mapping = {source: target for target, source in enumerate(indices)}
    weights = {}
    for shard in sorted(args.checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as reader:
            for key in reader.keys():
                match = re.match(r"^model\.(?:language_model\.)?layers\.(\d+)\.", key)
                if match and int(match[1]) in mapping:
                    dest = key[: match.start(1)] + str(mapping[int(match[1])]) + key[match.end(1) :]
                elif re.fullmatch(r"lm_head\.weight|model\.(?:language_model\.)?(?:embed_tokens|norm)\.weight", key):
                    dest = key
                else:
                    continue
                if dest in weights:
                    raise ValueError(f"Duplicate checkpoint tensor {dest}")
                weights[dest] = reader.get_tensor(key)
    state = trainer.engine.state_dict_adapter.from_hf(weights)
    params = trainer.model_parts[0].state_dict()
    assert state.keys() == params.keys(), state.keys() ^ params.keys()
    for key, param in params.items():
        target = _local(param)
        assert target.shape == state[key].shape, key
        target.copy_(state[key].to(dtype=target.dtype))


def _batch(checkpoint, device):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    texts = (
        "A red kite flew over the river on a sunny day. ",
        "Two plus three equals five. Four plus five equals nine. ",
        "The capital of France is Paris. The capital of Japan is Tokyo. ",
    )
    tokens, positions, labels = [], [], []
    for text, length in zip(texts, _LENGTHS, strict=True):
        ids = tokenizer.encode(text * 50, add_special_tokens=False).ids[:length]
        assert len(ids) == length
        tokens.extend(ids)
        positions.extend(range(length))
        labels.extend(ids[1:] + [-100])
    labels.extend([-100] * (_TOKENS - len(tokens)))
    return {
        "tokens": torch.tensor(tokens, dtype=torch.int32),
        "position_ids": torch.tensor(positions, dtype=torch.int32),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def _loss(output, batch):
    logits = output.reshape(_TOKENS, -1)
    loss = torch.nn.functional.cross_entropy(logits.float(), batch["labels"], ignore_index=-100)
    return loss, loss.detach()


def _run(trainer, args):
    trainer.configure_loss_reduction(gather_cp_logits=True)
    batches = [_batch(args.checkpoint, trainer.device)]
    losses, norms = [], []
    norm_layer = trainer.model_parts[0].norm
    for step in range(2):
        trainer.zero_grad()
        before = _local(norm_layer.weight).detach().cpu().clone()
        loss = trainer.run_forward_backward(batches, _loss)[0]
        losses.append(loss.item())
        norm = trainer.apply_optimizer_step().grad_norm
        assert math.isfinite(norm) and norm > 0
        assert trainer.step == step + 1
        assert not torch.equal(before, _local(norm_layer.weight).detach().cpu())
        norms.append(norm)
    trainer.zero_grad()
    with torch.no_grad():
        losses.append(trainer.run_forward(batches, lambda output, batch: _loss(output, batch)[0])[0].item())
    assert all(math.isfinite(v) for v in losses) and losses[-1] < losses[0], losses
    print(json.dumps({"model": args.model, "layers": args.layers, "loss": losses, "grad_norm": norms}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--offload", action="store_true")
    args = parser.parse_args()
    compat.install()
    torch._dynamo.config.automatic_dynamic_shapes = False
    with tempfile.TemporaryDirectory() as output_dir:
        try:
            trainer = titan.TitanTrainer(_build_config(args, output_dir))
            if dist.get_world_size() != 1:
                raise ValueError("This validation loads unsharded parameters on one rank")
            _load(trainer, args)
            _run(trainer, args)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
