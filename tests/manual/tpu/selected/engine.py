import tempfile
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from tests.manual.tpu.selected.streamed import Stage, StreamedDecoder
from torchtitan.components.optim.optimizer import BaseOptimizer

from miles.backends.torchtitan_utils import config as c
from miles.platforms import current_platform


class SGD(torch.optim.SGD, BaseOptimizer):
    """Keep all 896 experts trainable without two full Adam moment tensors."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 0.01

    def __init__(self, config, *, params):
        super().__init__(params, lr=config.lr, foreach=False)


def _build_config(stages, path, tokens, positions, steps, *, model_name, fused_loss, output_dir):
    n = tokens.numel()
    spec = StreamedDecoder.Config(
        stages=stages,
        tokens=tokens.cpu(),
        positions=positions.cpu(),
        fused_loss=fused_loss,
        engine_eval=model_name.startswith("Qwen3.5-"),
    )
    args = SimpleNamespace(
        lr=1.0e-5,
        lr_decay_style="constant",
        lr_warmup_iters=0,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.0,
        clip_grad=1.0,
    )
    optim = c._optim_config(SimpleNamespace(backend=args))
    if model_name == "Kimi-K3":
        optim.optimizer.optimizers = [SGD.Config(pattern=r".*")]
    return c.TitanTrainer.Config(
        model=spec,
        checkpoint_model=spec,
        hf_assets_path=str(path),
        output_dir=output_dir,
        parallelism=c.ParallelismConfig(),
        training=c.TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=n,
            max_context_length=n,
            steps=steps,
            disable_cuda_graphs=True,
            enable_cpu_offload=True,
        ),
        optim=optim,
        activation_remat=None,
        loss=c.RLLossAdapter.Config(),
        debug=c.DebugConfig(seed=42, distinct_seed_mesh_axes=["pp", "dp_shard"]),
    )


def build(stages, path, tokens, positions, steps, compute_dtype=None, fused_loss=False, *, model_name):
    compiled = [
        Stage(
            dict(keys),
            torch.compile(current_platform.spmd_safe(fn), backend="tpu", dynamic=False, fullgraph=True),
            compute_dtype,
        )
        for keys, fn in stages
    ]
    conf = _build_config(
        compiled,
        path,
        tokens,
        positions,
        steps,
        model_name=model_name,
        fused_loss=fused_loss,
        output_dir=tempfile.mkdtemp(),
    )
    trainer = c.TitanTrainer(conf)
    trainer.configure_loss_reduction(gather_cp_logits=True)
    print(
        "TRAINER", type(trainer), trainer.engine.model_param_count, type(trainer.optimizers.optimizers[0]), time.time()
    )
    return trainer
