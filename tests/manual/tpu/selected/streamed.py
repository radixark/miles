"""Single-rank test helper for selected layers that exceed one TPU device's memory.

Keep optimizer parameters on CPU. Only one deterministic stage's compute weights are
live at a time. The decoder is bound to one packed batch because model-specific
closures may capture RoPE caches, segment masks and token-dependent expert routes.
"""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.module import Module


@dataclass
class Stage:
    """Single input and output. The callable reads the exact parameters named here."""

    weights: dict[str, nn.Parameter]
    run: Callable[[torch.Tensor], torch.Tensor]
    compute_dtype: torch.dtype | None = None

    @contextmanager
    def resident(self, masters, device):
        # A tied handle must regain its original dtype before another stage borrows it.
        placeholders = [handle.detach() for handle in self.weights.values()]
        try:
            for handle, master in zip(self.weights.values(), masters, strict=True):
                handle.data = master.detach().to(self.compute_dtype or handle.dtype).to(device)
            yield
        finally:
            for handle, placeholder in zip(self.weights.values(), placeholders, strict=True):
                handle.data = placeholder


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stage, x, *masters):
        ctx.stage = stage
        # On-policy modules select their training path based on grad mode.
        with stage.resident(masters, x.device), torch.enable_grad():
            output = stage.run(x.detach().requires_grad_(x.is_floating_point())).detach()
        # The next stage saves this same activation as its input. One reference suffices.
        ctx.save_for_backward(x, output, *masters)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, expected, *masters = ctx.saved_tensors
        stage = ctx.stage
        with stage.resident(masters, x.device), torch.enable_grad():
            inp = x.detach().requires_grad_(x.is_floating_point())
            inputs = [inp] if inp.requires_grad else []
            inputs.extend(stage.weights.values())
            replay = stage.run(inp)
            if (
                replay.shape != expected.shape
                or replay.dtype != expected.dtype
                or not (replay.detach() == expected).all().item()
            ):
                raise RuntimeError(
                    "Streamed stages must be deterministic. Check for dropout, router noise or mutable state."
                )
            grads = torch.autograd.grad(replay, inputs, dy, allow_unused=True)
            dx = grads[0] if inp.requires_grad else None
            cpu_grads = [None if g is None else g.cpu().float() for g in grads[int(inp.requires_grad) :]]
        return None, dx, *cpu_grads


class StreamedDecoder(BaseModel):
    supports_pipeline_parallel = False

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        stages: list[Stage]
        tokens: torch.Tensor
        positions: torch.Tensor
        fused_loss: bool = False
        engine_eval: bool = False

        def get_nparams_and_flops(self, model, seq_len):
            # A generic stage has no FLOP model (in particular for sparse experts).
            return sum(p.numel() for p in model.parameters()), 0

    def __init__(self, config: Config):
        super().__init__()
        self.stages = config.stages
        self.fused_loss = config.fused_loss
        self.engine_eval = config.engine_eval
        self.tokens = config.tokens
        self.positions = config.positions
        self.handles = {}
        names = {}
        for stage in self.stages:
            for name, param in stage.weights.items():
                if name in self.handles:
                    if self.handles[name] is not param:
                        raise ValueError(f"conflicting weights for {name}")
                    continue
                if param in names:
                    raise ValueError(f"tied weights must share a name: {name} vs {names[param]}")
                if not param.requires_grad or param.device.type != "cpu" or not param.numel():
                    raise ValueError(f"{name} must be a trainable CPU parameter")
                self.handles[name] = param
                names[param] = name
                parent = self
                *path, leaf = name.split(".")
                for part in path:
                    if part not in parent._modules:
                        parent.add_module(part, Module())
                    parent = parent.get_submodule(part)
                parent.register_parameter(leaf, nn.Parameter(torch.empty(param.shape, dtype=torch.float32)))

    def _apply_fsdp(self, *, training, **kwargs):
        if not training.enable_cpu_offload or torch.distributed.get_world_size() != 1:
            raise ValueError("streamed training needs CPU offload and a single rank")

    @torch.no_grad()
    def init_weights(self, **kwargs):
        for name, master in self.named_parameters():
            source = self.handles[name]
            master.copy_(source)
            source.data = torch.empty(0, dtype=source.dtype, device="cpu")

    def preprocess_inputs(self, input_dict, **kwargs):
        x = input_dict["input"]
        if not torch.equal(x.cpu(), self.tokens) or not torch.equal(input_dict["positions"].cpu(), self.positions):
            raise ValueError("a streamed decoder's packed batch changed")
        return x, input_dict["labels"], {}, {}

    def _run_stage(self, stage, x):
        masters = [self.get_parameter(name) for name in stage.weights]
        # True on-policy scoring must select the engine-only path, including its rounding.
        if self.engine_eval and not torch.is_grad_enabled():
            with stage.resident(masters, x.device):
                return stage.run(x)
        # Otherwise reuse the training graph. A separately compiled no-grad HCA
        # stage produced NaNs on TPU. Outer no_grad still discards the replay node.
        return _Replay.apply(stage, x, *masters)

    def forward(self, x):
        for stage in self.stages[:-1] if self.fused_loss else self.stages:
            x = self._run_stage(stage, x)
        return x

    def compute_loss(self, hidden):
        """Called by the trainer's loss closure to compile the output projection and CE together."""
        if not self.fused_loss:
            raise ValueError("this decoder returns logits directly")
        return self._run_stage(self.stages[-1], hidden)
