"""AdamW on the host for params and grads that stay on the device (`--titan-params-on-device`).

Each step copies the grads to pinned host buffers once, runs torch's fused AdamW on fp32 host masters (the math
`--optimizer-cpu-offload` alone runs on the host-resident params), and copies the updated params back. The moments
live only on the host; the device optimizer's state holds them as host-backed DTensors, so torchtitan's checkpoint
save and load read and write them in place.
"""

import ctypes
import gc
import logging

import torch
from torch.distributed.tensor import DTensor
from torchtitan.distributed import utils as dist_utils

logger = logging.getLogger(__name__)

_HYPER = ("lr", "betas", "eps", "weight_decay")
_MOMENTS = ("exp_avg", "exp_avg_sq")


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _as_param_dtensor(local: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    # from_local would move the host shard onto the param's device mesh
    return DTensor(local, param._spec, requires_grad=False) if isinstance(param, DTensor) else local


def _return_freed_heap() -> None:
    """Collect garbage, then hand glibc's freed heap back to the OS (a no-op off glibc or under another allocator)."""
    gc.collect()
    try:
        malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return
    malloc_trim(0)


# once per process: with pipeline parallelism every model part has its own HostAdamW, and gc.collect() is process-wide
_heap_returned = False


def _return_freed_heap_once() -> None:
    global _heap_returned
    if _heap_returned:
        return
    _heap_returned = True
    _return_freed_heap()


class HostAdamW:
    """Takes over `optimizer.step` and `optimizer.load_state_dict`; the optimizer keeps its params and hyperparams.

    The moments exist from install on, so torchtitan's `init_optim_state` (a zero-lr step) has nothing to do. The fp32
    masters are copied from the device params at the first step, after any checkpoint or HF load wrote them;
    afterwards only this step writes the params.
    """

    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer
        self.params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
        self.state = {p: self._host_state(p) for p in self.params}
        self.masters: dict[torch.Tensor, torch.Tensor] = {}
        self.host: torch.optim.AdamW | None = None
        optimizer.step = self.step
        optimizer.load_state_dict = self.load_state_dict

    def _host_state(self, param: torch.Tensor) -> dict[str, torch.Tensor]:
        local = _local(param)
        state = {"step": torch.zeros((), dtype=torch.float32)}
        state |= {name: torch.zeros(local.shape, dtype=torch.float32) for name in _MOMENTS}
        self.optimizer.state[param] = {"step": state["step"]} | {
            name: _as_param_dtensor(state[name], param) for name in _MOMENTS
        }
        return state

    def _materialize(self) -> None:
        for p in self.params:
            local = _local(p).detach()
            master = torch.empty(local.shape, dtype=torch.float32, pin_memory=True)
            master.copy_(local)
            master.grad = torch.empty(local.shape, dtype=torch.float32, pin_memory=True)
            self.masters[p] = master
        self.host = torch.optim.AdamW(
            [
                {"params": [self.masters[p] for p in group["params"] if p.requires_grad]}
                | {k: group[k] for k in _HYPER}
                for group in self.optimizer.param_groups
            ],
            fused=True,
        )
        for p, master in self.masters.items():
            self.host.state[master] = self.state[p]
        logger.info(
            f"host AdamW over {len(self.params)} device params "
            f"({sum(m.numel() for m in self.masters.values()) * 4 / 1e9:.1f} GB fp32 master per rank)"
        )

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("host AdamW does not take a closure")
        if self.host is None:
            self._materialize()
        live = [p for p in self.params if p.grad is not None]
        for p in live:
            self.masters[p].grad.copy_(_local(p.grad), non_blocking=True)
        torch.accelerator.synchronize()
        for group, host_group in zip(self.optimizer.param_groups, self.host.param_groups, strict=True):
            host_group.update({k: group[k] for k in _HYPER})
        # a param without a grad this step keeps its moments and step count, as the device optimizer would
        parked = {self.masters[p]: self.masters[p].grad for p in self.params if p.grad is None}
        for master in parked:
            master.grad = None
        self.host.step()
        for master, grad in parked.items():
            master.grad = grad
        for p in live:
            _local(p).copy_(self.masters[p], non_blocking=True)
        # the first step's freed heap stays resident and later steps reuse it without growing it
        _return_freed_heap_once()
        return None

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict) -> None:
        # torch's load would cast every moment onto the param's device; copy into the host tensors instead (DCP
        # usually loaded into them already)
        all_params = [p for group in self.optimizer.param_groups for p in group["params"]]
        ids = [pid for group in state_dict["param_groups"] for pid in group["params"]]
        for pid, param in zip(ids, all_params, strict=True):
            if param not in self.state or pid not in state_dict["state"]:
                continue
            for name, value in state_dict["state"][pid].items():
                self.state[param][name].copy_(_local(value))
        for group, loaded in zip(self.optimizer.param_groups, state_dict["param_groups"], strict=True):
            group.update({k: v for k, v in loaded.items() if k not in ("params", "param_names")})
        # the masters are re-read from the device params at the next step, which then hold the loaded weights
        # (the heap trim stays once per process by design: a reload after the first step is not trimmed again)
        self.masters.clear()
        self.host = None


def _clip_per_tensor(parameters, max_norm, *, parallelism_context):
    # foreach clipping fuses one in-place mul over every device grad view; on TPU that program's scratch is all of
    # them (29 GB per rank on Qwen3-30B-A3B over 4 devices)
    return dist_utils.clip_grad_norm_(
        parameters, max_norm, foreach=False, pp_mesh=parallelism_context.get_optional_mesh("pp")
    )


def install_host_adamw(optim) -> None:
    """`optim` is the engine's `Optim`: its optimizers step on the host, and its clipper goes per tensor."""
    for optimizer in optim.optimizers:
        HostAdamW(optimizer)
    optim.gradient_clipper.clip_grad_norm_ = _clip_per_tensor
