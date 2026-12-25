"""NaN-fill the ``param_init`` parameters that the checkpoint load then overwrites, and find any it did not."""

import dataclasses

import torch
from torch import nn
from torch.distributed.tensor import DTensor


def nan_fill_(param: torch.Tensor) -> torch.Tensor:
    return param.fill_(float("nan"))


def nan_param_init(config: object) -> None:
    """Point every ``param_init`` in the model config tree at ``nan_fill_``, in place.

    Modules without ``param_init`` keep their ``reset_parameters``. ``unloaded_params`` then finds any parameter
    the load did not overwrite.
    """
    seen: set[int] = set()
    stack = [config]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
        elif dataclasses.is_dataclass(node) and not isinstance(node, type):
            for field in dataclasses.fields(node):
                value = getattr(node, field.name)  # config-access-exempt: walks every field of any config
                if field.name == "param_init" and isinstance(value, dict):
                    setattr(node, field.name, dict.fromkeys(value, nan_fill_))
                else:
                    stack.append(value)


@torch.no_grad()
def unloaded_params(model_parts: list[nn.Module]) -> list[str]:
    """Names of the parameters that still hold a NaN on this rank."""
    named = [(name, param) for part in model_parts for name, param in part.named_parameters()]
    if not named:
        return []
    local = [param.to_local() if isinstance(param, DTensor) else param for _, param in named]
    has_nan = torch.stack([t.isnan().any() for t in local]).cpu()
    return [name for (name, _), bad in zip(named, has_nan.tolist(), strict=True) if bad]
