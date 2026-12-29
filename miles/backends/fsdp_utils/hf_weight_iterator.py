from collections import deque
from collections.abc import Iterator

import torch
from torch.distributed._functional_collectives import AsyncCollectiveTensor

from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.training_utils.weight_update.hf_weight_iterator import HfWeightIteratorBase
from miles.backends.training_utils.weight_update.hf_weight_iterator.atomic_groups import get_hf_atomic_update_groups
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol_class
from miles.utils.disk_delta import CheckpointIndex


class FSDPHfWeightIterator(HfWeightIteratorBase):
    forced_placement = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sync_dtypes: dict[str, torch.dtype] = (
            getattr(self.model, "_fsdp_sync_dtypes", None)
            or {}  # config-access-exempt: only mixed-precision FSDP models carry original sync dtypes
        )
        self._arch_adapter = resolve_arch_adapter(self.model.config)
        self._names_left_out = (
            _tied_names_absent_from_checkpoint(self.model, self.args.hf_checkpoint)
            if get_weight_transfer_protocol_class(self.args).requires_checkpoint_tensor_names
            else frozenset()
        )

    def _iter_hf_param_units(self, weights, *, materialize):
        pending: deque[tuple[str, torch.Tensor, torch.Tensor]] = deque()
        pending_bytes = 0
        for name, param in self.model.state_dict().items():
            pending.append((name, param, gather_full_param(param, async_op=True)))
            pending_bytes += param.numel() * param.element_size()
            if pending_bytes >= self.args.update_weight_buffer_size:
                yield from self._drain(pending, materialize=materialize)
                pending_bytes = 0
        yield from self._drain(pending, materialize=materialize)

    def _drain(self, pending: deque, *, materialize: bool) -> Iterator[list[tuple[str, torch.Tensor]]]:
        while pending:
            name, param, full = pending.popleft()
            if isinstance(full, AsyncCollectiveTensor):
                full = full.wait()
            # a name left out is still gathered, so every rank runs the same collectives
            if not materialize or name in self._names_left_out:
                continue
            full = self._to_sync_dtype(name, full)
            expand = self._arch_adapter.param_transform(name, param)
            if expand is None:
                yield [(name, full)]
            else:
                yield [
                    (hf_name, self._to_sync_dtype(hf_name, tensor))
                    for hf_name, tensor in expand(name, full, self.model)
                ]

    def _to_sync_dtype(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        target = self._sync_dtypes.get(name)
        return tensor if target is None or tensor.dtype == target else tensor.to(target)

    def _hf_atomic_update_groups(self):
        return get_hf_atomic_update_groups(
            self.model_name,
            q_lora_rank=getattr(self.model.config, "q_lora_rank", None)
            or None,  # config-access-exempt: HF models without query LoRA omit q_lora_rank
        )

    def _iter_hf_adapter_units(self, lora_name, adapter, *, materialize) -> Iterator:
        raise NotImplementedError("the FSDP backend has no LoRA weight sync")


def _tied_names_absent_from_checkpoint(model: torch.nn.Module, hf_checkpoint: str) -> frozenset[str]:
    """Return the state-dict names that the checkpoint leaves out and whose parameter the checkpoint stores
    under another name, such as a tied ``lm_head.weight`` stored once as ``model.embed_tokens.weight``."""
    names_of_param: dict[int, list[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        names_of_param.setdefault(id(param), []).append(name)
    tied_names = [names for names in names_of_param.values() if len(names) > 1]
    if not tied_names:
        return frozenset()
    stored = CheckpointIndex(hf_checkpoint)
    return frozenset(
        name for names in tied_names if any(tied in stored for tied in names) for name in names if name not in stored
    )
