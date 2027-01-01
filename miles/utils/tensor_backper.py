from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256

_SourceGetter = Callable[[], Iterable[tuple[str, torch.Tensor]]]


@dataclass(frozen=True)
class MainCastContext:
    # Writes this rank's owned shard from the master weights, as the train-step end does.
    cast_main_to_params: Callable[[], None]
    model_chunks: list
    extras_getter: _SourceGetter
    rematerializable_ids: set
    check: bool


class TensorBackuper(ABC):
    @staticmethod
    def create(source_getter, main_cast_ctx: "MainCastContext | None" = None):
        if main_cast_ctx is not None:
            return _TensorBackuperMainCast(source_getter=source_getter, ctx=main_cast_ctx)
        return _TensorBackuperNormal(source_getter=source_getter)

    def __init__(self, source_getter: _SourceGetter):
        self._source_getter = source_getter

    @property
    @abstractmethod
    def backup_tags(self):
        raise NotImplementedError

    @abstractmethod
    def get(self, tag: str):
        raise NotImplementedError

    @abstractmethod
    def backup(self, tag: str):
        raise NotImplementedError

    def copy(self, *, src_tag: str, dst_tag: str):
        raise NotImplementedError

    @abstractmethod
    def restore(self, tag: str):
        raise NotImplementedError


class _TensorBackuperNormal(TensorBackuper):
    def __init__(self, source_getter):
        super().__init__(source_getter=source_getter)
        self._backups: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)

    @property
    def backup_tags(self):
        return list(self._backups)

    def get(self, tag: str):
        assert tag in self._backups, f"tag {tag!r} was never backed up"
        return self._backups[tag]

    @torch.no_grad()
    def backup(self, tag: str) -> None:
        backup_dict = self._backups[tag]
        for name, param in self._source_getter():
            if name not in backup_dict:
                backup_dict[name] = torch.empty_like(
                    param, device=torch.device("cpu"), pin_memory=param.device.type == "cuda"
                )
            _copy_and_maybe_resize(
                target=backup_dict[name],
                source=param.detach(),
                non_blocking=True,
                allow_resize=getattr(
                    param, "miles_dynamic_shape", False
                ),  # config-access-exempt: miles_dynamic_shape is optional backend-attached tensor metadata
            )
        torch.cuda.synchronize()

    @torch.no_grad()
    def copy(self, *, src_tag: str, dst_tag: str):
        assert src_tag in self._backups, f"tag {src_tag!r} was never backed up"
        assert dst_tag in self._backups, f"tag {dst_tag!r} was never backed up"
        model_tensors = dict(self._source_getter())
        for name in self._backups[dst_tag]:
            _copy_and_maybe_resize(
                target=self._backups[dst_tag][name],
                source=self._backups[src_tag][name],
                non_blocking=False,
                allow_resize=getattr(
                    model_tensors[name], "miles_dynamic_shape", False
                ),  # config-access-exempt: miles_dynamic_shape is optional backend-attached tensor metadata
            )

    @torch.no_grad()
    def restore(self, tag: str) -> None:
        backup_dict = self._backups[tag]
        for name, param in self._source_getter():
            assert name in backup_dict
            _copy_and_maybe_resize(
                target=param,
                source=backup_dict[name],
                non_blocking=True,
                allow_resize=getattr(
                    param, "miles_dynamic_shape", False
                ),  # config-access-exempt: miles_dynamic_shape is optional backend-attached tensor metadata
            )
        torch.cuda.synchronize()


class _TensorBackuperMainCast(TensorBackuper):
    """Rebuilds the actor weights instead of keeping a pinned CPU copy of them.

    Restore replays the step end's cast + all-gather, so it is bit-identical. Only
    `extras_getter` tensors keep a pinned backup. Non-actor tags (ref/teacher) have no
    master weights to rebuild from, so they keep full pinned copies via a delegated
    _TensorBackuperNormal.
    """

    _check_num_cycles = 2

    def __init__(self, source_getter, ctx: MainCastContext):
        super().__init__(source_getter=source_getter)
        self._ctx = ctx
        self._others = _TensorBackuperNormal(source_getter=source_getter)
        self._extras_backup: dict[str, torch.Tensor] = {}
        self._extras_backup_by_id: dict[int, torch.Tensor] = {}
        self._backup_count = 0
        self._expected_hashes: dict[str, str] | None = None

    @property
    def backup_tags(self):
        return ["actor", *self._others.backup_tags]

    @torch.no_grad()
    def backup(self, tag: str) -> None:
        if tag != "actor":
            return self._others.backup(tag)
        for name, tensor in self._ctx.extras_getter():
            if name not in self._extras_backup:
                self._extras_backup[name] = torch.empty_like(
                    tensor, device=torch.device("cpu"), pin_memory=tensor.device.type == "cuda"
                )
            _copy_and_maybe_resize(
                target=self._extras_backup[name],
                source=tensor.detach(),
                non_blocking=True,
                allow_resize=getattr(
                    tensor, "miles_dynamic_shape", False
                ),  # config-access-exempt: miles_dynamic_shape is optional backend-attached tensor metadata
            )
            self._extras_backup_by_id[id(tensor)] = self._extras_backup[name]
        torch.cuda.synchronize()
        self._backup_count += 1
        if self._ctx.check and self._backup_count <= self._check_num_cycles:
            self._expected_hashes = self._compute_hashes()
        else:
            self._expected_hashes = None

    @torch.no_grad()
    def restore(self, tag: str) -> None:
        if tag != "actor":
            return self._others.restore(tag)
        self._ctx.cast_main_to_params()
        for model_chunk in self._ctx.model_chunks:
            model_chunk.start_param_sync(force_sync=True)
        for name, tensor in self._ctx.extras_getter():
            _copy_and_maybe_resize(
                target=tensor,
                source=self._extras_backup[name],
                non_blocking=True,
                allow_resize=getattr(
                    tensor, "miles_dynamic_shape", False
                ),  # config-access-exempt: miles_dynamic_shape is optional backend-attached tensor metadata
            )
        torch.cuda.synchronize()
        if self._expected_hashes is not None:
            self._verify_hashes()

    def get(self, tag: str):
        if tag != "actor":
            return self._others.get(tag)
        # Extras are paused during update_weights. Read them from the pinned backup.
        out = {}
        for name, tensor in self._source_getter():
            backup = self._extras_backup_by_id.get(id(tensor))
            if backup is None:
                assert (
                    id(tensor) in self._ctx.rematerializable_ids
                ), f"{name} is neither in the DDP param buffers nor in the extras backup"
                backup = tensor.detach()
            out[name] = backup
        return out

    def _compute_hashes(self) -> dict[str, str]:
        return {name: hash_tensor_sha256(tensor) for name, tensor in self._source_getter()}

    def _verify_hashes(self) -> None:
        actual = self._compute_hashes()
        expected = self._expected_hashes
        assert expected is not None
        assert actual.keys() == expected.keys(), (
            f"main-cast restore changed the tensor set: "
            f"missing={sorted(expected.keys() - actual.keys())[:5]} "
            f"extra={sorted(actual.keys() - expected.keys())[:5]}"
        )
        mismatches = [name for name in expected if actual[name] != expected[name]]
        if mismatches:
            raise RuntimeError(
                f"main-cast weight restore is not bit-identical to the weights at "
                f"backup time for {len(mismatches)}/{len(expected)} tensors "
                f"(cycle {self._backup_count}): {mismatches[:20]}"
            )


def _copy_and_maybe_resize(
    *, target: torch.Tensor, source: torch.Tensor, non_blocking: bool, allow_resize: bool
) -> None:
    _maybe_reisze_tensor(target=target, source=source, allow_resize=allow_resize)
    target.copy_(source, non_blocking=non_blocking)


def _maybe_reisze_tensor(*, target: torch.Tensor, source: torch.Tensor, allow_resize: bool) -> None:
    if target.shape == source.shape:
        return
    assert allow_resize, f"Tensor does not allow dynamic shape from {target.shape} to {source.shape}"
    target.resize_(source.shape)
