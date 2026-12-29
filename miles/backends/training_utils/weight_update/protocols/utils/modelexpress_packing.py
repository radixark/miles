"""Prepare one copy of each weight group for all engines that share its layout.

A reader is a rollout rank running a particular model role (target or draft)
on an engine. For example, rank 0 on two replicas can read the same packed
weights. Each _PullTarget pairs the model replica that knows how to pack
those weights with the readers that will pull them.
"""

from typing import NamedTuple

import torch

from miles.backends.training_utils.weight_update.protocols.p2p import _RunnerSender
from miles.backends.training_utils.weight_update.protocols.utils import transfer_buffers
from miles.backends.training_utils.weight_update.protocols.utils.model_replica import (
    ModelReplica,
    ModelReplicas,
    _view_bytes_as_param,
)

_HOST = torch.device("cpu")
_Reader = tuple[str | None, int, str]


class _PullTarget(NamedTuple):
    model_replica: ModelReplica
    readers: frozenset[_Reader]


def _build_runner_senders(configs_by_role, assignments, cells, *, replicas_by_role, model_path, seed_indices=None):
    engines = {a.rollout_engine_rank: a.rollout_engine_indices for a in assignments}
    if seed_indices is not None:
        engines = {rank: seed_indices.intersection(indices) for rank, indices in engines.items()}
    endpoints = {0: None}
    if len(cells) > 1:
        indices = {i for assigned in engines.values() for i in assigned}
        info = {i: cells[i].submit_client_call("get_server_info") for i in indices}
        endpoints = {i: future.result()["dist_init_addr"] for i, future in info.items()}

    for role, configs in configs_by_role.items():
        configs = {rank: config for rank, config in configs.items() if engines[rank]}
        if not configs:
            continue
        if role not in replicas_by_role:
            replicas_by_role[role] = ModelReplicas(model_path=model_path, transfer_buffer_device=_HOST)
        replicas = replicas_by_role[role]
        targets = [
            _PullTarget(replicas.get_or_build(config), frozenset((endpoints[i], rank, role) for i in engines[rank]))
            for rank, config in configs.items()
        ]
        yield _RunnerSender(replicas, targets)


class _MilesTensorSource:
    """Let MX choose when Miles can fill either of two reusable host buffers.

    Miles gives this source to the MX trainer client through bind_tensors().
    For each version, publish_version() calls subscribe() to install callbacks.

    send() passes MX a packing function. MX waits for a free buffer, calls
    pack(buffer) on the trainer thread, then advertises the resulting tensor
    views to the selected readers. Miles can fill the other buffer while they
    pull. MX waits for every selected reader to acknowledge the first buffer
    before letting Miles overwrite it.

    finish() tells MX that no more groups are coming for this version.
    """

    def __init__(self, buffer_nbytes):
        self.buffer_nbytes = buffer_nbytes
        self.buffers = tuple(transfer_buffers._allocate_transfer_buffer(buffer_nbytes, _HOST) for _ in range(2))
        self.readers: frozenset[_Reader] = frozenset()

    def release(self):
        # The MX client retains registered storage until bind_tensors replaces it.
        self.buffers = ()

    def subscribe(self, *, on_bucket, on_finish):
        self.on_bucket = on_bucket
        self._on_finish = on_finish

    def send(self, target, param_names, hf_tensors, *, checksum):
        def pack(buffer):
            views = target.model_replica.load_into(buffer, param_names, hf_tensors)
            layouts = target.model_replica.transfer_buffer_param_layouts
            return {name: _view_bytes_as_param(view, layouts[name]) for name, view in views.items()}

        self.on_bucket(target.readers, pack, checksum=checksum)

    def finish(self):
        self._on_finish()
        self.on_bucket = self._on_finish = None
