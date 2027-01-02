import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch


def flat_tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """Expose the logical tensor bytes on the input device, including scalar weights."""
    flat = tensor.detach().contiguous().reshape(-1)
    # Empty and singleton slices can be contiguous with a non-unit stride.
    # A dtype view still requires unit stride on its last dimension.
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def hash_tensor_sha256(tensor: torch.Tensor) -> str:
    """Real (cryptographic) hash: a mismatch here has to mean a bug."""
    return hashlib.sha256(flat_tensor_bytes(tensor.detach().cpu()).numpy().tobytes()).hexdigest()


def compute_send_checksums(parameters: Mapping[str, torch.Tensor], names: Sequence[str]) -> dict[str, str]:
    assert len(names) == len(set(names)), "P2P bucket contains duplicate tensor names"
    checksums = {}
    for name in names:
        tensor = parameters[name]
        assert tensor.device.type == "cpu", "Expected registered CPU send buffers"
        checksums[name] = hash_tensor_sha256(tensor)
    return checksums


def verify_transfer_checksums(
    *, sent_checksums: dict[str, str], engine_body: dict[str, Any], cell_id: str, rank: int
) -> None:
    received_checksums = _compute_received_checksums(engine_body, rank=rank)

    mismatched_names = sorted(
        name
        for name in sent_checksums.keys() | received_checksums.keys()
        if sent_checksums.get(name) != received_checksums.get(name)
    )
    if mismatched_names:
        raise RuntimeError(
            f"[P2P-Shared] {len(mismatched_names)} tensors reached rollout cell {cell_id} rank {rank} "
            f"with checksums different from what was sent: {mismatched_names}"
        )


def _compute_received_checksums(engine_body: dict[str, Any], *, rank: int) -> dict[str, str]:
    assert engine_body.get("success", False), f"check_weights engine reported failure: {engine_body!r}"
    matching = [info for info in engine_body["ranks"] if _compute_gpu_rank(info) == rank]
    assert matching, f"expected checksum records for GPU rank {rank}, got none: {engine_body!r}"
    checksums = matching[0]["checksums"]
    assert all(
        info["checksums"] == checksums for info in matching
    ), f"conflicting checksum records for GPU rank {rank}: {engine_body!r}"
    return checksums


def _compute_gpu_rank(checksum_info: dict[str, Any]) -> int:
    gpu_ranks = {role_info["rank"] for role_info in checksum_info["parallelism_info"]}
    assert len(gpu_ranks) == 1, f"expected one GPU rank across roles, got {gpu_ranks}: {checksum_info!r}"
    return next(iter(gpu_ranks))
