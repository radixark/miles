import json
from collections.abc import Mapping
from pathlib import Path

import safetensors.torch
import torch
import torch.distributed as dist
from transformers.utils import cached_file

from miles.backends.training_utils.weight_update.hf_weight_iterator import HfWeightIteratorBase
from miles.utils.hf_utils.metadata_files import copy_hf_metadata_files


class SnapshotPublisher:
    def __init__(self, iterator: HfWeightIteratorBase) -> None:
        assert iterator.placement.is_full_gather, "publishing requires full weights on rank 0"
        self._iterator = iterator

    def write_model(
        self,
        path: str | Path,
        *,
        weights: Mapping[str, torch.Tensor] | None,
        hf_checkpoint: str,
        revision: str | None = None,
    ) -> None:
        """Collectively write HF model shards into the caller's checkpoint directory."""
        path = Path(path)
        is_writer = dist.get_rank() == 0

        weight_map: dict[str, str] = {}
        total_size = 0
        shard_index = 0
        write_error = None
        for hf_named_tensors in self._iterator.iter_hf_weights(weights):
            if not is_writer or write_error is not None:
                continue
            shard_index += 1
            shard_name = f"model-{shard_index:05d}.safetensors"
            shard_tensors = {}
            try:
                for name, tensor in hf_named_tensors:
                    # Tied weights may share storage on CPU, which safetensors refuses.
                    shard_tensors[name] = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
                    weight_map[name] = shard_name
                    total_size += tensor.nbytes
                safetensors.torch.save_file(shard_tensors, path / shard_name)
            except Exception as exc:
                # Peers must finish the remaining weight gathers before reporting a write failure.
                write_error = exc
            del shard_tensors

        if write_error is not None:
            raise write_error
        if is_writer:
            assert weight_map, f"HF export to {path} produced no weights"
            if revision is not None or not Path(hf_checkpoint).is_dir():
                # Resolve the loaded Hub revision on the writer after every rank has finished gathering.
                config = cached_file(hf_checkpoint, "config.json", revision=revision, local_files_only=True)
                hf_checkpoint = str(Path(config).parent)
            copy_hf_metadata_files(hf_checkpoint, path)
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"HF export from {hf_checkpoint} is missing config.json")
            index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            (path / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
