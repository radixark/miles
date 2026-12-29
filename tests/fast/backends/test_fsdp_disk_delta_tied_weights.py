"""One FSDP weight sync over disk-delta on two CPU ranks for a tied output head; the engine is a stand-in."""

import shutil
from argparse import Namespace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import safetensors.numpy
import safetensors.torch
import torch
import torch.distributed as dist
import zstandard
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess
from transformers import Qwen3Config, Qwen3ForCausalLM

from miles.backends.fsdp_utils import dtensor
from miles.backends.fsdp_utils.actor import apply_fsdp2
from miles.backends.fsdp_utils.adaptations.precision import apply_fp32_master
from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator
from miles.backends.fsdp_utils.parallel import build_fsdp_meshes
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.utils.disk_delta import CheckpointIndex
from miles.utils.distributed_utils import init_gloo_group

register_cpu_ci(est_time=60, suite="stage-b-cpu", labels=["weight-update"])

_HEAD = "lm_head.weight"
_EMBEDDING = "model.embed_tokens.weight"


def _save_checkpoint(checkpoint: Path, *, tied: bool, head_in_file: bool) -> None:
    """Save a tiny Qwen3 checkpoint; ``head_in_file`` adds the tied head that ``save_pretrained`` leaves out."""
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=tied,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(checkpoint)
    stored = set(safetensors.torch.load_file(checkpoint / "model.safetensors"))
    if head_in_file and _HEAD not in stored:
        safetensors.torch.save_file(
            {name: tensor.clone() for name, tensor in model.state_dict().items()}, checkpoint / "model.safetensors"
        )
        stored.add(_HEAD)
    assert (_HEAD in stored) == head_in_file


class _FileEngine:
    """A stand-in engine on files: it copies its checkpoint, then patches the bytes of each published tensor."""

    def __init__(self, checkpoint: Path) -> None:
        self._checkpoint = checkpoint
        self.published_names: list[str] = []
        self.reloaded_from: list[str] = []

    async def pull_weights(
        self, *, target_version: int, local_checkpoint_dir: str, source_dir: str, stream_id: str
    ) -> dict:
        if target_version == 0:
            shutil.copytree(self._checkpoint, local_checkpoint_dir, dirs_exist_ok=True)
            return {"success": True}
        version_dir = Path(source_dir) / f"weight_v{target_version:06d}"
        locations = CheckpointIndex(local_checkpoint_dir)._locations
        for delta_file in sorted(version_dir.glob("*.safetensors")):
            for name, compressed in safetensors.numpy.load_file(delta_file).items():
                location = locations[name]
                delta = np.frombuffer(zstandard.ZstdDecompressor().decompress(compressed.tobytes()), dtype=np.uint8)
                stored = np.memmap(location.path, dtype=np.uint8, mode="r+", offset=location.offset, shape=delta.shape)
                stored ^= delta
                stored.flush()
                self.published_names.append(name)
        return {"success": True}

    async def update_weights_from_disk(self, *, model_path: str, weight_version: str) -> dict:
        self.reloaded_from.append(model_path)
        return {"success": True}

    async def pause_generation(self, *, mode: str) -> None:
        pass

    async def continue_generation(self) -> None:
        pass


def _sync_once(rank: int, world_size: int, port: int, *, checkpoint: Path, tmp_path: Path) -> None:
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    local_checkpoint = tmp_path / "engine"
    args = Namespace(
        hf_checkpoint=str(checkpoint),
        update_weight_transfer_mode="disk-delta",
        update_weight_disk_dir=str(tmp_path / "published"),
        update_weight_local_checkpoint_dir=str(local_checkpoint),
        update_weight_disk_reload_wave=None,
        update_weight_delta_encoding="xor",
        update_weight_delta_checksum="adler32",
        update_weight_buffer_size=1 << 30,
        custom_update_weight_post_write_path=None,
        custom_weight_transfer_protocol_path=None,
        colocate=False,
        pause_generation_mode="in_place",
        save_engine_weights_interval=None,
        enable_mtp_training=False,
        sglang=SimpleNamespace(base_args={"speculative_algorithm": None}),
        backend=Namespace(fp16=False),
    )

    # the trainer's side; the add stands in for one training step
    model = apply_fp32_master(Qwen3ForCausalLM.from_pretrained(checkpoint))
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.25)
    trained = {
        name: tensor.detach().clone().to(model._fsdp_sync_dtypes[name]) for name, tensor in model.state_dict().items()
    }
    model = apply_fsdp2(model, mesh=build_fsdp_meshes("cpu", world_size, 1)["fsdp"], args=args)

    engine = _FileEngine(checkpoint)
    torch_empty = torch.empty

    def empty_unless_pinned(*empty_args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("CPU test has no pinned memory")
        return torch_empty(*empty_args, **kwargs)

    with (
        patch.object(dtensor.current_platform, "current_device", return_value=torch.device("cpu")),
        patch.object(torch, "empty", side_effect=empty_unless_pinned),
    ):
        updater = WeightUpdater(
            args,
            model,
            weights_getter=lambda: None,
            model_name="qwen3forcausallm",
            quantization_config=None,
            iterator_factory=FSDPHfWeightIterator.build,
            parallel_state=SimpleNamespace(pp=SimpleNamespace(group=dist.new_group([rank]), size=1)),
            is_lora=False,
        )
        updater.connect_rollout_engines(
            [engine], engine_gpu_counts=None, engine_gpu_offsets=None, engine_cell_ids=["cell-0"]
        )
        assert updater.update_weights(weight_version=1)

    if rank != 0:
        return
    synced = safetensors.torch.load_file(local_checkpoint / "model.safetensors")
    assert sorted(engine.published_names) == sorted(synced)
    assert engine.reloaded_from == [str(local_checkpoint)]
    for name, tensor in synced.items():
        assert torch.equal(tensor, trained[name]), name
    reloaded = Qwen3ForCausalLM.from_pretrained(local_checkpoint).state_dict()
    assert reloaded.keys() == trained.keys()
    for name, tensor in reloaded.items():
        assert torch.equal(tensor, trained[name]), name
    assert (
        torch.equal(reloaded[_HEAD], reloaded[_EMBEDDING])
        == Qwen3Config.from_pretrained(checkpoint).tie_word_embeddings
    )


@pytest.mark.parametrize(
    ("tied", "head_in_file"),
    [
        pytest.param(True, False, id="tied-head-absent-from-the-checkpoint"),
        pytest.param(True, True, id="tied-head-stored-in-the-checkpoint"),
        pytest.param(False, True, id="untied-head"),
    ],
)
def test_one_sync_gives_the_engine_the_trained_weights(tmp_path: Path, tied: bool, head_in_file: bool) -> None:
    checkpoint = tmp_path / "hf"
    _save_checkpoint(checkpoint, tied=tied, head_in_file=head_in_file)

    run_multiprocess(partial(_sync_once, checkpoint=checkpoint, tmp_path=tmp_path), world_size=2)
