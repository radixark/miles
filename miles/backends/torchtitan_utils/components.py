import logging
from dataclasses import dataclass
from pathlib import Path

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import MODEL, CheckpointManager

from miles.backends.torchtitan_utils import lora_names
from miles.utils.file_utils import atomic_write_text, fsync_path, mkdir_durable

logger = logging.getLogger(__name__)

_ROLLOUT_ID_FILENAME = "miles_rollout_id"


class TiedCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        pass

    # the checkpoint load() resumed from, which may be under --save even when --load names another
    loaded_checkpoint: str | None = None

    def record_rollout_id(self, rollout_id: int, *, step: int) -> None:
        # a rollout trains as many steps as its batch fills, so the checkpoint's step alone does not name it
        if dist.get_rank() == 0:
            path = Path(self._create_checkpoint_id(step)) / _ROLLOUT_ID_FILENAME
            mkdir_durable(path.parent)
            atomic_write_text(path, str(rollout_id))
            fsync_path(path.parent)

    def loaded_rollout_id(self) -> int | None:
        """The rollout the loaded checkpoint was saved at; None without a checkpoint, or with one that lacks it."""
        if self.loaded_checkpoint is None:
            return None
        path = Path(self.loaded_checkpoint) / _ROLLOUT_ID_FILENAME
        return int(path.read_text()) if path.exists() else None

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        if not from_hf:
            super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)
            self.loaded_checkpoint = checkpoint_id
            return

        assert self.sd_adapter is not None
        state_dict = self._flattened_model_states_sd(states)
        # LoRA adapters have no HF checkpoint tensors; they keep their init
        hf_state = self.sd_adapter.to_hf(
            {k: v for k, v in state_dict.items() if not lora_names.is_adapter_key(k)},
            to_quantized_layout=from_quantized,
        )
        if self.sd_adapter.fqn_to_index_mapping:
            available = set(self.sd_adapter.fqn_to_index_mapping)
            dropped = sorted(k for k in hf_state if k not in available)
            if dropped:
                logger.info(
                    f"HF checkpoint lacks {len(dropped)} exported key(s) (e.g. {dropped[:3]}); "
                    "deferring to the adapter's from_hf reconstruction"
                )
                hf_state = {k: v for k, v in hf_state.items() if k in available}

        dcp.load(hf_state, storage_reader=self.sd_adapter.get_hf_storage_reader(checkpoint_id, from_quantized))
        states[MODEL].load_state_dict(self.sd_adapter.from_hf(hf_state, is_quantized_layout=from_quantized))
