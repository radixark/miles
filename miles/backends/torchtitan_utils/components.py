import logging
from dataclasses import dataclass
from datetime import timedelta

from torchtitan.components.checkpointer import MODEL, CheckpointManager

from miles.backends.torchtitan_utils import lora_names
from miles.backends.torchtitan_utils.hf_checkpoint_load import load_hf_checkpoint

logger = logging.getLogger(__name__)


class TiedCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        # --titan-hf-pread-reader
        hf_pread_reader: bool = False
        # --distributed-timeout-minutes
        dist_timeout_minutes: int

    def __init__(self, config: Config, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.hf_pread_reader = config.hf_pread_reader
        self.dist_timeout = timedelta(minutes=config.dist_timeout_minutes)

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        if not from_hf:
            return super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)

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

        load_hf_checkpoint(
            hf_state,
            lambda: self.sd_adapter.get_hf_storage_reader(checkpoint_id, from_quantized),
            pread=self.hf_pread_reader,
            timeout=self.dist_timeout,
        )
        states[MODEL].load_state_dict(self.sd_adapter.from_hf(hf_state, is_quantized_layout=from_quantized))
