import logging
from dataclasses import dataclass

import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import MODEL, CheckpointManager

from miles.backends.torchtitan_utils import lora_names
from miles.backends.torchtitan_utils.nan_param_init import unloaded_params
from miles.utils.distributed_utils import agree_on_failure_context

logger = logging.getLogger(__name__)


class TiedCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        # --titan-nan-param-init: fail unless the load overwrites every NaN-filled param
        nan_param_init: bool = False

    def __init__(self, config: Config, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.nan_param_init = config.nan_param_init

    def load(self, step: int = -1) -> bool:
        if not self.nan_param_init:
            return super().load(step)
        with agree_on_failure_context(context="checkpoint load"):
            loaded = super().load(step)
            missing = unloaded_params(self.states[MODEL].model) if loaded else ["<no checkpoint loaded>"]
            if missing:
                raise ValueError(
                    f"the checkpoint did not write {len(missing)} NaN-initialized parameter(s) (e.g. {missing[:3]})"
                )
        return loaded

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

        dcp.load(hf_state, storage_reader=self.sd_adapter.get_hf_storage_reader(checkpoint_id, from_quantized))
        states[MODEL].load_state_dict(self.sd_adapter.from_hf(hf_state, is_quantized_layout=from_quantized))
