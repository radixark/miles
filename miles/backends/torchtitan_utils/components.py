import logging
import re
from dataclasses import dataclass

import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import MODEL, CheckpointManager

from miles.backends.torchtitan_utils import lora_names

logger = logging.getLogger(__name__)


_LAYER_KEY = re.compile(r"^(.*?\blayers\.\d+)\.")


def _keys_by_layer(state_dict) -> list[list[str]]:
    """The state dict's keys grouped by transformer layer; every key outside a layer shares one group."""
    groups: dict[str, list[str]] = {}
    for key in state_dict:
        match = _LAYER_KEY.match(key)
        groups.setdefault(match.group(1) if match else "", []).append(key)
    return list(groups.values())


class TiedCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        pass

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        if not from_hf:
            return super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)

        assert self.sd_adapter is not None
        state_dict = self._flattened_model_states_sd(states)
        buffers = {name for model in states[MODEL].model for name, _ in model.named_buffers()}
        available = set(self.sd_adapter.fqn_to_index_mapping or ())
        dropped: list[str] = []
        # One layer at a time: a whole-model pass keeps the HF-layout copy and the regrouped experts on the load
        # device beside the parameters, more than twice the model.
        for keys in _keys_by_layer(state_dict):
            # LoRA adapters have no HF checkpoint tensors; they keep their init
            hf_state = self.sd_adapter.to_hf(
                {k: state_dict[k] for k in keys if not lora_names.is_adapter_key(k)},
                to_quantized_layout=from_quantized,
            )
            if available:
                dropped += [k for k in hf_state if k not in available]
                hf_state = {k: v for k, v in hf_state.items() if k in available}
            dcp.load(hf_state, storage_reader=self.sd_adapter.get_hf_storage_reader(checkpoint_id, from_quantized))
            loaded = self.sd_adapter.from_hf(hf_state, is_quantized_layout=from_quantized)
            # TitanTrainer leaves these without values until this load, and load_state_dict is not strict
            unset = sorted(
                k for k in keys if k not in loaded and k not in buffers and not lora_names.is_adapter_key(k)
            )
            if unset:
                raise ValueError(f"the HF checkpoint gives no value to {len(unset)} parameter(s), e.g. {unset[:3]}")
            for model in states[MODEL].model:
                model.load_state_dict(loaded, strict=False)
        if dropped:
            logger.info(
                f"HF checkpoint lacks {len(dropped)} exported key(s) (e.g. {sorted(dropped)[:3]}); "
                "deferred to the adapter's from_hf reconstruction"
            )
        states[MODEL].load_state_dict({})  # no keys: only refreshes the wrapper's cached state dict
