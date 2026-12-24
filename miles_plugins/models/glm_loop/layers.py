"""Megatron layers for the GLM LoopLM slots: a first-run layer per physical layer, an alias per rerun."""

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_layer import TransformerLayer

from miles.utils.replay_base import routing_replay_manager
from miles_plugins.models.glm_loop.loop_region import GlmLoopDampGates, GlmLoopRegion


class GlmLoopTransformerLayer(TransformerLayer):
    """A first-run slot: runs its region boundary, then the Megatron layer."""

    def __init__(self, *args, loop_region: GlmLoopRegion, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_region = loop_region
        layout = loop_region.layout
        slot = self.layer_number - 1
        if slot == layout.first_cycle_start:
            self.loop_damp_gates = GlmLoopDampGates(
                self.config.hidden_size, layout.cycles, sequence_parallel=self.config.sequence_parallel
            )
            loop_region.damp_gates = self.loop_damp_gates
        if loop_region.first_cycle_offset(slot) is not None:
            loop_region.first_cycle_layers[slot] = self
        if routing_replay_manager.enabled and self.config.moe_layer_freq[slot]:
            # The rollout engine numbers its routing streams by effective slot.
            self.mlp.router.routing_replay.stream_idx = slot

    def forward(self, *args, loop_slot: int | None = None, **kwargs):
        """``loop_slot`` is set by an alias that reruns this layer as a later-cycle slot."""
        assert not args, "GLM LoopLM layers take keyword arguments, as TransformerBlock passes them"
        slot = self.layer_number - 1 if loop_slot is None else loop_slot
        kwargs["hidden_states"] = self.loop_region.enter_slot(
            slot, kwargs["hidden_states"], kwargs["packed_seq_params"]
        )
        return super().forward(**kwargs)


class GlmLoopAliasLayer(MegatronModule):
    """A later-cycle slot: reruns the first cycle's layer at the same loop offset.

    It owns no parameters and no submodules, so the loop weights exist once and the two runs'
    gradients sum on them. What it does own is its slot's routing replay stream: the rollout
    engine routes each slot separately, and activation recompute revisits the slots in reverse
    order, so the two runs of one router cannot share a queue.
    """

    def __init__(self, config, layer_number: int, loop_region: GlmLoopRegion, pg_collection=None, vp_stage=None):
        super().__init__(config=config)
        self.layer_number = layer_number
        source_slot = dict(loop_region.layout.alias_pairs)[layer_number - 1]
        source_layer = loop_region.first_cycle_layers[source_slot]
        # object.__setattr__ keeps the source out of this module's children: registering it
        # would list the loop weights a second time in the state dict.
        object.__setattr__(self, "_source_layer", source_layer)

        self._is_rerunning_source = False
        self.routing_replay = None
        if routing_replay_manager.enabled and config.moe_layer_freq[layer_number - 1]:
            self.routing_replay = routing_replay_manager.create_replay(stream_idx=layer_number - 1)
            # Runs after the router's own hook, which selects the first cycle's stream.
            source_layer.mlp.router.register_forward_pre_hook(self._select_routing_replay)

    def _select_routing_replay(self, *_):
        if self._is_rerunning_source:
            routing_replay_manager.set_current(self.routing_replay)

    def forward(self, **kwargs):
        self._is_rerunning_source = True
        try:
            return self._source_layer(loop_slot=self.layer_number - 1, **kwargs)
        finally:
            self._is_rerunning_source = False
