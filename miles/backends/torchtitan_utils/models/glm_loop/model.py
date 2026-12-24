from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch_remat as remat
from torchtitan.models.base.module import ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.decoder_sharding import CP, DP, TP
from torchtitan.models.common.moe import MoE
from torchtitan.models.deepseek_v3 import DeepSeekV3Model
from torchtitan.models.deepseek_v3.model import DeepSeekV3TransformerBlock

from miles.backends.torchtitan_utils.models.glm_loop.vision import GlmLoopVisionConfig, GlmLoopVisionModel
from miles.backends.torchtitan_utils.models.glm_moe_dsa.model import GlmMoeDsaStateDictAdapter
from miles.backends.torchtitan_utils.models.glm_moe_dsa.rope import preprocess_mrope_positions
from miles.backends.torchtitan_utils.routing_replay import RoutingReplayStreams
from miles_plugins.models.glm_loop.reference import damp_beta, damp_blend, damp_gate_module_name


@spmd.local_map(
    out_types=(
        {DP: spmd.V, CP: spmd.V, TP: spmd.V},
        spmd.PartitionSpec((DP, CP, TP), None),
    )
)
def _scatter_mm_embeddings(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    embeds: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.index_copy(0, positions, embeds.to(dtype=hidden_states.dtype))


_MM_MODALITIES = (
    ("pixel_values", "image_grid_thw", "mm_image_positions", "encode_images"),
    ("pixel_values_videos", "video_grid_thw", "mm_video_positions", "encode_videos"),
)


class GlmLoopBlock(DeepSeekV3TransformerBlock):
    """A DeepSeek-V3 block that also takes the first cycle's KV and returns its own."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3TransformerBlock.Config):
        pass

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata,
        positions: torch.Tensor | None = None,
        first_cycle_kv_TD: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        attn_out, kv_TD = self.attention(self.attention_norm(x), attention_metadata, positions, first_cycle_kv_TD)
        remat.recompute_needs_tensor(attn_out)
        x = x + attn_out
        if isinstance(self.feed_forward, MoE):
            ffn_out = self.feed_forward(
                self.ffn_norm(x), padding_mask_T=padding_mask, aux_loss_denominator=aux_loss_denominator
            )
        else:
            ffn_out = self.feed_forward(self.ffn_norm(x))
        out = remat.region(torch.add, self.remat_region_name("ffn_residual"), recompute=False)(x, ffn_out)
        return out, kv_TD


class GlmLoopStateDictAdapter(GlmMoeDsaStateDictAdapter):
    """The checkpoint keeps the text decoder under ``model.language_model`` and the damp gates at the top level."""

    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map = {
            hf_name.replace("model.", "model.language_model.", 1): name for hf_name, name in self.from_hf_map.items()
        }
        for cycle in range(model_config.loop_cycles):
            for state in ("weight", "bias"):
                self.from_hf_map[f"{damp_gate_module_name(cycle)}.{state}"] = f"loop_damp_gates.{cycle}.{state}"


class GlmLoopModel(DeepSeekV3Model, RoutingReplayStreams):
    """The checkpoint's layers built once each; the loop layers run once per cycle, so their weights exist once."""

    state_dict_adapter_cls = GlmLoopStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3Model.Config):
        loop_prelude_layers: int
        loop_layers: int
        loop_cycles: int
        # per checkpoint layer, the rollout engine's effective slots that run it, in run order
        loop_layer_slots: list[tuple[int, ...]]
        # one Linear(dim, 1) per cycle; named as the module attribute, so a config path is the parameter's name
        loop_damp_gates: list[Linear.Config]
        vision_config: GlmLoopVisionConfig | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.loop_prelude_layers = config.loop_prelude_layers
        self.loop_layers = config.loop_layers
        self.loop_cycles = config.loop_cycles
        self.loop_damp_gates = ModuleList()
        for gate in config.loop_damp_gates:
            self.loop_damp_gates.append(gate.build())
        # Stored outside nn.Module._modules so FSDP, LoRA, checkpointer, and state_dict never touch frozen vision weights.
        self.__dict__["_vision_tower"] = None

    def load_frozen_towers(self, hf_assets_path: str) -> None:
        if self.config.vision_config is None:
            raise ValueError("GlmLoopModel cannot load a frozen vision tower: checkpoint has no vision_config")
        tower = GlmLoopVisionModel(self.config.vision_config)
        tower.load_from_checkpoint(hf_assets_path)
        self.__dict__["_vision_tower"] = tower

    def set_vision_tower(self, tower: GlmLoopVisionModel | None) -> None:
        self.__dict__["_vision_tower"] = tower

    def release_frozen_towers(self) -> None:
        tower = self.__dict__.get("_vision_tower")
        if tower is not None:
            tower.offload_to_cpu()

    def _inject_multimodal_embeddings(
        self,
        hidden_states: torch.Tensor,
        multimodal_train_inputs: dict[str, torch.Tensor],
        *,
        local_token_offset: int,
    ) -> torch.Tensor:
        active = [spec for spec in _MM_MODALITIES if spec[0] in multimodal_train_inputs]
        if not active:
            return hidden_states
        tower: GlmLoopVisionModel | None = self.__dict__.get("_vision_tower")
        if tower is None:
            raise RuntimeError("GlmLoopModel received multimodal_train_inputs without a loaded vision tower")

        local_len = hidden_states.shape[0]
        device = hidden_states.device
        for pixel_key, grid_key, pos_key, encode_method in active:
            if grid_key not in multimodal_train_inputs or pos_key not in multimodal_train_inputs:
                raise ValueError(
                    f"multimodal_train_inputs with {pixel_key!r} requires {grid_key!r} and {pos_key!r}, "
                    f"got {sorted(multimodal_train_inputs)}"
                )
            with spmd.no_typecheck():
                pixels = multimodal_train_inputs[pixel_key]
                grid_thw = multimodal_train_inputs[grid_key]
                positions = multimodal_train_inputs[pos_key].to(device=device, dtype=torch.long)
                expected_rows = int((grid_thw.prod(-1) // (tower.spatial_merge_size**2)).sum().item())
                if positions.shape[0] != expected_rows:
                    raise ValueError(
                        f"{pos_key} has {positions.shape[0]} rows, but {grid_key} produces {expected_rows} vision tokens"
                    )
                local_pos = positions - local_token_offset
                keep = (local_pos >= 0) & (local_pos < local_len)
                if not bool(keep.any()):
                    continue
                tower.ensure_on_device(device)
                encode = tower.encode_images if encode_method == "encode_images" else tower.encode_videos
                embeds = encode(pixels.to(device=device), grid_thw.to(device=device))
                if embeds.shape[0] != positions.shape[0]:
                    raise ValueError(f"{encode_method} produced {embeds.shape[0]} rows, expected {positions.shape[0]}")
                selected_pos = local_pos[keep]
                selected_embeds = embeds[keep]
            hidden_states = _scatter_mm_embeddings(hidden_states, selected_pos, selected_embeds)
        return hidden_states

    def routing_replay_streams(self, layer_idx: int) -> list[int]:
        """The effective slots that run checkpoint layer ``layer_idx``: the engine routes each slot separately."""
        return list(self.config.loop_layer_slots[layer_idx])

    def preprocess_inputs(self, input_dict, *, parallelism_context, **kwargs):
        mrope_positions = input_dict.pop("mrope_positions", None)
        multimodal_inputs = input_dict.pop("multimodal_train_inputs", None)
        tokens, labels, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict, parallelism_context=parallelism_context, **kwargs
        )
        if mrope_positions is not None:
            model_kwargs["mrope_positions"] = preprocess_mrope_positions(
                mrope_positions, parallelism_context=parallelism_context
            )
        if multimodal_inputs:
            model_kwargs["multimodal_train_inputs"] = multimodal_inputs
            local_token_offset = 0
            if parallelism_context.cp_enabled:
                cp_mesh = parallelism_context.get_optional_mesh("cp")
                local_token_offset = dist.get_rank(cp_mesh.get_group()) * tokens.shape[0]
            if parallelism_context.sp_enabled:
                tp_mesh = parallelism_context.get_optional_mesh("tp")
                tp_size = tp_mesh.size()
                if tokens.shape[0] % tp_size:
                    raise ValueError(
                        f"a {tokens.shape[0]}-token microbatch does not divide across {tp_size} sequence-parallel ranks"
                    )
                local_token_offset += dist.get_rank(tp_mesh.get_group()) * (tokens.shape[0] // tp_size)
            model_kwargs["local_token_offset"] = local_token_offset
        return tokens, labels, model_kwargs, loss_kwargs

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        mtp_input_valid_masks=None,
        *,
        mrope_positions: torch.Tensor | None = None,
        multimodal_train_inputs: dict[str, torch.Tensor] | None = None,
        local_token_offset: int = 0,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        del mtp_input_valid_masks  # no MTP layer is built
        h = self.tok_embeddings(tokens)
        if multimodal_train_inputs:
            h = self._inject_multimodal_embeddings(h, multimodal_train_inputs, local_token_offset=local_token_offset)
        with spmd.no_typecheck():
            aux_loss_denominator = None if aux_loss_denominators is None else aux_loss_denominators[0]
        blocks = list(self.layers.values())
        metadata = (
            None if attention_metadata is None else attention_metadata.get(type(blocks[0].attention.inner_attention))
        )
        # 1D positions carry document boundaries for DSA metadata; 3D mRoPE positions drive rotation.
        rope_positions = positions if mrope_positions is None else mrope_positions

        def run(block, h, first_cycle_kv_TD=None):
            return block(
                h,
                metadata,
                rope_positions,
                first_cycle_kv_TD,
                padding_mask=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )

        loop_start = self.loop_prelude_layers
        loop_end = loop_start + self.loop_layers
        for block in blocks[:loop_start]:
            h, _ = run(block, h)

        first_cycle_kv = []
        for cycle, gate in enumerate(self.loop_damp_gates):
            cycle_input = h
            for offset, block in enumerate(blocks[loop_start:loop_end]):
                if cycle == 0:
                    h, kv_TD = run(block, h)
                    first_cycle_kv.append(kv_TD)
                else:
                    h, _ = run(block, h, first_cycle_kv[offset])
            h = damp_blend(cycle_input, damp_beta(gate, cycle_input), h)

        for block in blocks[loop_end:]:
            h, _ = run(block, h)

        h = self.norm(h)
        if self._skip_lm_head:
            return h
        return self.lm_head(h)
