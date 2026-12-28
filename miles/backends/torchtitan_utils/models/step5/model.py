from dataclasses import dataclass

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer
from torchtitan.distributed.fsdp import get_fsdp_reshard_after_forward_policy, resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.flops import get_nparams_and_active_nparams, quadratic_attention_flops_per_token
from torchtitan.models.common.moe import MoE

from miles.backends.torchtitan_utils.models.step5.state_dict_adapter import Step5StateDictAdapter
from miles.backends.torchtitan_utils.models.step5.layers import Step5Attention, Step5FeedForward, Step5RMSNorm
from miles.backends.torchtitan_utils.models.step5.packed_sequence import (
    ContextParallelLayout,
    PackedSequence,
    build_packed_sequence,
)


class Step5Block(Module):
    """A pre-norm block over the FP32 residual stream: each sublayer reads a BF16 norm of it and adds
    its BF16 output back in FP32."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention_norm: Step5RMSNorm.Config
        ffn_norm: Step5RMSNorm.Config
        attention: Step5Attention.Config
        feed_forward: Step5FeedForward.Config | None = None
        moe: MoE.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        assert (config.feed_forward is None) != (config.moe is None)
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attention = config.attention.build()
        self.moe_enabled = config.moe is not None
        if self.moe_enabled:
            self.moe = config.moe.build()
        else:
            self.feed_forward = config.feed_forward.build()

    def forward(self, h_BLD: torch.Tensor, sequence: PackedSequence, positions: torch.Tensor) -> torch.Tensor:
        h_BLD = h_BLD + self.attention(self.attention_norm(h_BLD), sequence, positions)
        ffn = self.moe if self.moe_enabled else self.feed_forward
        return h_BLD + ffn(self.ffn_norm(h_BLD).squeeze(0)).unsqueeze(0)


class Step5Model(Decoder):
    state_dict_adapter_cls = Step5StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        max_position_embeddings: int
        cp_load_balancer: HeadTailCPLoadBalancer.Config | None
        sliding_window: int

        @property
        def first_full_attention(self) -> None:
            return None

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            nparams, active_nparams = get_nparams_and_active_nparams(model)
            attention_flops = sum(
                quadratic_attention_flops_per_token(
                    num_heads=layer.attention.n_heads,
                    qk_head_dim=layer.attention.head_dim,
                    v_head_dim=layer.attention.head_dim,
                    seq_len=seq_len,
                )
                for layer in self.layers
                if layer.attention is not None
            )
            return nparams, 6 * active_nparams + attention_flops

    def __init__(self, config: Config):
        super().__init__(config)
        self.sliding_window = config.sliding_window
        self._cp_mesh: DeviceMesh | None = None
        self._cp_load_balancer = config.cp_load_balancer
        self._cp_layouts: dict[int, ContextParallelLayout] = {}

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        if parallelism_context.cp_enabled:
            self.enable_context_parallel(parallelism_context.get_mesh("cp"), load_balancer=self._cp_load_balancer)
        for module in self.modules():
            if not isinstance(module, Module) or module._sharding_config is not None:
                continue
            states = [name for name, _ in module.named_parameters(recurse=False)]
            states += [name for name, _ in module.named_buffers(recurse=False)]
            if states:
                module._sharding_config = replicated_state_sharding_config(*states)
        super()._parallelize(parallelism_context)

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        training: TrainingConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        fp32_policy = MixedPrecisionPolicy(
            param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
        )
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, parallelism_context.pp_enabled
        )
        offload_policy = CPUOffloadPolicy() if training.enable_cpu_offload else OffloadPolicy()
        groups = [[block.attention_norm, block.ffn_norm, block.attention.q_norm, block.attention.k_norm] for block in self.layers.values()]
        if self.norm is not None:
            groups.append([self.norm.rms])
        for norms in groups:
            fully_shard(norms, mesh=dp_mesh, dp_mesh_dims=dp_mesh_dims, mp_policy=fp32_policy, offload_policy=offload_policy, reshard_after_forward=reshard_after_forward)
        super()._apply_fsdp(parallelism_context=parallelism_context, training=training, parallelism=parallelism)

    def enable_context_parallel(self, mesh: DeviceMesh, *, load_balancer: HeadTailCPLoadBalancer.Config | None) -> None:
        self._cp_mesh = mesh
        self._cp_load_balancer = load_balancer
        self._cp_layouts = {}

    def _cp_layout(self, local_len: int, device) -> ContextParallelLayout | None:
        if self._cp_mesh is None:
            return None
        if local_len not in self._cp_layouts:
            self._cp_layouts[local_len] = ContextParallelLayout.build(
                self._cp_mesh,
                load_balancer=self._cp_load_balancer,
                seq_len=local_len * self._cp_mesh.size(),
                device=device,
            )
        return self._cp_layouts[local_len]

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask=None,
        aux_loss_denominators=None,
    ) -> torch.Tensor:
        assert positions is not None
        flat = positions.ndim == 1
        if flat:
            positions = positions.unsqueeze(0)
            tokens = tokens.unsqueeze(0)
        assert positions.shape[0] == 1, "Step5 trains on one packed sequence"
        sequence = build_packed_sequence(
            positions, self._cp_layout(positions.shape[1], positions.device), window=self.sliding_window
        )
        # a pipeline stage after the first receives the FP32 residual stream instead of tokens
        h_BLD = tokens if self.tok_embeddings is None else self.tok_embeddings(tokens).float()
        for layer in self.layers.values():
            h_BLD = layer(h_BLD, sequence, positions)
        if flat:
            h_BLD = h_BLD.squeeze(0)
        if self.norm is None:
            return h_BLD
        h_BLD = self.norm(h_BLD)
        if self._skip_lm_head or self.lm_head is None:
            return h_BLD
        return self.lm_head(h_BLD)
