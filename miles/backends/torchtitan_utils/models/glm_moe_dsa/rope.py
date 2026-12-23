"""3D interleaved M-RoPE for GLM DSA / LoopLM on torchtitan's ComplexRoPE."""

from dataclasses import dataclass, field

import spmd_types as spmd
import torch
from torchtitan.distributed import ParallelismContext, context_parallel
from torchtitan.distributed.spmd_types import annotate_input_spmd_types
from torchtitan.models.base.module import ShardingConfig
from torchtitan.models.common.decoder_sharding import CP, DP, TP, replicated_state_sharding_config
from torchtitan.models.common.rope import ComplexRoPE, _maybe_check_max_pos


def glm_mrope_axes(mrope_section: tuple[int, int, int]) -> list[int]:
    """Axis index (0=T, 1=H, 2=W) for each rotary pair under GLM's ``mrope-interleave``.

    Matches ``GlmLoopRotaryEmbedding.compute_buffers`` and SGLang's ``mrope_interleaved_glm``:
    pairs round-robin across axes 0, 1, 2, advancing to the next axis with remaining quota.
    """
    remaining = list(mrope_section)
    axes: list[int] = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


@spmd.local_map(
    out_types=(
        {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
        spmd.PartitionSpec(("dp", "cp"), None, None),
    )
)
def _gather_mrope_cache(
    rope_cache: torch.Tensor,
    mrope_axes: torch.Tensor,
    pair_indices: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Gather per-pair rotary factors for ``[T, 3]`` positions."""
    pos_pairs = positions[:, mrope_axes]
    gathered = rope_cache[pos_pairs, pair_indices]
    if gathered.ndim == 3:
        gathered = gathered.flatten(-2)
    return gathered.unsqueeze(1)


class InterleavedMRoPE(ComplexRoPE):
    """ComplexRoPE that accepts either 1D ``[T]`` or 3D ``[T, 3]`` (T, H, W) positions."""

    @dataclass(kw_only=True, slots=True)
    class Config(ComplexRoPE.Config):
        mrope_section: tuple[int, int, int]
        sharding_config: ShardingConfig | None = field(
            default_factory=lambda: replicated_state_sharding_config("cache", "mrope_axes", "pair_indices")
        )

        def __post_init__(self) -> None:
            if len(self.mrope_section) != 3 or any(size <= 0 for size in self.mrope_section):
                raise ValueError(f"mrope_section must be three positive ints, got {self.mrope_section}")
            if sum(self.mrope_section) * 2 != self.dim:
                raise ValueError(
                    f"mrope_section {self.mrope_section} sums to {sum(self.mrope_section)}, "
                    f"expected dim // 2 = {self.dim // 2}"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.register_buffer("mrope_axes", self._build_mrope_axes(), persistent=False)
        self.register_buffer("pair_indices", self._build_pair_indices(), persistent=False)

    def _build_mrope_axes(self) -> torch.Tensor:
        return torch.tensor(glm_mrope_axes(self.config.mrope_section), dtype=torch.long)

    def _build_pair_indices(self) -> torch.Tensor:
        return torch.arange(self.config.dim // 2, dtype=torch.long)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.cache.device
        super()._init_self_buffers(buffer_device=buffer_device)
        with torch.device(buffer_device):
            self.mrope_axes = self._build_mrope_axes()
            self.pair_indices = self._build_pair_indices()

    def _reshape_cache(
        self,
        query: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions is None or positions.ndim == 1:
            return super()._reshape_cache(query, positions)
        if positions.ndim != 2 or positions.shape[-1] != 3:
            raise ValueError(f"mRoPE expects [T] or [T, 3] positions, got shape {tuple(positions.shape)}")
        _maybe_check_max_pos(positions, max_valid_pos=self.cache.shape[0] - 1)
        if torch.compiler.is_compiling():
            return _gather_mrope_cache(torch.view_as_real(self.cache), self.mrope_axes, self.pair_indices, positions)
        return _gather_mrope_cache(self.cache, self.mrope_axes, self.pair_indices, positions)


def mrope_positions_sharding() -> spmd.SpmdType:
    """Token-sharded ``[T, 3]`` placement matching ``token_id_placement()`` along dim 0."""
    return spmd.SpmdType(
        {DP: spmd.V, CP: spmd.V, TP: spmd.R},
        partition_spec=spmd.PartitionSpec((DP, CP), None),
    )


def preprocess_mrope_positions(
    mrope_positions: torch.Tensor, *, parallelism_context: ParallelismContext
) -> torch.Tensor:
    """CP-shard (contiguously, matching DSA) and SPMD-annotate ``[T, 3]`` mRoPE positions."""
    shardings = {"mrope_positions": mrope_positions_sharding()}
    inputs = {"mrope_positions": mrope_positions}
    if parallelism_context.cp_enabled:
        inputs = context_parallel.shard_tensors(inputs, input_shardings=shardings, permutation=None)
    inputs = annotate_input_spmd_types(parallelism_context, inputs, shardings)
    return inputs["mrope_positions"]
