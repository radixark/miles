"""How the FSDP backend runs one HF architecture.

The FSDP backend trains stock HF modeling, and some architectures need small corrections around it. Each
architecture gets one ``ArchAdapter`` subclass in ``specs/<arch>.py`` that overrides only the hooks it
needs. Every default below is the stock HF path, so the actor calls each hook unconditionally and an
architecture without a spec runs unchanged through ``ArchAdapter()``.
"""

from argparse import Namespace
from collections.abc import Callable, Iterable

import torch
import torch.nn as nn

from miles.backends.fsdp_utils.adaptations.packing import hf_attention_packing_kwargs
from miles.backends.fsdp_utils.adaptations.precision import PrecisionPolicy
from miles.backends.fsdp_utils.adaptations.routing_replay import RoutingReplayAdapter

# only sdpa is checked to give the same logits without the flash-attention varlen kwargs
_ATTENTION_WITHOUT_VARLEN_KWARGS = frozenset({"sdpa"})


def _reads_no_varlen_kwargs(attn_implementation) -> bool:
    """Whether the run's attention implementation reads no varlen kwargs. A per-tower mapping (HF's
    {"text_config": ..., "vision_config": ...}) or no value keeps them."""
    return isinstance(attn_implementation, str) and attn_implementation in _ATTENTION_WITHOUT_VARLEN_KWARGS


# (name, full unsharded tensor, model) -> the (name, tensor) pairs the rollout engine loads instead
ParamExpand = Callable[[str, torch.Tensor, nn.Module], Iterable[tuple[str, torch.Tensor]]]


class ArchAdapter:
    model_types: frozenset[str] = frozenset()
    # True only after a successful FSDP RL run or dedicated FSDP e2e coverage.
    verified: bool = False
    # None means the architecture has no MoE router to replay.
    routing_replay: RoutingReplayAdapter | None = None
    # stock HF modeling takes the packed boundaries (FlashAttention-4 needs them); remote code may not
    passes_attention_packing_kwargs: bool = False

    def resolve_precision(self, base: PrecisionPolicy, args: Namespace) -> PrecisionPolicy:
        """Adjust the backend's default precision policy for this architecture."""
        return base

    def patch_classes(self, args: Namespace) -> None:
        """Patch transformers classes before the model is constructed."""

    def patch_model(self, model: nn.Module, args: Namespace) -> None:
        """Patch a freshly constructed model (or the classes discovered from it). Runs for both the actor
        and the ref model, so it must be idempotent."""

    def packing_kwargs(
        self,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...],
        max_seqlen: int,
        num_documents: int,
        attn_implementation: str | None = None,
    ) -> dict[str, object]:
        """Extra forward kwargs that tell this architecture's modeling where the packed documents that
        ``get_batch`` recorded start. A model on HF's sdpa attention gets none: sdpa takes the boundaries from
        ``position_ids`` and reads no varlen kwargs."""
        if not self.passes_attention_packing_kwargs or _reads_no_varlen_kwargs(attn_implementation):
            return {}
        return hf_attention_packing_kwargs(
            cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, num_documents=num_documents
        )

    def param_transform(self, name: str, param: torch.Tensor) -> ParamExpand | None:
        """How to rewrite ``param`` for the rollout engine at weight sync, or None to stream it unchanged."""
        return None
