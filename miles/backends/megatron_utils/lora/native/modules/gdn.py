"""Native LoRA on a GatedDeltaNet's input projections, which the core runs as one GEMM in ``project``."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.distributed import apply_lora_dropout
from miles.backends.megatron_utils.lora.native.modules.linear import LoRASplitAdapter, NativeMultiLoRAAdapter
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout


class LoRAReplicatedGDNInProjQKV(LoRASplitAdapter):
    """Independent q / k / v adapters over a TP-replicated GDN's plain ``in_proj_qkv``, whose rows keep HF's
    flat [Q_all, K_all, V_all] order."""

    layout = ShardLayout.REPLICATED
    host_returns_bias = False

    def __init__(
        self,
        *,
        hf_prefix: str,
        gdn: nn.Module,
        context: AttachContext,
        projections: Sequence[ProjectionSpec],
    ):
        super().__init__(
            hf_prefix=hf_prefix,
            reference=gdn.in_proj_qkv.weight,
            context=context,
            projections=projections,
            rows_by_param_prefix={"q": gdn.key_dim, "k": gdn.key_dim, "v": gdn.value_dim},
        )


class LoRAGDNInProj(LoRASplitAdapter):
    """Independent q / k / v / z / b / a adapters over a Qwen3.5 GDN's ``in_proj_qkv`` / ``z`` / ``b`` / ``a``.

    Each TP rank's key heads are a contiguous slice of the HF rows, so every component is column parallel
    in HF row order; the q / k / v delta is then regrouped into the conv's group-major rows.
    """

    def __init__(
        self,
        *,
        hf_prefix: str,
        gdn: nn.Module,
        context: AttachContext,
        projections: Sequence[ProjectionSpec],
    ):
        # megatron_to_hf loads every converter; argument parsing imports this module (#4201)
        from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import group_major

        local = gdn.local
        rows_by_param_prefix = {
            "q": local.key_dim,
            "k": local.key_dim,
            "v": local.value_dim,
            "z": local.value_dim,
            "b": local.num_v_heads,
            "a": local.num_v_heads,
        }
        reference = gdn.in_proj_qkv.weight
        super().__init__(
            hf_prefix=hf_prefix,
            reference=reference,
            context=context,
            projections=projections,
            rows_by_param_prefix=rows_by_param_prefix,
        )
        flat_qkv = torch.arange(local.qkv_dim, device=reference.device)
        group_major_qkv = group_major(list(flat_qkv.split([local.key_dim, local.key_dim, local.value_dim])), local)
        rest = torch.arange(local.qkv_dim, sum(rows_by_param_prefix.values()), device=reference.device)
        self.register_buffer("out_perm", torch.cat([group_major_qkv, rest]), persistent=False)

    def _branch_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        # the layer has already moved x into the TP region for the projection GEMM
        return apply_lora_dropout(x, self.context, base_module.training)

    def _pack(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.index_select(-1, self.out_perm)

    def weight_deltas(self):
        (gdn,) = self._hosts
        reference = gdn.in_proj_qkv.weight
        group_major_qkv = self.out_perm[: gdn.local.qkv_dim]
        slots_by_host = (
            (gdn.in_proj_qkv, ("q", "k", "v"), group_major_qkv),
            (gdn.in_proj_z, ("z",), None),
            (gdn.in_proj_b, ("b",), None),
            (gdn.in_proj_a, ("a",), None),
        )
        for host, names, rows in slots_by_host:
            yield host.weight, lambda names=names, rows=rows: self._host_weight_delta(names, rows, reference)

    def _host_weight_delta(
        self, names: tuple[str, ...], rows: torch.Tensor | None, reference: torch.Tensor
    ) -> torch.Tensor:
        """One host's slice of ``_packed_weight_delta``, without the other hosts' ``B @ A``."""
        delta = torch.cat([self._slot_weight_delta(name, reference) for name in names], dim=0)
        if rows is not None:
            delta = delta.index_select(0, rows)
        return self.context.lora.scale * delta


def attach_projection_delta(gdn: nn.Module, adapter: LoRAGDNInProj | NativeMultiLoRAAdapter) -> None:
    """Add the adapter's delta to the GDN's q/k/v, z, b and a projections, which ``project`` computes."""
    original = gdn.project

    def project(x):
        projections = original(x)
        deltas = adapter(x, gdn).split(gdn.in_proj_widths, dim=-1)
        return type(projections)(
            *(adapter.add_delta(projection, delta) for projection, delta in zip(projections, deltas, strict=True))
        )

    gdn.project = project
    adapter.bind_host(gdn)
