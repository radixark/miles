"""Native-LoRA spec for the Qwen3.5 GatedDeltaNet mixer layers (``linear_attn``)."""

from __future__ import annotations

import dataclasses

import torch.nn as nn

from miles.backends.megatron_utils.lora.native.modules.gdn import (
    LoRAGDNInProj,
    LoRAReplicatedGDNInProjQKV,
    attach_projection_delta,
)
from miles.backends.megatron_utils.lora.native.modules.linear import (
    LoRAReplicatedPlainLinear,
    LoRAUnreducedRowLinear,
    attach_adapter_forward,
    build_adapter,
)
from miles.backends.megatron_utils.lora.native.spec import layout as L
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles.backends.megatron_utils.lora.native.spec.layout import ModuleLayout, ProjectionBinding, attach_layout
from miles.utils.lora.hf_lora_targets import GDN_IN_PROJ_COMPONENTS_BY_MODULE, gdn_in_proj_served_targets

# (HF module a target selects, exported component, parameter prefix)
GDN_IN_PROJ_COMPONENTS = tuple(
    (module, component, component.removeprefix("in_proj_"))
    for module, components in GDN_IN_PROJ_COMPONENTS_BY_MODULE.items()
    for component in components
)


class Qwen35GDNSpec:
    """Canonical per-component adapters on the GDN input projections, and a row adapter on ``out_proj``.

    The layer gathers the sequence-parallel input itself and reduces ``out_proj``'s partial sums, so the
    adapters follow the full-sequence TP semantics.
    """

    name = "qwen3_5_gdn"
    hf_block = "linear_attn"
    supported_targets = frozenset(host for host, _component, _prefix in GDN_IN_PROJ_COMPONENTS) | {"out_proj"}
    out_proj_layout = ModuleLayout(
        name="qwen3_5_gdn_out_proj",
        full_sequence=True,
        singles=(
            ProjectionBinding(
                projection=ProjectionSpec("out_proj", "o", ShardLayout.ROW),
                module_attr="out_proj",
                in_dim=L.host_in_local("out_proj"),
                out_dim=L.hidden_size,
                adapter_attr="lora_o_adapter",
                adapter_class=LoRAUnreducedRowLinear,
            ),
        ),
    )

    def attach(self, block: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        if not hasattr(block, "linear_attn"):  # config-access-exempt: only GDN mixer layers carry linear_attn
            return 0
        gdn = block.linear_attn
        hosts = (gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a)
        assert all(
            section is host.weight for section, host in zip(gdn.in_proj_sections(), hosts, strict=True)
        ), f"{type(gdn).__name__}'s in_proj GEMM is not the Qwen3.5 [in_proj_qkv, z, b, a] the adapter packs into"
        context = dataclasses.replace(context, full_sequence=True)
        hf_prefix = context.naming.block_prefix(layer, gdn.in_proj_qkv.weight, ["in_proj_qkv"])
        active = tuple(
            ProjectionSpec(component, param_prefix, ShardLayout.COLUMN)
            for host, component, param_prefix in GDN_IN_PROJ_COMPONENTS
            if context.lora.selects(f"{hf_prefix}{host}")
        )
        count = 0
        if active:
            L.assert_no_slots_under_cp_relayout(context)
            adapter = build_adapter(
                lambda slot_context: LoRAGDNInProj(
                    hf_prefix=hf_prefix, gdn=gdn, context=slot_context, projections=active
                ),
                context,
            )
            gdn.lora_in_proj_adapter = adapter
            attach_projection_delta(gdn, adapter)
            count += 1
        return count + attach_layout(gdn, self.out_proj_layout, layer, context)

    def served_targets(self, modules: list[str], hf_targets: list[str]) -> list[str]:
        return gdn_in_proj_served_targets(modules, hf_targets, self.hf_block)


def _replicated_binding(hf_leaf: str, param_prefix: str, in_dim, out_dim) -> ProjectionBinding:
    return ProjectionBinding(
        projection=ProjectionSpec(hf_leaf, param_prefix, ShardLayout.REPLICATED),
        module_attr=hf_leaf,
        in_dim=in_dim,
        out_dim=out_dim,
        adapter_attr=f"lora_{param_prefix}_adapter",
        adapter_class=LoRAReplicatedPlainLinear,
    )


class ReplicatedGDNSpec(Qwen35GDNSpec):
    """The Qwen3.8-Next / Qwen4 GDN: every TP rank runs the whole mixer on the gathered sequence through
    separate plain ``nn.Linear`` hosts, so each adapter is replicated and its gradients need no TP sum."""

    name = "replicated_gdn"
    layout = ModuleLayout(
        name="replicated_gdn",
        full_sequence=True,
        singles=(
            _replicated_binding("in_proj_z", "z", L.hidden_size, L.host_out_local("in_proj_z")),
            _replicated_binding("in_proj_b", "b", L.hidden_size, L.host_out_local("in_proj_b")),
            _replicated_binding("in_proj_a", "a", L.hidden_size, L.host_out_local("in_proj_a")),
            _replicated_binding("out_proj", "o", L.host_in_local("out_proj"), L.hidden_size),
        ),
    )

    def attach(self, block: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        if not hasattr(block, "linear_attn"):  # config-access-exempt: only GDN mixer layers carry linear_attn
            return 0
        gdn = block.linear_attn
        context = dataclasses.replace(context, full_sequence=True)
        hf_prefix = context.naming.block_prefix(layer, gdn.in_proj_qkv.weight, ["in_proj_qkv"])
        if any(context.lora.selects(f"{hf_prefix}{host}") for host in GDN_IN_PROJ_COMPONENTS_BY_MODULE):
            L.assert_no_slots_under_cp_relayout(context)
        count = 0
        if context.lora.selects(f"{hf_prefix}in_proj_qkv"):
            active = tuple(
                ProjectionSpec(component, param_prefix, ShardLayout.REPLICATED)
                for host, component, param_prefix in GDN_IN_PROJ_COMPONENTS
                if host == "in_proj_qkv"
            )
            adapter = build_adapter(
                lambda slot_context: LoRAReplicatedGDNInProjQKV(
                    hf_prefix=hf_prefix, gdn=gdn, context=slot_context, projections=active
                ),
                context,
            )
            gdn.lora_qkv_adapter = adapter
            attach_adapter_forward(gdn.in_proj_qkv, adapter)
            count += 1
        return count + attach_layout(gdn, self.layout, layer, context)
