"""Glimmer stores one full-width attention gate per query head, separate from the MLP gate."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GlimmerQKVG:
    """MCore packs [queries, gates, key, value] inside each local query group."""

    heads: int
    groups: int
    head_dim: int

    def __post_init__(self):
        if min(self.heads, self.groups, self.head_dim) <= 0 or self.heads % self.groups:
            raise ValueError(f"Invalid Glimmer attention geometry: {self}")

    @property
    def rows(self) -> dict[str, int]:
        q = self.heads * self.head_dim
        kv = self.groups * self.head_dim
        return {"q": q, "gate": q, "k": kv, "v": kv}

    def pack_delta(self, delta: torch.Tensor) -> torch.Tensor:
        parts = delta.split(tuple(self.rows.values()), dim=-1)
        return torch.cat([part.unflatten(-1, (self.groups, -1)) for part in parts], dim=-1).flatten(-2)

    def split_weight(self, weight: torch.Tensor) -> tuple[torch.Tensor, ...]:
        widths = [rows // self.groups for rows in self.rows.values()]
        packed = weight.unflatten(0, (self.groups, sum(widths)))
        return tuple(part.flatten(0, 1).contiguous() for part in packed.split(widths, dim=1))
