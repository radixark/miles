"""The output-head (lm_head) adapter."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.megatron_utils.lora.native.distributed import branch_input
from miles.backends.megatron_utils.lora.native.modules.linear import (
    LoRADraw,
    PhasedLoRAAdapter,
    new_lora_a_parameter,
    new_lora_b_parameter,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext


class LoRAOutputHead(PhasedLoRAAdapter):
    """The lm_head projection, with optional muP input scaling and vocab-pad trim."""

    def __init__(
        self,
        *,
        hf_prefix: str,
        reference: torch.Tensor,
        context: AttachContext,
        vocab_local: int,
        mup_width_multiplier: float | None = None,
        unpadded_vocab_size: int | None = None,
        tied: bool = False,
    ):
        super().__init__(hf_prefix, (), context.tp_rank)
        self.context = context
        self.mup = float(mup_width_multiplier) if mup_width_multiplier else None
        self.unpadded_vocab_size = unpadded_vocab_size
        self.tied = tied
        self.register_parameter(
            "head_A",
            new_lora_a_parameter(
                reference,
                (context.lora.rank, context.transformer_config.hidden_size),
                init=context.lora.a_init_method,
                draw=LoRADraw(hf_prefix.rstrip(".")),
                seed=context.lora.seed,
                grad_sum_group="tp",
            ),
        )
        self.register_parameter(
            "head_B", new_lora_b_parameter(reference, (vocab_local, context.lora.rank), partition_dim=0)
        )

    def prepare_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        scaled = x / self.mup if self.mup else x
        return branch_input(scaled, base_module, self.context)

    def project_down(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.head_A)

    def project_up(self, down: torch.Tensor) -> torch.Tensor:
        return F.linear(down, self.head_B)

    def weight_deltas(self):
        """The host divides its input by muP too, so the merged head carries the full delta."""
        (host,) = self._hosts
        assert not self.tied, (
            f"cannot merge the {self.hf_prefix!r} adapter: the output head shares the input embedding's weight, "
            "and the adapter applies to the output side only; export the adapter, not merged weights"
        )
        yield host.weight, lambda: self.context.lora.scale * (self.head_B.float() @ self.head_A.float())

    def export_plan(self, gather) -> list:
        head_b = gather.request(self.head_B, 0)

        def trimmed() -> torch.Tensor:
            full = head_b()
            return full[: self._served_rows(full.shape[0])]

        return [
            (f"{self.hf_prefix}lora_A.weight", self.head_A),
            (f"{self.hf_prefix}lora_B.weight", trimmed),
        ]

    def load_plan(self, take) -> list:
        vocab_local = self.head_B.shape[0]
        lo = self.tp_rank * vocab_local
        padded_rows = vocab_local * self.context.tp_size
        served_rows = self._served_rows(padded_rows)
        head_b = take(f"{self.hf_prefix}lora_B.weight")
        # miles exports the served rows; an adapter written over Megatron's padded vocab loads as is
        assert served_rows <= head_b.shape[0] <= padded_rows, (
            f"{self.hf_prefix}lora_B has {head_b.shape[0]} rows, not between the served {served_rows} and the "
            f"padded {padded_rows}"
        )
        # rows past the adapter's B, up to Megatron's padded vocab, get no logit delta
        head_b = F.pad(head_b, (0, 0, 0, padded_rows - head_b.shape[0]))
        return [
            (self.head_A, take(f"{self.hf_prefix}lora_A.weight")),
            (self.head_B, head_b[lo : lo + vocab_local]),
        ]

    def padded_local_rows(self) -> slice:
        """This rank's head_B rows past the served vocab: Megatron's vocab padding, which the export trims."""
        vocab_local = self.head_B.shape[0]
        served = self._served_rows(vocab_local * self.context.tp_size)
        return slice(min(max(served - self.tp_rank * vocab_local, 0), vocab_local), vocab_local)

    def padding_rows(self) -> tuple[int, int]:
        """Megatron's padding rows over every TP rank, and where this rank's first one sits among them."""
        vocab_local = self.head_B.shape[0]
        served = self._served_rows(vocab_local * self.context.tp_size)
        return (
            vocab_local * self.context.tp_size - served,
            self.tp_rank * vocab_local + self.padded_local_rows().start - served,
        )

    def _served_rows(self, padded_rows: int) -> int:
        return min(self.unpadded_vocab_size or padded_rows, padded_rows)
