"""NemotronH (Mamba2 hybrid): repair SGLang's pattern parser and pass packed document boundaries to HF."""

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import hf_packing_kwargs


def _repair_pattern_to_list() -> None:
    """``import sglang`` monkeypatches ``NemotronHConfig._pattern_to_list`` to drop unmapped chars,
    silently deleting every ``-`` (MLP) layer, so any transformers-side NemotronH constructed afterwards
    is mis-shaped (wrong depth, shifted attention layers). Probe for that and re-assert the full native
    mapping; a healthy implementation (keeps the MLP entry) is left untouched."""
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

    try:
        probe = NemotronHConfig._pattern_to_list("M-")
    except KeyError:
        return  # pre-'-' transformers: no silent corruption to repair; construction will fail loudly
    if probe != ["mamba"]:
        return

    @staticmethod
    def _pattern_to_list(pattern: str) -> list:
        pattern_mapping = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}
        return [pattern_mapping[char] for char in pattern]

    NemotronHConfig._pattern_to_list = _pattern_to_list


class NemotronHAdapter(ArchAdapter):
    model_types = frozenset({"nemotron_h"})
    verified = True

    def patch_classes(self, args):
        _repair_pattern_to_list()

    def packing_kwargs(self, *, cu_seqlens, cu_seqlens_host, max_seqlen, num_documents):
        # Transformers 5.19 forwards seq_idx to the fused training kernel and the separate conv and
        # scan kernels used for reference log-probs. Resetting position_ids alone does not reset Mamba2.
        return hf_packing_kwargs(cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

    def patch_model(self, model, args):
        # Only legacy mixers with cuda_kernels_forward need the position_ids-based patch.
        from miles.backends.fsdp_utils.models.nemotron_h import (
            apply_nemotron_h_sglang_match_patch,
            isolate_torch_mamba_documents,
        )

        if not apply_nemotron_h_sglang_match_patch(model):
            isolate_torch_mamba_documents(model)
