"""NemotronH (Mamba2 hybrid): a config-time repair of sglang's stale pattern-parsing monkeypatch, a
packed-doc reset patch, and the HF-native unfuse of the MoE variants' batched experts at weight sync."""

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.weight_bridge import is_batched_experts_param, unfuse_batched_experts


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

    def patch_model(self, model, args):
        if args.trie_packing:
            raise ValueError("--trie-packing does not support NemotronH (Mamba2 hybrid)")
        # HF's NemotronH mixer hardcodes seq_idx=None, so per-document resets need a patch, not kwargs.
        from miles.backends.fsdp_utils.models.nemotron_h import apply_nemotron_h_sglang_match_patch

        apply_nemotron_h_sglang_match_patch(model)

    def param_transform(self, name, param):
        # sglang's NemotronH loader only logs a warning for a batched experts tensor and keeps its old experts
        return unfuse_batched_experts if is_batched_experts_param(name, param) else None
