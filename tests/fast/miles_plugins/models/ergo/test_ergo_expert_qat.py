"""--routed-expert-qat reaches the Megatron config that Ergo's own model provider builds."""

import dataclasses
from types import SimpleNamespace

import pytest

pytest.importorskip("megatron.core.transformer.moe.moe_layer")
from miles_plugins.models.ergo import model  # noqa: E402


@dataclasses.dataclass
class _Config:
    fp8: str | None = "e4m3"
    fp4: str | None = None
    moe_grouped_gemm: bool = True
    moe_expert_fake_quant: str | None = None


def _provide(monkeypatch, config: _Config, routed_expert_qat: str | None) -> _Config:
    monkeypatch.setattr(model, "core_transformer_config_from_args", lambda args: config)
    monkeypatch.setattr(model, "build_ergo_model", lambda config, **kwargs: config)
    backend = SimpleNamespace(
        padded_vocab_size=128, max_position_embeddings=128, rotary_base=10000.0, fp16_lm_cross_entropy=False
    )
    return model.ergo_model_provider(args=SimpleNamespace(backend=backend, routed_expert_qat=routed_expert_qat))


@pytest.mark.parametrize("routed_expert_qat", [None, "mxfp4"])
def test_the_provider_passes_routed_expert_qat_to_megatron(monkeypatch, routed_expert_qat) -> None:
    assert _provide(monkeypatch, _Config(), routed_expert_qat).moe_expert_fake_quant == routed_expert_qat


def test_the_provider_rejects_qat_without_a_quantized_training_recipe(monkeypatch) -> None:
    """Megatron marks a pass's first microbatch, when the weights are rounded, only under an FP8 or FP4 recipe."""
    with pytest.raises(ValueError, match="FP8 or FP4 training recipe"):
        _provide(monkeypatch, _Config(fp8=None), "mxfp4")
