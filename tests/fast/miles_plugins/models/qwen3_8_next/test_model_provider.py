from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.fast.fixtures.qwen_provider_fixtures import qwen_provider_sdk

from miles.backends.training_utils.model_companion import ModelCompanion
from miles_plugins.models.qwen3_8_next.model_provider import get_qwen3_8_next_model_provider

__all__ = ["qwen_provider_sdk"]


class TestQwenProviderConfig:
    def test_the_base_provider_is_selected_without_mutating_the_custom_provider_request(
        self, qwen_provider_sdk: SimpleNamespace
    ) -> None:
        """A frozen custom-provider config survives base-model construction without recursive dispatch."""
        args = qwen_provider_sdk.args
        original = args.model_dump()

        model = get_qwen3_8_next_model_provider(pre_process=False, post_process=True, vp_stage=3, args=args)

        assert args.model_dump() == original
        [constructed] = qwen_provider_sdk.constructed
        assert constructed["pre_process"] is False
        assert constructed["post_process"] is True
        assert constructed["vp_stage"] == 3
        assert constructed["vocab_size"] == 8
        assert any(isinstance(module, ModelCompanion) for module in model.modules())


def test_qwen4_multimodal_uses_next_decoder_and_installs_ple(monkeypatch: pytest.MonkeyPatch) -> None:
    from miles_plugins.models.qwen3_5 import model as qwen
    from miles_plugins.models.qwen3_8_next import model_provider, qwen3_8_next

    build = Mock()
    install = Mock()
    monkeypatch.setattr(qwen, "build_qwen_mm_model", build)
    monkeypatch.setattr(model_provider, "_install_ple_context_hooks", install)
    args = SimpleNamespace(backend=SimpleNamespace(context_parallel_size=1))
    model = model_provider.qwen4_mm_model_provider(pre_process=True, post_process=False, vp_stage=2, args=args)

    build.assert_called_once_with(args, qwen3_8_next.get_qwen3_8_next_spec, True, False, 2)
    install.assert_called_once_with(model)


def test_qwen4_multimodal_rejects_context_parallelism() -> None:
    from miles_plugins.models.qwen3_8_next.model_provider import qwen4_mm_model_provider

    args = SimpleNamespace(backend=SimpleNamespace(context_parallel_size=2))
    with pytest.raises(ValueError, match="--context-parallel-size 1"):
        qwen4_mm_model_provider(args=args)
