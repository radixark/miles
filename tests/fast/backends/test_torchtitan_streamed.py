"""StreamedDecoder must match tied references, restore dtypes and reject divergent replay."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("torchtitan")
from tests.manual.tpu.selected.streamed import Stage, StreamedDecoder  # noqa: E402


def _model(stages, **kwargs):
    spec = StreamedDecoder.Config(tokens=torch.tensor([1, 2]), positions=torch.arange(2), stages=stages, **kwargs)
    with torch.device("meta"):
        model = spec.build()
    model.to_empty(device="cpu")
    model.init_weights()
    return model


@pytest.mark.parametrize("fused", [False, True])
def test_streamed_training_matches_tied_reference(fused):
    torch.manual_seed(24)
    weight = nn.Parameter(torch.randn(4, 3))
    unused = nn.Parameter(torch.ones(2))
    reference = weight.detach().clone().requires_grad_()
    embed = Stage({"word.weight": weight}, lambda t: weight[t])
    project = Stage({"word.weight": weight, "unused": unused}, lambda h: (h @ weight.T).square().sum())
    model = _model([embed, project], fused_loss=fused)
    assert model.word.weight is not weight
    assert list(model.state_dict()) == ["unused", "word.weight"]
    for _ in range(2):
        y = model(model.tokens)
        if fused:
            y = model.compute_loss(y)
        expected = (reference[model.tokens] @ reference.T).square().sum()
        y.backward()
        expected.backward()
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(model.word.weight.grad, reference.grad)
        assert model.unused.grad is None
        assert not weight.numel() and not unused.numel()
    with torch.no_grad():
        out = model(model.tokens)
        assert not out.requires_grad
        torch.testing.assert_close(model.compute_loss(out) if fused else out, expected)
        assert not weight.numel()


def test_streamed_weight_identity_and_batch_guards(monkeypatch):
    param = nn.Parameter(torch.ones(1))
    stage = Stage({"w": param}, lambda x: x * param)
    with pytest.raises(ValueError, match="conflicting"):
        _model([stage, Stage({"w": nn.Parameter(torch.ones(1))}, stage.run)])
    with pytest.raises(ValueError, match="tied"):
        _model([stage, Stage({"other": param}, stage.run)])
    model = _model([stage])
    batch = {"input": model.tokens, "positions": model.positions, "labels": torch.zeros(2)}
    assert model.preprocess_inputs(batch)[0] is model.tokens
    for key in ("input", "positions"):
        with pytest.raises(ValueError, match="batch"):
            model.preprocess_inputs({**batch, key: batch[key] + 1})
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    with pytest.raises(ValueError, match="single rank"):
        model._apply_fsdp(training=SimpleNamespace(enable_cpu_offload=True))
    with pytest.raises(ValueError, match="CPU offload"):
        model._apply_fsdp(training=SimpleNamespace(enable_cpu_offload=False))


def test_streamed_failure_releases_weight():
    weight = nn.Parameter(torch.ones(1))

    def fail(x):
        assert weight.dtype == torch.bfloat16 and weight.numel() == 1
        raise RuntimeError("stage failed")

    model = _model([Stage({"w": weight}, fail, torch.bfloat16)])
    with pytest.raises(RuntimeError, match="stage failed"):
        model(model.tokens)
    assert not weight.numel()
    assert model.w.dtype == torch.float32


@pytest.mark.parametrize("engine_eval", [False, True])
def test_scoring_chooses_the_right_graph(engine_eval):
    w = nn.Parameter(torch.ones(1))

    def project(x):
        return x * w if torch.is_grad_enabled() else x * w + 1

    model = _model([Stage({"w": w}, project)], engine_eval=engine_eval)
    torch.testing.assert_close(model(model.tokens), model.tokens.float())
    with torch.no_grad():
        out = model(model.tokens)
    torch.testing.assert_close(out, model.tokens.float() + int(engine_eval))
    assert not out.requires_grad and model.w.grad is None and not w.numel()


def test_streamed_tied_weights_restore_source_dtype():
    weight = nn.Parameter(torch.tensor([1.003]))
    project = Stage({"w": weight}, lambda x: x * weight, torch.bfloat16)
    scale = Stage({"w": weight}, lambda x: x * weight)
    model = _model([project, scale])
    for _ in range(2):
        out = model(model.tokens)
        torch.testing.assert_close(out, model.tokens.bfloat16() * model.w)
        out.sum().backward()
        assert weight.dtype == torch.float32 and not weight.numel()


def test_streamed_rejects_different_replay_output():
    weight = nn.Parameter(torch.ones(1))
    masks = iter([torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])])
    model = _model([Stage({"w": weight}, lambda x: x * weight * next(masks))])
    with pytest.raises(RuntimeError, match="deterministic"):
        model(model.tokens).sum().backward()
    assert not weight.numel() and model.w.grad is None


@pytest.mark.parametrize(
    ("name", "engine_eval", "sgd"),
    [("Qwen3.5-122B-A10B", True, False), ("Kimi-K3", False, True), ("DeepSeek-V3.1", False, False)],
)
def test_diagnostic_uses_model_name_with_revision_cache_path(name, engine_eval, sgd, tmp_path, monkeypatch):
    from tests.manual.tpu.selected import engine

    captured = []

    class _FakeTrainer:
        Config = engine.c.TitanTrainer.Config

        def __init__(self, config):
            captured.append(config)

    monkeypatch.setattr(engine.c, "TitanTrainer", _FakeTrainer)
    monkeypatch.setattr(engine.tempfile, "mkdtemp", lambda: str(tmp_path))
    snapshot = tmp_path / ("a" * 40)
    tokens = torch.arange(4)
    engine.build([], snapshot, tokens, tokens, 2, model_name=name)
    config = captured[0]
    assert config.hf_assets_path == str(snapshot)
    assert config.model.engine_eval is engine_eval
    assert isinstance(config.optim.optimizer.optimizers[0], engine.SGD.Config) is sgd
