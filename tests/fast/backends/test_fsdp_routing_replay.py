from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["replay"])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch.nn as nn

from miles.backends.fsdp_utils.adaptations import routing_replay
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.utils.arguments import resolve_fsdp_num_layers
from miles.utils.replay_base import indexer_replay_manager, routing_replay_manager


class _FakeRouter(nn.Module):
    def forward(self, x):
        return x


class _FakeDense(nn.Module):
    def forward(self, x):
        return x


def _model_with_layers(kinds):
    """kinds[i] == 'moe' builds a layer whose .mlp.gate is a _FakeRouter; 'dense' builds _FakeDense."""
    layers = nn.ModuleList()
    for kind in kinds:
        mlp = nn.Module()
        mlp.gate = _FakeRouter() if kind == "moe" else _FakeDense()
        layer = nn.Module()
        layer.mlp = mlp
        layers.append(layer)
    inner = nn.Module()
    inner.layers = layers
    model = nn.Module()
    model.model = inner
    return model


@pytest.fixture(autouse=True)
def _reset_manager():
    routing_replay_manager.enabled = False
    routing_replay_manager.replays = []
    routing_replay_manager.current = None
    yield
    for manager in (routing_replay_manager, indexer_replay_manager):
        manager.enabled = False
        manager.replays = []
        manager.current = None
        manager.stage = routing_replay.FALLTHROUGH


def _replay_flags(**flags):
    off = dict(
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        use_indexer_replay=False,
        use_rollout_indexer_replay=False,
        ci_test=False,
    )
    return Namespace(**{**off, **flags})


def test_discover_returns_global_layer_index_skipping_dense():
    model = _model_with_layers(["dense"] + ["moe"] * 4)
    found = routing_replay.discover_moe_modules(model, "_FakeRouter")
    assert [idx for idx, _ in found] == [1, 2, 3, 4]


def test_discover_is_sorted_by_layer_index():
    model = _model_with_layers(["moe"] * 12)
    found = routing_replay.discover_moe_modules(model, "_FakeRouter")
    assert [idx for idx, _ in found] == list(range(12))


def test_discover_finds_layers_behind_an_extra_wrapper():
    model = _model_with_layers(["moe"] * 3)
    outer = nn.Module()
    outer.language_model = model
    assert [idx for idx, _ in routing_replay.discover_moe_modules(outer, "_FakeRouter")] == [0, 1, 2]


def test_install_assigns_stream_idx_equal_to_global_layer_index():
    routing_replay_manager.enabled = True
    adapter = routing_replay.RoutingReplayAdapter(name="fake", module_cls_name="_FakeRouter", install=lambda m: None)
    model = _model_with_layers(["dense", "moe", "moe"])

    count = routing_replay.install(model, adapter)

    assert count == 2
    assert [r.stream_idx for r in routing_replay_manager.replays] == [1, 2]


def test_install_calls_the_adapter_once_per_moe_layer():
    routing_replay_manager.enabled = True
    installed = []
    adapter = routing_replay.RoutingReplayAdapter(
        name="fake_counted", module_cls_name="_FakeRouter", install=installed.append
    )
    model = _model_with_layers(["dense", "moe", "moe", "moe"])

    routing_replay.install(model, adapter)

    assert len(installed) == 3
    assert all(isinstance(m, _FakeRouter) for m in installed)


def test_install_is_a_noop_when_manager_disabled():
    routing_replay_manager.enabled = False
    adapter = routing_replay.RoutingReplayAdapter(
        name="fake_off", module_cls_name="_FakeRouter", install=lambda m: None
    )
    model = _model_with_layers(["moe", "moe"])

    assert routing_replay.install(model, adapter) == 0
    assert routing_replay_manager.replays == []


def test_install_raises_when_the_arch_has_no_adapter():
    routing_replay_manager.enabled = True
    with pytest.raises(ValueError, match="no routing-replay adapter"):
        routing_replay.install(_model_with_layers(["moe"]), None)


def test_install_raises_when_adapter_matches_but_finds_no_layers():
    routing_replay_manager.enabled = True
    adapter = routing_replay.RoutingReplayAdapter(name="empty", module_cls_name="_NotPresent", install=lambda m: None)
    with pytest.raises(ValueError, match="found no MoE layers"):
        routing_replay.install(_model_with_layers(["moe"]), adapter)


def test_specs_declare_adapters_for_every_supported_model_type():
    expected = {
        "qwen3_moe": "Qwen3MoeTopKRouter",
        "qwen3_5_moe_text": "Qwen3_5MoeTopKRouter",
        "glm4_moe_lite": "Glm4MoeLiteMoE",
    }
    for model_type, module_cls_name in expected.items():
        adapter = resolve_arch_adapter(SimpleNamespace(model_type=model_type)).routing_replay
        assert adapter is not None, model_type
        assert adapter.module_cls_name == module_cls_name


def test_dense_archs_do_not_resolve_to_a_moe_adapter():
    for model_type in ("qwen3_5_text", "qwen3"):
        assert resolve_arch_adapter(SimpleNamespace(model_type=model_type)).routing_replay is None


def test_enable_follows_each_managers_flag():
    assert routing_replay.enable(_replay_flags(use_routing_replay=True)) is True
    assert (routing_replay_manager.enabled, indexer_replay_manager.enabled) == (True, False)
    assert routing_replay.enable(_replay_flags(use_indexer_replay=True)) is True
    assert (routing_replay_manager.enabled, indexer_replay_manager.enabled) == (False, True)
    assert routing_replay.enable(_replay_flags()) is False


def test_enable_turns_on_the_replay_check_only_under_ci_test():
    routing_replay.enable(_replay_flags(use_routing_replay=True, ci_test=True))
    assert routing_replay_manager.enable_check_replay_result is True
    assert indexer_replay_manager.enable_check_replay_result is False

    routing_replay.enable(_replay_flags(use_routing_replay=True))
    assert routing_replay_manager.enable_check_replay_result is False


def _log_prob_stages(args):
    with routing_replay.log_prob_stage(args):
        return routing_replay_manager.stage, indexer_replay_manager.stage


def test_log_prob_stage_is_fallthrough_when_disabled():
    routing_replay.enable(_replay_flags())
    args = _replay_flags(use_rollout_routing_replay=True, use_rollout_indexer_replay=True)
    assert _log_prob_stages(args) == (routing_replay.FALLTHROUGH, routing_replay.FALLTHROUGH)


def test_log_prob_stage_replays_what_came_from_the_rollout():
    args = _replay_flags(
        use_routing_replay=True,
        use_rollout_routing_replay=True,
        use_indexer_replay=True,
        use_rollout_indexer_replay=True,
    )
    routing_replay.enable(args)
    assert _log_prob_stages(args) == (routing_replay.REPLAY_FORWARD, routing_replay.REPLAY_FORWARD)
    assert (routing_replay_manager.stage, indexer_replay_manager.stage) == (
        routing_replay.FALLTHROUGH,
        routing_replay.FALLTHROUGH,
    )


def test_log_prob_stage_records_for_the_non_rollout_variant():
    # --use-routing-replay alone has nothing to replay yet: the queues are only filled by attach(),
    # which is gated on use_rollout_routing_replay. Replaying here would pop an empty queue.
    # Each manager follows its own flags: the indexer still replays the rollout's top-k.
    args = _replay_flags(use_routing_replay=True, use_indexer_replay=True, use_rollout_indexer_replay=True)
    routing_replay.enable(args)
    assert _log_prob_stages(args) == (routing_replay.RECORD, routing_replay.REPLAY_FORWARD)


def test_attach_is_skipped_for_the_non_rollout_variant():
    # Passing None for every downstream argument: reaching attach_replay_data would raise.
    routing_replay.attach(_replay_flags(use_routing_replay=True, use_indexer_replay=True), None, None, None)


def test_stage_sets_and_restores():
    routing_replay_manager.stage = routing_replay.REPLAY_BACKWARD
    with routing_replay.stage(routing_replay.REPLAY_FORWARD):
        assert routing_replay_manager.stage == routing_replay.REPLAY_FORWARD
    assert routing_replay_manager.stage == routing_replay.REPLAY_BACKWARD


def test_stage_restores_on_exception():
    routing_replay_manager.stage = routing_replay.REPLAY_BACKWARD
    with pytest.raises(RuntimeError):
        with routing_replay.stage(routing_replay.REPLAY_FORWARD):
            raise RuntimeError("boom")
    assert routing_replay_manager.stage == routing_replay.REPLAY_BACKWARD


def test_stage_nests():
    routing_replay_manager.stage = routing_replay.FALLTHROUGH
    with routing_replay.stage(routing_replay.REPLAY_BACKWARD):
        with routing_replay.stage(routing_replay.REPLAY_FORWARD):
            assert routing_replay_manager.stage == routing_replay.REPLAY_FORWARD
        assert routing_replay_manager.stage == routing_replay.REPLAY_BACKWARD
    assert routing_replay_manager.stage == routing_replay.FALLTHROUGH


def test_ref_model_creation_does_not_install_routing_replay():
    import inspect

    from miles.backends.fsdp_utils.actor import FSDPTrainRayActor

    # The ref model is built through the shared loader; only the actor's init installs R3.
    for builder in (FSDPTrainRayActor._create_ref_model, FSDPTrainRayActor._load_hf_model):
        assert "routing_replay.install" not in inspect.getsource(builder)


def test_resolve_num_layers_from_flat_config():
    cfg = SimpleNamespace(num_hidden_layers=48)
    assert resolve_fsdp_num_layers(cfg) == 48


def test_resolve_num_layers_unwraps_text_config():
    cfg = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=40))
    assert resolve_fsdp_num_layers(cfg) == 40


def test_resolve_num_layers_prefers_text_config_when_both_present():
    cfg = SimpleNamespace(num_hidden_layers=1, text_config=SimpleNamespace(num_hidden_layers=40))
    assert resolve_fsdp_num_layers(cfg) == 40


def test_resolve_num_layers_uses_get_text_config_when_available():
    text = SimpleNamespace(num_hidden_layers=47)
    cfg = SimpleNamespace(num_hidden_layers=1, get_text_config=lambda: text)
    assert resolve_fsdp_num_layers(cfg) == 47


def test_resolve_num_layers_falls_back_when_text_config_lacks_depth():
    cfg = SimpleNamespace(num_hidden_layers=32, text_config=SimpleNamespace())
    assert resolve_fsdp_num_layers(cfg) == 32


def test_resolve_num_layers_returns_none_when_absent():
    assert resolve_fsdp_num_layers(SimpleNamespace()) is None
