import importlib
import logging
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from tests.fast.fixtures.args_fixtures import make_trainer_args

from miles.backends.megatron_utils.checkpoint_request import CHECKPOINT_LOAD_FIELDS, MegatronCkptLoadConfig
from miles.backends.megatron_utils.lora.native.modules.linear import NativeLoRAAdapter
from miles.backends.megatron_utils.megatron_config import has_megatron_checkpoint
from miles.utils.init_once import InitOnce
from miles.utils.tensor_backper import TensorBackuper

_ACTOR_MODULE_NAME = "miles.backends.megatron_utils.actor"


class _FakeRandomState:
    def __init__(self) -> None:
        self.restores = 0

    def restore(self) -> None:
        self.restores += 1


@pytest.fixture(scope="module")
def actor_module():
    """Import the megatron actor with the one native dependency the fast environment lacks stubbed out."""
    package = importlib.import_module("miles.backends.megatron_utils")
    missing = object()
    saved_module = sys.modules.get(_ACTOR_MODULE_NAME, missing)
    saved_saver = sys.modules.get("torch_memory_saver", missing)
    saved_package_attr = getattr(package, "actor", missing)

    saver_module = ModuleType("torch_memory_saver")
    saver_module.torch_memory_saver = Mock()
    sys.modules["torch_memory_saver"] = saver_module
    sys.modules.pop(_ACTOR_MODULE_NAME, None)
    if saved_package_attr is not missing:
        delattr(package, "actor")

    try:
        try:
            module = importlib.import_module(_ACTOR_MODULE_NAME)
        except ImportError as e:
            pytest.skip(f"the megatron actor cannot be imported here: {e!r}")
        yield module
    finally:
        sys.modules.pop(_ACTOR_MODULE_NAME, None)
        if saved_module is not missing:
            sys.modules[_ACTOR_MODULE_NAME] = saved_module
        if saved_package_attr is missing:
            if hasattr(package, "actor"):
                delattr(package, "actor")
        else:
            package.actor = saved_package_attr
        if saved_saver is missing:
            sys.modules.pop("torch_memory_saver", None)
        else:
            sys.modules["torch_memory_saver"] = saved_saver


def _reload(actor: Any) -> int:
    resume = has_megatron_checkpoint(actor.args.backend.requested_load)
    values = {name: vars(actor.args.backend)[name] for name in CHECKPOINT_LOAD_FIELDS}
    if resume:
        values["load"] = actor.args.backend.requested_load
    request = MegatronCkptLoadConfig(
        resume_from_ckpt=resume,
        adapter_no_load_optim=bool(values["no_load_optim"]),
        **values,
    )
    actor.args.backend = type(actor.args.backend)(
        **{
            name: value
            for name, value in vars(actor.args.backend).items()
            if name not in (*CHECKPOINT_LOAD_FIELDS, "requested_load")
        }
    )
    return actor.load_state(request)


def _args(tmp_path: Path, **overrides) -> Namespace:
    defaults = dict(
        load=str(tmp_path / "pretrain"),
        requested_load=str(tmp_path / "pretrain"),
        save=str(tmp_path / "run"),
        ckpt_step=None,
        ref_ckpt_step=None,
        opd_teacher_ckpt_step=None,
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
        megatron_to_hf_mode="core",
        ref_update_interval=None,
        lora_rank=0,
        lora_adapter_path=None,
        multi_lora=False,
        colocate=False,
        rematerialize_param_from_master_weight=False,
        non_persistent_ckpt_type=None,
        fp16=False,
        use_precision_aware_optimizer=False,
        optimizer="adam",
        optimizer_cpu_offload=False,
        offload_optimizer_states=False,
        chunked_optimizer_state_offload=False,
        debug_rollout_only=False,
        async_save=False,
        offload_train=False,
        stream_optimizer_state_to_disk=False,
        keep_old_actor=False,
        use_pytorch_profiler=False,
        record_memory_history=False,
        use_checkpoint_opt_param_scheduler=True,
        global_batch_size=1,
    )
    defaults.update(overrides)
    return make_trainer_args(**defaults)


def _write_checkpoint(directory: Path, *, iteration: int) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "latest_checkpointed_iteration.txt").write_text(f"{iteration}\n")
    return str(directory)


def _inited_guard() -> InitOnce:
    guard = InitOnce("MegatronTrainRayActor")
    with guard.guarding():
        pass
    return guard


def _actor(actor_module, *, role: str, args: Namespace):
    actor = actor_module.MegatronTrainRayActor.__new__(actor_module.MegatronTrainRayActor)
    actor.role = role
    actor.args = args
    actor._init_once = _inited_guard()
    actor._asleep = False
    actor.with_ref = False
    actor.with_opd_teacher = False
    actor.model = None
    actor.optimizer = None
    actor.opt_param_scheduler = None
    actor.adapter_slots = None
    actor._last_rollout_id = None
    actor._post_init_random_state = _FakeRandomState()
    return actor


def _watch_load(actor_module, monkeypatch, *, args: Namespace, iteration: int) -> dict[str, Any]:
    from miles.backends.megatron_utils.checkpoint import _CheckpointLoadResult

    model_module = importlib.import_module("miles.backends.megatron_utils.model")
    seen: dict[str, Any] = {}

    def fake_load_checkpoint(*_args: Any, **_kwargs: Any) -> _CheckpointLoadResult:
        seen["args_during_load"] = vars(args.backend).copy()
        seen["checkpointing_context"] = _kwargs["checkpointing_context"]
        return _CheckpointLoadResult(
            iteration=iteration,
            restored_trained_iteration=not args.backend.finetune or iteration > 0,
        )

    monkeypatch.setattr(model_module, "load_checkpoint", fake_load_checkpoint)
    monkeypatch.setattr(model_module, "clear_memory", lambda *a, **k: None)
    monkeypatch.setattr(model_module, "check_peak_gpu_memory_after_load", lambda *a, **k: None)
    monkeypatch.setattr(model_module, "check_model_hashes", lambda *a, **k: None)
    monkeypatch.setattr(actor_module, "clear_memory", lambda *a, **k: None)
    return seen


@pytest.mark.parametrize(
    ("model_tag", "path", "expected_step"),
    [("ref", "/ref", None), ("teacher", "/teacher", 7), ("old_actor", "/actor", 39)],
)
def test_auxiliary_load_uses_its_own_checkpoint_step(
    actor_module, monkeypatch, tmp_path, model_tag, path, expected_step
):
    args = _args(tmp_path, ckpt_step=39, opd_teacher_ckpt_step=7)
    original_args = vars(args).copy()
    original_backend = vars(args.backend).copy()
    worker = _actor(actor_module, role="actor", args=args)
    worker.weights_backuper = Mock()
    observed_args = {}

    def load_checkpoint(*_args, **_kwargs):
        observed_args.update(vars(args.backend))
        return 0, False

    monkeypatch.setattr(actor_module, "load_checkpoint", load_checkpoint)

    worker.load_other_checkpoint(model_tag, path)

    assert observed_args["load"] == path
    assert observed_args["no_load_optim"] is True
    assert observed_args["no_load_rng"] is True
    assert observed_args["finetune"] is True
    assert observed_args["ckpt_step"] == expected_step
    assert vars(args) == original_args
    assert vars(args.backend) == original_backend
    worker.weights_backuper.backup.assert_called_once_with(model_tag)
    assert worker._active_model_tag == model_tag


def test_auxiliary_load_restores_arguments_after_failure(actor_module, monkeypatch, tmp_path):
    args = _args(tmp_path, ckpt_step=39)
    original_args = vars(args).copy()
    worker = _actor(actor_module, role="actor", args=args)
    worker.weights_backuper = Mock()
    monkeypatch.setattr(actor_module, "load_checkpoint", Mock(side_effect=RuntimeError("load failed")))

    with pytest.raises(RuntimeError, match="load failed"):
        worker.load_other_checkpoint("ref", "/ref")

    assert vars(args) == original_args
    worker.weights_backuper.backup.assert_not_called()


class _ToyNativeAdapter(NativeLoRAAdapter):
    def __init__(self, dim: int = 8, rank: int = 2) -> None:
        super().__init__("model.layers.0.self_attn.q_proj.", (), tp_rank=0)
        self.lora_A = torch.nn.Parameter(torch.randn(rank, dim))
        self.lora_B = torch.nn.Parameter(torch.zeros(dim, rank))

    def export_plan(self, gather):
        return []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.lora_A.T @ self.lora_B.T


class _ToyNativeLoRAModel(torch.nn.Module):
    def __init__(self, dim: int = 8, rank: int = 2) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim, bias=False)
        self.adapter = _ToyNativeAdapter(dim=dim, rank=rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + self.adapter(x)


class TestAuxiliaryBaseCheckpointZeroesLoRAAdapters:
    @pytest.mark.parametrize("resumed", [False, True], ids=["fresh-start", "resume-from-lora-adapter-path"])
    @pytest.mark.parametrize("aux_tag", ["ref", "teacher"])
    def test_native_lora_auxiliary_backup_excludes_resumed_adapter(
        self, actor_module, monkeypatch, tmp_path, resumed, aux_tag
    ):
        """A base checkpoint carries no adapter tensors, so ref/teacher backups must zero any live native adapter."""
        torch.manual_seed(0)
        chunks = [_ToyNativeLoRAModel(), _ToyNativeLoRAModel()]
        base_weights = [{"proj.weight": torch.randn(8, 8)} for _ in chunks]
        aux_weights = [{"proj.weight": torch.randn(8, 8)} for _ in chunks]
        trained_lora_b = [torch.randn(8, 2) for _ in chunks]

        def fake_load_model_state(*_args, **_kwargs):
            for chunk, base, lora_b in zip(chunks, base_weights, trained_lora_b, strict=True):
                chunk.load_state_dict(base, strict=False)
                if resumed:
                    chunk.adapter.lora_B.data.copy_(lora_b)
            return SimpleNamespace(start_rollout_id=0, schedule_first_rollout=None)

        def fake_load_checkpoint(*_args, **_kwargs):
            for chunk, aux in zip(chunks, aux_weights, strict=True):
                assert chunk.adapter.sharded_state_dict() == {}
                chunk.load_state_dict(aux, strict=False)

        monkeypatch.setattr(actor_module, "load_model_state", fake_load_model_state)
        monkeypatch.setattr(actor_module, "load_checkpoint", fake_load_checkpoint)
        monkeypatch.setattr(actor_module, "clear_memory", lambda *a, **k: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)

        args = _args(
            tmp_path,
            lora_rank=2,
            lora_adapter_path=str(tmp_path / "run/iter_6/adapter") if resumed else None,
            ref_load=str(tmp_path / "ref_base"),
            opd_teacher_load=str(tmp_path / "teacher_base"),
        )
        actor = _actor(actor_module, role="actor", args=args)
        actor.with_ref = aux_tag == "ref"
        actor.with_opd_teacher = aux_tag == "teacher"
        actor.model = chunks
        actor._named_actor_weights = lambda **_: [
            (f"vp_stages.{idx}.{name}", param)
            for idx, chunk in enumerate(chunks)
            for name, param in chunk.named_parameters()
        ]
        actor.weights_backuper = TensorBackuper.create(source_getter=actor._actor_weights_to_back_up)

        actor._load_state_core(
            checkpointing_context={},
            overrider_for_loading={},
            resume_from_ckpt=resumed,
            adapter_no_load_optim=False,
        )

        x = torch.randn(4, 8)
        with torch.no_grad():
            # After _load_state_core, the live model is switched back to "actor" with the resumed adapter intact.
            for chunk, base, lora_b in zip(chunks, base_weights, trained_lora_b, strict=True):
                expected_actor = x @ base["proj.weight"].T
                if resumed:
                    expected_actor = expected_actor + x @ chunk.adapter.lora_A.T @ lora_b.T
                assert torch.allclose(chunk(x), expected_actor)

            actor._switch_model(aux_tag)
            for chunk, aux in zip(chunks, aux_weights, strict=True):
                assert torch.equal(chunk(x), x @ aux["proj.weight"].T)

    def test_bridge_lora_ref_backup_excludes_resumed_adapter(self, actor_module, monkeypatch, tmp_path):
        """Bridge AdapterWrapper parameters are zeroed in the ref backup while keeping the actor adapter intact."""
        torch.manual_seed(0)

        class _FakeAdapterWrapper(torch.nn.Module):
            def __init__(self, to_wrap: torch.nn.Module, adapter: torch.nn.Module) -> None:
                super().__init__()
                self.to_wrap = to_wrap
                self.adapter = adapter

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.to_wrap(x) + self.adapter(x)

        bridge_mod = ModuleType("megatron.bridge")
        peft_mod = ModuleType("megatron.bridge.peft")
        wrapper_mod = ModuleType("megatron.bridge.peft.adapter_wrapper")
        wrapper_mod.AdapterWrapper = _FakeAdapterWrapper
        for name, mod in (
            ("megatron.bridge", bridge_mod),
            ("megatron.bridge.peft", peft_mod),
            ("megatron.bridge.peft.adapter_wrapper", wrapper_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

        base_layer = torch.nn.Linear(8, 8, bias=False)
        adapter_layer = torch.nn.Linear(8, 8, bias=False)
        model = _FakeAdapterWrapper(base_layer, adapter_layer)
        base_weight = torch.randn(8, 8)
        ref_weight = torch.randn(8, 8)
        trained_adapter_weight = torch.randn(8, 8)

        def fake_load_model_state(*_args, **_kwargs):
            base_layer.weight.data.copy_(base_weight)
            adapter_layer.weight.data.copy_(trained_adapter_weight)
            return SimpleNamespace(start_rollout_id=0, schedule_first_rollout=None)

        def fake_load_checkpoint(*_args, **_kwargs):
            # Base checkpoint load updates only the wrapped base module, leaving the adapter untouched.
            base_layer.weight.data.copy_(ref_weight)

        monkeypatch.setattr(actor_module, "load_model_state", fake_load_model_state)
        monkeypatch.setattr(actor_module, "load_checkpoint", fake_load_checkpoint)
        monkeypatch.setattr(actor_module, "clear_memory", lambda *a, **k: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)

        args = _args(
            tmp_path,
            lora_rank=2,
            lora_adapter_path=str(tmp_path / "run/iter_6/adapter"),
            ref_load=str(tmp_path / "ref_base"),
        )
        actor = _actor(actor_module, role="actor", args=args)
        actor.with_ref = True
        actor.model = [model]
        actor._named_actor_weights = lambda **_: list(model.named_parameters())
        actor.weights_backuper = TensorBackuper.create(source_getter=actor._actor_weights_to_back_up)

        actor._load_state_core(
            checkpointing_context={},
            overrider_for_loading={},
            resume_from_ckpt=True,
            adapter_no_load_optim=False,
        )

        x = torch.randn(4, 8)
        with torch.no_grad():
            assert torch.allclose(model(x), x @ base_weight.T + x @ trained_adapter_weight.T)

            actor._switch_model("ref")
            assert torch.equal(model(x), x @ ref_weight.T)


@pytest.mark.parametrize("recovering", [False, True])
def test_peer_recovery_does_not_inherit_startup_checkpoint_selection(actor_module, monkeypatch, tmp_path, recovering):
    args = _args(
        tmp_path,
        ckpt_step=7,
        pretrained_checkpoint="/pretrained",
        finetune=recovering,
        no_load_optim=recovering,
        no_load_rng=recovering,
        trainer_id="actor",
        dumper_enable=False,
        profile_target=[],
        indep_dp=True,
        vocab_size=32,
        rollout_data_postprocess_path=None,
    )
    request = MegatronCkptLoadConfig(
        resume_from_ckpt=True,
        adapter_no_load_optim=recovering,
        **{name: vars(args.backend)[name] for name in CHECKPOINT_LOAD_FIELDS},
    )
    args.backend = type(args.backend)(
        **{
            name: value
            for name, value in vars(args.backend).items()
            if name not in (*CHECKPOINT_LOAD_FIELDS, "requested_load")
        }
    )
    original_backend = vars(args.backend).copy()
    actor = _actor(actor_module, role="actor", args=args)
    actor._rank = 0
    original_args = vars(args).copy()
    manager = Mock()
    parallel_state = SimpleNamespace(indep_dp=object(), cp=SimpleNamespace(size=1))
    for name in (
        "monkey_patch_torch_dist",
        "init",
        "verify_megatron_parallel_state",
        "get_gloo_group",
        "Timer",
        "TrainProfiler",
    ):
        monkeypatch.setattr(actor_module, name, Mock())
    monkeypatch.setattr(actor_module.TrainRayActor, "_init_common", Mock())
    monkeypatch.setattr(actor_module, "all_replay_managers", [])
    monkeypatch.setattr(actor_module, "routing_replay_manager", Mock(enabled=False))
    monkeypatch.setattr(actor_module.dist, "barrier", Mock())
    monkeypatch.setattr(actor_module.fault_hook_controller, "configure", Mock())
    monkeypatch.setattr(actor_module, "is_first_replica_megatron_main_rank", lambda: False)
    monkeypatch.setattr(actor_module, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(actor_module, "recv_ckpt", Mock(return_value=manager))
    monkeypatch.setattr(actor_module, "build_model_and_optimizer", Mock(return_value=([], None, None)))
    monkeypatch.setattr(actor_module.RandomState, "capture", Mock())
    monkeypatch.setattr(actor, "load_hf_assets", Mock())
    monkeypatch.setattr(actor, "_init_training_state", Mock())
    seen = _watch_load(actor_module, monkeypatch, args=args, iteration=11 if recovering else 7)

    next_rollout = actor.init(
        args,
        "actor",
        ckpt_load_config=None if recovering else request,
        recv_ckpt_src_rank=0 if recovering else None,
        indep_dp_info=SimpleNamespace(cell_index=1),
        indep_dp_store_addr=None,
    )

    during = seen["args_during_load"]
    assert next_rollout == (12 if recovering else 8)
    assert seen["checkpointing_context"] == ({"local_checkpoint_manager": manager} if recovering else None)
    assert during["load"] == (None if recovering else request.load)
    assert during["ckpt_step"] == (None if recovering else 7)
    assert during["pretrained_checkpoint"] == (None if recovering else "/pretrained")
    assert (during["finetune"], during["no_load_optim"], during["no_load_rng"]) == (False, False, False)
    assert vars(args) == original_args
    assert vars(args.backend) == original_backend


class _Scheduler:
    def __init__(self, *, num_steps: int) -> None:
        self.num_steps = num_steps

    def step(self, *, increment: int) -> None:
        self.num_steps += increment


class TestLoadStateScheduler:
    @pytest.mark.parametrize("saved_checkpoint", [True, False])
    def test_a_reload_leaves_the_live_scheduler_at_the_start(
        self,
        actor_module: ModuleType,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        saved_checkpoint: bool,
    ) -> None:
        """A reload must leave no scheduler progress from the trainer's previous run."""
        if saved_checkpoint:
            _write_checkpoint(tmp_path / "pretrain", iteration=50)
            args = _args(tmp_path)
            iteration = 50
        else:
            args = _cold_started_args(tmp_path)
            iteration = 0
            _stub_reset(actor_module, monkeypatch)
        _watch_load(actor_module, monkeypatch, args=args, iteration=iteration)
        actor = _actor(actor_module, role="actor", args=args)
        scheduler = _Scheduler(num_steps=37)
        actor.opt_param_scheduler = scheduler

        _reload(actor)

        assert scheduler.num_steps == 0


class TestTheCheckpointAReloadRollsBackTo:
    def test_a_reload_reads_the_directory_the_run_was_told_to_load_from(self, actor_module, tmp_path, monkeypatch):
        """The data source reads its own state out of that same directory, so the two have to be the same one."""
        load = _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=50)

        assert _reload(_actor(actor_module, role="actor", args=args)) == 51
        assert seen["args_during_load"]["load"] == load

    def test_a_reload_reads_what_the_run_asked_for_rather_than_what_a_parse_fell_back_to(
        self, actor_module, tmp_path, monkeypatch
    ):
        """A cold-started parse rewrites `--load` to the reference weights, which a reload must not read."""
        load = _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path, load=str(tmp_path / "reference"), finetune=True)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=50)

        _reload(_actor(actor_module, role="actor", args=args))

        assert seen["args_during_load"]["load"] == load

    def test_a_reload_forgets_the_rollout_the_previous_script_was_last_on(self, actor_module, tmp_path, monkeypatch):
        """A freshly started trainer has not trained yet, and a reloaded one has to look the same to the next one."""
        _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path)
        _watch_load(actor_module, monkeypatch, args=args, iteration=50)
        actor = _actor(actor_module, role="actor", args=args)
        actor._last_rollout_id = 49

        _reload(actor)

        assert actor._last_rollout_id is None

    def test_a_reload_clears_the_flags_a_cold_started_parse_left_behind(self, actor_module, tmp_path, monkeypatch):
        """A parse that found no checkpoint set these, and a reload onto a real checkpoint has to load all of it."""
        _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path, finetune=True, no_load_optim=True, no_load_rng=True, ckpt_step=3)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=50)

        _reload(_actor(actor_module, role="actor", args=args))

        during = seen["args_during_load"]
        assert (during["finetune"], during["no_load_optim"], during["no_load_rng"], during["ckpt_step"]) == (
            False,
            False,
            False,
            None,
        )

    def test_a_cold_started_parse_does_not_make_a_real_resume_start_over(self, actor_module, tmp_path, monkeypatch):
        """The rollout to resume at is worked out under the overridden arguments, not the restored ones."""
        _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path, finetune=True, no_load_optim=True, no_load_rng=True)
        _watch_load(actor_module, monkeypatch, args=args, iteration=50)

        assert _reload(_actor(actor_module, role="actor", args=args)) == 51

    def test_a_reload_preserves_configuration_without_leaking_load_fields(self, actor_module, tmp_path, monkeypatch):
        """Reload preserves persistent configuration and removes every temporary load field."""
        _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path, finetune=True, no_load_optim=True, no_load_rng=True, ckpt_step=3)
        original = {
            name: value
            for name, value in vars(args.backend).items()
            if name not in (*CHECKPOINT_LOAD_FIELDS, "requested_load")
        }
        _watch_load(actor_module, monkeypatch, args=args, iteration=50)

        _reload(_actor(actor_module, role="actor", args=args))

        assert vars(args.backend) == original

    def test_a_critic_reload_reads_the_critic_directory(self, actor_module, tmp_path, monkeypatch):
        """A critic's own arguments carry its checkpoint dirs, so reading them reads the critic's."""
        critic_load = _write_checkpoint(tmp_path / "pretrain_critic", iteration=60)
        args = _args(tmp_path, requested_load=critic_load)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=60)

        assert _reload(_actor(actor_module, role="critic", args=args)) == 61
        assert seen["args_during_load"]["load"] == critic_load

    def test_a_reload_that_would_cold_start_is_refused(self, actor_module, tmp_path, monkeypatch):
        """The trainer is alive at the rollout the run reached, so a run that cold started is refused here."""
        args = _args(tmp_path, requested_load=str(tmp_path / "run"))
        _watch_load(actor_module, monkeypatch, args=args, iteration=0)

        with pytest.raises(AssertionError):
            _reload(_actor(actor_module, role="actor", args=args))


def _reference_weights(tmp_path: Path) -> str:
    directory = tmp_path / "reference"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}")
    return str(directory)


def _cold_started_args(tmp_path: Path, **overrides) -> Namespace:
    defaults = dict(
        load=_reference_weights(tmp_path),
        requested_load=str(tmp_path / "run"),
        finetune=True,
        no_load_optim=True,
        no_load_rng=True,
    )
    defaults.update(overrides)
    return _args(tmp_path, **defaults)


def _stub_reset(actor_module, monkeypatch) -> None:
    monkeypatch.setattr(actor_module, "reset_optimizer_state", lambda *a, **k: None)


class TestAReloadThatFindsNothingItSaved:
    @pytest.mark.parametrize(
        ("finetune", "no_load_optim", "no_load_rng"),
        [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
    )
    def test_an_explicit_starting_checkpoint_is_restored_without_a_tracker(
        self, actor_module, tmp_path, monkeypatch, finetune, no_load_optim, no_load_rng
    ):
        """Explicit step reloads retain progress and reset only the requested optimizer and RNG state."""
        args = _args(tmp_path, ckpt_step=7, finetune=finetune, no_load_optim=no_load_optim, no_load_rng=no_load_rng)
        (Path(args.backend.load) / "iter_0000007").mkdir(parents=True)
        original_args = vars(args.backend).copy()
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=0 if finetune else 7)
        actor = _actor(actor_module, role="actor", args=args)
        actor.optimizer = Mock()
        reset = Mock()
        monkeypatch.setattr(actor_module, "reset_optimizer_state", reset)

        assert _reload(actor) == (0 if finetune else 8)

        assert seen["args_during_load"] == {k: v for k, v in original_args.items() if k != "requested_load"}
        assert vars(args.backend) == {
            k: v for k, v in original_args.items() if k not in (*CHECKPOINT_LOAD_FIELDS, "requested_load")
        }
        assert actor._post_init_random_state.restores == int(finetune or no_load_rng)
        assert reset.call_count == int(finetune or no_load_optim)

    def test_it_puts_the_trainer_back_where_the_run_began(self, actor_module, tmp_path, monkeypatch, caplog):
        """A run that has not saved yet still has a state to go back to: the one it was started from."""
        args = _cold_started_args(tmp_path)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=0)
        actor = _actor(actor_module, role="actor", args=args)
        _stub_reset(actor_module, monkeypatch)

        with caplog.at_level(logging.INFO):
            assert _reload(actor) == 0

        assert seen["args_during_load"]["load"] == _reference_weights(tmp_path)
        assert "No checkpoint to resume" in caplog.text

    def test_it_loads_under_the_arguments_the_run_was_started_with(self, actor_module, tmp_path, monkeypatch):
        """Anything else would answer a different question than the one the trainer's own init answered."""
        args = _cold_started_args(tmp_path, ckpt_step=3, ref_ckpt_step=3)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=0)
        actor = _actor(actor_module, role="actor", args=args)
        _stub_reset(actor_module, monkeypatch)

        _reload(actor)

        during = seen["args_during_load"]
        assert (during["finetune"], during["no_load_optim"], during["no_load_rng"], during["ckpt_step"]) == (
            True,
            True,
            True,
            3,
        )

    def test_it_restores_the_random_stream_and_resets_the_optimizer(self, actor_module, tmp_path, monkeypatch):
        """A checkpoint load overwrites neither, so a live trainer would keep both from the rollouts it discards."""
        args = _cold_started_args(tmp_path)
        _watch_load(actor_module, monkeypatch, args=args, iteration=0)
        actor = _actor(actor_module, role="actor", args=args)
        actor.optimizer = "the live optimizer"
        reset: list[str] = []
        monkeypatch.setattr(
            actor_module,
            "reset_optimizer_state",
            lambda optimizer, *, stream_optimizer_state_to_disk, chunked_optimizer_state_offload: reset.append(
                optimizer
            ),
        )

        _reload(actor)

        assert actor._post_init_random_state.restores == 1 and reset == ["the live optimizer"]

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(finetune=False),
            dict(no_load_optim=False),
            dict(no_load_rng=False),
            dict(ckpt_step=7),
        ],
    )
    def test_a_run_that_did_not_cold_start_is_refused(self, actor_module, tmp_path, monkeypatch, overrides):
        """Only a cold-started run is supported here; resetting state a load would also restore is undesigned."""
        args = _cold_started_args(tmp_path, **overrides)
        _watch_load(actor_module, monkeypatch, args=args, iteration=0)
        _stub_reset(actor_module, monkeypatch)

        with pytest.raises(AssertionError):
            _reload(_actor(actor_module, role="actor", args=args))

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(fp16=True),
            dict(use_precision_aware_optimizer=True),
            dict(optimizer_cpu_offload=True),
            dict(offload_optimizer_states=True),
        ],
    )
    def test_a_trainer_whose_state_cannot_be_reset_is_refused(self, actor_module, tmp_path, overrides):
        """These keep state a reset would have to rebuild, and a half-reset trainer is worse than a refused one."""
        actor = _actor(actor_module, role="actor", args=_cold_started_args(tmp_path, **overrides))

        with pytest.raises(AssertionError):
            _reload(actor)

    def test_a_reload_that_did_save_is_not_pushed_back_to_the_beginning(self, actor_module, tmp_path, monkeypatch):
        """The reset path is for a run with nothing of its own, and running it over a real resume would undo it."""
        _write_checkpoint(tmp_path / "pretrain", iteration=50)
        args = _args(tmp_path, fp16=True)
        _watch_load(actor_module, monkeypatch, args=args, iteration=50)

        assert _reload(_actor(actor_module, role="actor", args=args)) == 51

    def test_a_bridge_run_without_a_checkpoint_is_refused(self, actor_module, tmp_path, monkeypatch):
        """Bridge initialization cannot recreate the cold-start state before the run's first save."""
        args = _cold_started_args(tmp_path, megatron_to_hf_mode="bridge")
        _watch_load(actor_module, monkeypatch, args=args, iteration=0)

        with pytest.raises(AssertionError, match="bridge mode unsupported"):
            _reload(_actor(actor_module, role="actor", args=args))

    def test_a_pending_first_save_keeps_the_already_resolved_reference_fallback(
        self, actor_module, tmp_path, monkeypatch
    ):
        """A first save completed during reload does not replace the already resolved fallback."""
        args = _cold_started_args(tmp_path, async_save=True)
        seen = _watch_load(actor_module, monkeypatch, args=args, iteration=0)
        actor = _actor(actor_module, role="actor", args=args)
        _stub_reset(actor_module, monkeypatch)
        monkeypatch.setattr(
            type(actor),
            "_finalize_pending_async_save",
            lambda self: _write_checkpoint(tmp_path / "run", iteration=50),
        )

        assert _reload(actor) == 0
        assert seen["args_during_load"]["load"] == str(tmp_path / "reference")
        assert has_megatron_checkpoint(str(tmp_path / "run"))


class TestWhatAReloadRefuses:
    @pytest.mark.parametrize(
        "overrides",
        [
            dict(debug_rollout_only=True),
            dict(lora_rank=8),
            dict(multi_lora=True),
            dict(colocate=True),
            dict(rematerialize_param_from_master_weight=True),
            dict(non_persistent_ckpt_type="local"),
            dict(offload_train=True),
            dict(use_pytorch_profiler=True),
            dict(record_memory_history=True),
            dict(keep_old_actor=True),
        ],
    )
    def test_a_trainer_it_cannot_restore_is_refused_before_anything_is_read(self, actor_module, tmp_path, overrides):
        """Each of these means a checkpoint load cannot put the trainer back where the run really is."""
        actor = _actor(actor_module, role="actor", args=_args(tmp_path, **overrides))

        with pytest.raises(AssertionError):
            _reload(actor)

    def test_a_run_holding_a_second_copy_of_the_actor_says_why_it_is_refused(self, actor_module, tmp_path):
        """`--keep-old-actor` is the one refusal whose reason is not obvious from reading the flag's name."""
        _write_checkpoint(tmp_path / "pretrain", iteration=50)
        actor = _actor(actor_module, role="actor", args=_args(tmp_path, keep_old_actor=True))

        with pytest.raises(AssertionError, match="second copy of the actor"):
            _reload(actor)

    def test_a_periodically_updated_reference_is_refused(self, actor_module, tmp_path):
        """Reloading only the actor would pair it with reference weights from a later rollout."""
        actor = _actor(actor_module, role="actor", args=_args(tmp_path, ref_update_interval=5))
        actor.with_ref = True

        with pytest.raises(AssertionError, match="no checkpoint holds it"):
            _reload(actor)
