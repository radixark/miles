from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.args_fixtures import sglang_router_args

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["eval"])

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest

import miles.ray.rollout.rollout_executor as rollout_executor_mod
from miles.rollout.base_types import RolloutFnEvalInput, RolloutFnEvalOutput
from miles.rollout.checkpoint_eval import CheckpointEvalFn, EvalSkip, retarget_args
from miles.utils.args.component_rollout import InferenceRuntimeImmutState, InferenceRuntimeMutState
from miles.utils.args.custom_view import ImmutableNamespace


def make_args(**overrides) -> Namespace:
    defaults = dict(
        sglang_router_ip="10.0.0.1",
        sglang_router_port=30000,
        **sglang_router_args(),
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=2,
        eval_num_gpus=1,
        eval_num_gpus_per_engine=1,
        eval_uses_snapshots=True,
        check_weight_update_replay_dir=None,
        eval_function_path=None,
        debug_train_only=False,
        offload_train=False,
        ci_test=False,
        namespaced_radix_cache=False,
        sglang_model_routers={"default": ("10.0.0.1", 30000), "eval": ("10.0.0.2", 31000)},
        starts_inference_engines=True,
        inference_runtime_mut_state=InferenceRuntimeMutState(),
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _as_rollout_function_config(args: Namespace) -> ImmutableNamespace:
    return ImmutableNamespace.model_validate(vars(args))


def test_retarget_args_swaps_router_and_sizing():
    args = _as_rollout_function_config(make_args())
    eval_args = retarget_args(args=args, router_ip="10.0.0.9", router_port=39000, engine_gpu_counts=[2])

    assert (eval_args.sglang_router_ip, eval_args.sglang_router_port) == ("10.0.0.9", 39000)
    assert (eval_args.inference_runtime_mut_state.engine_count, eval_args.inference_runtime_mut_state.gpu_count) == (
        1,
        2,
    )
    # The original namespace is untouched.
    assert (args.sglang_router_ip, args.sglang_router_port) == ("10.0.0.1", 30000)
    assert args.inference_runtime_mut_state == InferenceRuntimeMutState()


# ---------------- RolloutManager._eval_checkpoint (the single snapshot path) ----------------


class CheckpointFnStub(CheckpointEvalFn):
    def __init__(self, skip_reason=None):
        self.inputs = []
        self.skip_reason = skip_reason
        self.disposed = False

    async def evaluate_checkpoint(self, checkpoint_dir, input):
        self.inputs.append(input)
        if self.skip_reason is not None:
            raise EvalSkip(self.skip_reason)
        return RolloutFnEvalOutput(data={"ds": {"rewards": [1.0]}})

    async def dispose(self):
        self.disposed = True


class _FakeInferenceControllerProvider:
    def get_handle(self, name: str) -> "_FakeInferenceControllerProvider":
        return self

    async def get_inference_runtime_immut_state(self) -> InferenceRuntimeImmutState:
        return InferenceRuntimeImmutState(engine_count=2, gpu_count=4)


def make_manager(args, eval_fn=None, fleet=None):
    mgr = object.__new__(
        getattr(rollout_executor_mod.RolloutExecutor, "__ray_actor_class__", rollout_executor_mod.RolloutExecutor)
    )
    mgr.args = args
    mgr.last_get_rollout_id_of_model_id = {None: 7}
    mgr._eval_lock = asyncio.Lock()
    mgr._health_monitors = []
    mgr.use_legacy_rollout_v1 = False
    mgr._metric_checker = None
    mgr.eval_generate_rollout = eval_fn
    mgr._eval_fleet = fleet
    mgr._inference_controller_provider = _FakeInferenceControllerProvider()
    args.eval_uses_snapshots = eval_fn is not None and (fleet is not None or isinstance(eval_fn, CheckpointEvalFn))
    return mgr


@pytest.fixture
def controller_env(monkeypatch):
    logged = {}
    monkeypatch.setattr(rollout_executor_mod, "save_debug_rollout_data", lambda *a, **k: None)
    monkeypatch.setattr(
        rollout_executor_mod,
        "log_eval_rollout_data",
        lambda rollout_id, args, data, extra: logged.setdefault("eval", (rollout_id, data, extra)) or {},
    )
    monkeypatch.setattr(
        rollout_executor_mod,
        "log_eval_skip",
        lambda rollout_id, args, reason: logged.setdefault("skip", (rollout_id, reason)),
    )
    return SimpleNamespace(logged=logged)


async def test_eval_checkpoint_threads_input_and_logs(controller_env, tmp_path):
    snapshot = tmp_path / "step_5"
    snapshot.mkdir()
    (snapshot / ".complete").touch()

    fn = CheckpointFnStub()
    args = make_args(hf_checkpoint="/base", eval_hf_dir=str(tmp_path), eval_keep_snapshots=2)
    mgr = make_manager(args, eval_fn=fn)

    await mgr.eval(5, hf_dir=str(snapshot), export_time_seconds=1.5)

    assert len(fn.inputs) == 1
    assert fn.inputs[0].hf_dir == str(snapshot)
    assert fn.inputs[0].weight_version == "5"
    assert fn.inputs[0].generate_state is None
    rollout_id, _data, extra = controller_env.logged["eval"]
    assert rollout_id == 5
    assert extra["eval/lag_steps"] == 2
    assert extra["eval/export_time_seconds"] == 1.5


async def test_debug_train_only_runs_snapshot_eval(controller_env, tmp_path):
    """Train-only skips shared-engine eval, but a pinned snapshot still evaluates."""
    snapshot = tmp_path / "step_5"
    snapshot.mkdir()
    (snapshot / ".complete").touch()

    fn = CheckpointFnStub()
    args = make_args(debug_train_only=True, hf_checkpoint="/base", eval_hf_dir=str(tmp_path), eval_keep_snapshots=2)
    mgr = make_manager(args, eval_fn=fn)

    await mgr.eval(5, hf_dir=str(snapshot))

    assert len(fn.inputs) == 1
    assert fn.inputs[0].weight_version == "5"


@pytest.mark.parametrize("weight_version", [None, "3"])
async def test_eval_checkpoint_runs_the_eval_fn_on_the_fleet(controller_env, monkeypatch, tmp_path, weight_version):
    """The fleet only delivers weights — the configured eval fn still generates, and it
    is the same object the shared posture would call."""
    snapshot = tmp_path / "step_5"
    snapshot.mkdir()
    (snapshot / ".complete").touch()

    seen_inputs = []

    def eval_generate_rollout(input):
        seen_inputs.append(input)
        return RolloutFnEvalOutput(data={"ds": {"rewards": [1.0]}})

    class FakeFleet:
        def __init__(self):
            self.pins = []
            self.current_versions = []

        async def pin(self, checkpoint_dir, weight_version):
            self.pins.append((checkpoint_dir, weight_version))
            return "fleet-state"

        async def current(self, weight_version):
            self.current_versions.append(weight_version)
            return "fleet-state"

    fleet = FakeFleet()
    args = make_args(hf_checkpoint="/base", eval_hf_dir=str(tmp_path))
    mgr = make_manager(args, eval_fn=eval_generate_rollout, fleet=fleet)

    if weight_version is not None:
        monkeypatch.setattr(
            rollout_executor_mod,
            "is_complete_hf_export",
            lambda _path: pytest.fail("live evaluation must not inspect a checkpoint"),
        )
    hf_dir = str(snapshot) if weight_version is None else None
    await mgr.eval(5, hf_dir=hf_dir, weight_version=weight_version)

    assert fleet.pins == ([(str(snapshot), "5")] if weight_version is None else [])
    assert fleet.current_versions == ([] if weight_version is None else [weight_version])
    assert seen_inputs[0].generate_state == "fleet-state"
    assert seen_inputs[0].hf_dir == hf_dir
    assert seen_inputs[0].weight_version == ("5" if weight_version is None else weight_version)


async def test_unconfirmed_current_version_never_generates(controller_env):
    class UnconfirmedFleet:
        async def current(self, weight_version):
            assert weight_version == "3"
            raise EvalSkip("pin_violation")

    def eval_generate_rollout(_input):
        pytest.fail("unconfirmed weights must not generate")

    mgr = make_manager(make_args(), eval_fn=eval_generate_rollout, fleet=UnconfirmedFleet())
    await mgr.eval(5, weight_version="3")

    assert controller_env.logged["skip"] == (5, "pin_violation")
    assert "eval" not in controller_env.logged


async def test_eval_checkpoint_missing_marker_skips(controller_env, tmp_path):
    snapshot = tmp_path / "step_5"
    snapshot.mkdir()  # no .complete marker

    fn = CheckpointFnStub()
    args = make_args(hf_checkpoint="/base", eval_hf_dir=str(tmp_path), eval_keep_snapshots=2)
    mgr = make_manager(args, eval_fn=fn)

    await mgr.eval(5, hf_dir=str(snapshot))

    assert fn.inputs == []
    assert controller_env.logged["skip"] == (5, "ckpt_missing")


async def test_eval_checkpoint_skip_reason_propagates(controller_env, tmp_path):
    """EvalSkip from any checkpoint backend becomes an attributable skipped point."""
    snapshot = tmp_path / "step_5"
    snapshot.mkdir()
    (snapshot / ".complete").touch()

    fn = CheckpointFnStub(skip_reason="pin_violation")
    args = make_args(hf_checkpoint="/base", eval_hf_dir=str(tmp_path), eval_keep_snapshots=2)
    mgr = make_manager(args, eval_fn=fn)

    await mgr.eval(5, hf_dir=str(snapshot))

    assert controller_env.logged["skip"] == (5, "pin_violation")
    assert "eval" not in controller_env.logged


@pytest.mark.parametrize("reason", ["busy", "export_failed", "ckpt_missing", "unhealthy", "crashed"])
def test_report_eval_skip_fails_ci_after_logging(controller_env, reason):
    """Every attributable eval problem logs its reason and then fails a CI run."""
    mgr = make_manager(make_args(ci_test=True))

    with pytest.raises(RuntimeError, match=rf"CI eval 5 skipped: {reason}"):
        mgr.report_eval_skip(5, reason)

    assert controller_env.logged["skip"] == (5, reason)


async def test_eval_shared_path_shape_unchanged(controller_env, monkeypatch):
    """No snapshot posture must keep today's shared-engine call shape: no snapshot
    fields threaded, no lag/duration metrics added."""
    seen_inputs = []

    def eval_generate_rollout(input):
        seen_inputs.append(input)
        return RolloutFnEvalOutput(data={})

    args = make_args(hf_checkpoint="/base", eval_num_gpus=0)
    mgr = make_manager(args, eval_fn=eval_generate_rollout)

    await mgr.eval(5)

    assert len(seen_inputs) == 1
    assert seen_inputs[0].generate_state is None
    assert seen_inputs[0].weight_version is None
    assert seen_inputs[0].hf_dir is None
    _rollout_id, _data, extra = controller_env.logged["eval"]
    assert extra is None


class TestSnapshotEvalGuards:
    @pytest.mark.parametrize("debug_train_only", [False, True])
    async def test_explicit_version_requires_a_dedicated_pool(self, controller_env, debug_train_only):
        mgr = make_manager(make_args(eval_num_gpus=0, debug_train_only=debug_train_only))

        with pytest.raises(ValueError, match="requires a dedicated synchronized fleet"):
            await mgr.eval(5, weight_version="3")

        assert controller_env.logged == {}

    async def test_snapshot_eval_without_an_hf_dir_is_rejected(self, controller_env):
        """Snapshot eval has no checkpoint to evaluate without a dir, so it must fail loudly."""
        fn = CheckpointFnStub()
        args = make_args(hf_checkpoint="/base", eval_keep_snapshots=2)
        mgr = make_manager(args, eval_fn=fn)

        with pytest.raises(AssertionError, match="checkpoint eval requires an HF snapshot dir"):
            await mgr.eval(5)

        assert fn.inputs == []

    async def test_marker_bypass_evaluates_a_dir_without_a_complete_marker(self, controller_env, tmp_path):
        """A caller-supplied checkpoint was never exported here, so there is no marker to wait for."""
        snapshot = tmp_path / "step_5"
        snapshot.mkdir()

        fn = CheckpointFnStub()
        args = make_args(hf_checkpoint="/base", eval_hf_dir=str(tmp_path), eval_keep_snapshots=2)
        mgr = make_manager(args, eval_fn=fn)

        await mgr.eval(5, hf_dir=str(snapshot), require_marker=False)

        assert len(fn.inputs) == 1
        assert fn.inputs[0].hf_dir == str(snapshot)
        assert "skip" not in controller_env.logged


class BlockingFleet:
    def __init__(self):
        self.pins = []
        self.release = asyncio.Event()

    async def pin(self, checkpoint_dir, weight_version):
        self.pins.append(weight_version)
        await self.release.wait()
        return "fleet-state"


class TestEvalFleetSerialization:
    async def test_set_eval_fleet_serializes_concurrent_checkpoint_pins(self, controller_env, monkeypatch, tmp_path):
        """One fleet holds one pinned checkpoint, so a second eval point cannot pin until the first finishes."""
        for rollout_id in (5, 6):
            snapshot = tmp_path / f"step_{rollout_id}"
            snapshot.mkdir()
            (snapshot / ".complete").touch()

        def eval_generate_rollout(input):
            return RolloutFnEvalOutput(data={"ds": {"rewards": [1.0]}})

        args = make_args(hf_checkpoint="/base", eval_hf_dir=str(tmp_path))
        mgr = make_manager(args, eval_fn=eval_generate_rollout)
        args.eval_uses_snapshots = True
        fleet = BlockingFleet()
        mgr._eval_fleet = fleet

        first = asyncio.create_task(mgr.eval(5, hf_dir=str(tmp_path / "step_5")))
        second = asyncio.create_task(mgr.eval(6, hf_dir=str(tmp_path / "step_6")))
        for _ in range(5):
            await asyncio.sleep(0)

        assert fleet.pins == ["5"]

        fleet.release.set()
        await asyncio.gather(first, second)

        assert fleet.pins == ["5", "6"]


# ---------------- driver (train_async.EvalDispatcher) ----------------


class FakeManagerActor:
    def __init__(self):
        self.eval_calls = []
        self.marker_flags = []
        self.skip_calls = []
        self._futures = []

        outer = self

        class _Eval:
            def __call__(self, rollout_id, hf_dir=None, export_time_seconds=None, require_marker=True):
                outer.eval_calls.append((rollout_id, hf_dir, export_time_seconds))
                outer.marker_flags.append(require_marker)
                fut = asyncio.get_event_loop().create_future()
                outer._futures.append(fut)
                return fut

        class _Skip:
            def __call__(self, rollout_id, reason):
                outer.skip_calls.append((rollout_id, reason))
                fut = asyncio.get_event_loop().create_future()
                fut.set_result(None)
                return fut

        self.eval = _Eval()
        self.report_eval_skip = _Skip()

    def finish(self, index=0):
        self._futures[index].set_result(None)


class FakeActorModel:
    def __init__(self, fail=False):
        self.exports = []
        self.fail = fail

    async def export_hf(self, rollout_id, path):
        if self.fail:
            raise RuntimeError("export boom")
        self.exports.append((rollout_id, path))


@pytest.fixture
def dispatcher_env():
    """The dispatcher tracks its exports as asyncio tasks, so there is nothing left to stand in for."""
    import miles.ray.rollout.eval_dispatch as eval_dispatch

    return eval_dispatch


def make_dispatcher(eval_dispatch, manager, actor_model, **arg_overrides):
    from miles.backends.megatron_utils.megatron_config import resolve_megatron_config

    dispatcher_defaults = dict(
        raw_megatron=resolve_megatron_config(Namespace(megatron_config=None, use_critic=False), base_args={}),
        eval_uses_snapshots=True,
        check_weight_update_replay_dir=None,
        eval_hf_dir="/dev/shm/eval_hf",
        eval_max_in_flight=2,
        eval_overflow_policy="backpressure",
        eval_keep_snapshots=2,
        save_hf=None,
    )
    dispatcher_defaults.update(arg_overrides)
    args = make_args(**dispatcher_defaults)
    return eval_dispatch.EvalDispatcher(args, actor_model, manager), args


async def test_dispatcher_never_retires_periodic_exports_after_a_late_path_collision(dispatcher_env, tmp_path):
    manager = FakeManagerActor()
    actor = FakeActorModel()
    dispatcher, _ = make_dispatcher(
        dispatcher_env,
        manager,
        actor,
        save_hf=str(tmp_path / "saved/step_{rollout_id}"),
        eval_hf_dir=str(tmp_path / "staging"),
        eval_keep_snapshots=0,
    )
    (tmp_path / "staging").symlink_to(tmp_path / "saved", target_is_directory=True)
    saved = tmp_path / "saved/step_4"
    saved.mkdir(parents=True)
    (saved / ".complete").touch()

    await dispatcher.dispatch(4)

    assert actor.exports == []
    assert manager.skip_calls == [(4, "export_failed")]
    assert (saved / ".complete").is_file()


async def test_dispatcher_exports_and_fires(dispatcher_env):
    manager = FakeManagerActor()
    actor_model = FakeActorModel()
    dispatcher, _ = make_dispatcher(dispatcher_env, manager, actor_model)

    await dispatcher.dispatch(4)

    assert actor_model.exports == [(4, "/dev/shm/eval_hf/step_4")]
    assert len(manager.eval_calls) == 1
    rollout_id, hf_dir, export_time = manager.eval_calls[0]
    assert (rollout_id, hf_dir) == (4, "/dev/shm/eval_hf/step_4")
    assert export_time is not None
    assert len(dispatcher.pending) == 1


async def test_dispatcher_export_failure_skips(dispatcher_env):
    manager = FakeManagerActor()
    dispatcher, _ = make_dispatcher(dispatcher_env, manager, FakeActorModel(fail=True))

    await dispatcher.dispatch(4)

    assert manager.eval_calls == []
    assert manager.skip_calls == [(4, "export_failed")]


async def test_dispatcher_skip_policy_drops_before_export(dispatcher_env):
    manager = FakeManagerActor()
    actor_model = FakeActorModel()
    dispatcher, _ = make_dispatcher(
        dispatcher_env, manager, actor_model, eval_max_in_flight=1, eval_overflow_policy="skip"
    )

    await dispatcher.dispatch(1)
    await dispatcher.dispatch(2)  # at cap: dropped, no export

    assert manager.skip_calls == [(2, "busy")]
    assert actor_model.exports == [(1, "/dev/shm/eval_hf/step_1")]


async def test_dispatcher_force_overrides_skip_policy(dispatcher_env):
    """The final eval point must never be dropped: training is already over."""
    manager = FakeManagerActor()
    actor_model = FakeActorModel()
    dispatcher, _ = make_dispatcher(
        dispatcher_env, manager, actor_model, eval_max_in_flight=1, eval_overflow_policy="skip"
    )

    await dispatcher.dispatch(1)

    async def finish_soon():
        await asyncio.sleep(0.01)
        manager.finish(0)

    finisher = asyncio.create_task(finish_soon())
    await dispatcher.dispatch(2, force=True)  # at cap: waits instead of dropping
    await finisher

    assert manager.skip_calls == []
    assert [c[0] for c in manager.eval_calls] == [1, 2]


async def test_dispatcher_backpressure_awaits_oldest(dispatcher_env):
    manager = FakeManagerActor()
    dispatcher, _ = make_dispatcher(dispatcher_env, manager, FakeActorModel(), eval_max_in_flight=1)

    await dispatcher.dispatch(1)

    async def finish_soon():
        await asyncio.sleep(0.01)
        manager.finish(0)

    finisher = asyncio.create_task(finish_soon())
    await dispatcher.dispatch(2)  # must wait for eval 1 to finish
    await finisher

    assert [c[0] for c in manager.eval_calls] == [1, 2]
    assert len(dispatcher.pending) == 1  # only eval 2 pending


async def test_dispatcher_reuse_mode_uses_save_hf(dispatcher_env):
    manager = FakeManagerActor()
    actor_model = FakeActorModel()
    dispatcher, _ = make_dispatcher(
        dispatcher_env, manager, actor_model, eval_hf_dir=None, save_hf="/ckpt/hf/{rollout_id}"
    )

    dispatcher.record_periodic_export(10, True)
    await dispatcher.dispatch(10)

    assert actor_model.exports == []  # no extra export in reuse mode
    assert manager.eval_calls[0][:2] == (10, "/ckpt/hf/10")
    assert manager.marker_flags == [True]  # reused checkpoints still need their marker


async def test_reuse_reads_the_named_actor_snapshot_even_if_the_root_has_a_stale_marker(dispatcher_env, tmp_path):
    from tests.fast.fixtures.megatron_config_fixtures import write_megatron_config_trainers

    from miles.backends.megatron_utils.megatron_config import resolve_megatron_config

    path = write_megatron_config_trainers(tmp_path, [{"model_id": "policy", "trainer_id": "named"}])
    config = resolve_megatron_config(Namespace(megatron_config=path, use_critic=False), base_args={})
    manager = FakeManagerActor()
    dispatcher, _ = make_dispatcher(
        dispatcher_env,
        manager,
        FakeActorModel(),
        eval_hf_dir=None,
        save_hf=str(tmp_path / "step_{rollout_id}"),
        raw_megatron=config,
    )
    root = tmp_path / "step_3"
    target = root / "trainers/named"
    target.mkdir(parents=True)
    (root / ".complete").touch()
    (target / ".complete").touch()
    dispatcher.record_periodic_export(3, True)
    await dispatcher.dispatch(3)
    manager.finish()
    await dispatcher.drain()
    assert manager.eval_calls[0][:2] == (3, str(target))
    assert manager.marker_flags == [True]


async def test_reuse_skips_failed_or_missing_exports_even_with_an_old_marker(dispatcher_env, tmp_path):
    manager = FakeManagerActor()
    dispatcher, _ = make_dispatcher(
        dispatcher_env, manager, FakeActorModel(), eval_hf_dir=None, save_hf=str(tmp_path / "step_{rollout_id}")
    )
    old = tmp_path / "step_4"
    old.mkdir()
    (old / ".complete").touch()

    dispatcher.record_periodic_export(4, True)
    dispatcher.record_periodic_export(4, False)
    await dispatcher.dispatch(4, force=True)
    dispatcher.record_periodic_export(5, True)
    await dispatcher.dispatch(6)

    assert manager.eval_calls == []
    assert manager.skip_calls == [(4, "export_failed"), (6, "export_failed")]
    assert (old / ".complete").exists()


async def test_failed_resume_export_never_falls_back_to_old_marker(dispatcher_env, tmp_path):
    old = tmp_path / "3"
    old.mkdir()
    (old / ".complete").touch()
    manager = FakeManagerActor()
    dispatcher, _ = make_dispatcher(
        dispatcher_env, manager, FakeActorModel(fail=True), eval_hf_dir=None, save_hf=str(tmp_path / "{rollout_id}")
    )

    await dispatcher.dispatch(3, resume=True)

    assert manager.eval_calls == []
    assert manager.skip_calls == [(3, "export_failed")]
    assert (old / ".complete").exists()


async def test_dispatcher_caller_supplied_dir_skips_marker(dispatcher_env):
    """A caller-supplied hf_dir is an existing checkpoint (the pre-training baseline),
    not one of the dispatcher's exports: it never wrote a marker to check."""
    manager = FakeManagerActor()
    dispatcher, _ = make_dispatcher(dispatcher_env, manager, FakeActorModel())

    await dispatcher.dispatch(0, hf_dir="/base/hf_checkpoint")

    assert manager.eval_calls[0][:2] == (0, "/base/hf_checkpoint")
    assert manager.marker_flags == [False]


class TestSnapshotOwnership:
    """The dispatcher retires snapshots it successfully exported."""

    def _make(self, dispatcher_env, tmp_path, **overrides):
        manager = FakeManagerActor()
        dispatcher, _ = make_dispatcher(
            dispatcher_env, manager, FakeActorModel(), eval_hf_dir=str(tmp_path), **overrides
        )
        return dispatcher, manager

    async def _dispatch_and_finish(self, dispatcher, manager, rollout_id, tmp_path, *, crash=False):
        snapshot = tmp_path / f"step_{rollout_id}"
        snapshot.mkdir()
        (snapshot / ".complete").touch()
        await dispatcher.dispatch(rollout_id)
        index = len(manager._futures) - 1
        if crash:
            manager._futures[index].set_exception(RuntimeError("eval boom"))
        else:
            manager.finish(index)
        await dispatcher.drain()
        return snapshot

    async def test_retargeting_staging_does_not_redirect_eval_or_cleanup(self, dispatcher_env, tmp_path):
        original = tmp_path / "original"
        saved = tmp_path / "saved"
        staging = tmp_path / "staging"
        staging.symlink_to(original)
        for root in (original, saved):
            (root / "step_4").mkdir(parents=True)
            (root / "step_4/.complete").touch()
        dispatcher, manager = self._make(dispatcher_env, staging, eval_keep_snapshots=0)

        await dispatcher.dispatch(4)
        staging.unlink()
        staging.symlink_to(saved)
        manager.finish()
        await dispatcher.drain()

        assert (saved / "step_4/.complete").is_file()
        assert manager.eval_calls[0][1] == str(original / "step_4")
        assert not (original / "step_4").exists()

    async def test_retention_leaves_a_replacement_at_the_same_path(self, dispatcher_env, tmp_path):
        dispatcher, manager = self._make(dispatcher_env, tmp_path, eval_keep_snapshots=1)
        first = await self._dispatch_and_finish(dispatcher, manager, 1, tmp_path)
        first.rename(tmp_path / "previous")
        first.mkdir()
        (first / ".complete").touch()

        await self._dispatch_and_finish(dispatcher, manager, 2, tmp_path)

        assert (first / ".complete").is_file()

    async def test_keeps_only_the_ring(self, dispatcher_env, tmp_path):
        dispatcher, manager = self._make(dispatcher_env, tmp_path, eval_keep_snapshots=2)

        dirs = [await self._dispatch_and_finish(dispatcher, manager, i, tmp_path) for i in (1, 2, 3)]

        assert not dirs[0].exists()
        assert dirs[1].exists() and dirs[2].exists()

    async def test_crashed_eval_still_retires_its_snapshot(self, dispatcher_env, tmp_path):
        """The leak this ownership move exists to prevent: a failed point used to
        keep its snapshot forever, filling the recommended tmpfs staging dir."""
        dispatcher, manager = self._make(dispatcher_env, tmp_path, eval_keep_snapshots=1)

        first = await self._dispatch_and_finish(dispatcher, manager, 1, tmp_path, crash=True)
        await self._dispatch_and_finish(dispatcher, manager, 2, tmp_path)

        assert manager.skip_calls == [(1, "crashed")]
        assert not first.exists()

    async def test_dispatcher_leaves_failed_export_cleanup_to_writer(self, dispatcher_env, tmp_path):
        manager = FakeManagerActor()
        dispatcher, _ = make_dispatcher(dispatcher_env, manager, FakeActorModel(fail=True), eval_hf_dir=str(tmp_path))
        checkpoint = tmp_path / "step_4"
        checkpoint.mkdir()
        (checkpoint / "weights").write_bytes(b"previous checkpoint")

        await dispatcher.dispatch(4)

        assert manager.skip_calls == [(4, "export_failed")]
        assert (checkpoint / "weights").read_bytes() == b"previous checkpoint"

    async def test_never_deletes_what_it_did_not_export(self, dispatcher_env, tmp_path):
        """--save-hf checkpoints and --hf-checkpoint are not the dispatcher's to delete."""
        save_hf = tmp_path / "save_hf"
        save_hf.mkdir()
        manager = FakeManagerActor()
        dispatcher, _ = make_dispatcher(
            dispatcher_env, manager, FakeActorModel(), eval_hf_dir=None, save_hf=str(save_hf), eval_keep_snapshots=0
        )

        dispatcher.record_periodic_export(1, True)
        await dispatcher.dispatch(1)
        manager.finish()
        await dispatcher.drain()

        assert save_hf.exists()
        assert dispatcher._exported == []


async def test_dispatcher_shared_engine_blocks_like_today(dispatcher_env):
    """No snapshot posture in args -> the plain blocking call, no dispatch machinery."""
    manager = FakeManagerActor()

    class _LegacyEval:
        def __init__(self):
            self.calls = []

        def __call__(self, rollout_id):
            self.calls.append(rollout_id)
            fut = asyncio.get_event_loop().create_future()
            fut.set_result(None)
            return fut

    manager.eval = _LegacyEval()
    dispatcher, _ = make_dispatcher(dispatcher_env, manager, FakeActorModel(), eval_uses_snapshots=False)

    await dispatcher.dispatch(3)
    assert manager.eval.calls == [3]
    assert len(dispatcher.pending) == 0


# ------- example fn (examples/infra_features/fully_async/external_eval_fn.py) -------


@pytest.fixture
def external_fn_env(monkeypatch):
    import importlib

    mod = importlib.import_module("examples.infra_features.fully_async.external_eval_fn")
    calls = []

    server = SimpleNamespace(loaded_version=None)

    async def fake_post(url, payload):
        calls.append(("post", url, payload))
        server.loaded_version = payload["weight_version"] if server.loaded_version != "stuck" else "stuck"

    async def fake_get(url):
        calls.append(("get", url))
        return {"weight_version": server.loaded_version}

    async def fake_run_eval(state, cache, *, kv_cache_namespace: str | None = None):
        calls.append(("eval", state, kv_cache_namespace))
        return {"ds": {"rewards": [1.0]}}

    async def fake_wait_ok(url, **kwargs):
        calls.append(("health", url))

    monkeypatch.setattr(mod, "post", fake_post)
    monkeypatch.setattr(mod, "get", fake_get)
    monkeypatch.setattr(mod, "run_eval_datasets", fake_run_eval)
    monkeypatch.setattr(mod, "GenerateState", lambda args: SimpleNamespace(args=args))
    monkeypatch.setattr(mod, "wait_http_ok", fake_wait_ok)
    for var in ("URL", "GPUS", "PORT", "SERVER_ARGS"):
        monkeypatch.delenv(f"MILES_EXTERNAL_EVAL_{var}", raising=False)
    return SimpleNamespace(mod=mod, calls=calls, server=server, monkeypatch=monkeypatch)


def make_external_fn(external_fn_env, **env):
    from miles.rollout.base_types import RolloutFnConstructorInput

    for var, value in env.items():
        external_fn_env.monkeypatch.setenv(f"MILES_EXTERNAL_EVAL_{var}", value)
    args = _as_rollout_function_config(make_args(hf_checkpoint="/base"))
    return external_fn_env.mod.ExternalSglangEvalFn(RolloutFnConstructorInput(args=args, data_source=None))


async def test_external_eval_fn_waits_pins_then_evals(external_fn_env):
    fn = make_external_fn(external_fn_env, URL="http://eval-host:31000")

    output = await fn(RolloutFnEvalInput(rollout_id=5, weight_version="5", hf_dir="/snap/step_5"))

    assert external_fn_env.calls[0] == ("health", "http://eval-host:31000/health_generate")
    assert external_fn_env.calls[1] == (
        "post",
        "http://eval-host:31000/update_weights_from_disk",
        {"model_path": "/snap/step_5", "weight_version": "5"},
    )
    assert external_fn_env.calls[2] == ("get", "http://eval-host:31000/model_info")
    assert external_fn_env.calls[3][0] == "eval"
    assert external_fn_env.calls[3][2] is None
    # The eval state targets the external server, built from the real training args.
    state = external_fn_env.calls[3][1]
    assert (state.args.sglang_router_ip, state.args.sglang_router_port) == ("eval-host", 31000)
    assert output.data == {"ds": {"rewards": [1.0]}}


async def test_external_eval_fn_pin_failure_retries_then_raises(external_fn_env):
    fn = make_external_fn(external_fn_env, URL="http://eval-host:31000")
    external_fn_env.server.loaded_version = "stuck"  # server never reports the pinned version

    with pytest.raises(RuntimeError, match="pin failed"):
        await fn(RolloutFnEvalInput(rollout_id=5, weight_version="5", hf_dir="/snap/step_5"))

    assert len([c for c in external_fn_env.calls if c[0] == "post"]) == 2  # one retry
    assert not [c for c in external_fn_env.calls if c[0] == "eval"]


async def test_external_eval_fn_launches_own_server(external_fn_env, monkeypatch):
    """Launch mode is the black-box promise: init prepares everything, pinned to
    the GPUs the user names, extra sglang flags passed through; dispose tears down."""
    procs = []

    def fake_popen(cmd, env=None):
        procs.append(SimpleNamespace(cmd=cmd, env=env, terminated=False))
        procs[-1].terminate = lambda p=procs[-1]: setattr(p, "terminated", True)
        return procs[-1]

    monkeypatch.setattr(external_fn_env.mod.subprocess, "Popen", fake_popen)

    fn = make_external_fn(external_fn_env, GPUS="6,7", SERVER_ARGS="--attention-backend fa3")

    (proc,) = procs
    assert proc.env["CUDA_VISIBLE_DEVICES"] == "6,7"
    assert proc.cmd[proc.cmd.index("--tp") + 1] == "2"
    assert proc.cmd[proc.cmd.index("--model-path") + 1] == "/base"
    assert proc.cmd[-2:] == ["--attention-backend", "fa3"]
    assert fn._url == "http://127.0.0.1:31000"
    await fn.dispose()
    assert proc.terminated
