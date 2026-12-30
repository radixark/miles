from __future__ import annotations

import asyncio
import logging
import os
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from tests.fast.fixtures.args_fixtures import (
    parse_megatron_test_config,
    parser_defaults,
    resolve_parse_boundary_configs,
)
from tests.fast.fixtures.capability_fixtures import FakeBackendCapability
from tests.fast.fixtures.megatron_config_fixtures import write_megatron_config, write_megatron_config_trainers

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig
from miles.backends.sglang_utils.sglang_scaling_config import ServerGroupScalingConfig, SglangScalingConfig
from miles.ray import placement_group as placement_group_module
from miles.ray.placement_group import (
    attach_trainers_to_rollout,
    create_rollout_components,
    create_trainer_handles,
    create_training_model,
    init_training_models,
    take_over_trainers,
)
from miles.ray.placement_group_layout import get_placement_group_layout, resolve_non_gpu_bundle_size
from miles.ray.rollout.eval_fleet import EvalFleetInfo
from miles.ray.rollout.inference_controller import InferenceController, UpdatableEngines
from miles.ray.rollout.server_cell import ServerCellMetadata
from miles.ray.train.group import TrainerController
from miles.ray.train.init_request import TrainerControllerInitRequest
from miles.ray.train_actor import StagedWeights, WeightUpdateOutput
from miles.rollout.session.types import SessionServerInstance
from miles.utils.args.runtime import AllConfig
from miles.utils.audit_utils.checksum_utils import ChecksumCollectionFailure
from miles.utils.audit_utils.event_analyzer.analyzer import run_analysis
from miles.utils.audit_utils.event_analyzer.rules.inference_engine_weight_checksum_coverage import (
    settled_published_updates,
)
from miles.utils.audit_utils.event_logger.logger import EventLogger, read_events, set_event_logger
from miles.utils.audit_utils.event_logger.models import WeightUpdateResultEvent
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity, TrainerControllerProcessIdentity
from miles.utils.context_lock import ContextLock
from miles.utils.init_once import InitState
from miles.utils.retry_utils import NonRetryableError
from miles.utils.test_utils.fault_injector.models import FaultHookName
from miles.utils.workers.types import DeployComponent, DeploymentIdentity
from miles.utils.workers.worker_spec import HostAndPort


def _make_args(**overrides) -> Namespace:
    defaults = dict(
        rollout_num_gpus=8,
        pin_rollout_manager_to_head=False,
        num_rollout=None,
        num_epoch=2,
        sglang_router_ip=None,
        sglang_router_port=None,
        cluster_backend="ray",
        eval_num_gpus=0,
        debug_train_only=False,
        use_session_server=False,
    )
    defaults.update(overrides)
    defaults.setdefault("starts_inference_engines", not defaults["debug_train_only"] or defaults["eval_num_gpus"] > 0)
    return resolve_parse_boundary_configs(Namespace(**{**parser_defaults(), **defaults}))


@pytest.fixture
def fake_components():
    events: list[str] = []

    controller_handle = MagicMock(name="inference_controller")
    controller_handle.abort_update_weights = AsyncMock()
    controller_handle.check_weights = AsyncMock()
    controller_handle.offload = AsyncMock()
    controller_handle.is_initialized = AsyncMock(return_value=False)
    controller_handle.init = AsyncMock(side_effect=lambda: events.append("controller_init"))
    controller_handle.get_eval_fleet_info = AsyncMock(return_value=None)

    async def resolve_router_addrs(args, *, router_providers) -> dict:
        args.sglang_router_ip = "10.0.0.1"
        args.sglang_router_port = 4321
        return {}

    async def fake_wait_session_server_ready(args, *, provider):
        # the real one returns before touching anything when the run asked for no session server
        if provider is None:
            return
        args.session_server_instances = [SessionServerInstance(addr="10.0.0.2:5000", instance_id="session-0")]
        events.append("session_servers_ready")

    async def fake_executor_get_init_state() -> str:
        events.append("executor_init_state_checked")
        return InitState.NOT_INITED.value

    executor_handle = MagicMock(name="rollout_executor")
    executor_handle.wait_ready = AsyncMock(return_value=None)
    executor_handle.get_init_state = AsyncMock(side_effect=fake_executor_get_init_state)
    executor_handle.check_agent_setup = AsyncMock(side_effect=lambda: events.append("agent_setup_checked"))
    executor_handle.init = AsyncMock(side_effect=lambda: events.append("executor_init"))
    executor_handle.get_num_rollout_per_epoch = AsyncMock(return_value=5)
    executor_handle.set_eval_fleet_info = AsyncMock(return_value=None)

    capability = FakeBackendCapability(static_provider=object())

    trainer_handle = SimpleNamespace(wait_idle=AsyncMock())

    with patch(
        "miles.ray.placement_group.create_inference_controller_handle", lambda *, capability: controller_handle
    ), patch("miles.ray.placement_group.resolve_router_addrs", resolve_router_addrs), patch(
        "miles.ray.placement_group.wait_session_server_ready", fake_wait_session_server_ready
    ), patch(
        "miles.ray.placement_group.create_rollout_executor_handle", lambda *, capability: executor_handle
    ):
        yield Namespace(
            trainer_handles={"actor": trainer_handle},
            controller_handle=controller_handle,
            executor_handle=executor_handle,
            capability=capability,
            events=events,
        )


class TestFrozenInferenceChecksums:
    async def test_no_updatable_engines_skips_the_checksum_event(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Frozen inference fleets have no weight update checksums to flatten or record."""
        monkeypatch.setattr(placement_group_module, "is_event_logger_initialized", lambda: True)
        event_logger = MagicMock()
        monkeypatch.setattr(placement_group_module, "get_event_logger", lambda: event_logger)
        placement_group_module._log_inference_engine_weight_checksums(
            _make_args(log_inference_engine_weight_checksums=True),
            checksum_results=[],
            rollout_id=None,
            trainer_model_id=None,
            output=WeightUpdateOutput(weight_version=1, failed_cell_ids=()),
            snapshot_cell_id_to_hashes={},
        )

        event_logger.log.assert_not_called()


class TestCreateRolloutComponents:
    async def test_train_only_with_eval_resolves_session_addresses(self, fake_components) -> None:
        """Snapshot evaluation still needs session routing when training uses injected rollouts."""
        args = _make_args(num_rollout=1, debug_train_only=True, eval_num_gpus=1, use_session_server=True)

        await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        assert args.session_server_instances == [SessionServerInstance(addr="10.0.0.2:5000", instance_id="session-0")]

    async def test_the_executor_is_inited_after_the_session_servers_are_known(self, fake_components):
        """The executor reads the session contract off args, so it must be written before init() runs."""
        args = _make_args(num_rollout=1, use_session_server=True)

        await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        assert fake_components.events == [
            "session_servers_ready",
            "executor_init_state_checked",
            "agent_setup_checked",
            "controller_init",
            "executor_init",
        ]
        assert args.session_server_instances == [SessionServerInstance(addr="10.0.0.2:5000", instance_id="session-0")]

    async def test_the_executor_is_waited_out_before_anything_is_initialized(self, fake_components):
        """A hot restart finds the previous script's executor up, and initializing anything against it is the bug."""
        args = _make_args(num_rollout=1)

        await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        assert fake_components.events == [
            "executor_init_state_checked",
            "agent_setup_checked",
            "controller_init",
            "executor_init",
        ]

    async def test_a_broken_agent_setup_fails_before_the_engines_are_waited_for(self, fake_components):
        """Waiting for the engines takes minutes, all of them wasted on a setup that no sample can run on."""
        args = _make_args(num_rollout=1)
        fake_components.executor_handle.check_agent_setup.side_effect = RuntimeError("the agent's tool is not on PATH")

        with pytest.raises(RuntimeError, match="not on PATH"):
            await create_rollout_components(
                args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
            )

        assert fake_components.events == ["executor_init_state_checked"]

    async def test_returns_two_worker_handles(self, fake_components):
        """Both halves of rollout are independent workers, so the driver only ever holds handles."""
        args = _make_args(num_rollout=1)

        controller, executor, _ = await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        assert controller is fake_components.controller_handle
        assert executor is fake_components.executor_handle

    async def test_the_router_addresses_are_resolved_before_the_workers_are_initialized(self, fake_components):
        """The driver's args copy must carry the contract before anything downstream reads it."""
        args = _make_args(num_rollout=1)

        await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        assert (args.sglang_router_ip, args.sglang_router_port) == ("10.0.0.1", 4321)

    async def test_num_rollout_derived_from_executor_epoch_length(self, fake_components):
        """num_rollout comes from the dataset, which the executor owns."""
        args = _make_args(num_rollout=None, num_epoch=2)

        _, _, num_rollout_per_epoch = await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        fake_components.executor_handle.get_num_rollout_per_epoch.assert_awaited_once_with()
        assert num_rollout_per_epoch == 5
        assert args.num_rollout == 10

    async def test_num_rollout_left_alone_when_explicitly_set(self, fake_components):
        """An explicit --num-rollout skips asking the executor for the epoch length."""
        args = _make_args(num_rollout=3)

        _, _, num_rollout_per_epoch = await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        fake_components.executor_handle.get_num_rollout_per_epoch.assert_not_awaited()
        assert num_rollout_per_epoch is None
        assert args.num_rollout == 3

    async def test_a_train_only_run_resolves_no_inference_addresses(self, fake_components):
        """--debug-train-only deploys no routers or session servers, so nothing can be waited on."""
        args = _make_args(num_rollout=1, debug_train_only=True)

        await create_rollout_components(
            args, capability=fake_components.capability, trainer_handles=fake_components.trainer_handles
        )

        assert fake_components.capability.requested_static_pool_ids == []
        assert args.sglang_router_ip is None


class TestTakeOverInference:
    @staticmethod
    async def _take_over(fake_components) -> None:
        await create_rollout_components(
            _make_args(num_rollout=1),
            capability=fake_components.capability,
            trainer_handles=fake_components.trainer_handles,
        )

    async def test_a_cold_run_builds_the_controller_it_found_uninitialized(self, fake_components):
        """A cold start reaches plain init() and none of the reset, so the whole call sequence is pinned."""
        await self._take_over(fake_components)

        controller = fake_components.controller_handle
        assert [name for name, _args, _kwargs in controller.mock_calls] == [
            "is_initialized",
            "init",
            "get_eval_fleet_info",
        ]

    async def test_a_surviving_controller_is_reset_instead_of_built_again(self, fake_components):
        """Initializing it a second time would rebuild the fleet this run just adopted."""
        fake_components.controller_handle.is_initialized = AsyncMock(return_value=True)
        for name in ("wait_idle", "wait_expected_num_cells", "abort_all"):
            setattr(fake_components.controller_handle, name, AsyncMock(return_value=False))

        await self._take_over(fake_components)

        assert [name for name, _args, _kwargs in fake_components.controller_handle.mock_calls] == [
            "is_initialized",
            "wait_idle",
            "abort_update_weights",
            "wait_expected_num_cells",
            "abort_all",
            "get_eval_fleet_info",
        ]

        fake_components.controller_handle.init.assert_not_awaited()
        fake_components.controller_handle.abort_all.assert_awaited_once_with()

    async def test_take_over_recovers_the_lock_left_by_a_completed_weight_update(self, fake_components) -> None:
        """Replacing the orchestrator between weight transfer and completion must not wedge inference."""
        controller = InferenceController.__new__(InferenceController)
        controller.args = SimpleNamespace(colocate=False)
        controller.servers = {}
        controller.context_lock = ContextLock("InferenceController")
        await controller.start_update_weights()

        handle = fake_components.controller_handle
        handle.is_initialized = AsyncMock(return_value=True)
        handle.wait_idle = AsyncMock()
        handle.wait_expected_num_cells = AsyncMock()
        handle.abort_update_weights = controller.abort_update_weights
        handle.abort_all = controller.abort_all

        await asyncio.wait_for(self._take_over(fake_components), timeout=1)
        await asyncio.wait_for(controller.prepare_eval(), timeout=1)
        assert not controller.context_lock.locked

    async def test_the_eval_fleet_reaches_the_executor_through_an_rpc_call(self, fake_components):
        """The controller is a worker: its fleet is only knowable by calling it, never by reading it."""
        info = EvalFleetInfo(router=HostAndPort(host="10.0.0.2", port=31000), engine_gpu_counts=[1, 1])
        fake_components.controller_handle.get_eval_fleet_info = AsyncMock(return_value=info)

        await self._take_over(fake_components)

        fake_components.executor_handle.set_eval_fleet_info.assert_awaited_once_with(info)

    async def test_a_run_without_an_eval_fleet_wires_nothing_up(self, fake_components):
        """The controller answers that it deploys no fleet, and the executor is left alone."""
        await self._take_over(fake_components)

        fake_components.controller_handle.get_eval_fleet_info.assert_awaited_once_with()
        fake_components.executor_handle.set_eval_fleet_info.assert_not_awaited()

    async def test_the_executor_is_handed_the_fleet_the_controller_just_built(self, fake_components):
        """Checkpoint eval pins snapshots to these engines, so publishing a pre-init fleet evaluates nothing."""
        info = EvalFleetInfo(router=HostAndPort(host="10.0.0.2", port=31000), engine_gpu_counts=[1, 1])

        async def _publish_fleet_on_init():
            fake_components.controller_handle.get_eval_fleet_info = AsyncMock(return_value=info)

        fake_components.controller_handle.init = AsyncMock(side_effect=_publish_fleet_on_init)

        await self._take_over(fake_components)

        fake_components.executor_handle.set_eval_fleet_info.assert_awaited_once_with(info)


class TestCreatePlacementGroups:
    @staticmethod
    def _args(**overrides) -> Namespace:
        defaults = dict(
            debug_train_only=False,
            debug_rollout_only=False,
            rollout_external=False,
            colocate=False,
            use_critic=True,
            actor_num_nodes=1,
            actor_num_gpus_per_node=2,
            critic_num_nodes=1,
            critic_num_gpus_per_node=1,
            rollout_num_gpus=3,
            eval_num_gpus=0,
            megatron_config=None,
            critic_load=None,
            critic_save=None,
            critic_lr=None,
            critic_lr_warmup_iters=None,
            deploy_component="all",
        )
        defaults.update(overrides)
        return resolve_parse_boundary_configs(Namespace(**{**parser_defaults(), **defaults}))

    @staticmethod
    def _patched(monkeypatch, requested: list[int]):
        from miles.ray import placement_group as placement_group_module
        from miles.ray.placement_group import PlacementGroupInfo

        def _fake_create(num_gpus):
            requested.append(num_gpus)
            return PlacementGroupInfo(
                pg="pg-sentinel",
                pg_reordered_bundle_indices=[(index * 3 + 1) % num_gpus for index in range(num_gpus)],
                pg_reordered_gpu_ids=[100 + index for index in range(num_gpus)],
            )

        monkeypatch.setattr(placement_group_module, "_create_placement_group", _fake_create)

    def test_each_role_views_the_shared_pg_from_its_own_offset(self, monkeypatch):
        """Roles share one placement group; the critic reuses the actor slice and rollout starts after it."""
        from miles.ray.placement_group import create_placement_groups

        requested: list[int] = []
        self._patched(monkeypatch, requested)

        pgs = create_placement_groups(self._args())

        assert requested == [5]
        assert {name: info.pg for name, info in pgs.items()} == {role: "pg-sentinel" for role in pgs}
        assert pgs["actor"].pg_reordered_gpu_ids == [100, 101, 102, 103, 104]
        assert pgs["critic"] == pgs["actor"]
        assert pgs["rollout"].pg_reordered_gpu_ids == [102, 103, 104]
        assert pgs["rollout"].pg_reordered_bundle_indices == pgs["actor"].pg_reordered_bundle_indices[2:]

    def test_a_disabled_critic_gets_no_entry_at_all(self, monkeypatch):
        """Without a critic the role map simply omits it, so consumers never see a None placement group."""
        from miles.ray.placement_group import create_placement_groups

        requested: list[int] = []
        self._patched(monkeypatch, requested)

        pgs = create_placement_groups(self._args(use_critic=False))

        assert sorted(pgs) == ["actor", "rollout"]
        assert requested == [5]
        assert pgs["rollout"].pg_reordered_gpu_ids == [102, 103, 104]

    def test_a_trainer_deployment_hands_the_rollout_entry_no_bundle(self, monkeypatch):
        """Its release installs no engine, so a rollout entry over the trainer's bundles would double-book them."""
        from miles.ray.placement_group import create_placement_groups

        requested: list[int] = []
        self._patched(monkeypatch, requested)

        pgs = create_placement_groups(self._args(deploy_component="trainer"))

        assert requested == [2]
        assert pgs["actor"].pg_reordered_gpu_ids == [100, 101]
        assert pgs["rollout"].pg_reordered_gpu_ids == []
        assert pgs["rollout"].pg_reordered_bundle_indices == []


class _FakeNonGpuPG:
    def ready(self):
        return "ready-ref"


class TestNonGpuPlacementGroups:
    @staticmethod
    def _patch_tpu_ray(monkeypatch, *, nodes: list[dict], platform_key: str = "TPU") -> None:
        monkeypatch.setattr(placement_group_module.current_platform, "ray_accelerator_resource", platform_key)
        monkeypatch.setattr(placement_group_module.ray, "is_initialized", lambda: True)
        monkeypatch.setattr(placement_group_module.ray, "nodes", lambda: nodes)

    @staticmethod
    def _patch_non_gpu_pg_ray(
        monkeypatch, *, nodes: list[dict], bundles_to_node_id: dict[int, str]
    ) -> tuple[list[tuple[list[dict], str]], _FakeNonGpuPG]:
        created_bundles: list[tuple[list[dict], str]] = []
        fake_pg = _FakeNonGpuPG()
        monkeypatch.setattr(
            placement_group_module,
            "placement_group",
            lambda bundles, strategy="PACK": (created_bundles.append((bundles, strategy)), fake_pg)[1],
        )
        monkeypatch.setattr(placement_group_module.ray, "get", lambda x: x)
        monkeypatch.setattr(
            placement_group_module,
            "placement_group_table",
            lambda pg: {"bundles_to_node_id": bundles_to_node_id},
        )
        monkeypatch.setattr(placement_group_module.ray, "nodes", lambda: nodes)
        return created_bundles, fake_pg

    @staticmethod
    def _record_non_gpu_create(monkeypatch) -> list[tuple[int, str, int]]:
        calls: list[tuple[int, str, int]] = []

        def _fake(num_devices, *, resource_key, bundle_size, alive_resources=None):
            calls.append((num_devices, resource_key, bundle_size))
            return placement_group_module.PlacementGroupInfo(
                pg="pg-tpu",
                pg_reordered_bundle_indices=[i // bundle_size for i in range(num_devices)],
                pg_reordered_gpu_ids=[i % bundle_size for i in range(num_devices)],
                resource=resource_key,
            )

        monkeypatch.setattr(placement_group_module, "_create_non_gpu_placement_group", _fake)
        return calls

    @staticmethod
    def _tpu_args(**overrides) -> Namespace:
        return TestCreatePlacementGroups._args(
            **{
                "use_critic": False,
                "eval_num_gpus": 0,
                "update_weight_transfer_mode": "disk-delta",
                **overrides,
            }
        )

    @staticmethod
    def _args_with_server_groups(
        groups: list[tuple[WorkerType, int, int, int]],
        *,
        rollout_num_gpus: int,
        actor_num_gpus_per_node: int = 8,
        num_gpus_per_node: int = 8,
    ) -> Namespace:
        args = TestNonGpuPlacementGroups._tpu_args(
            actor_num_nodes=1,
            actor_num_gpus_per_node=actor_num_gpus_per_node,
            rollout_num_gpus=rollout_num_gpus,
            rollout_num_gpus_per_engine=num_gpus_per_node,
            num_gpus_per_node=num_gpus_per_node,
        )
        args.sglang = SglangConfig(
            models=[
                ModelConfig(
                    name="default",
                    model_path=None,
                    server_groups=[
                        ServerGroupConfig(
                            worker_type=worker_type,
                            num_gpus_per_engine=gpus_per_engine,
                            pp_size=1,
                            needs_offload=False,
                            overrides={"model_path": "/ckpt"},
                        )
                        for worker_type, _, gpus_per_engine, _ in groups
                    ],
                    update_weights=True,
                )
            ],
            base_args={},
        )
        args.sglang_scaling = SglangScalingConfig(
            groups={
                "default": [
                    ServerGroupScalingConfig(num_gpus=num_gpus, gpu_offset=gpu_offset, engine_offset=idx)
                    for idx, (_, num_gpus, _, gpu_offset) in enumerate(groups)
                ]
            }
        )
        return args

    @pytest.mark.parametrize(
        ("platform_key", "nodes", "expected"),
        [
            ("GPU", [{"Alive": True, "Resources": {"GPU": 8}}], "GPU"),
            # Real GKE RayCluster shape: CPU-only head node + zero-TPU node alongside native TPU workers.
            (
                "TPU",
                [
                    {"Alive": True, "Resources": {"CPU": 12}},
                    {"Alive": True, "Resources": {"TPU": 0.0, "CPU": 12}},
                    {"Alive": True, "Resources": {"TPU": 4.0, "CPU": 48}},
                ],
                "TPU",
            ),
            # No GPU nodes alive: stay on the platform key so whole-slice placement requires alive TPU hosts.
            ("TPU", [{"Alive": True, "Resources": {"CPU": 12}}], "TPU"),
            # Legacy single-host TPU launcher (`ray start --head --num-gpus 4`) advertises GPUs only.
            ("TPU", [{"Alive": True, "Resources": {"GPU": 4, "CPU": 48}}], "GPU"),
            # Legacy launcher where Ray also auto-detects TPU alongside explicit --num-gpus on the same node.
            ("TPU", [{"Alive": True, "Resources": {"GPU": 8, "TPU": 4, "CPU": 48}}], "GPU"),
            # Dead TPU-only node must not cause a legacy GPU+TPU node to be rejected as a mixed cluster.
            (
                "TPU",
                [
                    {"Alive": False, "Resources": {"TPU": 8}},
                    {"Alive": True, "Resources": {"GPU": 8, "TPU": 4}},
                ],
                "GPU",
            ),
        ],
    )
    def test_resolve_accelerator_resource(self, monkeypatch, platform_key, nodes, expected):
        self._patch_tpu_ray(monkeypatch, nodes=nodes, platform_key=platform_key)

        resource, _ = placement_group_module._resolve_accelerator_resource()
        assert resource == expected

    def test_resolve_accelerator_resource_rejects_mixed_gpu_and_native_tpu_cluster(self, monkeypatch):
        """A cluster mixing GPU nodes with native TPU-only nodes is rejected rather than heuristically routed."""
        self._patch_tpu_ray(
            monkeypatch,
            nodes=[
                {"Alive": True, "Resources": {"GPU": 8}},
                {"Alive": True, "Resources": {"TPU": 8}},
            ],
        )

        with pytest.raises(ValueError, match="mixes GPU nodes with native TPU-only nodes"):
            placement_group_module._resolve_accelerator_resource()

    def test_resolve_accelerator_resource_auto_inits_ray_when_needed(self, monkeypatch):
        """ray.nodes() does not auto-init Ray, so resolving non-GPU resources initializes it first."""
        events: list[str] = []
        monkeypatch.setattr(placement_group_module.current_platform, "ray_accelerator_resource", "TPU")
        monkeypatch.setattr(placement_group_module.ray, "is_initialized", lambda: bool(events))
        monkeypatch.setattr(placement_group_module.ray, "init", lambda: events.append("init"))
        monkeypatch.setattr(
            placement_group_module.ray,
            "nodes",
            lambda: (events.append("nodes"), [{"Alive": True, "Resources": {"TPU": 8}}])[1],
        )

        resource, alive_resources = placement_group_module._resolve_accelerator_resource()
        assert resource == "TPU"
        assert alive_resources == [{"TPU": 8}]
        assert events == ["init", "nodes"]

    def test_create_non_gpu_placement_group_spreads_whole_slices_and_assigns_local_ids(self, monkeypatch):
        """Non-GPU placement groups strictly spread whole-slice bundles, map nodes from GCS, and sort by node IP."""
        nodes = [
            {"NodeID": "head", "NodeManagerAddress": "10.4.0.1", "Alive": True, "Resources": {"CPU": 12}},
            {"NodeID": "node-b", "NodeManagerAddress": "10.4.9.8", "Alive": True, "Resources": {"TPU": 8, "CPU": 48}},
            {"NodeID": "node-a", "NodeManagerAddress": "10.4.0.8", "Alive": True, "Resources": {"TPU": 8, "CPU": 48}},
        ]
        created_bundles, fake_pg = self._patch_non_gpu_pg_ray(
            monkeypatch, nodes=nodes, bundles_to_node_id={0: "node-b", 1: "node-a"}
        )

        info = placement_group_module._create_non_gpu_placement_group(16, resource_key="TPU", bundle_size=8)

        assert created_bundles == [([{"TPU": 8, "CPU": 8}, {"TPU": 8, "CPU": 8}], "STRICT_SPREAD")]
        assert info.pg is fake_pg
        assert info.pg_reordered_bundle_indices == [1] * 8 + [0] * 8
        assert info.pg_reordered_gpu_ids == list(range(8)) + list(range(8))
        assert info.resource == "TPU"

    def test_create_non_gpu_placement_group_keeps_local_ids_contiguous_when_node_ips_collide(self, monkeypatch):
        """Distinct STRICT_SPREAD nodes sharing a NodeManagerAddress keep 0..bundle_size-1 local device IDs."""
        nodes = [
            {"NodeID": "node-b", "NodeManagerAddress": "127.0.0.1", "Alive": True, "Resources": {"TPU": 4, "CPU": 48}},
            {"NodeID": "node-a", "NodeManagerAddress": "127.0.0.1", "Alive": True, "Resources": {"TPU": 4, "CPU": 48}},
        ]
        self._patch_non_gpu_pg_ray(monkeypatch, nodes=nodes, bundles_to_node_id={0: "node-b", 1: "node-a"})

        info = placement_group_module._create_non_gpu_placement_group(8, resource_key="TPU", bundle_size=4)

        assert info.pg_reordered_bundle_indices == [1] * 4 + [0] * 4
        assert info.pg_reordered_gpu_ids == list(range(4)) + list(range(4))
        assert info.resource == "TPU"

    @pytest.mark.parametrize(
        ("node_resources", "expected_host_amount"),
        [
            # Stock Ray advertises chips (4.0 on v7x 2x2x1) alongside a CPU-only head and a zero-TPU node.
            (
                [{"CPU": 12.0}, {"TPU": 0.0, "CPU": 12.0}, {"TPU": 4.0, "CPU": 48.0}, {"TPU": 4.0, "CPU": 48.0}],
                4.0,
            ),
            # A cluster that overrides the TPU resource to the device count.
            ([{"CPU": 12.0}, {"TPU": 8.0, "CPU": 48.0}, {"TPU": 8.0, "CPU": 48.0}], 8.0),
        ],
    )
    def test_create_non_gpu_placement_group_reserves_what_each_host_advertises(
        self, monkeypatch, node_resources, expected_host_amount
    ):
        """Each whole-slice bundle demands the host's Ray TPU amount, decoupled from the per-host device slots."""
        nodes = [
            {"NodeID": f"node-{i}", "NodeManagerAddress": f"10.4.{i}.6", "Alive": True, "Resources": resources}
            for i, resources in enumerate(node_resources)
        ]
        nodes.append({"NodeID": "dead", "NodeManagerAddress": "10.4.9.6", "Alive": False, "Resources": {"TPU": 2.0}})
        created_bundles, _ = self._patch_non_gpu_pg_ray(
            monkeypatch, nodes=nodes, bundles_to_node_id={0: "node-0", 1: "node-1"}
        )

        info = placement_group_module._create_non_gpu_placement_group(16, resource_key="TPU", bundle_size=8)

        assert created_bundles == [([{"TPU": expected_host_amount, "CPU": 8}] * 2, "STRICT_SPREAD")]
        assert info.pg_reordered_bundle_indices == [0] * 8 + [1] * 8
        assert info.pg_reordered_gpu_ids == list(range(8)) + list(range(8))

    @pytest.mark.parametrize(
        ("nodes", "error_match"),
        [
            (
                [
                    {"Alive": True, "Resources": {"TPU": 4.0}},
                    {"Alive": True, "Resources": {"TPU": 8.0}},
                ],
                r"same TPU amount, got \[4.0, 8.0\]",
            ),
            (
                [
                    {"Alive": True, "Resources": {"CPU": 12.0}},
                    {"Alive": False, "Resources": {"TPU": 4.0}},
                ],
                r"No alive Ray node advertises TPU; start the TPU hosts first",
            ),
        ],
    )
    def test_create_non_gpu_placement_group_rejects_missing_or_mixed_host_amounts(
        self, monkeypatch, nodes, error_match
    ):
        """Whole-host bundles fail fast when no alive host advertises TPU or hosts advertise differing amounts."""
        monkeypatch.setattr(
            placement_group_module,
            "placement_group",
            lambda *a, **kw: pytest.fail("placement_group should not be called when host amounts are invalid"),
        )
        monkeypatch.setattr(placement_group_module.ray, "nodes", lambda: nodes)

        with pytest.raises(ValueError, match=error_match):
            placement_group_module._create_non_gpu_placement_group(16, resource_key="TPU", bundle_size=8)

    @pytest.mark.parametrize(("num_devices", "bundle_size"), [(12, 8), (8, 0), (0, 8)])
    def test_create_non_gpu_placement_group_asserts_positive_multiple(self, monkeypatch, num_devices, bundle_size):
        """Internal precondition fails fast if called with misaligned counts bypassing resolve_non_gpu_bundle_size."""
        monkeypatch.setattr(
            placement_group_module,
            "placement_group",
            lambda *a, **kw: pytest.fail("placement_group should not be called for invalid bundle sizes"),
        )

        with pytest.raises(AssertionError, match="positive multiple"):
            placement_group_module._create_non_gpu_placement_group(
                num_devices, resource_key="TPU", bundle_size=bundle_size
            )

    def test_create_placement_groups_routes_tpu_legacy_gpu_and_zero_devices(self, monkeypatch):
        """TPU clusters route to whole-slice PGs, legacy --num-gpus keeps GPU path, and 0-device skips probing."""
        gpu_calls: list[int] = []

        def _fake_gpu_create(num_gpus):
            gpu_calls.append(num_gpus)
            return placement_group_module.PlacementGroupInfo(
                pg="pg-gpu" if num_gpus else None,
                pg_reordered_bundle_indices=list(range(num_gpus)),
                pg_reordered_gpu_ids=list(range(num_gpus)),
            )

        non_gpu_calls = self._record_non_gpu_create(monkeypatch)
        monkeypatch.setattr(placement_group_module, "_create_placement_group", _fake_gpu_create)

        self._patch_tpu_ray(monkeypatch, nodes=[{"Alive": True, "Resources": {"TPU": 8}}])
        args = self._tpu_args(
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            rollout_num_gpus=16,
            rollout_num_gpus_per_engine=8,
            num_gpus_per_node=8,
        )
        pgs = placement_group_module.create_placement_groups(args)

        assert non_gpu_calls == [(24, "TPU", 8)]
        assert gpu_calls == []
        assert pgs["actor"].pg == "pg-tpu"
        assert pgs["actor"].resource == "TPU"
        assert pgs["actor"].pg_reordered_bundle_indices[:8] == [0] * 8
        assert pgs["rollout"].resource == "TPU"
        assert pgs["rollout"].pg_reordered_bundle_indices == [1] * 8 + [2] * 8
        assert pgs["rollout"].pg_reordered_gpu_ids == list(range(8)) + list(range(8))

        # Native TPU cluster rejects --update-weight-transfer-mode ici before allocating STRICT_SPREAD bundles.
        non_gpu_calls.clear()
        ici_args = self._tpu_args(
            update_weight_transfer_mode="ici",
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            rollout_num_gpus=8,
            rollout_num_gpus_per_engine=8,
            num_gpus_per_node=8,
        )
        with pytest.raises(ValueError, match=r"requires --update-weight-transfer-mode disk-delta, got 'ici'"):
            placement_group_module.create_placement_groups(ici_args)
        assert non_gpu_calls == []
        assert gpu_calls == []

        self._patch_tpu_ray(monkeypatch, nodes=[{"Alive": True, "Resources": {"GPU": 4}}])
        legacy_args = self._tpu_args(
            update_weight_transfer_mode="ici",
            rollout_external=True,
            actor_num_nodes=1,
            actor_num_gpus_per_node=4,
            num_gpus_per_node=4,
            rollout_num_gpus=0,
        )
        legacy_pgs = placement_group_module.create_placement_groups(legacy_args)
        assert gpu_calls == [4]
        assert non_gpu_calls == []
        assert legacy_pgs["actor"].pg == "pg-gpu"
        assert legacy_pgs["actor"].resource == "GPU"
        assert legacy_pgs["rollout"].resource == "GPU"
        assert legacy_pgs["rollout"].pg_reordered_bundle_indices == []

        # Zero total devices skips _resolve_accelerator_resource() altogether.
        monkeypatch.setattr(
            placement_group_module,
            "_resolve_accelerator_resource",
            lambda: pytest.fail("_resolve_accelerator_resource should not run when num_gpus == 0"),
        )
        zero_args = TestCreatePlacementGroups._args(
            use_critic=False, rollout_external=True, debug_rollout_only=True, rollout_num_gpus=0, eval_num_gpus=0
        )
        zero_pgs = placement_group_module.create_placement_groups(zero_args)
        assert gpu_calls == [4, 0]
        assert zero_pgs["actor"].pg is None
        assert zero_pgs["rollout"].pg_reordered_bundle_indices == []

    @pytest.mark.parametrize(
        ("overrides", "layout_override", "error_match"),
        [
            # Shared-slice ICI cannot run on STRICT_SPREAD whole-slice bundles.
            (
                dict(
                    update_weight_transfer_mode="ici",
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=8,
                    num_gpus_per_node=8,
                ),
                None,
                r"requires --update-weight-transfer-mode disk-delta, got 'ici'",
            ),
            # Other non-disk-delta weight transfer modes are rejected on whole-slice placement.
            (
                dict(
                    update_weight_transfer_mode="broadcast",
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=8,
                    num_gpus_per_node=8,
                ),
                None,
                r"requires --update-weight-transfer-mode disk-delta, got 'broadcast'",
            ),
            # Multi-host training is out of scope for single-host slices.
            (
                dict(actor_num_nodes=2, actor_num_gpus_per_node=8, rollout_num_gpus=8, num_gpus_per_node=8),
                None,
                "Multi-host TPU training",
            ),
            # Mismatched trainer vs rollout host sizes cannot share one uniform bundle_size.
            (
                dict(actor_num_nodes=1, actor_num_gpus_per_node=4, rollout_num_gpus=4, num_gpus_per_node=8),
                None,
                "--actor-num-gpus-per-node",
            ),
            # Misaligned total device count (8 trainer + 4 extra slots on 8-TPU hosts).
            (
                dict(
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=8,
                    num_gpus_per_node=8,
                ),
                (12, 8),
                "multiples of a positive per-host device count",
            ),
            # Misaligned rollout_offset splitting a single TPU bundle across trainer and rollout.
            (
                dict(
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=8,
                    num_gpus_per_node=8,
                ),
                (16, 4),
                "multiples of a positive per-host device count",
            ),
            # Active --colocate is rejected instead of being misclassified as rollout-only (rollout_offset == 0).
            (
                dict(
                    colocate=True,
                    actor_num_nodes=2,
                    actor_num_gpus_per_node=4,
                    rollout_num_gpus=8,
                    num_gpus_per_node=8,
                ),
                None,
                "Colocated TPU placement",
            ),
            # Sub-slice rollout engine (two 4-device engines on an 8-device host) is rejected.
            (
                dict(
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=4,
                    num_gpus_per_node=8,
                ),
                None,
                "Whole-slice TPU inference",
            ),
            # Multi-host rollout engine spans more devices than a single whole-slice bundle.
            (
                dict(
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=16,
                    rollout_num_gpus_per_engine=16,
                    num_gpus_per_node=8,
                ),
                None,
                "Whole-slice TPU inference",
            ),
            # Eval engine size mismatch on an 8-device host is rejected.
            (
                dict(
                    actor_num_nodes=1,
                    actor_num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=8,
                    eval_num_gpus=8,
                    eval_num_gpus_per_engine=4,
                    num_gpus_per_node=8,
                ),
                None,
                "Whole-slice TPU inference",
            ),
        ],
    )
    def test_resolve_non_gpu_bundle_size_rejects_invalid_layouts(self, overrides, layout_override, error_match):
        """Non-GPU layout validation fails fast on invalid transfer modes, topologies, colocation, or engines."""
        args = self._tpu_args(**overrides)
        num_devices, rollout_offset = layout_override or get_placement_group_layout(args)

        with pytest.raises(ValueError, match=error_match):
            resolve_non_gpu_bundle_size(
                args, num_devices=num_devices, rollout_offset=rollout_offset, resource_key="TPU"
            )

    def test_resolve_non_gpu_bundle_size_accepts_whole_host_placeholder_with_mismatched_engine_size(self):
        """Whole-host placeholder entries reserve whole bundles and ignore num_gpus_per_engine."""
        args = self._args_with_server_groups(
            [(WorkerType.PLACEHOLDER, 8, 4, 0), (WorkerType.REGULAR, 8, 8, 8)],
            rollout_num_gpus=16,
        )

        assert resolve_non_gpu_bundle_size(args, num_devices=24, rollout_offset=8, resource_key="TPU") == 8

    @pytest.mark.parametrize(
        ("groups", "rollout_num_gpus", "error_match"),
        [
            (
                [(WorkerType.PLACEHOLDER, 4, 8, 0), (WorkerType.REGULAR, 8, 8, 4), (WorkerType.PLACEHOLDER, 4, 8, 12)],
                16,
                r"server group 'default'\[0\] \(placeholder\) slots \(num_gpus=4, gpu_offset=0\)",
            ),
            (
                [(WorkerType.REGULAR, 12, 8, 0), (WorkerType.REGULAR, 12, 8, 12)],
                24,
                r"server group 'default'\[0\] \(regular\) slots \(num_gpus=12, gpu_offset=0\)",
            ),
            (
                [(WorkerType.REGULAR, 8, 8, 4)],
                16,
                r"server group 'default'\[0\] \(regular\) slots \(num_gpus=8, gpu_offset=4\)",
            ),
        ],
    )
    def test_resolve_non_gpu_bundle_size_rejects_unaligned_server_groups(self, groups, rollout_num_gpus, error_match):
        """Sub-host placeholders, non-multiple regular groups, and unaligned gpu_offset are rejected."""
        args = self._args_with_server_groups(groups, rollout_num_gpus=rollout_num_gpus)

        with pytest.raises(ValueError, match=error_match):
            resolve_non_gpu_bundle_size(args, num_devices=8 + rollout_num_gpus, rollout_offset=8, resource_key="TPU")

    @pytest.mark.parametrize(
        ("overrides", "expected_call"),
        [
            # Trainer-only via --rollout-external uses --actor-num-gpus-per-node even when --num-gpus-per-node differs.
            (
                dict(rollout_external=True, actor_num_gpus_per_node=4, num_gpus_per_node=8, rollout_num_gpus=0),
                (4, "TPU", 4),
            ),
            # Trainer-only via --deploy-component trainer uses --actor-num-gpus-per-node.
            (
                dict(deploy_component="trainer", actor_num_gpus_per_node=4, num_gpus_per_node=8, rollout_num_gpus=8),
                (4, "TPU", 4),
            ),
            # Rollout-only uses --num-gpus-per-node even when --actor-num-gpus-per-node differs.
            (
                dict(
                    deploy_component="inference",
                    actor_num_gpus_per_node=4,
                    num_gpus_per_node=8,
                    rollout_num_gpus=8,
                    rollout_num_gpus_per_engine=8,
                ),
                (8, "TPU", 8),
            ),
            # Inactive --colocate (overridden by --rollout-external) still resolves as trainer-only.
            (
                dict(
                    colocate=True,
                    rollout_external=True,
                    actor_num_gpus_per_node=4,
                    num_gpus_per_node=8,
                    rollout_num_gpus=0,
                ),
                (4, "TPU", 4),
            ),
            # --debug-train-only with dedicated eval slice and inactive --colocate resolves trainer + eval whole hosts.
            (
                dict(
                    debug_train_only=True,
                    colocate=True,
                    actor_num_gpus_per_node=8,
                    num_gpus_per_node=8,
                    rollout_num_gpus=0,
                    eval_num_gpus=8,
                    eval_num_gpus_per_engine=8,
                ),
                (16, "TPU", 8),
            ),
        ],
    )
    def test_create_placement_groups_derives_bundle_size_from_active_role(self, monkeypatch, overrides, expected_call):
        """Single-role and debug-train-only+eval TPU deployments derive bundle_size from active roles."""
        self._patch_tpu_ray(monkeypatch, nodes=[{"Alive": True, "Resources": {"TPU": 8}}])
        non_gpu_calls = self._record_non_gpu_create(monkeypatch)

        args = self._tpu_args(**{"actor_num_nodes": 1, **overrides})
        placement_group_module.create_placement_groups(args)

        assert non_gpu_calls == [expected_call]


class TestUpdateWeights:
    def _fakes(self, *, weight_version: int | None):
        actor_model = MagicMock()
        actor_model.update_weights = AsyncMock(
            return_value=WeightUpdateOutput(
                weight_version=weight_version,
                failed_cell_ids=(),
                debug_trainer_load_state_timestamp=1.0,
                debug_weight_update_id="update-7",
            )
        )
        rollout_executor = MagicMock()
        rollout_executor.set_weight_version = AsyncMock()
        return actor_model, rollout_executor

    @staticmethod
    def _args():
        return resolve_parse_boundary_configs(
            Namespace(**{**parser_defaults(), "debug_train_only": True, "debug_rollout_only": False})
        )

    async def test_the_executor_is_told_which_version_the_engines_now_serve(self):
        """Without this the executor stamps every sample it collects with weight_version=None."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=7)

        inference_controller = MagicMock(
            start_update_weights=AsyncMock(), end_update_weights=AsyncMock(return_value=[])
        )

        await update_weights(self._args(), actor_model, rollout_executor, inference_controller, rollout_id=3)

        info = inference_controller.start_update_weights.await_args.kwargs["model_id"]
        assert info is None
        rollout_executor.set_weight_version.assert_awaited_once_with(7, trainer_model_id=None)
        assert inference_controller.end_update_weights.await_args.kwargs["weight_version"] == "7"

    async def test_an_in_loop_fault_hook_failure_prevents_the_weight_update(self, monkeypatch):
        """A failed orchestration fault hook stops the update before its broadcast begins."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=7)
        inference_controller = MagicMock(
            start_update_weights=AsyncMock(), end_update_weights=AsyncMock(return_value=[])
        )
        hook = AsyncMock(side_effect=AssertionError("fault hook failed"))
        monkeypatch.setattr(placement_group_module, "reach_fault_hook_async", hook)

        with pytest.raises(AssertionError, match="fault hook failed"):
            await update_weights(
                self._args(),
                actor_model,
                rollout_executor,
                inference_controller,
                rollout_id=3,
                trainer_model_id="alpha",
            )

        hook.assert_awaited_once_with(FaultHookName.ORCHESTRATOR_STEP_END, rollout_id=3, trainer_model_id="alpha")
        actor_model.update_weights.assert_not_awaited()

    async def test_the_published_version_names_the_policy_it_belongs_to(self):
        """A version published under the wrong policy judges another policy's samples against these weights."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=7)

        inference_controller = MagicMock(
            start_update_weights=AsyncMock(), end_update_weights=AsyncMock(return_value=[])
        )

        await update_weights(
            self._args(), actor_model, rollout_executor, inference_controller, rollout_id=3, trainer_model_id="alpha"
        )

        rollout_executor.set_weight_version.assert_awaited_once_with(7, trainer_model_id="alpha")

    @staticmethod
    def _checksum_args(*, start_rollout_id: int = 0):
        return resolve_parse_boundary_configs(
            Namespace(
                **{
                    **parser_defaults(),
                    "debug_train_only": False,
                    "debug_rollout_only": False,
                    "start_rollout_id": start_rollout_id,
                    "log_inference_engine_weight_checksums": True,
                }
            )
        )

    def _record_checksum_events(self, monkeypatch) -> list[dict]:
        logged: list[dict] = []
        monkeypatch.setattr(placement_group_module, "is_event_logger_initialized", lambda: True)
        monkeypatch.setattr(
            placement_group_module,
            "get_event_logger",
            lambda: SimpleNamespace(log=lambda _event_class, payload: logged.append(payload)),
        )
        return logged

    @staticmethod
    def _checksum_controller() -> MagicMock:
        metadata = ServerCellMetadata(
            model_id="default",
            worker_type=WorkerType.REGULAR,
            cell_id="cell-0",
            num_gpus_per_engine=1,
            gpu_offset=0,
            sglang_api_key=None,
            worker_name="engine-0",
            needs_offload=False,
            update_weights=True,
            health_check_timeout_seconds=20,
            workers_hash="incarnation-0",
        )
        info = UpdatableEngines(
            rollout_engines=[MagicMock()],
            engine_gpu_counts=[1],
            engine_gpu_offsets=[0],
            engine_cell_ids=[metadata.cell_id],
            snapshot_cell_id_to_hashes={metadata.cell_id: metadata.workers_hash},
        )
        body = {
            "success": True,
            "ranks": [{"checksums": {"w": "checksum-7"}, "parallelism_info": [{"role": "target", "rank": 0}]}],
        }
        return MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(return_value=[(metadata, body)]),
        )

    async def test_a_fresh_run_stamps_the_startup_sync_before_the_first_rollout(self, monkeypatch):
        """A fresh run's startup push precedes rollout 0, so it is stamped -1 instead of being left unattributed."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=7)
        inference_controller = self._checksum_controller()
        logged = self._record_checksum_events(monkeypatch)

        await update_weights(
            self._checksum_args(start_rollout_id=0), actor_model, rollout_executor, inference_controller
        )

        assert [payload["rollout_id"] for payload in logged] == [-1]

    async def test_failed_checksum_collection_records_the_published_incarnation(self, monkeypatch) -> None:
        """A failed observation remains tied to the published version without undoing publication."""
        actor_model, rollout_executor = self._fakes(weight_version=7)
        inference_controller = self._checksum_controller()
        inference_controller.end_update_weights.return_value = ChecksumCollectionFailure(reason="TimeoutError()")
        logged = self._record_checksum_events(monkeypatch)

        await placement_group_module.update_weights(
            self._checksum_args(), actor_model, rollout_executor, inference_controller
        )

        assert logged == [
            dict(
                rollout_id=-1,
                trainer_model_id=None,
                weight_version=7,
                debug_trainer_load_state_timestamp=1.0,
                debug_weight_update_id="update-7",
                published_cell_id_to_hashes={"cell-0": "incarnation-0"},
                reason="TimeoutError()",
            )
        ]
        rollout_executor.set_weight_version.assert_awaited_once_with(7, trainer_model_id=None)

    async def test_a_startup_sync_after_a_restore_stamps_the_restored_rollout_id(self, monkeypatch):
        """The restored rollout never runs again, so only this push can record the checksum of its weights."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=7)
        inference_controller = self._checksum_controller()
        logged = self._record_checksum_events(monkeypatch)

        await update_weights(
            self._checksum_args(start_rollout_id=5), actor_model, rollout_executor, inference_controller
        )

        assert [payload["rollout_id"] for payload in logged] == [4]

    async def test_an_in_loop_sync_still_stamps_its_own_rollout_id(self, monkeypatch):
        """The in-loop push must keep naming the rollout it publishes, not the id the run started at."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=7)
        inference_controller = self._checksum_controller()
        logged = self._record_checksum_events(monkeypatch)

        await update_weights(
            self._checksum_args(start_rollout_id=5), actor_model, rollout_executor, inference_controller, rollout_id=6
        )

        assert [payload["rollout_id"] for payload in logged] == [6]

    async def test_a_trainer_that_skipped_the_broadcast_publishes_nothing(self):
        """--debug-skip-weight-update leaves the engines on their old weights, so the version must not move."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=None)

        inference_controller = MagicMock(
            start_update_weights=AsyncMock(), end_update_weights=AsyncMock(return_value=[])
        )

        await update_weights(self._args(), actor_model, rollout_executor, inference_controller)

        rollout_executor.set_weight_version.assert_not_awaited()

    async def test_a_trainer_that_fails_mid_sync_still_closes_the_controllers_lock_window(self):
        """Leaving the window open blocks every later controller call, so a failed sync turns into a hang."""
        from miles.ray.placement_group import update_weights

        actor_model, rollout_executor = self._fakes(weight_version=None)
        actor_model.update_weights = AsyncMock(side_effect=RuntimeError("weight sync failed"))
        inference_controller = MagicMock(
            start_update_weights=AsyncMock(),
            abort_update_weights=AsyncMock(),
            end_update_weights=AsyncMock(return_value=[]),
        )

        with pytest.raises(RuntimeError, match="weight sync failed"):
            await update_weights(self._args(), actor_model, rollout_executor, inference_controller)

        inference_controller.abort_update_weights.assert_awaited_once_with()
        inference_controller.end_update_weights.assert_not_awaited()
        rollout_executor.set_weight_version.assert_not_awaited()


def _make_trainer_handle(
    *, initialized: bool = False, deployment_identity: DeploymentIdentity | None = None
) -> MagicMock:
    handle = MagicMock()
    handle.is_initialized = AsyncMock(return_value=initialized)
    handle.wait_idle = AsyncMock(return_value=None)
    handle.init = AsyncMock(return_value=[0])
    handle.load_state = AsyncMock(return_value=[0])
    handle.get_deployment_identity = AsyncMock(return_value=deployment_identity)
    handle.get_train_parallel_config = AsyncMock(return_value=None)
    return handle


async def _create_training_models(args, rollout_executor, *, handles):
    actor_model, critic_model = await init_training_models(args, handles=handles)
    await attach_trainers_to_rollout(args, rollout_executor, actor_model)
    return actor_model, critic_model


class TestCreateTrainingModels:
    @staticmethod
    def _handles(args: AllConfig) -> dict[str, MagicMock]:
        return create_trainer_handles(
            args, trainer_configs=args.raw_megatron.trainers, capability=FakeBackendCapability()
        )

    @staticmethod
    def _patched(monkeypatch, requested: list[str], *, initialized: bool = False) -> list[MagicMock]:
        handles: list[MagicMock] = []

        def _create_handle(args, *, capability, trainer_id: str):
            requested.append(trainer_id)
            handle = _make_trainer_handle(initialized=initialized)
            handles.append(handle)
            return handle

        monkeypatch.setattr(placement_group_module, "create_trainer_controller_handle", _create_handle)
        return handles

    @staticmethod
    def _rollout_executor() -> MagicMock:
        rollout_executor = MagicMock()
        rollout_executor.set_train_parallel_config = AsyncMock()
        rollout_executor.load = AsyncMock()
        return rollout_executor

    @staticmethod
    def _args(tmp_path, *argv: str) -> AllConfig:
        return parse_megatron_test_config("--megatron-config", write_megatron_config(tmp_path, "alpha"), *argv)

    async def test_a_configured_policy_is_addressed_by_its_own_trainer_id(self, tmp_path, monkeypatch):
        """A single entry --megatron-config names the pool '<model_id>-actor'; 'actor' addresses nothing."""
        requested: list[str] = []
        self._patched(monkeypatch, requested)
        args = self._args(tmp_path)

        await _create_training_models(args, self._rollout_executor(), handles=self._handles(args))

        assert requested == ["alpha-actor"]

    async def test_the_handles_it_drives_are_built_exactly_once(self, tmp_path, monkeypatch):
        """The take-over reads a trainer and then drives it, and a second handle would repeat the readiness handshake."""
        requested: list[str] = []
        handles = self._patched(monkeypatch, requested)
        args = self._args(tmp_path)

        await _create_training_models(args, self._rollout_executor(), handles=self._handles(args))

        assert len(handles) == 1

    async def test_every_trainer_is_asked_what_it_is_before_anything_drives_it(self, tmp_path, monkeypatch):
        """Initializing a trainer a previous script already built would throw away the state it is holding."""
        handles = self._patched(monkeypatch, [])
        args = self._args(tmp_path)

        await _create_training_models(args, self._rollout_executor(), handles=self._handles(args))

        [handle] = handles
        called = [name for name, _args, _kwargs in handle.mock_calls]
        assert called.index("is_initialized") < called.index("init")

    async def test_a_run_that_trained_no_step_leaves_the_executor_unloaded(self, tmp_path, monkeypatch):
        """A freshly built run stands before rollout 0, so there is no rollout state for the executor to restore."""
        self._patched(monkeypatch, [], initialized=False)
        rollout_executor = self._rollout_executor()
        args = self._args(tmp_path)

        await _create_training_models(args, rollout_executor, handles=self._handles(args))

        rollout_executor.load.assert_not_awaited()

    @pytest.mark.parametrize(
        ("adapter", "rollout_dirs", "debug_disable_optimizer", "expected"),
        [
            ("run/iter_0000009/adapter", ("run/rollout/9",), False, "run"),
            ("run/trainers/alpha-actor/iter_0000009/adapter", ("run/rollout/9",), False, "run"),
            ("other/iter_0000009/adapter", ("ckpt/rollout/9",), False, "ckpt"),
            ("peft", (), False, "ckpt"),
            ("run/iter_0000005/adapter", ("run/rollout/9",), False, "ckpt"),
            ("run/iter_0000009/adapter", ("run/rollout/9",), True, "ckpt"),
            ("run/iter_0000009/adapter", (), False, "run"),
        ],
        ids=[
            "lora_adapter_dir",
            "lora_named_trainer_adapter_dir",
            "lora_relocated_adapter",
            "lora_other_adapter_source",
            "lora_mismatched_iter",
            "lora_disabled_optimizer",
            "lora_missing_rollout_state",
        ],
    )
    async def test_the_rollout_side_resumes_the_save_the_trainer_resumed_its_step_from(
        self, tmp_path, monkeypatch, adapter, rollout_dirs, debug_disable_optimizer, expected
    ):
        for rel in rollout_dirs:
            (tmp_path / rel).mkdir(parents=True)
        handles = self._patched(monkeypatch, [])
        rollout_executor = self._rollout_executor()
        args = self._args(tmp_path, "--load", str(tmp_path / "ckpt")).model_copy(
            update={
                "lora_adapter_path": str(tmp_path / adapter),
                "debug_disable_optimizer": debug_disable_optimizer,
            }
        )
        trainer_handles = self._handles(args)
        handles[0].init = AsyncMock(return_value=[10])

        await _create_training_models(args, rollout_executor, handles=trainer_handles)

        rollout_executor.load.assert_awaited_once_with(9, load=str(tmp_path / expected))

    async def test_a_zero_rollout_run_skips_restoring_rollout_state(self, tmp_path, monkeypatch):
        """Adapter conversion and eval-only runs (--num-rollout 0) have no rollout loop and may lack rollout/<N>."""
        handles = self._patched(monkeypatch, [])
        rollout_executor = self._rollout_executor()
        args = self._args(tmp_path, "--num-rollout", "0").model_copy(
            update={"lora_adapter_path": str(tmp_path / "run/iter_0000009/adapter")}
        )
        assert args.load is None
        trainer_handles = self._handles(args)
        handles[0].init = AsyncMock(return_value=[10])

        await _create_training_models(args, rollout_executor, handles=trainer_handles)

        rollout_executor.load.assert_not_awaited()

    async def test_an_external_trainer_is_identified_and_driven_through_one_handle(self, tmp_path, monkeypatch):
        """A second handle would identify one connection and drive another, so the check would guard nothing."""
        handles = self._patched(monkeypatch, [])
        monkeypatch.setattr(placement_group_module, "wait_static_addrs_ready", AsyncMock(return_value=None))
        monkeypatch.setattr(placement_group_module, "_assert_external_trainer_in_run", lambda identity, **kwargs: None)
        args = self._args(
            tmp_path,
            "--deploy-component",
            "primary",
            "--run-uuid",
            "0123456789abcdef",
            "--worker-comm-backend",
            "rpc",
            "--object-store-backend",
            "mooncake",
            "--trainer-controller-addrs",
            "alpha-actor=10.0.0.5:1234",
        )

        await _create_training_models(args, self._rollout_executor(), handles=self._handles(args))

        [handle] = handles
        called = [name for name, _args, _kwargs in handle.mock_calls]
        assert called.index("get_deployment_identity") < called.index("is_initialized") < called.index("init")

    async def test_a_run_without_a_megatron_config_still_addresses_the_actor_and_critic_pools(self, monkeypatch):
        """Every existing single policy deployment names its two pools 'actor' and 'critic'."""
        requested: list[str] = []
        self._patched(monkeypatch, requested)
        args = parse_megatron_test_config("--advantage-estimator", "ppo")

        await _create_training_models(args, self._rollout_executor(), handles=self._handles(args))

        assert requested == ["actor", "critic"]

    async def test_a_config_declaring_a_critic_is_refused_while_reading_that_config(self, tmp_path, monkeypatch):
        """The critic pool would be deployed and never inited, so the run would hang waiting for it."""
        self._patched(monkeypatch, [])
        megatron_config = write_megatron_config_trainers(
            tmp_path, [{"model_id": "alpha"}, {"model_id": "alpha", "role": "critic"}]
        )

        with pytest.raises(AssertionError, match="declares a critic for"):
            await _create_training_models(
                parse_megatron_test_config("--megatron-config", megatron_config),
                self._rollout_executor(),
                handles={},
            )


class TestTakeOverTrainers:
    @staticmethod
    def _args(**overrides) -> Namespace:
        defaults = dict(
            trainer_controller_addrs=["alpha-actor=10.0.0.5:1234"],
            megatron_config=None,
            run_uuid="run-a",
            deploy_component="all",
        )
        defaults.update(overrides)
        return resolve_parse_boundary_configs(Namespace(**{**parser_defaults(), **defaults}))

    @staticmethod
    def _identity(**overrides) -> DeploymentIdentity:
        defaults = dict(
            run_uuid="run-a",
            deploy_component=DeployComponent.TRAINER.value,
            deploy_instance_id="alpha-actor",
            trainer_id="alpha-actor",
        )
        defaults.update(overrides)
        return DeploymentIdentity(**defaults)

    @staticmethod
    def _patched(monkeypatch, *, events: list[str]) -> None:
        async def wait_static_addrs_ready(addrs) -> None:
            events.append("addrs_ready")

        monkeypatch.setattr(placement_group_module, "wait_static_addrs_ready", wait_static_addrs_ready)

    async def test_the_addresses_are_waited_for_before_anything_reads_a_trainer(self, monkeypatch):
        """Reading a trainer at an address nothing answers at yet fails a take-over on a pod that is merely starting."""
        events: list[str] = []
        self._patched(monkeypatch, events=events)
        handle = _make_trainer_handle()
        handle.get_deployment_identity = AsyncMock(
            side_effect=lambda: events.append("identity") or self._identity(),
        )
        handle.is_initialized = AsyncMock(side_effect=lambda: events.append("is_initialized") or False)

        assert await take_over_trainers(self._args(), handles={"alpha-actor": handle}) is False

        assert events == ["addrs_ready", "identity", "is_initialized"]

    async def test_an_external_trainer_of_another_run_is_refused(self, monkeypatch):
        """Driving another run's trainer would mix its weight updates into this run's samples."""
        self._patched(monkeypatch, events=[])
        handle = _make_trainer_handle()
        handle.get_deployment_identity = AsyncMock(return_value=self._identity(run_uuid="run-b"))

        with pytest.raises(AssertionError, match="but this launch drives run"):
            await take_over_trainers(self._args(), handles={"alpha-actor": handle})

    async def test_an_external_trainer_declared_under_another_id_is_refused(self, monkeypatch):
        """A controller address keyed under the wrong trainer must not drive that policy's training."""
        self._patched(monkeypatch, events=[])
        handle = _make_trainer_handle()
        handle.get_deployment_identity = AsyncMock(return_value=self._identity(trainer_id="beta-actor"))

        with pytest.raises(AssertionError, match="keys trainer 'beta-actor' under 'alpha-actor'"):
            await take_over_trainers(self._args(), handles={"alpha-actor": handle})

    async def test_a_run_that_deploys_its_own_trainers_verifies_no_identity(self, monkeypatch):
        """Without --trainer-controller-addrs the trainers are this release's own pools, so there is nothing to check."""
        self._patched(monkeypatch, events=[])
        handle = _make_trainer_handle()

        await take_over_trainers(self._args(trainer_controller_addrs=None), handles={"alpha-actor": handle})

        handle.get_deployment_identity.assert_not_awaited()

    @staticmethod
    def _recorded_discards(monkeypatch) -> list[Namespace]:
        discarded: list[Namespace] = []
        monkeypatch.setattr(placement_group_module.event_logger_checkpoint, "discard", discarded.append)
        return discarded

    async def test_discards_the_log_without_a_checkpoint(self, monkeypatch, tmp_path):
        """Such a run trains its steps again, and one log holding each of them twice is not a run anyone can compare."""
        self._patched(monkeypatch, events=[])
        discarded = self._recorded_discards(monkeypatch)
        args = self._args(requested_load=str(tmp_path / "ckpt"))

        handle = _make_trainer_handle(initialized=True, deployment_identity=self._identity())

        assert await take_over_trainers(args, handles={"alpha-actor": handle}) is True

        assert discarded == [args]

    async def test_keeps_the_log_with_a_checkpoint(self, monkeypatch, tmp_path):
        """That run resumes from its checkpoint, and the snapshot beside it is what replaces the log."""
        self._patched(monkeypatch, events=[])
        discarded = self._recorded_discards(monkeypatch)
        ckpt = tmp_path / "ckpt"
        ckpt.mkdir()
        (ckpt / "latest_checkpointed_iteration.txt").write_text("3")

        assert (
            await take_over_trainers(
                self._args(requested_load=str(ckpt)),
                handles={"alpha-actor": _make_trainer_handle(initialized=True, deployment_identity=self._identity())},
            )
            is True
        )

        assert discarded == []

    async def test_keeps_the_log_of_a_first_launch(self, monkeypatch, tmp_path):
        """A launch that installed the trainers itself is the run's first, and its log is the one it just opened."""
        self._patched(monkeypatch, events=[])
        discarded = self._recorded_discards(monkeypatch)

        assert (
            await take_over_trainers(
                self._args(requested_load=str(tmp_path / "ckpt")),
                handles={"alpha-actor": _make_trainer_handle(deployment_identity=self._identity())},
            )
            is False
        )

        assert discarded == []


_INIT_REQUEST = TrainerControllerInitRequest(num_rollout=10, wandb_run_id=None, mlflow_run_id=None)


class TestCreateTrainingModel:
    @staticmethod
    def _handle(*, restored: list[int]) -> MagicMock:
        handle = MagicMock()
        handle.init = AsyncMock(return_value=restored)
        handle.load_state = AsyncMock(return_value=restored)
        return handle

    async def test_a_trainer_whose_cells_restored_different_rollouts_is_refused(self):
        """Cells of one trainer hold one model, so disagreeing positions mean a corrupted checkpoint set."""
        with pytest.raises(AssertionError, match=r"trainer 'alpha-actor' restored \[5, 4\]"):
            await create_training_model(
                request=_INIT_REQUEST,
                requested_start_rollout_id=None,
                handle=self._handle(restored=[5, 4]),
                trainer_id="alpha-actor",
                resumed=False,
            )

    async def test_a_trainer_starts_where_its_cells_restored(self):
        """The restored position is what makes a resume continue instead of retraining old rounds."""
        handle = self._handle(restored=[3, 3])

        info = await create_training_model(
            request=_INIT_REQUEST,
            requested_start_rollout_id=None,
            handle=handle,
            trainer_id="alpha-actor",
            resumed=False,
        )

        assert info.start_rollout_id == 3
        handle.init.assert_awaited_once_with(_INIT_REQUEST)

    async def test_an_explicit_start_rollout_id_wins_over_the_restored_one_on_a_cold_run(self):
        """--start-rollout-id is the manual override for replaying or skipping rounds of a run being built."""
        info = await create_training_model(
            request=_INIT_REQUEST,
            requested_start_rollout_id=9,
            handle=self._handle(restored=[3]),
            trainer_id="alpha-actor",
            resumed=False,
        )

        assert info.start_rollout_id == 9

    async def test_a_trainer_told_to_start_elsewhere_than_it_restored_says_so(self, caplog):
        """A trainer that silently starts somewhere other than where it restored gives the operator nothing to read."""
        with caplog.at_level(logging.INFO, logger="miles.ray.placement_group"):
            await create_training_model(
                request=_INIT_REQUEST,
                requested_start_rollout_id=9,
                handle=self._handle(restored=[3]),
                trainer_id="alpha-actor",
                resumed=False,
            )

        assert "alpha-actor" in caplog.text and "--start-rollout-id 9" in caplog.text

    async def test_a_trainer_told_to_start_where_it_restored_says_nothing(self, caplog):
        """Logging every trainer that was told where it already stands is noise on every ordinary launch."""
        with caplog.at_level(logging.INFO, logger="miles.ray.placement_group"):
            await create_training_model(
                request=_INIT_REQUEST,
                requested_start_rollout_id=3,
                handle=self._handle(restored=[3]),
                trainer_id="alpha-actor",
                resumed=False,
            )

        assert "--start-rollout-id" not in caplog.text

    async def test_a_trainer_left_to_its_restored_position_says_nothing(self, caplog):
        """The ordinary resume names no rollout at all, and it must not be reported as an override."""
        with caplog.at_level(logging.INFO, logger="miles.ray.placement_group"):
            await create_training_model(
                request=_INIT_REQUEST,
                requested_start_rollout_id=None,
                handle=self._handle(restored=[3]),
                trainer_id="alpha-actor",
                resumed=False,
            )

        assert "--start-rollout-id" not in caplog.text

    async def test_the_restored_position_is_kept_beside_the_overridden_start(self):
        """Cross trainer checks compare where checkpoints actually were, which an override must not rewrite."""
        info = await create_training_model(
            request=_INIT_REQUEST,
            requested_start_rollout_id=9,
            handle=self._handle(restored=[3]),
            trainer_id="alpha-actor",
            resumed=False,
        )

        assert info.restored_rollout_id == 3

    async def test_an_explicit_start_rollout_id_wins_over_the_reload_of_a_taken_over_run_too(self):
        """A take-over reads the same argument a cold start does, so one flag cannot mean two things."""
        info = await create_training_model(
            request=_INIT_REQUEST,
            requested_start_rollout_id=9,
            handle=self._handle(restored=[3]),
            trainer_id="alpha-actor",
            resumed=True,
        )

        assert info.start_rollout_id == 9
        assert info.restored_rollout_id == 3

    async def test_a_trainer_a_previous_script_built_is_reloaded_instead_of_inited(self):
        """A survivor already holds the model, so building it again would throw away the run's own progress."""
        handle = self._handle(restored=[4])

        info = await create_training_model(
            request=_INIT_REQUEST,
            requested_start_rollout_id=None,
            handle=handle,
            trainer_id="alpha-actor",
            resumed=True,
        )

        assert info.start_rollout_id == 4
        handle.load_state.assert_awaited_once_with(_INIT_REQUEST)
        handle.init.assert_not_awaited()


class TestCreateComponents:
    """The trainers initialize while external engines start; engines miles launches, --num-epoch and a hot restart
    come first, as does every run without --compile-warmup."""

    @staticmethod
    def _install(monkeypatch, *, rollout_turns: int = 3, hot_restart: bool = False):
        events: list[str] = []
        executor = SimpleNamespace(
            set_train_parallel_config=AsyncMock(side_effect=lambda config: events.append("attach")),
            load=AsyncMock(),
            wait_teachers_ready=AsyncMock(side_effect=lambda: events.append("teachers")),
        )
        controller = SimpleNamespace(is_initialized=AsyncMock(return_value=hot_restart))
        components = placement_group_module.RolloutComponents(
            inference_controller=object(), rollout_executor=executor, num_rollout_per_epoch=None
        )
        actor = SimpleNamespace(get_train_parallel_config=AsyncMock(return_value="parallel-config"))

        async def create_rollout_components(_args, *, capability, trainer_handles):
            events.append("rollout_start")
            for _ in range(rollout_turns):
                await asyncio.sleep(0)
            events.append("rollout_done")
            return components

        async def init_training_models(_args, *, handles):
            events.append("trainers_start")
            await asyncio.sleep(0)
            events.append("trainers_done")
            return actor, None

        monkeypatch.setattr(placement_group_module, "create_rollout_components", create_rollout_components)
        monkeypatch.setattr(placement_group_module, "init_training_models", init_training_models)
        monkeypatch.setattr(placement_group_module, "create_rollout_executor_handle", lambda *, capability: executor)
        monkeypatch.setattr(
            placement_group_module, "create_inference_controller_handle", lambda *, capability: controller
        )
        gate = AsyncMock(side_effect=lambda handle: events.append("executor_gate"))
        monkeypatch.setattr(placement_group_module, "wait_until_worker_not_initialized", gate)
        disposer = SimpleNamespace(added=[], add=lambda *items: disposer.added.extend(items))
        return events, components, actor, controller, disposer

    @staticmethod
    def _args(**overrides):
        defaults = dict(
            rollout_external=True,
            num_rollout=4,
            compile_warmup=True,
            start_rollout_id=0,
            trainer_controller_addrs=None,
        )
        return SimpleNamespace(**{**defaults, **overrides})

    async def test_external_engines_start_while_the_trainers_initialize(self, monkeypatch):
        events, components, actor, controller, disposer = self._install(monkeypatch)

        result = await placement_group_module.create_components(
            self._args(), capability=None, trainer_handles={"actor": actor}, disposer=disposer
        )

        assert result == (components, actor, None)
        assert events == [
            "executor_gate",
            "rollout_start",
            "trainers_start",
            "trainers_done",
            "rollout_done",
            "teachers",
            "attach",
        ]
        # once the executor's gate passes, every worker reaches the disposer before either side can fail
        assert disposer.added == [controller, components.rollout_executor, actor]

    @pytest.mark.parametrize(
        ("overrides", "hot_restart"),
        [
            ({"compile_warmup": False}, False),
            ({"rollout_external": False}, False),
            ({"num_rollout": None}, False),
            ({"trainer_controller_addrs": ["http://trainer:8000"]}, False),
            ({}, True),
        ],
    )
    async def test_otherwise_the_rollout_components_come_first_as_they_always_did(
        self, monkeypatch, overrides, hot_restart
    ):
        """A hot restart's takeover gate waits for idle trainers, which a concurrent init and warmup would never be."""
        events, components, actor, controller, disposer = self._install(monkeypatch, hot_restart=hot_restart)

        await placement_group_module.create_components(
            self._args(**overrides), capability=None, trainer_handles={}, disposer=disposer
        )

        # only a run that could overlap probes the workers; the others never touch them before the rollout side does
        gate = ["executor_gate"] if hot_restart else []
        assert events == gate + [
            "rollout_start",
            "rollout_done",
            "trainers_start",
            "trainers_done",
            "teachers",
            "attach",
        ]
        assert controller.is_initialized.await_count == (1 if hot_restart else 0)
        # the workers reach the disposer only once the rollout side has taken them
        assert disposer.added == [components.inference_controller, components.rollout_executor, None, actor]

    async def test_an_engine_failure_surfaces_while_the_trainers_still_initialize(self, monkeypatch):
        """A bad engine address must not stay hidden behind a ~20 min warmup."""
        events, *_, disposer = self._install(monkeypatch)
        started = asyncio.Event()

        async def init_training_models_forever(_args, *, handles):
            started.set()
            await asyncio.Event().wait()

        async def failing_rollout(_args, *, capability, trainer_handles):
            await started.wait()
            raise RuntimeError("no engine at that address")

        monkeypatch.setattr(placement_group_module, "init_training_models", init_training_models_forever)
        monkeypatch.setattr(placement_group_module, "create_rollout_components", failing_rollout)

        trainer = object()
        with pytest.raises(RuntimeError, match="no engine at that address"):
            await asyncio.wait_for(
                placement_group_module.create_components(
                    self._args(), capability=None, trainer_handles={"actor": trainer}, disposer=disposer
                ),
                timeout=5,
            )
        # the cancelled task leaves the trainers' remote init running: the disposer still reaches them
        assert trainer in disposer.added

    async def test_cancelling_the_driver_stops_both_sides(self, monkeypatch):
        """asyncio.wait does not cancel its tasks, so a stopped driver would leave them running under the disposer."""
        *_, disposer = self._install(monkeypatch)
        cancelled = []
        started = {"rollout": asyncio.Event(), "trainers": asyncio.Event()}

        def forever(name):
            async def run(*_args, **_kwargs):
                started[name].set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(name)
                    raise

            return run

        monkeypatch.setattr(placement_group_module, "init_training_models", forever("trainers"))
        monkeypatch.setattr(placement_group_module, "create_rollout_components", forever("rollout"))

        driver = asyncio.create_task(
            placement_group_module.create_components(
                self._args(), capability=None, trainer_handles={}, disposer=disposer
            )
        )
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), timeout=5)
        driver.cancel()
        with pytest.raises(asyncio.CancelledError):
            await driver

        assert sorted(cancelled) == ["rollout", "trainers"]


class TestNodeSortKeys:
    """A launcher that sets MILES_RAY_NODE_RANK on every node orders the bundles by it; IPs sort as before."""

    def test_node_ranks_sort_numerically_then_by_device(self):
        nodes = [(1, 7), (0, 3), (1, 0), (0, 0), (7, 2), (10, 1)]
        bundles = [(index, str(node), gpu) for index, (node, gpu) in enumerate(nodes)]
        ordered = sorted(bundles, key=placement_group_module.sort_key)
        assert [(int(node), gpu) for _, node, gpu in ordered] == [(0, 0), (0, 3), (1, 0), (1, 7), (7, 2), (10, 1)]

    def test_ips_sort_by_address_then_by_device(self):
        bundles = [(0, "10.0.0.9", 1), (1, "10.0.0.2", 0), (2, "10.0.0.9", 0)]
        ordered = sorted(bundles, key=placement_group_module.sort_key)
        assert [bundle[1:] for bundle in ordered] == [("10.0.0.2", 0), ("10.0.0.9", 0), ("10.0.0.9", 1)]

    def test_node_ranks_or_ips_identify_the_nodes(self):
        nodes = [("10.0.0.9", "1"), ("10.0.0.2", "0"), ("10.0.0.9", "1")]
        assert placement_group_module._node_sort_keys(nodes) == {"10.0.0.9": "1", "10.0.0.2": "0"}
        nodes = [("10.0.0.9", None), ("10.0.0.2", None)]
        assert placement_group_module._node_sort_keys(nodes) == {"10.0.0.9": "10.0.0.9", "10.0.0.2": "10.0.0.2"}

    def test_a_node_rank_on_some_nodes_only_is_refused(self):
        with pytest.raises(RuntimeError, match="on every Ray node, got \\{'10.0.0.9': \\{None\\}\\}"):
            placement_group_module._node_sort_keys([("10.0.0.1", "0"), ("10.0.0.9", None), ("10.0.0.3", "1")])

    def test_two_nodes_with_one_rank_are_refused(self):
        """Equal node keys would sort the two hosts' bundles by GPU id alone, interleaving their devices."""
        with pytest.raises(RuntimeError, match="gives several Ray nodes one rank"):
            placement_group_module._node_sort_keys([("10.0.0.1", "1"), ("10.0.0.2", "1")])

    @pytest.mark.parametrize("rank", ["host-1", "-1", "3 ", ""])
    def test_a_node_rank_that_is_not_a_non_negative_integer_is_refused(self, rank):
        with pytest.raises(RuntimeError, match="must be one non-negative integer on every Ray node"):
            placement_group_module._node_sort_keys([("10.0.0.1", "0"), ("10.0.0.2", rank)])


class TestCoordinatedWeightUpdate:
    @staticmethod
    def _args(**overrides):
        defaults = dict(
            update_weight_transfer_mode="tpu-sync",
            debug_train_only=False,
            debug_rollout_only=False,
            log_inference_engine_weight_checksums=False,
            ci_test=False,
        )
        defaults.update(overrides)
        return resolve_parse_boundary_configs(Namespace(**{**parser_defaults(), **defaults}))

    @staticmethod
    def _info(cell_ids=("cell-0", "cell-1")):
        engines = [SimpleNamespace(get_weight_version=AsyncMock(return_value="4")) for _ in cell_ids]
        return UpdatableEngines(
            rollout_engines=engines,
            engine_gpu_counts=[2] * len(cell_ids),
            engine_gpu_offsets=[2 * i for i in range(len(cell_ids))],
            engine_cell_ids=list(cell_ids),
            snapshot_cell_id_to_hashes={cid: f"h-{cid}" for cid in cell_ids},
        )

    @staticmethod
    def _staged_output(*, version: int = 4, skip_d2h: bool = False) -> WeightUpdateOutput:
        return WeightUpdateOutput(
            weight_version=version,
            failed_cell_ids=(),
            debug_trainer_load_state_timestamp=42.5,
            debug_weight_update_id=f"upd-{version}",
            staged_weights=StagedWeights(
                manifest=(("model.layers.0.weight", (4, 8), "bfloat16"),),
                num_trainer_ranks=2,
                skip_d2h=skip_d2h,
            ),
        )

    async def test_mode_and_coordinator_presence_must_match(self) -> None:
        from miles.ray.placement_group import update_weights

        with pytest.raises(RuntimeError, match="requires a TpuSyncCoordinator"):
            await update_weights(self._args(), MagicMock(), MagicMock(), MagicMock())
        with pytest.raises(ValueError, match="only be passed"):
            await update_weights(
                self._args(update_weight_transfer_mode="broadcast"),
                MagicMock(),
                MagicMock(),
                MagicMock(),
                tpu_sync_coordinator=MagicMock(),
            )

    async def test_blocking_update_commits_once_and_emits_result_event(self, tmp_path) -> None:
        from miles.ray.placement_group import update_weights

        events: list[str] = []
        info = self._info()
        info.rollout_engines[0].get_weight_version = AsyncMock(return_value="0")

        main_logger = EventLogger(
            log_dir=tmp_path, file_name="main.jsonl", source=SimpleProcessIdentity(component="main")
        )
        tc_logger = EventLogger(
            log_dir=tmp_path,
            file_name="trainer_controller_actor.jsonl",
            source=TrainerControllerProcessIdentity(trainer_id="actor", model_id=None),
        )

        async def _log_result(**kw):
            events.append("log_result")
            set_event_logger(tc_logger)
            try:
                await TrainerController.log_weight_update_result(actor, **kw)
            finally:
                set_event_logger(main_logger)

        actor = MagicMock()
        actor.stage_weights = AsyncMock(
            side_effect=lambda **_kw: events.append("stage") or self._staged_output(version=4)
        )
        actor.release_staged_weights = AsyncMock(side_effect=lambda **_kw: events.append("release"))
        actor.log_weight_update_result = AsyncMock(side_effect=_log_result)

        published_metrics = (("tpu_sync/d2h_net_s", 1.25), ("tpu_sync/engine_install_s", 0.5))
        coordinator = MagicMock()
        coordinator.controller_address = "10.0.0.1:5000"
        coordinator.publish = AsyncMock(
            side_effect=lambda *_a, **_kw: events.append("publish")
            or WeightUpdateOutput(weight_version=4, failed_cell_ids=("cell-0",), metrics=published_metrics)
        )

        inference = MagicMock()
        inference.start_update_weights = AsyncMock(side_effect=lambda **_kw: events.append("start") or info)
        inference.end_update_weights = AsyncMock(side_effect=lambda **_kw: events.append("end") or [])
        inference.abort_update_weights = AsyncMock()

        executor = MagicMock()
        executor.set_weight_version = AsyncMock(side_effect=lambda v, **_kw: events.append(f"exec_ver:{v}"))

        set_event_logger(main_logger)
        try:
            await update_weights(
                self._args(ci_test=True),
                actor,
                executor,
                inference,
                rollout_id=3,
                tpu_sync_coordinator=coordinator,
            )
            [event] = [e for e in read_events(tmp_path) if isinstance(e, WeightUpdateResultEvent)]
        finally:
            set_event_logger(None)

        assert events == ["start", "stage", "publish", "release", "log_result", "end", "exec_ver:4"]
        assert 0.0 < coordinator.publish.await_args.kwargs["timeout_s"] <= 600.0
        actor.release_staged_weights.assert_awaited_once_with(metrics=dict(published_metrics))
        assert isinstance(event.source, TrainerControllerProcessIdentity)
        assert event.source.trainer_id == "actor"
        assert event.candidate_version == 4
        assert event.published_version == 4
        assert event.updated_cell_ids == ["cell-1"]
        assert event.failed_cell_ids == ["cell-0"]
        assert event.debug_weight_update_id == "upd-4"
        assert event.debug_trainer_load_state_timestamp == 42.5
        inference.abort_update_weights.assert_not_awaited()

    async def test_all_cells_failed_aborts_without_committing_or_logging_event(self, tmp_path) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info()
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output()),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            publish=AsyncMock(return_value=WeightUpdateOutput(weight_version=4, failed_cell_ids=("cell-0", "cell-1"))),
        )
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(),
            abort_update_weights=AsyncMock(),
        )
        executor = MagicMock(set_weight_version=AsyncMock())

        set_event_logger(EventLogger(log_dir=tmp_path, source=SimpleProcessIdentity(component="main")))
        try:
            with pytest.raises(NonRetryableError, match="No inference cell received"):
                await update_weights(
                    self._args(), actor, executor, inference, rollout_id=3, tpu_sync_coordinator=coordinator
                )
            assert [e for e in read_events(tmp_path) if isinstance(e, WeightUpdateResultEvent)] == []
        finally:
            set_event_logger(None)

        actor.release_staged_weights.assert_awaited_once()
        actor.log_weight_update_result.assert_not_awaited()
        inference.abort_update_weights.assert_awaited_once()
        inference.end_update_weights.assert_not_awaited()
        executor.set_weight_version.assert_not_awaited()

    async def test_publish_timeout_releases_weights_and_preserves_primary_error_on_cleanup_failure(self) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info()
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output()),
            release_staged_weights=AsyncMock(side_effect=RuntimeError("unbind boom")),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            publish=AsyncMock(side_effect=TimeoutError("transfer timed out")),
        )
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            abort_update_weights=AsyncMock(),
        )

        with pytest.raises(TimeoutError, match="transfer timed out") as exc_info:
            await update_weights(self._args(), actor, MagicMock(), inference, tpu_sync_coordinator=coordinator)

        assert any("unbind boom" in note for note in exc_info.value.__notes__)
        actor.release_staged_weights.assert_awaited_once_with(metrics=None)
        inference.abort_update_weights.assert_awaited_once()

    async def test_missing_stage_metadata_aborts_without_publishing(self) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info()
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=WeightUpdateOutput(weight_version=None, failed_cell_ids=())),
            release_staged_weights=AsyncMock(),
        )
        coordinator = MagicMock(controller_address="10.0.0.1:5000", publish=AsyncMock())
        inference = MagicMock(start_update_weights=AsyncMock(return_value=info), abort_update_weights=AsyncMock())

        with pytest.raises(RuntimeError, match="both a candidate weight version and StagedWeights"):
            await update_weights(self._args(), actor, MagicMock(), inference, tpu_sync_coordinator=coordinator)

        coordinator.publish.assert_not_awaited()
        actor.release_staged_weights.assert_not_awaited()
        inference.abort_update_weights.assert_awaited_once()

    async def test_replay_export_does_not_consume_publish_timeout_budget(self, tmp_path) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info()

        async def _slow_export(_rollout_id: int, path: str) -> None:
            await asyncio.sleep(0.12)
            os.makedirs(path, exist_ok=True)

        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output()),
            export_hf=AsyncMock(side_effect=_slow_export),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            publish=AsyncMock(return_value=WeightUpdateOutput(weight_version=4, failed_cell_ids=())),
        )
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(return_value=[]),
            abort_update_weights=AsyncMock(),
        )
        executor = MagicMock(set_weight_version=AsyncMock())

        await update_weights(
            self._args(update_weights_timeout=0.08, check_weight_update_replay_dir=str(tmp_path)),
            actor,
            executor,
            inference,
            rollout_id=3,
            tpu_sync_coordinator=coordinator,
        )

        actor.export_hf.assert_awaited_once()
        timeout_s = coordinator.publish.await_args.kwargs["timeout_s"]
        assert 0.04 <= timeout_s <= 0.08

    async def test_two_coordinated_updates_pass_real_event_analyzer(self, tmp_path) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info()
        main_logger = EventLogger(
            log_dir=tmp_path, file_name="main.jsonl", source=SimpleProcessIdentity(component="main")
        )
        tc_logger = EventLogger(
            log_dir=tmp_path,
            file_name="trainer_controller_actor.jsonl",
            source=TrainerControllerProcessIdentity(trainer_id="actor", model_id=None),
        )
        versions = iter((1, 2))
        current_version = 0

        def _stage(**_kw):
            nonlocal current_version
            current_version = next(versions)
            return self._staged_output(version=current_version)

        async def _log_result(**kw):
            set_event_logger(tc_logger)
            try:
                await TrainerController.log_weight_update_result(actor, **kw)
            finally:
                set_event_logger(main_logger)

        def _end_update(**_kw):
            return [
                (
                    SimpleNamespace(cell_id=cid, workers_hash=info.snapshot_cell_id_to_hashes[cid]),
                    {
                        "success": True,
                        "ranks": [
                            {"parallelism_info": [{"rank": 0}], "checksums": {"w": f"sha-v{current_version}"}},
                        ],
                    },
                )
                for cid in info.engine_cell_ids
            ]

        actor = MagicMock(
            stage_weights=AsyncMock(side_effect=_stage),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(side_effect=_log_result),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            publish=AsyncMock(
                side_effect=lambda *_a, weight_version, **_kw: WeightUpdateOutput(
                    weight_version=weight_version, failed_cell_ids=()
                )
            ),
        )
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(side_effect=_end_update),
            abort_update_weights=AsyncMock(),
        )
        executor = MagicMock(set_weight_version=AsyncMock())

        args = self._args(log_inference_engine_weight_checksums=True, start_rollout_id=0)
        set_event_logger(main_logger)
        try:
            await update_weights(
                args,
                actor,
                executor,
                inference,
                rollout_id=None,
                tpu_sync_coordinator=coordinator,
            )
            await asyncio.sleep(0.002)
            await update_weights(
                args,
                actor,
                executor,
                inference,
                rollout_id=0,
                tpu_sync_coordinator=coordinator,
            )
        finally:
            set_event_logger(None)

        logged = read_events(tmp_path)
        result_events = [e for e in logged if isinstance(e, WeightUpdateResultEvent)]
        assert len(result_events) == 2
        assert all(isinstance(e.source, TrainerControllerProcessIdentity) for e in result_events)
        assert len(settled_published_updates(logged)) == 1
        assert run_analysis(tmp_path) == []

    @pytest.mark.parametrize("in_flight", [True, False])
    async def test_cancelled_publish_skips_release_and_abort_only_while_in_flight(self, in_flight: bool) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info()
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output()),
            release_staged_weights=AsyncMock(),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            in_flight=in_flight,
            publish=AsyncMock(side_effect=asyncio.CancelledError()),
        )
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            abort_update_weights=AsyncMock(),
        )

        with pytest.raises(asyncio.CancelledError):
            await update_weights(self._args(), actor, MagicMock(), inference, tpu_sync_coordinator=coordinator)

        if in_flight:
            actor.release_staged_weights.assert_not_awaited()
            inference.abort_update_weights.assert_not_awaited()
        else:
            actor.release_staged_weights.assert_awaited_once_with(metrics=None)
            inference.abort_update_weights.assert_awaited_once()

    async def test_ci_test_verify_engine_version_timeout_aborts_update(self) -> None:
        from miles.ray.placement_group import update_weights

        info = self._info(cell_ids=("cell-0",))

        async def _hang() -> str:
            await asyncio.Event().wait()
            return "4"

        info.rollout_engines[0].get_weight_version = _hang
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output(version=4)),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            in_flight=False,
            publish=AsyncMock(return_value=WeightUpdateOutput(weight_version=4, failed_cell_ids=())),
        )
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(),
            abort_update_weights=AsyncMock(),
        )

        args = self._args(ci_test=True, update_weight_engine_request_timeout=0.05)
        with pytest.raises(TimeoutError, match="timed out after 0.05s verifying weight version 4"):
            await update_weights(args, actor, MagicMock(), inference, rollout_id=0, tpu_sync_coordinator=coordinator)

        actor.release_staged_weights.assert_awaited_once()
        actor.log_weight_update_result.assert_not_awaited()
        inference.abort_update_weights.assert_awaited_once()
        inference.end_update_weights.assert_not_awaited()

    async def test_overlapped_update_skips_release_and_duplicate_version_notify(self) -> None:
        from miles.ray.placement_group import finish_coordinated_weight_update, start_coordinated_weight_update

        info = self._info()
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output(version=2, skip_d2h=True)),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coordinator = MagicMock()
        coordinator.controller_address = "10.0.0.1:5000"
        coordinator.can_overlap.return_value = True
        coordinator.publish = AsyncMock(return_value=WeightUpdateOutput(weight_version=2, failed_cell_ids=()))
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(return_value=[]),
            abort_update_weights=AsyncMock(),
        )
        executor = MagicMock(set_weight_version=AsyncMock())

        pending = await start_coordinated_weight_update(
            self._args(), actor, inference, coordinator=coordinator, rollout_id=0, allow_overlap=True
        )
        assert actor.stage_weights.await_args.kwargs["d2h_and_unbind"] is True

        await finish_coordinated_weight_update(
            self._args(),
            actor,
            executor,
            inference,
            coordinator=coordinator,
            pending=pending,
            notify_rollout_version=False,
        )
        actor.release_staged_weights.assert_not_awaited()
        executor.set_weight_version.assert_not_awaited()
        actor.log_weight_update_result.assert_awaited_once()
        inference.end_update_weights.assert_awaited_once()

    async def test_start_coordinated_passes_false_when_coordinator_cannot_overlap(self) -> None:
        from miles.ray.placement_group import start_coordinated_weight_update

        info = self._info()
        actor = MagicMock(stage_weights=AsyncMock(return_value=self._staged_output(version=1, skip_d2h=False)))
        coordinator = MagicMock()
        coordinator.controller_address = "10.0.0.1:5000"
        coordinator.can_overlap.return_value = False
        inference = MagicMock(start_update_weights=AsyncMock(return_value=info), abort_update_weights=AsyncMock())

        pending = await start_coordinated_weight_update(
            self._args(), actor, inference, coordinator=coordinator, rollout_id=0, allow_overlap=True
        )
        assert actor.stage_weights.await_args.kwargs["d2h_and_unbind"] is False
        assert pending.staged_weights.skip_d2h is False

    @pytest.mark.parametrize("tracking_raises", [False, True])
    @pytest.mark.parametrize(
        ("rollout_id", "use_train_step", "expected_step"),
        [(0, False, 1), (1, False, 2), (5, True, 12)],
    )
    async def test_overlapped_update_logs_publish_metrics_after_commit(
        self, monkeypatch, tracking_raises: bool, rollout_id: int, use_train_step: bool, expected_step: int
    ) -> None:
        from miles.ray import placement_group as pg_mod

        info = self._info()
        events: list[str] = []

        async def _end_update(*_a, **_kw):
            events.append("commit")
            return []

        logged: list[tuple[dict, str]] = []

        def _fake_log(_args, metrics, *, step_key: str) -> None:
            events.append("log")
            logged.append((dict(metrics), step_key))
            if tracking_raises:
                raise RuntimeError("wandb unavailable")

        monkeypatch.setattr(pg_mod.tracking, "log", _fake_log)
        publish_metrics = (
            ("tpu_sync/pause_s", 0.2),
            ("tpu_sync/d2h_net_s", 1.5),
            ("tpu_sync/engine_install_s", 3.1),
            ("tpu_sync/rollout_paused_wall_s", 3.4),
        )
        actor = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output(version=2, skip_d2h=True)),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coordinator = MagicMock(
            controller_address="10.0.0.1:5000",
            in_flight=False,
            publish=AsyncMock(
                return_value=WeightUpdateOutput(weight_version=2, failed_cell_ids=(), metrics=publish_metrics)
            ),
        )
        coordinator.can_overlap.return_value = True
        inference = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(side_effect=_end_update),
            abort_update_weights=AsyncMock(),
        )

        args = self._args(
            wandb_always_use_train_step=use_train_step,
            rollout_batch_size=4,
            n_samples_per_prompt=2,
            global_batch_size=4,
        )
        pending = await pg_mod.start_coordinated_weight_update(
            args, actor, inference, coordinator=coordinator, rollout_id=rollout_id, allow_overlap=True
        )
        version = await pg_mod.finish_coordinated_weight_update(
            args,
            actor,
            MagicMock(set_weight_version=AsyncMock()),
            inference,
            coordinator=coordinator,
            pending=pending,
            notify_rollout_version=False,
        )
        assert version == 2
        assert events == ["commit", "log"]
        # The trainer drains staging metrics on the next rollout. Step 0 belongs to the startup sync.
        assert logged == [(dict(publish_metrics) | {"rollout/step": expected_step}, "rollout/step")]
        inference.abort_update_weights.assert_not_awaited()

    async def test_overlapped_update_does_not_log_metrics_on_commit_failure_or_blocking(self, monkeypatch) -> None:
        from miles.ray import placement_group as pg_mod

        log_mock = MagicMock()
        monkeypatch.setattr(pg_mod.tracking, "log", log_mock)
        info = self._info()
        publish_metrics = (("tpu_sync/pause_s", 0.2), ("tpu_sync/rollout_paused_wall_s", 3.4))

        # 1. Blocking (skip_d2h=False) forwards metrics via release_staged_weights, not driver tracking.log.
        actor_blk = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output(version=1, skip_d2h=False)),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coord_blk = MagicMock(
            controller_address="10.0.0.1:5000",
            in_flight=False,
            publish=AsyncMock(
                return_value=WeightUpdateOutput(weight_version=1, failed_cell_ids=(), metrics=publish_metrics)
            ),
        )
        coord_blk.can_overlap.return_value = False
        inf_blk = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(return_value=[]),
            abort_update_weights=AsyncMock(),
        )
        await pg_mod.update_weights(
            self._args(),
            actor_blk,
            MagicMock(set_weight_version=AsyncMock()),
            inf_blk,
            rollout_id=0,
            tpu_sync_coordinator=coord_blk,
        )
        log_mock.assert_not_called()

        # 2. Overlapped commit failure must not emit driver metrics.
        actor_ov = MagicMock(
            stage_weights=AsyncMock(return_value=self._staged_output(version=2, skip_d2h=True)),
            release_staged_weights=AsyncMock(),
            log_weight_update_result=AsyncMock(),
        )
        coord_ov = MagicMock(
            controller_address="10.0.0.1:5000",
            in_flight=False,
            publish=AsyncMock(
                return_value=WeightUpdateOutput(weight_version=2, failed_cell_ids=(), metrics=publish_metrics)
            ),
        )
        coord_ov.can_overlap.return_value = True
        inf_ov = MagicMock(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(side_effect=RuntimeError("commit failed")),
            abort_update_weights=AsyncMock(),
        )
        pending = await pg_mod.start_coordinated_weight_update(
            self._args(), actor_ov, inf_ov, coordinator=coord_ov, rollout_id=1, allow_overlap=True
        )
        with pytest.raises(RuntimeError, match="commit failed"):
            await pg_mod.finish_coordinated_weight_update(
                self._args(),
                actor_ov,
                MagicMock(set_weight_version=AsyncMock()),
                inf_ov,
                coordinator=coord_ov,
                pending=pending,
                notify_rollout_version=False,
            )
        log_mock.assert_not_called()
