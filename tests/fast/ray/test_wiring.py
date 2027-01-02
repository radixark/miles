from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from megatron.training import arguments as megatron_arguments
from tests.fast.fixtures.args_fixtures import parse_megatron_test_config
from tests.fast.source_scan import REPO_ROOT

from miles.ray import wiring
from miles.ray.placement_group import PlacementGroupInfo, validate_ray_mooncake_store_layout
from miles.ray.specs.train import TrainerSpec
from miles.utils.object_store_config import mooncake_trainer_segment_env
from miles.utils.workers import ray_worker_manager
from miles.utils.workers.backend_capability import factory
from miles.utils.workers.backend_capability.ray import RayBackendCapability
from miles.utils.workers.types import ClusterBackend, WorkerCommBackend


async def _resolved(events: list[object], event: object) -> None:
    events.append(event)


class TestLaunchWorkerManager:
    def test_a_ray_run_launches_the_ray_worker_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The Ray path is the one every existing run takes, and it must be untouched."""
        launched: list[Any] = []
        monkeypatch.setattr(wiring, "compute_specs", lambda args: ["spec"])
        monkeypatch.setattr(
            factory,
            "launch_ray_worker_manager",
            lambda args, specs, *, worker_env, report_process_ends: launched.append((args, specs)),
        )

        args = SimpleNamespace(cluster_backend=ClusterBackend.RAY.value)
        wiring.launch_worker_manager(args)

        assert launched == [(args, ["spec"])]

    def test_a_kubernetes_run_launches_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Under Kubernetes the pods already exist, so launching actors would double the run."""
        monkeypatch.setattr(wiring, "compute_specs", lambda args: [])
        monkeypatch.setattr(factory, "launch_ray_worker_manager", _refuse_ray)

        assert wiring.launch_worker_manager(SimpleNamespace(cluster_backend=ClusterBackend.KUBERNETES.value)) is None


class TestShutdownWorkerManager:
    async def test_a_ray_run_shuts_down_and_kills_its_own_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The driver must release the exact manager it launched instead of sweeping processes by name."""
        events: list[object] = []
        manager = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: _resolved(events, "shutdown")))
        monkeypatch.setattr(ray_worker_manager.ray, "kill", lambda handle: events.append(("kill", handle)))

        await wiring.shutdown_worker_manager(_launched_on_ray(monkeypatch, manager))

        assert events == ["shutdown", ("kill", manager)]

    async def test_a_kubernetes_run_has_no_ray_manager_to_shut_down(self) -> None:
        """The shared driver cleanup remains a no-op when Kubernetes owns worker lifecycles."""
        await wiring.shutdown_worker_manager(None)

    async def test_a_failed_graceful_shutdown_still_kills_the_ray_manager(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A graceful shutdown failure propagates after Ray forcibly reclaims the same manager."""
        error = RuntimeError("graceful shutdown failed")

        async def fail_shutdown() -> None:
            raise error

        manager = SimpleNamespace(shutdown=SimpleNamespace(remote=fail_shutdown))
        killed: list[object] = []
        monkeypatch.setattr(ray_worker_manager.ray, "kill", killed.append)

        with pytest.raises(RuntimeError) as exc_info:
            await wiring.shutdown_worker_manager(_launched_on_ray(monkeypatch, manager))

        assert exc_info.value is error
        assert killed == [manager]

    @pytest.mark.parametrize(
        "script",
        sorted(path for path in REPO_ROOT.glob("train*.py") if "init_orchestration_script" in path.read_text()),
        ids=lambda path: path.name,
    )
    def test_every_finite_driver_hands_its_teardown_to_a_disposer(self, script: Path) -> None:
        """A driver that releases on its last line instead leaks the manager and the run's tracking on a raise."""
        calls = {
            ast.unparse(node)
            for node in ast.walk(ast.parse(script.read_text(), filename=str(script)))
            if isinstance(node, ast.Call)
        }
        entered = sorted(call for call in calls if call.startswith("asyncio.run("))

        assert "init_orchestration_script(startup_info, disposer=disposer)" in calls
        assert len(entered) == 1
        assert (
            re.fullmatch(r"asyncio\.run\(with_disposer\(\w+, parse_orchestrator_startup_info\(\)\)\)", entered[0])
            is not None
        )


class TestComputeBackendCapability:
    def test_a_ray_run_is_answered_from_the_worker_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The manager was launched by the driver's own first line; the capability only looks it up."""
        monkeypatch.setattr(factory, "launch_ray_worker_manager", _refuse_ray)
        monkeypatch.setattr(factory.RayWorkerManager, "get_handle", staticmethod(lambda: object()))

        args = parse_megatron_test_config("--cluster-backend", ClusterBackend.RAY.value)

        assert isinstance(wiring.compute_backend_capability(args), RayBackendCapability)

    def test_a_kubernetes_run_is_answered_by_observing_the_namespace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Under Kubernetes nothing was launched, so the capability is what observes the pods instead."""
        stub = stub_kubernetes_capability(monkeypatch)

        args = parse_megatron_test_config("--cluster-backend", ClusterBackend.KUBERNETES.value)

        assert wiring.compute_backend_capability(args) is stub.capability
        assert stub.specs_computed_from == [args]

    def test_the_driver_is_only_reached_when_a_ray_run_needs_its_placement_groups(self) -> None:
        """placement_group reaches the Ray worker manager for the capability, so a top-level import back would deadlock
        both."""
        from miles.ray import placement_group

        assert placement_group.create_placement_groups is not None
        assert "create_placement_groups" not in vars(wiring)
        assert "create_placement_groups" not in vars(ray_worker_manager)


class TestTheWireTheWorkerManagerIsLaunchedWith:
    @pytest.mark.parametrize("resolved", ["ray", "rpc"])
    def test_the_resolved_wire_reaches_the_worker_manager(
        self, monkeypatch: pytest.MonkeyPatch, resolved: str
    ) -> None:
        """The flag only means anything if the wire validation resolved reaches the manager it starts."""
        from miles.ray import placement_group

        launched: list[WorkerCommBackend] = []
        monkeypatch.setattr(placement_group, "create_placement_groups", lambda args: {})
        monkeypatch.setattr(
            ray_worker_manager.RayWorkerManager,
            "launch",
            staticmethod(
                lambda args, specs, pgs, *, comm_backend, worker_env, report_process_ends: launched.append(
                    comm_backend
                )
            ),
        )

        args = SimpleNamespace(cluster_backend=ClusterBackend.RAY.value, worker_comm_backend=resolved)
        ray_worker_manager.launch_ray_worker_manager(args, [])

        assert launched == [WorkerCommBackend(resolved)]


class TestValidateRayMooncakeStoreLayout:
    @pytest.fixture(autouse=True)
    def _stub_device_arch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Megatron's TP>1 validator probes cuda:0 unless get_device_arch_version is stubbed on CPU runners.
        monkeypatch.setattr(megatron_arguments, "get_device_arch_version", lambda: 10)

    @staticmethod
    def _pgs(gpu_ids: list[int], *, masks: list[str] | None = None) -> dict[str, PlacementGroupInfo]:
        return {
            "actor": PlacementGroupInfo(
                pg="pg-sentinel",
                pg_reordered_bundle_indices=list(range(len(gpu_ids))),
                pg_reordered_gpu_ids=gpu_ids,
                pg_reordered_node_env=(
                    [{"CUDA_VISIBLE_DEVICES": mask} for mask in masks] if masks else [{} for _ in gpu_ids]
                ),
            )
        }

    @staticmethod
    def _trainer_specs(args: Any) -> list[TrainerSpec]:
        return [TrainerSpec.create(config) for config in TrainerSpec.slice_configs(args)]

    @staticmethod
    def _all_args(*, replica_num: int, extra: tuple[str, ...] = ()) -> Any:
        return parse_megatron_test_config(
            "--cluster-backend",
            "ray",
            "--object-store-backend",
            "mooncake",
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "1024",
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "8",
            "--tensor-model-parallel-size",
            "8",
            "--num-attention-heads",
            "8",
            "--mooncake-replica-num",
            str(replica_num),
            *extra,
        )

    @staticmethod
    def _split_trainer_args(*, replica_num: int) -> Any:
        return parse_megatron_test_config(
            "--cluster-backend",
            "ray",
            "--worker-comm-backend",
            "rpc",
            "--deploy-component",
            "trainer",
            "--run-uuid",
            "0123456789abcdef",
            "--object-store-backend",
            "mooncake",
            "--mooncake-store-init-kwargs",
            '{"master_server_address": "10.0.0.1:50051"}',
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "1024",
            "--actor-num-nodes",
            "1",
            "--actor-num-gpus-per-node",
            "8",
            "--tensor-model-parallel-size",
            "8",
            "--num-attention-heads",
            "8",
            "--mooncake-replica-num",
            str(replica_num),
        )

    def test_uneven_node_ip_sorted_pack_layout_raises_required_replicas(self) -> None:
        """A 4+8+8 PACK split puts two LOCAL_RANK=0 segments inside cell 0, so two replicas can both die with cell 0."""
        pgs = self._pgs([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7])
        under_replicated = self._all_args(replica_num=2)

        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            validate_ray_mooncake_store_layout(under_replicated, specs=self._trainer_specs(under_replicated), pgs=pgs)

        replicated = self._all_args(replica_num=3)
        assert validate_ray_mooncake_store_layout(replicated, specs=self._trainer_specs(replicated), pgs=pgs) == (
            3,
            2,
        )

    def test_cuda_visible_devices_masked_nodes_use_local_gpu_id(self) -> None:
        """Nodes with CUDA_VISIBLE_DEVICES=4,5,6,7 still contribute LOCAL_RANK=0 on GPU 4, and heterogeneous masks count per-node LOCAL_RANK=0."""
        two_4gpu_args = parse_megatron_test_config(
            "--cluster-backend",
            "ray",
            "--object-store-backend",
            "mooncake",
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "1024",
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "4",
            "--tensor-model-parallel-size",
            "4",
            "--num-attention-heads",
            "4",
            "--mooncake-replica-num",
            "2",
        )
        # Both nodes expose physical GPUs 4..7 via CUDA_VISIBLE_DEVICES=4,5,6,7 -> local_gpu_ids 0..3 each.
        masked_pgs = self._pgs([4, 5, 6, 7, 4, 5, 6, 7], masks=["4,5,6,7"] * 8)
        assert validate_ray_mooncake_store_layout(
            two_4gpu_args, specs=self._trainer_specs(two_4gpu_args), pgs=masked_pgs
        ) == (2, 1)

        # Three nodes with [0,1] (CVD=0,1), [2,3] (CVD=2,3), [0,1,2,3] (CVD=0,1,2,3): cell 0 holds 2 LOCAL_RANK=0 segments!
        hetero_pgs = self._pgs([0, 1, 2, 3, 0, 1, 2, 3], masks=["0,1"] * 2 + ["2,3"] * 2 + ["0,1,2,3"] * 4)
        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            validate_ray_mooncake_store_layout(two_4gpu_args, specs=self._trainer_specs(two_4gpu_args), pgs=hetero_pgs)

    def test_trainer_mask_overrides_node_visibility_only_for_trainer_slots(self) -> None:
        args = self._all_args(
            replica_num=2, extra=("--train-env-vars", '{"CUDA_VISIBLE_DEVICES":"4,5,6,7,8,9,10,11"}')
        )
        # Each trainer's GPU 4 maps to LOCAL_RANK 0. Rollout GPU 12 is outside that mask.
        pgs = self._pgs(list(range(4, 12)) * 2 + [12])
        assert validate_ray_mooncake_store_layout(args, specs=self._trainer_specs(args), pgs=pgs) == (2, 1)

    def test_only_positive_capacity_nodes_supply_segments(self) -> None:
        pgs = self._pgs(list(range(8)) * 2)
        pgs["actor"].pg_reordered_node_env[0]["MOONCAKE_GLOBAL_SEGMENT_SIZE"] = "0"
        args = self._all_args(replica_num=2)
        with pytest.raises(AssertionError, match="1 segment"):
            validate_ray_mooncake_store_layout(args, specs=self._trainer_specs(args), pgs=pgs)

        worker_env = {"MOONCAKE_GLOBAL_SEGMENT_SIZE": "1gb"}
        assert validate_ray_mooncake_store_layout(
            args, specs=self._trainer_specs(args), pgs=pgs, worker_env=worker_env
        ) == (2, 1)

        explicit = self._all_args(
            replica_num=2, extra=("--mooncake-store-init-kwargs", '{"global_segment_size":"1gb"}')
        )
        assert validate_ray_mooncake_store_layout(explicit, specs=self._trainer_specs(explicit), pgs=pgs) == (2, 1)

        client = self._split_trainer_args(replica_num=2).model_copy(
            update={"train_env_vars": {"MOONCAKE_GLOBAL_SEGMENT_SIZE": "0"}}
        )
        assert validate_ray_mooncake_store_layout(
            client, specs=self._trainer_specs(client), pgs=self._pgs(list(range(8))), worker_env=worker_env
        ) == (0, 0)

    def test_partially_occupied_node_missing_local_rank_zero_is_refused(self) -> None:
        """On unmasked nodes only GPU 0 gets LOCAL_RANK=0, so a second node starting at GPU 4 leaves only one segment."""
        args = parse_megatron_test_config(
            "--cluster-backend",
            "ray",
            "--object-store-backend",
            "mooncake",
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "1024",
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "4",
            "--tensor-model-parallel-size",
            "4",
            "--num-attention-heads",
            "4",
            "--mooncake-replica-num",
            "2",
        )
        pgs = self._pgs([0, 1, 2, 3, 4, 5, 6, 7])

        with pytest.raises(AssertionError, match="leaves no store segment outside a lost trainer cell"):
            validate_ray_mooncake_store_layout(args, specs=self._trainer_specs(args), pgs=pgs)

    def test_split_trainer_allows_one_local_segment_and_exports_bounds_to_worker_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Split trainers skip the local total check, enforce per-cell replicas, and pass their bounds to TrainerController."""
        from miles.ray import placement_group

        two_replicas = self._split_trainer_args(replica_num=2)
        specs = self._trainer_specs(two_replicas)
        one_node_pgs = self._pgs([0, 1, 2, 3, 4, 5, 6, 7])

        assert validate_ray_mooncake_store_layout(two_replicas, specs=specs, pgs=one_node_pgs) == (1, 1)

        captured_env: list[dict[str, str] | None] = []
        monkeypatch.setattr(wiring, "compute_specs", lambda _args: specs)
        monkeypatch.setattr(placement_group, "create_placement_groups", lambda _args: one_node_pgs)
        monkeypatch.setattr(
            ray_worker_manager.RayWorkerManager,
            "launch",
            staticmethod(
                lambda _a, _s, _p, *, comm_backend, worker_env, report_process_ends: captured_env.append(worker_env)
            ),
        )
        wiring.launch_worker_manager(two_replicas, worker_env={"EXISTING": "1"}, report_process_ends=False)
        assert captured_env == [
            {"EXISTING": "1", **mooncake_trainer_segment_env(total_segments=1, max_segments_per_cell=1)}
        ]

        two_segments_in_one_cell = self._pgs([0, 1, 2, 3, 0, 1, 2, 3])
        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            validate_ray_mooncake_store_layout(two_replicas, specs=specs, pgs=two_segments_in_one_cell)

        three_replicas = self._split_trainer_args(replica_num=3)
        assert validate_ray_mooncake_store_layout(
            three_replicas, specs=self._trainer_specs(three_replicas), pgs=two_segments_in_one_cell
        ) == (2, 2)

    def test_ray_object_store_and_non_train_ft_skip_mooncake_layout_check(self) -> None:
        """Ray's object store does not depend on trainer segments, and runs without train FT do not survive cell loss."""
        ray_store_args = parse_megatron_test_config(
            "--cluster-backend",
            "ray",
            "--object-store-backend",
            "ray",
            "--use-fault-tolerance",
            "--ft-components",
            "train",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "1024",
            "--actor-num-nodes",
            "1",
            "--actor-num-gpus-per-node",
            "4",
            "--tensor-model-parallel-size",
            "4",
            "--num-attention-heads",
            "4",
        )
        assert (
            validate_ray_mooncake_store_layout(
                ray_store_args, specs=self._trainer_specs(ray_store_args), pgs=self._pgs([0, 1, 2, 3])
            )
            is None
        )

        no_train_ft_args = parse_megatron_test_config(
            "--cluster-backend",
            "ray",
            "--object-store-backend",
            "mooncake",
            "--actor-num-nodes",
            "1",
            "--actor-num-gpus-per-node",
            "4",
            "--tensor-model-parallel-size",
            "4",
            "--num-attention-heads",
            "4",
        )
        assert (
            validate_ray_mooncake_store_layout(
                no_train_ft_args, specs=self._trainer_specs(no_train_ft_args), pgs=self._pgs([0, 1, 2, 3])
            )
            is None
        )

    def test_launch_ray_worker_manager_rejects_bad_layout_before_launching_workers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Realized placement validation must abort before RayWorkerManager spawns any actors."""
        from miles.ray import placement_group

        args = self._all_args(replica_num=2)
        specs = self._trainer_specs(args)
        bad_pgs = self._pgs([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7])
        launched: list[object] = []

        monkeypatch.setattr(wiring, "compute_specs", lambda _args: specs)
        monkeypatch.setattr(placement_group, "create_placement_groups", lambda _args: bad_pgs)
        monkeypatch.setattr(
            ray_worker_manager.RayWorkerManager,
            "launch",
            staticmethod(lambda *a, **kw: launched.append((a, kw))),
        )

        with pytest.raises(AssertionError, match="--mooncake-replica-num 3 or more"):
            wiring.launch_worker_manager(args, worker_env=None, report_process_ends=False)

        assert launched == []


@dataclass
class KubernetesCapabilityStub:
    capability: object
    specs_computed_from: list[Any] = field(default_factory=list)


def stub_kubernetes_capability(monkeypatch: pytest.MonkeyPatch) -> KubernetesCapabilityStub:
    stub = KubernetesCapabilityStub(capability=object())

    monkeypatch.setattr(wiring, "compute_specs", lambda args: stub.specs_computed_from.append(args) or [])
    monkeypatch.setattr(factory, "compute_helm_backend_capability", lambda **kwargs: stub.capability)
    monkeypatch.setattr(factory, "launch_ray_worker_manager", _refuse_ray)

    return stub


def _refuse_ray(args: Any, specs: list[Any], **_: Any) -> None:
    raise AssertionError("the Kubernetes path must not launch Ray workers")


def _launched_on_ray(monkeypatch: pytest.MonkeyPatch, handle: Any) -> factory.LaunchedWorkerManager:
    monkeypatch.setattr(wiring, "compute_specs", lambda args: [])
    monkeypatch.setattr(factory, "launch_ray_worker_manager", lambda args, specs, **_: handle)
    launched = wiring.launch_worker_manager(SimpleNamespace(cluster_backend=ClusterBackend.RAY.value))
    assert launched is not None
    return launched
