from tests.fast.fixtures.capability_fixtures import FakeBackendCapability

from miles.ray.specs.train import TrainerSpec
from miles.utils.args.runtime import TrainerConfig
from miles.utils.workers.worker_spec import WorkerCtorContext


class TestTrainerWorkerContext:
    def test_world_size_uses_the_runtime_cell_without_deployment_scaling(self) -> None:
        """A trainer joins its runtime cell without recomputing a deployment-wide size."""
        args = TrainerConfig.model_construct(trainer_role="critic")
        context = WorkerCtorContext(
            args=args,
            cell_index=3,
            worker_in_cell_index=1,
            num_workers_per_cell=2,
            gpu_ids=[0],
            capability=FakeBackendCapability(),
        )
        spec = TrainerSpec.model_construct()

        kwargs = spec.ctor_kwargs(context)

        assert kwargs["world_size"] == 2
        assert kwargs["rank"] == 1
        assert kwargs["cell_index"] == 3
        assert kwargs["local_rank"] == 0

    def test_local_rank_comes_from_the_contexts_device_id(self) -> None:
        """Per-node local_rank is forwarded from ctx.gpu_ids (or None when unassigned)."""
        args = TrainerConfig.model_construct(trainer_role="actor")
        spec = TrainerSpec.model_construct()

        with_gpu = WorkerCtorContext(
            args=args,
            cell_index=0,
            worker_in_cell_index=9,
            num_workers_per_cell=16,
            gpu_ids=[1],
            capability=FakeBackendCapability(),
        )
        without_gpu = WorkerCtorContext(
            args=args,
            cell_index=0,
            worker_in_cell_index=2,
            num_workers_per_cell=4,
            gpu_ids=[],
            capability=FakeBackendCapability(),
        )

        assert spec.ctor_kwargs(with_gpu)["local_rank"] == 1
        assert spec.ctor_kwargs(without_gpu)["local_rank"] is None
