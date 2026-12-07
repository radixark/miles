from tests.fast.ray.specs.test_train import (
    _controller_context,
    _controller_providers,
    _make_args,
    specs_trainer_controller,
)


class TestTrainerControllerDeploymentIdentity:
    def test_the_identity_records_the_declared_trainer_id(self) -> None:
        """A split trainer controller must identify which trainer entry it serves."""
        capability = _controller_providers()
        spec = specs_trainer_controller(_make_args(use_critic=True))[1]

        identity = spec.ctor_kwargs(_controller_context(spec, capability))["deployment_identity"]

        assert identity.trainer_id == "critic"

    def test_the_identity_records_the_trainers_mooncake_replica_count(self) -> None:
        """A split primary verifies its rollout-data replication against the trainer's declared replica count."""
        capability = _controller_providers()
        spec = specs_trainer_controller(_make_args(mooncake_replica_num=3))[0]

        identity = spec.ctor_kwargs(_controller_context(spec, capability))["deployment_identity"]

        assert identity.mooncake_replica_num == 3
