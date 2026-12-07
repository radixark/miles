import pytest
from tests.fast.ray.specs.test_train import (
    _controller_context,
    _controller_providers,
    _make_args,
    specs_trainer_controller,
)

from miles.utils.object_store_config import mooncake_trainer_segment_env


class TestTrainerControllerDeploymentIdentity:
    def test_the_identity_records_the_declared_trainer_id(self) -> None:
        """A split trainer controller must identify which trainer entry it serves."""
        capability = _controller_providers()
        spec = specs_trainer_controller(_make_args(use_critic=True))[1]

        identity = spec.ctor_kwargs(_controller_context(spec, capability))["deployment_identity"]

        assert identity.trainer_id == "critic"

    def test_the_identity_records_mooncake_replicas_and_segment_bounds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A split primary verifies its rollout-data replication and total segments against every trainer."""
        for key, value in mooncake_trainer_segment_env(total_segments=4, max_segments_per_cell=2).items():
            monkeypatch.setenv(key, value)
        capability = _controller_providers()
        spec = specs_trainer_controller(
            _make_args(
                object_store_backend="mooncake",
                deploy_component="trainer",
                ft_components=["train"],
                mooncake_replica_num=3,
            )
        )[0]

        identity = spec.ctor_kwargs(_controller_context(spec, capability))["deployment_identity"]

        assert identity.mooncake_replica_num == 3
        assert identity.mooncake_total_segments == 4
        assert identity.mooncake_max_segments_per_cell == 2

        non_ft_spec = specs_trainer_controller(
            _make_args(
                object_store_backend="mooncake", deploy_component="trainer", ft_components=[], mooncake_replica_num=2
            )
        )[0]
        non_ft_identity = non_ft_spec.ctor_kwargs(_controller_context(non_ft_spec, capability))["deployment_identity"]
        assert non_ft_identity.mooncake_replica_num == 2
        assert non_ft_identity.mooncake_total_segments is None
        assert non_ft_identity.mooncake_max_segments_per_cell is None

    def test_ray_object_store_leaves_mooncake_identity_fields_unset(self) -> None:
        """Ray object store ignores mooncake_replica_num even when set to 0."""
        capability = _controller_providers()
        spec = specs_trainer_controller(_make_args(object_store_backend="ray", mooncake_replica_num=0))[0]

        identity = spec.ctor_kwargs(_controller_context(spec, capability))["deployment_identity"]

        assert identity.mooncake_replica_num is None
        assert identity.mooncake_total_segments is None
        assert identity.mooncake_max_segments_per_cell is None
