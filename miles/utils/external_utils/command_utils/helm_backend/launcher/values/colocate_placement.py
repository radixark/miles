from __future__ import annotations

from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.external_utils.colocate_pairing.config import PairingConfig
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.colocate import pairing_config
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.hosted import (
    HostedEngines,
    compute_hosted_engines,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
    INFERENCE_ENGINES_SECTION,
    SECTION_OF_CATEGORY,
    LaunchPlan,
)
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.types import KubernetesColocateMode
from miles.utils.workers.worker_spec import BaseSpec, NamedHostAndPorts


class ColocatePlacement(FrozenStrictBaseModel):
    """Where a run's colocated engines go. Only the field of the run's colocate mode is set, and neither is when no
    engine is colocated."""

    hosted_engines: HostedEngines | None = None
    pairing: PairingConfig | None = None

    def hosts_in_trainer_pods(self, pool_id: str) -> bool:
        return self.hosted_engines is not None and pool_id in self.hosted_engines.pool_ids

    def engines_hosted_by(self, pool_id: str) -> HostedEngines | None:
        if self.hosted_engines is None or pool_id != self.hosted_engines.trainer_pool_id:
            return None
        return self.hosted_engines

    def is_sub_node(self, pool_id: str) -> bool:
        """Whether the pool's pods are pinned to a node to use only some of its gpus."""
        if self.pairing is None:
            return False
        return any(
            pool.layout.num_gpus_per_inference_pod < pool.layout.num_gpus_per_node
            for pool in self.pairing.inference_pools
            if pool.pool_id == pool_id
        )


def compute_colocate_placement(
    specs: list[BaseSpec],
    plan: LaunchPlan,
    *,
    scaling: ScalingConfig,
    addresses: dict[str, dict[str, NamedHostAndPorts]],
) -> ColocatePlacement:
    if not any(SECTION_OF_CATEGORY[spec.category] == INFERENCE_ENGINES_SECTION for spec in specs):
        return ColocatePlacement()
    match plan.colocate_mode:
        case None:
            return ColocatePlacement()
        case KubernetesColocateMode.SAME_POD:
            return ColocatePlacement(
                hosted_engines=compute_hosted_engines(specs, plan, scaling=scaling, addresses=addresses)
            )
        case KubernetesColocateMode.PAIRING:
            return ColocatePlacement(pairing=pairing_config(specs, plan, scaling=scaling))
