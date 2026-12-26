from __future__ import annotations

from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.external_utils.colocate_pairing.config import InferencePool, PairingConfig, PairingLayout
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
    INFERENCE_ENGINES_SECTION,
    SECTION_OF_CATEGORY,
    TRAINER_ENGINES_SECTION,
    LaunchPlan,
)
from miles.utils.workers.worker_spec import BaseSpec


def pairing_config(specs: list[BaseSpec], plan: LaunchPlan, *, scaling: ScalingConfig) -> PairingConfig:
    inference_specs = [spec for spec in specs if SECTION_OF_CATEGORY[spec.category] == INFERENCE_ENGINES_SECTION]
    trainer_specs = [spec for spec in specs if SECTION_OF_CATEGORY[spec.category] == TRAINER_ENGINES_SECTION]
    assert len(trainer_specs) == 1, (
        f"colocate pins inference pools onto one trainer pool's nodes, but this run has {len(trainer_specs)} "
        f"trainer pools; which one an inference pool belongs beside would be undefined"
    )

    trainer = trainer_specs[0]
    trainer_scheduling = trainer.scheduling(scaling)
    trainer_total_gpus = trainer_scheduling.num_cells * trainer_scheduling.gpus_per_cell()
    colocated_inference_specs = [
        spec for spec in inference_specs if spec.scheduling(scaling).pg_slot_offset < trainer_total_gpus
    ]
    assert colocated_inference_specs, (
        f"colocate puts inference pools on the trainer's gpus, but every pool of "
        f"{[spec.name for spec in inference_specs]} "
        f"starts past the trainer's {trainer_total_gpus} gpus, so the run would install a pairing controller "
        f"with nothing to pair"
    )

    pairing_layouts = [
        (inference.name, _compute_pairing_layout(inference=inference, trainer=trainer, scaling=scaling))
        for inference in colocated_inference_specs
    ]

    return PairingConfig(
        namespace=plan.namespace,
        release=plan.release,
        trainer_pool_id=trainer.name,
        inference_pools=[
            InferencePool(pool_id=pool_id, layout=pairing_layout) for pool_id, pairing_layout in pairing_layouts
        ],
    )


def _compute_pairing_layout(*, inference: BaseSpec, trainer: BaseSpec, scaling: ScalingConfig) -> PairingLayout:
    inference_scheduling = inference.scheduling(scaling)
    trainer_scheduling = trainer.scheduling(scaling)
    _assert_colocate_supported(
        # the run's --num-gpus-per-node: the trainer's own count is only the cards its ranks use
        num_gpus_per_node=inference_scheduling.num_gpus_per_node,
        trainer_num_gpus_per_node=trainer_scheduling.num_gpus_per_node,
        gpus_per_inference_pod=inference_scheduling.gpus_per_pod(),
        gpus_per_trainer_pod=trainer_scheduling.gpus_per_pod(),
    )
    return PairingLayout(
        num_inference_cells=inference_scheduling.num_cells,
        num_trainer_cells=trainer_scheduling.num_cells,
        num_pods_per_inference_cell=inference_scheduling.pods_per_cell(),
        num_pods_per_trainer_cell=trainer_scheduling.pods_per_cell(),
        num_gpus_per_node=trainer_scheduling.num_gpus_per_node,
        num_gpus_per_inference_pod=inference_scheduling.gpus_per_pod(),
        gpu_offset=inference_scheduling.pg_slot_offset,
    )


def _assert_colocate_supported(
    *, num_gpus_per_node: int, trainer_num_gpus_per_node: int, gpus_per_inference_pod: int, gpus_per_trainer_pod: int
) -> None:
    assert gpus_per_inference_pod <= num_gpus_per_node, (
        f"An inference pod holding {gpus_per_inference_pod} of a node's {num_gpus_per_node} gpus reaches past the "
        f"node it is pinned to; colocate gives it the trainer's node, not a share of the next one as well"
    )
    assert gpus_per_trainer_pod == num_gpus_per_node, (
        f"A trainer pod holding {gpus_per_trainer_pod} of a node's {num_gpus_per_node} gpus is a sub-node pod, which "
        f"the pairing colocate mode does not support: the device plugin picks its cards at runtime, so a computed card index is the "
        f"trainer pod's only when it holds every card, and the 0-gpu inference pod leaves the rest free to be given away"
        f"; if the nodes have fewer gpus than {num_gpus_per_node}, pass their count as --num-gpus-per-node"
    )
    # the pairing layout splits a gpu index into trainer pod and card by the trainer's count
    assert trainer_num_gpus_per_node == num_gpus_per_node, (
        f"The trainer places {trainer_num_gpus_per_node} gpus on each node (--actor-num-gpus-per-node) while the "
        f"run's nodes have {num_gpus_per_node} (--num-gpus-per-node); colocate pairs an engine with a trainer pod "
        f"and card by the node size, so the two must agree"
    )
