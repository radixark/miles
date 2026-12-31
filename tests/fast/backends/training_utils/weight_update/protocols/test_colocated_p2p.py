from miles.backends.training_utils.weight_update.hf_weight_iterator import HfNameRoute
from miles.backends.training_utils.weight_update.protocols.colocated_p2p import (
    UpdateWeightFromColocatedP2P,
    assign_colocated_rollout_engine_ranks,
)
from miles.backends.training_utils.weight_update.protocols.utils.rollout_engine_rank_assignment import (
    RolloutEngineRankAssignment,
)


def test_each_trainer_rank_serves_the_engine_rank_on_its_own_gpu():
    """A pull copies out of this GPU's memory, so a trainer rank paired with an engine rank on another GPU cannot
    serve it; a placeholder slot between engines serves nothing."""
    engine_gpu_counts, engine_gpu_offsets = [2, 4], [0, 3]

    assignments = [
        assign_colocated_rollout_engine_ranks(
            trainer_rank=trainer_rank, engine_gpu_counts=engine_gpu_counts, engine_gpu_offsets=engine_gpu_offsets
        )
        for trainer_rank in range(7)
    ]

    assert assignments == [
        [RolloutEngineRankAssignment(rollout_engine_rank=0, rollout_engine_indices=(0,))],
        [RolloutEngineRankAssignment(rollout_engine_rank=1, rollout_engine_indices=(0,))],
        [],
        *[[RolloutEngineRankAssignment(rollout_engine_rank=rank, rollout_engine_indices=(1,))] for rank in range(4)],
    ]


def test_iteration_options_passes_the_route_except_on_export_rounds():
    """An HF export needs every rank to see every expert bucket, so routing is omitted while exporting."""
    protocol = object.__new__(UpdateWeightFromColocatedP2P)
    route = HfNameRoute(hf_names_by_rank=(frozenset({"w"}),))
    protocol._hf_name_route = route

    assert protocol.iteration_options(None, exporting=False) == {"route": route}
    assert protocol.iteration_options(None, exporting=True) == {}
