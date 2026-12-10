import pydantic
import pytest
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.values.utils import (
    LAYOUT,
    SCALING,
    build_values_as_launched,
    engine,
    trainer,
)

from miles.utils.external_utils.command_utils.helm_backend.launcher.values.colocate import pairing_config
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import (
    INFERENCE_ENGINES_SECTION,
    TRAINER_ENGINES_SECTION,
)
from miles.utils.workers.worker_spec import BaseCommandSpec

COLOCATE_LAYOUT = LAYOUT.model_copy(update={"colocate": True})


def _disaggregated_engines(*, decode_offset: int) -> list[BaseCommandSpec]:
    return [
        engine(num_cells=2, gpus_per_engine=8, name="inference-engine-0-0", gpu_offset=0),
        engine(num_cells=2, gpus_per_engine=8, name="inference-engine-0-1", gpu_offset=decode_offset),
    ]


class TestTheValuesCarryAWholePairingConfig:
    @pytest.mark.parametrize("trainer_count", [0, 2])
    def test_a_colocated_run_requires_exactly_one_trainer_pool(self, trainer_count: int) -> None:
        """A colocated run rejects both missing and ambiguous trainer pools."""
        specs = [engine(), *(trainer() for _ in range(trainer_count))]

        with pytest.raises(AssertionError, match=rf"this run has {trainer_count} trainer pools"):
            pairing_config(specs, COLOCATE_LAYOUT, scaling=SCALING)

    def test_reads_the_pools_that_start_inside_the_trainer_off_their_gpu_offsets(self):
        """The gpu offset is what already decides who shares the trainer's cards, so nothing else declares it."""
        specs = [*_disaggregated_engines(decode_offset=16), trainer(num_cells=4, gpus_per_cell=8)]

        built = build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()["run"]

        assert built["colocate"] == {
            "namespace": "rl",
            "release": "r",
            "trainer_pool_id": "trainer-engine-actor",
            "inference_pools": [
                {
                    "pool_id": "inference-engine-0-0",
                    "layout": {
                        "num_inference_cells": 2,
                        "num_trainer_cells": 4,
                        "num_pods_per_inference_cell": 1,
                        "num_pods_per_trainer_cell": 1,
                        "num_gpus_per_node": 8,
                        "num_gpus_per_inference_pod": 8,
                        "gpu_offset": 0,
                    },
                },
                {
                    "pool_id": "inference-engine-0-1",
                    "layout": {
                        "num_inference_cells": 2,
                        "num_trainer_cells": 4,
                        "num_pods_per_inference_cell": 1,
                        "num_pods_per_trainer_cell": 1,
                        "num_gpus_per_node": 8,
                        "num_gpus_per_inference_pod": 8,
                        "gpu_offset": 16,
                    },
                },
            ],
        }

    def test_names_the_pools_by_the_pool_id_the_pods_are_labelled_with(self):
        """The controller identifies a pod by its miles pool label, so the config has to speak that value."""
        specs = [*_disaggregated_engines(decode_offset=16), trainer(num_cells=4, gpus_per_cell=8)]

        built = build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()["run"]

        assert built["colocate"]["trainer_pool_id"] == built["trainerEngines"][0]["poolId"]
        assert [pool["pool_id"] for pool in built["colocate"]["inference_pools"]] == [
            entry["poolId"] for entry in built["inferenceEngines"]
        ]

    def test_leaves_out_a_pool_placed_past_the_trainer_gpus(self):
        """A prefill pool_id on its own nodes needs no pairing, and gating it would strand it forever."""
        specs = [*_disaggregated_engines(decode_offset=32), trainer(num_cells=2, gpus_per_cell=8)]

        built = build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()["run"]

        assert [pool["pool_id"] for pool in built["colocate"]["inference_pools"]] == ["inference-engine-0-0"]

    def test_pairs_a_pool_that_leaves_trainer_gpus_to_themselves(self):
        """Half the trainer may run no engine at all, which is still a rank-for-rank pairing where it does."""
        specs = [engine(num_cells=2, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=32)]

        built = build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()["run"]

        assert [pool["pool_id"] for pool in built["colocate"]["inference_pools"]] == ["inference-engine-0-0"]

    def test_refuses_two_pools_whose_gpu_ranges_overlap(self):
        """Both would be pinned onto the same node, and one of them would find no gpus left to run on."""
        specs = [*_disaggregated_engines(decode_offset=8), trainer(num_cells=4, gpus_per_cell=8)]

        with pytest.raises(pydantic.ValidationError, match="both claim the trainer's gpu"):
            build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()

    def test_refuses_a_pool_starting_part_way_into_one_of_its_own_pods(self):
        """An 8-gpu engine starting at gpu 4 would want half of each of two nodes' worth of cards."""
        specs = [engine(num_cells=1, gpus_per_engine=8, gpu_offset=4), trainer(num_cells=4, gpus_per_cell=8)]

        with pytest.raises(pydantic.ValidationError, match="not a whole number of its own"):
            build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()

    def test_refuses_more_engine_cells_than_the_trainer_can_seat(self):
        """An engine rank on a gpu no trainer shares would receive nothing from a weight update."""
        specs = [engine(num_cells=8, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=32)]

        with pytest.raises(pydantic.ValidationError, match="do not fit"):
            build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()

    def test_rejects_a_trainer_pod_narrower_than_the_node_the_run_declares(self):
        """A 4-gpu trainer on a declared 8-gpu node: a 4-gpu slice is declared with --num-gpus-per-node 4."""
        specs = [engine(num_cells=1, gpus_per_engine=4), trainer(num_cells=1, gpus_per_cell=4)]

        with pytest.raises(AssertionError, match="share its node slice"):
            build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()

    def test_rejects_a_trainer_that_uses_part_of_the_node_the_run_declares(self):
        """A trainer placing 1 gpu per node of a declared 8-gpu node would leave engines no trainer pod to pair with."""
        one_card = trainer(num_cells=1, gpus_per_cell=1)
        one_card = one_card.model_copy(
            update={"fixed_scheduling": one_card.fixed_scheduling.model_copy(update={"num_gpus_per_node": 1})}
        )
        specs = [engine(num_cells=1, gpus_per_engine=1), one_card]

        with pytest.raises(AssertionError, match="share its node slice|places 1 gpus on each node"):
            build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()

    def test_rejects_a_trainer_that_counts_more_gpus_per_node_than_the_run_declares(self):
        """A whole-node trainer pod still pairs wrongly when the layout splits gpu indexes by the trainer's count."""
        four_card_node = engine(num_cells=2, gpus_per_engine=4)
        four_card_node = four_card_node.model_copy(
            update={"fixed_scheduling": four_card_node.fixed_scheduling.model_copy(update={"num_gpus_per_node": 4})}
        )
        specs = [four_card_node, trainer(num_cells=2, gpus_per_cell=4)]

        with pytest.raises(AssertionError, match=r"places 8 gpus on each node .* run's nodes have 4"):
            pairing_config(specs, COLOCATE_LAYOUT, scaling=SCALING)

    def test_places_one_engine_per_gpu_of_a_single_trainer_node(self):
        """The shape a user reaches for first: eight engines sharing the eight cards of one trainer node."""
        specs = [engine(num_cells=8, gpus_per_engine=1), trainer(num_cells=1, gpus_per_cell=8)]

        [pool] = build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()["run"]["colocate"][
            "inference_pools"
        ]

        assert pool["layout"]["num_inference_cells"] == 8
        assert pool["layout"]["num_gpus_per_inference_pod"] == 1
        assert pool["layout"]["num_gpus_per_node"] == 8

    def test_refuses_a_colocated_run_whose_engines_all_sit_past_the_trainer(self):
        """Installing a pairing controller with nothing to pair would leave every engine gated forever."""
        specs = [engine(num_cells=1, gpus_per_engine=8, gpu_offset=32), trainer(num_cells=4, gpus_per_cell=8)]

        with pytest.raises(AssertionError, match="nothing to pair"):
            build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()

    def test_leaves_out_the_pairing_when_this_deployment_seats_no_engine(self):
        """Replaying saved rollouts asks for --colocate with no local inference pool, and there is nothing to pair."""
        specs = [trainer(num_cells=4, gpus_per_cell=8)]

        assert "colocate" not in build_values_as_launched(specs, COLOCATE_LAYOUT, scaling=SCALING).as_values()["run"]

    def test_leaves_a_run_that_does_not_colocate_without_the_section(self):
        """A disaggregated run must not gain a pairing controller with pod write rights."""
        specs = [*_disaggregated_engines(decode_offset=16), trainer(num_cells=4, gpus_per_cell=8)]

        assert "colocate" not in build_values_as_launched(specs, LAYOUT, scaling=SCALING).as_values()["run"]


class TestTheCommandsHandTheTrainerCardsOver:
    _DEVICES_MODULE = "miles.utils.external_utils.colocate_pairing.devices"

    def _commands(self, plan) -> tuple[list[str], list[str]]:
        specs = [engine(num_cells=2, gpus_per_engine=1), trainer(num_cells=1, gpus_per_cell=2)]
        specs[1] = specs[1].model_copy(
            update={"fixed_scheduling": specs[1].fixed_scheduling.model_copy(update={"num_gpus_per_node": 2})}
        )
        specs[0] = specs[0].model_copy(
            update={"fixed_scheduling": specs[0].fixed_scheduling.model_copy(update={"num_gpus_per_node": 2})}
        )
        run = build_values_as_launched(specs, plan, scaling=SCALING).as_values()["run"]
        return run[TRAINER_ENGINES_SECTION][0]["command"], run[INFERENCE_ENGINES_SECTION][0]["command"]

    def test_the_trainer_publishes_its_cards_and_each_engine_attaches_to_them(self):
        """A 2-gpu trainer pod may hold any 2 cards of an 8-gpu machine; its engines must open exactly those."""
        trainer_command, engine_command = self._commands(COLOCATE_LAYOUT)

        assert f"-m {self._DEVICES_MODULE} publish -- " in " ".join(trainer_command)
        assert engine_command[1:5] == ["-m", self._DEVICES_MODULE, "attach", "--"]

    def test_a_run_that_does_not_colocate_runs_its_commands_bare(self):
        """Nothing pairs the pods, so an engine waiting for a trainer's cards would wait forever."""
        trainer_command, engine_command = self._commands(LAYOUT)

        assert self._DEVICES_MODULE not in " ".join([*trainer_command, *engine_command])
