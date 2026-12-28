from __future__ import annotations

import json
from typing import Any

import pytest
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.values.utils import (
    LAYOUT,
    build_values_as_launched,
    engine,
    trainer,
)

from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import LaunchPlan
from miles.utils.workers.serving.utils import split_worker_argv
from miles.utils.workers.types import KubernetesColocateMode
from miles.utils.workers.worker_spec import BaseSpec

COLOCATED = LAYOUT.model_copy(update={"colocate_mode": KubernetesColocateMode.SAME_POD, "all_args": {"seed": 1234}})
HOSTED_POD_MODULE = "miles.utils.workers.serving.hosted_pod"


def _run(specs: list[BaseSpec], plan: LaunchPlan = COLOCATED) -> dict[str, Any]:
    return build_values_as_launched(specs, plan).as_values()["run"]


def _pod_config(trainer_entry: dict[str, Any]) -> dict[str, Any]:
    command = trainer_entry["command"]
    return json.loads(command[command.index("--config") + 1])


class TestTheTrainerPodCommand:
    def test_the_trainer_pod_starts_the_entry_that_hosts_the_engines_around_one_served_trainer(self):
        """That entry starts every trainer rank itself, so a supervisor of its own would start them twice."""
        (entry,) = _run([engine(num_cells=2, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=16)])[
            "trainerEngines"
        ]

        command = entry["command"]
        assert command[1:3] == ["-m", HOSTED_POD_MODULE]
        assert "miles.utils.workers.process_supervisor" not in command
        assert command[command.index("--") + 2 :][:2] == ["-m", "miles.utils.workers.serving.serve"]
        assert _pod_config(entry)["all_args"] == {"seed": 1234}

    def test_the_prepare_command_is_handed_to_that_entry_instead_of_a_shell_around_it(self):
        """A shell wrapper would run prepare and then exec only the trainer, leaving the engines unstarted."""
        plan = COLOCATED.model_copy(update={"prepare_cmd": {"trainer": "cp -r /a /b"}})

        (entry,) = _run([engine(num_cells=2, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=16)], plan)[
            "trainerEngines"
        ]

        assert entry["command"][0] != "bash"
        own_argv, _ = split_worker_argv(entry["command"])
        assert own_argv[own_argv.index("--prepare-script") + 1] == "cp -r /a /b"

    def test_a_hosted_engine_gets_the_thread_default_a_pool_of_its_own_would_have_had(self):
        """It inherits the trainer container's OMP_NUM_THREADS, which was sized for a trainer rank."""
        specs = [engine(num_cells=2, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=16)]

        (defaulted,) = _run(specs)["trainerEngines"]
        (chosen,) = _run(specs, COLOCATED.model_copy(update={"env": {"OMP_NUM_THREADS": "3"}}))["trainerEngines"]

        assert set(_pod_config(defaulted)["env_of_pool"]["inference-engine-0-0"]) == {"OMP_NUM_THREADS"}
        assert _pod_config(chosen)["env_of_pool"]["inference-engine-0-0"] == {}


class TestWhichPoolsAreHosted:
    def test_a_pool_past_the_trainers_gpus_keeps_pods_of_its_own(self):
        """Only the engines that share the trainer's cards lack cards of their own to ask Kubernetes for."""
        run = _run(
            [
                engine(num_cells=2, gpus_per_engine=8),
                engine(num_cells=1, gpus_per_engine=8, name="inference-engine-0-1", gpu_offset=16),
                trainer(num_cells=1, gpus_per_cell=16),
            ]
        )

        assert [entry["name"] for entry in run["inferenceEngines"]] == ["inference-engine-0-1"]
        assert [pool["pool_id"] for pool in json.loads(run["trainerEngines"][0]["hostedLayout"])["pools"]] == [
            "inference-engine-0-0"
        ]

    def test_an_engine_wider_than_a_trainer_pod_must_be_declared_multi_node(self):
        """The orchestrator and the pod read the same args, so the launcher cannot split the engine for them."""
        specs = [engine(num_cells=1, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=4)]

        with pytest.raises(AssertionError, match="--num-gpus-per-node 4"):
            _run(specs)

    def test_a_launch_that_carries_no_args_is_refused(self):
        """The pod builds each engine's command from them, and without them it would start no engine at all."""
        specs = [engine(num_cells=2, gpus_per_engine=8), trainer(num_cells=1, gpus_per_cell=16)]

        with pytest.raises(AssertionError, match="the run's args"):
            _run(specs, COLOCATED.model_copy(update={"all_args": {}}))
