import json
from typing import Any

import pytest
from tests.fast.charts.utils import (
    NAMESPACE,
    RUN_RELEASE_NAME,
    named_object,
    render_run,
    render_run_error,
    requires_helm,
    with_object_names,
)

from miles.utils.external_utils.command_utils.helm_backend.launcher.values.helm_values_types import (
    _PLATFORM_OWNED_ENV_VARS,
)
from miles.utils.workers.env_vars import (
    BASE_GPU_ID_ENV_VAR,
    CELL_INDEX_ENV_VAR,
    HOSTED_LAYOUT_ENV_VAR,
    NAMESPACE_ENV_VAR,
    PLATFORM_IDENTITY_ENV_VARS,
    POD_INDEX_ENV_VAR,
    POD_IP_ENV_VAR,
    RELEASE_ENV_VAR,
    SUBPROCESS_INDEX_ENV_VAR,
)

TRAINER = {
    "name": "trainer",
    "replicas": 1,
    "size": 2,
    "command": ["python"],
    "resources": {"limits": {"nvidia.com/gpu": 2}},
    "hostedLayout": "{}",
}
HOSTING_TRAINER = ("--set-json", f"run.trainerEngines={json.dumps(with_object_names([TRAINER]))}")


def _trainer_container() -> dict[str, Any]:
    workload = named_object(render_run(*HOSTING_TRAINER), "LeaderWorkerSet", "myrun-miles-run-trainer")
    return workload["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]


@requires_helm
class TestTheVariablesThePlatformOwns:
    @pytest.mark.parametrize(
        "name",
        [
            CELL_INDEX_ENV_VAR,
            POD_INDEX_ENV_VAR,
            POD_IP_ENV_VAR,
            BASE_GPU_ID_ENV_VAR,
            HOSTED_LAYOUT_ENV_VAR,
            NAMESPACE_ENV_VAR,
            RELEASE_ENV_VAR,
        ],
    )
    @pytest.mark.parametrize("section", ["infra", "run"])
    def test_the_schema_refuses_one_in_a_values_environment(self, section: str, name: str):
        """Kubernetes keeps the last entry of a name, and these render first, so a values entry wins silently."""
        error = render_run_error("--set", f"{section}.env.{name}=anything")

        assert name in error

    def test_the_release_and_namespace_a_pod_is_told_are_the_ones_it_runs_in(self):
        """They are how a pod selects its own workers, so an entry pointing elsewhere reaches someone else's run."""
        env = {entry["name"]: entry.get("value") for entry in _trainer_container()["env"]}

        assert env[NAMESPACE_ENV_VAR] == NAMESPACE
        assert env[RELEASE_ENV_VAR] == RUN_RELEASE_NAME


class TestTheTwoListsOfPlatformVariables:
    def test_the_reserved_names_and_the_identity_a_worker_reports_differ_only_where_meant_to(self):
        """Two hand-kept lists of platform variables drift apart quietly, so the difference is what to state."""
        reserved = set(_PLATFORM_OWNED_ENV_VARS)
        identity = set(PLATFORM_IDENTITY_ENV_VARS)

        assert reserved - identity == {
            "PYTHONPATH",
            BASE_GPU_ID_ENV_VAR,
            HOSTED_LAYOUT_ENV_VAR,
            NAMESPACE_ENV_VAR,
            RELEASE_ENV_VAR,
            POD_IP_ENV_VAR,
        }
        assert identity - reserved == {SUBPROCESS_INDEX_ENV_VAR}


@requires_helm
class TestTheNamesTheChartWritesAreTheNamesTheSchemaReserves:
    def test_a_pool_pod_that_hosts_engines_is_given_the_reserved_names_and_nothing_else_of_its_own(self):
        """Reserving a name is only worth something if the list covers every name the chart writes itself."""
        reserved_for_this_pod = set(_PLATFORM_OWNED_ENV_VARS) - {BASE_GPU_ID_ENV_VAR}
        assert {entry["name"] for entry in _trainer_container()["env"]} == reserved_for_this_pod
