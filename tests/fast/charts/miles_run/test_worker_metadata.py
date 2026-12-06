import json

import pytest
from tests.fast.charts.utils import RUN_RELEASE_NAME, named_object, render_run, requires_helm, with_object_names

from miles.utils.external_utils.command_utils.helm_backend.launcher.values.placeholders import POD_IP_PLACEHOLDER
from miles.utils.workers.env_vars import POD_IP_ENV_VAR


@requires_helm
class TestWorkerMetadataProjection:
    @pytest.mark.parametrize(
        "section,kind",
        [
            ("staticWorkers", "StatefulSet"),
            ("inferenceEngines", "LeaderWorkerSet"),
            ("trainerEngines", "LeaderWorkerSet"),
        ],
    )
    def test_each_pool_projects_its_exact_worker_metadata_through_the_downward_api(
        self, section: str, kind: str
    ) -> None:
        """Every worker receives the JSON annotation from its own pod template through the exact metadata environment key."""
        annotation = "miles.radixark.io/worker-metadata"
        metadata = json.dumps(
            {
                "workers_per_pod": 2,
                "pods_per_cell": 1,
                "gpu_slots_per_worker": 0 if section == "staticWorkers" else 1,
                "dynamic_pool": section != "staticWorkers",
                "worker_class": None,
                "port_infos": [],
                "static_meta": {"values": {"note": 'quoted "value"'}},
            }
        )
        pools = with_object_names(
            [{"name": "metadata-worker", "command": ["worker"], "annotations": {annotation: metadata}}]
        )
        objects = render_run("--set-json", f"run.{section}={json.dumps(pools)}")
        workload = named_object(objects, kind, f"{RUN_RELEASE_NAME}-miles-run-metadata-worker")
        template = (
            workload["spec"]["template"]
            if kind == "StatefulSet"
            else workload["spec"]["leaderWorkerTemplate"]["workerTemplate"]
        )
        environment = template["spec"]["containers"][0]["env"]

        assert template["metadata"]["annotations"][annotation] == metadata
        assert [item for item in environment if item["name"] == "MILES_WORKER_METADATA"] == [
            {
                "name": "MILES_WORKER_METADATA",
                "valueFrom": {"fieldRef": {"fieldPath": f"metadata.annotations['{annotation}']"}},
            }
        ]


@requires_helm
class TestPodAddressProjection:
    @pytest.mark.parametrize(
        "section,kind",
        [
            ("staticWorkers", "StatefulSet"),
            ("inferenceEngines", "LeaderWorkerSet"),
            ("trainerEngines", "LeaderWorkerSet"),
        ],
    )
    def test_the_variable_a_launched_command_names_its_address_by_is_the_pod_ip(self, section: str, kind: str) -> None:
        """Kubelet leaves an undefined $(NAME) in a command as is, and Mooncake would then advertise that text."""
        pools = with_object_names([{"name": "address-worker", "command": ["worker"]}])
        objects = render_run("--set-json", f"run.{section}={json.dumps(pools)}")
        workload = named_object(objects, kind, f"{RUN_RELEASE_NAME}-miles-run-address-worker")
        template = (
            workload["spec"]["template"]
            if kind == "StatefulSet"
            else workload["spec"]["leaderWorkerTemplate"]["workerTemplate"]
        )
        environment = template["spec"]["containers"][0]["env"]

        assert POD_IP_PLACEHOLDER == f"$({POD_IP_ENV_VAR})"
        assert [item for item in environment if item["name"] == POD_IP_ENV_VAR] == [
            {"name": POD_IP_ENV_VAR, "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}}
        ]
