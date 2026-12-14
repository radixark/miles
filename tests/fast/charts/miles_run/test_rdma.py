import json
from typing import Any

from tests.fast.charts.utils import objects_of_kind, render_run, requires_helm, with_object_names

RDMA_RESOURCE = "rdma/hca_shared_devices_a"

ENGINE = {
    "name": "engine",
    "command": ["python", "-m", "miles.utils.workers.process_supervisor"],
    "resources": {"limits": {"nvidia.com/gpu": 4}},
}

ROUTER = {"name": "router", "command": ["python", "-m", "miles.utils.workers.process_supervisor"]}


def _limits_of_pools(*args: str) -> dict[str, dict[str, Any]]:
    rendered = render_run(
        "--set-json", f"run.inferenceEngines={json.dumps(with_object_names([ENGINE, ROUTER]))}", *args
    )
    limits = {}
    for pool in objects_of_kind(rendered, "LeaderWorkerSet"):
        [container] = pool["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"]
        limits[pool["metadata"]["labels"]["app.kubernetes.io/component"]] = container["resources"].get("limits", {})
    return limits


@requires_helm
class TestPoolPodsAskForTheRdmaDevices:
    def test_a_pod_that_holds_gpus_asks_for_the_resource_the_cluster_names(self):
        """Without the device plugin's resource a pod has no /dev/infiniband, and an RDMA weight transfer cannot start."""
        limits = _limits_of_pools("--set", f"infra.rdmaResource={RDMA_RESOURCE}")

        assert limits["engine"] == {"nvidia.com/gpu": "4", RDMA_RESOURCE: "1"}

    def test_a_pod_without_gpus_does_not(self):
        """Only the pods that load weights transfer them."""
        limits = _limits_of_pools("--set", f"infra.rdmaResource={RDMA_RESOURCE}")

        assert limits["router"] == {}

    def test_a_cluster_that_names_no_resource_gets_the_limits_it_had(self):
        """An empty name is the default, and it has to leave every pod as it was."""
        assert _limits_of_pools()["engine"] == {"nvidia.com/gpu": "4"}
