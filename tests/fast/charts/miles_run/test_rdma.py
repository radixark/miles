import json
from typing import Any

from tests.fast.charts.utils import (
    objects_of_kind,
    pod_spec_of,
    render_run,
    render_run_error,
    requires_helm,
    sole_container_of,
    with_object_names,
)

RDMA_RESOURCE = "rdma/hca_shared_devices_a"
RDMA_CLAIM_TEMPLATE = "default-rdma"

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


@requires_helm
class TestDraRdmaAndGpuPodExtras:
    def _render_pools(self, *args: str):
        return render_run(
            "--set-json", f"run.inferenceEngines={json.dumps(with_object_names([ENGINE, ROUTER]))}", *args
        )

    def test_dra_rdma_claim_attaches_only_to_gpu_pools(self):
        """DRA-backed clusters (e.g. GKE DRANET) claim RDMA devices via resourceClaims on GPU pods only."""
        rendered = self._render_pools("--set", f"infra.rdmaResourceClaimTemplate={RDMA_CLAIM_TEMPLATE}")
        by_comp = {
            pool["metadata"]["labels"]["app.kubernetes.io/component"]: pool["spec"]["leaderWorkerTemplate"][
                "workerTemplate"
            ]["spec"]
            for pool in objects_of_kind(rendered, "LeaderWorkerSet")
        }

        assert by_comp["engine"]["resourceClaims"] == [
            {"name": "rdma", "resourceClaimTemplateName": RDMA_CLAIM_TEMPLATE}
        ]
        assert by_comp["engine"]["containers"][0]["resources"]["claims"] == [{"name": "rdma"}]
        assert "resourceClaims" not in by_comp["router"]
        assert "claims" not in by_comp["router"]["containers"][0]["resources"]

    def test_rejects_setting_both_device_plugin_and_dra_rdma(self):
        """Setting both rdmaResource and rdmaResourceClaimTemplate must fail schema and template validation."""
        args = (
            "--set",
            f"infra.rdmaResource={RDMA_RESOURCE}",
            "--set",
            f"infra.rdmaResourceClaimTemplate={RDMA_CLAIM_TEMPLATE}",
        )
        schema_error = render_run_error(*args)
        assert "rdmaResourceClaimTemplate" in schema_error

        template_error = render_run_error("--skip-schema-validation", *args)
        assert "mutually exclusive" in template_error

    def test_explicit_zero_gpu_pool_is_not_treated_as_a_gpu_pod(self):
        """An ungated pool with nvidia.com/gpu: 0 must not receive DRA claims, GPU image, or GPU extras."""
        zero_gpu = {
            "name": "zero-gpu",
            "command": ["python", "-m", "miles.utils.workers.process_supervisor"],
            "resources": {"limits": {"nvidia.com/gpu": 0}},
        }
        rendered = render_run(
            "--set-json",
            f"run.inferenceEngines={json.dumps(with_object_names([zero_gpu]))}",
            "--set",
            f"infra.rdmaResourceClaimTemplate={RDMA_CLAIM_TEMPLATE}",
            "--set-json",
            'infra.gpuCapabilities=["IPC_LOCK"]',
            "--set",
            "infra.cpuImage.repository=registry.local/miles-cpu",
            "--set",
            "infra.cpuImage.tag=slim-v1",
        )
        [pool] = objects_of_kind(rendered, "LeaderWorkerSet")
        spec = pool["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
        assert "resourceClaims" not in spec
        assert "securityContext" not in spec["containers"][0]
        assert spec["containers"][0]["image"] == "registry.local/miles-cpu:slim-v1"

    def test_colocate_pairing_and_uninstall_use_cpu_image_and_omit_gpu_only_mounts(self):
        """Colocate-pairing Deployment and uninstall Job must use cpuImage and have no dangling gpuOnly mounts."""
        import yaml

        colocate = {
            "namespace": "rl",
            "release": "myrun",
            "trainer_pool_id": "trainer",
            "inference_pools": [
                {
                    "pool_id": "engine",
                    "layout": {
                        "num_inference_cells": 1,
                        "num_trainer_cells": 1,
                        "num_pods_per_inference_cell": 1,
                        "num_pods_per_trainer_cell": 1,
                        "num_gpus_per_node": 8,
                        "num_gpus_per_inference_pod": 8,
                        "gpu_offset": 0,
                    },
                }
            ],
        }
        volumes = [
            {
                "name": "cluster-storage",
                "hostPath": {"path": "/cluster-storage"},
                "mounts": [{"mountPath": "/cluster-storage"}],
            },
            {
                "name": "gib",
                "hostPath": {"path": "/home/kubernetes/bin/gib"},
                "mounts": [{"mountPath": "/usr/local/gib", "readOnly": True}],
                "gpuOnly": True,
            },
        ]
        rendered = render_run(
            "--set-json",
            f"run.colocate={json.dumps(colocate)}",
            "--set-json",
            f"infra.volumes={json.dumps(volumes)}",
            "--set",
            "infra.image.pullSecrets[0]=gpu-cred",
            "--set-json",
            'infra.cpuImage={"repository":"registry.local/miles-cpu","tag":"slim-v1",'
            '"pullPolicy":"IfNotPresent","pullSecrets":[]}',
        )
        pairing = pod_spec_of(rendered, "Deployment", "myrun-miles-run-colocate-pairing")
        assert pairing["containers"][0]["image"] == "registry.local/miles-cpu:slim-v1"
        assert "imagePullSecrets" not in pairing
        vol_names = {v["name"] for v in pairing["volumes"]}
        mount_names = {m["name"] for m in pairing["containers"][0]["volumeMounts"]}
        assert mount_names <= vol_names
        assert "gib" not in mount_names

        [cm] = [
            o for o in objects_of_kind(rendered, "ConfigMap") if o["metadata"]["name"].endswith("uninstall-manifest")
        ]
        uninstall_job = yaml.safe_load(cm["data"]["uninstall-job.yaml"])
        u_spec = uninstall_job["spec"]["template"]["spec"]
        assert u_spec["containers"][0]["image"] == "registry.local/miles-cpu:slim-v1"
        assert u_spec["containers"][0]["imagePullPolicy"] == "IfNotPresent"
        assert "imagePullSecrets" not in u_spec

    def test_gpu_only_volumes_and_capabilities_attach_only_to_gpu_pods(self):
        """Host RDMA libraries (e.g. /home/kubernetes/bin/gib) and IPC_LOCK belong only on GPU nodes."""
        volumes = [
            {
                "name": "cluster-storage",
                "hostPath": {"path": "/cluster-storage"},
                "mounts": [{"mountPath": "/cluster-storage"}],
            },
            {
                "name": "gib",
                "hostPath": {"path": "/home/kubernetes/bin/gib", "type": "Directory"},
                "mounts": [{"mountPath": "/usr/local/gib", "readOnly": True}],
                "gpuOnly": True,
            },
        ]
        rendered = self._render_pools(
            "--set-json",
            f"infra.volumes={json.dumps(volumes)}",
            "--set-json",
            'infra.gpuCapabilities=["IPC_LOCK","SYS_PTRACE"]',
        )
        by_comp = {
            pool["metadata"]["labels"]["app.kubernetes.io/component"]: pool["spec"]["leaderWorkerTemplate"][
                "workerTemplate"
            ]["spec"]
            for pool in objects_of_kind(rendered, "LeaderWorkerSet")
        }

        assert "gib" in [v["name"] for v in by_comp["engine"]["volumes"]]
        assert {"name": "gib", "mountPath": "/usr/local/gib", "readOnly": True} in by_comp["engine"]["containers"][0][
            "volumeMounts"
        ]
        assert by_comp["engine"]["containers"][0]["securityContext"] == {
            "capabilities": {"add": ["IPC_LOCK", "SYS_PTRACE"]}
        }
        assert "gib" not in [v["name"] for v in by_comp["router"]["volumes"]]
        assert "securityContext" not in by_comp["router"]["containers"][0]
        assert "gib" not in [
            v["name"] for v in pod_spec_of(rendered, "StatefulSet", "myrun-miles-run-orchestrator")["volumes"]
        ]

    def test_cpu_image_overrides_only_non_gpu_pods(self):
        """When infra.cpuImage is set, control-plane and CPU pods use it while GPU pools keep infra.image."""
        rendered = self._render_pools(
            "--set",
            "infra.cpuImage.repository=registry.local/miles-cpu",
            "--set",
            "infra.cpuImage.tag=slim-v1",
            "--set",
            "infra.cpuImage.pullPolicy=IfNotPresent",
            "--set",
            "infra.cpuImage.pullSecrets[0]=cpu-reg-cred",
            "--set",
            "run.mooncake.enabled=true",
        )
        orchestrator = sole_container_of(rendered, "StatefulSet", "myrun-miles-run-orchestrator")
        mooncake = sole_container_of(rendered, "StatefulSet", "myrun-miles-run-mooncake-master")
        by_comp = {
            pool["metadata"]["labels"]["app.kubernetes.io/component"]: pool["spec"]["leaderWorkerTemplate"][
                "workerTemplate"
            ]["spec"]
            for pool in objects_of_kind(rendered, "LeaderWorkerSet")
        }

        assert orchestrator["image"] == "registry.local/miles-cpu:slim-v1"
        assert orchestrator["imagePullPolicy"] == "IfNotPresent"
        assert pod_spec_of(rendered, "StatefulSet", "myrun-miles-run-orchestrator")["imagePullSecrets"] == [
            {"name": "cpu-reg-cred"}
        ]
        assert mooncake["image"] == "registry.local/miles-cpu:slim-v1"
        assert by_comp["router"]["containers"][0]["image"] == "registry.local/miles-cpu:slim-v1"
        assert by_comp["engine"]["containers"][0]["image"] == "radixark/miles:dev"
        assert by_comp["engine"]["containers"][0]["imagePullPolicy"] == "Always"

    def test_runs_root_on_gpu_only_volume_is_rejected(self):
        """CPU pods like the orchestrator do not mount gpuOnly volumes and would miss runsRoot."""
        volumes = [
            {
                "name": "gpu-storage",
                "hostPath": {"path": "/cluster-storage"},
                "mounts": [{"mountPath": "/cluster-storage"}],
                "gpuOnly": True,
            }
        ]
        error = render_run_error("--set-json", f"infra.volumes={json.dumps(volumes)}")

        assert "gpuOnly" in error
