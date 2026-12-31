#!/usr/bin/env python3
"""Print the JobSet (as JSON) for a TPU CI run on v7x 2x2x1 CI host(s).

Single-host ``ici`` renders one pod running ``smoke.sh``. Multi-slice ``tpu-sync`` and ``tpu-delta``
render two 2x2x1 ReplicatedJobs (``trainer`` and ``rollout``) running ``smoke_multislice.sh``.
Shaped after sgl-project/sglang-torchtpu's .github/tpu-ci/jobset-tpu.yaml and jobset-tpu-pd.yaml,
whose cluster and Kueue queues it shares.
"""

import argparse
import json
import re
import secrets
from pathlib import Path

NAMESPACE = "tpu-ci"
SMOKE_SCRIPT = Path(__file__).with_name("smoke.sh")
SMOKE_MULTISLICE_SCRIPT = Path(__file__).with_name("smoke_multislice.sh")
WEIGHT_TRANSFER_PROTOCOLS = ("ici", "tpu-sync", "tpu-delta")


def _build_pod_template(
    *,
    image: str,
    script_text: str,
    env: list[dict],
    role: str,
    compile_cache_bucket: str,
    tpu_topology: str = "2x2x1",
) -> dict:
    pod_spec = {
        "restartPolicy": "Never",
        "nodeSelector": {
            "cloud.google.com/gke-tpu-accelerator": "tpu7x",
            "cloud.google.com/gke-tpu-topology": tpu_topology,
        },
        # Kueue's ResourceFlavor picks the CI pool on admission; this keeps the pod off the developer pools
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [{"matchExpressions": [{"key": "ci-tpu-pool", "operator": "Exists"}]}]
                }
            }
        },
        "tolerations": [{"key": "google.com/tpu", "operator": "Exists", "effect": "NoSchedule"}],
        "volumes": [
            {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}},
            # an unmounted /tmp is the node's ephemeral storage; Ray's session logs alone can fill it
            {"name": "tmp", "emptyDir": {"sizeLimit": "64Gi"}},
            # checkpoints (~60 GB for the MoE models) and datasets: the node's 100 GB disk cannot hold them
            {"name": "data", "emptyDir": {"medium": "Memory", "sizeLimit": "160Gi"}},
        ],
        "containers": [
            {
                "name": "test",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["bash", "-c"],
                "args": [script_text],
                "env": env,
                # Kueue never admits a resource the CI ClusterQueues do not cover (ephemeral-storage); no memory
                # limit because the MoE trainers keep their optimizer in host RAM
                "resources": {
                    "requests": {"google.com/tpu": "4", "cpu": "4", "memory": "32Gi"},
                    "limits": {"google.com/tpu": "4"},
                },
                "volumeMounts": [
                    {"name": "dshm", "mountPath": "/dev/shm"},
                    {"name": "tmp", "mountPath": "/tmp"},
                    {"name": "data", "mountPath": "/data"},
                ],
            }
        ],
    }
    pod_metadata: dict = {"labels": {"app": "miles-tpu-ci", "miles-tpu-role": role}}
    if compile_cache_bucket:
        # mounted as sglang-torchtpu's CI mounts it: on a gs:// root torch_tpu creates its cache directory through
        # storage.buckets.get, which pods in the tpu-ci namespace lack
        pod_metadata["annotations"] = {"gke-gcsfuse/volumes": "true"}
        pod_spec["volumes"].append(
            {
                "name": "compile-cache",
                "csi": {
                    "driver": "gcsfuse.csi.storage.gke.io",
                    "volumeAttributes": {"bucketName": compile_cache_bucket, "mountOptions": "implicit-dirs"},
                },
            }
        )
        container = pod_spec["containers"][0]
        container["volumeMounts"].append({"name": "compile-cache", "mountPath": "/compile-cache"})
        container["env"].append({"name": "COMPILE_CACHE_ROOT", "value": "/compile-cache/miles"})
    return {"metadata": pod_metadata, "spec": pod_spec}


def _hf_token_env() -> dict:
    # gated checkpoints; optional so the pod still starts without the secret
    return {
        "name": "HF_TOKEN",
        "valueFrom": {"secretKeyRef": {"name": "hf-token", "key": "token", "optional": True}},
    }


def render(
    *,
    image: str,
    sha: str,
    launcher: str,
    model_name: str,
    true_on_policy: bool,
    fp8: bool,
    ep: bool,
    opd: bool,
    recipe: str,
    compile_cache_bucket: str,
    queue: str,
    deadline_s: int,
    run_label: str,
    weight_transfer_protocol: str = "ici",
    enable_metric_gate: bool = False,
    fully_async: bool = False,
    eval_check: bool = False,
    trainer_hosts: int = 1,
    rollout_hosts: int = 1,
    role_filter: str = "all",
    rollout_jobset_name: str = "",
    admin_api_key: str = "",
    tpu_weight_sync_ref: str = "",
) -> dict:
    if weight_transfer_protocol not in WEIGHT_TRANSFER_PROTOCOLS:
        raise ValueError(
            f"Unsupported weight_transfer_protocol={weight_transfer_protocol!r}; "
            f"expected one of {WEIGHT_TRANSFER_PROTOCOLS}"
        )
    if trainer_hosts not in (1, 2):
        raise ValueError(f"Unsupported trainer_hosts={trainer_hosts!r}; expected 1 or 2")
    if rollout_hosts < 1:
        raise ValueError(f"rollout_hosts must be >= 1, got {rollout_hosts}")
    if role_filter not in ("all", "trainer", "rollout"):
        raise ValueError(f"Unsupported role_filter={role_filter!r}; expected 'all', 'trainer', or 'rollout'")
    if eval_check and weight_transfer_protocol != "ici":
        raise ValueError("eval_check is only supported with weight_transfer_protocol='ici'")
    if weight_transfer_protocol == "ici" and (trainer_hosts != 1 or rollout_hosts != 1 or role_filter != "all"):
        raise ValueError("Single-host 'ici' requires trainer_hosts=1, rollout_hosts=1, and role_filter='all'")
    if role_filter == "all" and trainer_hosts > 1:
        raise ValueError(
            "Multi-host 2x2x2 trainer and 2x2x1 rollout slices use separate Kueue LocalQueues and require "
            "separate JobSets via --role-filter trainer|rollout"
        )
    if role_filter == "trainer" and not rollout_jobset_name:
        raise ValueError("role_filter='trainer' requires --rollout-jobset-name")
    if enable_metric_gate and trainer_hosts > 1:
        raise ValueError(
            "enable_metric_gate is not supported with trainer_hosts > 1 "
            "(RolloutExecutor may land on a worker pod without shared storage)"
        )
    if role_filter == "all" and rollout_hosts > 1:
        raise ValueError(
            "rollout_hosts > 1 requires paired JobSets via --role-filter trainer|rollout "
            "so ROLLOUT_HOSTS_DNS lists all rollout hosts"
        )

    if weight_transfer_protocol == "ici":
        env = [
            {"name": "MILES_SHA", "value": sha},
            {"name": "LAUNCHER", "value": launcher},
            {"name": "MODEL_NAME", "value": model_name},
            {"name": "TRUE_ON_POLICY", "value": str(true_on_policy).lower()},
            {"name": "FP8", "value": str(fp8).lower()},
            {"name": "EP", "value": str(ep).lower()},
            {"name": "OPD", "value": str(opd).lower()},
            {"name": "ENABLE_METRIC_GATE", "value": str(enable_metric_gate).lower()},
            {"name": "FULLY_ASYNC", "value": str(fully_async).lower()},
            {"name": "EVAL_CHECK", "value": str(eval_check).lower()},
            {"name": "RECIPE", "value": recipe},
            {"name": "TWS_REF", "value": tpu_weight_sync_ref},
            _hf_token_env(),
        ]
        template = _build_pod_template(
            image=image,
            script_text=SMOKE_SCRIPT.read_text(),
            env=env,
            role="trainer",
            compile_cache_bucket=compile_cache_bucket,
        )
        replicated_jobs = [
            {
                "name": "slice",
                "replicas": 1,
                "template": {
                    "spec": {
                        "backoffLimit": 0,
                        "completions": 1,
                        "parallelism": 1,
                        "activeDeadlineSeconds": deadline_s,
                        "template": template,
                    }
                },
            }
        ]
        extra_spec: dict = {}
    else:
        effective_admin_key = admin_api_key or secrets.token_hex(16)
        multislice_script = SMOKE_MULTISLICE_SCRIPT.read_text()
        effective_model = model_name or "Qwen3-4B"
        trainer_topology = "2x2x2" if trainer_hosts == 2 else "2x2x1"

        def _role_job(role: str) -> dict:
            role_env = [
                {"name": "MILES_SHA", "value": sha},
                {"name": "ROLE", "value": role},
                {"name": "MODEL_NAME", "value": effective_model},
                {"name": "WEIGHT_TRANSFER_PROTOCOL", "value": weight_transfer_protocol},
                {"name": "RECIPE", "value": recipe},
                {"name": "TWS_REF", "value": tpu_weight_sync_ref},
                {"name": "ENABLE_METRIC_GATE", "value": str(enable_metric_gate).lower()},
                {"name": "FULLY_ASYNC", "value": str(fully_async).lower()},
                {"name": "SGLANG_ADMIN_API_KEY", "value": effective_admin_key},
                {"name": "POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
                {
                    "name": "JOBSET_NAME",
                    "valueFrom": {"fieldRef": {"fieldPath": "metadata.labels['jobset.sigs.k8s.io/jobset-name']"}},
                },
                _hf_token_env(),
            ]
            if role == "trainer":
                replicas = 1
                parallelism = trainer_hosts
                completions = trainer_hosts
                tpu_topology = trainer_topology
                role_env.append({"name": "TRAINER_HOSTS", "value": str(trainer_hosts)})
                if rollout_jobset_name:
                    rollout_dns = ",".join(
                        f"{rollout_jobset_name}-rollout-{i}-0.{rollout_jobset_name}.{NAMESPACE}.svc.cluster.local"
                        for i in range(rollout_hosts)
                    )
                    role_env.append({"name": "ROLLOUT_HOSTS_DNS", "value": rollout_dns})
            else:
                replicas = rollout_hosts
                parallelism = 1
                completions = 1
                tpu_topology = "2x2x1"
            return {
                "name": role,
                "replicas": replicas,
                "template": {
                    "spec": {
                        "backoffLimit": 0,
                        "completions": completions,
                        "parallelism": parallelism,
                        "activeDeadlineSeconds": deadline_s,
                        "template": _build_pod_template(
                            image=image,
                            script_text=multislice_script,
                            env=role_env,
                            role=role,
                            compile_cache_bucket=compile_cache_bucket,
                            tpu_topology=tpu_topology,
                        ),
                    }
                },
            }

        if role_filter == "all":
            replicated_jobs = [_role_job("trainer"), _role_job("rollout")]
            # Enable headless DNS hostnames so trainer resolves rollout; no exclusive-topology annotation because
            # two single-host 2x2x1 slices share the same node pool.
            extra_spec = {
                "network": {"enableDNSHostnames": True},
                "successPolicy": {"operator": "All", "targetReplicatedJobs": ["trainer"]},
            }
        else:
            replicated_jobs = [_role_job(role_filter)]
            extra_spec = {"network": {"enableDNSHostnames": True}}

    base_name = model_name or launcher
    if eval_check:
        base_name = f"{base_name}-eval"
    if role_filter != "all":
        base_name = f"{base_name}-{role_filter}"
    elif weight_transfer_protocol != "ici":
        base_name = f"{base_name}-{weight_transfer_protocol}"
    metadata: dict = {
        # pod names add ~20 characters to this and must stay within 63
        "generateName": f"miles-{re.sub('[^a-z0-9]+', '-', base_name.lower())[:24]}-",
        "namespace": NAMESPACE,
        "labels": {
            "kueue.x-k8s.io/queue-name": queue,
            # lets a cancelled run's cleanup step find its JobSets
            "miles-ci-run": run_label,
        },
    }
    if trainer_hosts > 1 and role_filter == "trainer":
        # Pin all pods of a multi-host 2x2x2 slice into one GKE node pool so they share physical ICI.
        metadata["annotations"] = {"alpha.jobset.sigs.k8s.io/exclusive-topology": "cloud.google.com/gke-nodepool"}
    return {
        "apiVersion": "jobset.x-k8s.io/v1alpha2",
        "kind": "JobSet",
        "metadata": metadata,
        "spec": {
            "ttlSecondsAfterFinished": 7200,
            "failurePolicy": {"maxRestarts": 0},
            **extra_spec,
            "replicatedJobs": replicated_jobs,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--sha", required=True, help="miles commit the pod checks out")
    parser.add_argument("--launcher", required=True, help="scripts/tpu/run_<launcher>_torchtitan.py")
    parser.add_argument("--model-name", default="", help="the launcher's --model-name, for a launcher with a table")
    parser.add_argument(
        "--true-on-policy", choices=["true", "false"], default="false", help="run the launcher with --true-on-policy"
    )
    parser.add_argument(
        "--fp8", choices=["true", "false"], default="false", help="run the launcher with --rollout-fp8 --train-fp8"
    )
    parser.add_argument(
        "--ep", choices=["true", "false"], default="false", help="train with --expert-model-parallel-size 4"
    )
    parser.add_argument(
        "--opd", choices=["true", "false"], default="false", help="run on-policy distillation (--opd and opd-teacher)"
    )
    parser.add_argument(
        "--weight-transfer-protocol",
        choices=WEIGHT_TRANSFER_PROTOCOLS,
        default="ici",
        help="weight-sync protocol (ici single-host; tpu-sync or tpu-delta two-host 2x2x1 JobSet)",
    )
    parser.add_argument(
        "--enable-metric-gate",
        choices=["true", "false"],
        default="false",
        help="capture and validate CI metric-history series on the trainer pod",
    )
    parser.add_argument(
        "--fully-async",
        choices=["true", "false"],
        default="false",
        help="run training with train_async.py --fully-async",
    )
    parser.add_argument(
        "--eval-check",
        choices=["true", "false"],
        default="false",
        help="run full recipe with AIME-2024 MetricChecker verification",
    )
    parser.add_argument("--trainer-hosts", type=int, default=1, help="number of trainer hosts (1=2x2x1, 2=2x2x2)")
    parser.add_argument("--rollout-hosts", type=int, default=1, help="number of independent 2x2x1 rollout hosts")
    parser.add_argument(
        "--role-filter",
        choices=["all", "trainer", "rollout"],
        default="all",
        help="emit both roles in one JobSet ('all') or one paired JobSet ('trainer' or 'rollout')",
    )
    parser.add_argument(
        "--rollout-jobset-name",
        default="",
        help="companion rollout JobSet name (used to build ROLLOUT_HOSTS_DNS when role_filter='trainer')",
    )
    parser.add_argument(
        "--admin-api-key",
        default="",
        help="shared SGLANG_ADMIN_API_KEY across paired trainer/rollout JobSets",
    )
    parser.add_argument("--recipe", default="smoke")
    parser.add_argument(
        "--tpu-weight-sync-ref",
        default="",
        help="optional radixark/tpu-weight-sync commit or branch to install over the image pin",
    )
    parser.add_argument("--compile-cache-bucket", default="", help="GCS bucket for the trainer's compile cache")
    parser.add_argument("--queue", default="tpu-prgate-1h", help="Kueue LocalQueue in the tpu-ci namespace")
    parser.add_argument("--deadline-s", type=int, required=True, help="the JobSet's activeDeadlineSeconds")
    parser.add_argument("--run-label", required=True, help="value of the miles-ci-run label")
    args = parser.parse_args()
    if (
        args.weight_transfer_protocol == "ici"
        and not (Path(__file__).parents[2] / f"scripts/tpu/run_{args.launcher}_torchtitan.py").is_file()
    ):
        parser.error(f"no launcher scripts/tpu/run_{args.launcher}_torchtitan.py")
    jobset = render(
        image=args.image,
        sha=args.sha,
        launcher=args.launcher,
        model_name=args.model_name,
        true_on_policy=args.true_on_policy == "true",
        fp8=args.fp8 == "true",
        ep=args.ep == "true",
        opd=args.opd == "true",
        recipe=args.recipe,
        compile_cache_bucket=args.compile_cache_bucket,
        queue=args.queue,
        deadline_s=args.deadline_s,
        run_label=args.run_label,
        weight_transfer_protocol=args.weight_transfer_protocol,
        enable_metric_gate=args.enable_metric_gate == "true",
        fully_async=args.fully_async == "true",
        eval_check=args.eval_check == "true",
        trainer_hosts=args.trainer_hosts,
        rollout_hosts=args.rollout_hosts,
        role_filter=args.role_filter,
        rollout_jobset_name=args.rollout_jobset_name,
        admin_api_key=args.admin_api_key,
        tpu_weight_sync_ref=args.tpu_weight_sync_ref,
    )
    print(json.dumps(jobset, indent=2))


if __name__ == "__main__":
    main()
