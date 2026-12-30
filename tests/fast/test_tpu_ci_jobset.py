"""Unit tests for .github/tpu-ci/render_jobset.py and shell script syntax."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_CI_DIR = _REPO_ROOT / ".github" / "tpu-ci"


def _load_render_jobset():
    spec = importlib.util.spec_from_file_location("tpu_ci_render_jobset", _TPU_CI_DIR / "render_jobset.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base_kwargs(**overrides):
    kwargs = dict(
        image="radixark/miles:dev-tpu@sha256:deadbeef",
        sha="0123456789abcdef",
        launcher="qwen3_4b",
        model_name="",
        true_on_policy=False,
        fp8=False,
        ep=False,
        opd=False,
        recipe="smoke",
        compile_cache_bucket="sglang-torchtpu-ci-compile-cache",
        queue="tpu-prgate-1h",
        deadline_s=7200,
        run_label="123-1",
    )
    kwargs.update(overrides)
    return kwargs


def _env_map(container: dict) -> dict[str, dict]:
    return {entry["name"]: entry for entry in container["env"]}


def test_ici_renders_single_pod_with_metric_gate_and_role_label() -> None:
    mod = _load_render_jobset()
    jobset = mod.render(**_base_kwargs(weight_transfer_protocol="ici", enable_metric_gate=True, fully_async=True))

    assert "network" not in jobset["spec"]
    assert "successPolicy" not in jobset["spec"]
    assert len(jobset["spec"]["replicatedJobs"]) == 1

    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    assert pod["metadata"]["labels"]["miles-tpu-role"] == "trainer"
    assert pod["metadata"]["annotations"]["gke-gcsfuse/volumes"] == "true"
    env = _env_map(pod["spec"]["containers"][0])
    assert env["ENABLE_METRIC_GATE"]["value"] == "true"
    assert env["FULLY_ASYNC"]["value"] == "true"
    assert env["EVAL_CHECK"]["value"] == "false"
    assert env["COMPILE_CACHE_ROOT"]["value"] == "/compile-cache/miles"
    assert "smoke.sh" not in pod["spec"]["containers"][0]["args"][0]
    assert "ENABLE_METRIC_GATE" in pod["spec"]["containers"][0]["args"][0]
    assert "FULLY_ASYNC" in pod["spec"]["containers"][0]["args"][0]
    assert "EVAL_CHECK" in pod["spec"]["containers"][0]["args"][0]


def test_eval_row_renders_full_fully_async_without_metric_gate() -> None:
    mod = _load_render_jobset()
    jobset = mod.render(
        **_base_kwargs(
            weight_transfer_protocol="ici",
            recipe="full",
            enable_metric_gate=False,
            fully_async=True,
            eval_check=True,
        )
    )

    assert "eval" in jobset["metadata"]["generateName"]
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    env = _env_map(pod["spec"]["containers"][0])
    assert env["EVAL_CHECK"]["value"] == "true"
    assert env["FULLY_ASYNC"]["value"] == "true"
    assert env["ENABLE_METRIC_GATE"]["value"] == "false"
    assert env["RECIPE"]["value"] == "full"

    with pytest.raises(ValueError, match="eval_check is only supported"):
        mod.render(
            **_base_kwargs(
                weight_transfer_protocol="tpu-delta",
                recipe="full",
                fully_async=True,
                eval_check=True,
            )
        )


@pytest.mark.parametrize("protocol", ["tpu-sync", "tpu-delta"])
def test_multislice_renders_two_pods_with_shared_key_and_dns(protocol: str) -> None:
    mod = _load_render_jobset()
    jobset = mod.render(
        **_base_kwargs(
            model_name="Qwen3-4B",
            weight_transfer_protocol=protocol,
            enable_metric_gate=True,
            fully_async=True,
        )
    )

    assert "annotations" not in jobset["metadata"]
    assert jobset["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "tpu-prgate-1h"
    assert jobset["spec"]["network"] == {"enableDNSHostnames": True}
    assert jobset["spec"]["successPolicy"] == {"operator": "All", "targetReplicatedJobs": ["trainer"]}
    assert protocol in jobset["metadata"]["generateName"]
    assert len(jobset["metadata"]["generateName"]) <= 35

    jobs = {j["name"]: j for j in jobset["spec"]["replicatedJobs"]}
    assert set(jobs) == {"trainer", "rollout"}

    trainer_pod = jobs["trainer"]["template"]["spec"]["template"]
    rollout_pod = jobs["rollout"]["template"]["spec"]["template"]
    assert trainer_pod["metadata"]["labels"]["miles-tpu-role"] == "trainer"
    assert rollout_pod["metadata"]["labels"]["miles-tpu-role"] == "rollout"

    trainer_env = _env_map(trainer_pod["spec"]["containers"][0])
    rollout_env = _env_map(rollout_pod["spec"]["containers"][0])
    assert trainer_env["ROLE"]["value"] == "trainer"
    assert rollout_env["ROLE"]["value"] == "rollout"
    assert trainer_env["WEIGHT_TRANSFER_PROTOCOL"]["value"] == protocol
    assert rollout_env["WEIGHT_TRANSFER_PROTOCOL"]["value"] == protocol
    assert trainer_env["ENABLE_METRIC_GATE"]["value"] == "true"
    assert trainer_env["FULLY_ASYNC"]["value"] == "true"
    assert rollout_env["FULLY_ASYNC"]["value"] == "true"
    assert trainer_env["SGLANG_ADMIN_API_KEY"]["value"] == rollout_env["SGLANG_ADMIN_API_KEY"]["value"]
    assert len(trainer_env["SGLANG_ADMIN_API_KEY"]["value"]) == 32
    assert trainer_env["POD_IP"]["valueFrom"]["fieldRef"]["fieldPath"] == "status.podIP"
    assert (
        trainer_env["JOBSET_NAME"]["valueFrom"]["fieldRef"]["fieldPath"]
        == "metadata.labels['jobset.sigs.k8s.io/jobset-name']"
    )
    assert "MEGASCALE" in trainer_pod["spec"]["containers"][0]["args"][0]


def test_multinode_paired_jobsets_share_key_and_dns() -> None:
    mod = _load_render_jobset()
    shared_key = "a" * 32
    rollout_js = mod.render(
        **_base_kwargs(
            model_name="Qwen3-4B",
            weight_transfer_protocol="tpu-delta",
            fully_async=True,
            queue="tpu-nightly-1h",
            rollout_hosts=2,
            role_filter="rollout",
            admin_api_key=shared_key,
        )
    )
    trainer_js = mod.render(
        **_base_kwargs(
            model_name="Qwen3-4B",
            weight_transfer_protocol="tpu-delta",
            fully_async=True,
            queue="tpu-nightly-2h",
            trainer_hosts=2,
            rollout_hosts=2,
            role_filter="trainer",
            rollout_jobset_name="miles-qwen3-4b-rollout-abc",
            admin_api_key=shared_key,
        )
    )

    assert rollout_js["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "tpu-nightly-1h"
    assert trainer_js["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "tpu-nightly-2h"
    assert "annotations" not in rollout_js["metadata"]
    assert trainer_js["metadata"]["annotations"] == {
        "alpha.jobset.sigs.k8s.io/exclusive-topology": "cloud.google.com/gke-nodepool"
    }
    assert rollout_js["spec"]["network"] == {"enableDNSHostnames": True}
    assert trainer_js["spec"]["network"] == {"enableDNSHostnames": True}
    assert "successPolicy" not in rollout_js["spec"]
    assert "successPolicy" not in trainer_js["spec"]

    assert len(rollout_js["spec"]["replicatedJobs"]) == 1
    r_job = rollout_js["spec"]["replicatedJobs"][0]
    assert r_job["name"] == "rollout"
    assert r_job["replicas"] == 2
    assert r_job["template"]["spec"]["parallelism"] == 1
    assert r_job["template"]["spec"]["completions"] == 1
    r_pod = r_job["template"]["spec"]["template"]
    assert r_pod["spec"]["nodeSelector"]["cloud.google.com/gke-tpu-topology"] == "2x2x1"
    r_env = _env_map(r_pod["spec"]["containers"][0])
    assert r_env["SGLANG_ADMIN_API_KEY"]["value"] == shared_key
    assert r_env["FULLY_ASYNC"]["value"] == "true"

    assert len(trainer_js["spec"]["replicatedJobs"]) == 1
    t_job = trainer_js["spec"]["replicatedJobs"][0]
    assert t_job["name"] == "trainer"
    assert t_job["replicas"] == 1
    assert t_job["template"]["spec"]["parallelism"] == 2
    assert t_job["template"]["spec"]["completions"] == 2
    t_pod = t_job["template"]["spec"]["template"]
    assert t_pod["spec"]["nodeSelector"]["cloud.google.com/gke-tpu-topology"] == "2x2x2"
    t_env = _env_map(t_pod["spec"]["containers"][0])
    assert t_env["SGLANG_ADMIN_API_KEY"]["value"] == shared_key
    assert t_env["TRAINER_HOSTS"]["value"] == "2"
    assert t_env["FULLY_ASYNC"]["value"] == "true"
    assert t_env["ENABLE_METRIC_GATE"]["value"] == "false"
    assert t_env["ROLLOUT_HOSTS_DNS"]["value"] == (
        "miles-qwen3-4b-rollout-abc-rollout-0-0.miles-qwen3-4b-rollout-abc.tpu-ci.svc.cluster.local,"
        "miles-qwen3-4b-rollout-abc-rollout-1-0.miles-qwen3-4b-rollout-abc.tpu-ci.svc.cluster.local"
    )


def test_multinode_validation_errors() -> None:
    mod = _load_render_jobset()
    with pytest.raises(ValueError, match="separate Kueue LocalQueues"):
        mod.render(
            **_base_kwargs(
                weight_transfer_protocol="tpu-delta",
                trainer_hosts=2,
                rollout_hosts=2,
                role_filter="all",
            )
        )
    with pytest.raises(ValueError, match="requires --rollout-jobset-name"):
        mod.render(
            **_base_kwargs(
                weight_transfer_protocol="tpu-delta",
                trainer_hosts=2,
                rollout_hosts=2,
                role_filter="trainer",
            )
        )
    with pytest.raises(ValueError, match="Single-host 'ici'"):
        mod.render(
            **_base_kwargs(
                weight_transfer_protocol="ici",
                trainer_hosts=2,
            )
        )
    with pytest.raises(ValueError, match="enable_metric_gate is not supported"):
        mod.render(
            **_base_kwargs(
                weight_transfer_protocol="tpu-delta",
                trainer_hosts=2,
                rollout_hosts=2,
                role_filter="trainer",
                rollout_jobset_name="miles-qwen3-4b-rollout-abc",
                enable_metric_gate=True,
            )
        )
    with pytest.raises(ValueError, match="rollout_hosts > 1 requires paired JobSets"):
        mod.render(
            **_base_kwargs(
                weight_transfer_protocol="tpu-delta",
                trainer_hosts=1,
                rollout_hosts=2,
                role_filter="all",
            )
        )


def test_render_rejects_unknown_protocol() -> None:
    mod = _load_render_jobset()
    with pytest.raises(ValueError, match="Unsupported weight_transfer_protocol"):
        mod.render(**_base_kwargs(weight_transfer_protocol="bogus"))


@pytest.mark.parametrize("script_name", ["smoke.sh", "smoke_multislice.sh", "run_jobset.sh"])
def test_tpu_ci_shell_scripts_parse(script_name: str) -> None:
    proc = subprocess.run(
        ["bash", "-n", str(_TPU_CI_DIR / script_name)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
