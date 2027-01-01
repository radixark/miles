"""Unit tests for `tests/ci/file_run.py`, the /rerun-test resolve step."""

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.ci.ci_policy import resolve_policy
from tests.ci.ci_register import CIRegistry, HWBackend, register_cpu_ci
from tests.ci.file_run import CPU_SUITES, CUDA_SUITE_RUNS_ON, FileRunError, main, plan_file_run, resolve_file_run
from tests.ci.hardware import CLUSTER_BACKENDS, CUDA_STAGES
from tests.ci.rocm import main as rocm_main
from tests.ci.run_suite import CI_SUITES

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.mark.parametrize("hw", ["cuda", "rocm"])
@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("pin", ["", "debug"])
def test_comment_file_run_uses_a_pin_or_its_published_pr_image(tmp_path, hw, published, pin):
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/run-ci-file.yml").read_text())
    steps = workflow["jobs"]["resolve-file-run"]["steps"]
    step = next(step for step in steps if step.get("id") == "image")
    calls, output = tmp_path / "calls", tmp_path / "output"
    binary = tmp_path / "docker"
    binary.write_text('#!/bin/sh\nprintf "%s\\n" "$*" > "$CALLS"\n' + f"exit {0 if published else 1}\n")
    binary.chmod(0o755)
    # Exercise the real workflow branch; the public HTTP helper has its own
    # status/error tests, so stub only its CLI here.
    python = tmp_path / "python3"
    python.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" > "$CALLS"\n'
        + ('printf "pr-42-rocm10-mi35x\\n"\n' if published else 'printf "\\n"\n')
    )
    python.chmod(0o755)
    subprocess.run(
        ["bash", "-c", step["run"]],
        check=True,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "CI_HW": hw,
            "CI_IMAGE_TAG": pin,
            "PULL_NUMBER": "42",
            "GITHUB_REPOSITORY": "example/miles-copy",
            "CALLS": str(calls),
            "GITHUB_OUTPUT": str(output),
        },
    )
    tag = "pr-42-rocm10-mi35x" if hw == "rocm" else "pr-42"
    expected = pin or (tag if published else ("" if hw == "rocm" else "dev"))
    assert output.read_text() == f"tag={expected}\n"
    if pin:
        assert not calls.exists()
    else:
        if hw == "rocm":
            assert ".github/workflows/scripts/rocm_pr_image.py 42" in calls.read_text()
        else:
            assert f"example/miles-copy:{tag}" in calls.read_text()
    resolver = next(step for step in steps if step.get("id") == "resolve")
    assert resolver["env"]["CI_IMAGE_TAG"] == "${{ steps.image.outputs.tag }}"


def _make(
    filename: str,
    *,
    backend: HWBackend = HWBackend.CUDA,
    suite: str = "stage-c-8-gpu-h100",
    est_time: float = 60.0,
    cadence: str = "regular",
    disabled: str | None = None,
    cluster_backends: tuple[str, ...] = ("kubernetes", "ray"),
) -> CIRegistry:
    return CIRegistry(
        backend=backend,
        filename=filename,
        est_time=est_time,
        suite=suite,
        labels=["megatron"],
        cadence=cadence,
        disabled=disabled,
        implicit=False,
        cluster_backends=cluster_backends,
    )


def test_every_cuda_suite_has_a_runner_mapping():
    assert set(CUDA_SUITE_RUNS_ON) == set(CI_SUITES[HWBackend.CUDA])


def test_every_cpu_suite_is_allowed():
    assert set(CPU_SUITES) == set(CI_SUITES[HWBackend.CPU])


def test_cuda_file_image_comes_from_the_given_repository():
    plan = plan_file_run(
        [_make("tests/e2e/x/test_a.py")], "tests/e2e/x/test_a.py", "pr-7", image_repo="example/miles-copy"
    )
    assert plan["container_image"] == "example/miles-copy:pr-7"


@pytest.mark.parametrize(
    ("suite", "runner"),
    [
        ("stage-c-4-gpu-h200", ["h200", "4gpu"]),
        ("stage-c-4-gpu-b200", ["b200", "4gpu"]),
        ("stage-c-8-gpu-b200", ["b200", "8gpu"]),
    ],
)
def test_cuda_file_resolves_to_its_suite_runner_and_image(suite, runner):
    tests = [
        _make("tests/e2e/x/test_a.py", suite=suite, cadence="weekly"),
        _make("tests/e2e/x/test_b.py"),
    ]
    plan = plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")
    command = plan.pop("execute_command")
    assert plan == {
        "hw": "cuda",
        "num_gpus": runner[1].removesuffix("gpu"),
        "suite": suite,
        "runs_on": json.dumps(runner),
        "container_image": "radixark/miles:dev",
        "timeout_seconds": "1800",
        "executor": "b200-pool" if suite.endswith("-b200") else "runner-partition",
        "cluster_backend": "ray",
    }
    assert shlex.split(command) == [
        "python3",
        "tests/ci/run_suite.py",
        "--hw",
        "cuda",
        "--suite",
        suite,
        "--test-file",
        "tests/e2e/x/test_a.py",
        "--cadence",
        "release",
        "--timeout-per-file",
        "1800",
    ]


@pytest.mark.parametrize(
    ("cluster_backends", "expected_backend"),
    [(("kubernetes", "ray"), "kubernetes"), (("kubernetes",), "kubernetes"), (("ray",), "ray")],
)
def test_kubernetes_stage_file_runs_on_the_backend_the_test_supports(cluster_backends, expected_backend):
    tests = [_make("tests/e2e/x/test_a.py", suite="stage-c-8-gpu-h200", cluster_backends=cluster_backends)]
    plan = plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")
    assert (plan["executor"], plan["cluster_backend"], plan["runs_on"]) == (
        "k8s-workbench",
        expected_backend,
        json.dumps(["k8s"]),
    )
    # run_suite.py resolves the same backend from the command.
    args = shlex.split(plan["execute_command"])
    labels = set(args[args.index("--labels") + 1 :]) if "--labels" in args else set()
    requested = resolve_policy("release", labels).cluster_backends
    assert CUDA_STAGES["stage-c-8-gpu-h200"].run_backends(requested, cluster_backends) == (expected_backend,)
    # A head whose run_suite.py still skips a test off the run's backend needs the label too.
    assert labels == ({"run-on-ray"} if expected_backend == "ray" else set())


@pytest.mark.parametrize(
    ("cluster_backends", "requested"),
    [
        (("kubernetes", "ray"), "kubernetes"),
        (("kubernetes", "ray"), "ray"),
        (("kubernetes",), "kubernetes"),
        (("ray",), "ray"),
    ],
)
def test_kubernetes_stage_file_runs_on_the_requested_backend(cluster_backends, requested):
    tests = [_make("tests/e2e/x/test_a.py", suite="stage-c-8-gpu-h200", cluster_backends=cluster_backends)]
    plan = plan_file_run(tests, "tests/e2e/x/test_a.py", "dev", cluster_backend=requested)
    assert (plan["executor"], plan["cluster_backend"]) == ("k8s-workbench", requested)
    args = shlex.split(plan["execute_command"])
    labels = set(args[args.index("--labels") + 1 :]) if "--labels" in args else set()
    run_backends = CUDA_STAGES["stage-c-8-gpu-h200"].run_backends
    assert run_backends(resolve_policy("release", labels).cluster_backends, cluster_backends) == (requested,)


@pytest.mark.parametrize(("registered", "requested"), [(("ray",), "kubernetes"), (("kubernetes",), "ray")])
def test_requested_backend_the_registration_lacks_is_refused(registered, requested):
    tests = [_make("tests/e2e/x/test_a.py", suite="stage-c-8-gpu-h200", cluster_backends=registered)]
    with pytest.raises(FileRunError) as error:
        plan_file_run(tests, "tests/e2e/x/test_a.py", "dev", cluster_backend=requested)
    assert str(error.value) == (
        f"tests/e2e/x/test_a.py registers cluster_backends={list(registered)}, not {requested}. "
        f"Post /rerun-test tests/e2e/x/test_a.py to run it on {registered[0]}"
    )


@pytest.mark.parametrize("suite", ["stage-c-4-gpu-h200", "stage-c-8-gpu-b200"])
def test_kubernetes_on_a_ray_only_stage_is_refused(suite):
    tests = [_make("tests/e2e/x/test_a.py", suite=suite)]
    assert plan_file_run(tests, "tests/e2e/x/test_a.py", "dev", cluster_backend="ray")["cluster_backend"] == "ray"
    with pytest.raises(FileRunError) as error:
        plan_file_run(tests, "tests/e2e/x/test_a.py", "dev", cluster_backend="kubernetes")
    executor = "b200-pool" if suite.endswith("-b200") else "runner-partition"
    assert str(error.value) == (
        f"{suite} runs only ['ray'] (its {executor} executor), not kubernetes. "
        "Post /rerun-test tests/e2e/x/test_a.py to run it on ray"
    )


@pytest.mark.parametrize("requested", ["kubernetes", "ray"])
def test_cluster_backend_with_rocm_is_refused(requested):
    tests = [_make("tests/e2e/x/test_a.py", backend=HWBackend.ROCM, suite="stage-c-8-gpu-mi350")]
    with pytest.raises(FileRunError, match=r"Post /rerun-test tests/e2e/x/test_a.py --hw rocm$"):
        plan_file_run(tests, "tests/e2e/x/test_a.py", "miles-rocm", hw="rocm", cluster_backend=requested)


def test_cluster_backend_on_a_cpu_file_is_refused():
    tests = [_make("tests/fast/test_a.py", backend=HWBackend.CPU, suite="stage-a-cpu")]
    with pytest.raises(FileRunError, match=r"is a CPU file.*Post /rerun-test tests/fast/test_a.py$"):
        plan_file_run(tests, "tests/fast/test_a.py", "dev", cluster_backend="ray")


def test_unknown_cluster_backend_is_refused():
    tests = [_make("tests/e2e/x/test_a.py", suite="stage-c-8-gpu-h200")]
    with pytest.raises(FileRunError, match="unsupported cluster backend: 'k8s'"):
        plan_file_run(tests, "tests/e2e/x/test_a.py", "dev", cluster_backend="k8s")


def test_dispatch_offers_every_ci_cluster_backend():
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/run-ci-file.yml").read_text())
    # PyYAML reads the `on:` key as True.
    choice = workflow[True]["workflow_dispatch"]["inputs"]["cluster_backend"]
    assert (choice["options"], choice["default"]) == (["auto", *CLUSTER_BACKENDS], "auto")
    resolver = next(step for step in workflow["jobs"]["resolve-file-run"]["steps"] if step.get("id") == "resolve")
    assert resolver["env"]["CI_CLUSTER_BACKEND"] == "${{ inputs.cluster_backend }}"


def test_cpu_file_resolves_without_runner_labels():
    tests = [_make("tests/fast/test_a.py", backend=HWBackend.CPU, suite="stage-a-cpu")]
    plan = plan_file_run(tests, "tests/fast/test_a.py", "pr-42")
    assert plan == {
        "hw": "cpu",
        "num_gpus": "0",
        "suite": "stage-a-cpu",
        "runs_on": "",
        "container_image": "radixark/miles:pr-42",
        "timeout_seconds": "1800",
    }


def test_long_file_extends_the_default_timeout():
    tests = [_make("tests/e2e/x/test_a.py", est_time=2000)]
    assert plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")["timeout_seconds"] == "2500"


def test_perf_file_times_out_at_its_estimate():
    registration = _make("tests/fast/x/test_a.py", backend=HWBackend.CPU, suite="stage-b-cpu", est_time=400)
    tests = [replace(registration, labels=["rollout", "perf"])]
    assert plan_file_run(tests, "tests/fast/x/test_a.py", "dev")["timeout_seconds"] == "500"


def test_unknown_cpu_suite_is_a_hard_error():
    tests = [_make("tests/fast/test_a.py", backend=HWBackend.CPU, suite="stage-a-cpu; echo unexpected")]
    with pytest.raises(FileRunError, match="is not allowed"):
        plan_file_run(tests, "tests/fast/test_a.py", "dev")


def test_rocm_registration_is_ignored_next_to_a_cuda_one():
    tests = [
        _make("tests/e2e/x/test_a.py"),
        _make("tests/e2e/x/test_a.py", backend=HWBackend.ROCM, suite="stage-c-8-gpu-mi350"),
    ]
    assert plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")["suite"] == "stage-c-8-gpu-h100"


def test_unregistered_file_is_a_hard_error():
    with pytest.raises(FileRunError, match="/rerun-test runs only registered test files"):
        plan_file_run([_make("tests/e2e/x/test_a.py")], "tests/e2e/x/test_missing.py", "dev")


def test_rocm_only_file_suggests_explicit_hardware():
    tests = [_make("tests/e2e/x/test_a.py", backend=HWBackend.ROCM, suite="stage-c-8-gpu-mi350")]
    with pytest.raises(FileRunError, match="use /rerun-test .* --hw rocm"):
        plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")


@pytest.mark.parametrize(
    ("suite", "num_gpus"),
    [
        ("stage-c-2-gpu-mi350", 2),
        ("stage-c-4-gpu-mi350", 4),
        ("stage-c-8-gpu-mi350", 8),
    ],
)
def test_explicit_rocm_selects_one_registration_and_its_spur_allocation(suite, num_gpus):
    path = "tests/e2e/x/test_a.py"
    rocm = _make(path, backend=HWBackend.ROCM, suite=suite, est_time=2400, cadence="nightly")
    plan = plan_file_run([_make(path), rocm], path, "", hw="rocm")
    command = shlex.split(plan.pop("execute_command"))
    assert command == [
        "python3",
        "tests/ci/run_suite.py",
        "--hw",
        "rocm",
        "--suite",
        suite,
        "--test-file",
        path,
        "--cadence",
        "release",
        "--timeout-per-file",
        "3000",
    ]
    assert plan == {
        "hw": "rocm",
        "suite": suite,
        "num_gpus": str(num_gpus),
        "runs_on": '["linux-miles-mi35x-spur"]',
        "container_image": "rocm/sgl-dev:miles-rocm10-mi35x",
        "timeout_seconds": "3000",
    }


def test_rocm_uses_the_enabled_registration_and_requested_image():
    path = "tests/e2e/x/test_a.py"
    two = _make(path, backend=HWBackend.ROCM, suite="stage-c-2-gpu-mi350", cadence="nightly")
    plan = plan_file_run([two], path, "debug", hw="rocm")
    assert plan["suite"] == two.suite
    assert plan["num_gpus"] == "2"
    assert plan["container_image"] == "rocm/sgl-dev:debug"
    four = _make(path, backend=HWBackend.ROCM, suite="stage-c-4-gpu-mi350")
    plan = plan_file_run([four, replace(two, disabled="see #1")], path, "", hw="rocm")
    assert plan["suite"] == four.suite


@pytest.mark.parametrize(
    ("suites", "disabled", "message"),
    [
        (["stage-c-2-gpu-mi350", "stage-c-4-gpu-mi350"], None, "multiple ROCM registrations"),
        (["stage-c-2-gpu-mi350"], "see #1", "disabled: see #1"),
        (["stage-c-4-gpu-unknown"], None, "has no runner mapping"),
    ],
)
def test_invalid_rocm_registration_fails_before_runner_allocation(suites, disabled, message):
    path = "tests/e2e/x/test_a.py"
    tests = [_make(path, backend=HWBackend.ROCM, suite=suite, disabled=disabled) for suite in suites]
    with pytest.raises(FileRunError, match=message):
        plan_file_run(tests, path, "", hw="rocm")


def test_explicit_rocm_requires_a_rocm_registration_and_valid_image():
    path = "tests/e2e/x/test_a.py"
    with pytest.raises(FileRunError, match="has no ROCM CI registration"):
        plan_file_run([_make(path)], path, "", hw="rocm")
    with pytest.raises(FileRunError, match="invalid ROCm CI image tag"):
        plan_file_run([_make(path)], path, "rocm/sgl-dev:tag", hw="rocm")


def test_rocm_all_disabled_registrations_report_the_first_reason():
    path = "tests/e2e/x/test_a.py"
    registrations = [
        _make(path, backend=HWBackend.ROCM, suite="stage-c-4-gpu-mi350", disabled="waiting for #1"),
        _make(path, backend=HWBackend.ROCM, suite="stage-c-2-gpu-mi350", disabled="waiting for #2"),
    ]
    with pytest.raises(FileRunError, match="disabled: waiting for #1"):
        plan_file_run(registrations, path, "", hw="rocm")


def test_multiple_cpu_cuda_registrations_are_a_hard_error():
    tests = [
        _make("tests/e2e/x/test_a.py"),
        _make("tests/e2e/x/test_a.py", suite="stage-c-4-gpu-h200"),
    ]
    with pytest.raises(FileRunError, match="multiple CPU/CUDA registrations"):
        plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")


def test_disabled_file_is_a_hard_error():
    tests = [_make("tests/e2e/x/test_a.py", disabled="flaky, see #1")]
    with pytest.raises(FileRunError, match="disabled: flaky"):
        plan_file_run(tests, "tests/e2e/x/test_a.py", "dev")


@pytest.mark.parametrize("tag", ["", "-bad", "a" * 129, "radixark/miles:dev"])
def test_invalid_image_tag_is_a_hard_error(tag):
    with pytest.raises(FileRunError, match="invalid CI image tag"):
        plan_file_run([], "tests/e2e/x/test_a.py", tag)


def test_resolve_reads_the_real_registry():
    # This test file registers itself as a stage-a-cpu CPU test above, so the
    # real registry must resolve it to the CPU plan.
    plan = resolve_file_run("tests/ci/test/test_file_run.py", "dev")
    assert plan["hw"] == "cpu"
    assert plan["suite"] == "stage-a-cpu"


def test_resolve_rejects_a_symlinked_test_file(tmp_path):
    source_root = tmp_path / "source"
    test_root = source_root / "tests" / "fast"
    test_root.mkdir(parents=True)
    payload = source_root / "payload.py"
    payload.write_text("def test_payload(): pass\n")
    (test_root / "test_payload.py").symlink_to(payload)

    with pytest.raises(FileRunError, match="must not be a symlink"):
        resolve_file_run("tests/fast/test_payload.py", "dev", source_root)


def test_resolve_rejects_a_symlinked_tests_root(tmp_path):
    source_root = tmp_path / "source"
    payload_root = source_root / "payload" / "fast"
    payload_root.mkdir(parents=True)
    (payload_root / "test_payload.py").write_text("def test_payload(): pass\n")
    (source_root / "tests").symlink_to(source_root / "payload")

    with pytest.raises(FileRunError, match="must not be a symlink"):
        resolve_file_run("tests/fast/test_payload.py", "dev", source_root)


def test_main_writes_github_outputs(monkeypatch, tmp_path):
    output_path = tmp_path / "github-output"
    monkeypatch.setenv("TEST_FILE", "tests/ci/test/test_file_run.py")
    monkeypatch.setenv("CI_IMAGE_TAG", "")
    monkeypatch.setenv("CI_CLUSTER_BACKEND", "auto")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/miles-copy")

    assert main() == 0
    lines = output_path.read_text().splitlines()
    assert "hw=cpu" in lines
    assert "suite=stage-a-cpu" in lines
    assert "runs_on=" in lines
    assert "container_image=example/miles-copy:dev" in lines
    assert "timeout_seconds=1800" in lines


def test_main_forwards_cluster_backend_from_env(monkeypatch, tmp_path):
    output_path = tmp_path / "github-output"
    source = tmp_path / "source"
    test_file = source / "tests" / "e2e" / "megatron" / "test_dual.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        'register_cuda_ci(est_time=600, suite="stage-c-8-gpu-h200", labels=["megatron"], hardware=["hopper"])\n'
    )
    (source / "tests" / "ci").mkdir()
    shutil.copy(Path(__file__).parents[1] / "labels.py", source / "tests" / "ci" / "labels.py")
    monkeypatch.delenv("CI_HW", raising=False)
    monkeypatch.setenv("TEST_FILE", "tests/e2e/megatron/test_dual.py")
    monkeypatch.setenv("CI_IMAGE_TAG", "")
    monkeypatch.setenv("CI_SOURCE_ROOT", str(source))
    monkeypatch.setenv("CI_CLUSTER_BACKEND", "ray")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/miles-copy")

    assert main() == 0
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["cluster_backend"] == "ray"
    assert "--labels run-on-ray" in outputs["execute_command"]


def test_a_head_registering_a_retired_suite_is_told_to_merge_the_default_branch(tmp_path):
    source = tmp_path / "source"
    test_file = source / "tests" / "e2e" / "deploy" / "test_old.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        'register_cuda_ci(est_time=600, suite="stage-c-8-gpu-h200-k8s", labels=["deploy"], hardware=["hopper"])\n'
    )
    (source / "tests" / "ci").mkdir()
    shutil.copy(Path(__file__).parents[1] / "labels.py", source / "tests" / "ci" / "labels.py")

    with pytest.raises(FileRunError, match="unknown CUDA suite 'stage-c-8-gpu-h200-k8s'.*merge the default branch"):
        resolve_file_run("tests/e2e/deploy/test_old.py", "dev", source)


def test_main_rejects_rocm_file_over_spur_budget_and_reports_the_limit(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_REPOSITORY", "radixark/miles")
    output_path = tmp_path / "github-output"
    source = tmp_path / "source"
    test_file = source / "tests" / "e2e" / "long" / "test_over_budget.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        'register_rocm_ci(est_time=24000, suite="stage-c-4-gpu-mi350", labels=["long"], cadence="nightly")\n'
    )
    (source / "tests" / "ci").mkdir()
    shutil.copy(Path(__file__).parents[1] / "labels.py", source / "tests" / "ci" / "labels.py")
    monkeypatch.setenv("TEST_FILE", "tests/e2e/long/test_over_budget.py")
    monkeypatch.setenv("CI_SOURCE_ROOT", str(source))
    monkeypatch.setenv("CI_HW", "rocm")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    assert main() == 1
    assert output_path.read_text() == "rocm_timeout=30000/9900\n"
    assert "beyond the 9900s ROCm file budget" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("input_tag", "pr_body", "image"),
    [
        ("", "", "rocm/sgl-dev:miles-rocm10-mi35x"),
        (
            "",
            "ci-image-tag: pr-1\nci-rocm-image-tag: miles-rocm10-mi35x-20261113",
            "rocm/sgl-dev:miles-rocm10-mi35x-20261113",
        ),
        ("release-tag", "ci-rocm-image-tag: miles-rocm10-mi35x-20261113", "rocm/sgl-dev:release-tag"),
    ],
)
def test_rocm_image_resolver_follows_the_cuda_order(monkeypatch, tmp_path, input_tag, pr_body, image):
    output_path = tmp_path / "github-output"
    monkeypatch.setenv("INPUT_CI_IMAGE_TAG", input_tag)
    monkeypatch.setenv("PR_BODY", pr_body)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))
    assert rocm_main() == 0
    assert output_path.read_text() == f"container_image={image}\n"


def test_main_fails_closed_on_an_unregistered_file(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_REPOSITORY", "radixark/miles")
    output_path = tmp_path / "github-output"
    monkeypatch.setenv("TEST_FILE", "tests/e2e/test_does_not_exist.py")
    monkeypatch.setenv("CI_IMAGE_TAG", "")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    assert main() == 1
    assert not output_path.exists()
    assert "::error::" in capsys.readouterr().err


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/heads/feature", "refs/tags/main", "refs/heads/Main"])
def test_file_run_requires_default_branch_before_checkout(ref):
    workflow = yaml.safe_load((Path(__file__).parents[3] / ".github/workflows/run-ci-file.yml").read_text())
    guard = workflow["jobs"]["announce-file-run"]["steps"][0]
    assert guard["env"]["DEFAULT_BRANCH"] == "${{ github.event.repository.default_branch }}"
    result = subprocess.run(["bash", "-c", guard["run"]], env={"GITHUB_REF": ref, "DEFAULT_BRANCH": "main"})
    assert result.returncode == (0 if ref == "refs/heads/main" else 1)


def test_target_workflow_keeps_orchestration_trusted_and_checks_out_exact_head() -> None:
    """Resolved file jobs preserve trust boundaries and use the snapshot-aware CUDA entrypoint."""
    root = Path(__file__).parents[3]
    workflow = (root / ".github/workflows/run-ci-file.yml").read_text()
    gpu_workflow = (root / ".github/workflows/_run-ci.yml").read_text()
    cpu_workflow = (root / ".github/workflows/_run-cpu-ci.yml").read_text()

    assert "permissions:\n  contents: read" in workflow
    assert "name: Rerun Test" in workflow
    assert 'run-name: "/rerun-test ' in workflow
    assert workflow.count("actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683") == 4
    assert workflow.count("ref: ${{ inputs.head_sha }}") == 5
    assert workflow.count("plan_already_resolved: true") == 4
    assert "path: pr-source" in workflow
    assert "CI_SOURCE_ROOT: ${{ github.workspace }}/pr-source" in workflow
    assert "run: python3 -S -m tests.ci.file_run" in workflow
    assert "DISPATCHED_SHA" not in workflow
    assert "checkout_ref" not in workflow
    assert "secrets: inherit" not in workflow
    assert "CI_APP_PRIVATE_KEY" not in workflow
    assert (
        "NEON_DATABASE_URL: ${{ needs.resolve-file-run.outputs.same_repo == 'true' && secrets.NEON_DATABASE_URL || '' }}"
    ) in workflow
    assert "NEON_DATABASE_URL: ${{ secrets.NEON_DATABASE_URL }}" not in workflow
    assert "FILE_RUN_HEAD_SHA: ${{ inputs.head_sha }}" in workflow
    assert "same_repo: ${{ steps.announce.outputs.same_repo }}" in workflow
    assert "same_repo: ${{ needs.announce-file-run.outputs.same_repo }}" in workflow
    assert (
        "WANDB_API_KEY: ${{ needs.resolve-file-run.outputs.same_repo == 'true' && secrets.WANDB_API_KEY || '' }}"
    ) in workflow
    rocm = workflow.split("  run-rocm-file:\n", 1)[1].split("  run-cpu-file:\n", 1)[0]
    assert (
        "AMD_WANDB_API_KEY: ${{ needs.resolve-file-run.outputs.same_repo == 'true' && secrets.AMD_WANDB_API_KEY || '' }}"
    ) in rocm
    assert "secrets.WANDB_API_KEY" not in rocm
    assert (
        "HF_TOKEN: ${{ needs.resolve-file-run.outputs.same_repo == 'true' && secrets.HF_TOKEN || '' }}"
    ) in workflow
    assert "WANDB_API_KEY: ${{ secrets.WANDB_API_KEY }}" not in workflow
    assert "HF_TOKEN: ${{ secrets.HF_TOKEN }}" not in workflow
    assert "group: run-ci-file-${{ inputs.pull_number }}-${{ inputs.test_file }}" in workflow
    assert "endsWith(needs.resolve-file-run.outputs.suite, '-b200')" in workflow
    assert "&& 'b200-oma' || format('run-ci-file-execution-{0}-{1}'" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "queue: max" in workflow
    assert "comment_id: ${{ steps.announce.outputs.comment_id }}" in workflow
    assert "id: announce" in workflow
    assert "resolve-file-run:\n    needs: announce-file-run" in workflow
    assert "FILE_RUN_COMMENT_ID: ${{ needs.announce-file-run.outputs.comment_id }}" in workflow
    assert workflow.count("CI_COMMAND_FILE_RUN_STATUS: announce") == 1
    assert workflow.count("CI_COMMAND_FILE_RUN_STATUS: report") == 1
    assert workflow.count("issues: write") == 2
    assert workflow.count("pull-requests: write") == 2
    report_job = workflow.split("  report-file-run:", 1)[1]
    assert "actions: read" in report_job
    assert (
        "needs: [announce-file-run, resolve-file-run, run-cuda-file, run-k8s-file, run-cpu-file, run-rocm-file]"
        in report_job
    )
    assert "FILE_RUN_ROCM_RESULT: ${{ needs.run-rocm-file.result }}" in report_job
    rocm_job = workflow.split("  run-rocm-file:", 1)[1].split("  run-cpu-file:", 1)[0]
    assert "uses: ./.github/workflows/_run-ci-rocm.yml" in rocm_job
    assert "group: rocm-file-run" in rocm_job
    assert "cancel-in-progress: false" in rocm_job
    assert "queue: max" in rocm_job
    assert "inputs.hw == 'rocm' && '-rocm' || ''" in workflow
    assert "FILE_RUN_ROCM_TIMEOUT: ${{ needs.resolve-file-run.outputs.rocm_timeout }}" in report_job
    assert "withhold_runner_secrets: ${{ needs.resolve-file-run.outputs.same_repo != 'true' }}" in rocm_job
    assert "num_gpus: ${{ fromJSON(needs.resolve-file-run.outputs.num_gpus) }}" in rocm_job
    assert "execute_command: ${{ needs.resolve-file-run.outputs.execute_command }}" in rocm_job
    assert "execute_command: ${{ steps.resolve.outputs.execute_command }}" in workflow
    assert "if: always() && needs.announce-file-run.result == 'success'" in report_job
    assert "pytest '${{ inputs.test_file }}' -v -x" in workflow
    # CPU wraps pytest in the file timeout; CUDA hands the resolver's run_suite command the
    # timeout, whose per-file timer covers only the test, as in stage runs.
    cuda_job = workflow.split("  run-cuda-file:", 1)[1].split("  run-rocm-file:", 1)[0]
    assert "timeout --signal" not in cuda_job
    assert workflow.count("execute_command: ${{ needs.resolve-file-run.outputs.execute_command }}") == 3
    assert "needs.resolve-file-run.outputs.executor != 'k8s-workbench'" in cuda_job
    k8s_job = cuda_job.split("  run-k8s-file:", 1)[1]
    assert "needs.resolve-file-run.outputs.executor == 'k8s-workbench'" in k8s_job
    assert "cluster_backend: ${{ needs.resolve-file-run.outputs.cluster_backend }}" in k8s_job
    assert workflow.count("timeout --signal=TERM --kill-after=30s") == 1
    assert workflow.count("'${{ needs.resolve-file-run.outputs.timeout_seconds }}s'") == 1
    for reusable in (gpu_workflow, cpu_workflow):
        assert "plan_already_resolved:" in reusable
        assert "if: ${{ !inputs.plan_already_resolved }}" in reusable
        assert "control_ref" not in reusable
    assert (
        "GITHUB_COMMIT_NAME: ${{ inputs.ref || github.sha }}_"
        "${{ github.event.pull_request.number || github.event.inputs.pull_number || 'non-pr' }}"
    ) in gpu_workflow
