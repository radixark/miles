"""Contract tests for the shared CI policy and GitHub trigger adapter."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.ci.ci_policy import (
    NIGHTLY_CADENCE,
    REGULAR_CADENCE,
    TEST_CADENCES,
    WEEKLY_CADENCE,
    resolve_policy,
    resolve_workflow_inputs,
)
from tests.ci.ci_register import register_cpu_ci
from tests.ci.hardware import CUDA_STAGES
from tests.ci.stage_selection import PR_GPU_STAGES

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.mark.parametrize(
    ("event_name", "schedule", "labels_json", "cadence", "raw_labels", "bypass_fastfail", "cluster_backends"),
    [
        ("pull_request", "", "[]", REGULAR_CADENCE, (), False, ("kubernetes",)),
        ("pull_request", "", '["run-on-ray"]', REGULAR_CADENCE, ("run-on-ray",), False, ("ray",)),
        (
            "pull_request",
            "",
            '["run-on-ray", "run-on-kubernetes"]',
            REGULAR_CADENCE,
            ("run-on-ray", "run-on-kubernetes"),
            False,
            ("kubernetes", "ray"),
        ),
        (
            "pull_request",
            "",
            json.dumps(["run-ci-megatron", "bypass-fastfail"]),
            REGULAR_CADENCE,
            ("run-ci-megatron", "bypass-fastfail"),
            True,
            ("kubernetes",),
        ),
        (
            "pull_request",
            "",
            json.dumps(
                [
                    "ignored",
                    "run-ci-megatron",
                    "run-cadence-nightly",
                    "run-ci-megatron",
                    "run-ci-a_B.c-d",
                    "run-ci-/unsafe",
                ]
            ),
            NIGHTLY_CADENCE,
            ("run-ci-megatron", "run-cadence-nightly", "run-ci-megatron", "run-ci-a_B.c-d"),
            True,
            ("kubernetes",),
        ),
        (
            "pull_request",
            "",
            '["run-cadence-nightly", "run-cadence-weekly", "run-cadence-release", "nightly"]',
            WEEKLY_CADENCE,
            ("run-cadence-nightly", "run-cadence-weekly"),
            True,
            ("kubernetes",),
        ),
        # Monday, Wednesday, Friday; Tuesday, Thursday; Saturday; Sunday (UTC).
        ("schedule", "0 15 * * 1,3,5", "not JSON", NIGHTLY_CADENCE, ("run-on-kubernetes",), True, ("kubernetes",)),
        ("schedule", "0 15 * * 2,4", "not JSON", NIGHTLY_CADENCE, ("run-on-ray",), True, ("ray",)),
        ("schedule", "0 15 * * 6", "not JSON", WEEKLY_CADENCE, ("run-on-ray",), True, ("ray",)),
        ("schedule", "0 15 * * 0", "not JSON", WEEKLY_CADENCE, ("run-on-kubernetes",), True, ("kubernetes",)),
    ],
)
def test_trigger_facts_resolve_to_stable_workflow_outputs(
    event_name,
    schedule,
    labels_json,
    cadence,
    raw_labels,
    bypass_fastfail,
    cluster_backends,
):
    policy = resolve_workflow_inputs(event_name, schedule, labels_json)

    assert policy.cadence == cadence
    assert policy.raw_labels == raw_labels
    assert policy.bypass_fastfail is bypass_fastfail
    # run_suite.py resolves the requested backends from the forwarded raw labels.
    assert resolve_policy(policy.cadence, set(policy.raw_labels)).cluster_backends == cluster_backends
    # Only Sunday's weekly pass skips stages: the ones that cannot run Kubernetes ran weekly on Saturday.
    if schedule == "0 15 * * 0":
        assert policy.skipped_stages == tuple(
            sorted(name for name, stage in CUDA_STAGES.items() if stage.cluster_backends == ("ray",))
        )
        assert "stage-c-8-gpu-h200" not in policy.skipped_stages
    else:
        assert policy.skipped_stages == ()


@pytest.mark.parametrize("labels_json", ["{", "{}", "null", '["run-ci-megatron", 1]'])
def test_pull_request_rejects_non_string_array_labels(labels_json):
    with pytest.raises(ValueError, match="PR labels were not a JSON string array"):
        resolve_workflow_inputs("pull_request", "", labels_json)


def test_unknown_schedule_is_not_assumed_to_be_nightly():
    with pytest.raises(ValueError, match=r"No CI policy is defined for schedule: 0 0 \* \* 0"):
        resolve_workflow_inputs("schedule", "0 0 * * 0", "[]")


def test_unknown_trigger_is_rejected():
    with pytest.raises(ValueError, match="Unsupported PR Test trigger: push"):
        resolve_workflow_inputs("push", "", "[]")


def test_nightly_label_and_nightly_schedule_share_the_same_run_policy():
    labeled = resolve_workflow_inputs("pull_request", "", '["run-cadence-nightly"]')
    scheduled = resolve_workflow_inputs("schedule", "0 15 * * 1,3,5", "not JSON")

    assert resolve_policy(labeled.cadence, set(labeled.raw_labels)) == resolve_policy(
        scheduled.cadence, set(scheduled.raw_labels)
    )


def test_weekly_schedule_resolves_to_independent_full_policy():
    scheduled = resolve_workflow_inputs("schedule", "0 15 * * 6", "not JSON")
    policy = resolve_policy(scheduled.cadence, set(scheduled.raw_labels))

    assert policy.cadence == WEEKLY_CADENCE
    assert policy.admitted_cadences == TEST_CADENCES
    assert policy.bypass_fastfail is True
    assert policy.write_baseline is True


@pytest.mark.parametrize(
    ("labels_json", "expected_outputs"),
    [
        (
            "[]",
            "existing=value\ncadence=regular\nraw_labels=\nbypass_fastfail=false\n"
            f"skipped_stages={json.dumps(sorted(PR_GPU_STAGES), separators=(',', ':'))}\n"
            "needs_cuda_image=false\n"
            "needs_stage_b_cpu=false\n",
        ),
        (
            '["run-ci-megatron", "run-cadence-nightly", "run-ci-megatron", "ignored"]',
            "existing=value\ncadence=nightly\n"
            "raw_labels=run-ci-megatron run-cadence-nightly run-ci-megatron\n"
            "bypass_fastfail=true\n"
            "skipped_stages=[]\nneeds_cuda_image=true\n"
            "needs_stage_b_cpu=true\n",
        ),
    ],
)
def test_cli_appends_exact_github_outputs(tmp_path, labels_json, expected_outputs):
    repo_root = Path(__file__).resolve().parents[3]
    output_path = tmp_path / "github-output"
    output_path.write_text("existing=value\n")
    env = os.environ.copy()
    env.update(
        {
            "EVENT_NAME": "pull_request",
            "SCHEDULE": "",
            "PR_LABELS_JSON": labels_json,
            "CADENCE_OVERRIDE": "",
            "CHANGED_FILES_PATH": "",
            "GITHUB_OUTPUT": str(output_path),
        }
    )

    result = subprocess.run(
        [sys.executable, "-m", "tests.ci.ci_policy"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert output_path.read_text() == expected_outputs
    assert "Resolved CI policy:" in result.stdout


@pytest.mark.parametrize(
    ("labels_json", "expected_stage_b"),
    [
        ("[]", "false"),
        ('["run-ci-tpu"]', "false"),
        ('["run-ci-algorithm"]', "true"),
        ('["run-ci-rollout"]', "true"),
        ('["run-ci-image"]', "true"),
    ],
)
def test_cli_sets_needs_stage_b_cpu_from_selected_stage_b_tests(tmp_path, labels_json, expected_stage_b):
    repo_root = Path(__file__).resolve().parents[3]
    output_path = tmp_path / "github-output"
    env = os.environ.copy()
    env.update(
        EVENT_NAME="pull_request",
        SCHEDULE="",
        PR_LABELS_JSON=labels_json,
        CADENCE_OVERRIDE="",
        CHANGED_FILES_PATH="",
        GITHUB_OUTPUT=str(output_path),
    )

    result = subprocess.run(
        [sys.executable, "-m", "tests.ci.ci_policy"], cwd=repo_root, env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["needs_stage_b_cpu"] == expected_stage_b


@pytest.mark.parametrize(
    ("event_name", "schedule", "cadence_override"),
    [
        ("schedule", "0 15 * * 1,3,5", ""),
        ("schedule", "0 15 * * 2,4", ""),
        ("schedule", "0 15 * * 6", ""),
        ("schedule", "0 15 * * 0", ""),
        ("workflow_dispatch", "", ""),
        ("push", "", "release"),
    ],
)
def test_non_pr_cli_preserves_image_preparation(tmp_path, event_name, schedule, cadence_override):
    repo_root = Path(__file__).resolve().parents[3]
    output_path = tmp_path / "github-output"
    env = os.environ.copy()
    env.update(
        EVENT_NAME=event_name,
        SCHEDULE=schedule,
        CADENCE_OVERRIDE=cadence_override,
        DISPATCH_LABELS="run-ci-all",
        PR_LABELS_JSON="[]",
        CHANGED_FILES_PATH="",
        GITHUB_OUTPUT=str(output_path),
    )
    result = subprocess.run(
        [sys.executable, "-m", "tests.ci.ci_policy"], cwd=repo_root, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert (outputs["skipped_stages"] == "[]") is (schedule != "0 15 * * 0")
    assert outputs["needs_cuda_image"] == "true"
    assert outputs["needs_stage_b_cpu"] == "true"


def test_cli_fails_for_unknown_schedule(tmp_path):
    repo_root = Path(__file__).resolve().parents[3]
    output_path = tmp_path / "github-output"
    env = os.environ.copy()
    env.update(
        {
            "EVENT_NAME": "schedule",
            "SCHEDULE": "0 0 * * 0",
            "PR_LABELS_JSON": "not JSON",
            "GITHUB_OUTPUT": str(output_path),
        }
    )

    result = subprocess.run(
        [sys.executable, "-m", "tests.ci.ci_policy"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "::error::No CI policy is defined for schedule: 0 0 * * 0" in result.stderr
    assert not output_path.exists()


def test_a_dispatch_selects_as_a_pr_with_its_labels_on_the_stages_it_names():
    policy = resolve_workflow_inputs(
        "workflow_dispatch",
        "",
        "",
        dispatch_labels="run-cadence-nightly run-on-ray",
        dispatch_stages="stage-c-8-gpu-h200",
    )

    assert (policy.cadence, policy.raw_labels) == (NIGHTLY_CADENCE, ("run-cadence-nightly", "run-on-ray"))
    assert resolve_policy(policy.cadence, set(policy.raw_labels)).cluster_backends == ("ray",)
    assert set(policy.skipped_stages) == set(CUDA_STAGES) - {"stage-c-8-gpu-h200"}


@pytest.mark.parametrize(
    ("labels", "stages", "error"),
    [
        ("run-cadence-nightley", "", "select nothing"),
        ("nightly", "", "select nothing"),
        ("run-ci-megatorn", "", "select nothing"),
        ("run-on-ray", "", "choose no test domain"),
        ("", "", "choose no test domain"),
        ("run-cadence-nightly", "stage-c-8-gpu-h300", "not CUDA stages"),
    ],
)
def test_a_dispatch_refuses_what_it_cannot_select(tmp_path, labels, stages, error):
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env.update(
        EVENT_NAME="workflow_dispatch",
        DISPATCH_LABELS=labels,
        DISPATCH_STAGES=stages,
        GITHUB_OUTPUT=str(tmp_path / "github-output"),
    )
    result = subprocess.run(
        [sys.executable, "-m", "tests.ci.ci_policy"], cwd=repo_root, env=env, capture_output=True, text=True
    )

    assert result.returncode == 1
    assert error in result.stderr


def test_a_called_release_run_resolves_without_dispatch_labels():
    # release-branch-cut.yml calls pr-test.yml, whose inherited event_name is workflow_dispatch.
    policy = resolve_workflow_inputs("workflow_dispatch", "", "", cadence_override="release")

    assert policy.cadence == "release"
