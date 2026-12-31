"""Resolve CI cadence, scope, and fast-fail policy from explicit inputs."""

import json
import os
import re
import sys
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, replace

from tests.ci.hardware import CLUSTER_BACKENDS, CUDA_STAGES, DEFAULT_CLUSTER_BACKEND, KNOWN_ARCHES
from tests.ci.labels import KNOWN_LABELS, PERF_LABEL

REGULAR_CADENCE = "regular"
NIGHTLY_CADENCE = "nightly"
WEEKLY_CADENCE = "weekly"
# Release-branch CI: weekly's full scope, but never writes the rolling perf
# baseline — release branches run frozen dependency SHAs, and letting them
# write baselines would poison the nightly comparisons.
RELEASE_CADENCE = "release"

# The `cadence` a registration may declare: the narrowest one that runs the test.
TEST_CADENCES = frozenset({REGULAR_CADENCE, NIGHTLY_CADENCE, WEEKLY_CADENCE})
_ADMITTED_CADENCES = {
    REGULAR_CADENCE: frozenset({REGULAR_CADENCE}),
    NIGHTLY_CADENCE: frozenset({REGULAR_CADENCE, NIGHTLY_CADENCE}),
    WEEKLY_CADENCE: TEST_CADENCES,
    RELEASE_CADENCE: TEST_CADENCES,
}
CI_CADENCES = frozenset(_ADMITTED_CADENCES)

# The label that puts a PR or a manual dispatch on a cadence; without one the run is regular.
# Broadest first: a PR carrying both runs weekly.
CADENCE_LABELS = {f"run-cadence-{cadence}": cadence for cadence in (WEEKLY_CADENCE, NIGHTLY_CADENCE)}

_RUN_CI_PREFIX = "run-ci-"
# `run-cadence-<cadence>`, `run-on-<arch>` and `run-on-<backend>` lack the `run-ci-` prefix, so
# membership here is what admits them past `_SAFE_RUN_CI_LABEL` and keeps `strip_run_ci_prefix` quiet.
# `run-ci-blackwell-only` matches the prefix regex already and, being absent
# from KNOWN_LABELS, is dropped from the domain set like any other scope label.
_WORKFLOW_ONLY_LABELS = (
    {"bypass-fastfail", *CADENCE_LABELS}
    | {f"run-on-{backend}" for backend in CLUSTER_BACKENDS}
    | {f"run-on-{arch}" for arch in KNOWN_ARCHES}
)

# Scope label selecting the tests that only run on Blackwell. Distinct from
# `run-on-blackwell`: this one runs the Blackwell-exclusive set, that one
# moves whatever it can onto Blackwell.
_BLACKWELL_ONLY_LABEL = "run-ci-blackwell-only"
_SAFE_RUN_CI_LABEL = re.compile(r"^run-ci-[A-Za-z0-9][A-Za-z0-9_.-]*$")

# Stages whose executor cannot run Kubernetes: they run Ray in every run.
_RAY_ONLY_STAGES = tuple(
    sorted(name for name, stage in CUDA_STAGES.items() if "kubernetes" not in stage.cluster_backends)
)

# A scheduled trigger has no policy by itself. Each configured cron must map
# explicitly so a future cadence cannot silently inherit nightly behavior.
# Each row is (cadence, raw labels, skipped stages). The cluster backend alternates
# by day through the label a PR would carry. Sunday's weekly
# pass exists only to give the stages that can run Kubernetes their other backend, so
# the Ray-only stages run weekly scope once, on Saturday; a test supporting one backend
# runs on it both days.
SCHEDULE_POLICIES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "0 15 * * 1,3,5": (NIGHTLY_CADENCE, ("run-on-kubernetes",), ()),
    "0 15 * * 2,4": (NIGHTLY_CADENCE, ("run-on-ray",), ()),
    "0 15 * * 6": (WEEKLY_CADENCE, ("run-on-ray",), ()),
    "0 15 * * 0": (WEEKLY_CADENCE, ("run-on-kubernetes",), _RAY_ONLY_STAGES),
}


@dataclass(frozen=True)
class RunPolicy:
    cadence: str
    include_labels: frozenset[str]
    # The registered cadences this run includes; a test with any other is skipped whatever its labels.
    admitted_cadences: frozenset[str]
    bypass_fastfail: bool
    write_baseline: bool
    # Arches this run executes on; empty means "each test on its own default".
    dispatch_arches: frozenset[str] = frozenset()
    # Whether a test may execute outside its home stage. Only an explicit
    # `run-on-<arch>` sets this, so every other run selects exactly what it does today.
    absorb: bool = False
    # The cluster backends this run asks for. A test runs on each one it and its stage both can,
    # otherwise on a backend the two share (`hardware.CudaStage.run_backends`).
    cluster_backends: tuple[str, ...] = (DEFAULT_CLUSTER_BACKEND,)


@dataclass(frozen=True)
class WorkflowPolicy:
    cadence: str
    raw_labels: tuple[str, ...]
    bypass_fastfail: bool
    skipped_stages: tuple[str, ...]
    needs_stage_b_cpu: bool = True


def strip_run_ci_prefix(raw_labels: Iterable[str]) -> set[str]:
    """Strip the `run-ci-` prefix from each PR-side label.

    Inputs are the canonical PR-side CI label names forwarded by the workflow
    (e.g. `["run-ci-megatron", "run-cadence-nightly"]`). Empty input yields an empty set.
    Known workflow-only labels (`_WORKFLOW_ONLY_LABELS`) are consumed
    elsewhere and skipped silently; any other item missing the `run-ci-`
    prefix is skipped after a `warnings.warn(...)`, because silently
    including it would risk matching the wrong domain label (e.g. bare
    `"megatron"` colliding with a test's domain label by accident).
    """
    stripped: set[str] = set()
    for raw in raw_labels:
        if not raw or raw in _WORKFLOW_ONLY_LABELS:
            continue
        if raw.startswith(_RUN_CI_PREFIX):
            stripped.add(raw[len(_RUN_CI_PREFIX) :])
        else:
            warnings.warn(
                f"--labels entry {raw!r} is missing the expected {_RUN_CI_PREFIX!r} "
                f"prefix; ignoring. Domain labels must be raw `run-ci-<X>` strings.",
                stacklevel=2,
            )
    return stripped


def _labeled_cadence(raw_labels: Iterable[str]) -> str:
    return next((cadence for label, cadence in CADENCE_LABELS.items() if label in raw_labels), REGULAR_CADENCE)


def resolve_policy(cadence: str, raw_labels: set[str]) -> RunPolicy:
    """Resolve selection and within-stage failure behavior from explicit inputs.

    The workflow adapter resolves trigger-specific facts into a cadence and
    raw labels; this function never infers policy from a GitHub event name. A
    test runs iff the run admits the test's cadence and it declares no labels (the CPU
    always-on case) or any of its labels is in the effective include set. GPU
    registrations are validated separately to require a non-empty label set.

    Broad scopes are large include sets:

    - `run-ci-all` includes every registered label.
    - Weekly and release cadences include every registered label; release
      differs from weekly only in never writing the perf baseline.
    - Nightly cadence excludes `long` and `ft-long`.
    - `run-ci-image` excludes `long`, `ft-short`, and `ft-long`.

    Branch order encodes the precedence `run-ci-all` > weekly > nightly >
    `run-ci-image`.

    Explicitly requested `run-ci-<x>` labels are unioned in last, so an
    explicit request always wins over a scope subtraction. A subtraction is
    not a per-test veto: a test carrying a subtracted label still runs when
    another of its labels is included.

    The run asks for each cluster backend a `run-on-<backend>` raw label names,
    and for `DEFAULT_CLUSTER_BACKEND` when none does: a PR carries these as
    labels, a schedule row in `SCHEDULE_POLICIES` as its raw labels.
    """
    if cadence not in CI_CADENCES:
        raise ValueError(f"Unknown CI cadence {cadence!r}; expected one of {sorted(CI_CADENCES)}")
    labeled = _labeled_cadence(raw_labels)
    if labeled not in {REGULAR_CADENCE, cadence}:
        raise ValueError(f"Label 'run-cadence-{labeled}' requires cadence={labeled!r}, got {cadence!r}")

    requested = strip_run_ci_prefix(raw_labels) & set(KNOWN_LABELS)
    blackwell_only = _BLACKWELL_ONLY_LABEL in raw_labels
    if "run-ci-all" in raw_labels or cadence in {WEEKLY_CADENCE, RELEASE_CADENCE}:
        scope = set(KNOWN_LABELS)
    elif cadence == NIGHTLY_CADENCE:
        scope = set(KNOWN_LABELS) - {"long", "ft-long"}
    elif blackwell_only:
        # The arch, not the domain, is the selection here.
        scope = set(KNOWN_LABELS)
    elif "run-ci-image" in raw_labels:
        scope = set(KNOWN_LABELS) - {"long", "ft-short", "ft-long"}
    else:
        scope = set()

    # An explicit `run-on-*` both picks the arches and permits a test to leave
    # its home stage. `run-ci-blackwell-only` picks an arch without permitting
    # that move, which is exactly what makes it mean "the Blackwell-exclusive
    # tests" rather than "everything that can run on Blackwell".
    dispatch_arches = frozenset(arch for arch in KNOWN_ARCHES if f"run-on-{arch}" in raw_labels)
    absorb = bool(dispatch_arches)
    if not dispatch_arches and blackwell_only:
        dispatch_arches = frozenset({"blackwell"})

    full_cadences = {NIGHTLY_CADENCE, WEEKLY_CADENCE, RELEASE_CADENCE}
    return RunPolicy(
        cadence=cadence,
        include_labels=frozenset(scope | requested),
        admitted_cadences=_ADMITTED_CADENCES[cadence],
        bypass_fastfail=cadence in full_cadences or "bypass-fastfail" in raw_labels,
        write_baseline=cadence in {NIGHTLY_CADENCE, WEEKLY_CADENCE},
        dispatch_arches=dispatch_arches,
        absorb=absorb,
        cluster_backends=(
            tuple(backend for backend in CLUSTER_BACKENDS if f"run-on-{backend}" in raw_labels)
            or (DEFAULT_CLUSTER_BACKEND,)
        ),
    )


def registration_matches_selection(
    labels: Iterable[str],
    cadence: str,
    *,
    admitted_cadences: frozenset[str],
    include_labels: Iterable[str],
) -> bool:
    """Return whether one registration is selected by its cadence and labels."""
    if cadence not in admitted_cadences:
        return False
    labels = set(labels) - {PERF_LABEL}
    return not labels or bool(labels & set(include_labels))


def _canonical_pr_labels(pr_labels_json: str) -> tuple[str, ...]:
    try:
        labels = json.loads(pr_labels_json)
    except json.JSONDecodeError as exc:
        raise ValueError("PR labels were not a JSON string array") from exc
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError("PR labels were not a JSON string array")

    return tuple(
        label for label in labels if label in _WORKFLOW_ONLY_LABELS or _SAFE_RUN_CI_LABEL.fullmatch(label) is not None
    )


def _dispatch_labels(labels: str) -> tuple[str, ...]:
    names = tuple(labels.replace(",", " ").split())
    selecting = (
        _WORKFLOW_ONLY_LABELS
        | {"run-ci-all", "run-ci-image", _BLACKWELL_ONLY_LABEL}
        | {_RUN_CI_PREFIX + label for label in KNOWN_LABELS}
    )
    if unknown := [name for name in names if name not in selecting]:
        raise ValueError(
            f"Dispatch labels {unknown} select nothing; use a workflow label, a scope label, "
            "or run-ci-<label> for a label in tests/ci/labels.py"
        )
    return names


def _dispatch_skipped_stages(stages: str) -> tuple[str, ...]:
    names = set(stages.replace(",", " ").split())
    if unknown := sorted(names - set(CUDA_STAGES)):
        raise ValueError(f"Dispatch stages {unknown} are not CUDA stages; choose from {sorted(CUDA_STAGES)}")
    return tuple(sorted(set(CUDA_STAGES) - names)) if names else ()


def resolve_workflow_inputs(
    event_name: str,
    schedule: str,
    pr_labels_json: str,
    cadence_override: str = "",
    dispatch_labels: str = "",
    dispatch_stages: str = "",
) -> WorkflowPolicy:
    """Adapt GitHub trigger facts to the workflow's stable policy outputs.

    `cadence_override` carries an explicit workflow_call cadence input (e.g. a
    release-branch cut requesting a full-scope `release` run). It must win over
    trigger inference: a called workflow inherits the *caller's* event_name, so
    inferring from the trigger would silently degrade a release run to
    `regular` scope.

    A manual dispatch's `labels` input selects as a PR carrying those labels
    would, and its `stages` input skips every CUDA stage it does not name.
    """
    skipped_stages: tuple[str, ...] = ()
    if cadence_override:
        cadence, raw_labels = cadence_override, ()
    elif event_name in ("pull_request", "workflow_dispatch"):
        if event_name == "pull_request":
            raw_labels = _canonical_pr_labels(pr_labels_json)
        else:
            raw_labels = _dispatch_labels(dispatch_labels)
            skipped_stages = _dispatch_skipped_stages(dispatch_stages)
        cadence = _labeled_cadence(raw_labels)
    elif event_name == "schedule":
        try:
            cadence, raw_labels, skipped_stages = SCHEDULE_POLICIES[schedule]
        except KeyError as exc:
            raise ValueError(f"No CI policy is defined for schedule: {schedule}") from exc
    else:
        raise ValueError(f"Unsupported PR Test trigger: {event_name}")

    run_policy = resolve_policy(cadence, set(raw_labels))
    if event_name == "workflow_dispatch" and not run_policy.include_labels:
        raise ValueError(
            f"Dispatch labels {list(raw_labels)} choose no test domain; "
            "add run-cadence-nightly, run-cadence-weekly, run-ci-all (every label), "
            "or run-ci-<label> for a label in tests/ci/labels.py"
        )
    return WorkflowPolicy(
        cadence=cadence,
        raw_labels=raw_labels,
        bypass_fastfail=run_policy.bypass_fastfail,
        skipped_stages=skipped_stages,
    )


def _write_github_outputs(policy: WorkflowPolicy, output_path: str) -> None:
    raw_labels = " ".join(policy.raw_labels)
    bypass_fastfail = str(policy.bypass_fastfail).lower()
    skipped_stages = json.dumps(policy.skipped_stages, separators=(",", ":"))
    needs_cuda_image = str(bool(CUDA_STAGES.keys() - set(policy.skipped_stages))).lower()
    needs_stage_b_cpu = str(policy.needs_stage_b_cpu).lower()
    with open(output_path, "a", encoding="utf-8") as output:
        output.write(f"cadence={policy.cadence}\n")
        output.write(f"raw_labels={raw_labels}\n")
        output.write(f"bypass_fastfail={bypass_fastfail}\n")
        output.write(f"skipped_stages={skipped_stages}\n")
        output.write(f"needs_cuda_image={needs_cuda_image}\n")
        output.write(f"needs_stage_b_cpu={needs_stage_b_cpu}\n")
    print(
        f"Resolved CI policy: cadence={policy.cadence} labels=[{raw_labels}] "
        f"bypass_fastfail={bypass_fastfail} "
        f"skipped_stages={skipped_stages} needs_stage_b_cpu={needs_stage_b_cpu}"
    )


def main() -> int:
    try:
        event_name = os.environ["EVENT_NAME"]
        policy = resolve_workflow_inputs(
            event_name=event_name,
            schedule=os.environ.get("SCHEDULE", ""),
            pr_labels_json=os.environ.get("PR_LABELS_JSON", ""),
            cadence_override=os.environ.get("CADENCE_OVERRIDE", ""),
            dispatch_labels=os.environ.get("DISPATCH_LABELS", ""),
            dispatch_stages=os.environ.get("DISPATCH_STAGES", ""),
        )
        if event_name == "pull_request":
            from tests.ci.ci_register import HWBackend, collect_tests, discover_ci_files
            from tests.ci.stage_selection import read_changed_files, select_skipped_gpu_stages

            changed_files = read_changed_files(os.environ.get("CHANGED_FILES_PATH", ""))
            if changed_files is None:
                print("Changed-file diff is unavailable or empty; all selected GPU stages are treated as affected.")
            registrations = collect_tests(discover_ci_files(), sanity_check=True)
            run_policy = resolve_policy(policy.cadence, set(policy.raw_labels))
            skipped_stages = select_skipped_gpu_stages(
                event_name=event_name,
                changed_files=changed_files,
                registrations=registrations,
                run_policy=run_policy,
                raw_labels=policy.raw_labels,
            )
            needs_stage_b_cpu = any(
                reg.backend == HWBackend.CPU
                and reg.suite == "stage-b-cpu"
                and reg.disabled is None
                and registration_matches_selection(
                    reg.labels,
                    reg.cadence,
                    admitted_cadences=run_policy.admitted_cadences,
                    include_labels=run_policy.include_labels,
                )
                for reg in registrations
            )
            policy = replace(policy, skipped_stages=skipped_stages, needs_stage_b_cpu=needs_stage_b_cpu)
    except ValueError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1

    _write_github_outputs(policy, os.environ["GITHUB_OUTPUT"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
