"""Unit tests for `run_suite.py`.

These cover the Python-side policy and label pipeline:

* `strip_run_ci_prefix`: empty input, prefix stripping, silent skip of
  workflow-only labels, warning on other non-prefixed inputs.
* `resolve_policy`: explicit cadence + raw labels -> selection and fast-fail.
* The PR workflow seams: one adapter resolves trigger facts and every CUDA/ROCm stage consumes its outputs.
* `filter_tests`: include-set selection, including CPU always-on coverage and
  GPU domain labels; a scope subtraction is not a per-test veto; `perf` selects nothing.
* `run_cpu_tests`: one pytest per CPU suite, each `perf` file alone within its timeout.
* `CI_SUITES`: locked to the current hardware taxonomy.

We build `CIRegistry` instances directly via a small factory rather than
parsing fixture files -- the AST-side validation lives in
`test_ci_register.py`; this module exercises the runtime filter.
"""

import itertools
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import tests.ci.run_suite as run_suite_module
import yaml
from tests.ci.ci_policy import (
    NIGHTLY_CADENCE,
    REGULAR_CADENCE,
    RELEASE_CADENCE,
    SCHEDULE_POLICIES,
    WEEKLY_CADENCE,
    resolve_policy,
    strip_run_ci_prefix,
)
from tests.ci.ci_register import CIRegistry, HWBackend, collect_tests, discover_ci_files, register_cpu_ci
from tests.ci.labels import KNOWN_LABELS
from tests.ci.run_suite import CI_SUITES, backend_partition, build_cpu_pytest_cmd, cluster_backend_groups, filter_tests
from tests.ci.stage_selection import PR_GPU_STAGES

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])


def _make(
    filename: str,
    *,
    backend: HWBackend = HWBackend.CUDA,
    suite: str = "stage-c-8-gpu-h100",
    labels: list[str] | None = None,
    est_time: float = 60.0,
    cadence: str = REGULAR_CADENCE,
    disabled: str | None = None,
    hardware: list[str] | None = None,
    cluster_backends: tuple[str, ...] = ("kubernetes", "ray"),
) -> CIRegistry:
    """Minimal `CIRegistry` factory for filter tests.

    CUDA fixtures default to the `megatron` domain and to Hopper-only support;
    CPU fixtures default to the always-on empty label set and no arch.
    """
    if labels is None:
        labels = [] if backend == HWBackend.CPU else ["megatron"]
    if hardware is None:
        hardware = ["hopper"] if backend == HWBackend.CUDA else []
    return CIRegistry(
        backend=backend,
        filename=filename,
        est_time=est_time,
        suite=suite,
        labels=list(labels),
        hardware=list(hardware),
        cadence=cadence,
        disabled=disabled,
        implicit=False,
        cluster_backends=cluster_backends,
    )


# --- build_cpu_pytest_cmd: -x gated on continue_on_error --------------------


class TestBuildCpuPytestCmd:
    def test_x_present_by_default(self):
        # A regular run stops at the first failure by default.
        cmd = build_cpu_pytest_cmd(["tests/fast/a.py", "tests/fast/b.py"], continue_on_error=False)
        assert "-x" in cmd

    def test_x_dropped_on_continue_on_error(self):
        # bypass-fastfail passes --continue-on-error -> run every file to the end.
        cmd = build_cpu_pytest_cmd(["tests/fast/a.py", "tests/fast/b.py"], continue_on_error=True)
        assert "-x" not in cmd
        assert cmd[0] == "pytest"
        assert "tests/fast/a.py" in cmd and "tests/fast/b.py" in cmd

    def test_a_directory_is_never_returned_to_after_its_parent(self):
        """pytest loads a directory's conftest when it first reaches it. Naming that directory again
        after its parent leaves the second visit's tests without their own conftest's fixtures, which
        reads as `fixture ... not found` on tests that have always had one."""
        cmd = build_cpu_pytest_cmd(
            [
                "tests/fast/backends/megatron_utils/test_actor.py",
                "tests/fast/backends/test_fsdp_routing_replay.py",
                "tests/fast/backends/megatron_utils/test_model.py",
            ],
            continue_on_error=True,
        )

        directories = [name.rsplit("/", 1)[0] for name in cmd if name.endswith(".py")]
        assert len(set(directories)) == len(list(itertools.groupby(directories)))


# --- run_cpu_tests: each perf file runs alone within its timeout ------------


def _bench(filename: str, *, labels: list[str]) -> CIRegistry:
    return _make(filename, backend=HWBackend.CPU, suite="stage-b-cpu", labels=labels, est_time=400)


class TestRunCpuTests:
    BENCH = "tests/fast/rollout/test_bench.py"
    OTHER = "tests/fast/rollout/test_other.py"
    BOUNDED_BENCH = ["timeout", "--signal=TERM", "--kill-after=30s", "500s", "pytest", BENCH, "-v", "-x"]

    @staticmethod
    def _record_calls(monkeypatch, returncodes):
        calls = []

        def fake_call(cmd):
            calls.append(cmd)
            return returncodes[len(calls) - 1]

        monkeypatch.setattr(run_suite_module.subprocess, "call", fake_call)
        return calls

    def _tests(self):
        return [_bench(self.BENCH, labels=["rollout", "perf"]), _bench(self.OTHER, labels=["rollout"])]

    def test_perf_file_runs_alone_within_its_estimate(self, monkeypatch):
        calls = self._record_calls(monkeypatch, [0, 0])
        assert run_suite_module.run_cpu_tests(self._tests(), 1800, continue_on_error=False) == 0
        assert calls == [["pytest", self.OTHER, "-v", "-x"], self.BOUNDED_BENCH]

    @pytest.mark.parametrize(("continue_on_error", "runs"), [(False, 1), (True, 2)])
    def test_earlier_failure_keeps_fast_fail(self, monkeypatch, continue_on_error, runs):
        calls = self._record_calls(monkeypatch, [1, 0])
        assert run_suite_module.run_cpu_tests(self._tests(), 1800, continue_on_error) == 1
        assert len(calls) == runs

    def test_expired_estimate_fails_the_suite(self, monkeypatch, capsys):
        calls = self._record_calls(monkeypatch, [124])
        tests = [_bench(self.BENCH, labels=["rollout", "perf"])]
        assert run_suite_module.run_cpu_tests(tests, 1800, continue_on_error=False) == 124
        assert calls == [self.BOUNDED_BENCH]
        assert f"TIMEOUT: {self.BENCH} after 500 seconds" in capsys.readouterr().out

    def test_slow_stage_a_files_emit_github_warning_without_failing(self, monkeypatch, capsys):
        slow_implicit = CIRegistry(
            backend=HWBackend.CPU,
            filename="tests/fast/test_slow_implicit.py",
            est_time=1.0,
            suite="stage-a-cpu",
            labels=[],
            implicit=True,
        )
        slow_explicit = _make(
            "tests/fast/test_slow_explicit.py",
            backend=HWBackend.CPU,
            suite="stage-a-cpu",
            labels=[],
            est_time=20.0,
        )
        fast = _make(
            "tests/fast/test_ok.py",
            backend=HWBackend.CPU,
            suite="stage-a-cpu",
            labels=[],
            est_time=1.0,
        )
        recorded_cmds: list[list[str]] = []

        def fake_call(cmd):
            recorded_cmds.append(cmd)
            junit_arg = next(arg for arg in cmd if arg.startswith("--junitxml="))
            xml_path = Path(junit_arg.split("=", 1)[1])
            xml_path.write_text(
                '<?xml version="1.0" encoding="utf-8"?>'
                '<testsuites><testsuite name="pytest">'
                '<testcase file="tests/fast/test_slow_implicit.py" name="a" time="20.5" />'
                '<testcase file="tests/fast/test_slow_implicit.py" name="b" time="15.0" />'
                '<testcase file="tests/fast/test_slow_explicit.py" name="a" time="42.2" />'
                '<testcase file="tests/fast/test_ok.py" name="a" time="30.0" />'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            return 0

        monkeypatch.setattr(run_suite_module.subprocess, "call", fake_call)
        rc = run_suite_module.run_cpu_tests(
            [slow_implicit, slow_explicit, fast],
            1800,
            continue_on_error=False,
            warn_slow_threshold_s=30,
        )
        assert rc == 0
        assert len(recorded_cmds) == 1
        assert "-o" in recorded_cmds[0] and "junit_family=xunit1" in recorded_cmds[0]
        warning_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("::warning ")]
        assert len(warning_lines) == 2
        assert "file=tests/fast/test_slow_explicit.py::" in warning_lines[0]
        assert "42.2s in stage-a-cpu (budget: 30s, est_time=20s)" in warning_lines[0]
        assert "file=tests/fast/test_slow_implicit.py::" in warning_lines[1]
        assert "35.5s in stage-a-cpu (budget: 30s, est_time=1s (implicit))" in warning_lines[1]

    def test_missing_junit_xml_does_not_mask_pytest_result(self, monkeypatch, capsys):
        monkeypatch.setattr(run_suite_module.subprocess, "call", lambda cmd: 2)
        fast = _make("tests/fast/test_ok.py", backend=HWBackend.CPU, suite="stage-a-cpu", labels=[], est_time=1.0)
        rc = run_suite_module.run_cpu_tests([fast], 1800, continue_on_error=False, warn_slow_threshold_s=30)
        assert rc == 2
        assert "::warning " not in capsys.readouterr().out

    @pytest.mark.parametrize(("suite", "expected_threshold"), [("stage-a-cpu", 30), ("stage-b-cpu", None)])
    def test_run_a_suite_enables_slow_warning_only_for_stage_a_cpu(self, monkeypatch, suite, expected_threshold):
        reg = _make(
            "tests/fast/test_sample.py",
            backend=HWBackend.CPU,
            suite=suite,
            labels=[] if suite == "stage-a-cpu" else ["algorithm"],
            est_time=10.0 if suite == "stage-a-cpu" else 60.0,
        )
        seen: dict[str, object] = {}

        def fake_run_cpu_tests(ci_tests, timeout_per_file, continue_on_error, *, warn_slow_threshold_s=None):
            seen["warn_slow_threshold_s"] = warn_slow_threshold_s
            return 0

        monkeypatch.setattr(run_suite_module, "discover_ci_files", lambda: [reg.filename])
        monkeypatch.setattr(run_suite_module, "collect_tests", lambda files, sanity_check=True: [reg])
        monkeypatch.setattr(run_suite_module, "run_cpu_tests", fake_run_cpu_tests)
        args = SimpleNamespace(
            hw="cpu",
            suite=suite,
            cadence=REGULAR_CADENCE,
            labels=[] if suite == "stage-a-cpu" else ["run-ci-algorithm"],
            match_all_labels=False,
            continue_on_error=False,
            test_file=None,
            auto_partition_id=None,
            auto_partition_size=None,
            github_output=None,
            list_only=False,
            timeout_per_file=1800,
        )
        assert run_suite_module.run_a_suite(args) == 0
        assert seen["warn_slow_threshold_s"] == expected_threshold


# --- CI_SUITES locked to the stage taxonomy ---------------------------------


class TestCISuites:
    def test_cpu_suites_exact(self):
        assert CI_SUITES[HWBackend.CPU] == ["stage-a-cpu", "stage-b-cpu"]

    def test_cuda_suites_exact(self):
        assert CI_SUITES[HWBackend.CUDA] == [
            "stage-b-2-gpu-h200",
            "stage-c-8-gpu-h100",
            "stage-c-8-gpu-h200",
            "stage-c-4-gpu-h200",
            "stage-c-2-gpu-h200",
            "stage-c-4-gpu-b200",
            "stage-c-8-gpu-b200",
        ]

    def test_rocm_suites_include_the_pr_stage(self):
        """The trusted ROCm PR workflow can request the suite its stage runs."""
        assert "stage-c-4-gpu-mi350" in CI_SUITES[HWBackend.ROCM]

    def test_no_legacy_suite_names_remain(self):
        legacy = {
            "stage-a-fast",
            "stage-b-fast-1-gpu",
            "stage-b-fast-gpu",
            "stage-b-short-8-gpu",
            "stage-b-sglang-8-gpu",
            "stage-b-8-gpu-h100",
            "stage-c-fsdp-8-gpu",
            "stage-c-megatron-8-gpu",
            "stage-c-precision-8-gpu",
            "stage-c-ckpt-8-gpu",
            "stage-c-long-8-gpu",
            "stage-c-lora-8-gpu",
            "stage-c-all",
        }
        all_suites = {s for suites in CI_SUITES.values() for s in suites}
        assert legacy.isdisjoint(all_suites), f"Legacy suite name(s) still present: {legacy & all_suites}"


# --- `strip_run_ci_prefix` direct tests -------------------------------------


class TestStripRunCiPrefix:
    def test_empty_input_yields_empty_set(self):
        assert strip_run_ci_prefix([]) == set()

    def test_single_prefixed_label_stripped(self):
        assert strip_run_ci_prefix(["run-ci-megatron"]) == {"megatron"}

    def test_multiple_prefixed_labels_stripped(self):
        assert strip_run_ci_prefix(["run-ci-megatron", "run-ci-fsdp"]) == {"megatron", "fsdp"}

    def test_duplicate_inputs_deduplicate(self):
        assert strip_run_ci_prefix(["run-ci-megatron", "run-ci-megatron"]) == {"megatron"}

    def test_non_prefixed_input_warns_and_is_skipped(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = strip_run_ci_prefix(["megatron"])
        assert result == set(), "non-prefixed entries must be dropped, not silently included"
        assert len(caught) == 1
        assert "missing" in str(caught[0].message)
        assert "run-ci-" in str(caught[0].message)

    def test_mixed_inputs_keep_only_prefixed(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = strip_run_ci_prefix(["run-ci-megatron", "fsdp", "run-ci-short"])
        assert result == {"megatron", "short"}
        assert len(caught) == 1  # only the bare `fsdp` warns

    def test_empty_string_entries_skipped_without_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = strip_run_ci_prefix(["", "run-ci-megatron"])
        assert result == {"megatron"}
        assert len(caught) == 0

    def test_workflow_only_labels_skipped_without_warning(self):
        # `run-cadence-*` / `bypass-fastfail` are cadence/behavior switches consumed
        # by the resolved policy, not malformed domain labels.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = strip_run_ci_prefix(
                ["run-cadence-nightly", "run-cadence-weekly", "bypass-fastfail", "run-ci-megatron"]
            )
        assert result == {"megatron"}
        assert len(caught) == 0


# --- resolve_policy: explicit cadence, scope, and fast-fail ------------------


_ALL = set(KNOWN_LABELS)


class TestResolvePolicy:
    @pytest.mark.parametrize(
        ("cadence", "labels", "expected", "bypass"),
        [
            (REGULAR_CADENCE, set(), set(), False),
            (REGULAR_CADENCE, {"run-ci-megatron"}, {"megatron"}, False),
            (REGULAR_CADENCE, {"bypass-fastfail"}, set(), True),
            (REGULAR_CADENCE, {"run-ci-image"}, _ALL - {"long", "ft-short", "ft-long"}, False),
            (REGULAR_CADENCE, {"run-ci-all"}, _ALL, False),
            (REGULAR_CADENCE, {"run-ci-image", "run-ci-all"}, _ALL, False),
            (NIGHTLY_CADENCE, set(), _ALL - {"long", "ft-long"}, True),
            (NIGHTLY_CADENCE, {"run-cadence-nightly"}, _ALL - {"long", "ft-long"}, True),
            (NIGHTLY_CADENCE, {"run-ci-image", "run-cadence-nightly"}, _ALL - {"long", "ft-long"}, True),
            (NIGHTLY_CADENCE, {"run-cadence-nightly", "run-ci-all"}, _ALL, True),
            (WEEKLY_CADENCE, set(), _ALL, True),
            (WEEKLY_CADENCE, {"run-ci-image"}, _ALL, True),
            (WEEKLY_CADENCE, {"run-cadence-weekly"}, _ALL, True),
            (WEEKLY_CADENCE, {"run-cadence-weekly", "run-cadence-nightly"}, _ALL, True),
            (RELEASE_CADENCE, set(), _ALL, True),
            (RELEASE_CADENCE, {"run-ci-image"}, _ALL, True),
        ],
    )
    def test_selection_and_fastfail(self, cadence, labels, expected, bypass):
        policy = resolve_policy(cadence, labels)
        assert policy.cadence == cadence
        assert policy.include_labels == expected
        scheduled_cadence = cadence in {NIGHTLY_CADENCE, WEEKLY_CADENCE}
        assert policy.bypass_fastfail is bypass
        # Release runs weekly's scope, but its frozen dependency SHAs must
        # never write the rolling perf baseline.
        assert policy.write_baseline is scheduled_cadence

    @pytest.mark.parametrize(
        ("labels", "dispatch", "absorb"),
        [
            (set(), frozenset(), False),
            ({"run-ci-megatron"}, frozenset(), False),
            ({"run-cadence-nightly"}, frozenset(), False),
            ({"run-on-hopper"}, frozenset({"hopper"}), True),
            ({"run-on-blackwell"}, frozenset({"blackwell"}), True),
            ({"run-on-hopper", "run-on-blackwell"}, frozenset({"hopper", "blackwell"}), True),
            # An arch without permission to leave home: the Blackwell-exclusive set.
            ({"run-ci-blackwell-only"}, frozenset({"blackwell"}), False),
            # An explicit `run-on-*` outranks it and re-enables routing.
            ({"run-ci-blackwell-only", "run-on-blackwell"}, frozenset({"blackwell"}), True),
        ],
    )
    def test_dispatch_resolution(self, labels, dispatch, absorb):
        cadence = NIGHTLY_CADENCE if "run-cadence-nightly" in labels else REGULAR_CADENCE
        policy = resolve_policy(cadence, labels)
        assert policy.dispatch_arches == dispatch
        assert policy.absorb is absorb

    def test_blackwell_only_selects_every_domain(self):
        # The arch is the selection, so no domain label may narrow it away.
        assert resolve_policy(REGULAR_CADENCE, {"run-ci-blackwell-only"}).include_labels == _ALL

    def test_scheduled_cadences_never_absorb(self):
        # Cron runs carry no labels, so nightly and weekly keep every test on
        # its home stage no matter how widely it is tagged.
        for cadence in (NIGHTLY_CADENCE, WEEKLY_CADENCE, RELEASE_CADENCE):
            policy = resolve_policy(cadence, set())
            assert policy.absorb is False
            assert policy.dispatch_arches == frozenset()

    def test_unknown_cadence_rejected(self):
        with pytest.raises(ValueError, match="Unknown CI cadence 'hourly'"):
            resolve_policy("hourly", set())

    def test_nightly_tag_and_explicit_cadence_converge(self):
        assert resolve_policy(NIGHTLY_CADENCE, {"run-cadence-nightly"}) == resolve_policy(NIGHTLY_CADENCE, set())

    @pytest.mark.parametrize(
        ("cadence", "label"),
        [
            (REGULAR_CADENCE, "run-cadence-nightly"),
            (REGULAR_CADENCE, "run-cadence-weekly"),
            (NIGHTLY_CADENCE, "run-cadence-weekly"),
        ],
    )
    def test_cadence_label_requires_its_resolved_cadence(self, cadence, label):
        with pytest.raises(ValueError, match=f"'{label}' requires cadence="):
            resolve_policy(cadence, {label})

    @pytest.mark.parametrize(
        ("cadence", "labels", "expected"),
        [
            (REGULAR_CADENCE, {"run-ci-image", "run-ci-long"}, _ALL - {"ft-short", "ft-long"}),
            (REGULAR_CADENCE, {"run-ci-image", "run-ci-ft-short"}, _ALL - {"long", "ft-long"}),
            (NIGHTLY_CADENCE, {"run-cadence-nightly", "run-ci-long"}, _ALL - {"ft-long"}),
            (NIGHTLY_CADENCE, {"run-cadence-nightly", "run-ci-ft-long"}, _ALL - {"long"}),
            (REGULAR_CADENCE, {"run-ci-image", "run-ci-ft-short", "run-ci-ft-long"}, _ALL - {"long"}),
            (NIGHTLY_CADENCE, {"run-ci-ft-long"}, _ALL - {"long"}),
        ],
    )
    def test_explicit_domain_label_wins_over_scope_subtraction(self, cadence, labels, expected):
        assert resolve_policy(cadence, labels).include_labels == expected

    @pytest.mark.parametrize(
        ("cadence", "labels"),
        [
            (REGULAR_CADENCE, set()),
            (REGULAR_CADENCE, {"run-ci-megatron", "run-ci-typo", "bypass-fastfail"}),
            (REGULAR_CADENCE, {"run-ci-image", "run-ci-ft-short"}),
            (NIGHTLY_CADENCE, set()),
            (WEEKLY_CADENCE, set()),
            (RELEASE_CADENCE, set()),
        ],
    )
    def test_include_set_stays_inside_known_labels(self, cadence, labels):
        # The include set is drawn from the registry only: scope-label
        # stripping artifacts (`image`, `all`) and typo'd requests must not
        # leak in, and scope subtractions must name real registry labels.
        assert resolve_policy(cadence, labels).include_labels <= _ALL


# --- pr-test.yml seam: one trigger adapter, shared stage inputs ---------------


class TestWorkflowScopeSeam:
    @staticmethod
    def _workflow() -> str:
        return (Path(__file__).resolve().parents[3] / ".github" / "workflows" / "pr-test.yml").read_text()

    @staticmethod
    def _reusable_workflow(name: str) -> str:
        return (Path(__file__).resolve().parents[3] / ".github" / "workflows" / name).read_text()

    def test_every_stage_consumes_resolved_policy(self):
        workflow = self._workflow()
        commands = workflow.split("execute_command:")[1:]
        assert len(commands) == 7, "stage inventory changed; update this lock test"
        for block in commands:
            cmd = block.split("secrets:")[0]
            assert "--cadence ${{ needs.resolve-ci-policy.outputs.cadence }}" in cmd
            assert "--labels ${{ needs.resolve-ci-policy.outputs.raw_labels }}" in cmd
            assert "--event-name" not in cmd
            assert "--continue-on-error" not in cmd

        b200_workflow = self._reusable_workflow("_run-ci-b200.yml")
        assert "cadence: ${{ inputs.cadence }}" in b200_workflow
        assert "raw_labels: ${{ inputs.raw_labels }}" in b200_workflow
        b200_commands = self._reusable_workflow("_run-ci-b200-batch.yml").split("execute_command:")[1:]
        assert len(b200_commands) == 1
        for block in b200_commands:
            cmd = block.split("secrets:")[0]
            assert "--cadence ${{ inputs.cadence }}" in cmd
            assert "--labels ${{ inputs.raw_labels }}" in cmd
            assert "--event-name" not in cmd
            assert "--continue-on-error" not in cmd

    def test_stage_b_cpu_waits_for_stage_a_without_requiring_an_image(self):
        workflow = self._workflow()
        stage_a = workflow.split("  stage-a-cpu:", 1)[1].split("  stage-b-cpu:", 1)[0]
        stage_b = workflow.split("  stage-b-cpu:", 1)[1].split("  stage-b-2-gpu-h200:", 1)[0]

        assert "needs: [resolve-ci-policy]" in stage_a
        assert "needs: [resolve-ci-policy, stage-a-cpu]" in stage_b
        assert "if: needs.resolve-ci-policy.outputs.needs_stage_b_cpu == 'true'" in stage_b
        # Without always(), GitHub still skips stage-b-cpu when stage-a-cpu fails.
        assert "always()" not in stage_b
        assert "bypass_fastfail" not in stage_b
        assert "resolve-ci-image" not in stage_a
        assert "resolve-ci-image" not in stage_b

    def test_cpu_reusable_workflow_plans_before_heavy_setup_and_guards_disk_cleanup(self):
        cpu_workflow = yaml.safe_load(self._reusable_workflow("_run-cpu-ci.yml"))
        steps = cpu_workflow["jobs"]["run-cpu"]["steps"]
        names = [step["name"] for step in steps]
        plan_idx = names.index("Resolve suite plan")
        for heavy in (
            "Free disk space",
            "Checkout sglang",
            "Checkout Megatron-LM",
            "Install dependencies",
            "Run tests",
        ):
            heavy_idx = names.index(heavy)
            assert plan_idx < heavy_idx, f"{heavy} should run after Resolve suite plan"
            assert "steps.plan.outputs.has_tests == 'true'" in steps[heavy_idx]["if"]
        plan_step = steps[plan_idx]
        assert plan_step["id"] == "plan"
        assert '--list-only --github-output "$GITHUB_OUTPUT"' in plan_step["run"]
        free_disk = steps[names.index("Free disk space")]
        assert 'if [ "$avail_gb" -lt 40 ]; then' in free_disk["run"]

    def test_non_default_base_pr_needs_run_ci_label(self):
        policy_gate = self._workflow().split("  resolve-ci-policy:", 1)[1].split("    runs-on:", 1)[0]

        assert "github.event.pull_request.base.ref == github.event.repository.default_branch" in policy_gate
        assert "contains(toJSON(github.event.pull_request.labels.*.name), '\"run-ci')" in policy_gate
        assert "github.event_name != 'pull_request'" in policy_gate

    def test_cpu_and_gpu_stages_use_dedicated_reusable_workflows(self):
        workflow = self._workflow()
        assert workflow.count("uses: ./.github/workflows/_run-cpu-ci.yml") == 2
        assert workflow.count("uses: ./.github/workflows/_run-ci.yml") == 4
        assert workflow.count("uses: ./.github/workflows/_run-ci-k8s.yml") == 1
        assert workflow.count("uses: ./.github/workflows/_run-ci-b200.yml") == 1
        # One call per PR image architecture.
        assert workflow.count("uses: ./.github/workflows/_build-pr-ci-image.yml") == 2
        assert "cpu_runner" not in workflow

        gpu_workflow = self._reusable_workflow("_run-ci.yml")
        b200_workflow = self._reusable_workflow("_run-ci-b200.yml")
        cpu_workflow = self._reusable_workflow("_run-cpu-ci.yml")
        docker_workflow = self._reusable_workflow("_build-pr-ci-image.yml")
        job_id_pattern = r"^  ([A-Za-z_][A-Za-z0-9_-]*):$"
        gpu_jobs = re.findall(job_id_pattern, gpu_workflow.split("\njobs:\n", 1)[1], re.MULTILINE)
        cpu_jobs = re.findall(job_id_pattern, cpu_workflow.split("\njobs:\n", 1)[1], re.MULTILINE)
        docker_jobs = re.findall(job_id_pattern, docker_workflow.split("\njobs:\n", 1)[1], re.MULTILINE)
        assert gpu_jobs == ["plan", "run"]
        assert b200_workflow.count("uses: ./.github/workflows/_run-ci-b200-batch.yml") == 1
        assert self._reusable_workflow("_run-ci-b200-batch.yml").count("uses: ./.github/workflows/_run-ci.yml") == 1
        assert cpu_jobs == ["run-cpu"]
        assert docker_jobs == ["docker-decide", "docker-build"]
        assert "cpu_runner" not in gpu_workflow
        assert "cpu_runner" not in cpu_workflow

    @pytest.mark.parametrize(
        "caller",
        ["release-branch-cut.yml", "pr-test.yml", "pr-test-rocm.yml", "_run-ci-b200.yml", "_run-ci-b200-batch.yml"],
    )
    def test_ci_calls_forward_only_declared_secrets(self, caller):
        for name, job in yaml.safe_load(self._reusable_workflow(caller))["jobs"].items():
            if "uses" not in job:
                continue
            callee = yaml.safe_load(self._reusable_workflow(Path(job["uses"]).name))
            triggers = callee.get("on", callee.get(True))
            declared = triggers["workflow_call"].get("secrets", {})
            # Release runs consume a frozen image and need no registry credentials.
            keys = (
                {"HF_TOKEN", "WANDB_API_KEY", "NEON_DATABASE_URL"}
                if caller == "release-branch-cut.yml"
                else set(declared)
            )
            assert keys <= declared.keys()
            assert job["secrets"] == {key: "${{ secrets." + key + " }}" for key in keys}, name

    @pytest.mark.parametrize(
        "workflow", ["_run-cpu-ci.yml", "_run-ci.yml", "_run-ci-k8s.yml", "pre-commit.yml", "wheel-smoke.yml"]
    )
    def test_pr_checkouts_leave_no_credentials_and_only_test_steps_receive_secrets(self, workflow):
        config = yaml.safe_load(self._reusable_workflow(workflow))
        assert "secrets." not in str(config.get("env", {}))
        for job in config["jobs"].values():
            assert "secrets." not in str(job.get("env", {}))
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    assert step["with"]["persist-credentials"] is False
                if step.get("name") != "Run tests":
                    assert "secrets." not in str(step)

    @pytest.mark.parametrize("job", ["check-upstream", "push-variants", "build-and-push"])
    def test_docker_build_checkouts_leave_no_credentials(self, job):
        steps = yaml.safe_load(self._reusable_workflow("docker-build.yml"))["jobs"][job]["steps"]
        checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]
        assert checkouts
        assert all(step["with"]["persist-credentials"] is False for step in checkouts)

    def test_docker_build_waits_for_cpu_gate_and_preserves_bypass(self):
        workflow = self._workflow()
        caller = workflow.split("  docker-build-amd64:", 1)[1].split("  resolve-ci-image-amd64:", 1)[0]

        assert "needs: [resolve-ci-policy, stage-a-cpu]" in caller
        assert "always() && !cancelled()" in caller
        assert "github.event.action != 'closed'" in caller
        assert "needs.resolve-ci-policy.result == 'success'" in caller
        assert "needs.stage-a-cpu.result == 'success'" in caller
        assert "needs.resolve-ci-policy.outputs.bypass_fastfail == 'true'" in caller
        assert "needs.stage-a-cpu.result == 'failure'" not in caller
        assert "stage-b-cpu" not in caller
        assert "uses: ./.github/workflows/_build-pr-ci-image.yml" in caller

    def test_docker_build_body_lives_in_reusable_workflow(self):
        workflow = self._workflow()
        reusable = self._reusable_workflow("_build-pr-ci-image.yml")

        assert "  docker-decide:" not in workflow
        assert "value: ${{ jobs.docker-build.outputs.built }}" in reusable
        assert "value: ${{ jobs.docker-build.outputs.tag_available }}" in reusable
        assert "needs: [docker-decide]" in reusable
        # Rebuilds follow the build inputs, not whether the PR diff touched them.
        assert 'python3 docker/image_inputs.py --variant "$VARIANT" --rev HEAD^1' in reusable
        assert "python3 docker/image_inputs.py --read-label" in reusable
        assert "github.event.pull_request.head.repo.full_name == github.repository" in reusable
        # The architecture picks the variant and tag from docker/image_inputs.py.
        assert 'python3 docker/image_inputs.py --pr "$PR_NUMBER" --arch "$ARCH"' in reusable
        assert (
            'python3 docker/build.py --variant "$VARIANT" --image-tag custom --custom-tag "$TAG" --image-repo "$GITHUB_REPOSITORY" --push'
            in reusable
        )

    def test_docker_decision_logs_in_only_for_tag_inspection(self):
        reusable = self._reusable_workflow("_build-pr-ci-image.yml")
        decide_job = reusable.split("  docker-decide:", 1)[1].split("  docker-build:", 1)[0]

        compare = decide_job.index('python3 docker/image_inputs.py --variant "$VARIANT" --rev HEAD^1')
        login = decide_job.index("- name: Login to Docker Hub")
        inspect = decide_job.index("docker buildx imagetools inspect")
        assert compare < login < inspect
        assert "if: steps.prepare.outputs.inspect_tag == 'true'" in decide_job

    def test_release_without_a_pr_skips_registry_inspection_and_build(self, tmp_path):
        jobs = yaml.safe_load(self._reusable_workflow("_build-pr-ci-image.yml"))["jobs"]
        steps = jobs["docker-decide"]["steps"]

        def run(step_id, **env):
            step = next(step for step in steps if step.get("id") == step_id)
            output = tmp_path / step_id
            subprocess.run(["bash", "-ec", step["run"]], env={"GITHUB_OUTPUT": str(output), **env}, check=True)
            return dict(line.split("=", 1) for line in output.read_text().splitlines())

        compare = run("compare", BASE_SHA="")
        prepare = run("prepare", ELIGIBLE=compare["eligible"])
        assert prepare["inspect_tag"] == "false"
        decision = run("decide", INSPECT_TAG=prepare["inspect_tag"], FORCE_REBUILD=prepare["force_rebuild"])
        assert decision["rebuild"] == "false"
        assert "needs.docker-decide.outputs.rebuild == 'true'" in jobs["docker-build"]["env"]["BUILD"]
        login = next(
            step for step in jobs["docker-build"]["steps"] if step.get("uses", "").startswith("docker/login-action@")
        )
        assert login["if"] == "env.BUILD == 'true'"

    def test_docker_force_rebuild_reads_the_live_label_and_leaves_it(self):
        reusable = self._reusable_workflow("_build-pr-ci-image.yml")
        decide_job = reusable.split("  docker-decide:", 1)[1].split("  docker-build:", 1)[0]

        live_labels = '"repos/${GITHUB_REPOSITORY}/issues/${PR_NUMBER}/labels"'
        assert live_labels in decide_job
        assert decide_job.index(live_labels) < decide_job.index("- name: Login to Docker Hub")
        assert "LABELS=$(gh api --paginate" in decide_job
        assert 'grep -Fxq "rebuild-ci-image" <<< "$LABELS"' in decide_job
        assert "github.event.pull_request.labels.*.name" not in decide_job
        assert "labels/rebuild-ci-image" not in reusable

    def test_policy_job_is_a_thin_python_adapter(self):
        workflow = self._workflow()
        policy_block = workflow.split("resolve-ci-policy:", 1)[1].split("  docker-build-amd64:", 1)[0]
        assert "uses: actions/checkout@v4" in policy_block
        assert "persist-credentials: false" in policy_block
        assert "run: python -m tests.ci.ci_policy" in policy_block
        assert "cadence: ${{ steps.resolve.outputs.cadence }}" in policy_block
        assert "raw_labels: ${{ steps.resolve.outputs.raw_labels }}" in policy_block
        assert "bypass_fastfail: ${{ steps.resolve.outputs.bypass_fastfail }}" in policy_block
        assert "skipped_stages: ${{ steps.resolve.outputs.skipped_stages }}" in policy_block
        assert "fetch-depth: 2" in policy_block
        assert "git diff --name-status -z -M HEAD^1 HEAD" in policy_block
        assert "CHANGED_FILES_PATH: ${{ runner.temp }}/changed-files.z" in policy_block
        assert 'case "$EVENT_NAME"' not in policy_block
        assert "jq " not in policy_block

    def test_policy_job_passes_trigger_facts(self):
        workflow = self._workflow()
        policy_block = workflow.split("resolve-ci-policy:", 1)[1].split("  docker-build-amd64:", 1)[0]
        assert "EVENT_NAME: ${{ github.event_name }}" in policy_block
        assert "SCHEDULE: ${{ github.event.schedule || '' }}" in policy_block
        assert "PR_LABELS_JSON: ${{ toJSON(github.event.pull_request.labels.*.name) }}" in policy_block
        assert "join(github.event.pull_request.labels" not in policy_block

    def test_every_configured_cron_has_an_explicit_python_policy(self):
        workflow = self._workflow()
        configured = set(re.findall(r"^\s+- cron: ['\"]([^'\"]+)['\"]\s*$", workflow, flags=re.MULTILINE))
        assert configured == set(SCHEDULE_POLICIES)

    def test_scheduled_runs_use_utc_1500(self):
        workflow = self._workflow()
        for days in ("1,3,5", "2,4", "6", "0"):
            assert f"    - cron: '0 15 * * {days}'" in workflow
        assert "timezone:" not in workflow

    def test_hopper_shards_are_not_throttled_before_runner_queue(self):
        assert "max-parallel:" not in self._workflow()

    @pytest.mark.parametrize("cluster_backend_labels", [set(), {"run-on-ray"}])
    @pytest.mark.parametrize("cadence", [REGULAR_CADENCE, NIGHTLY_CADENCE])
    @pytest.mark.parametrize("suite", ["stage-c-8-gpu-h100", "stage-c-8-gpu-h200"])
    def test_eight_gpu_hopper_shards_fit_runtime_budget(self, cadence, suite, cluster_backend_labels):
        workflow = self._workflow()
        job = workflow.split(f"\n  {suite}:", 1)[1].split("\n  stage-", 1)[0]
        if suite == "stage-c-8-gpu-h100":
            assert (
                "partition_id: ${{ fromJSON(needs.resolve-ci-policy.outputs.cadence == 'regular' "
                "&& '[0,1]' || '[0,1,2]') }}"
            ) in job
            shard_count = 2 if cadence == REGULAR_CADENCE else 3
        else:
            assert (
                "partition_id: ${{ fromJSON(needs.resolve-ci-policy.outputs.cadence == 'regular' "
                "&& '[0,1,2,3]' || '[0,1,2,3,4,5]') }}"
            ) in job
            shard_count = 4 if cadence == REGULAR_CADENCE else 6
        scope = {"run-ci-image"} if cadence == REGULAR_CADENCE else set()
        policy = resolve_policy(cadence, scope | cluster_backend_labels)
        tests, _ = filter_tests(
            collect_tests(discover_ci_files()),
            HWBackend.CUDA,
            suite,
            policy.admitted_cadences,
            labels=set(policy.include_labels),
            dispatch_arches=policy.dispatch_arches,
            absorb=policy.absorb,
        )
        groups = cluster_backend_groups(tests, HWBackend.CUDA, suite, policy.cluster_backends)
        loads = [
            sum(test.est_time for test in backend_partition(groups, rank, shard_count)[1])
            for rank in range(shard_count)
        ]
        assert all(load > 0 for load in loads)
        assert max(loads) <= 7200 if cadence == REGULAR_CADENCE else max(loads) < 7200

    @pytest.mark.parametrize("cadence", [REGULAR_CADENCE, NIGHTLY_CADENCE])
    def test_stage_b_cpu_shards_fit_runtime_budget(self, cadence):
        workflow = self._workflow()
        job = workflow.split("\n  stage-b-cpu:", 1)[1].split("\n  stage-", 1)[0]
        assert "partition_id: [0, 1, 2, 3]" in job
        policy = resolve_policy(cadence, {"run-ci-image"} if cadence == REGULAR_CADENCE else set())
        tests, _ = filter_tests(
            collect_tests(discover_ci_files()),
            HWBackend.CPU,
            "stage-b-cpu",
            policy.admitted_cadences,
            labels=set(policy.include_labels),
            dispatch_arches=policy.dispatch_arches,
            absorb=policy.absorb,
        )
        loads = [sum(test.est_time for test in run_suite_module.auto_partition(tests, rank, 4)) for rank in range(4)]
        assert all(load > 0 for load in loads)
        assert max(loads) <= 1800

    def test_b200_jobs_share_one_cross_pr_host_lease(self):
        workflow = self._workflow()
        b200_workflow = self._reusable_workflow("_run-ci-b200.yml")
        caller = workflow.split("  stage-c-b200:", 1)[1]

        assert "group: b200-oma" in b200_workflow
        assert "cancel-in-progress: false" in b200_workflow
        assert "queue: max" in b200_workflow
        assert "needs: plan" in b200_workflow
        assert "matrix: ${{ fromJSON(needs.plan.outputs.matrix) }}" in b200_workflow
        assert "fail-fast: false" in b200_workflow
        assert "max-parallel: 1" in b200_workflow
        batch_workflow = self._reusable_workflow("_run-ci-b200-batch.yml")
        assert "concurrency:" not in batch_workflow
        assert "max-parallel:" not in batch_workflow
        assert "--test-file ${{ matrix.shell_file }}" in batch_workflow
        assert "num_gpus: ${{ matrix.num_gpus }}" in batch_workflow
        assert "--auto-partition" not in batch_workflow
        assert "run_8_gpu:" in caller
        assert "run_4_gpu:" in caller

    def test_dispatch_requires_labels_and_never_matches_all_labels(self):
        workflow = self._workflow()
        dispatch_inputs = workflow.split("workflow_dispatch:", 1)[1].split("permissions:", 1)[0]
        assert "ci_cadence" not in dispatch_inputs
        assert "ci_scope" not in dispatch_inputs
        assert "      labels:" in dispatch_inputs
        assert "      stages:" in dispatch_inputs
        assert "DISPATCH_LABELS: ${{ inputs.labels || '' }}" in workflow
        assert "DISPATCH_STAGES: ${{ inputs.stages || '' }}" in workflow
        assert "required: true" in dispatch_inputs.split("      labels:", 1)[1].split("      stages:", 1)[0]
        for name in ("pr-test.yml", "pr-test-rocm.yml", "_run-ci-b200.yml", "_run-ci-b200-batch.yml"):
            text = workflow if name == "pr-test.yml" else self._reusable_workflow(name)
            assert "match-all-labels" not in text
            assert "match_all_labels" not in text

    def test_gpu_gates_consume_shared_bypass_output(self):
        workflow = self._workflow()
        gpu_stages = workflow.split("  stage-b-2-gpu-h200:", 1)[1]
        bypass_gate = "needs.resolve-ci-policy.outputs.bypass_fastfail == 'true'"
        assert gpu_stages.count(bypass_gate) == 6
        assert gpu_stages.count("needs.resolve-ci-policy.result == 'success'") == 6
        assert gpu_stages.count("needs.resolve-ci-image-amd64.result == 'success'") == 6
        assert "needs.stage-a-cpu.result == 'failure'" not in gpu_stages

    def test_each_cuda_stage_consumes_the_fail_open_skip_list(self):
        workflow = self._workflow()
        b200_stages = {"stage-c-4-gpu-b200", "stage-c-8-gpu-b200"}
        cuda_stages = {stage for stage in PR_GPU_STAGES if not stage.endswith("-mi350")} - b200_stages
        for stage_name in cuda_stages:
            block = workflow.split(f"  {stage_name}:", 1)[1]
            block = re.split(r"^  [A-Za-z_][A-Za-z0-9_-]*:\s*$", block, maxsplit=1, flags=re.MULTILINE)[0]
            expected = f"!contains(fromJSON(needs.resolve-ci-policy.outputs.skipped_stages || '[]'), '{stage_name}')"
            assert expected in block

        b200_caller = workflow.split("  stage-c-b200:", 1)[1]
        for stage_name in b200_stages:
            expected = f"!contains(fromJSON(needs.resolve-ci-policy.outputs.skipped_stages || '[]'), '{stage_name}')"
            assert expected in b200_caller

    def test_release_ci_tests_the_commit_it_reports_and_groups_reruns_by_branch(self):
        jobs = yaml.safe_load(self._reusable_workflow("release-branch-cut.yml"))["jobs"]
        call = jobs["run-tests-cuda"]
        report = jobs["report-ci-status"]
        assert (
            call["with"]["ref"]
            == report["steps"][0]["env"]["SHA"]
            == "${{ needs.cut-release-branch.outputs.tested_sha }}"
        )
        assert jobs["cut-release-branch"]["permissions"] == {"contents": "write"}
        assert set(call["permissions"].values()) == {"read"}
        assert report["permissions"] == {"statuses": "write"}
        assert call["with"]["release_branch"] == "${{ inputs.branch_name }}"

    def test_closed_pr_only_cancels_existing_run(self):
        workflow = self._workflow()
        assert "types: [opened, synchronize, reopened, ready_for_review, labeled, unlabeled, closed]" in workflow
        assert (
            "group: pr-test-${{ github.event.number || github.event.schedule || inputs.release_branch || inputs.ref || github.run_id }}"
            in workflow
        )

        policy_header = workflow.split("  resolve-ci-policy:", 1)[1].split("    runs-on:", 1)[0]
        docker_caller = workflow.split("  docker-build-amd64:", 1)[1].split("  resolve-ci-image-amd64:", 1)[0]
        reusable = self._reusable_workflow("_build-pr-ci-image.yml")

        assert "github.event.action != 'closed'" in policy_header
        assert "github.event.action != 'closed'" in docker_caller
        assert reusable.count("github.event.action != 'closed'") == 2


class TestRocmWorkflowScopeSeam:
    @staticmethod
    def _workflow() -> str:
        return (Path(__file__).resolve().parents[3] / ".github" / "workflows" / "pr-test-rocm.yml").read_text()

    def test_closed_pr_cancels_without_starting_resolvers_or_gpu_jobs(self):
        workflow = self._workflow()
        assert (
            "group: pr-test-rocm-${{ github.event.number || github.event.schedule || inputs.ref || github.run_id }}"
            in workflow
        )
        assert "cancel-in-progress: true" in workflow
        header = workflow.split("  resolve-ci-policy:\n", 1)[1].split("    runs-on:", 1)[0]
        assert "if: github.repository == 'radixark/miles' && github.event.action != 'closed'" in header
        image = workflow.split("  resolve-ci-image:\n", 1)[1].split("    runs-on:", 1)[0]
        build = workflow.split("  docker-build-rocm10-mi35x:\n", 1)[1].split("  resolve-ci-image:\n", 1)[0]
        assert "github.event.action != 'closed'" in build
        assert "needs: [resolve-ci-policy]" in build
        assert "arch: rocm10-mi35x" in build
        assert "needs: [resolve-ci-policy, docker-build-rocm10-mi35x]" in image
        assert "needs.docker-build-rocm10-mi35x.result == 'success'" in image
        stage = workflow.split("  stage-c-4-gpu-mi350:\n", 1)[1]
        assert "needs.resolve-ci-policy.result == 'success'" in stage

    def test_pr_schedules_and_dispatch_share_policy(self):
        workflow = self._workflow()
        assert (
            "pull_request:\n    types: [opened, synchronize, reopened, ready_for_review, labeled, unlabeled, closed]"
            in workflow
        )
        assert "pull_request_target:" not in workflow
        configured = set(re.findall(r"^\s+- cron: ['\"]([^'\"]+)['\"]\s*$", workflow, flags=re.MULTILINE))
        assert configured <= set(SCHEDULE_POLICIES)
        assert "timezone:" not in workflow

        policy_block = workflow.split("resolve-ci-policy:", 1)[1].split("resolve-ci-image:", 1)[0]
        assert "allow_self_hosted" not in policy_block
        assert "EVENT_NAME: ${{ github.event_name }}" in policy_block
        assert "SCHEDULE: ${{ github.event.schedule || '' }}" in policy_block
        assert "PR_LABELS_JSON: ${{ toJSON(github.event.pull_request.labels.*.name) }}" in policy_block
        assert "CHANGED_FILES_PATH: ${{ runner.temp }}/changed-files.z" in policy_block
        assert "git diff --name-status -z -M HEAD^1 HEAD" in policy_block
        assert "skipped_stages: ${{ steps.resolve.outputs.skipped_stages }}" in policy_block
        assert "run: python -m tests.ci.ci_policy" in policy_block
        assert "github.event.schedule || inputs.ref || github.run_id" in workflow

    def test_stage_consumes_policy_and_preserves_manual_full_scope(self):
        workflow = self._workflow()
        stage = workflow.split("  stage-c-4-gpu-mi350:", 1)[1]
        command = stage.split("execute_command:", 1)[1].split("secrets:", 1)[0]

        assert "needs: [resolve-ci-policy, resolve-ci-image]" in stage
        assert "allow_self_hosted" not in stage
        assert (
            "partition_id: ${{ fromJSON(needs.resolve-ci-policy.outputs.cadence == 'regular' && '[0,1,2,3]' || '[0,1,2,3,4,5]') }}"
            in stage
        )
        assert "max-parallel:" not in stage
        assert "--auto-partition-size ${{ strategy.job-total }}" in command
        assert "checkout_ref:" not in stage
        assert "--cadence ${{ needs.resolve-ci-policy.outputs.cadence }}" in command
        assert "--labels ${{ needs.resolve-ci-policy.outputs.raw_labels }}" in command
        assert "--match-all-labels" not in command
        assert "DISPATCH_LABELS: ${{ inputs.labels || '' }}" in workflow
        assert "      labels:\n        description:" in workflow
        assert "required: true\n        type: string\n      ci_megatron_pr" in workflow.split("      labels:", 1)[1]
        assert workflow.count("AMD_WANDB_API_KEY: ${{ secrets.AMD_WANDB_API_KEY }}") == 4
        assert "secrets.WANDB_API_KEY" not in workflow
        assert "needs.resolve-ci-policy.result == 'success'" in stage
        assert "needs.resolve-ci-image.result == 'success'" in stage
        assert "resolve-ci-deps" not in workflow
        assert "skip_dependency_install:" not in stage
        assert (
            "!contains(fromJSON(needs.resolve-ci-policy.outputs.skipped_stages || '[]'), 'stage-c-4-gpu-mi350')"
            in stage
        )
        assert "--labels amd" not in command
        assert "if: github.event_name == 'workflow_dispatch'" not in workflow

        reusable = (Path(__file__).resolve().parents[3] / ".github" / "workflows" / "_run-ci-rocm.yml").read_text()
        assert "checkout_ref:" not in reusable
        assert "persist-credentials: false" in reusable
        assert "allow-unsafe-pr-checkout" not in reusable
        assert "MILES_HARDWARE_PLATFORM: rocm" in reusable

    def test_megatron_override_installs_the_checked_out_ref_unpatched(self):
        steps = (
            Path(__file__).resolve().parents[3] / ".github" / "workflows" / "scripts" / "spur" / "container_steps.sh"
        ).read_text()
        override = steps.split("cd /root/Megatron-LM\n", 1)[1].split('cd "$GITHUB_WORKSPACE"', 1)[0]

        checkout = override.index("git checkout -f FETCH_HEAD")
        install = override.index("pip install -e . --no-deps --break-system-packages")

        assert checkout < install
        assert "amd_patch" not in override


# --- CLI seam: local nightly alias and invalid-suite exit behavior -----------


class TestRunSuiteCLI:
    @staticmethod
    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        repo_root = Path(__file__).resolve().parents[3]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo_root), env.get("PYTHONPATH"))))
        return subprocess.run(
            [sys.executable, "tests/ci/run_suite.py", *args],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_nightly_alias_matches_explicit_cadence(self):
        common = ("--hw", "cpu", "--suite", "stage-b-cpu", "--list-only")
        alias = self._run(*common, "--nightly")
        explicit = self._run(*common, "--cadence", NIGHTLY_CADENCE)

        assert alias.returncode == explicit.returncode == 0
        alias_policy = alias.stdout.splitlines()[0]
        explicit_policy = explicit.stdout.splitlines()[0]
        assert alias_policy == explicit_policy
        assert "cadence='nightly' bypass_fastfail=True" in alias_policy
        assert "'ft-short'" in alias_policy
        assert "'long'" not in alias_policy
        assert "'ft-long'" not in alias_policy
        assert "Continue on error: True" in alias.stdout

    def test_nightly_alias_and_explicit_cadence_are_mutually_exclusive(self):
        result = self._run(
            "--hw",
            "cpu",
            "--suite",
            "stage-b-cpu",
            "--nightly",
            "--cadence",
            NIGHTLY_CADENCE,
            "--list-only",
        )
        assert result.returncode == 2
        assert "not allowed with argument" in result.stderr

    def test_unknown_suite_exits_nonzero(self):
        result = self._run(
            "--hw",
            "cuda",
            "--suite",
            "stage-c-unknown",
            "--list-only",
        )
        assert result.returncode != 0
        assert "Unknown suite stage-c-unknown" in result.stderr
        assert "No tests to run. Exiting with success." not in result.stdout

    def test_legacy_rocm_nightly_suite_name_runs_the_renamed_stage(self):
        result = self._run(
            "--hw",
            "rocm",
            "--suite",
            "nightly-stage-c-4-gpu-mi350",
            "--cadence",
            "nightly",
            "--list-only",
        )
        assert result.returncode == 0, result.stderr
        assert "Suite: stage-c-4-gpu-mi350" in result.stdout


# --- run_a_suite: resolved policy reaches cadence and runner behavior --------


def _run_args(*, hw: str, suite: str, cadence: str, labels: list[str] | None = None):
    return SimpleNamespace(
        test_file=None,
        hw=hw,
        suite=suite,
        cadence=cadence,
        labels=labels or [],
        match_all_labels=False,
        continue_on_error=False,
        auto_partition_id=None,
        auto_partition_size=None,
        list_only=False,
        github_output=None,
        timeout_per_file=1800,
        enable_retry=False,
        retry_timeout_increase=600,
        max_attempts=2,
        retry_wait_seconds=60,
    )


class TestRunSuitePolicyIntegration:
    @staticmethod
    def _stub_collection(monkeypatch, tests):
        monkeypatch.setattr(run_suite_module, "discover_ci_files", lambda: [])
        monkeypatch.setattr(run_suite_module, "collect_tests", lambda *_args, **_kwargs: tests)

    def test_regular_all_scope_does_not_unlock_nightly_only(self):
        tests = [
            _make("tests/e2e/regular.py", labels=["megatron"]),
            _make("tests/e2e/nightly.py", labels=["megatron"], cadence="nightly"),
        ]
        policy = resolve_policy(REGULAR_CADENCE, {"run-ci-all"})
        enabled, _ = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=policy.admitted_cadences,
            labels=set(policy.include_labels),
        )
        assert _names(enabled) == {"tests/e2e/regular.py"}

    def test_weekly_full_scope_admits_nightly_only_tests(self):
        tests = [
            _make("tests/e2e/regular.py", labels=["long"]),
            _make("tests/e2e/nightly.py", labels=["ft-long"], cadence="nightly"),
        ]
        policy = resolve_policy(WEEKLY_CADENCE, set())
        enabled, _ = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=policy.admitted_cadences,
            labels=set(policy.include_labels),
        )
        assert _names(enabled) == {"tests/e2e/regular.py", "tests/e2e/nightly.py"}

    def test_nightly_bypass_reaches_cpu_runner(self, monkeypatch):
        tests = [_make("tests/fast/test_regular.py", backend=HWBackend.CPU, suite="stage-a-cpu")]
        self._stub_collection(monkeypatch, tests)
        captured = {}

        def fake_call(cmd):
            captured["cmd"] = cmd
            return 0

        monkeypatch.setattr(run_suite_module.subprocess, "call", fake_call)
        result = run_suite_module.run_a_suite(_run_args(hw="cpu", suite="stage-a-cpu", cadence=NIGHTLY_CADENCE))
        assert result == 0
        assert "-x" not in captured["cmd"]

    def test_nightly_bypass_reaches_cuda_runner(self, monkeypatch):
        tests = [_make("tests/e2e/test_regular.py", suite="stage-c-8-gpu-h100")]
        self._stub_collection(monkeypatch, tests)
        captured = {}

        def fake_run_unittest_files(ci_tests, **kwargs):
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(run_suite_module, "run_unittest_files", fake_run_unittest_files)
        result = run_suite_module.run_a_suite(
            _run_args(hw="cuda", suite="stage-c-8-gpu-h100", cadence=NIGHTLY_CADENCE)
        )
        assert result == 0
        assert captured["continue_on_error"] is True
        assert captured["gate_write_baseline"] is True

    def test_weekly_policy_reaches_cuda_runner(self, monkeypatch):
        tests = [_make("tests/e2e/test_weekly.py", suite="stage-c-8-gpu-h100", labels=["long"])]
        self._stub_collection(monkeypatch, tests)
        captured = {}

        def fake_run_unittest_files(ci_tests, **kwargs):
            captured["tests"] = ci_tests
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(run_suite_module, "run_unittest_files", fake_run_unittest_files)
        result = run_suite_module.run_a_suite(_run_args(hw="cuda", suite="stage-c-8-gpu-h100", cadence=WEEKLY_CADENCE))
        assert result == 0
        assert _names(captured["tests"]) == {"tests/e2e/test_weekly.py"}
        assert captured["continue_on_error"] is True
        assert captured["gate_write_baseline"] is True

    @pytest.mark.parametrize(
        ("suite", "labels", "series"),
        [
            ("stage-c-8-gpu-h200", [], "stage-c-8-gpu-h200-k8s"),
            ("stage-c-8-gpu-h200", ["run-on-ray"], "stage-c-8-gpu-h200"),
            ("stage-c-8-gpu-h100", [], "stage-c-8-gpu-h100"),
        ],
    )
    def test_metric_baselines_of_the_two_backends_stay_apart(self, monkeypatch, suite, labels, series):
        self._stub_collection(monkeypatch, [_make("tests/e2e/test_a.py", suite=suite)])
        captured = {}

        def fake_run_unittest_files(ci_tests, **kwargs):
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(run_suite_module, "run_unittest_files", fake_run_unittest_files)
        args = _run_args(hw="cuda", suite=suite, cadence=NIGHTLY_CADENCE, labels=["run-ci-megatron", *labels])
        assert run_suite_module.run_a_suite(args) == 0
        assert captured["gate_executing_suite"] == series

    def test_each_shard_runs_one_backend_and_names_it_to_its_plan(self, monkeypatch, tmp_path):
        # The run prefers Kubernetes; the Ray-only test still runs, in a shard of its own.
        self._stub_collection(
            monkeypatch,
            [
                _make("tests/e2e/test_both.py", suite="stage-c-8-gpu-h200"),
                _make("tests/e2e/test_ray.py", suite="stage-c-8-gpu-h200", cluster_backends=("ray",)),
            ],
        )
        captured = {}

        def fake_run_unittest_files(ci_tests, **kwargs):
            captured.update(kwargs, tests=ci_tests)
            return 0

        monkeypatch.setattr(run_suite_module, "run_unittest_files", fake_run_unittest_files)
        shards = {}
        for rank in range(2):
            output = tmp_path / f"output-{rank}"
            args = _run_args(
                hw="cuda", suite="stage-c-8-gpu-h200", cadence=NIGHTLY_CADENCE, labels=["run-ci-megatron"]
            )
            args.auto_partition_id, args.auto_partition_size, args.github_output = rank, 2, str(output)
            assert run_suite_module.run_a_suite(args) == 0
            shards[output.read_text()] = (_names(captured["tests"]), captured["gate_executing_suite"])
        assert shards == {
            "has_tests=true\ncluster_backend=kubernetes\n": ({"tests/e2e/test_both.py"}, "stage-c-8-gpu-h200-k8s"),
            "has_tests=true\ncluster_backend=ray\n": ({"tests/e2e/test_ray.py"}, "stage-c-8-gpu-h200"),
        }
        # Unsharded, the two backends would share one job's driver.
        args = _run_args(hw="cuda", suite="stage-c-8-gpu-h200", cadence=NIGHTLY_CADENCE, labels=["run-ci-megatron"])
        with pytest.raises(ValueError, match="cannot keep the cluster backends"):
            run_suite_module.run_a_suite(args)


class TestClusterBackendGroups:
    _TESTS = [
        _make("both.py", suite="stage-c-8-gpu-h200", hardware=["hopper", "blackwell"]),
        _make(
            "kubernetes.py",
            suite="stage-c-8-gpu-h200",
            hardware=["hopper", "blackwell"],
            cluster_backends=("kubernetes",),
        ),
        _make("ray.py", suite="stage-c-8-gpu-h200", hardware=["hopper", "blackwell"], cluster_backends=("ray",)),
        _make("host.py", suite="stage-c-8-gpu-h100"),
    ]

    @pytest.mark.parametrize(
        ("labels", "suite", "expected"),
        [
            # The Kubernetes stage runs every test: on the run's backend when the test supports it, else on its own.
            (set(), "stage-c-8-gpu-h200", {"kubernetes": {"both.py", "kubernetes.py"}, "ray": {"ray.py"}}),
            ({"run-on-ray"}, "stage-c-8-gpu-h200", {"kubernetes": {"kubernetes.py"}, "ray": {"both.py", "ray.py"}}),
            # Asking for both runs a test that supports both once on each.
            (
                {"run-on-kubernetes", "run-on-ray"},
                "stage-c-8-gpu-h200",
                {"kubernetes": {"both.py", "kubernetes.py"}, "ray": {"both.py", "ray.py"}},
            ),
            # A stage that runs only Ray runs what it always did, whatever the run prefers.
            (set(), "stage-c-8-gpu-h100", {"ray": {"host.py"}}),
            ({"run-on-ray"}, "stage-c-8-gpu-h100", {"ray": {"host.py"}}),
            # A test that shares no backend with a stage never runs there.
            ({"run-on-blackwell"}, "stage-c-8-gpu-b200", {"ray": {"both.py", "ray.py"}}),
        ],
    )
    def test_a_test_runs_on_the_preferred_backend_or_else_one_it_supports(self, labels, suite, expected):
        policy = resolve_policy(REGULAR_CADENCE, {"run-ci-megatron", *labels})
        enabled, _ = filter_tests(
            self._TESTS,
            HWBackend.CUDA,
            suite,
            labels=set(policy.include_labels),
            dispatch_arches=policy.dispatch_arches,
            absorb=policy.absorb,
        )
        groups = cluster_backend_groups(enabled, HWBackend.CUDA, suite, policy.cluster_backends)
        assert {backend: _names(tests) for backend, tests in groups.items()} == expected


# --- discover_ci_files: location-based discovery across the CI roots --------


class TestDiscoverCiFiles:
    def test_only_test_prefixed_files_under_known_roots(self, monkeypatch):
        # discover_ci_files globs repo-relative; anchor cwd to the repo root
        # so it scans the real tree regardless of where pytest is invoked.
        repo_root = Path(__file__).resolve().parents[3]
        monkeypatch.chdir(repo_root)
        files = discover_ci_files()

        roots = ("tests/fast/", "tests/fast-gpu/", "tests/e2e/", "tests/ci/")
        for f in files:
            assert f.startswith(roots), f
            assert Path(f).name.startswith("test_"), f
        # helpers / conftest / __init__ / _common excluded by the glob pattern
        assert not any(Path(f).name in ("conftest.py", "__init__.py") for f in files)
        assert not any(Path(f).name.startswith("_") for f in files)
        # representative files across the roots are discovered
        assert "tests/ci/test/test_ci_register.py" in files
        assert "tests/fast-gpu/test_semaphore.py" in files
        assert "tests/e2e/short/test_dumper.py" in files  # re-enabled, no carve-out


# --- `filter_tests` label-selection scenarios --------------------------------


@pytest.fixture
def cuda_h100_tests():
    """A representative `stage-c-8-gpu-h100` registry used across scenarios.

    Composition:
    * 2 precision tests
    * 1 megatron-only test
    * 1 fsdp-only test
    * 1 megatron+sglang test (multi-label, exercises OR semantics)
    * 1 disabled megatron test (must always be classified as skipped)
    """
    return [
        _make("tests/e2e/precision1.py", labels=["precision"]),
        _make("tests/e2e/precision2.py", labels=["precision"]),
        _make("tests/e2e/megatron/m1.py", labels=["megatron"]),
        _make("tests/e2e/fsdp/f1.py", labels=["fsdp"]),
        _make("tests/e2e/megatron/m_or_s.py", labels=["megatron", "sglang"]),
        _make("tests/e2e/megatron/disabled.py", labels=["megatron"], disabled="known flaky"),
    ]


def _admitted(cadence: str) -> frozenset[str]:
    return resolve_policy(cadence, set()).admitted_cadences


def _names(tests: list[CIRegistry]) -> set[str]:
    return {t.filename for t in tests}


class TestFilterTestsLabels:
    def test_perf_label_selects_nothing(self):
        bench = _bench("tests/fast/rollout/test_bench.py", labels=["rollout", "perf"])
        fast = _make("tests/fast/test_fast.py", backend=HWBackend.CPU, suite="stage-a-cpu", labels=["perf"])
        assert filter_tests([bench], HWBackend.CPU, "stage-b-cpu", labels=set())[0] == []
        assert filter_tests([bench], HWBackend.CPU, "stage-b-cpu", labels={"rollout"})[0] == [bench]
        assert filter_tests([fast], HWBackend.CPU, "stage-a-cpu", labels=set())[0] == [fast]

    def test_case1_no_labels_selects_no_gpu_tests(self, cuda_h100_tests):
        # Every GPU registration has a domain, so an empty include set selects
        # no GPU tests.
        enabled, skipped = filter_tests(
            cuda_h100_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels=set(),
        )
        assert enabled == []
        assert skipped == []

    def test_case2_single_domain_label(self, cuda_h100_tests):
        # `run-ci-megatron` selects only megatron-labelled tests.
        enabled, skipped = filter_tests(
            cuda_h100_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels={"megatron"},
        )
        assert _names(enabled) == {
            "tests/e2e/megatron/m1.py",
            "tests/e2e/megatron/m_or_s.py",
        }
        # `disabled.py` matches the megatron label but is disabled, so it
        # belongs to the skipped bucket.
        assert _names(skipped) == {"tests/e2e/megatron/disabled.py"}

    def test_case3_multiple_domain_labels_or_semantics(self, cuda_h100_tests):
        # {megatron, fsdp} -> union (OR) of domain matches.
        enabled, _ = filter_tests(
            cuda_h100_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels={"megatron", "fsdp"},
        )
        assert _names(enabled) == {
            "tests/e2e/megatron/m1.py",
            "tests/e2e/fsdp/f1.py",
            "tests/e2e/megatron/m_or_s.py",
        }

    def test_case4_full_include_set_runs_everything_in_suite(self, cuda_h100_tests):
        # The full registry as include set (run-ci-all / --match-all-labels):
        # every enabled hw/suite/cadence match runs.
        enabled, skipped = filter_tests(
            cuda_h100_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels=_ALL,
        )
        assert _names(enabled) == {
            "tests/e2e/precision1.py",
            "tests/e2e/precision2.py",
            "tests/e2e/megatron/m1.py",
            "tests/e2e/fsdp/f1.py",
            "tests/e2e/megatron/m_or_s.py",
        }
        assert _names(skipped) == {"tests/e2e/megatron/disabled.py"}

    def test_case5_unknown_pr_side_label_is_silent_noop(self, cuda_h100_tests):
        # Unknown PR-side label (e.g. `run-ci-foo`) produces an empty
        # intersection and selects no GPU tests.
        enabled, _ = filter_tests(
            cuda_h100_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels={"foo"},
        )
        assert enabled == []


# --- filter_tests: broad CI scopes as include sets ---------------------------


@pytest.fixture
def broad_scope_tests():
    return [
        _make("tests/e2e/precision.py", labels=["precision"]),
        _make("tests/e2e/megatron.py", labels=["megatron"]),
        _make("tests/e2e/long.py", labels=["long"]),
        _make("tests/e2e/ft/short.py", labels=["ft-short"]),
        _make("tests/e2e/ft/long.py", labels=["ft-long", "long"]),
    ]


class TestFilterTestsBroadScopes:
    def test_image_scope_excludes_long_and_ft_tests(self, broad_scope_tests):
        enabled, _ = filter_tests(
            broad_scope_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels=set(resolve_policy(REGULAR_CADENCE, {"run-ci-image"}).include_labels),
        )
        assert _names(enabled) == {
            "tests/e2e/precision.py",
            "tests/e2e/megatron.py",
        }

    def test_nightly_scope_excludes_long_and_ft_long_but_selects_ft_short(self, broad_scope_tests):
        enabled, _ = filter_tests(
            broad_scope_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=_admitted(NIGHTLY_CADENCE),
            labels=set(resolve_policy(NIGHTLY_CADENCE, set()).include_labels),
        )
        assert _names(enabled) == {
            "tests/e2e/precision.py",
            "tests/e2e/megatron.py",
            "tests/e2e/ft/short.py",
        }

    def test_subtracted_only_test_drops_out_entirely(self):
        tests = [
            _make("tests/e2e/precision.py", labels=["precision"]),
            _make("tests/e2e/ft/soak.py", labels=["ft-long"]),
            _make("tests/e2e/ft/soak_disabled.py", labels=["ft-long"], disabled="flaky"),
        ]
        enabled, skipped = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=_admitted(NIGHTLY_CADENCE),
            labels=set(resolve_policy(NIGHTLY_CADENCE, set()).include_labels),
        )
        # A test whose only labels were subtracted is out of scope entirely,
        # including from the skip report.
        assert _names(enabled) == {"tests/e2e/precision.py"}
        assert skipped == []

    def test_all_scope_includes_every_label(self, broad_scope_tests):
        enabled, _ = filter_tests(
            broad_scope_tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels=set(resolve_policy(REGULAR_CADENCE, {"run-ci-all"}).include_labels),
        )
        assert _names(enabled) == _names(broad_scope_tests)


# --- filter_tests: hw/suite/cadence eligibility ------------------------------


class TestFilterTestsBaseDimensions:
    def test_cross_suite_isolation(self):
        # A test registered to stage-c-4-gpu-h200 must not surface in
        # stage-c-8-gpu-h100, even with the full include set.
        tests = [
            _make("tests/e2e/h100/t.py", suite="stage-c-8-gpu-h100", labels=["precision"]),
            _make("tests/e2e/h200/t.py", suite="stage-c-4-gpu-h200", labels=["precision"]),
        ]
        enabled, _ = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            labels=_ALL,
        )
        assert _names(enabled) == {"tests/e2e/h100/t.py"}

    def test_cross_backend_isolation(self):
        # CPU suite must not pull in CUDA registrations.
        tests = [
            _make("tests/fast/t.py", backend=HWBackend.CPU, suite="stage-a-cpu", labels=[]),
            _make(
                "tests/e2e/h100/t.py",
                backend=HWBackend.CUDA,
                suite="stage-c-8-gpu-h100",
                labels=["precision"],
            ),
        ]
        enabled, _ = filter_tests(
            tests,
            HWBackend.CPU,
            "stage-a-cpu",
            labels=set(),
        )
        assert _names(enabled) == {"tests/fast/t.py"}

    @pytest.mark.parametrize(
        ("cadence", "admitted"),
        [
            (REGULAR_CADENCE, {"regular"}),
            (NIGHTLY_CADENCE, {"regular", "nightly"}),
            (WEEKLY_CADENCE, {"regular", "nightly", "weekly"}),
            (RELEASE_CADENCE, {"regular", "nightly", "weekly"}),
        ],
    )
    def test_a_run_includes_the_tests_its_cadence_admits(self, cadence, admitted):
        # The domain label is requested in every run, so only the cadence decides.
        policy = resolve_policy(cadence, {"run-ci-megatron"})
        enabled, _ = filter_tests(
            [_make(f"tests/e2e/{name}.py", cadence=name) for name in ("regular", "nightly", "weekly")],
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=policy.admitted_cadences,
            labels=set(policy.include_labels),
        )
        assert _names(enabled) == {f"tests/e2e/{name}.py" for name in admitted}

    def test_disabled_nightly_only_is_skipped_only_when_eligible(self):
        tests = [
            _make("tests/e2e/regular.py", labels=["megatron"]),
            _make("tests/e2e/nightly.py", labels=["megatron"], cadence="nightly", disabled="flaky"),
        ]
        _, regular_skipped = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=_admitted(REGULAR_CADENCE),
            labels={"megatron"},
        )
        _, nightly_skipped = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=_admitted(NIGHTLY_CADENCE),
            labels={"megatron"},
        )
        assert regular_skipped == []
        assert _names(nightly_skipped) == {"tests/e2e/nightly.py"}

    def test_nightly_only_ft_long_still_obeys_domain_scope(self):
        tests = [_make("tests/e2e/ft/soak.py", labels=["ft-long"], cadence="nightly")]
        standard_policy = resolve_policy(NIGHTLY_CADENCE, set())
        explicit_policy = resolve_policy(NIGHTLY_CADENCE, {"run-ci-ft-long"})

        standard, _ = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=_admitted(NIGHTLY_CADENCE),
            labels=set(standard_policy.include_labels),
        )
        explicit, _ = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-c-8-gpu-h100",
            admitted_cadences=_admitted(NIGHTLY_CADENCE),
            labels=set(explicit_policy.include_labels),
        )
        assert standard == []
        assert _names(explicit) == {"tests/e2e/ft/soak.py"}

    def test_unknown_suite_fails_instead_of_green_empty(self):
        with pytest.raises(ValueError, match="Unknown suite stage-c-unknown"):
            filter_tests([], HWBackend.CUDA, "stage-c-unknown")

    def test_known_empty_suite_is_valid(self):
        enabled, skipped = filter_tests([], HWBackend.CPU, "stage-b-cpu")
        assert enabled == []
        assert skipped == []

    def test_stage_b_2_gpu_h200_is_addressable(self):
        # The fast GPU bucket remains a first-class suite.
        tests = [
            _make("tests/fast/q.py", suite="stage-b-2-gpu-h200", labels=["precision"]),
        ]
        enabled, _ = filter_tests(
            tests,
            HWBackend.CUDA,
            "stage-b-2-gpu-h200",
            labels={"precision"},
        )
        assert _names(enabled) == {"tests/fast/q.py"}


@pytest.mark.skip(reason="Snapshot testing is disabled by op48-277")
class TestSnapshotHardware:
    def test_blackwell_dispatch_does_not_use_the_test_home_hardware(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A Hopper registration dispatched to Blackwell selects the executing hardware baseline."""
        registration = _make(
            "tests/e2e/test_dispatch.py", suite="stage-c-2-gpu-h200", hardware=["hopper", "blackwell"]
        )
        TestRunSuitePolicyIntegration._stub_collection(monkeypatch, [registration])
        observed = {}

        def run_files(files: list[CIRegistry], **kwargs) -> int:
            observed.update(kwargs)
            assert files == [registration]
            return 0

        monkeypatch.setattr(run_suite_module, "run_unittest_files", run_files)
        result = run_suite_module.run_a_suite(
            _run_args(
                hw="cuda",
                suite="stage-c-4-gpu-b200",
                cadence=REGULAR_CADENCE,
                labels=["run-ci-megatron", "run-on-blackwell"],
            )
        )

        assert result == 0
        assert observed["snapshot_hardware"] == "b200"

    @pytest.mark.parametrize(
        ("suite", "hardware"),
        [
            ("stage-a-cpu", "cpu"),
            ("stage-b-cpu", "cpu"),
            ("stage-c-8-gpu-h100", "h100"),
            ("stage-c-2-gpu-h200", "h200"),
            ("stage-c-4-gpu-b200", "b200"),
            ("stage-c-2-gpu-mi350", "mi350"),
        ],
    )
    def test_execution_suite_selects_the_snapshot_hardware(self, suite: str, hardware: str) -> None:
        """Snapshot selection distinguishes GPU SKUs even within one architecture."""
        from tests.ci.run_suite import snapshot_hardware

        assert snapshot_hardware(suite) == hardware

    @pytest.mark.parametrize("suite", ["", "stage-c-4-gpu-unknown", "unknown-h200"])
    def test_unknown_suite_cannot_guess_a_snapshot_hardware(self, suite: str) -> None:
        """Only registered execution suites can select runtime baselines."""
        from tests.ci.run_suite import snapshot_hardware

        with pytest.raises(ValueError, match="Unknown snapshot execution suite"):
            snapshot_hardware(suite)
