import base64
import http.client
import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

ROOT = Path(__file__).parents[3]
SCRIPT_DIR = ROOT / ".github/workflows/scripts"
HANDLER_PATH = SCRIPT_DIR / "lark_notify.py"
WORKFLOW_PATH = ROOT / ".github/workflows/ci-lark-notify.yml"
sys.path.insert(0, str(SCRIPT_DIR))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HANDLER = load_module("lark_notify_test", HANDLER_PATH)
ANALYSIS = HANDLER.analyze_failures.__globals__["JobAnalysis"]


def run(**overrides):
    value = {
        "id": 123,
        "name": "PR Test",
        "event": "schedule",
        "status": "completed",
        "conclusion": "failure",
        "run_attempt": 1,
        "created_at": "2026-09-04T15:00:00Z",
        "run_started_at": "2026-09-04T15:01:00Z",
        "updated_at": "2026-09-04T15:03:05Z",
        "head_sha": "a" * 40,
        "head_commit": {"message": "Test commit\nbody"},
        "html_url": "https://github.com/radixark/miles/actions/runs/123",
        "repository": {"id": 1072725553, "full_name": "radixark/miles"},
    }
    value.update(overrides)
    return value


def job(job_id=10, name="unit", conclusion="failure"):
    return {"id": job_id, "name": name, "conclusion": conclusion, "html_url": f"https://example/jobs/{job_id}"}


def markdown(card):
    return "\n".join(
        element.get("content", "") for element in card["card"]["body"]["elements"] if element.get("tag") == "markdown"
    )


def test_analysis_disabled_preserves_exact_original_card():
    jobs = [job(), job(20, "pass", "success")]
    original = HANDLER.render_ci_status(run(), jobs, None)
    disabled = HANDLER.AnalysisOutcome(enabled=False, reasons={})
    assert HANDLER.render_ci_status(run(), jobs, None, disabled) == original


def test_validated_reason_is_directly_beneath_its_existing_job_link():
    outcome = HANDLER.AnalysisOutcome(
        enabled=True,
        reasons={
            10: [
                ANALYSIS(
                    reason="The assertion expected 4 but received 3.",
                    tags=("megatron", "lora"),
                    test_name="tests/fast/test_thing.py",
                    related_pull_request=2754,
                )
            ]
        },
    )
    content = markdown(HANDLER.render_ci_status(run(), [job()], None, outcome))
    assert (
        "- [unit](https://example/jobs/10)\n"
        "  ↳ [megatron][lora] `tests/fast/test_thing.py`\n"
        "  ↳ The assertion expected 4 but received 3.\n"
        "  ↳ related to [PR #2754](https://github.com/radixark/miles/pull/2754)" in content
    )
    assert content.count("↳") == 3


def shard(index):
    return {
        "id": index,
        "name": f"stage-a-cpu ({index}) / run-cpu",
        "html_url": f"https://example/jobs/{index}",
        "conclusion": "failure",
    }


def test_one_defect_across_every_shard_collapses_to_a_single_row():
    same = ANALYSIS(reason="Collection failed because the hardware list was rejected.", tags=("rollout",))
    content = HANDLER.list_jobs_md([shard(i) for i in range(5)], reasons={i: [same] for i in range(5)})
    assert content.count("↳") == 2, content
    assert content.count("stage-a-cpu") == 5
    assert content.count("\n- ") == 0


def test_a_different_failure_keeps_its_own_row():
    same = ANALYSIS(reason="Collection failed because the hardware list was rejected.")
    other = ANALYSIS(reason="The deterministic test exited with code 1.")
    content = HANDLER.list_jobs_md([shard(0), shard(1), shard(2)], reasons={0: [same], 1: [same], 2: [other]})
    assert content.count("\n- ") == 1, content
    assert "The deterministic test exited with code 1." in content


def test_rows_stay_separate_when_no_analysis_is_available():
    content = HANDLER.list_jobs_md([shard(0), shard(1), shard(2)], reasons=None)
    assert content.count("\n- ") == 2, content


def test_rerun_reasons_apply_only_to_current_failures():
    current = [job(20, "still"), job(30, "new")]
    previous = {"fixed": job(10, "fixed"), "still": job(19, "still")}
    outcome = HANDLER.AnalysisOutcome(
        enabled=True,
        reasons={
            10: [ANALYSIS(reason="Wrong old reason.")],
            20: [ANALYSIS(reason="The same assertion still fails.")],
            30: [ANALYSIS(reason="A new timeout occurred.")],
        },
    )
    content = markdown(HANDLER.render_ci_status(run(run_attempt=2), current, previous, outcome))
    assert "Flaky, passed on rerun" in content and "Wrong old reason." not in content
    assert content.count("↳") == 2


def test_jobs_fixed_by_the_rerun_count_as_flaky_not_failed():
    previous = {"flaky": job(10, "flaky"), "still": job(19, "still")}
    current = [job(20, "still"), job(11, "flaky", "success")]
    card = HANDLER.render_ci_status(run(run_attempt=2), current, previous)
    assert card["card"]["header"]["title"]["content"] == "Nightly Test: FAILED (1 of 2 jobs, 1 flaky)"
    content = markdown(card)
    assert "**Flaky, passed on rerun (1)**" in content and "**Still failing (1)**" in content


def test_a_rerun_that_fixes_every_failure_passes_with_a_flaky_count():
    previous = {"flaky": job(10, "flaky")}
    card = HANDLER.render_ci_status(run(run_attempt=2, conclusion="success"), [job(11, "flaky", "success")], previous)
    assert card["card"]["header"]["title"]["content"] == "Nightly Test: PASSED (1 job, 1 flaky)"
    assert card["card"]["header"]["template"] == "green"


def test_model_failure_adds_one_note_without_removing_original_rows():
    outcome = HANDLER.AnalysisOutcome(enabled=True, reasons={}, unavailable=True)
    content = markdown(HANDLER.render_ci_status(run(), [job()], None, outcome))
    assert "[unit](https://example/jobs/10)" in content
    assert content.count("AI analysis unavailable") == 1
    assert "↳" not in content


def test_per_job_missing_log_reason_and_omitted_footer_render_compactly():
    outcome = HANDLER.AnalysisOutcome(
        enabled=True,
        reasons={10: [ANALYSIS(reason=HANDLER.analyze_failures.__globals__["UNAVAILABLE_REASON"])]},
        omitted_count=2,
    )
    content = markdown(HANDLER.render_ci_status(run(), [job()], None, outcome))
    assert "↳ unavailable" in content
    assert "AI analysis omitted for 2 additional failed jobs" in content


class FakeGitHub:
    def __init__(self, current_run, jobs, previous=None):
        self.current_run = current_run
        self.jobs = jobs
        self.previous = previous or []
        self.calls = []

    def run(self, run_id):
        self.calls.append(("run", run_id))
        return self.current_run

    def run_jobs(self, run_id):
        self.calls.append(("run_jobs", run_id))
        return self.jobs

    def run_attempt_jobs(self, run_id, attempt):
        self.calls.append(("run_attempt_jobs", run_id, attempt))
        return self.previous

    def rerun_failed_jobs(self, run_id):
        self.calls.append(("rerun_failed_jobs", run_id))

    def rerun_calls(self):
        return [call for call in self.calls if call[0] == "rerun_failed_jobs"]


def args(**overrides):
    value = {
        "run_id": 123,
        "any_event": False,
        "rerun_only": False,
        "webhook": "https://lark.invalid",
        "dry_run": False,
        "repo": "radixark/miles",
    }
    value.update(overrides)
    return type("Args", (), value)()


def test_green_card_makes_no_analysis_call_and_posts_once(monkeypatch):
    calls = []
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: calls.append(kwargs))
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda card, webhook, dry_run: posted.append(card))
    HANDLER.cmd_ci_status(args(), FakeGitHub(run(conclusion="success"), [job(conclusion="success")]))
    assert calls == [] and len(posted) == 1
    assert posted[0]["card"]["header"]["title"]["content"].endswith("PASSED (1 job)")


@pytest.mark.parametrize("recover", [True, False])
def test_truncated_jobs_response_retries_then_reports_the_run(monkeypatch, capsys, recover):
    gh = HANDLER.GitHub("token", "radixark/miles", retries=2)
    current_run = run(run_attempt=2, conclusion="success" if recover else "failure")
    monkeypatch.setattr(gh, "run", lambda run_id: current_run)
    monkeypatch.setattr(gh, "run_attempt_jobs", lambda *unused: [job()])
    monkeypatch.setattr(HANDLER.time, "sleep", lambda seconds: None)
    requests = []

    class TruncatedResponse(io.BytesIO):
        def read(self):
            raise http.client.IncompleteRead(b"", 219073)

    def open_jobs(request, timeout):
        requests.append(request.full_url)
        if recover and len(requests) == 2:
            return io.BytesIO(json.dumps({"jobs": [job(conclusion="success")]}).encode())
        return TruncatedResponse()

    monkeypatch.setattr(HANDLER.urllib.request, "urlopen", open_jobs)
    if recover:
        HANDLER.cmd_ci_status(args(dry_run=True), gh)
    else:
        with pytest.raises(RuntimeError, match="GET .*jobs"):
            HANDLER.cmd_ci_status(args(dry_run=True), gh)

    assert len(requests) == 2 and requests[0] == requests[1]
    card = json.loads(capsys.readouterr().out)
    header = card["card"]["header"]
    if recover:
        assert header["title"]["content"].endswith("PASSED (1 job, 1 flaky)")
    else:
        assert header["template"] == "red" and "FAIL" in header["title"]["content"]
        assert "Job details unavailable" in markdown(card)
        assert card["card"]["body"]["elements"][-1]["behaviors"][0]["default_url"] == current_run["html_url"]


def test_missing_previous_attempt_keeps_current_failures(monkeypatch, capsys):
    gh = FakeGitHub(run(run_attempt=2), [job()])

    def unavailable(run_id, attempt):
        raise RuntimeError("GitHub returned 502")

    monkeypatch.setattr(gh, "run_attempt_jobs", unavailable)
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: no_analysis())
    HANDLER.cmd_ci_status(args(dry_run=True), gh)
    card = json.loads(capsys.readouterr().out)
    assert "[unit](https://example/jobs/10)" in markdown(card)
    assert "Previous attempt unavailable" in markdown(card)


def test_failed_rerun_analyzes_only_still_and_new_displayed_jobs(monkeypatch):
    captured = []
    monkeypatch.setenv("CI_FAILURE_ANALYSIS_GITHUB_TOKEN", "app-token")
    monkeypatch.setattr(
        HANDLER,
        "analyze_failures",
        lambda **kwargs: captured.append(kwargs) or HANDLER.AnalysisOutcome(enabled=False, reasons={}),
    )
    monkeypatch.setattr(HANDLER, "post_card", lambda *unused: None)
    gh = FakeGitHub(
        run(run_attempt=2),
        [job(20, "still"), job(30, "new")],
        [job(10, "fixed"), job(19, "still")],
    )
    HANDLER.cmd_ci_status(args(), gh)
    assert [item["id"] for item in captured[0]["jobs"]] == [20, 30]
    assert captured[0]["gh"].token == "app-token"


def test_unexpected_analyzer_exception_still_posts_original_card_once(monkeypatch):
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: (_ for _ in ()).throw(TypeError("bad")))
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda card, webhook, dry_run: posted.append(card))
    HANDLER.cmd_ci_status(args(), FakeGitHub(run(run_attempt=2), [job()], [job()]))
    assert len(posted) == 1
    content = markdown(posted[0])
    assert "[unit](https://example/jobs/10)" in content
    assert content.count("AI analysis unavailable") == 1


def no_analysis():
    return HANDLER.AnalysisOutcome(enabled=False, reasons={})


def test_first_failed_nightly_attempt_reruns_its_failed_jobs_instead_of_posting(monkeypatch):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda *values: posted.append(values))
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: pytest.fail("analysis before the rerun"))
    gh = FakeGitHub(run(), [job(), job(20, "pass", "success")])
    HANDLER.cmd_ci_status(args(), gh)
    assert gh.rerun_calls() == [("rerun_failed_jobs", 123)] and posted == []


def test_a_rerun_attempt_is_reported_and_never_rerun_again(monkeypatch):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda card, webhook, dry_run: posted.append(card))
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: no_analysis())
    gh = FakeGitHub(run(run_attempt=2), [job(20, "still")], [job(19, "still")])
    HANDLER.cmd_ci_status(args(), gh)
    assert gh.rerun_calls() == [] and len(posted) == 1


def test_rerun_only_reruns_a_failed_first_attempt_and_never_posts(monkeypatch):
    monkeypatch.setattr(HANDLER, "post_card", lambda *values: pytest.fail("posted a card"))
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: pytest.fail("analyzed failures"))
    first = FakeGitHub(run(), [job()])
    HANDLER.cmd_ci_status(args(rerun_only=True), first)
    assert first.rerun_calls() == [("rerun_failed_jobs", 123)]
    final = FakeGitHub(run(run_attempt=2), [job()], [job()])
    HANDLER.cmd_ci_status(args(rerun_only=True), final)
    assert final.rerun_calls() == []


def test_cancelled_and_manually_dispatched_runs_are_not_rerun(monkeypatch):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda card, webhook, dry_run: posted.append(card))
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: no_analysis())
    cancelled = FakeGitHub(run(conclusion="cancelled"), [job()])
    HANDLER.cmd_ci_status(args(), cancelled)
    manual = FakeGitHub(run(event="workflow_dispatch"), [job()])
    HANDLER.cmd_ci_status(args(any_event=True), manual)
    assert cancelled.rerun_calls() == [] and manual.rerun_calls() == []
    assert len(posted) == 2


def test_dry_run_announces_the_rerun_without_requesting_it(monkeypatch, capsys):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda *values: posted.append(values))
    gh = FakeGitHub(run(), [job()])
    HANDLER.cmd_ci_status(args(dry_run=True), gh)
    assert gh.rerun_calls() == [] and posted == []
    assert "would rerun 1 failed job" in capsys.readouterr().out


def test_a_refused_rerun_still_posts_the_first_attempt_then_fails(monkeypatch):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda card, webhook, dry_run: posted.append(card))
    monkeypatch.setattr(HANDLER, "analyze_failures", lambda **kwargs: no_analysis())
    gh = FakeGitHub(run(), [job()])
    monkeypatch.setattr(gh, "rerun_failed_jobs", lambda run_id: (_ for _ in ()).throw(RuntimeError("403")))
    with pytest.raises(RuntimeError, match="403"):
        HANDLER.cmd_ci_status(args(), gh)
    assert len(posted) == 1
    assert posted[0]["card"]["header"]["title"]["content"].endswith("FAILED (1 of 1 job)")


def test_rerun_failed_jobs_posts_to_the_run_with_the_token(monkeypatch):
    requests = []

    class Created:
        status = 201

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            return False

    monkeypatch.setattr(
        HANDLER.urllib.request, "urlopen", lambda request, timeout: requests.append(request) or Created()
    )
    HANDLER.GitHub("token", "radixark/miles").rerun_failed_jobs(123)
    (request,) = requests
    assert request.get_method() == "POST"
    assert request.full_url == "https://api.github.com/repos/radixark/miles/actions/runs/123/rerun-failed-jobs"
    assert request.get_header("Authorization") == "Bearer token"


def test_rerun_caps_current_failed_rows_across_still_and_new_sections():
    previous = {f"still-{index}": job(index, f"still-{index}") for index in range(1, 11)}
    current = [job(index + 100, f"still-{index}") for index in range(1, 11)] + [
        job(index + 200, f"new-{index}") for index in range(1, 11)
    ]
    content = markdown(HANDLER.render_ci_status(run(run_attempt=2), current, previous))
    assert content.count("https://example/jobs/") == 15
    assert "... and 5 more" in content


def test_non_schedule_and_incomplete_runs_still_skip_before_delivery(monkeypatch, capsys):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda *values: posted.append(values))
    HANDLER.cmd_ci_status(args(), FakeGitHub(run(event="pull_request"), []))
    HANDLER.cmd_ci_status(args(), FakeGitHub(run(status="in_progress"), []))
    assert posted == []
    assert "not a scheduled run" in capsys.readouterr().out


def test_dry_run_prints_the_final_card_without_webhook_io(capsys):
    card = HANDLER.render_ci_status(run(), [job()], None)
    HANDLER.post_card(card, "https://lark.invalid", True)
    assert json.loads(capsys.readouterr().out) == card


def test_job_log_rejects_non_numeric_or_non_positive_ids():
    gh = HANDLER.GitHub("token", "radixark/miles")
    for value in (True, "10", 0, -1):
        try:
            gh.job_log(value, 100)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted unsafe job id {value!r}")


def test_file_content_accepts_github_line_wrapped_base64(monkeypatch):
    gh = HANDLER.GitHub("token", "radixark/miles")
    encoded = base64.b64encode(b"line one\nline two\n").decode()
    wrapped = encoded[:8] + "\n" + encoded[8:]
    monkeypatch.setattr(gh, "get", lambda path, params: {"encoding": "base64", "content": wrapped})
    assert gh.file_content("tests/example.py", "a" * 40, 100) == "line one\nline two\n"


class FakeBlob:
    """A redirect target that serves body, honouring an explicit byte range like Azure blob storage."""

    def __init__(self, body, *, honour_range=True, announce_length=True):
        self.body = body
        self.honour_range = honour_range
        self.announce_length = announce_length
        self.requests = []

    def open(self, target, timeout):
        url = target if isinstance(target, str) else target.full_url
        header = None if isinstance(target, str) else target.get_header("Range")
        self.requests.append((url, header))
        served = self.body
        if header and self.honour_range:
            start, end = header.removeprefix("bytes=").split("-")
            served = self.body[int(start) : int(end) + 1]
        headers = {"Content-Length": str(len(self.body))} if self.announce_length else {}
        return FakeBlobResponse(served, headers)


class FakeBlobResponse:
    def __init__(self, body, headers):
        self.body = body
        self.headers = headers
        self.offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False

    def read(self, size):
        chunk = self.body[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


def redirecting_github(monkeypatch, blob, token="dedicated-app-token"):
    first_requests = []

    class Opener:
        def open(self, request, timeout):
            first_requests.append(request)
            raise urllib.error.HTTPError(
                request.full_url,
                302,
                "Found",
                {"Location": "https://ci-results.blob.core.windows.net/job/10"},
                None,
            )

    monkeypatch.setattr(HANDLER.urllib.request, "build_opener", lambda *unused: Opener())
    monkeypatch.setattr(HANDLER.urllib.request, "urlopen", blob.open)
    return HANDLER.GitHub(token, "radixark/miles"), first_requests


def test_job_log_redirect_drops_app_token_and_bounds_the_download(monkeypatch):
    blob = FakeBlob(b"0123456789extra")
    gh, first_requests = redirecting_github(monkeypatch, blob)
    assert gh.job_log(10, 10) == "56789extra"
    assert first_requests[0].get_header("Authorization") == "Bearer dedicated-app-token"
    assert [url for url, _ in blob.requests] == ["https://ci-results.blob.core.windows.net/job/10"] * 2
    assert blob.requests[1][1] == "bytes=5-14"
    assert all("Authorization" not in str(url) for url, _ in blob.requests)


def test_job_log_keeps_the_failure_at_the_end_of_an_oversized_log(monkeypatch):
    body = b"setup noise\n" * 4000 + b"##[error]Process completed with exit code 1.\n"
    gh, _ = redirecting_github(monkeypatch, FakeBlob(body))
    assert "##[error]Process completed with exit code 1." in gh.job_log(10, 200)


def test_job_log_keeps_the_tail_when_the_backend_ignores_the_range(monkeypatch):
    body = b"noise\n" * 100 + b"final line\n"
    blob = FakeBlob(body, honour_range=False)
    gh, _ = redirecting_github(monkeypatch, blob)
    assert gh.job_log(10, 11).endswith("final line\n")


def test_job_log_streams_the_tail_when_the_backend_reports_no_length(monkeypatch):
    body = b"noise\n" * 100 + b"final line\n"
    blob = FakeBlob(body, announce_length=False)
    gh, _ = redirecting_github(monkeypatch, blob)
    assert gh.job_log(10, 11) == "final line\n"
    assert len(blob.requests) == 1


def test_job_log_download_is_bounded_when_the_body_never_ends(monkeypatch):
    class EndlessResponse(FakeBlobResponse):
        def read(self, size):
            return b"x" * size

    class EndlessBlob(FakeBlob):
        def open(self, target, timeout):
            self.requests.append(target)
            return EndlessResponse(b"", {})

    blob = EndlessBlob(b"")
    monkeypatch.setattr(HANDLER, "MAX_LOG_STREAM_BYTES", 1 << 20)
    gh, _ = redirecting_github(monkeypatch, blob)
    assert gh.job_log(10, 32) == "x" * 32


def test_every_configuration_file_the_analyzer_reads_is_checked_out():
    analyzer = HANDLER.analyze_failures.__globals__
    workflow = (SCRIPT_DIR.parents[0] / "ci-lark-notify.yml").read_text()
    repo_root = SCRIPT_DIR.parents[2]
    for name in ("DEFAULT_POLICY_PATH", "DEFAULT_SCHEMA_PATH", "DEFAULT_PROMPT_PATH", "DEFAULT_TAGS_PATH"):
        relative = analyzer[name].relative_to(repo_root).as_posix()
        assert f"\n            {relative}\n" in workflow, f"{relative} is missing from sparse-checkout"


def test_notifier_workflow_pins_its_identity_boundaries():
    workflow = WORKFLOW_PATH.read_text()
    assert "workflow_run:" in workflow and 'workflows: ["PR Test"]' in workflow
    assert "github.repository == 'radixark/miles'" in workflow
    assert "github.ref == 'refs/heads/main'" in workflow
    assert "id-token: write" in workflow
    # the job token's only write scope is the one rerun-failed-jobs needs
    assert "\n      actions: write" in workflow
    assert "contents: write" not in workflow and "pull-requests: write" not in workflow
    assert "permission-actions: read" in workflow
    assert "permission-contents: read" in workflow
    assert "permission-pull-requests: read" in workflow
    assert "permission-issues" not in workflow and "permission-actions: write" not in workflow
    assert "CI_FAILURE_ANALYSIS_APP_CLIENT_ID" in workflow
    assert "CI_APP" not in workflow
    assert "OPENAI_API_KEY" not in workflow
    assert "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683" in workflow
    assert "actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065" in workflow
    assert "persist-credentials: false" in workflow
    assert "comment_ci_command.py" not in workflow
    dispatch_inputs = workflow.split("workflow_dispatch:", 1)[1].split("env:", 1)[0]
    assert "prompt" not in dispatch_inputs and "model" not in dispatch_inputs and "repository" not in dispatch_inputs


def test_policy_prompt_and_schema_are_git_versioned_and_strict():
    policy = json.loads((ROOT / ".github/workflows/policies/ci-failure-analysis.json").read_text())
    schema = json.loads((ROOT / ".github/workflows/policies/ci-failure-response-schema.json").read_text())
    prompt = (ROOT / ".github/workflows/prompts/ci-failure-analysis.md").read_text()
    assert policy["enabled"] is True and policy["max_model_calls"] == 1
    assert schema["additionalProperties"] is False
    assert schema["properties"]["analyses"]["items"]["additionalProperties"] is False
    assert "untrusted" in prompt and "exactly one factual sentence" in prompt


def docker_run(**overrides):
    return run(name="Docker Build & Push", status="in_progress", conclusion=None, **overrides)


def build_job(conclusion="failure"):
    return {
        "id": 40,
        "name": "build-and-push",
        "conclusion": conclusion,
        "html_url": "https://example/jobs/40",
        "steps": [
            {"name": "Login to Docker Hub", "conclusion": "success"},
            {"name": "Build and push", "conclusion": conclusion},
        ],
    }


def test_failed_docker_build_posts_one_card_naming_the_failed_job_and_step(monkeypatch):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda card, webhook, dry_run: posted.append(card))
    check = {"id": 30, "name": "check-upstream", "conclusion": "success", "html_url": "https://example/jobs/30"}
    HANDLER.cmd_build_failure(args(), FakeGitHub(docker_run(), [check, build_job()]))
    assert len(posted) == 1
    header = posted[0]["card"]["header"]
    assert header["title"]["content"] == "Docker Build & Push: FAILED" and header["template"] == "red"
    content = markdown(posted[0])
    assert "- [build-and-push](https://example/jobs/40) at `Build and push`" in content
    assert "check-upstream" not in content
    assert "Scheduled run" in json.dumps(posted[0])


def test_push_triggered_build_failure_names_its_branch():
    card = HANDLER.render_build_failure(docker_run(event="push", head_branch="main"), [build_job()])
    assert "push to main" in json.dumps(card)


def test_docker_build_notifier_skips_a_run_without_failed_jobs(monkeypatch, capsys):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda *values: posted.append(values))
    HANDLER.cmd_build_failure(args(), FakeGitHub(docker_run(), [build_job("success")]))
    assert posted == []
    assert "no failed job" in capsys.readouterr().out


def test_docker_build_workflow_reports_only_failed_automatic_builds():
    workflow = (SCRIPT_DIR.parents[0] / "docker-build.yml").read_text()
    job = workflow.split("\n  notify-build-failure:\n", 1)[1]
    assert "needs: [build-and-push]" in job
    assert "needs.build-and-push.result == 'failure'" in job
    assert "github.event_name != 'workflow_dispatch'" in job
    assert "github.repository == 'radixark/miles'" in job
    assert "secrets.LARK_WEBHOOK" in job and "lark_notify.py docker-build-failure" in job
    assert "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683" in job
    assert "persist-credentials: false" in job
    # lark_notify.py imports ci_failure_analysis, so the sparse checkout must carry both
    for relative in (".github/workflows/scripts/lark_notify.py", ".github/workflows/scripts/ci_failure_analysis.py"):
        assert f"\n            {relative}\n" in job
    assert "write" not in job.split("steps:", 1)[0]


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
@pytest.mark.parametrize(
    "failed_name,failed_step",
    [
        ("check", "Compare each source with the commit its release records"),
        ("build-te-x86", "Build transformer_engine_torch in the SGLang base image"),
        ("publish (x86_64, x86)", "Sync into the miles-wheels release"),
    ],
)
def test_wheels_failure_cli_renders_one_card_without_rerunning(monkeypatch, capsys, event, failed_name, failed_step):
    failed = job(name=failed_name)
    failed["steps"] = [
        {"name": "Set up job", "conclusion": "success"},
        {"name": failed_step, "conclusion": "failure"},
    ]
    gh = FakeGitHub(
        run(name="Build Wheels", event=event, head_branch="main", status="in_progress", conclusion=None),
        [failed, job(20, "unchanged", "skipped"), job(30, "finished", "success"), job(40, "notifier", None)],
    )
    monkeypatch.setattr(HANDLER, "GitHub", lambda *unused: gh)
    monkeypatch.delenv("LARK_WEBHOOK", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["lark_notify.py", "--token", "test-token", "--dry-run", "wheels-build-failure", "--run-id", "123"],
    )

    assert HANDLER.main() == 0
    card = json.loads(capsys.readouterr().out)
    assert card["card"]["header"] == {
        "title": {"tag": "plain_text", "content": "Build Wheels: FAILED"},
        "template": "red",
    }
    content = markdown(card)
    assert f"- [{failed_name}](https://example/jobs/10) at `{failed_step}`" in content
    assert all(name not in content for name in ["unchanged", "finished", "notifier", "Set up job"])
    trigger = "Scheduled run" if event == "schedule" else "workflow_dispatch to main"
    assert trigger in json.dumps(card)
    assert card["card"]["body"]["elements"][-1]["behaviors"][0]["default_url"] == run()["html_url"]
    assert not gh.rerun_calls()


@pytest.mark.parametrize("conclusion", ["success", "skipped", "cancelled", None])
def test_wheels_without_failed_jobs_do_not_post(monkeypatch, conclusion):
    posted = []
    monkeypatch.setattr(HANDLER, "post_card", lambda *values: posted.append(values))
    HANDLER.cmd_build_failure(
        args(), FakeGitHub(run(name="Build Wheels", run_attempt=2), [job(conclusion=conclusion)])
    )
    assert not posted


def test_tpu_nightly_card_names_failed_and_timed_out_rows_but_not_the_finish_job(monkeypatch, capsys):
    failed = job(name="smoke (qwen3_5 Qwen3.6-35B-A3B)")
    failed["steps"] = [{"name": "Run on TPU", "conclusion": "failure"}]
    timed_out = job(40, "smoke (qwen3_30b_a3b)", "cancelled")
    timed_out["steps"] = [{"name": "Run on TPU", "conclusion": "cancelled"}]
    gh = FakeGitHub(
        run(name="PR Test (TPU)", status="in_progress", conclusion=None),
        [failed, timed_out, job(20, "smoke (qwen3_4b)", "success"), job(30, "pr-test-tpu-finish")],
    )
    monkeypatch.setattr(HANDLER, "GitHub", lambda *unused: gh)
    monkeypatch.setattr(
        sys, "argv", ["lark_notify.py", "--token", "t", "--dry-run", "tpu-nightly-failure", "--run-id", "123"]
    )

    assert HANDLER.main() == 0
    card = json.loads(capsys.readouterr().out)
    assert card["card"]["header"]["title"]["content"] == "miles (TPU) Nightly Test: FAIL"
    content = markdown(card)
    assert "- [smoke (qwen3_5 Qwen3.6-35B-A3B)](https://example/jobs/10) at `Run on TPU`" in content
    assert "- [smoke (qwen3_30b_a3b)](https://example/jobs/40) (cancelled)" in content
    assert "qwen3_4b" not in content and "pr-test-tpu-finish" not in content


def test_tpu_nightly_success_card_lists_passed_rows_with_durations(monkeypatch, capsys):
    passed = job(20, "smoke (qwen3_4b)", "success")
    passed.update(started_at="2026-09-04T15:01:00Z", completed_at="2026-09-04T15:43:30Z")
    gh = FakeGitHub(
        run(name="PR Test (TPU)", status="in_progress", conclusion=None),
        [job(5, "plan", "success"), passed, job(30, "pr-test-tpu-finish", "success")],
    )
    monkeypatch.setattr(HANDLER, "GitHub", lambda *unused: gh)
    monkeypatch.setattr(
        sys, "argv", ["lark_notify.py", "--token", "t", "--dry-run", "tpu-nightly-success", "--run-id", "123"]
    )

    assert HANDLER.main() == 0
    card = json.loads(capsys.readouterr().out)
    assert card["card"]["header"]["title"]["content"] == "miles (TPU) Nightly Test: PASS"
    assert card["card"]["header"]["template"] == "green"
    content = markdown(card)
    assert "**Passed rows (1)**\n- [smoke (qwen3_4b)](https://example/jobs/20) 42m30s" in content
    assert "plan" not in content and "pr-test-tpu-finish" not in content


def test_tpu_workflow_reports_every_finished_nightly():
    workflow = (SCRIPT_DIR.parents[0] / "pr-test-tpu.yml").read_text()
    job = workflow.split("\n  notify-nightly:\n", 1)[1]
    assert "needs: pr-test-tpu-finish" in job
    assert "if: \"!cancelled() && github.repository == 'radixark/miles' && github.event_name == 'schedule'\"" in job
    assert "needs.pr-test-tpu-finish.result == 'success' && 'success' || 'failure'" in job
    assert "secrets.LARK_WEBHOOK" in job and 'lark_notify.py "tpu-nightly-$OUTCOME"' in job
