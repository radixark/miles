#!/usr/bin/env python3
"""
Post Miles CI health cards to a Lark group via an incoming webhook.

Used by .github/workflows/ci-lark-notify.yml (scheduled PR Test results),
.github/workflows/docker-build.yml (failed automatic image builds),
.github/workflows/build-wheels.yml (failed wheel builds and publication), and
.github/workflows/pr-test-tpu.yml (the TPU nightly's result). Needs
GITHUB_TOKEN and LARK_WEBHOOK, or --dry-run to print the card JSON instead of posting.
"""

import argparse
import base64
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ci_failure_analysis import AnalysisOutcome, analyze_failures

DEFAULT_REPO = "radixark/miles"
LOCAL_TZ = ZoneInfo("America/Los_Angeles")
GITHUB_API = "https://api.github.com"
SAFE_GITHUB_DOWNLOAD_HOSTS = (
    ".amazonaws.com",
    ".blob.core.windows.net",
    ".github.com",
    ".githubusercontent.com",
)

FAILED_CONCLUSIONS = {"failure", "timed_out", "startup_failure", "action_required"}
# Aggregator jobs fail whenever any other job fails; listing them is noise.
AGGREGATOR_JOB_RE = re.compile(r"^(check-all-jobs|pr-test-finish|pr-test-tpu-finish)$")
MAX_LISTED_JOBS = 15
# Bounds the transfer when the storage backend reports no length and ignores the range.
MAX_LOG_STREAM_BYTES = 64 * 1024 * 1024


# --------------------------------------------------------------------------
# GitHub API
# --------------------------------------------------------------------------


class GitHub:
    def __init__(self, token: str, repo: str, *, timeout: int = 60, retries: int = 5):
        self.token = token
        self.repo = repo
        self.timeout = timeout
        self.retries = retries

    def get(self, path: str, params: dict | None = None, retries: int | None = None) -> Any:
        retries = self.retries if retries is None else retries
        url = f"{GITHUB_API}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                try:
                    body = e.read()
                except http.client.IncompleteRead as exc:
                    body = exc.partial
                body = body.decode("utf-8", errors="replace")
                transient = e.code in (429, 502, 503, 504) or (e.code == 403 and "rate limit" in body.lower())
                if not transient or attempt == retries - 1:
                    raise RuntimeError(f"GET {url} -> {e.code}: {body[:300]}") from e
            except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, ConnectionError) as e:
                if attempt == retries - 1:
                    raise RuntimeError(f"GET {url} failed: {e}") from e
            time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def paginate(self, path: str, key: str, params: dict | None = None, max_pages: int = 100) -> list:
        params = dict(params or {})
        # Large jobs pages intermittently return truncated bodies or 502s on reruns.
        params.setdefault("per_page", 30)
        items: list = []
        for page in range(1, max_pages + 1):
            params["page"] = page
            data = self.get(path, params)
            chunk = data.get(key, [])
            items.extend(chunk)
            if len(chunk) < params["per_page"]:
                break
        return items

    def run(self, run_id: int) -> dict:
        return self.get(f"repos/{self.repo}/actions/runs/{run_id}")

    def run_jobs(self, run_id: int) -> list:
        return self.paginate(
            f"repos/{self.repo}/actions/runs/{run_id}/jobs",
            "jobs",
            # latest attempt per job; jobs not rerun keep their earlier result
            {"filter": "latest"},
        )

    def run_attempt_jobs(self, run_id: int, attempt: int) -> list:
        return self.paginate(f"repos/{self.repo}/actions/runs/{run_id}/attempts/{attempt}/jobs", "jobs")

    def rerun_failed_jobs(self, run_id: int) -> None:
        url = f"{GITHUB_API}/repos/{self.repo}/actions/runs/{run_id}/rerun-failed-jobs"
        req = urllib.request.Request(url, data=b"", method="POST")
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = resp.status
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST {url} -> {e.code}: {body[:300]}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"POST {url} failed: {e}") from e
        if status != 201:
            raise RuntimeError(f"POST {url} -> {status}")

    def paginate_list(self, path: str, params: dict | None = None, max_pages: int = 10) -> list:
        params = dict(params or {})
        params.setdefault("per_page", 100)
        items: list = []
        for page in range(1, max_pages + 1):
            params["page"] = page
            chunk = self.get(path, params)
            if not isinstance(chunk, list):
                raise RuntimeError("GitHub API returned an unexpected list response")
            items.extend(chunk)
            if len(chunk) < params["per_page"]:
                break
        return items

    def _download_tail(self, path: str, max_bytes: int, retries: int | None = None) -> bytes:
        retries = self.retries if retries is None else retries
        if max_bytes <= 0:
            return b""
        url = f"{GITHUB_API}/{path}"
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        for attempt in range(retries):
            try:
                opener = urllib.request.build_opener(_NoRedirect())
                with opener.open(request, timeout=self.timeout) as response:
                    return _read_tail(response, max_bytes)
            except urllib.error.HTTPError as exc:
                if exc.code in (301, 302, 303, 307, 308):
                    location = exc.headers.get("Location")
                    if not location:
                        raise RuntimeError(f"GET {url} -> redirect without location") from exc
                    target = urllib.parse.urlparse(location)
                    hostname = (target.hostname or "").lower()
                    if target.scheme != "https" or not hostname.endswith(SAFE_GITHUB_DOWNLOAD_HOSTS):
                        raise RuntimeError(f"GET {url} -> unsafe redirect") from exc
                    try:
                        return self._download_tail_from(location, max_bytes)
                    except (urllib.error.HTTPError, urllib.error.URLError) as redirect_exc:
                        if attempt == retries - 1:
                            raise RuntimeError(f"GET {url} redirected download failed") from redirect_exc
                elif exc.code not in (429, 502, 503, 504) or attempt == retries - 1:
                    raise RuntimeError(f"GET {url} -> {exc.code}") from exc
            except urllib.error.URLError as exc:
                if attempt == retries - 1:
                    raise RuntimeError(f"GET {url} failed") from exc
            time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def _download_tail_from(self, location: str, max_bytes: int) -> bytes:
        # The log storage backend ignores suffix ranges, so the tail needs an explicit offset.
        with urllib.request.urlopen(location, timeout=self.timeout) as response:
            length = response.headers.get("Content-Length")
            total = int(length) if length is not None and length.isdigit() else 0
            if total <= max_bytes:
                return _read_tail(response, max_bytes)
        ranged = urllib.request.Request(location, headers={"Range": f"bytes={total - max_bytes}-{total - 1}"})
        with urllib.request.urlopen(ranged, timeout=self.timeout) as response:
            return _read_tail(response, max_bytes)

    def job_log(self, job_id: int, max_bytes: int) -> str:
        if isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0:
            raise ValueError("job_id must be a positive integer")
        return self._download_tail(f"repos/{self.repo}/actions/jobs/{job_id}/logs", max_bytes).decode(
            "utf-8", errors="replace"
        )

    def pulls_for_commit(self, sha: str) -> list:
        pulls = self.get(f"repos/{self.repo}/commits/{sha}/pulls")
        if not isinstance(pulls, list):
            raise RuntimeError("GitHub API returned an unexpected pull response")
        return pulls

    def pull_files(self, pull_number: int) -> list:
        return self.paginate_list(f"repos/{self.repo}/pulls/{pull_number}/files", max_pages=3)

    def commits_for_path(self, path: str, sha: str, limit: int) -> list:
        commits = self.get(f"repos/{self.repo}/commits", {"path": path, "sha": sha, "per_page": limit})
        if not isinstance(commits, list):
            raise RuntimeError("GitHub API returned an unexpected commit response")
        return commits

    def file_content(self, path: str, sha: str, max_bytes: int) -> str:
        payload = self.get(f"repos/{self.repo}/contents/{urllib.parse.quote(path)}", {"ref": sha})
        if payload.get("encoding") != "base64" or not isinstance(payload.get("content"), str):
            raise RuntimeError("GitHub content response is not a base64 file")
        try:
            encoded = "".join(payload["content"].split())
            decoded = base64.b64decode(encoded, validate=True)[:max_bytes]
        except (ValueError, TypeError) as exc:
            raise RuntimeError("GitHub content response has invalid base64") from exc
        if b"\0" in decoded:
            raise RuntimeError("GitHub content response is binary")
        return decoded.decode("utf-8", errors="replace")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_tail(response: Any, max_bytes: int) -> bytes:
    """Keep the last max_bytes of the body; failures are reported at the end of a job log."""
    chunks: deque[bytes] = deque()
    held = 0
    streamed = 0
    while streamed < MAX_LOG_STREAM_BYTES:
        chunk = response.read(min(65_536, MAX_LOG_STREAM_BYTES - streamed))
        if not chunk:
            break
        streamed += len(chunk)
        chunks.append(chunk)
        held += len(chunk)
        while chunks and held - len(chunks[0]) >= max_bytes:
            held -= len(chunks.popleft())
    return b"".join(chunks)[-max_bytes:]


# --------------------------------------------------------------------------
# Lark card (schema 2.0)
# --------------------------------------------------------------------------


def md(text: str) -> dict:
    return {"tag": "markdown", "content": text}


def grey(text: str) -> str:
    return f"<font color='grey'>{text}</font>"


def kv_columns(pairs: list) -> dict:
    return {
        "tag": "column_set",
        "flex_mode": "flow",
        "horizontal_spacing": "default",
        "columns": [
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [md(f"{grey(k)}\n**{v}**")],
            }
            for k, v in pairs
        ],
    }


def button(text: str, url: str) -> dict:
    return {
        "tag": "button",
        "text": {"tag": "plain_text", "content": text},
        "type": "default",
        "behaviors": [{"type": "open_url", "default_url": url}],
    }


HR = {"tag": "hr"}


def build_card(title: str, color: str, elements: list, buttons: list) -> dict:
    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": color,  # red | orange | green | blue | grey
            },
            "body": {"elements": elements + [button(t, u) for t, u in buttons]},
        },
    }


def post_card(card: dict, webhook: str, dry_run: bool) -> None:
    if dry_run:
        print(json.dumps(card, indent=2))
        return
    req = urllib.request.Request(
        webhook,
        data=json.dumps(card).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if body.get("code", body.get("StatusCode")) not in (0, None):
        raise RuntimeError(f"Lark webhook rejected message: {body}")
    print(f"posted: {card['card']['header']['title']['content']}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def fmt_local(dt: datetime | None) -> str:
    if dt is None:
        return "-"
    return dt.astimezone(LOCAL_TZ).strftime("%Y-%m-%d %I:%M %p %Z")


def ci_display_name(run: dict) -> str:
    if run["event"] != "schedule":
        return run["name"]
    scheduled_at = parse_time(run["created_at"])
    assert scheduled_at is not None
    # PR Test runs weekly on Saturday and Sunday UTC and nightly Monday through Friday.
    return "Weekly Test" if scheduled_at.weekday() in (5, 6) else "Nightly Test"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def analysis_md(analysis: Any, repo: str) -> list[str]:
    tags = "".join(f"[{tag}]" for tag in analysis.tags)
    headline = " ".join(part for part in (tags, f"`{analysis.test_name}`" if analysis.test_name else "") if part)
    lines = [f"  ↳ {headline}"] if headline else []
    lines.append(f"  ↳ {analysis.reason}")
    if analysis.related_pull_request:
        number = analysis.related_pull_request
        lines.append(f"  ↳ related to [PR #{number}](https://github.com/{repo}/pull/{number})")
    return lines


def group_identical_failures(jobs: list, reasons: dict | None) -> list[tuple[tuple, list]]:
    """One defect can fail every shard the same way, and repeating it per job buries the rest.

    Jobs group only on an identical, non-empty analysis: without one there is nothing to
    compare, so those rows stay separate as before.
    """
    groups: list[tuple[tuple, list]] = []
    members_by_analyses: dict[tuple, list] = {}
    for job in jobs:
        analyses = tuple((reasons or {}).get(job.get("id")) or ())
        if analyses and analyses in members_by_analyses:
            members_by_analyses[analyses].append(job)
            continue
        members = [job]
        groups.append((analyses, members))
        if analyses:
            members_by_analyses[analyses] = members
    return groups


def list_jobs_md(
    jobs: list, limit: int = MAX_LISTED_JOBS, reasons: dict | None = None, repo: str = DEFAULT_REPO
) -> str:
    lines = []
    for analyses, members in group_identical_failures(jobs[:limit], reasons):
        lines.append("- " + ", ".join(f"[{job['name']}]({job['html_url']})" for job in members))
        for analysis in analyses:
            lines.extend(analysis_md(analysis, repo))
    if len(jobs) > limit:
        lines.append(f"- ... and {len(jobs) - limit} more")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# ci-status
# --------------------------------------------------------------------------


def is_reportable_job(job: dict) -> bool:
    return job.get("conclusion") not in (
        None,
        "skipped",
    ) and not AGGREGATOR_JOB_RE.match(job["name"])


def failed_job_names(jobs: list) -> dict:
    return {j["name"]: j for j in jobs if is_reportable_job(j) and j.get("conclusion") in FAILED_CONCLUSIONS}


def diff_attempts(current: dict, previous: dict) -> dict:
    return {
        "fixed": [j for n, j in previous.items() if n not in current],
        "still": [j for n, j in current.items() if n in previous],
        "new": [j for n, j in current.items() if n not in previous],
    }


def render_ci_status(
    run: dict,
    jobs: list,
    prev_failed: dict | None,
    analysis: AnalysisOutcome | None = None,
    repo: str = DEFAULT_REPO,
) -> dict:
    name = ci_display_name(run)
    attempt = run.get("run_attempt", 1)
    conclusion = run.get("conclusion") or "unknown"
    counted = [j for j in jobs if is_reportable_job(j)]
    failed = failed_job_names(jobs)
    cancelled = [j for j in jobs if j.get("conclusion") == "cancelled"]
    started = parse_time(run.get("run_started_at"))
    updated = parse_time(run.get("updated_at"))
    duration = fmt_duration((updated - started).total_seconds()) if started and updated else "-"

    repo_url = run["html_url"].split("/actions/")[0]
    sha = run["head_sha"]
    subject = ((run.get("head_commit") or {}).get("message") or "").splitlines()
    commit_md = f"[`{sha[:9]}`]({repo_url}/commit/{sha}) {subject[0] if subject else ''}"
    diff = diff_attempts(failed, prev_failed) if prev_failed is not None else None
    flaky = diff["fixed"] if diff else []
    flaky_note = f", {len(flaky)} flaky" if flaky else ""

    if conclusion == "cancelled":
        title = f"{name}: CANCELLED"
        color = "grey"
    elif failed:
        title = f"{name}: FAILED ({len(failed)} of {plural(len(counted), 'job')}{flaky_note})"
        color = "red"
    else:
        title = f"{name}: PASSED ({plural(len(counted), 'job')}{flaky_note})"
        color = "green"

    jobs_summary = f"{len(counted)} total, {len(failed)} failed{flaky_note}"
    if cancelled:
        jobs_summary += f", {len(cancelled)} cancelled"
    commit_label = "Tested main commit" if run["event"] == "schedule" else "Commit"
    elements = [
        md(f"{grey(commit_label)}  {commit_md}"),
        kv_columns(
            [
                ("Started", fmt_local(started)),
                ("Finished", fmt_local(updated)),
                ("Duration", duration),
                ("Jobs", jobs_summary),
            ]
        ),
    ]

    sections = []
    if diff is None:
        if attempt > 1:
            sections.append(grey("Previous attempt unavailable. Flaky jobs could not be identified."))
        if failed:
            sections.append(
                f"**Failed jobs ({len(failed)})**\n"
                f"{list_jobs_md(list(failed.values()), reasons=analysis.reasons if analysis else None, repo=repo)}"
            )
    else:
        remaining_current_jobs = MAX_LISTED_JOBS
        for key, heading in (
            ("fixed", "Flaky, passed on rerun"),
            ("still", "Still failing"),
            ("new", "New failures"),
        ):
            if diff[key]:
                reasons = analysis.reasons if analysis and key in ("still", "new") else None
                limit = MAX_LISTED_JOBS if key == "fixed" else remaining_current_jobs
                sections.append(f"**{heading} ({len(diff[key])})**\n{list_jobs_md(diff[key], limit, reasons, repo)}")
                if key in ("still", "new"):
                    remaining_current_jobs = max(0, remaining_current_jobs - len(diff[key][:limit]))
    if analysis and analysis.unavailable:
        sections.append(grey("AI analysis unavailable"))
    elif analysis and analysis.omitted_count:
        sections.append(grey(f"AI analysis omitted for {plural(analysis.omitted_count, 'additional failed job')}"))
    if sections:
        elements.append(HR)
        elements.append(md("\n\n".join(sections)))

    buttons = [("View run on GitHub", run["html_url"])]
    if attempt > 1:
        buttons.append((f"View attempt {attempt - 1}", f"{run['html_url']}/attempts/{attempt - 1}"))
    return build_card(title, color, elements, buttons)


def cmd_ci_status(args: argparse.Namespace, gh: GitHub) -> None:
    run = gh.run(args.run_id)
    if run["event"] != "schedule" and not args.any_event:
        print(f"run {args.run_id} event={run['event']} is not a scheduled run; skipping")
        return
    if run.get("status") != "completed":
        print(f"run {args.run_id} status={run.get('status')} is not completed; skipping")
        return
    try:
        jobs = gh.run_jobs(run["id"])
    except RuntimeError:
        conclusion = run.get("conclusion") or "unknown"
        color = "grey"
        if conclusion in FAILED_CONCLUSIONS:
            color = "red"
        elif conclusion == "success":
            color = "green"
        card = build_card(
            f"{ci_display_name(run)}: {conclusion.upper()}",
            color,
            [md("Job details unavailable.")],
            [("View run on GitHub", run["html_url"])],
        )
        post_card(card, args.webhook, args.dry_run)
        raise
    attempt = run.get("run_attempt", 1)
    failed = failed_job_names(jobs)
    # failed nightly jobs get one automatic rerun; the card follows that attempt, so failed means failed twice
    rerun_error = None
    if attempt == 1 and failed and run["event"] == "schedule" and run.get("conclusion") != "cancelled":
        if args.dry_run:
            print(f"dry-run: would rerun {plural(len(failed), 'failed job')} of run {run['id']}")
            return
        try:
            gh.rerun_failed_jobs(run["id"])
        except RuntimeError as exc:
            # a refused rerun must not cost the nightly its report: post attempt 1, then fail
            rerun_error = exc
        else:
            print(
                f"rerun requested for {plural(len(failed), 'failed job')} of run {run['id']}; card follows attempt 2"
            )
            return
    if args.rerun_only:
        if rerun_error is not None:
            raise rerun_error
        print(f"run {run['id']} is final; --rerun-only posts no card")
        return
    prev_failed = None
    if attempt > 1:
        try:
            prev_failed = failed_job_names(gh.run_attempt_jobs(run["id"], attempt - 1))
        except RuntimeError as exc:
            print(f"Previous attempt unavailable: {exc}", file=sys.stderr)
    current_failed = list(failed.values())
    if prev_failed is not None:
        diff = diff_attempts(failed, prev_failed)
        current_failed = diff["still"] + diff["new"]
    analysis = None
    if current_failed:
        analysis_token = os.environ.get("CI_FAILURE_ANALYSIS_GITHUB_TOKEN")
        analysis_gh = GitHub(analysis_token, args.repo, timeout=15, retries=2) if analysis_token else None
        try:
            analysis = analyze_failures(
                run=run,
                jobs=current_failed[:MAX_LISTED_JOBS],
                repo=args.repo,
                gh=analysis_gh,
                emit=lambda line: print(line, file=sys.stderr),
            )
        except Exception as exc:
            print(f"ci_failure_analysis_unexpected={type(exc).__name__}", file=sys.stderr)
            analysis = AnalysisOutcome(enabled=True, reasons={}, unavailable=True)
    post_card(render_ci_status(run, jobs, prev_failed, analysis, args.repo), args.webhook, args.dry_run)
    if rerun_error is not None:
        raise rerun_error


# --------------------------------------------------------------------------
# build failures
# --------------------------------------------------------------------------


def failed_steps(job: dict) -> list[str]:
    return [step["name"] for step in job.get("steps") or [] if step.get("conclusion") in FAILED_CONCLUSIONS]


def run_header(run: dict) -> list:
    repo_url = run["html_url"].split("/actions/")[0]
    sha = run["head_sha"]
    subject = ((run.get("head_commit") or {}).get("message") or "").splitlines()
    commit_md = f"[`{sha[:9]}`]({repo_url}/commit/{sha}) {subject[0] if subject else ''}"
    trigger = "Scheduled run" if run["event"] == "schedule" else f"{run['event']} to {run['head_branch']}"
    return [
        md(f"{grey('Miles commit')}  {commit_md}"),
        kv_columns([("Trigger", trigger), ("Started", fmt_local(parse_time(run.get("run_started_at"))))]),
        HR,
    ]


def render_build_failure(run: dict, failed: list, title: str | None = None) -> dict:
    rows = []
    for job in failed[:MAX_LISTED_JOBS]:
        steps = ", ".join(f"`{name}`" for name in failed_steps(job))
        rows.append(f"- [{job['name']}]({job['html_url']})" + (f" at {steps}" if steps else f" ({job['conclusion']})"))
    if len(failed) > MAX_LISTED_JOBS:
        rows.append(f"- ... and {len(failed) - MAX_LISTED_JOBS} more")
    elements = run_header(run) + [md(f"**Failed jobs ({len(failed)})**\n" + "\n".join(rows))]
    return build_card(title or f"{run['name']}: FAILED", "red", elements, [("View run on GitHub", run["html_url"])])


def cmd_build_failure(
    args: argparse.Namespace, gh: GitHub, conclusions: set[str] = FAILED_CONCLUSIONS, title: str | None = None
) -> None:
    # Runs as a job of the build's own workflow run, so the run is still in progress.
    run = gh.run(args.run_id)
    failed = [job for job in gh.run_jobs(run["id"]) if is_reportable_job(job) and job.get("conclusion") in conclusions]
    if not failed:
        print(f"run {args.run_id} has no failed job; skipping")
        return
    post_card(render_build_failure(run, failed, title), args.webhook, args.dry_run)


TPU_NIGHTLY_TITLE = "miles (TPU) Nightly Test"


def cmd_tpu_nightly_failure(args: argparse.Namespace, gh: GitHub) -> None:
    # a row that outruns its job's timeout-minutes ends cancelled, not failed
    cmd_build_failure(args, gh, FAILED_CONCLUSIONS | {"cancelled"}, f"{TPU_NIGHTLY_TITLE}: FAIL")


def cmd_tpu_nightly_success(args: argparse.Namespace, gh: GitHub) -> None:
    # runs after pr-test-tpu-finish passed, so every smoke row that ran succeeded
    run = gh.run(args.run_id)
    rows = [
        f"- [{job['name']}]({job['html_url']}) "
        + fmt_duration((parse_time(job["completed_at"]) - parse_time(job["started_at"])).total_seconds())
        for job in gh.run_jobs(run["id"])
        if job["name"].startswith("smoke (") and job.get("conclusion") == "success"
    ]
    elements = run_header(run) + [md(f"**Passed rows ({len(rows)})**\n" + "\n".join(rows))]
    card = build_card(f"{TPU_NIGHTLY_TITLE}: PASS", "green", elements, [("View run on GitHub", run["html_url"])])
    post_card(card, args.webhook, args.dry_run)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN"))
    parser.add_argument("--webhook", default=os.environ.get("LARK_WEBHOOK"))
    parser.add_argument("--dry-run", action="store_true", help="print card JSON instead of posting")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ci-status", help="summarize a finished scheduled run")
    p.add_argument("--run-id", type=int, required=True)
    p.add_argument("--any-event", action="store_true", help="also report non-schedule runs")
    p.add_argument("--rerun-only", action="store_true", help="rerun a failed first attempt but post no card")

    p = sub.add_parser("docker-build-failure", help="report a failed automatic Docker image build")
    p.add_argument("--run-id", type=int, required=True)

    p = sub.add_parser("wheels-build-failure", help="report a failed wheel build or publication")
    p.add_argument("--run-id", type=int, required=True)

    p = sub.add_parser("tpu-nightly-failure", help="report failed or timed-out rows of the scheduled TPU smoke run")
    p.add_argument("--run-id", type=int, required=True)

    p = sub.add_parser("tpu-nightly-success", help="report a scheduled TPU smoke run whose rows all passed")
    p.add_argument("--run-id", type=int, required=True)

    args = parser.parse_args()
    if not args.token:
        print("GITHUB_TOKEN (or --token) is required", file=sys.stderr)
        return 2
    if not args.webhook and not args.dry_run:
        print("LARK_WEBHOOK (or --webhook) is required unless --dry-run", file=sys.stderr)
        return 2

    gh = GitHub(args.token, args.repo)
    commands = {
        "ci-status": cmd_ci_status,
        "docker-build-failure": cmd_build_failure,
        "wheels-build-failure": cmd_build_failure,
        "tpu-nightly-failure": cmd_tpu_nightly_failure,
        "tpu-nightly-success": cmd_tpu_nightly_success,
    }
    commands[args.command](args, gh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
