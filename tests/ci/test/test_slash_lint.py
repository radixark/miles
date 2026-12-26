"""Run the slash-lint gate offline with GitHub's branch activity and comment timestamps."""

import subprocess
from pathlib import Path

import pytest
import yaml
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

WORKFLOW = Path(__file__).resolve().parents[3] / ".github/workflows/bot-slash-lint.yaml"
SHA = "a" * 40
REF = "refs/heads/fix/style"


@pytest.mark.parametrize(
    "activity,allowed",
    [
        (f"{REF}\t{SHA}\t2026-01-01T00:00:01Z", True),
        (f"{REF}\t{SHA}\t2026-01-01T00:00:02Z", False),
        (f"{REF}\t{SHA}\t2026-01-01T00:00:03Z", False),
        (f"{REF}\t{'b' * 40}\t2026-01-01T00:00:01Z", False),
        (f"refs/heads/other\t{SHA}\t2026-01-01T00:00:01Z", False),
        (f"{REF}\t{SHA}\tinvalid", False),
        ("", False),
    ],
)
def test_slash_lint_requires_a_matching_push_before_the_comment(tmp_path, activity, allowed):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["slash_lint_codebase"]["steps"]
    gate = next(step for step in steps if step.get("id") == "gate")
    output = tmp_path / "outputs"
    stub = """
    gh() {
        case "$*" in
            "api repos/test/repo/pulls/42 "*) echo "$PULL" ;;
            *"repos/test/repo/activity "*"ref=refs/heads/fix/style "*) echo "$ACTIVITY" ;;
            *) return 1 ;;
        esac
    }
    """
    result = subprocess.run(
        ["bash", "-ec", stub + gate["run"]],
        env={
            "REPO": "test/repo",
            "PR_NUMBER": "42",
            "PULL": f"open\ttest/repo\t{SHA}\tfix/style",
            "ACTIVITY": activity,
            "COMMENT_AT": "2026-01-01T00:00:02Z",
            "GITHUB_OUTPUT": str(output),
        },
    )
    if allowed:
        assert result.returncode == 0
        assert gate["env"]["COMMENT_AT"] == "${{ github.event.comment.created_at }}"
        assert output.read_text().splitlines() == [f"head_sha={SHA}", "head_ref=fix/style"]
    else:
        assert result.returncode != 0
        assert not output.exists()
