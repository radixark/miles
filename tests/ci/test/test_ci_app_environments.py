"""Exercise the admin checks offline, including the exact GitHub CLI requests."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs

import pytest
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

SCRIPT = Path(__file__).resolve().parents[3] / ".github/scripts/check_ci_app_environments.py"
KEY = {"name": "CI_APP_PRIVATE_KEY"}
LEGACY_KEY = {"name": "CI_COMMAND_APP_PRIVATE_KEY"}
CUTOVER = "2026-01-01T00:00:00Z"


@pytest.fixture
def api(monkeypatch):
    main = {"type": "branch", "name": "main"}
    release = [main, {"type": "branch", "name": "release/*"}, {"type": "tag", "name": "v*"}]
    approval = {"type": "required_reviewers", "reviewers": [{"type": "Team", "reviewer": {"id": 1}}]}
    data = {"actions/secrets": [], "actions/organization-secrets": []}
    for name, refs in (("publish", [main]), ("release", release)):
        path = f"environments/{name}"
        data[path] = {
            "deployment_branch_policy": {"custom_branch_policies": True, "protected_branches": False},
            "protection_rules": [approval] if name == "release" else [],
        }
        data[f"{path}/deployment-branch-policies"] = refs
        data[f"{path}/secrets"] = [KEY]

    def request(args):
        assert args[:6] == ["gh", "api", "--hostname", "github.com", "--method", "GET"]
        assert args[6].startswith("repos/radixark/miles/")
        path, _, query = args[6].removeprefix("repos/radixark/miles/").partition("?")
        if path == "actions/runs":
            params = parse_qs(query)
            assert params["created"] == [f"<={CUTOVER}"]
            assert params["per_page"] == ["1"]
            return json.dumps(data.get(params["status"][0], {"total_count": 0, "workflow_runs": []}))
        value = data[path]
        if isinstance(value, Exception):
            raise value
        if isinstance(value, list):
            assert args[7:] == ["--paginate", "--slurp"]
            field = "branch_policies" if path.endswith("deployment-branch-policies") else "secrets"
            pages = [value[:1], value[1:]] if len(value) > 1 else [value]
            value = [{"total_count": len(value), field: page} for page in pages]
        return json.dumps(value)

    monkeypatch.setattr(subprocess, "check_output", request)
    return data


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
    runpy.run_path(str(SCRIPT), run_name="__main__")


@pytest.mark.parametrize("secrets", [[], [LEGACY_KEY]])
def test_environment_requires_current_key_after_policies(api, monkeypatch, secrets):
    api["environments/release/secrets"] = secrets
    run(monkeypatch, "policies")
    for args in [("cleanup", "--cutover", CUTOVER), ("final",)]:
        with pytest.raises(SystemExit, match="Missing CI_APP_PRIVATE_KEY in release"):
            run(monkeypatch, *args)


@pytest.mark.parametrize("scope", ["actions/secrets", "actions/organization-secrets"])
@pytest.mark.parametrize("key", [KEY, LEGACY_KEY])
def test_migration_stages(api, monkeypatch, capsys, scope, key):
    api[scope] = [{"name": "OTHER"}, key]
    run(monkeypatch, "cleanup", "--cutover", CUTOVER)
    grant = f"{scope}/{key['name']}"
    assert grant in capsys.readouterr().out
    with pytest.raises(SystemExit, match=grant):
        run(monkeypatch, "final")
    api[scope].remove(key)
    run(monkeypatch, "final")


def test_cleanup_and_final_list_every_grant(api, monkeypatch, capsys):
    scopes = ("actions/secrets", "actions/organization-secrets")
    for scope in scopes:
        api[scope] = [KEY, LEGACY_KEY, {"name": "OTHER"}]
    run(monkeypatch, "cleanup", "--cutover", CUTOVER)
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "final")
    for message in (capsys.readouterr().out, str(error.value)):
        for scope in scopes:
            assert f"{scope}/CI_APP_PRIVATE_KEY" in message
            assert f"{scope}/CI_COMMAND_APP_PRIVATE_KEY" in message
        assert "OTHER" not in message


@pytest.mark.parametrize("status", ["requested", "waiting", "pending", "queued", "in_progress"])
def test_cleanup_waits_for_old_runs(api, monkeypatch, status):
    url = "https://github.com/radixark/miles/actions/runs/123"
    api[status] = {"total_count": 3, "workflow_runs": [{"html_url": url}]}
    with pytest.raises(SystemExit, match=status) as error:
        run(monkeypatch, "cleanup", "--cutover", CUTOVER)
    assert "total_count=3" in str(error.value)
    assert url in str(error.value)


@pytest.mark.parametrize("rows", [None, [], [{"id": 123}]])
def test_cleanup_blocks_without_a_run_link(api, monkeypatch, rows):
    api["waiting"] = {"total_count": 1, "workflow_runs": rows}
    with pytest.raises(SystemExit, match="waiting.*total_count=1"):
        run(monkeypatch, "cleanup", "--cutover", CUTOVER)


@pytest.mark.parametrize("args", [(), ("--cutover", "yesterday")])
def test_cleanup_needs_a_timestamp(api, monkeypatch, args):
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "cleanup", *args)
    assert error.value.code == 2


def test_policy_requires_exact_ref_types_and_no_extra_rules(api, monkeypatch):
    api["environments/release/deployment-branch-policies"][-1]["type"] = "branch"
    with pytest.raises(SystemExit, match="release needs exactly"):
        run(monkeypatch, "policies")
    api["environments/publish/deployment-branch-policies"].append({"type": "branch", "name": "*"})
    with pytest.raises(SystemExit, match="publish needs exactly"):
        run(monkeypatch, "policies")


def test_environment_protections(api, monkeypatch):
    api["environments/release"]["protection_rules"][0]["reviewers"] = []
    with pytest.raises(SystemExit, match="required reviewers"):
        run(monkeypatch, "policies")
    api["environments/publish"]["deployment_branch_policy"] = None
    with pytest.raises(SystemExit, match="Selected branches"):
        run(monkeypatch, "policies")


def test_only_unattended_publish_requires_a_zero_wait_timer(api, monkeypatch):
    api["environments/release"]["protection_rules"].append({"type": "wait_timer", "wait_timer": 10})
    api["environments/publish"]["protection_rules"] = [{"type": "wait_timer", "wait_timer": 0}]
    run(monkeypatch, "policies")
    api["environments/publish"]["protection_rules"][0]["wait_timer"] = 10
    with pytest.raises(SystemExit, match="wait timer.*publish"):
        run(monkeypatch, "policies")


def test_unreadable_organization_grants_are_not_absence(api, monkeypatch):
    api["actions/organization-secrets"] = subprocess.CalledProcessError(1, "gh")
    with pytest.raises(SystemExit, match="Cannot read actions/organization-secrets"):
        run(monkeypatch, "final")


def test_partial_secret_list_fails_closed(monkeypatch):
    page = {"total_count": 2, "secrets": [{"name": "OTHER"}]}
    monkeypatch.setattr(subprocess, "check_output", lambda args: json.dumps([page]))
    with pytest.raises(SystemExit, match="Incomplete results"):
        runpy.run_path(str(SCRIPT))["secret_names"]("actions/secrets")
