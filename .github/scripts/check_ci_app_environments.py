"""Read-only checks for the CI App key migration in docs/developer/ci/06-build-wheels.md."""

import argparse
import json
import subprocess
from datetime import datetime
from urllib.parse import urlencode

KEY = "CI_APP_PRIVATE_KEY"
LEGACY_KEY = "CI_COMMAND_APP_PRIVATE_KEY"
REFS = {
    "publish": {("branch", "main")},
    "release": {("branch", "main"), ("branch", "release/*"), ("tag", "v*")},
}


def get(path, *, paginate=False):
    args = ["gh", "api", "--hostname", "github.com", "--method", "GET", f"repos/radixark/miles/{path}"]
    if paginate:
        args.extend(["--paginate", "--slurp"])
    try:
        return json.loads(subprocess.check_output(args))
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read {path}. Check gh access and repository settings. {error}") from error


def entries(path, field):
    pages = get(path, paginate=True)
    items = [item for page in pages for item in page[field]]
    if not pages or any(page["total_count"] != len(items) for page in pages):
        raise SystemExit(f"Incomplete results for {path}. Retry the check.")
    return items


def secret_names(path):
    return {secret["name"] for secret in entries(path, "secrets")}


def check_environment(name, expected_refs):
    path = f"environments/{name}"
    env = get(path)
    policy = env["deployment_branch_policy"]
    if not policy or not policy["custom_branch_policies"] or policy["protected_branches"]:
        raise SystemExit(f"{name} must use Selected branches and tags.")
    rules = entries(f"{path}/deployment-branch-policies", "branch_policies")
    refs = {(rule.get("type"), rule["name"]) for rule in rules}
    if refs != expected_refs:
        raise SystemExit(f"{name} needs exactly {sorted(expected_refs)}, got {refs}.")

    protections = env["protection_rules"]
    reviewers = [rule for rule in protections if rule["type"] == "required_reviewers"]
    if name == "release" and not any(rule["reviewers"] for rule in reviewers):
        raise SystemExit("Configure required reviewers for release.")
    if name == "publish":
        if reviewers:
            raise SystemExit("Required reviewers would block unattended publish jobs.")
        if any(rule["wait_timer"] != 0 for rule in protections if rule["type"] == "wait_timer"):
            raise SystemExit("Disable the wait timer to avoid delaying unattended publish jobs.")


def check_old_runs(cutover):
    # Older callers could inherit the key. Check the whole repo, including runs awaiting approval.
    for status in ("requested", "waiting", "pending", "queued", "in_progress"):
        query = urlencode({"status": status, "created": f"<={cutover}", "per_page": 1})
        runs = get(f"actions/runs?{query}")
        count = runs["total_count"]
        rows = runs.get("workflow_runs")
        if count != 0 or rows != []:
            message = f"Wait for pre-cutover {status} runs (total_count={count}) to finish and retry."
            url = rows[0].get("html_url") if rows else None
            if url:
                message += f" See {url}"
            raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["policies", "cleanup", "final"])
    parser.add_argument("--cutover", help="UTC time recorded after switching both workflows, YYYY-MM-DDTHH:MM:SSZ")
    args = parser.parse_args()
    if args.stage == "cleanup":
        try:
            datetime.strptime(args.cutover or "", "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            parser.error("cleanup requires --cutover YYYY-MM-DDTHH:MM:SSZ")
    elif args.cutover:
        parser.error("--cutover applies only to cleanup")

    for name, refs in REFS.items():
        check_environment(name, refs)
        if args.stage != "policies" and KEY not in secret_names(f"environments/{name}/secrets"):
            raise SystemExit(f"Missing {KEY} in {name}.")

    if args.stage == "cleanup":
        check_old_runs(args.cutover)
    if args.stage != "policies":
        remaining = [
            f"{scope}/{name}"
            for scope in ("actions/secrets", "actions/organization-secrets")
            for name in sorted(secret_names(scope) & {KEY, LEGACY_KEY})
        ]
        if remaining:
            message = f"App key still available through {', '.join(remaining)}."
            if args.stage == "final":
                raise SystemExit(message)
            print(message)

    print(f"{args.stage} checks passed for radixark/miles.")


if __name__ == "__main__":
    main()
