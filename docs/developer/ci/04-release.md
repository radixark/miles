---
title: Release a Version
description: Cut a versioned Miles release branch, run release CI, tag an exact release, and publish the official Docker images.
---

This runbook is for maintainers publishing an official Miles version from `radixark/miles`. It covers the supported path from a base-version bump through the published CUDA 13 Docker image. The version vocabulary and pin ownership live in [Versions and Images](/developer/versions); CI selection details live in [Stage](/developer/ci/00-stage) and [Labels](/developer/ci/01-label).

## Before you start

- Authenticate `gh` to `radixark/miles` with permission to run workflows, push release refs, and open pull requests.
- Choose a base version `X.Y.Z` and an exact release version. The exact version may be `X.Y.Z`, `X.Y.ZrcN`, or `X.Y.Z.postN`; the release branch and `setup.py` always use the base version.
- Keep the release branch unchanged from the start of release CI until the tag workflow successfully pushes the tag. The tag workflow does not check that the tested commit is still the branch tip.
- Treat `force=true` on the tag workflow as an audited emergency bypass, never as the normal path.

The commands below use deliberately invalid placeholders. Replace them before dispatching anything:

```bash
BASE_VERSION=X.Y.Z
EXACT_VERSION=X.Y.Z
RELEASE_BRANCH="release/v${BASE_VERSION}"
```

For a release candidate, keep `BASE_VERSION=X.Y.Z` and set `EXACT_VERSION=X.Y.ZrcN`. A post release similarly uses `EXACT_VERSION=X.Y.Z.postN`.

## 1. Merge the base-version bump

Run the helper workflow, or open an equivalent pull request that changes the single `version="..."` assignment in `setup.py`:

```bash
gh workflow run bot-bump-miles-version.yml -f new_version="${BASE_VERSION}"
```

Pass only `X.Y.Z` here. `setup.py` and the release branch carry the base version; prerelease and post-release suffixes belong only in `EXACT_VERSION` at tag time.

The workflow opens a PR against `main`. A PR created with `GITHUB_TOKEN` does not trigger `pr-test.yml`; close and reopen that PR once to start normal CI, then merge it. Do not cut the release branch until `main` contains the base version.

## 2. Cut the release branch and run release CI

Before dispatching, follow the image-affecting-change guidance in [Docker build](/developer/ci/02-docker-build) and confirm that the latest successful timestamped CUDA 13 development image contains every required image-layer change. If a required build has not run, dispatch it and wait for success:

```bash
gh workflow run docker-build.yml -f variant=cu13 -f image_tag=dev
```

`release-branch-cut.yml` selects the newest `dev-<YYYYMMDDHHMM>` tag and falls back to mutable `dev` if none exists. Stop rather than accepting that fallback.

Dispatch the branch-cut workflow:

```bash
gh workflow run release-branch-cut.yml -f branch_name="${RELEASE_BRANCH}"
```

Add `-f commit_sha=FULL_MAIN_SHA` to cut from a full 40-character commit SHA already on `main`; otherwise the workflow uses the checked-out `main` tip. On the first dispatch, it creates `release/vX.Y.Z`, records the SGLang and Megatron-LM commits in `release-lock.json`, retags the preflighted development image as `release-vX.Y.Z-ci`, and commits the lockfile on the release branch. Re-dispatching an existing branch preserves its lockfile and tests its current tip.

Release CUDA CI uses the CUDA 13 image and the locked `sglang_commit` and `megatron_commit`.

While this run is active, do not push or cherry-pick anything onto the release branch. The workflow pins full-scope CUDA and CPU jobs (`cadence=release`) to the commit captured at the cut and records the `release-ci` status on that same SHA. [Labels](/developer/ci/01-label#cadence-eligibility) owns the cadence details, and [CUDA and CPU](/developer/ci/platforms/cuda#cadence-coverage) documents the release gate. ROCm runs independently and is not part of the release gate.

After the run is green, resolve the branch tip and copy the first column as `RELEASE_SHA`:

```bash
git ls-remote https://github.com/radixark/miles.git "refs/heads/${RELEASE_BRANCH}"
RELEASE_SHA=FULL_RELEASE_SHA
gh api "repos/radixark/miles/commits/${RELEASE_SHA}/status" --jq '[.statuses[] | select(.context == "release-ci")][0].state'
```

The final command must print `success`. Keep using this immutable SHA for the tag step.

## 3. Apply a release hotfix, if needed

Fixes land on `main` first. Cherry-pick exactly one merged PR or one commit already reachable from `main`:

```bash
gh workflow run bot-cherry-pick.yml -f pr_number=PR_NUMBER -f target_branch="${RELEASE_BRANCH}"
# Or use exactly one commit:
gh workflow run bot-cherry-pick.yml -f commit_sha=FULL_MAIN_SHA -f target_branch="${RELEASE_BRANCH}"
```

The workflow rejects commits that touch frozen image-layer files because release CI would still run inside the previously retagged CI image; `requirements.txt` is allowed because CI installs it at runtime and the release build bakes it. If a required fix is rejected for touching an image layer, publish it through a new base-version bump and a fresh branch cut instead of forcing it onto the existing branch.

A release branch cut before `MILES_K8S_MIN_TREE` in `_run-ci-k8s.yml` takes no more hotfixes: its `stage-c-8-gpu-h200` jobs fail the [minimum-tree check](/developer/ci/executors/k8s-workbench#launch-and-time-budget), and cherry-picking that commit does not help, since the check looks for the commit itself. Publish the fix through a new base-version bump and a fresh branch cut there too.

After every successful cherry-pick, repeat step 2, keep the branch frozen during that run, and replace `RELEASE_SHA` with the newly verified tip. An older green status never authorizes the new commit.

## 4. Tag the verified SHA

Re-read the remote branch tip immediately before dispatch and require it to equal the verified SHA, then dispatch the tag workflow with that immutable SHA:

```bash
REMOTE_RELEASE_SHA=$(git ls-remote https://github.com/radixark/miles.git "refs/heads/${RELEASE_BRANCH}" | cut -f1)
if [ "${REMOTE_RELEASE_SHA}" != "${RELEASE_SHA}" ]; then
  echo "release branch moved; rerun release CI on the new tip" >&2
  exit 1
fi
gh workflow run release-tag.yml -f version="${EXACT_VERSION}" -f ref="${RELEASE_SHA}"
```

The workflow checks the version grammar, verifies that `setup.py` contains the base version, requires `release-ci=success` on the checked-out SHA, creates annotated tag `v${EXACT_VERSION}`, and explicitly dispatches the Docker and wheel releases. Passing an immutable SHA fixes the checkout target, but it does not prove that SHA is still the release branch tip. Keep the branch frozen until this workflow succeeds; the comparison above is an operator check because the workflow does not repeat it immediately before pushing the tag.

Do not use `force=true` to bypass missing or failed release CI. If the status is absent, the branch changed or the release run has not finished; rerun step 2 on the final branch tip.

## 5. Verify the published images

`release-docker.yml` builds from `v${EXACT_VERSION}` and publishes `radixark/miles:v${EXACT_VERSION}` for CUDA 13 on `linux/amd64` and `linux/arm64`. Starting with v0.1.1, CUDA 12 release images are not published; previously published CUDA 12 tags remain available.

Verify that the manifest contains both architectures after the workflow succeeds:

```bash
docker buildx imagetools inspect "radixark/miles:v${EXACT_VERSION}"
```

The versioned release does not move `dev` or `latest`.

If the automatic Docker dispatch must be retried, keep its two manual inputs paired to the same immutable tag:

```bash
gh workflow run release-docker.yml -f version="${EXACT_VERSION}" -f ref="v${EXACT_VERSION}"
```

The workflow accepts only `v${EXACT_VERSION}` as an explicit `ref` and checks out `refs/tags/v${EXACT_VERSION}` even when a branch has the same name.

The release jobs (`release-tag`, `release-branch-cut`, `release-wheel` publish, `release-docker`, `bot-cherry-pick`) run in the `release` deployment environment. Once admins restrict it to `main`, `release/*` and tag `v*` and add required reviewers, each of these runs waits for a maintainer's approval in the Actions UI. A tagged release asks three times: for the tag, the Docker build and the wheel publish.

## 6. Verify the published wheel

`release-wheel.yml` runs on the tag itself, so the workflow, the code it builds and the lock it reads are all the tag's; a release line whose branch was cut before the workflow existed (v0.2.x) publishes no wheel, and the tag workflow only warns there. It builds the pure-Python wheel and sdist with the tag's exact version stamped into `setup.py` (so an rc or post release is its own version) and a dependency on the published `sglang` wheel of the `sglang_commit` in `release-lock.json`, runs the wheel smoke on them (`wheel-smoke.yml`), checks that the wheel resolves together with that `sglang` wheel, and uploads both to the `v${EXACT_VERSION}` GitHub release. When the tag has no release yet, it creates a draft with empty notes (a prerelease for an rc) and never publishes it: write the notes there and publish it as usual. The wheel is public only once the release is, and the pip index on radixark/miles-wheels lists it within the hour after that. Check that the release carries `miles-${EXACT_VERSION}-py3-none-any.whl` and, once it is published, that the index lists it:

```bash
gh release view "v${EXACT_VERSION}" --json assets --jq '.assets[].name'
curl -s https://radixark.github.io/miles-wheels/simple/miles/ | grep "miles-${EXACT_VERSION}"
```

If `build-wheels.yml` has not published that `sglang` wheel for every Python and arch (the hourly build only takes the head of `sglang-miles`), the run fails before building. Build the locked commit, then re-run:

```bash
gh workflow run build-wheels.yml -f wheels=sglang -f sglang_ref="$(jq -r .sglang_commit release-lock.json)"
```

A published file is never replaced, since installs pin its hash, so a retry only adds what is missing. Only the tag workflow dispatches it; after a manually pushed tag, or to retry, dispatch it on the tag, which is its only input:

```bash
gh workflow run release-wheel.yml --ref "v${EXACT_VERSION}"
```
