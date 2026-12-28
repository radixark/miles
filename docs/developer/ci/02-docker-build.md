---
title: Docker build
description: The Dockerfiles, the build script, rolling and release build workflows, and how to build and push manually.
---
GPU CI runs inside `radixark/miles`. This doc maps which Dockerfiles exist, the script that builds them, the PR-side build check, the rolling and versioned release workflows, and manual build and push behavior.

## Dockerfiles


| Path                     | Builds                   | Wired into                             |
| ------------------------ | ------------------------ | -------------------------------------- |
| `docker/Dockerfile`      | `radixark/miles` (CUDA)  | `docker-build.yml`, `release-docker.yml` |
| `docker/Dockerfile.rubin` | Vera Rubin (aarch64/SM107) | `docker-build.yml` (`rubin` manual variant) |
| `docker/Dockerfile.tpu` | TPU v7x through torch_tpu (x86_64) | `docker-build.yml` (`tpu` variant, rolling `dev-tpu`) |
| `docker/Dockerfile.ppu` | PPU platform (Zhenwu M890, x86_64) | `docker-build.yml` (`ppu` manual variant) |
| `docker/Dockerfile.xpu` | Intel XPU (Arc Pro B60) through torch-xpu (x86_64) | `docker-build.yml` (`xpu` manual variant) |
| `docker/Dockerfile.rocm` | AMD ROCm (MI35x, MI30x) | `docker-build.yml` (`rocm*-mi35x`, `rocm10-mi30x` variants) |
| `docker/Dockerfile.cu12` | Deprecated CUDA 12.9 (x86_64), unmaintained | Manual builds only |


CUDA 12 image builds are retired, following [SGLang v0.5.20](https://github.com/sgl-project/sglang/releases/tag/v0.5.20). Existing CUDA 12 image tags remain available, but are no longer rebuilt, retagged, or pruned by this workflow. The old recipe is preserved in `docker/Dockerfile.cu12` with the former `cu12-x86` defaults (`v0.5.19-cu129`, `sglang-miles-v0.5.19-final`, and `cu129-x86_64`); it is deprecated and no longer maintained.

### `docker/Dockerfile` — inputs & output

The Dockerfile is the build recipe: it provides the cu13 defaults and emits one image. `build.py` owns the variant → build-arg overrides (see Build script), including the ROCm base and wheels releases.

The CUDA 13 defaults use `lmsysorg/sglang:v0.5.22` and the stable branch `sglang-miles`. `SGLANG_COMMIT` remains empty unless the caller pins a revision. From that checkout it installs `python/` and `radix_transfer_plugins/`, the output store package SGLang imports, both editable, and the build fails unless that package imports; its Mooncake backend is left out because `mooncake.store` needs the GPU driver. ROCm variants keep their separate base and wheels pins in `docker/build.py`.

**Inputs (build-args)**


| Arg                                                                                                    | Meaning                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SGLANG_IMAGE_TAG`                                                                                     | base `lmsysorg/sglang` image tag                                                                                                                                                                                                                                                                                                                    |
| `WHEELS_REPO`                                                                                          | prebuilt-wheels GitHub repo (`radixark/miles-wheels`)                                                                                                                                                                                                                                                                                           |
| `WHEELS_TAG_X86` / `WHEELS_TAG_ARM64`                                                                  | the two **complete** wheels release tags selected by `TARGETARCH` and installed **verbatim**. cu13 uses the rolling `cu130-torch214-x86_64` / `cu130-torch214-aarch64` releases                                                                                                                                                                                              |
| `SGLANG_BRANCH` / `SGLANG_COMMIT`, `MEGATRON_REPO` / `MEGATRON_BRANCH` / `MEGATRON_COMMIT`, `MILES_COMMIT`, `SGL_ROUTER_*` | source pins for the layered repos; empty commit args follow their branch, while release builds provide exact SHAs |
| `TARGETARCH`                                                                                           | set by buildx; also the one argument `docker/install-kube-tools.sh` takes                                                                                                                                                                                                                                                                           |


**Output** — one `radixark/miles` image for the platform buildx targets: the SGLang base, then the Python dependencies declared in `requirements.txt`, Megatron-LM at its branch default or caller-pinned commit, Miles, and the prebuilt wheels (`sgl-router` among them). It also carries `kubectl`, `helm` and `tmux`, which the k8s-native launch path drives the cluster with. A multi-arch build is one `buildx` run executed once per platform — `TARGETARCH` differs each time, so each arch installs its own wheels — and buildx pushes the two as a single manifest.

`docker/Dockerfile.rocm` is the ROCm counterpart (build-args `GPU_ARCH`, a ROCm `SGLANG_IMAGE_TAG`, and a `WHEELS_TAG_ROCM` release from `XinyuJiangCMU/miles-wheels-rocm`). Rolling ROCm variants and the PR variant use the `lmsysorg/sglang` ROCm releases pinned in `docker/build.py`, so `docker/Dockerfile.rocm` fetches the matching stable branch `sglang-miles`. `rocm724-mi35x` uses the Python 3.12 base and ROCm 7.2.4 wheels from the `rocm724-gfx950-v0.5.20` release. It sets `APPLY_ROCR_VMMFIX=1` to install the point-release-matched ROCr VMM-pause fix; ROCm 10 has the fix upstream. The MI300X / MI325X (`gfx942`) variant `rocm10-mi30x` uses the `rocm10-gfx942-v0.5.20` release. That release holds Transformer Engine, flash-attn and apex built for `gfx942` from the same sources as the `gfx950` shelf, so the variant installs every wheel prebuilt, like `rocm10-mi35x`. It also sets `AITER_PREBUILD_JIT=1`. `docker/amd/prebuild_aiter_jit.py` then builds the bf16 aiter attention kernels that sglang otherwise JIT-compiles on first use: the `mha_batch_prefill` extend modules, and `pa_ragged` decode for GQA ratios 1–16, head sizes 64 and 128, and contexts up to 64K. It builds them for `GPU_ARCH`, because the build host has no GPU.

### `docker/install-kube-tools.sh`

`kubectl` and `helm` are not optional extras of a training image: the workbench installs releases with them and the launcher drives the run with them, so **every** image `docker/build.py` can build must carry them. The pinned versions and their checksum verification therefore live in one script that each training Dockerfile copies and runs, rather than in a `RUN` block per Dockerfile that only one of them ever got. Bumping either client is an edit to `docker/install-kube-tools.sh` alone.

## Build script

`docker/build.py` builds and pushes the images. Select a build with `--variant` and a tag mode with `--image-tag {dev,latest,custom}`. The `VARIANTS` table is the source of truth for each variant's target platforms, Dockerfile, and default build-args, and for the image of the variants that pin one: `tpu` and `rocm10-mi35x-pr` pin `radixark/miles` and the rolling ROCm variants `rocm/sgl-dev`. Every other variant (`cu13*`, `rubin`) pushes to `--image-repo` (default `radixark/miles`); CI passes `--image-repo "$GITHUB_REPOSITORY"`, so a copy of this repository builds, promotes, prunes and cleans up its own `<owner>/<repo>` images and never touches `radixark/miles`. Repeatable `--build-arg KEY=VALUE` options are appended after those defaults, so an explicit caller override wins.


| `--variant`    | Tag (`--image-tag dev`)            | Platforms                     | Notes                                          |
| -------------- | ---------------------------------- | ----------------------------- | ---------------------------------------------- |
| `cu13`         | `radixark/miles:dev`               | `linux/amd64` + `linux/arm64` | **multi-arch**, one manifest — the daily image |
| `cu13-x86`     | `radixark/miles:dev`               | `linux/amd64`                 | x86-only build of the same image               |
| `cu13-aarch64` | `radixark/miles:dev`               | `linux/arm64`                 | arm64-only build of the same image             |
| `rubin` | `radixark/miles:dev-rubin` | `linux/arm64` | Vera Rubin — `docker/Dockerfile.rubin` |
| `tpu` | `radixark/miles:dev-tpu` | `linux/amd64` | TPU v7x (torch_tpu) — `docker/Dockerfile.tpu` |
| `ppu` | `radixark/miles:dev-ppu` | `linux/amd64` | PPU platform (Zhenwu M890) — `docker/Dockerfile.ppu` |
| `xpu` | `radixark/miles:dev-xpu` | `linux/amd64` | Intel XPU (torch-xpu) — `docker/Dockerfile.xpu` |
| `rocm724-mi35x` | `rocm/sgl-dev:miles-rocm724-mi35x` | native                       | AMD MI35x (`gfx950`, ROCm 7.2.4) — `docker/Dockerfile.rocm` |
| `rocm10-mi35x`  | `rocm/sgl-dev:miles-rocm10-mi35x`  | native                       | AMD MI35x (`gfx950`, ROCm 10, ROCm SDK as pip wheels) — `docker/Dockerfile.rocm` |
| `rocm10-mi35x-pr` | PR CI custom tag: `radixark/miles:pr-<number>-rocm10-mi35x` | `linux/amd64` | Same ROCm recipe; PR CI passes the full tag from `image_inputs.pr_image` as `--custom-tag` |
| `rocm10-mi30x`  | `rocm/sgl-dev:miles-rocm10-mi30x`  | native                       | AMD MI300X / MI325X (`gfx942`, ROCm 10) — `docker/Dockerfile.rocm` |


The cu13 variants share one multi-arch CUDA base image and differ only in platforms. `cu13` runs a single `buildx --platform linux/amd64,linux/arm64` — buildx builds both arches and pushes them as one manifest in a single shot, with the Dockerfile picking each layer's wheels by `TARGETARCH` (see Dockerfile inputs), so `docker pull` auto-selects by host arch.

The **Tag** column is for `--image-tag dev`, which also pushes a timestamped `dev-<YYYYMMDDHHMM>` sibling; `latest` swaps the prefix to `latest`, `custom` uses `--custom-tag`. `cu13` / `cu13-x86` / `cu13-aarch64` intentionally share `radixark/miles:dev` — the daily build runs `cu13` (multi-arch), while a single-arch variant overwrites `dev` with one arch when run alone.

A multi-arch build (`cu13`) needs Buildx's `docker-container` driver. Use `--push` to publish directly, or `--output type=oci,dest=/tmp/image,tar=false` to export a local OCI layout for later publication; it cannot load into the local image store. Use `cu13-x86` / `cu13-aarch64` (single-platform; the arm64 one cross-builds via QEMU on an x86 host) for local single-arch iteration. Other flags: `--push`, `--dry-run`, `--dockerfile`, `--custom-tag`, and repeatable `--build-arg KEY=VALUE`. `--context <repository>` selects a separate build context while keeping the driver and hash reader in their original checkout. With `BUILD_GITHUB_TOKEN` set, `build.py` hands it to the build as the BuildKit secret `github_token`, which the Dockerfiles' GitHub API release lookups authenticate with; anonymous lookups from a shared builder IP hit GitHub's rate limit (HTTP 403). The trusted CI builds pass the job token; fork builds never get it.

The `rubin` variant uses the existing `docker-build` runner and targets `linux/arm64`, like `cu13-aarch64`. It is not included in scheduled builds, automatic tag promotion/pruning, regular CUDA PR images or versioned releases.

The `tpu` variant builds from sglang-torchtpu's release image (`SGLANG_TPU_IMAGE_TAG`): it swaps in sglang-torchtpu at `SGLANG_TPU_COMMIT` (with the dependencies its `python/pyproject_tpu.toml` lists, except the TPU stack, so libtpu stays the release's), replaces torch_tpu with the wheel from the `TORCH_TPU_WHEELS_TAG` release of `WHEELS_REPO` (the torch_tpu commit, `docker/tpu_patch/` patches and upstream commits that the comment above `TORCH_TPU_WHEELS_TAG` in `docker/Dockerfile.tpu` lists), moves the one Python environment to `TORCH_VERSION` (the CUDA image's torch; the torchtitan backend needs >= 2.14), replaces tpu-sync-torch with the torch 2.14 build from the `TPU_SYNC_WHEELS_TAG` release of `WHEELS_REPO`, and adds torchtitan at `TORCHTITAN_COMMIT` with `docker/tpu_patch/torchtitan_torch_tpu.patch` and miles. `docker/tpu_patch/` belongs only to the TPU input group in `docker/image_inputs.py`. The automatic `docker-build.yml` runs build it next to `cu13` as `radixark/miles:dev-tpu` (see Rolling Docker build); it has no versioned release. A PR that changes its inputs gets `radixark/miles:pr-<number>-tpu` from `pr-test-tpu.yml` ([`.github/tpu-ci/README.md`](https://github.com/radixark/miles/blob/main/.github/tpu-ci/README.md)), deleted with `pr-<number>` when the PR closes. `scripts/tpu/README.md` runs it.

The `ppu` variant pins its base image by digest and uses `--image-repo` for the output image. By default, it follows the SGLang and Megatron-LM branches configured in `docker/Dockerfile.ppu`. Pass `--build-arg SGLANG_COMMIT=<sha>` and `--build-arg MEGATRON_COMMIT=<sha>` to reproduce a specific build.

The `xpu` variant builds from SGLang's XPU release image (`SGLANG_IMAGE_TAG`), which contains the Intel GPU runtime, oneAPI and torch-xpu. It swaps in sglang-miles at `SGLANG_COMMIT`, installed without dependencies so it runs on the image's torch and XPU packages, and adds miles without the CUDA-only and Megatron-only requirements, plus miles' router build from the CUDA image's wheels release. It targets the FSDP backend only. Like `rubin`, it is manual only.

## Image selection

For [`registered`](/developer/ci/07-execution#test-unit-strategies) GPU platforms, the image resolver (`resolve-ci-image-<arch>` for CUDA, `resolve-ci-image` for ROCm) selects a test image only when GPU tests are selected, using the same priority:

| Priority | Source |
|---|---|
| 1 | `image_tag` from the calling workflow |
| 2 | `ci_image_tag` from a manual run |
| 3 | The PR image matching the current build inputs |
| 4 | The platform's image-tag directive in the PR description |
| 5 | The platform's default image |

Specify a tag without a repository prefix. The image families (code-owned in `docker/image_inputs.py`, `pr-test.yml`, `tests/ci/rocm.py`, and `pr-test-tpu.yml`) are:

| Image family | PR tag | PR-body directive | Default tag | Repository |
|---|---|---|---|---|
| CUDA | `pr-<num>` (`pr-<num>-arm64` for arm64) | `ci-image-tag:` | `dev` | The running repository (`$GITHUB_REPOSITORY`; `radixark/miles` here) |
| ROCm | `pr-<num>-rocm10-mi35x` | `ci-rocm-image-tag:` | `miles-rocm10-mi35x` | `radixark/miles` for PR tags; `rocm/sgl-dev` otherwise |
| TPU | `pr-<num>-tpu` | — | `dev-tpu` | `radixark/miles` |

TPU does not use this priority; see [TPU](/developer/ci/platforms/tpu#environment).

**Image builds.** Each registered GPU platform checks for image changes only when the run selects its GPU tests or the PR carries `rebuild-ci-image`. If a PR changes an image's inputs relative to the base, CI reuses a matching PR image or builds a new one. Any required build must succeed before image selection and GPU execution. The sections below specify the build check and the [input mapping](#repository-input-mapping).

## PR build check (in `pr-test.yml`)

A PR that changes the image inputs and selects CUDA tests builds its image before those tests run; a CPU-only PR builds none unless it carries `rebuild-ci-image`. The PR image is one tag per architecture (`PR_IMAGE_ARCHES` in `docker/image_inputs.py`): `pr-<num>` for amd64 and `pr-<num>-arm64`, each built by its own job, plus [ROCm's](#rocm-pr-images) `pr-<num>-rocm10-mi35x`. A CUDA stage requires the image of its declared architecture; see its [gates](/developer/ci/platforms/cuda#gates).

`pr-test.yml` calls `_build-pr-ci-image.yml` once per architecture (`docker-build-amd64`, `docker-build-arm64`) after `stage-a-cpu` satisfies its success/bypass gate, when the final stage selection contains CUDA tests (`needs_cuda_image`). Each call is a hosted-runner no-op when the inputs match the base. `resolve-ci-image-<arch>` requires `docker-build-<arch>`. Both CPU stages run without waiting for images. An eligible PR keeps each architecture's tag for its whole life, and rebuilds it only when the content that feeds it changes:

| Job | What it does |
| --- | --- |
| `docker-decide` | hashes the build inputs (`docker/image_inputs.py`) and compares. Inputs equal to the base branch → no PR image, suites run on `dev`. Otherwise it reads the `miles.image-inputs` label off its architecture's published tag: same hash → reuse it, different or absent → rebuild. Forks inspect the public tag without repository secrets |
| `docker-build` | builds its architecture's variant (`cu13-x86` or `cu13-aarch64`) and pushes `pr-<num>` or `pr-<num>-arm64`, stamped with the inputs hash. Same-repository rebuilds use a `docker-build` node. Fork rebuilds wait on a hosted runner for `Build Fork CI Image` to return success; otherwise this job is a hosted-runner no-op |
| `resolve-ci-image-amd64` | resolves the CI image to `pr-<num>` whenever that tag is current — whether this run built it or an earlier one did — so **every GPU suite runs inside the PR's image**; a failed build stops the matrix instead of testing a stale image. A PR image outranks a `ci-image-tag:` PR-body directive, which applies only when the PR has no image (PRs whose image inputs match the base) |
| `delete-pr-tag` (`docker-pr-tag-cleanup.yml`) | removes the PR's image tags when the PR closes; they stay available for re-runs while the PR is open |

So a rerun, or a push that touches only source files, reuses the image the PR already has instead of rebuilding an identical one. Non-docker PRs are untouched: no PR image, matrix on `dev`, as before.

### Repository input mapping

`docker/image_inputs.py` owns the mapping: each variant hashes `COMMON_INPUT_GLOBS` plus its entry in `INPUT_GLOBS_BY_HARDWARE`, selected by `HARDWARE_BY_VARIANT`. PR comparison, trusted publication validation, rolling push selection, and the label stamped by `docker/build.py` use this same implementation. Change the script when changing the mapping; workflow YAML must not maintain a second input list.

| Group | Repository paths | Variants |
|---|---|---|
| Common | `.dockerignore`, `docker/build.py`, `docker/image_inputs.py`, `docker/install-kube-tools.sh`, `docker/install_checkpoint_upload.py`, `requirements.txt`, `setup.py` | All |
| CUDA | `docker/Dockerfile`, `docker/Dockerfile.rubin`, their `.dockerignore` files, `docker/verify_transformer_engine.py`, `docker/patch/*` | `cu13`, `cu13-x86`, `cu13-aarch64`, `rubin` |
| ROCm | `docker/Dockerfile.rocm`, its `.dockerignore` file, `docker/amd_patch/*`, `docker/amd/*` | `rocm724-mi35x`, `rocm10-mi35x`, `rocm10-mi30x`, `rocm10-mi35x-pr` |
| TPU | `docker/Dockerfile.tpu`, its `.dockerignore` file, `docker/tpu_patch/*` | `tpu` |
| PPU | `docker/Dockerfile.ppu`, `docker/ppu_patch/*`, `docker/patch/fla_kda_hoist_next_power_of_2.patch`, `miles/kernels/quant/int4_fake/*`, `examples/experimental/verifiers/requirements.txt` | `ppu` |
| XPU | `docker/Dockerfile.xpu`, its `.dockerignore` file | `xpu` |

Paths and contents both enter the hash, so additions, deletions, renames, and content edits count. The `fnmatch` patterns above match nested paths too. Hardware-specific changes affect only their group; common files affect all groups. `docker/build.py` is hashed as a whole file, including every variant's pins. CUDA and Rubin share the CUDA group. Ordinary training code, test files, and docs are excluded; upstream repository and wheel changes remain separate polling inputs for rolling builds.

To inspect a variant's hash, run `python docker/image_inputs.py --variant rocm10-mi35x-pr --rev HEAD`; compare with `--rev HEAD^1` for a PR merge's actual base. `--variant` defaults to `cu13`. A hardware's hash changing does not enable its test jobs or add it to a workflow's supported build variants.

To rebuild an eligible PR image when its inputs did not change — a moved base image, a floating dependency, a corrupt push — add the **`rebuild-ci-image`** label. It rebuilds every architecture, and it is also how a PR that selects no CUDA tests build-tests its image. The label does not select tests or make a PR whose build inputs match the base eligible. Every run rebuilds while the PR carries the label; remove it so later runs reuse the images.

### ROCm PR images

`pr-test-rocm.yml` calls `_build-pr-ci-image.yml` as `docker-build-rocm10-mi35x`, for the `rocm10-mi35x` entry of `PR_IMAGE_ARCHES` (variant `rocm10-mi35x-pr`), when the run selects ROCm tests (`needs_rocm_image`) or the PR carries `rebuild-ci-image`. Hashing, reuse, and `rebuild-ci-image` follow the CUDA rules above, except:

- **Tag.** `radixark/miles:pr-<number>-rocm10-mi35x`. The recipe derives from `rocm10-mi35x`; the rolling `rocm/sgl-dev` images are unchanged.
- **Builder.** As for CUDA, a same-repository rebuild runs on a `docker-build` node and a fork rebuild goes through [fork publication](#fork-pr-publication), with its own request from `pr-test-rocm.yml`. The image is `linux/amd64` only. There is no CPU A gate, and CUDA and ROCm builds of one PR publish in separate concurrency groups.
- **Capacity.** A cold build used about 68.4 GiB of BuildKit storage for a 48.8 GiB image (18.1 GiB compressed); size `docker-build` storage from that reference, not as a bound.
- **Selection.** `needs_rocm_image` is true when the run selects a ROCm stage or changed-file job; both use the resolved image, which follows the [shared priority](#image-selection). A failed build or publication blocks them.
- **Shared label.** `rebuild-ci-image` also rebuilds the ROCm image on every run while the PR carries it.
- **File reruns.** `/rerun-test --hw rocm` looks up the public tag anonymously through Docker Hub's HEAD tag API. Only HTTP 404 falls back to the default image; any other error fails the lookup.
- **Cleanup.** Closing a same-repository PR deletes its CUDA, TPU, and ROCm tags. For a fork, `docker-pr-tag-cleanup.yml` deletes only the ROCm tag, from a closed-only `pull_request_target` run that checks out no PR code.

### Fork PR publication

Fork `pull_request` runs do not receive Docker Hub secrets. Their image job uses the same CPU A success/bypass gate, hash decision, and output contract as same-repository PRs. When a rebuild is needed, the amd64 job submits one attempt-bound request for both CUDA architectures and `docker-build-rocm10-mi35x` submits its own; each job waits for its own architecture's trusted publication. An arm64 tag that is stale while the amd64 tag is current gets no request; `rebuild-ci-image` rebuilds both. Success continues to any selected tests in the same CI attempt; a publication failure fails the image job. CPU tests are not rerun.

Fork publication runs only in `radixark/miles`: elsewhere `build-fork-ci-image.yml` never starts, and the image job of a fork PR that needs a rebuild fails at once instead of waiting. `build-fork-ci-image.yml` starts on `PR Test` or `PR Test (ROCm)`'s `workflow_run.in_progress` event and waits for the request artifact, which is readable before the source run finishes; it then builds each architecture in its own `build (<arch>)` job. GitHub can fire that event several times for one attempt; only the earliest triggered run publishes, and later ones exit without a request. Only a request allocates a builder. The caller waits for that earliest publisher run's `build (<arch>)` job to succeed, so an existing tag cannot satisfy a forced rebuild prematurely. The hosted handoff has a 360-minute limit covering queue and build time; the builder retains its 180-minute limit.

The trusted workflow binds the request to its source run and attempt, the open fork PR and current head, the latest matching source-workflow run that was not cancelled, and the original merge SHA recorded by GitHub for `_build-pr-ci-image.yml`. It resolves fast-fail policy from the request's original PR-event labels, matching the caller even after labels are removed. These labels are policy input from the source workflow, not proof of publishing authority; credential isolation is described below. It checks `PR Test`'s CPU gate, including successful jobs retained by partial reruns (`PR Test (ROCm)` has none), and recomputes that the request's build inputs differ from the base. A later main advance does not change the frozen merge.

Host orchestration comes from the default branch. Only the fork Dockerfile and build context enter an isolated BuildKit instance, with no secret forwarding or insecure entitlements. Each architecture is exported as a local OCI layout. BuildKit is removed before Docker Hub login; the publisher copies the layout to that architecture's fixed tag with a digest-pinned skopeo container, without running the image, and verifies its inputs hash. Fork edits to the host build driver, hash reader, or workflow take effect after merge.

For ROCm version bumps, the trusted helper parses the PR's `docker/build.py` without executing it. Literal `build_args` edits are allowed in any variant, so one PR can bump every ROCm variant; any other change from the frozen merge's first parent is refused, ignoring formatting and comments. `VARIANTS["rocm10-mi35x"]["build_args"]`, which must map strings to strings, becomes the PR image's final `--build-arg` overrides. Computed or malformed values fail, as does removing an argument that the merge's first parent sets and the trusted driver still passes by default.

A new request cancels an older build for the same PR. During building, the trusted helper checks every 30 seconds that the source attempt remains active and stops its build process group if it ends or is superseded. The publisher rechecks the live PR and source before publication. Builder and local-output cleanup also run on failure or cancellation.

This path requires `build-fork-ci-image.yml` and its trusted helpers on the default branch. It cannot complete while introduced only on a PR branch. Existing `Approve Trusted CI` handles GitHub's contributor approval hold independently.

## Rolling Docker build (`docker-build.yml`)

This workflow owns the rolling `dev` / `latest` (CUDA) and `dev-tpu` / `latest-tpu` (TPU) image families. It has four jobs:

- **`check-upstream`** (schedule / `simulate_schedule` only) — polls the inputs the image bakes: the HEAD SHA of sglang `sglang-miles` (`sgl-project/sglang`) and Megatron-LM `miles-main` (`radixark/Megatron-LM`) — the source branches it builds — plus a fingerprint of the selected `radixark/miles-wheels` rolling release, so a rebuilt sgl-router or other wheel also triggers a build (re-uploads to the same tag are caught by fingerprint, not commit SHA). It compares against the values cached from the last build and sets `should_build=true` if any moved. `miles` itself is intentionally not polled — that would rebuild far too often. The cron polls every 10 minutes (off the top of the hour), so an upstream move starts a build within about 30 minutes, and this check is what stops those polls from rebuilding an unchanged image, with one staleness bound: because the image also bakes a `miles` checkout, `should_build` is forced to `true` once the last triggered build is **12h** old, so `dev` never drifts more than half a day behind the `miles` repo even when sglang / Megatron / wheels are quiet. A lookup that still fails after three attempts, or returns a malformed value, fails that poll (the run goes red) without building or saving state, and the next poll retries, so a lookup that keeps failing shows up as red runs rather than silently stopping rebuilds. (The cache file's last line records the epoch of the last triggered build; it is only re-saved when a build fires.)
- **`push-variants`** (push only) — compares `docker/image_inputs.py` hashes at the push's `before` commit and `HEAD` for the supported automatic variants, `cu13` and `tpu`. Only changed variants build; an empty selection skips the build job. A TPU-only change therefore never rebuilds the multi-arch cu13 image.
- **`build-and-push`** (self-hosted `docker-build` runner) — one matrix job per variant (`cu13` and `tpu` on a schedule, the `push-variants` pick on a push, the picked one on a manual dispatch) calls `docker/build.py` to build + push, then conditionally points that variant's `latest` at its new `dev` and prunes its old timestamped tags. It runs in the `publish` deployment environment on schedules and pushes, and in the `release` environment on a manual dispatch. Once admins [restrict release refs and require reviewers](/developer/ci/04-release#5-verify-the-published-images), a manual build needs approval and cannot run from a feature branch. The TPU image pins its sglang-torchtpu, torch_tpu and torchtitan sources, so its only moving inputs are the baked miles checkout (bounded by the 12h rebuild) and the x86 wheels release (fingerprinted by `check-upstream`); it shares the cu13 gate.
- **`notify-build-failure`** — when an automatic build (schedule or push) fails, posts one card to the Miles CI Lark group with the failed job and step (`lark_notify.py docker-build-failure`). A failed manual dispatch is not reported.

`build-and-push` runs when `check-upstream` was skipped, or ran and reported `should_build=true`, and on a push only after `push-variants` succeeded. Automatic builds (schedule, push) share one concurrency group per variant, so each variant builds one at a time and at most one waits; a newer waiting build replaces an older one, and it still builds the newest heads because the Dockerfile clones them when the build starts. Manual dispatches stay outside that group.

### Triggers: automatic vs manual

- **Automatic** (no human) — the **schedule** (10-minute poll, gated by `check-upstream`) and every **push to `main`**. A push starts hosted planning; only changed hashes from the shared input mapping launch builds. There is no separate workflow path filter to maintain when adding an input. The schedule builds `cu13` → `<repository>:dev` (multi-arch) and, in `radixark/miles` only, `tpu` → `radixark/miles:dev-tpu` (amd64); a push builds only the variants whose inputs it touched (see `push-variants` above), again with `tpu` only in `radixark/miles`.
- **Manual** — `workflow_dispatch` (pick one variant — see Trigger a build yourself below) or running `docker/build.py` locally. The rolling `rubin` and ROCm images (`rocm*-mi35x`, `rocm10-mi30x`) have **no automatic rolling build in this repo** (ROCm nightlies live in sgl-project/sglang); ROCm PR builds are described above (`cu13-x86` / `cu13-aarch64` just rebuild the same `dev` image single-arch).

For release-image preflight, see [Release a Version](/developer/ci/04-release).


| Trigger                                     | `check-upstream`                   | builds                | `latest` move     | prune      |
| ------------------------------------------- | ---------------------------------- | --------------------- | ----------------- | ---------- |
| schedule (10-minute poll)                   | runs; build if upstream moved or last build ≥ 12h ago | `cu13`, `tpu` | yes        | yes |
| push to `main`                              | skipped                            | variants whose [input hash](#repository-input-mapping) changed (`push-variants`) | no                | no         |
| `workflow_dispatch`                         | skipped                            | the one input variant | no                | no         |
| `workflow_dispatch` + `simulate_schedule`   | runs                               | the one input variant | no                | no         |


### Tags & where it pushes

All images push to **Docker Hub**. CUDA and Rubin use `--image-repo` (`$GITHUB_REPOSITORY` in CI, `radixark/miles` here); TPU and the ROCm PR variant pin `radixark/miles` and are built only there; rolling ROCm variants use `rocm/sgl-dev`. The tag a build writes depends only on `--image-tag` and the variant's postfix:

| variant(s) | `--image-tag dev` writes | `latest` mode writes |
| --- | --- | --- |
| `cu13` / `cu13-x86` / `cu13-aarch64` | `radixark/miles:dev` + `radixark/miles:dev-<YYYYMMDDHHMM>` | `radixark/miles:latest` |
| `rubin` | `radixark/miles:dev-rubin` (+ timestamped sibling) | `radixark/miles:latest-rubin` |
| `tpu` | `radixark/miles:dev-tpu` + `radixark/miles:dev-tpu-<YYYYMMDDHHMM>` | `radixark/miles:latest-tpu` |
| `ppu` | `radixark/miles:dev-ppu` + `radixark/miles:dev-ppu-<YYYYMMDDHHMM>` | `radixark/miles:latest-ppu` |
| `xpu` | `radixark/miles:dev-xpu` + `radixark/miles:dev-xpu-<YYYYMMDDHHMM>` | `radixark/miles:latest-xpu` |
| `rocm724-mi35x` / `rocm10-mi35x` | `rocm/sgl-dev:miles-rocm*-mi35x` (+ timestamped sibling) | `rocm/sgl-dev:latest-rocm*-mi35x` |
| `rocm10-mi30x` | `rocm/sgl-dev:miles-rocm10-mi30x` (+ timestamped sibling) | `rocm/sgl-dev:latest-rocm10-mi30x` |

What **moves a shared tag**: `--image-tag dev` overwrites `:dev` and adds a timestamped sibling; on a **scheduled** run `latest`→`dev` and `latest-tpu`→`dev-tpu` advance; pruning likewise runs **only on schedule**, keeping the newest 20 `dev-<ts>` and, separately, `dev-tpu-<ts>` tags and never deleting a tag younger than 14 days. Any `workflow_dispatch` — **including** `simulate_schedule` — writes its own tag(s) but never moves `latest` or prunes; only the real cron mutates published tags. See the trigger table above.

### Trigger a build yourself

Manual builds run through `workflow_dispatch` — by default the image is built straight from the inputs you pass; with `simulate_schedule`, `check-upstream` runs first for signal but does not gate the manual build (see the `workflow_dispatch` rows in the table above for how this differs from schedule). Start one two ways:

- **Web UI** — Actions → "Docker Build & Push" → **Run workflow**, then fill the inputs below.
- **CLI** — `gh` dispatches on the repo's default branch; pass `--ref <branch>` to build another branch's workflow.

```bash
gh workflow run docker-build.yml -f variant=cu13 -f image_tag=dev
# custom tag instead of dev/latest:
gh workflow run docker-build.yml -f variant=cu13-x86 -f image_tag=custom -f custom_tag=my-tag
```

| input | required | values / default |
| ----- | -------- | ---------------- |
| `variant` | yes | `cu13` / `cu13-x86` / `cu13-aarch64` / `rubin` / `tpu` / `ppu` / `xpu` / `rocm724-mi35x` / `rocm10-mi35x` / `rocm10-mi30x` |
| `image_tag` | yes | `dev` / `latest` / `custom` |
| `custom_tag` | no | tag name; required when `image_tag=custom` |
| `dockerfile` | no | path to Dockerfile (default `docker/Dockerfile`) |
| `simulate_schedule` | no | `true` runs the `check-upstream` poll first (default `false`) |

### Steps (`build-and-push`)

1. checkout → Buildx → install Python + typer → Docker Hub login.
2. **Build + push** via `build.py` — a schedule builds `cu13` and `tpu` as two matrix jobs, a push only the variants it touched, and a manual dispatch builds only the one variant you picked.
3. **schedule only** — point `latest`→`dev` (`latest-tpu`→`dev-tpu` for `tpu`).
4. **schedule only** — prune that variant's `dev-<timestamp>` or `dev-tpu-<timestamp>` series to the newest 20, keeping every tag younger than 14 days.

### Push auth & permissions

Pushes use a Docker Hub credential, not your identity:

- **Remote (CI)** — dispatching requires repository **Write** access. The build waits for the `release` environment's configured checks and an available self-hosted runner. It authenticates with `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`.
- **Local** — `build.py --push` uses your own `docker login`; you need push rights to the target namespace (`radixark/miles`, or `rocm/sgl-dev` for ROCm).

## Wheels build (`build-wheels.yml`)

The independent [Wheels rebuild workflow](/developer/ci/06-build-wheels) publishes the prebuilt assets this image consumes. Its scheduling, manual inputs, build stages, and publishing credentials are documented separately.

## Versioned release build (`release-docker.yml`)

`release-docker.yml` checks out the supplied release ref, requires its committed `release-lock.json`, and passes the locked SGLang and Megatron-LM commits plus the checked-out Miles SHA as final `--build-arg` overrides. Rolling `docker-build.yml` keeps the branch defaults. Published tags and the guarded dispatch and retry procedure are documented in [Release a Version](/developer/ci/04-release).

## Image retention (open)

`docker-build.yml` prunes `dev-<timestamp>` and `dev-tpu-<timestamp>`, keeping the newest 20 of each plus every tag younger than 14 days; `dev` / `latest` and `dev-tpu` / `latest-tpu` move forward. Ordinary PR, nightly, and weekly CI therefore has no durable image record. A release branch cut instead retags the newest timestamped `dev` image, or mutable `dev` when none exists, as prune-exempt `release-vX.Y.Z-ci` and records that tag in `release-lock.json`. The guarded preflight is documented in [Release a Version](/developer/ci/04-release).
