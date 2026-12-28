# TPU CI

`pr-test-tpu.yml` runs the `scripts/tpu` launchers on TPU v7x. It runs on sglang-torchtpu's TPU CI
cluster (`sgl-project/sglang-torchtpu`, `.github/tpu-ci/README.md`): the GKE cluster `tpu-cluster` (project
`sglang-torchtpu`, `us-central1-c`), its `tpu-ci` namespace, its Kueue PR-gate queue and its `tpu-ci@` service
account. miles adds no node pool or queue of its own.

```
pr-test-tpu.yml: plan ─▶ image-build (PRs that change the TPU image) ─▶ smoke × launcher ─▶ finish
                                                                        render_jobset.py → JobSet (suspended)
                                                                        Kueue admits it onto a free 2x2x1 CI host
                                                                        the pod runs smoke.sh; run_jobset.sh streams its log
```

| When | Runs | Recipe |
|---|---|---|
| PR labelled `run-ci-tpu` (each push while labelled) | every launcher, as nightly | `two_step` (2 rollouts, 2 training steps), trainer and engine compile caches in GCS |
| Nightly, 12:00 UTC, `main` | every row of the `plan` step's `timeout` map | `smoke` (3 rollouts), cold caches |
| `gh workflow run pr-test-tpu.yml --ref <branch> -f launchers=qwen3_30b_a3b` | the listed launchers | `smoke`, cold caches |

## One run

1. **Image.** As for the CUDA suites (`pr-test.yml`), runs use the rolling `radixark/miles:dev-tpu` that
   `docker-build.yml` publishes, unless the PR changes the common or TPU inputs owned by `docker/image_inputs.py`
   ([input mapping](../../docs/developer/ci/02-docker-build.md#repository-input-mapping)). Such a PR builds its own
   `radixark/miles:pr-<number>-tpu` with `docker/build.py --variant tpu` on the `docker-build` runners, and
   `docker-pr-tag-cleanup.yml` deletes it when the PR closes. A change to miles' code alone never needs a new image.
2. **JobSet.** `render_jobset.py` prints one single-host JobSet labelled with the queue `tpu-prgate-1h`, the queue
   sglang-torchtpu's PR jobs use: miles and sglang PRs take turns on the same hosts. That pool (`ci-tpu7x-2x2x1`)
   autoscales between 2 and 8 hosts, and its quota covers the maximum, so a job admitted while the pool is short
   makes the cluster autoscaler add a host. That takes longer than Kueue's 5-minute `waitForPodsReady`, so such a
   job is evicted and admitted once more before it starts; the runner allows for it. Checkpoints, datasets and the
   HF cache live in a RAM-backed `/data` (160 GiB; the node's disk is 100 GB), caches in `/dev/shm` and `/tmp`,
   never the container overlay.
3. **Pod.** `smoke.sh` checks out the commit under test over the image's `/root/miles`, installs it without
   dependencies, runs the launcher's `prepare`, starts `sglang` in the background, then `train`. The pod's exit code
   is `train`'s, or 1 if a server dies first or the pruned metrics check fails. On a PR it mounts the bucket
   `gs://sglang-torchtpu-ci-compile-cache` at `/compile-cache` through gcsfuse, as sglang-torchtpu's CI does, and
   passes `--compile-cache-dir /compile-cache/miles/torch_tpu-<build>`, one directory per torch and torch_tpu build,
   so the trainer (torch_tpu's tier-3 cache) and every engine but GLM's, which traces with dynamo (sglang-torchtpu's
   lowered-graph store, under `engine/`), load the programs an earlier PR run compiled.
4. **Runner.** `run_jobset.sh` creates the JobSet, fails if Kueue made no Workload for it, waits for admission with
   whatever the 6-hour runner budget leaves after the run, re-mints the one-hour cluster token every 40 minutes,
   streams the pod log and reports the JobSet's `Completed` / `Failed` condition. The JobSet is deleted when the
   step exits, and by label when the run is cancelled.

Deadlines per launcher are in `pr-test-tpu.yml`'s `plan` step (download, both cold compiles and three steps).

## Pruned rows

`pruned:<model>` enables `--ci-test` to verify the engine's weight version after updates. Labeled PRs run one
representative per architecture family (`pruned:DeepSeek-V3.1`, `pruned:Qwen3.5-397B-A17B`). The 397B row
also tests reducing the routed expert count from 512 to 128. Nightly runs all five.
Each rollout takes one optimizer step. After training, `tests/ci/tpu_metrics.py` checks that gradient norm, PPO KL,
absolute train/rollout log-probability difference and train/rollout KL each have one finite value per expected step.
A zero gradient is valid when rewards are uniform within each group.

The pod returns just these four series in the test container's termination message. Before deleting the JobSet,
the runner reads that record and then calls the shared history gate with the runner's Neon credential. Each model
has its own TPU suite. Only the scheduled run on `main` writes history. PRs compare steps 0 and 1 with those same
steps from nightly runs. The gate enforces the shared numerical bands after ten trusted values per coordinate.
Without `NEON_DATABASE_URL` the runner reports a skip and the in-pod checks still apply.

## True on-policy rows

A `+true_on_policy` row runs its launcher with `--true-on-policy` (trainer on core 0, a TP1 engine on core 1 of one
chip) and `--ci-test`, which fails the run on the first rollout whose summed trainer log-probs differ from the engine's
(`miles/backends/training_utils/metrics/log_utils.py`). Every recipe runs at least two rollouts, so the second scores
weights the trainer updated and sent over ICI: a parameter the engine holds in another dtype shows up there, not at
step 0. Two rows cover the two forward paths of `miles/backends/torchtitan_utils/true_on_policy.py`:

| Row | Covers |
|---|---|
| `qwen3_4b+true_on_policy` | Qwen3: plain RMSNorm over the fp32 residual sum, full attention |
| `qwen3_5:Qwen3.5-2B+true_on_policy` | Qwen3.5 family: Gemma norms, gated delta net, gated attention with partial RoPE, the text-only VL launch |

Each uses the smallest model of its path that both jobs fit on one core, and 1024-token responses: bitwise equality
does not need long ones. MoE (`_moe`) has no row: no Qwen MoE fits one core whole, and a layer-truncated one needs a
torchtitan flavor of its own.

## FP8 row

`qwen3_4b+fp8` runs Qwen3-4B with `--rollout-fp8 --train-fp8`: the engine serves channelwise W8A8 FP8 and the trainer
runs the default `--titan-fp8-recipe` (`scripts/tpu/README.md` has the modes). It covers the FP8 GEMMs in the
trainer's forward and backward and the in-place re-quantization of each ICI weight update on the engine.

## EP row

The MoE launchers train with every expert on each rank (EP 1). `qwen3_30b_a3b+ep` runs Qwen3-30B-A3B with
`--expert-model-parallel-size 4`: each of the four trainer devices holds a quarter of the experts,
`miles/backends/torchtitan_utils/allgather_token_dispatcher.py` dispatches tokens to them, and ICI sync hands engine EP
rank r trainer rank r's experts. Any MoE launcher takes the `+ep` suffix.

## OPD row

`qwen3_4b+opd` runs Qwen3-4B with `--opd` and an `opd-teacher` server (Qwen3-8B) in the three-job shared slice:
trainer on devices 0-1, TP4 student engine on 2-5, and TP2 teacher on 6-7. It covers `SGLANG_TPU_ENABLE_PROMPT_LOGPROB`,
startup teacher readiness (`wait_teachers_ready`), `PaddedRows` with `--use-opd`, and `train/opd_reverse_kl`.

## One-time setup (cluster admins)

- **Workload Identity Federation.** The provider
  `projects/180183988733/locations/global/workloadIdentityPools/github/providers/github-oidc-v2` must accept tokens
  from `radixark/miles` (its attribute condition), and `tpu-ci@sglang-torchtpu.iam.gserviceaccount.com` needs
  `roles/iam.workloadIdentityUser` for `principalSet://iam.googleapis.com/projects/180183988733/locations/global/workloadIdentityPools/github/attribute.repository/radixark/miles`.
  `tpu-ci@` already holds the `tpu-ci` namespace, which sglang-torchtpu's CI uses.
- **GitHub.** Create the `run-ci-tpu` label in `radixark/miles` (`tests/ci/labels.py` lists it).
- **Hugging Face.** Pods read the optional `hf-token` secret in `tpu-ci`, as sglang-torchtpu's do.
- **Compile cache.** sglang-torchtpu's bucket `gs://sglang-torchtpu-ci-compile-cache` grants `roles/storage.objectUser`
  to every pod in the `tpu-ci` namespace and deletes objects after 7 days; PR runs write under its `miles/` prefix.

## Changing it

| To | Do |
|---|---|
| Run another launcher | Add `scripts/tpu/run_<name>_torchtitan.py` with `prepare` / `sglang` / `train` commands, and its deadline to `plan` in `pr-test-tpu.yml`. |
| Run one model of a launcher with a model table | Add `<name>:<model-name>` (its `--model-name`) with its deadline to `plan`, e.g. `qwen3_5:Qwen3.8-27B`. |
| Test a TPU image change | Change `docker/Dockerfile.tpu` or `docker/tpu_patch/` in the PR; its runs build `pr-<number>-tpu`. |
