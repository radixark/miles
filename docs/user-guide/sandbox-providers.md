---
title: Sandbox Providers
description: Credentials and endpoints for the cloud sandbox providers a recipe can run its tasks on.
---

Recipes that give each task its own container get it from a sandbox provider.
Rows are providers, columns the connectors that can use them; a filled cell has
had a real rollout run on it. Each column header links to the connector's
recipe, and a check carries its own link where that pair runs on a different
one.

| Sandbox provider | [Harbor](https://github.com/radixark/miles/tree/main/examples/experimental/harbor) | [HUD](https://github.com/radixark/miles/tree/main/examples/experimental/hud) | [NeMo Gym](https://github.com/radixark/miles/tree/main/examples/experimental/nemo-gym) | [OpenEnv](https://github.com/radixark/miles/tree/main/examples/experimental/openenv) |
|---|:---:|:---:|:---:|:---:|
| [AgentENV](https://github.com/kvcache-ai/AgentENV) | ✓ | | | [✓](https://github.com/radixark/miles/tree/main/examples/experimental/agentenv) |
| [Agent Substrate (`ate-env`)](https://github.com/gke-labs/env-rl) | | | | |
| [Daytona](https://www.daytona.io/) | ✓ | ✓ | ✓ | ✓ |
| [E2B](https://e2b.dev/) | ✓ | | ✓ | ✓ |
| [Modal](https://modal.com/) | ✓ | | | ✓ |
| [Novita](https://docs.novita.ai/) | ✓ | | | ✓ |

The rest of this page is how to set each provider up. Its SDK is installed per
recipe; the recipe README has that line.

Every provider takes its credential the same two ways: exported in the
environment, or in a key file. On a multi-host cluster the file has to be
readable where the rollout workers run — a shared filesystem, or the same path
on every node — because the launcher hands the workers the file's *path*, never
its contents.

## E2B

E2B Cloud, or any server that speaks the E2B API.

```bash
mkdir -p ~/.config/e2b && echo e2b_... > ~/.config/e2b/api_key   # or export E2B_API_KEY
```

With nothing else set, the SDK talks to E2B Cloud. For a server of your own,
point both planes at it:

```bash
export E2B_API_URL=http://<server>:8000        # control plane
export E2B_SANDBOX_URL=http://<server>:8000    # data plane
```

[AgentENV](https://github.com/kvcache-ai/AgentENV) is one such server —
Firecracker microVMs behind the E2B API — and deploying one is
[its own guide](https://github.com/radixark/miles/tree/main/examples/experimental/agentenv).

E2B Cloud builds templates as a non-root user, so a task Dockerfile whose `RUN`
layers need root fails to build there. Terminal-Bench-2 tasks ship prebuilt
images and are unaffected.

For the [NeMo Gym](https://github.com/radixark/miles/tree/main/examples/experimental/nemo-gym)
recipe (NeMo Gym `main` >= `3338ebc`), each task image needs an E2B template
before the run, because E2B starts sandboxes from templates rather than from
image references. NeMo Gym's
builder makes them from the task images (named as in the
[`mini_swe_agent_2` README](https://github.com/NVIDIA-NeMo/Gym/tree/main/responses_api_agents/mini_swe_agent_2#dataset-information))
and writes the mapping the provider reads; the
[provider README](https://github.com/NVIDIA-NeMo/Gym/tree/main/nemo_gym/sandbox/providers/e2b#templates)
has the details:

```bash
python -m nemo_gym.sandbox.providers.e2b.build --images-file images.txt \
    --cpu-count 2 --memory-mb 8192 --output template_map.yaml
```

2 vCPUs and 8192 MB match the agent's own `sandbox_spec.resources` and fit
E2B's Hobby tier.

Put that `template_map` under `sandbox.e2b.create` in a config file, and pass
it after `nemo_gym/sandbox/providers/e2b/configs/e2b.yaml`, which replaces the
docker config in `gym env start`. On E2B's Hobby tier a sandbox lives at most
one hour, less than the agent's default `sandbox_spec.ttl_s`, so add
`'++mini_swe_agent_2.responses_api_agents.mini_swe_agent_2.sandbox_spec.ttl_s=3600'`
there. The NeMo Gym server reads the key only from `E2B_API_KEY` in its own
environment, not from the key file, so export it on the host that runs
`gym env start`.

## Daytona

```bash
mkdir -p ~/.config/daytona && echo dtn_... > ~/.config/daytona/api_key   # or export DAYTONA_API_KEY
```

Accounts carry a total-disk quota: keep concurrent sandboxes × per-sandbox disk
under it. A Harbor recipe sizes that disk with `HARBOR_OVERRIDE_STORAGE_MB`.

## Modal

The credential is a token pair, kept in the config file Modal's CLI writes:

```bash
uv tool install 'modal>=1.5.5' && modal token new     # writes ~/.modal.toml
```

`MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET` in the environment work as well; one
half without the other is treated as missing. `MODAL_PROFILE` and
`MODAL_ENVIRONMENT` pick the workspace when the profile's default is not the
one you want. Miles defaults `MODAL_SANDBOX_V2=1`; Modal SDK 1.5.5 and newer
honor that switch through the public `Sandbox.create` API. Set it to `0` only
when temporarily diagnosing a V2-specific provider issue.

For OpenEnv TB2, `cpus` and `memory_mb` from each task's `task.toml` become
Modal resource requests, not hard limits. They preserve the task's guaranteed
resource contract while still allowing the sandbox to burst above the request
when its host has spare capacity.

## Novita

```bash
mkdir -p ~/.config/novita && echo <key> > ~/.config/novita/api_key   # or export NOVITA_API_KEY
```

With nothing else set, the SDK talks to the `us-phx-1` region.
`NOVITA_DOMAIN=sandbox.novita.ai` selects the legacy `us-virginia-1` region;
`NOVITA_API_URL` and `NOVITA_SANDBOX_URL` override the two endpoints for an
internal deployment.

## Agent Substrate (`ate-env`)

[Agent Substrate (`env-rl`)](https://github.com/gke-labs/env-rl) runs Harbor
trials as external plugin environments (`ate_env_harbor:AteEnvEnvironment`) over
gRPC against an `ate-env-api` server.

```bash
mkdir -p ~/.config/ate-env && echo <token> > ~/.config/ate-env/token   # or export SUBSTRATE_ENV_AUTH_TOKEN / SUBSTRATE_ENV_AUTH_TOKEN_FILE
export SUBSTRATE_ENV_API=<ate-env-api-host>:7777
```

Install the Python client and Harbor plugin alongside Miles's Harbor fork:

```bash
uv pip install "harbor @ git+https://github.com/harbor-framework/harbor@harbor-miles-v0.20.0"
uv pip install -e '<env-rl>/clients/python'
uv pip install --no-deps -e '<env-rl>/integrations/harbor'
uv pip install dockerfile-parse
```

Select the provider with `HARBOR_ENV_TYPE=ate-env`. Optional variables forwarded
by value when set: `SUBSTRATE_ENV_TLS_CA_FILE`, `SUBSTRATE_ENV_TLS_SERVER_NAME`,
and `SUBSTRATE_ENV_HARBOR_REGISTRY`. Provider kwargs (such as
`{"build": "none", "worker_selector": "pool=harbor", "public_policy": "allow-all"}`)
ride in `HARBOR_ENV_KWARGS`. Set `HARBOR_ATE_ENV_WARM=1` to run
`ate_env_harbor.warm` once during `preflight` before the first rollout.

Host-process agents (`terminus-2`) call the Miles session server directly from
the rollout worker and need no sandbox egress. In-sandbox agents
(`mini-swe-agent`, `claude-code`, `opencode`) need `--session-server-external-host`
and a matching `ate-env-api` egress policy allowing the session server host.
