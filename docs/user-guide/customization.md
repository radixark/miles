---
title: Customization
description: The plug-points where you can drop in your own Python without forking Miles.
---
Most of Miles's behavior can be replaced with user-supplied Python by passing a
`--*-path` flag. This page lists every such hook, the function signature it expects,
and the default it replaces.

## At a glance

| Stage | Flag | Replaces |
|---|---|---|
| **Rollout** | `--rollout-function-path` | The whole rollout loop |
| | `--custom-agent-function-path` | The agent-environment loop inside a TITO session |
| | `--custom-generate-function-path` | A single sample's generation |
| | `--custom-sample-context-path` | A context around a single sample's generation and reward |
| | `--data-source-path` | How prompts are loaded |
| | `--eval-function-path` | The eval rollout |
| **Session** | `--session-message-matcher` | Prefix-replay equivalence |
| **Reward** | `--custom-rm-path` | Reward computation |
| | `--custom-reward-post-process-path` | Reward normalization |
| **Filtering** | `--dynamic-sampling-filter-path` | Per-group filter (DAPO) |
| | `--buffer-filter-path` | Buffer dequeue filter |
| | `--rollout-sample-filter-path` | Per-sample loss filter |
| | `--rollout-all-samples-process-path` | Inspect all samples post-rollout |
| | `--rollout-data-postprocess-path` | Mutate samples post-logprob |
| **Training** | `--custom-loss-function-path` | The loss formula |
| | `--custom-tis-function-path` | Importance sampling correction |
| | `--custom-pg-loss-reducer-function-path` | Loss reduction (Dr.GRPO) |
| | `--custom-convert-samples-to-train-data-path` | Sample to tensor batch |
| **Megatron hooks** | `--custom-megatron-init-path` | After Megatron init |
| | `--custom-megatron-before-log-prob-hook-path` | Before logprob compute |
| | `--custom-megatron-before-train-step-hook-path` | Before each train step |
| | `--custom-megatron-post-save-hook-path` | After each checkpoint save |
| **Logging** | `--custom-rollout-log-function-path` | Train-rollout logging |
| | `--custom-eval-rollout-log-function-path` | Eval-rollout logging |
| | `--custom-megatron-train-step-log-function-path` | Train-step logging |
| **Model** | `--custom-model-provider-path` | Megatron model factory |
| **Checkpointing** | `--custom-checkpointer-path` | When and where checkpoints are saved |

---

## Rollout

### `--rollout-function-path`

Replace the entire rollout function. Use this only for fundamentally different flows
such as multi-agent co-evolution.

```python
def generate_rollout(args, rollout_id, data_source, evaluation=False) \
        -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    ...
```

**Default:** `miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn`; use `miles.rollout.sglang_rollout.generate_rollout` under `MILES_USE_LEGACY_ROLLOUT_V1=1`.

Plain functions with the signature above are wrapped in a legacy adapter. A class-based rollout
function needs to subclass `miles.rollout.base_types.BaseRolloutFn`.

`rollout/raw_reward` comes only from `RolloutFnTrainOutput.metrics`: the default rollouts fill it with `miles.rollout.filter_hub.base_types.MetricGatherer`, which collects rewards before dynamic sampling filters. A replacement must report it the same way; the trainer logs only the retained-batch mean, as `rollout/raw_reward_filtered`. A function that returns a bare sample list reports no metrics, so its run has no `rollout/raw_reward`.

**Reference:** [`examples/experimental/multi_agent/rollout_with_multi_agents.py`](https://github.com/radixark/miles/blob/main/examples/experimental/multi_agent/rollout_with_multi_agents.py).

### `--custom-generate-function-path`

Replace just the generation step inside the default rollout. Most tool-use, RAG, and
multi-turn workflows live here.

```python
async def custom_generate(args, sample: Sample, sampling_params: dict) -> Sample:
    ...
```

The hook also accepts the `GenerateFnInput -> GenerateFnOutput` form; both
signatures load through the same adapter. See
[Generate Endpoint](/user-guide/generate-endpoint) for the full contract.

**Reference:** [`examples/experimental/search-r1/generate_with_search.py`](https://github.com/radixark/miles/blob/main/examples/experimental/search-r1/generate_with_search.py).


### `--custom-sample-context-path`

```python
def sample_context(state, sample, evaluation) -> AbstractAsyncContextManager[None]: ...
```

Entered once per sample, for training and evaluation, around its generation and its reward. Use it when
something must outlive the generation and end once the sample is graded, such as a working directory that
the reward function reads:

```python
@asynccontextmanager
async def sample_context(state, sample, evaluation):
    with tempfile.TemporaryDirectory() as directory:
        sample.metadata["directory"] = directory
        yield
```

The context is entered outside the generation semaphore, so it does not hold a generation slot while the
reward is computed. It exits when the sample is graded, fails or is cancelled. The fields of the
function's `config_class` are in `state.args`. Under `--group-rm` the rewards are computed after every
sample of the group has left its context.

A training rollout aborts once it has its groups, and then only waits for the samples still pending,
which it drops. A context whose sample would hold something expensive until then, such as a sandbox
running a verifier, can end the sample at the abort by yielding inside `state.cancel_on_abort()`:

```python
@asynccontextmanager
async def sample_context(state, sample, evaluation):
    async with state.cancel_on_abort():
        yield
```

Once the rollout aborts, the scope cancels the sample's task and ends it with `SampleAborted`, and miles
returns the sample with `Sample.Status.ABORTED`, like one whose generation the engines aborted. Any other
cancellation of the task stays a `CancelledError`, as without the scope. `await state.wait_aborted()`
returns at the abort, for code that needs only the signal.

**Default:** none. The legacy rollout (`MILES_USE_LEGACY_ROLLOUT_V1=1`) does not enter this context, and
miles refuses the two together.

### `--custom-agent-function-path`

Enabled when you set `--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate`.
Use `--custom-agent-function-path` to specify the async agent or environment loop
that sends OpenAI-compatible chat requests through Miles' TITO session server.


```python
async def run_agent(
    base_url: str,
    prompt,
    request_kwargs: dict,
    metadata: dict,
    **kwargs,
) -> dict | None:
    ...
```

See [Agentic Rollout (TITO)](/user-guide/agentic-rollout) for the full wiring and
message/token ownership contract.


### `--data-source-path`

```python
class CustomDataSource(DataSource):
    def get_samples(self, num_samples) -> list[list[Sample]]: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path) -> None: ...
```

**Default:** `miles.rollout.data_source.RolloutDataSource`.

### `--eval-function-path`

Same signature as `--rollout-function-path`. Defaults to whatever rollout function is
configured.

---

## Session

### `--session-message-matcher`

Some harnesses do not replay history verbatim — they reserialize tool-call arguments or drop `reasoning_content` — and the default `strict` matcher counts that as divergence (v1 rollback, v2 branching). This flag loosens what "the same message" means during replay: choose a looser built-in selector (see [Agentic Rollout (TITO)](/user-guide/agentic-rollout#choose-replay-matching)) or supply your own matcher via a trusted dotted import path. If your harness deliberately strips `reasoning_content` to remove earlier thinking from context, keep comparing `reasoning_content` instead; see [Drop thinking between user turns](/user-guide/agentic-rollout#drop-thinking-between-user-turns).

```python
def matcher(stored_message: dict[str, Any], replayed_message: dict[str, Any]) -> bool:
    ...
```

`stored_message` is the authoritative stored message; return `True` to accept the replayed message as the same history at that position. Keep the matcher a fast, synchronous, side-effect-free equivalence check — exceptions or non-`bool` results return HTTP 500, and startup fails if the path does not resolve.

---

## Reward

### `--custom-rm-path`

```python
async def custom_rm(args, sample: Sample) -> float:
    ...

# Batched mode (set --group-rm)
async def batched_custom_rm(args, samples: list[Sample]) -> list[float]:
    ...
```

**Per-sample override:** a data source can set `Sample.reward_spec` to choose a sample's grader:
`reward_spec.custom_rm_path` names a reward function and `reward_spec.rm_type` a built-in one, and each wins
over the matching flag. A spec cannot carry hook config, so a per-sample function that declares its own config
(`config_class` or `add_arguments`) must be the `--custom-rm-path` one. Under `--group-rm`, a batched
`--custom-rm-path` scores the whole group, so samples naming a different function are rejected.

**Built-in `--rm-type` options:** `math`, `dapo`, `deepscaler`, `gemma_math`, `f1`,
`gpqa`, `ifbench`, `remote_rm` (with `--rm-url`), `random`, `deterministic_random`.
Prefixing any of them with `boxed_` (for example `boxed_math`) extracts `\boxed{}`
from the response before grading.

### `--custom-reward-post-process-path`

Hook to normalize rewards differently from the default GRPO normalization.

---

## Filtering

### `--dynamic-sampling-filter-path`

Per-group filter; runs after scoring, before queueing for training.

```python
def filter_function(args, samples: list[Sample], **kwargs) -> FilterOutput:
    return FilterOutput(keep=True, reason=None)
```

**Stock implementation:** `miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std`.

### `--buffer-filter-path`

Pops samples from the rollout buffer at dequeue time. The default is
`pop_first` in `miles/rollout/data_source.py`.

```python
def buffer_filter(
    args,
    rollout_id: int | None,
    buffer: list[list[Sample]],
    num_samples: int,
) -> list[list[Sample]]:
    ...
```

### `--rollout-sample-filter-path`

Per-sample, in-place. Set `s.remove_sample = True` to exclude a sample from the loss
(advantage normalization still uses it).

The framework passes `data: list[list[Sample]]` — a list of
`n_samples_per_prompt`-size groups — so iterate the outer list once to reach `Sample`
objects:

```python
def filter_function(args, data: list[list[Sample]]) -> None:
    for group in data:
        for s in group:
            if not_good(s):
                s.remove_sample = True
```

### `--rollout-all-samples-process-path`

Runs after rollout completes and can see all samples, including filtered ones.
Useful for logging or analysis.

### `--rollout-data-postprocess-path`

Runs after log probabilities have been computed but before training. Useful for
updating loss masks based on per-token logprobs.

---

## Training

### `--custom-loss-function-path`

Replace the GRPO/PPO loss. Requires `--loss-type custom_loss`. Useful for novel
objectives or multi-objective work.

### `--custom-tis-function-path`

Importance sampling correction for off-policy training when train and inference
diverge.

**Reference:** [`examples/infra_features/train_infer_mismatch_helper/mis.py`](https://github.com/radixark/miles/blob/main/examples/infra_features/train_infer_mismatch_helper/mis.py).

### `--custom-pg-loss-reducer-function-path`

```python
def get_pg_loss_reducer(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    calculate_per_token_loss: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    ...
```

Use case: Dr.GRPO divides by a constant instead of effective token count.
**Reference:** [`examples/experimental/DrGRPO/custom_reducer.py`](https://github.com/radixark/miles/blob/main/examples/experimental/DrGRPO/custom_reducer.py).

### `--custom-convert-samples-to-train-data-path`

```python
def convert_samples_to_train_data(args, samples) -> dict:
    return {
        "tokens":           [...],
        "response_lengths": [...],
        "rewards":          [...],
        "raw_reward":       [...],
        "truncated":        [...],
        "sample_indices":   [...],
        "loss_masks":       [...],
        # optional
        "round_number":            [...],
        "rollout_log_probs":       [...],
        "rollout_routed_experts":  [...],
        "metadata":                [...],
        "multimodal_train_inputs": [...],
        "multimodal_inputs":       [...],
        "teacher_log_probs":       [...],
    }
```

---

## Megatron hooks

| Flag | Signature |
|---|---|
| `--custom-megatron-init-path` | `def custom_init(args) -> None` |
| `--custom-megatron-before-log-prob-hook-path` | `def custom_hook(args, model, store_prefix) -> None` |
| `--custom-megatron-before-train-step-hook-path` | `def custom_hook(args, rollout_id, step_id, model, optimizer, opt_param_scheduler) -> None` |
| `--custom-megatron-post-save-hook-path` | `def hook(args, rollout_id: int, checkpoint_dir: str, hf_checkpoint_dir: str | None) -> None` |

The Megatron init, log-prob, and train-step hooks give access to the live model
and optimizer, useful for custom probes, weight clipping, or surgical interventions.
The post-save hook runs on rank 0 after checkpoint save completion and receives
the saved checkpoint paths instead of live model objects.

`--custom-checkpointer-path` replaces the driver's checkpointer, which by default saves in place every
`--save-interval` rollouts. Signature: `def factory(args, context: CheckpointerContext) -> Checkpointer`, both in
`miles/ray/checkpointer.py`. The training loop calls the checkpointer after every rollout's training and
around its weight update; the context carries the function that saves rollout state and every trainer (into a
subdirectory of each save root, if the checkpointer passes one) and the trainer handles, whose `finalize_save`
finishes an async save. Like other hooks, the factory may declare its own flags. Two optional attributes run at
argument validation, on the parsed namespace (the factory's own flags are plain attributes there):
`prepare_args(args)` validates the arguments, and `resolve_load(request: LoadRequest) -> LoadRequest` points
`--load`, `--critic-load` and `--ckpt-step` at the checkpoint to resume. A Kubernetes orchestrator calls
`resolve_load` again at every start; since only a single Megatron actor without a critic takes its load from the
orchestrator, other Kubernetes runs with `--load` are refused. A checkpointer that keeps its own layout under
`--save` writes its path to `<save>/.miles-checkpointer` by its first commit (the first step it would resume
from), and a run with another checkpointer refuses to save there. With a custom checkpointer,
`--keep-recent-checkpoints` and `--keep-checkpoint-every` are the checkpointer's to honour.

---

## Logging

```python
# Training rollouts
def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    ...

# Eval rollouts
def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool:
    ...
```

Return `True` to suppress Miles's default logging, `False` to layer on top.

```python
# Megatron training steps
def log_train_step(rollout_id, step_id, args, model, optimizer, opt_param_scheduler,
                   num_microbatches, extra_metrics) -> None:
    ...
```

The train-step function runs on every rank after every step, so it may run collectives, and gets
the live model and optimizer. Metrics it adds to `extra_metrics` are logged with the step's by the
rank that logs the step, named the same way (`train/<name>` for the actor). `num_microbatches` is
the step's microbatch count, for scaling a per-microbatch sum. Adding a metric Miles already logs
for the step is an error.

---

## Model

### `--custom-model-provider-path`

Replace Megatron's default model factory.

```python
def custom_model_provider(
    pre_process: bool,
    post_process: bool,
    vp_stage: int | None = None,
) -> GPTModel:
    ...
```

---

## Worked example

A custom rollout plus a custom reward in one launch script:

```bash
ROLLOUT_ARGS+=(
   --custom-generate-function-path my_pkg.search_rollout.generate
   --custom-rm-path                my_pkg.rewards.f1_with_grounding
   --metadata-key metadata
   --rollout-max-response-len 4096
)
```

That is the entire delta from the stock GRPO recipe, with no source changes to Miles.

For built-in group-relative reward shaping, see [Length penalties](/advanced/algorithms/length-penalties).

→ Next: [Server arguments reference](/user-guide/cli-reference)
