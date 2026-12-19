---
title: Agentic Rollout (TITO)
description: Configure an OpenAI-compatible agent loop with Token-In-Token-Out trajectory assembly.
---

Multi-turn agentic rollout in Miles runs through the Token-In-Token-Out (TITO)
session server. Your agent exchanges OpenAI-compatible chat messages, while Miles
preserves the exact token IDs, logprobs, and routed experts produced during
inference and assembles them into training samples. For the design rationale, see
[No Token Left Behind](https://lmsys.org/blog/2026-05-13-no-token-left-behind/).

This page owns the agentic path: wrapper setup, the custom agent contract,
session behavior, token ownership, model-family selection, and verification.
Use [Generate Endpoint](/user-guide/generate-endpoint) for the lower-level,
stateless `/generate` interface.

<Warning>

**Media need `--multimodal-token-space-processing`.** With it, a chat request may carry images, audio or video
parts (data URLs or shared paths). The server writes each item once under `--shared-media-dir`, named by content,
and stores the path in the session; with `--inline-media` instead, every item travels and is stored as a base64
data URL, so no filesystem needs to be shared. TITO renders one placeholder per item. The session keeps each turn as the
expanded IDs SGLang returned for it, merges the next turn onto them, sets `mm_token_expansion_start_len` to the
length it keeps, and SGLang expands the placeholders after it. The collected sample carries the expanded tokens and the media references
(`multimodal_inputs`); the trainer rebuilds the processor inputs from them. Without the flag, a request with
media is refused with a 400. Needs an SGLang whose chat endpoint keeps the message media of an `input_ids`
request at `mm_token_expansion_start_len` 0.

**Clips.** A clip is a `video_url` part, which the Qwen TITO tokenizers render as SGLang's chat route does. The
session server decodes no clip: a turn carrying one is checked only for keeping the expanded prefix it was sent. What
proves engine and trainer agree on a clip is the trainer's rebuild, which samples it again under the run's caps and
refuses a sample whose placeholder count differs (`placeholder tokens in input_ids`). Such an error therefore stops
the run at the training step, not at the turn, and a clip expanded with the right count but other timestamp tokens is
not caught. A direct rollout renders a dataset prompt with the chat template itself, which matches only `video`
parts: write a clip there as `{"type": "video", "video": <path>}`, as an image is `{"type": "image", ...}`.

**Runs that mix images and clips.** SGLang resizes a request's images on `--sglang-mm-process-config`'s
`video_preprocessing_device` when the request holds a clip, and on the fast image processor's device otherwise. Each
session-server request carries all of the conversation's media so far, and SGLang expands only the placeholders after
`mm_token_expansion_start_len`, so an image shown before an episode's first clip is resized in a request with no clip,
while the trainer rebuilds each sample, clips included, in one request. That image would reach the trainer with pixels
one 8-bit level off the engine's, so with `--use-session-server` Miles refuses that combination: launch with
`--sglang-image-processor-backend pil`, which resizes images on the CPU in every request, or with
`video_preprocessing_device` on the engines' own device. Set `min_pixels` under `max_pixels` for images and for video:
the processor upscales anything smaller than its minimum (65,536 pixels for Qwen3-VL's and Qwen3.5's images, 131,072
for their video frames) and rounds each side up, so a cap at that minimum is not a ceiling (a 320×192 image becomes
352×224, 78,848 pixels, under a 65,536-pixel cap).

</Warning>

## Configure the wrapper

Select `agentic_tool_call.generate` as the custom generate function. The wrapper
creates a TITO session for each rollout, invokes the function named by
`--custom-agent-function-path`, and collects the resulting samples.

```bash
AGENTIC_ARGS=(
   --custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate
   --custom-agent-function-path    my_agent.run
   --use-session-server
   --hf-checkpoint                 Qwen/Qwen3-4B
   --tito-model                    qwen3
)
```

<Warning>

**Do not apply the chat template to prompt data manually.** Do not pass
`--apply-chat-template`: `Sample.prompt` must remain a `messages` list. The
session server renders the first turn and incrementally appends later turns with
the selected `--tito-model` implementation.

</Warning>

## Write the agent loop

Use `--custom-agent-function-path` to name an async function with this contract:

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

Send OpenAI-compatible chat requests to the session-scoped endpoint:

```python
from miles.utils.http_utils import post


async def run_agent(base_url, prompt, request_kwargs, metadata, **kwargs):
    payload = {"model": "default", "messages": prompt, **request_kwargs}
    await post(f"{base_url}/v1/chat/completions", payload)
    return None
```

- `base_url` already includes `/sessions/<id>`; do not append the session path.
- `prompt` is the input sample's OpenAI `messages` list.
- `request_kwargs` contains the rollout sampling settings in
  `ChatCompletionRequest`-compatible form. For example, Miles maps
  `max_new_tokens` to `max_tokens`.
- `metadata` contains the sample metadata, session identifiers, and configured
  `max_seq_len`. Forward only the fields your environment needs.
- Return a dictionary to merge rewards, reports, or metrics into each output
  sample's metadata, or return `None` when there is nothing to add.

For structured parsing, the payload may use SGLang's
`ChatCompletionRequest`-compatible fields, which extend the OpenAI format.


### Where the agent runs

By default (`--custom-agent-function-mode subproc`) every agent call runs in a
child process of its own, started by the rollout process. One episode that blocks
on a slow step, or crashes, then affects only itself; on the rollout's single
event loop it would stall every other episode, long enough under many episodes
for their sandbox requests to time out. The contract changes in three ways:

- The arguments and the return value cross a process boundary, so both must be
  picklable.
- Module-level state lasts one call. A module-level semaphore no longer limits
  anything; use `rollout_semaphore` or `rollout_lock` from
  `miles.rollout.agentic.rollout_limits`, which hold across the rollout's agent
  processes. The number of concurrent calls is already bounded by the rollout's
  batch settings.
- Cleanup the agent leaves in a thread must be a non-daemon thread. The call
  returns without waiting for it, and the process waits up to ten minutes for it
  before exiting.

Cancelling a call cancels the agent inside its process, so cleanup such as closing
a sandbox still runs; an agent still running two minutes later is stopped.

`--custom-agent-function-mode inline` runs the agent on the rollout's event loop,
as before; use it for debugging and for agents that keep state across calls.

### Optional startup check

The module named by `--custom-agent-function-path` may expose a `preflight`
function alongside the agent entry point:

```python
async def preflight(args) -> None:
    ...  # raise if this host cannot run the agent at all
```

Miles calls it once in the rollout process at startup, before waiting for the
inference engines, with the same `args` as `abort` below, and an exception there
fails the run. During the run, an exception from the agent function aborts only
its own sample, so check here what every sample needs, such as a tool on `PATH`
or a readable credential; otherwise a broken setup shows up only as every sample
aborting. The hook is optional.

See [`harbor_agent_function.preflight`](https://github.com/radixark/miles/blob/main/examples/experimental/harbor/harbor_agent_function.py)
for an implementation.

### Optional teardown hook

The module named by `--custom-agent-function-path` may expose an `abort` function
alongside the agent entry point:

```python
async def abort(args) -> None:
    ...  # cancel this agent's in-flight external work
```

Miles calls this hook in the rollout process during oversampling abort after it
stops in-flight SGLang generation, so under `subproc` it cannot reach the agent
calls' module state; tell the external backend to stop, as below. Use it when the
agent drives an external sandbox or agent server that would otherwise keep issuing
completion requests until its own length limit or timeout. The hook is optional;
modules without it continue to work.

See [`swe_agent_function.abort`](https://github.com/radixark/miles/blob/main/examples/swe-agent-harbor-docker/swe_agent_function.py)
for an implementation that flushes the Harbor agent server.

## TITO

### Leave token ownership to Miles

Send the full `messages` history on every turn. On the first request, the
session server renders the selected template into `input_ids`. After a
successful completion, it checkpoints those prompt IDs together with the output
token IDs and logprobs returned by SGLang.

On later requests, the server reuses the deepest applicable checkpoint,
tokenizes only the appended suffix, and sends the joined `input_ids` to SGLang.
During collection, Miles aligns the turn outputs against the accumulated TITO
sequence, trims model-specific boundary tokens, and builds the training sample.

<Warning>

**Do not set TITO control fields.** Leave `input_ids`, `routed_experts_start_len`, and `logprob_start_len` unset. The server selects `lora_path` and rejects conflicting control values with HTTP 400. It forces `logprobs=True`, `return_meta_info=True`, and the response metadata needed for TITO.

**Do not send server-only message keys.** The server keeps extra keys on the assistant turns it stores (Inkling `content_blocks`, Muse Spark `truncated_turn`, DeepSeek-V4 `content_leading_whitespace`) and restores them when a request replays those turns. A message the request adds must not carry them; such a request gets HTTP 400 and leaves the session unchanged.

</Warning>

Chat responses from both session-server versions omit `choices[*].meta_info`. Ordinary JSON replies retain the message and `usage`, and carry standard `logprobs` only when the request set `logprobs`. On training sessions that record score-centering candidates, their `top_logprobs` lists are empty: the candidates travel as arrays in `meta_info`. The server keeps the full metadata and logprobs in session records for training sample collection and inspection through `GET /sessions/{id}`. Streaming chunks omit both.

### Choose template options per session

- Ordinary `chat_template_kwargs` use request > continued turn > launch defaults. Fields required to preserve the reused prompt retain their recorded values; fixed model settings override conflicts. Qwen3.8 selects `reasoning_effort` on a new root and preserves its value or absence on continuation. When the field is absent, the template defaults to `xhigh`.
- Omitted `tools` inherit on continuation; incompatible changes return HTTP 400 by default. Sampling parameters remain per-request. New roots resolve without turn history.
- Each successful turn records the full resolved request as `turn_args`. Exported session, tree-node and sample metadata omit `input_ids` and `messages` from this snapshot; the stored history remains complete.

### Choose the session behavior

Use `{"evaluation": true}` in `POST /sessions` for evaluation; omitting it defaults to training. The agentic generator sets this automatically, and the purpose stays fixed across turns, retries, and branches.

`temperature`, `top_p`, and `top_k` in `POST /sessions` provide defaults for omitted or `null` chat fields. Training requests must match the registered temperature or receive HTTP 400; eval temperature and `top_p`/`top_k` remain overridable. The agentic generator registers the sample's resolved values automatically.

Evaluation forces `return_sampling_mask`, `return_routed_experts`, and `return_indexer_topk` off and ignores `routed_experts_start_len`. TITO, logprobs, and sample collection still apply; engine-internal capture may remain enabled.

History handling depends on the selected server version:

- **v1 is linear.** Each request must extend the previous messages at the tail.
  Retrying the latest turn may roll back one assistant checkpoint, including to
  an empty session when retrying the first turn. Earlier divergence or a larger
  rollback is rejected.
- **v2 (Experimental) is an append-only tree.** A request attaches to the deepest checkpoint
  whose complete message path prefixes the request. Any unmatched suffix creates
  a branch, and existing branches are never deleted. By default, a leaf becomes
  no sample when a later request re-sent its exact prompt tokens; a later request
  that differs is a separate branch and its own sample
  (`--session-sample-picker-path`).

Both versions can extend a turn that ended with `finish_reason=length`. The
server first appends tokens that close what the turn left open (reasoning, a
tool-call block, or for Inkling and Muse Spark an unfinished message) and end
the turn; they train with loss mask 0, and partial tool-call arguments stay as
sampled. A family that declares no closer (`default`) returns HTTP 409 instead,
as does any run started with
`--no-allow-truncated-continuation`.

Whether a replayed message counts as "the same" as the stored one is decided by
`--session-message-matcher` (default `strict`); see
[Choose replay matching](#choose-replay-matching).

The v1 wrapper returns one `Sample`. The v2 wrapper returns a `list[Sample]`, one
for each selected tree leaf. Both versions reject `--partial-rollout`. With R3
replay, every pause mode requests only additional R3 rows, so earlier turns keep
the routes they were decoded with even when a `retract` weight sync makes a later
turn re-prefill them. A turn retracted while it is decoding still re-prefills with
recomputed routes, and R3 replays those for the tokens it decoded before the retract,
unless v1 runs with
[routing replay forcing](/advanced/miles-router#experimental-routing-replay-forcing),
which makes the engine reuse the first-computed routes.

By default the session server leaves the harness's control flow alone. It never lowers a
turn's `max_tokens`, refuses a turn for its length, or cuts a turn short: how long an episode
runs is the harness's decision. A request the session cannot serve, such as one that sets
`input_ids`, fails loud with an HTTP error.

`--max-seq-len` follows this rule. Miles passes the sample's limit (`--max-seq-len`, or its
dataset's lower `max_seq_len`) to your agent as `metadata["max_seq_len"]` and truncates each
collected trajectory to it after the episode, so samples fit training memory. It does not stop
the agent: a harness that reads the value can end the episode there, and one that does not runs
on past it. The agentic generator logs a warning once when the limit is set. Under v2, a branch whose first prompt already
reaches the limit gives no sample, while the session's other branches still train.
`rollout/num_branches_dropped_by_max_seq_len` counts these branches, before the sample picker
runs, over the sessions with a sample in the logged batch (the samples `truncated_ratio`
covers, after batch trimming). The rollout logs a warning when there are any.

`--session-fit-max-seq-len` (v2 only) is the exception. The agentic generator creates each
session with `max_seq_len` set to the sample's limit, and the session server lowers each turn's
`max_tokens` and `max_completion_tokens` to the room the rendered prompt leaves, or sets
`max_tokens` to it when the request carries no cap. A larger `min_tokens` is lowered to the same
room. A turn whose prompt leaves no room gets HTTP 400 with OpenAI's context-length message
before it reaches SGLang, and the session is unchanged. The room counts each image or clip as
its placeholder, so a turn whose prompt, once SGLang expands its media, and reply overflow the
limit gets the same 400 after generation, and the session is unchanged too. A harness that
stops on that error ends its episode at the limit instead of looping on replies SGLang
auto-truncated.

### Pick your `--tito-model`

There is no auto-detection. Pick the family matching your model. Each named
family resolves a maintainer-verified `FIXED_TEMPLATE` registration from
`--tito-model` alone. The registration owns the bundled Jinja or
HuggingFace-native template, fixed template arguments, and the bundled SGLang
reasoning and tool-call parsers.

A named family rejects `--chat-template-path` overrides and conflicting fixed
arguments. Use `--tito-model default` for a custom or checkpoint-native renderer,
but treat it as best-effort until it passes the checks below.

| Your model | `--tito-model` |
|---|---|
| Qwen3 | `qwen3` |
| Qwen3.5 | `qwen35` |
| Qwen3.6 | `qwen36` |
| Qwen3.8-27B | `qwen38small` |
| Qwen3.8-Flash-Next | `qwen4exp` |
| Qwen3-Thinking-2507 / Qwen3-Next | `qwennext` |
| GLM-4.7 / 5 / 5.2 | `glm47` |
| GLM-5.3 / GLM-5.3-Flash (text sessions) | `glm53` |
| NVIDIA Nemotron 3 Nano / Super / Ultra | `nemotron3` |
| Kimi K2.5 / K2.6 | `kimi25` / `kimi26` |
| Kimi K3 / K3.1 | `kimi_k3` |
| MiniMax M2.5 / M2.7 | `minimax_m25` / `minimax_m27` |
| DeepSeek-V3.2 / V4 / V4.1 | `deepseekv32` / `deepseekv4` / `deepseekv41` |
| Inkling / Inkling-Small / Inkling2 | `inkling` |
| Unregistered model or custom template (best-effort) | `default` |

More model families and verification history live in
[issue #712](https://github.com/radixark/miles/issues/712).

### Know which turn may follow an assistant

Each family's `FIXED_TEMPLATE` states which role may directly follow an
assistant message: `roles_after_tool_call` after one with `tool_calls`,
`roles_after_no_tool_call` after one without. Both default to the family's
append surface, `allowed_append_roles`. When a request appends messages to a
stored history, the session server refuses any other continuation with HTTP
400 before rendering and leaves the session unchanged, so the agent can send a
different turn. DeepSeek-V4, for example, accepts only `tool` messages after a
tool call and no `tool` message after a reply without one.

A request rendered from scratch (a session's first request or a retry of it,
or a v2 request that extends no stored node) is not checked this way: only the
renderer decides its history, because a family can render a turn from scratch
that it cannot append.

These sets state what the runtime accepts, which can be wider than what the
model was trained on: GLM accepts a `user` turn after a tool call because TITO
replaces the sampled `<|observation|>` stop token with `<|user|>`.

### Verify a new model TITO

To add a named family, register its `TITOTokenizer` and `FIXED_TEMPLATE` in
[`tito_tokenizer/`](https://github.com/radixark/miles/tree/main/miles/utils/chat_template_utils/tito_tokenizer),
add a checkpoint for it to
`tests/fast/utils/chat_template_utils/test_continuation_roles.py`, which fails
until the continuation roles match what the renderer accepts, then run both
checks. Either failure blocks support.

```bash
# CPU / fast: rendered token sequences remain append-only
python scripts/tools/verify_chat_template.py \
    --model <hf-id> --tito-model <family>

# GPU / end to end: the invariant holds under real model inference
python scripts/tools/verify_session_tito_tokenizer.py \
    --hf-checkpoint <hf-id> --tito-model <family> \
    --sglang-reasoning-parser <rp> --sglang-tool-call-parser <tcp> \
    --rollout-num-gpus-per-engine 1
```

The GPU check runs three rollout steps:

- **Spec rollout.** After a tool call, it appends each role the family can
  append; after a reply to a prompt that asks for no tool (sent with
  `tool_choice: "none"` as a guard when the family supports it), it appends a `tool` message. Each gets the
  status the continuation roles decide, 200 or 400. It also rolls back twice,
  appends a `system` message and injects `assistant` messages where the family
  accepts them. Accepted turns must show no special-token or non-assistant
  mismatch; assistant text is not checked. Some steps need the model to call
  the tool or to stop calling it; a sample whose model does not stops there,
  and the run fails when too many spec samples stop early
  (`UNFINISHED_RATIO_THRESHOLD`).
- **Truncate rollout.** It generates one reply in full, regenerates it with
  `max_tokens` so that it stops inside its reasoning, a tool call or its
  answer, and continues the cut turn. In a run that continues truncated turns
  the continuation must succeed, the next prompt must close the cut turn with
  the family's closer, and every one of the three places must be covered;
  otherwise the continuation must get HTTP 409. A sample whose reply has
  nothing to cut there stops early and counts toward the same ratio.
- **Normal rollout.** It answers a tool call with `tool` messages and an answer
  with the next `user` question, the two continuations agents send most. Its
  mismatch rates are the ones CI tracks across runs.

Pass `--no-session-verify-spec-trajectory` to run the normal rollout alone,
without the spec and truncate rollouts.

### Choose replay matching

Some agent harnesses do not replay model messages verbatim: they may reserialize tool-call arguments, replace empty `arguments` with `"{}"`, or omit `reasoning_content` on the next request. Under the default matcher those replays count as divergence — v1 rolls back (or rejects), v2 branches a new lineage.

`--session-message-matcher` is process-wide and defaults to `strict`. It accepts a built-in selector or a trusted dotted import path.

| Selector | Behavior |
|---|---|
| `strict` | Preserves the existing comparison of `role`, `content`, `reasoning_content`, and `tool_calls`, including empty-value and tool-call `index` normalization. |
| `loose_tool_call` | Accepts everything `strict` accepts, plus equivalent JSON-object representations of `tool_calls[].function.arguments`. Call IDs, types, function names, order, unknown fields, and `reasoning_content` still have to match. |
| `role_content_only` | Compares only normalized `role` and `content`. **High risk:** different tool-call or reasoning histories can collapse into one session lineage. |
| dotted import path | Loads a trusted synchronous custom matcher; see [Customization](/user-guide/customization#session-message-matcher). |

The matcher only decides whether the message a client replays and the message stored at the same position in the session count as the same one.

- On a mismatch, the existing paths apply: v1 rolls back (or rejects), v2 branches.
- On a match, the stored messages and token snapshot stay authoritative inside the reusable prefix; only the suffix beyond it is tokenized anew from the client input.

Miles does not reconcile tool-call IDs across that boundary: deployments choosing `role_content_only` must themselves keep a stored call ID `A` followed by a replayed tool result referencing `B` protocol-compatible.

## Train on recorded episodes (SFT)

`miles.rollout.multimodal_sft_rollout.MultimodalSftRollout` trains on episodes in the tokens the session server builds for them, so an RL run on the same `--tito-model` and media settings can start from the SFT checkpoint. Images and clips are expanded by the engines' own token-space processor, built on the rollout host's CPU from the run's `--sglang-mm-process-config` at the first episode with media: an SFT run has no engine to expand them, where in RL the session server expands no clip itself. The trainer rebuilds the inputs in both.

Each `--prompt-data` row holds an episode's `messages`, media as shared paths that exist when the run loads the row or as data URLs, and its `tools`. `sft_row_from_session` makes a row from the `records` of `GET /sessions/{id}`, which serve the session's latest path: each turn's new messages and its reply, with the session's own copy of every earlier message and the session's media references, the paths under `--shared-media-dir` it wrote them to or, under `--inline-media`, their data URLs. An assistant message may carry three keys the template never sees:

- `completion_token_ids`: the tokens the policy sampled for it, which `sft_row_from_session` fills in from each record. Without them the message is trained as the template writes it, which differs from a reply the policy wrote in another form (a trailing newline, a second `</think>`).
- `template_args`: the template arguments (`chat_template_kwargs` and tools) its turn was rendered with, which `sft_row_from_session` takes from each record's resolved request, so a turn that changed them, such as `enable_thinking`, renders as it was served. Without them the turn renders with the launch's `--apply-chat-template-kwargs` and the row's `tools`.
- `step_loss_mask`: `0` leaves the message untrained, such as a failed action. Without `completion_token_ids` as well, the message is prompt, rendered inside the next turn's prompt as the session renders an assistant message the client wrote; `sft_row_from_session` marks those messages so.

Rows may be JSONL or Parquet. A Parquet file gives every message, content part and nested map of the file every field any of them has, as null, so the loader reads a Parquet row's nulls as absent fields, except in a tool call's `arguments`, which it passes as Arrow gives them. A row that needs a null itself, such as a tool schema's `"default": null` or a `template_args` value of `null`, belongs in JSONL, which keeps it.

Every other token, and every message after the last assistant one, is left out of the loss. A row is one path: when a v2 session kept several leaves, RL trains a reply the leaves share in one leaf's sample only, while the row of the latest path trains every reply on it. Launch a train-only run with the RL run's `--tito-model` and media flags:

```bash
--debug-train-only --loss-type sft_loss
--rollout-function-path miles.rollout.multimodal_sft_rollout.MultimodalSftRollout
--prompt-data /shared/episodes.jsonl --input-key messages --tool-key tools
--tito-model qwen35
--multimodal-token-space-processing --sglang-enable-token-space-processor
--sglang-mm-process-config '<the RL run's caps>'
```

`sft_row_from_session` refuses a session in which a later turn continued a turn the length limit cut, since the session closed that turn with tokens no message holds; a cut last turn is trained as sampled.

An episode longer than `--max-seq-len` (or its dataset's lower `max_seq_len`) is cut as RL truncates the session's sample: inside the trained reply the limit falls in, or else at the end of the last trained reply before it, so later turns and their images and clips are dropped. An episode whose first trained reply starts past the limit is refused.

## Example

[`examples/swe-agent-harbor-docker`](https://github.com/radixark/miles/tree/main/examples/swe-agent-harbor-docker)
wires a multi-turn SWE agent, TITO session server, model-family registration,
reward, length limit, and environment teardown into production launchers.
