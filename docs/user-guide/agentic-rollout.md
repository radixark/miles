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
  When an external session-server address is configured
  (`--session-server-external-host` or `MILES_NODE_EXTERNAL_IP`), `base_url`
  carries that external address for agents running outside the cluster.
- `cluster_base_url` (passed when your function accepts it or `**kwargs`)
  carries the in-cluster session URL. Agents that run inside the rollout worker
  process should dial it rather than another node's external address; it equals
  `base_url` when no external address is configured.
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

`--custom-agent-function-mode forkserver` keeps that contract and changes only
how the process starts. Under `subproc` each call's fresh interpreter imports the
agent's stack again, and a step starts all its calls at once, so the imports run
once per sample on the same CPUs before any request reaches the engines. Under
`forkserver` the rollout process starts a server that imports the agent
function's module once, then forks a process per call from it. The agent function
may also name what its server imports beyond its own module, and the answer can
differ from call to call: a `preload_modules` attribute takes each call's keyword
arguments and returns the modules to preload:

```python
async def run_agent(base_url, prompt, request_kwargs, metadata, **kwargs):
    ...  # the agent function above


def _preload(*, metadata, **kwargs) -> list[str]:
    # a module, or an entry point within one, such as "my_harness.Agent.from_config"
    return [metadata["harness"]]


run_agent.preload_modules = _preload
```

Each set of modules gets a server of its own, kept for the run, so a run that
mixes agents forks each from its own server; the same modules in another order
are another set. Forking a process that runs threads can deadlock it, so if a
preloaded module starts a Python thread at import, the calls for that set fall
back to `subproc`,
with a warning naming the module. Every fork also shares whatever else the
imports left open, such as a connection, a file or a process pool's queues, so a
preloaded module should open those on first use rather than at import. Forks inherit the environment the
server started with, at the first call for its modules, rather than the rollout
process's at the time of the call. Only Python's threads are checked: a native
pool that is not safe to fork, such as an OpenMP pool, started at import can hang
a fork that uses it. A server that dies is replaced on
the next call; a module that fails to import, or an entry point it does not
define, fails every call that preloads it for the rest of the run.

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

Send the full history the model should see in each request's `messages`.
On the first request, the server renders the template into `input_ids`. After a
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
unless the run uses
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
on past it. The agentic generator logs a warning once when the limit is set.

`--session-fit-max-seq-len` (v2 only) is the exception. The agentic generator creates each
session with `max_seq_len` set to the sample's limit, and the session server lowers each turn's
`max_tokens` and `max_completion_tokens` to the room the rendered prompt leaves, or sets
`max_tokens` to it when the request carries no cap. A larger `min_tokens` is lowered to the same
room. A turn whose prompt leaves no room gets HTTP 400 with OpenAI's context-length message
before it reaches SGLang, and the session is unchanged. A harness that stops on that error ends
its episode at the limit instead of looping on replies SGLang auto-truncated.

### Pick your `--tito-model`

There is no auto-detection. Pick the family matching your model. Each named
family resolves a maintainer-verified `FIXED_TEMPLATE` registration from
`--tito-model` alone. The registration owns the bundled Jinja or
HuggingFace-native template and the fixed template arguments.

Most named families also register their SGLang reasoning and tool-call parsers.
On the engines it launches, Miles then sets `--sglang-reasoning-parser` and
`--sglang-tool-call-parser` for you: you can omit the flags, and a value that
disagrees with the registered one is an error. In these cases Miles sets nothing
and checks nothing, so set the parsers yourself. Without them the agent receives
no `tool_calls`, and its episode can end after the first reply:

| Case | What to set |
|---|---|
| `kimi25` | `--sglang-reasoning-parser kimi_k2 --sglang-tool-call-parser kimi_k2_raw_id` |
| `inkling` | `--sglang-reasoning-parser inkling --sglang-tool-call-parser inkling` |
| `default` | Both flags, with the parsers your model needs |
| Engines Miles does not launch, such as `--rollout-external-engine-addrs` | `--reasoning-parser` and `--tool-call-parser` where you start the engines |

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
| Qwen4-35B-A3B | `qwen4` |
| Qwen3-Thinking-2507 / Qwen3-Next | `qwennext` |
| GLM-4.7 / 5 / 5.2 | `glm47` |
| GLM-5.3 / GLM-5.3-Flash (text sessions) | `glm53` |
| NVIDIA Nemotron 3 Nano / Super / Ultra | `nemotron3` |
| Kimi K2.5 / K2.6 | `kimi25` / `kimi26` |
| Kimi K3 / K3.1 | `kimi_k3` |
| MiniMax M2.5 / M2.7 | `minimax_m25` / `minimax_m27` |
| DeepSeek-V3.2 / V4 / V4.1 | `deepseekv32` / `deepseekv4` / `deepseekv41` |
| Inkling / Inkling-Small / Inkling2 | `inkling` |
| Ergo | `ergo` |
| Gemma 4 | `gemma4` |
| Unregistered model or custom template (best-effort) | `default` |

A training run that passes `qwen4exp` with a Qwen4 checkpoint is switched to `qwen4`, with a warning.

More model families and verification history live in
[issue #712](https://github.com/radixark/miles/issues/712).

For Ergo, the first request's `tool_choice` selects the tool definitions in the
system prompt. Later turns keep those definitions; omit `tools` to inherit them.
Return one result per call, with matching `tool_call_id` values if supplied.
Ergo starts a new assistant turn on every request and relies on the model's
message boundaries. The session returns HTTP 400 for `continue_final_message=true`,
`ignore_eos=true`, custom `stop` or `stop_regex`, and `stop_token_ids` other
than the model's message end or EOS.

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

The GPU check runs four rollout steps, or three on session server v1:

- **Spec rollout.** After a tool call, it appends each role the family can
  append; after a reply to a prompt that asks for no tool (sent with
  `tool_choice: "none"` as a guard when the family supports it), it appends a `tool` message. Each gets the
  status the continuation roles decide, 200 or 400. It also rolls back twice,
  appends a `system` message and injects `assistant` messages where the family
  accepts them. Accepted turns must show no special-token or non-assistant
  mismatch; assistant text is not checked. Some steps need the model to call
  the tool or to stop calling it; a sample whose model does not stops there,
  and the run fails when too many spec sessions stop early
  (`UNFINISHED_RATIO_THRESHOLD`).
- **Truncate rollout.** It generates one reply in full, regenerates it with
  `max_tokens` so that it stops inside its reasoning, a tool call or its
  answer, and continues the cut turn. In a run that continues truncated turns
  the continuation must succeed, the next prompt must close the cut turn with
  the family's closer, and every one of the three places must be covered;
  otherwise the continuation must get HTTP 409. A sample whose reply has
  nothing to cut there stops early and counts toward the same ratio.
- **Compaction rollout.** Session server v2 only, because v1 refuses to go back
  more than one turn. It summarizes the conversation and continues from the
  summary, twice, with the sequence of requests Harbor's Terminus 2 sends: a
  summary, questions from an empty context, answers in the old conversation, and
  a new conversation that starts from them. The first time it replays the summary
  without its reasoning, as Terminus 2 does. The second time it replays the
  summary in full and first drops the last turn, as a harness does after a
  context overflow. The server must put every reply under the right tree node,
  and the session's samples must train each reply exactly once. A model that
  replies without text where a step needs it counts toward the same ratio.
- **Normal rollout.** It answers a tool call with `tool` messages and an answer
  with the next `user` question, the two continuations agents send most. Its
  mismatch rates are the ones CI tracks across runs.

Pass `--no-session-verify-spec-trajectory` to run the normal rollout alone.

### Choose replay matching

Some agent harnesses do not replay model messages verbatim: they may reserialize tool-call arguments, replace empty `arguments` with `"{}"`, or omit `reasoning_content` on the next request. Under the default matcher those replays count as divergence — v1 rolls back (or rejects), v2 branches a new lineage. If your harness deliberately strips `reasoning_content` to remove earlier thinking from context, keep comparing `reasoning_content` instead; see [Drop thinking between user turns](#drop-thinking-between-user-turns).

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

## Example

[`examples/swe-agent-harbor-docker`](https://github.com/radixark/miles/tree/main/examples/swe-agent-harbor-docker)
wires a multi-turn SWE agent, TITO session server, model-family registration,
reward, length limit, and environment teardown into production launchers.

## Drop thinking between user turns

TITO preserves sampled tokens **along each path** and matches messages **before**
rendering the prompt. To omit earlier reasoning on the next user turn — for
example, following
[Gemma 4's guidance](https://gemma.ai/get-started/prompt-formatting/#managing-thought-context-between-turns)
to keep reasoning across tool calls and drop it on a new user turn — you need
**both** an append-only template and harness-side stripping. Keeping a
cut-thinking template is not an equivalent alternative in TITO:

| Setup | What happens on the next user turn | Result |
|---|---|---|
| Cut-thinking template, harness keeps `reasoning_content` | Matcher hits the prior checkpoint, so Miles runs incremental suffix diff (`_tokenize_rendered_suffix`) with a dummy assistant that carries reasoning. Adding a `user` turn drops that reasoning, failing the prefix check with HTTP 500 (and even without suffix diff, the reused checkpoint still contains the old reasoning tokens). | Fails / keeps old thinking |
| Cut-thinking template, harness strips `reasoning_content` | Fails with the same HTTP 500 whenever the request attaches to a non-root checkpoint (for example, when an earlier turn had empty reasoning) and appends a `user` message. | Unsafe, need users' double check |
| **Append-only template, harness strips `reasoning_content`** | Tool continuations hit the prior checkpoint and reuse tokens; stripping nonempty `reasoning_content` on a new user turn forces v2 to branch or start a new root and render from scratch. Empty-reasoning continuations also remain valid. | Supported |

Requirements:

- **Session server v2 (`--use-session-server v2`).** v1 is linear with a
  one-step rollback limit: stripping reasoning after one assistant turn rolls
  back and discards that turn's training data, and stripping across a multi-step
  tool loop fails with HTTP 400.
- **A matcher that compares `reasoning_content`.** Use the default `strict` or
  `loose_tool_call`. Avoid `role_content_only` or any custom matcher that
  ignores `reasoning_content`, because it can reuse the old checkpoint even
  after the harness removes reasoning.
- **A configured reasoning parser.** Ensure `--sglang-reasoning-parser` is set
  (either explicitly or bound by `--tito-model`) so reasoning is parsed into
  `reasoning_content` rather than left inside `content`.
- **An append-only chat template** — either a registered `--tito-model` family
  (such as `gemma4`, whose bundled fixed template preserves supplied
  `reasoning_content` across turns) or a custom template verified with
  `verify_chat_template.py`. Note that some fixed templates (such as
  Qwen3/3.5/3.6/3.8 and Kimi K2.5) emit empty `<think>` tags when
  `reasoning_content` is omitted, while others (such as MiniMax, Inkling, Muse
  Spark, and Gemma 4) omit the block completely.

Call a helper like this only when a new user message arrives; during a tool
loop, append assistant messages and tool results unchanged:

```python
def start_user_turn(history, text):
    messages = [message.copy() for message in history]
    for message in messages:
        if message["role"] == "assistant":
            message.pop("reasoning_content", None)
    messages.append({"role": "user", "content": text})
    return messages
```

Each stripped user turn branches from the deepest matching checkpoint or opens a
new root, so one episode produces multiple leaf `Sample`s (up to one per user
turn). The default picker (`drop_same_prompt_retries`) keeps all of them; avoid
`drop_rolled_back_leaves`, which trims the earlier sibling leaf if the new turn
branches from an intermediate checkpoint. The default postprocessor
(`default_postprocess`) sets `loss_mask = 0` on shared ancestor completions in
later leaves so they are not trained twice, and assigns the episode reward to
every kept leaf. Because those leaves still share common prefixes, on the FSDP
backend you can pass `--trie-packing` (with `--qkv-format thd`,
`--use-dynamic-batch-size`, and `--max-tokens-per-gpu`) so the trainer computes
shared token prefixes once per micro-batch instead of once per leaf.
