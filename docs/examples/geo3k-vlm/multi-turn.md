---
title: "VLM Multi-Turn (geo3k dataset)"
description: "The same dataset over multiple turns, with the model cropping images through an interactive environment."
# Generated from examples/geo3k_vlm/multi_turn/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Training VLM on [geo3k dataset](https://huggingface.co/datasets/hiyouga/geometry3k) with multi-turn reasoning with interactive environment feedback, using GRPO. For the dataset, we used the [processed version](https://huggingface.co/datasets/VeraIsHere/geo3k_imgurl_processed).

Use the CUDA 13 Miles image from the [installation guide](/getting-started/installation) and keep its bundled cuDNN version.

The multi-turn rollout is implemented through a [custom generate function](https://github.com/radixark/miles/blob/main/examples/geo3k_vlm/multi_turn/rollout.py), overriding the original generate function.

With `--multimodal-token-space-processing` and `--sglang-enable-token-space-processor`, each request sends the earlier turns as SGLang already expanded them and the newest turn with one placeholder per image, which SGLang expands; this needs an SGLang build with the token-space processor, and `--shared-media-dir` (a directory every SGLang engine and trainer rank mounts) because geo3k stores its images as base64 data URLs.

In terms of the environment interaction, this example initializes a [custom interactive environment](https://github.com/radixark/miles/blob/main/examples/geo3k_vlm/multi_turn/env_geo3k.py) with the APIs below.

<Accordion title="Environment API (geo3k)">

- `build_env(sample: Sample | None = None, args: Any | None = None, **_) -> Geo3kEnv`: constructs the env.
- `reset() -> tuple[dict, dict]`: clears internal state.
- `step(response_text: str) -> tuple[dict, bool, dict]`: parses the actor's response text and update the state. Return new observation, a flag that marks whether the task is done, and step_info.
- `format_observation(observation: dict) -> dict`: converts an env observation into a chat message.

</Accordion>

<br />

The reward model is the default math RM. 

![VLM multi-turn geo3k reward](https://raw.githubusercontent.com/radixark/miles/main/examples/geo3k_vlm/multi_turn/geo3k_vlm_multi_turn_reward.png)
![Rollout megatron](https://raw.githubusercontent.com/radixark/miles/main/examples/geo3k_vlm/multi_turn/rollout_experiment_result_megatron.png)

## Reproduce
```bash
# 1) Set environment variable
export WANDB_API_KEY=...
export MILES_SCRIPT_MODEL_NAME=Qwen3-VL-2B-Instruct
export MILES_SCRIPT_NUM_GPUS=4
export MILES_SCRIPT_TRAIN_BACKEND=megatron

# 2) Download the dataset
hf download --repo-type dataset VeraIsHere/geo3k_imgurl_processed --local-dir /root/datasets/geo3k_imgurl_processed

# 3) Run the script:
cd /root/miles
python examples/geo3k_vlm/multi_turn/run_geo3k_vlm_multi_turn.py
```

## Qwen3.5-35B-A3B in token space

`run_geo3k_vlm_multi_turn_token_space.py` runs the same three-turn task on the plugin Qwen3.5 text model with its
frozen vision tower. SGLang expands each turn's image placeholders in token space, runs the vision tower
unsharded (`--sglang-mm-enable-dp-encoder`) and caches the per-image features on disk; every trainer rank rebuilds
the same tensors from the shared image files in the background. Routing replay (R3) records each turn's own rows,
so the trainer replays the experts the engine chose for every turn of the conversation.

```bash
python examples/geo3k_vlm/multi_turn/run_geo3k_vlm_multi_turn_token_space.py
```

![rollout/raw_reward_unfiltered](https://raw.githubusercontent.com/radixark/miles/main/examples/geo3k_vlm/multi_turn/geo3k_qwen3_5_35b_a3b_reward.png)

## Session Server rollout (token space)

For new token-space multi-turn VLM recipes, [`session_rollout.py`](https://github.com/radixark/miles/blob/main/examples/geo3k_vlm/multi_turn/session_rollout.py) drives `env_geo3k` over OpenAI `/v1/chat/completions` through Miles's TITO session server (`--use-session-server v2`) instead of a custom `/generate` loop. The session server renders the chat template from message dicts, preserves expanded media checkpoints across turns, budgets each turn's reply with `--session-fit-max-seq-len` (with final `--max-seq-len` truncation enforced at collection after image placeholder expansion), and records incremental routing replay (R3).

To wire a token-space launcher onto `session_rollout.py`, omit `--apply-chat-template` and pass:

```bash
--use-session-server v2 \
--session-fit-max-seq-len \
--tito-model <family> \
--max-seq-len 4096 \
--rollout-max-response-len 4096 \
--multimodal-token-space-processing \
--sglang-enable-token-space-processor \
--shared-media-dir <shared_dir> \
--custom-generate-function-path examples.geo3k_vlm.multi_turn.session_rollout.generate \
--custom-agent-function-path examples.geo3k_vlm.multi_turn.session_rollout.run_agent \
--custom-agent-function-mode inline \
--max-turns 3 \
--rollout-interaction-env-path examples.geo3k_vlm.multi_turn.env_geo3k
```

This requires an SGLang build with the token-space processor and `--shared-media-dir` mounted by every SGLang engine and trainer rank (or `--inline-media` without a shared directory). Existing Qwen launchers above remain on `rollout.py`.

For DeepSeek-V4.1 in token space, [`run_geo3k_deepseek_v4_1_multi_turn.py`](https://github.com/radixark/miles/blob/main/examples/geo3k_vlm/multi_turn/run_geo3k_deepseek_v4_1_multi_turn.py) packages the colocated BF16 LoRA recipe (`rank=16`, `alpha=32`, `lr=3e-5`, `batch=32x8=256`, `--max-seq-len 6144 --session-fit-max-seq-len`, `--tito-model deepseekv41`, R3, deterministic mode) on top of `session_rollout.py`:

```bash
python examples/geo3k_vlm/multi_turn/run_geo3k_deepseek_v4_1_multi_turn.py \
  --hf-checkpoint /root/models/DeepSeek-V4.1-bf16-mm
```

Over 50 steps on 8× B300, `rollout/raw_reward` rises from 0.842 to 0.929 (5-step means) while `rollout/truncated_ratio` drops from 31.2% to 1.0% and trainer-vs-rollout mismatch stays bounded (`train/train_rollout_logprob_abs_diff` 0.011–0.027 nats, `train/train_rollout_kl` 0.0010–0.0021, zero R3 retracted turns and zero non-assistant TITO mismatches):

![DeepSeek-V4.1 geo3k multi-turn reward and trainer-vs-rollout policy mismatch over 50 steps](https://raw.githubusercontent.com/radixark/miles/main/examples/geo3k_vlm/multi_turn/geo3k_deepseek_v4_1_reward.png)

### Qwen4-35B-A3B

[`run_geo3k_qwen4_multi_turn.py`](https://github.com/radixark/miles/blob/main/examples/geo3k_vlm/multi_turn/run_geo3k_qwen4_multi_turn.py) runs packed GRPO with a frozen vision tower on one eight-GPU node. Four GPUs train the language model with two sequences per THD microbatch and four GPUs serve rollouts. Use Miles with native `--tito-model qwen4` support, FlashQLA and an SGLang build with the Qwen4 reasoning and tool parsers.

```bash
python examples/geo3k_vlm/multi_turn/run_geo3k_qwen4_multi_turn.py --num-rollout 10
```

The launcher downloads Qwen4 and Geo3K, converts the model to Megatron format and starts training. Use `--skip-prepare` to reuse the data and both checkpoints, or `--dry-run` to inspect the training flags without starting Ray. Keep `--output-dir` visible to both trainers and rollout engines for session media.

In a 10-step run on 8× B300, all 160 sessions (265 turns) passed the TITO comparison. Mean `rollout/raw_reward` was 0.81875, mean `train/train_rollout_logprob_abs_diff` was 0.02269 and mean `train/train_rollout_kl` was 0.00407.

## What each file does
- `examples/geo3k_vlm/multi_turn/run_geo3k_vlm_multi_turn.py`: downloads model, sets training/rollout args, and launches the run.
- `examples/geo3k_vlm/multi_turn/run_geo3k_vlm_multi_turn_token_space.py`: the same run for Qwen3.5-35B-A3B in token space.
- `examples/geo3k_vlm/multi_turn/run_geo3k_deepseek_v4_1_multi_turn.py`: launches DeepSeek-V4.1 multi-turn geo3k LoRA RL in token space through Miles Session Server v2 (`--tito-model deepseekv41`).
- `examples/geo3k_vlm/multi_turn/run_geo3k_qwen4_multi_turn.py`: launches the [Qwen4-35B-A3B recipe](#qwen4-35b-a3b).
- `examples/geo3k_vlm/multi_turn/geo3k_vlm_multi_turn_config.yaml`: specifies `max_turns` and `rollout_interaction_env_path` for the multi-turn rollout.
- `examples/geo3k_vlm/multi_turn/session_rollout.py`: TITO session-server generate wrapper and OpenAI chat agent bridging `env_geo3k` onto `/v1/chat/completions` in token space.
- `examples/geo3k_vlm/multi_turn/rollout.py`: custom multi-turn rollout that calls SGLang for token generation, builds loss masks/log_probs, enforces max_turns, and early-stops on max_new_tokens.
- `examples/geo3k_vlm/multi_turn/env_geo3k.py`: geo3k tool-calling env that parses &lt;tool_call>\{...\}&lt;/tool_call>, scores math answers, and returns tool feedback per turn.
