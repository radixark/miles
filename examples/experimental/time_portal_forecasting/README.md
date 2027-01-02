# Forecasting with Time Portal

Multi-turn RL that teaches a model to forecast. Each episode gives the model a question whose answer is already known
and a moment before the answer came out. The model researches the question with the web as it was at that moment, then
gives a probability. The reward is one minus the squared error of that probability.

The past web comes from [Epochal's Time Portal](https://docs.epochal.com/): a search API and Linux sandboxes, both set
to a chosen instant. Without that gate the model would look the answer up instead of forecasting it.

## Files

| File | Role |
|---|---|
| `agent.py` | The episode: `web_search`, `bash` in the episode's own sandbox, then a `Probability: N%` line. |
| `time_portal.py` | Client for Time Portal search and sandboxes. |
| `reward.py` | Brier reward and the `forecast/*` rollout metrics. |
| `make_forecast_data.py` | Turns a question file into the prompt file. |
| `example_questions.jsonl` | Eight **made-up** questions with made-up outcomes, to check that everything runs. |
| `run_daisyrose_27b_forecasting.py` | Launcher for [DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B). |

## Run

The example runs on one node with eight H200 GPUs.

Put an Epochal API key in `~/.config/epochal/api_key`, or name another file in `EPOCHAL_API_KEY_FILE`. Check that your
agreement with Epochal allows training on its results; the
[default terms](https://epochal.com/legal/terms-of-service) do not.

```bash
python examples/experimental/time_portal_forecasting/run_daisyrose_27b_forecasting.py prepare
python examples/experimental/time_portal_forecasting/run_daisyrose_27b_forecasting.py train --num-rollout 2
```

Each step runs 64 episodes at once by default, so your Epochal plan must allow 64 sandboxes of 1 vCPU and 2 GiB.

## Use your own questions

The places, people and events in `example_questions.jsonl` do not exist, so a model cannot learn anything from them.
For a real run, pass `--questions` to `prepare` with a file of this form, one object per line:

```json
{"id": "q1", "as_of": "2026-09-01T12:00:00Z", "question": "Will ...?", "resolution": "Yes if ...", "outcome": 0}
```

- **`as_of` must be before the outcome was known.** The gate hides everything saved after it.
- **The outcome must be newer than the model's training data.** The gate covers the tools, not what the model remembers.
- **Split by time.** Test on questions asked after the last training question was resolved.

## Reward

| Answer | Reward |
|---|---|
| probability `p`, outcome `y` | `1 - (p - y)^2` |
| no `Probability: N%` line | 0, the same as being certain and wrong |

GRPO's division by the group's standard deviation is off. It magnifies tiny differences between forecasts that nearly
agree and pushes them towards 0% and 100%.

## Details

- **The model may read prediction-market odds.** They come from the question's moment, so they do not reveal the answer.
  The prompt says that odds are not always accurate and asks for research beyond them. Check a few traces: a model that
  only repeats the odds is not learning to forecast.
- **A reply that hits the token limit gets one more turn** to give its answer.
- **A sandbox that never starts drops its question** from the step. It is not scored 0.
- **Watch `forecast/confident_wrong_frac`.** Overconfidence shows there first. `forecast/answered_frac` should stay
  near 1.

## Status

This checks that the pipeline runs. It does not show that the model gets better at forecasting. Two steps with the
defaults and the made-up questions, on one node of eight H200s:

| | Step 0 | Step 1 |
|---|---|---|
| Episodes that gave a probability | 64 of 64 | 64 of 64 |
| Tool errors | 0 | 0 |
| `train/train_rollout_logprob_abs_diff` | 0.0155 | 0.0158 |
| Step time | 11.5 min | 9.5 min |

`rollout/raw_reward` was 0.50 at step 0. A reward near 0.5 and a high `forecast/confident_wrong_frac` are expected here:
the model finds no trace of the made-up places and mostly answers close to 0%, while half of the made-up outcomes are
Yes. For the same reason, this run does not show how the model uses real odds.
