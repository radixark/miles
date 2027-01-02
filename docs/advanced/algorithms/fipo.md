---
title: "Future-KL Influenced Policy Optimization (FIPO)"
description: "Weight each PPO update by discounted policy changes over the rest of its response, with controls for clipping and high importance ratios."
---

FIPO gives a token more influence when the current policy places more probability
on the continuation that followed it. The weight is detached, so the gradient
flows through the token's PPO loss alone.

## Enable FIPO

With the [Quick Start](/getting-started/quick-start) environment ready, run the
Qwen3-4B launcher with a 32-token half-life and one-sided influence clipping.
This example requests eight optimizer steps per rollout. After the first step,
the current policy can differ from the policy that scored the rollout. If the
two policies always match, every influence weight is one.

```bash
python scripts/run_qwen3_4b.py full-train \
  --extra-args "--loss-type fipo_loss --eps-clip-c 10 --use-dynamic-global-batch-size --dynamic-global-batch-steps 8"
```

Use `--fipo-clip-low 0.8` to also attenuate updates when the continuation
becomes less likely. Either influence bound and the safety threshold accept
`none` or `null` on the CLI and `null` in YAML. See
[AlgoConfig](https://github.com/radixark/miles/blob/main/miles/utils/args/configs/algo.py)
for the authoritative flags and defaults.

## How the weight is computed

In [FIPO, Eqs. (4)–(6)](https://arxiv.org/pdf/2603.19835#page=6), the signed
log-ratio accumulates from the current token through the end of its response.
Let $s_t$ be the current log-probability minus the old log-probability,
with non-finite differences replaced by zero. Miles uses $r_t=\exp(s_t)$
for threshold comparisons and bounds the estimator input to
$d_t=\operatorname{clip}(s_t,-20,20)$ for numerical stability.
The signed estimator `k1` uses $\Delta_t=d_t$. Miles also supports
$\Delta_t=d_t^2/2$ (`k2`) and $\Delta_t=\exp(-d_t)-1+d_t$ (`k3`).

$$
F_t = \sum_{j=t}^{L-1} \gamma^{j-t} m_j \Delta_j
    = m_t \Delta_t + \gamma F_{t+1}, \qquad F_L=0.
$$

Only tokens with positive loss mask participate. When dual clipping is configured,
$m_j$ also excludes $r_j$ above `--eps-clip-c`, unless
`--no-fipo-dual-clip-participation-mask` is set. Excluded positions still
advance time. A half-life of $\tau$ tokens gives $\gamma=2^{-1/\tau}$.
When $\gamma=0$, only the current token contributes. When $\gamma=1$, Miles
computes the undiscounted suffix with a reverse cumulative sum.

[Equation (7)](https://arxiv.org/pdf/2603.19835#page=8) clips the exponential
weight. Miles scales the signal by $\alpha$ and limits the exponent using
`--fipo-max-future-kl` and a ceiling determined by the output precision.
Within those numerical limits, the influence bounds $a,b$ give

$$
w_t = \operatorname{clip}(\exp(\alpha F_t),a,b), \qquad
\mathcal L_t = \operatorname{stopgrad}(w_t)\,\mathcal L_{\mathrm{PPO},t}.
$$

For negative advantages with $r_t$ above `--fipo-safety-threshold`, Miles
clamps the weight again to $[w_{\min}, 1]$, where `--fipo-safety-min-weight`
sets $w_{\min}$. With the example's lower bound of one, this resets the
weight to one as in the paper. With two-sided clipping it can preserve
attenuation. Setting `--fipo-alpha 0` recovers ordinary PPO when the
influence interval contains one.

## Packed responses and compatibility

Each response has its own right-to-left scan. A triangular matrix handles
distances within a block of width $C$ and a discounted carry connects blocks.
Work is $O(LC)$ per response, linear in length for fixed `--fipo-chunk-size`.
Context parallelism gathers the current scores, old scores and advantages in
one collective per nonempty response. Each rank then selects its zigzag slices
of the weights and statistics for either `thd` or `bshd`.

Use FIPO with GRPO, PPO or REINFORCE++. GSPO uses sequence-level ratios and
is incompatible. FIPO weights the dual-clipped PPO term before OPSM and TIS.
Reference KL loss and entropy keep their own coefficients. The
`fused_lm_head` scoring backend does not support FIPO.

## Training metrics

Miles reduces these metrics over the original loss mask before TIS rejection,
using the configured sample or token normalization.

| Metric | Meaning |
| --- | --- |
| `train/fipo_future_kl` | Discounted suffix signal before scaling |
| `train/fipo_influence_weight` | Final detached multiplier |
| `train/fipo_clipfrac` | Fraction outside the influence bounds before the safety cap |
| `train/fipo_safety_keep_ratio` | Fraction that did not trigger the safety cap |
| `train/fipo_participating_frac` | Fraction contributing to the suffix sum |
