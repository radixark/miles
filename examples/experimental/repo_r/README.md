# REPO-R with a fixed coefficient

Add these flags to a GRPO launch from the Miles checkout.

```bash
--advantage-estimator grpo \
--loss-type custom_loss \
--custom-loss-function-path examples.experimental.repo_r.repo_r_loss.repo_r_loss_function \
--repo-r-zeta 0.01
```

[REPO-R](https://arxiv.org/abs/2603.11682) rescales each token's advantage
before PPO clipping. Following Appendix D.2, the scale is
`max(0, 1 - zeta * sign(advantage) * logp)`, where `logp` is the detached
current-policy log probability of the sampled token. For positive `zeta`,
this increases the reward for rare correct actions and reduces the penalty
for rare incorrect actions. Existing PPO clipping, mask, weighting and
reduction settings apply.

Use `--repo-r-zeta 0` for the matched PPO baseline. The plugin accepts
coefficients between `-0.05` and `0.05`. It keeps the coefficient fixed
throughout training. To compare runs, keep the launch settings and seeds
identical and report training entropy and held-out reward.
