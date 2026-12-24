"""`--get-mismatch-metrics` only reports mismatch metrics; it must not change the loss, even when
`--custom-tis-function-path` points at a built-in TIS function (port of THUDM/slime#2591)."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean
from miles.backends.training_utils.loss.hub.corrections import icepop_function, vanilla_tis_function
from miles.backends.training_utils.loss.hub.losses import policy_loss_function
from miles.utils.args.custom_function import CustomFunctionConfig

from .loss_test_utils import deep_clone, make_args, make_batch, make_inputs, make_parallel_state

BUILTINS = {
    "vanilla_tis_function": vanilla_tis_function,
    "icepop_function": icepop_function,
}
CORRECTIONS = "miles.backends.training_utils.loss.hub.corrections."


@pytest.fixture(scope="module")
def process_group(tmp_path_factory):
    if dist.is_initialized():
        yield
        return

    rendezvous = tmp_path_factory.mktemp("mismatch-metrics-loss") / "process-group"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("name", list(BUILTINS))
def test_builtin_tis_function_reweights_the_loss_only_with_use_tis(name):
    tis_func = BUILTINS[name]
    pg_loss = torch.tensor([1.0, 2.0, 3.0])
    kwargs = dict(
        pg_loss=pg_loss,
        train_log_probs=[torch.tensor([0.0, -1.0, -2.0])],
        rollout_log_probs=[torch.tensor([-0.5, -0.5, -0.5])],
        loss_masks=[torch.ones(3)],
    )

    metrics_only, _, metrics = tis_func(make_args(use_tis=False), **kwargs)
    weighted, _, weighted_metrics = tis_func(make_args(use_tis=True), **kwargs)

    assert torch.equal(metrics_only, pg_loss)
    assert not torch.equal(weighted, pg_loss)
    assert metrics.keys() == weighted_metrics.keys() == {"tis", "tis_clipfrac", "tis_abs"}
    for key in metrics:
        assert torch.equal(metrics[key], weighted_metrics[key])


@pytest.mark.parametrize("name", list(BUILTINS))
@pytest.mark.parametrize("use_rollout_logprobs", [False, True])
def test_mismatch_metrics_leave_policy_loss_and_gradient_unchanged(process_group, name, use_rollout_logprobs):
    """The loss with --get-mismatch-metrics (no --use-tis) equals the loss without it.

    use_rollout_logprobs=True is the mode where startup forbids --use-tis; TIS weights must not come back here.
    """
    make_parallel_state()
    path = CustomFunctionConfig(path=CORRECTIONS + name)

    def run(**overrides):
        args = make_args(advantage_estimator="grpo", use_rollout_logprobs=use_rollout_logprobs, **overrides)
        inputs = make_inputs(seed=11, batch_size=2, prompt_lens=[6, 9], response_lens=[7, 5], vocab_size=32, args=args)
        batch = make_batch(inputs, "policy_loss")
        logits = deep_clone(inputs["policy_logits"]).requires_grad_(True)
        reducer = get_sum_of_sample_mean(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["loss_masks"],
            args.backend.calculate_per_token_loss,
            args.qkv_format,
            batch.get("max_seq_lens"),
        )
        loss, reported = policy_loss_function(args, batch, logits, reducer)
        loss.backward()
        return loss.detach(), logits.grad.clone(), reported

    base_loss, base_grad, base_reported = run()
    loss, grad, reported = run(get_mismatch_metrics=True, custom_tis_function_path=path)
    tis_loss, _, _ = run(get_mismatch_metrics=True, custom_tis_function_path=path, use_tis=True)

    torch.testing.assert_close(loss, base_loss, rtol=0, atol=0)
    torch.testing.assert_close(grad, base_grad, rtol=0, atol=0)
    torch.testing.assert_close(reported["pg_loss"], base_reported["pg_loss"], rtol=0, atol=0)
    assert {"tis", "tis_clipfrac", "tis_abs", "ois"} <= reported.keys()
    assert reported["tis_clipfrac"] > 0
    # The same weights do change the loss once --use-tis is on.
    assert not torch.equal(tis_loss, base_loss)
