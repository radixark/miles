import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state

from miles.backends.training_utils.loss.hub.losses import sft_loss_function

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["algorithm"])


@pytest.fixture(scope="module")
def process_group(tmp_path_factory):
    if dist.is_initialized():
        yield
        return

    rendezvous = tmp_path_factory.mktemp("sft-token-loss-weights") / "process-group"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _batch(token_loss_weights=None):
    batch = {
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4, 5])],
        "total_lengths": [5],
        "response_lengths": [3],
    }
    if token_loss_weights is not None:
        batch["token_loss_weights"] = [torch.tensor(token_loss_weights)]
    return batch


def test_token_loss_weights_scale_each_token_nll(process_group):
    make_parallel_state()
    args = make_args(loss_type="sft_loss", true_on_policy_mode=False)
    torch.manual_seed(0)
    logits = torch.randn(1, 5, 8)

    per_token = []
    for position in range(3):
        weights = [0.0, 0.0, 0.0]
        weights[position] = 1.0
        loss, _ = sft_loss_function(args, _batch(weights), logits, sum_of_sample_mean=torch.sum)
        per_token.append(loss)
    unweighted, _ = sft_loss_function(args, _batch(), logits, sum_of_sample_mean=torch.sum)
    weighted, _ = sft_loss_function(args, _batch([2.0, 0.0, 0.5]), logits, sum_of_sample_mean=torch.sum)

    torch.testing.assert_close(sum(per_token), unweighted)
    torch.testing.assert_close(weighted, 2.0 * per_token[0] + 0.5 * per_token[2])
