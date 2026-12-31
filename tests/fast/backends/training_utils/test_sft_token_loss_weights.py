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


def test_token_loss_weights_roundtrips_convert_prepare_and_get_batch_for_megatron_and_torch_native(
    process_group, monkeypatch
):
    """token_loss_weights must survive convert_samples_to_train_data -> prepare_rollout_data -> get_batch."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    from miles.backends.training_utils.data.rollout import get_batch, prepare_rollout_data
    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
    from miles.utils.types import Sample

    make_parallel_state()
    args = make_args(
        loss_type="sft_loss",
        true_on_policy_mode=False,
        qkv_format="thd",
        data_pad_size_multiplier=1,
        calculate_per_token_loss=False,
        use_kl_loss=False,
        use_opd=False,
        use_rollout_logprobs=False,
        advantage_estimator="grpo",
        allgather_cp=False,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_global_dataset=False,
        use_dynamic_batch_size=False,
        micro_batch_size=1,
        global_batch_size=1,
        n_samples_per_prompt=1,
        rollout_batch_size=1,
        backend=SimpleNamespace(compress_ratios=[]),
    )
    sample = Sample(
        prompt="hi",
        tokens=[10, 11, 12, 13, 14],
        response_length=3,
        loss_mask=[1, 1, 1],
        token_loss_weights=[2.0, 0.0, 0.5],
        reward=1.0,
        status=Sample.Status.COMPLETED,
    )
    train_data = convert_samples_to_train_data(args, [sample])
    assert "token_loss_weights" in train_data

    monkeypatch.setattr("miles.backends.training_utils.data.rollout.current_platform.current_device", lambda: "cpu")
    prepared = prepare_rollout_data(args, train_data, sample_device="cpu")
    assert "token_loss_weights" in prepared
    torch.testing.assert_close(prepared["token_loss_weights"][0], torch.tensor([2.0, 0.0, 0.5], dtype=torch.float32))

    # Extract the exact key lists passed to get_batch in Megatron and torch-native actors so missing keys are caught.
    repo_root = Path(__file__).resolve().parents[4]
    for rel_path in (
        "miles/backends/megatron_utils/model.py",
        "miles/backends/training_utils/torch_native/actor.py",
    ):
        tree = ast.parse((repo_root / rel_path).read_text())
        key_lists = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "get_batch":
                if len(node.args) >= 2 and isinstance(node.args[1], ast.List):
                    keys = [elt.value for elt in node.args[1].elts if isinstance(elt, ast.Constant)]
                    key_lists.append(keys)
        assert key_lists, f"no get_batch call found in {rel_path}"
        assert any("token_loss_weights" in keys for keys in key_lists), f"token_loss_weights missing in {rel_path}"
        keys = next(k for k in key_lists if "token_loss_weights" in k)

        micro_batch = get_batch(iter([prepared]), keys, pad_size_multiplier=1, qkv_format="thd", allgather_cp=False)
        assert "token_loss_weights" in micro_batch
        torch.testing.assert_close(
            micro_batch["token_loss_weights"][0], torch.tensor([2.0, 0.0, 0.5], dtype=torch.float32)
        )
