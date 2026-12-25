"""Check packed NemotronH log-probs and gradients with native Mamba2 kernels and FA2."""

from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHConfig, NemotronHForCausalLM

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.training_utils.data import context_parallel, rollout

# Initial upper bound including Triton compilation. Replace with the measured H200 runtime.
register_cuda_ci(est_time=600, suite="stage-b-2-gpu-h200", num_gpus=1, labels=["fsdp"], hardware=["hopper"])


def _model():
    # Keep the Mamba head width, state size and chunk length of Nemotron-3-Nano-4B.
    config = NemotronHConfig(
        vocab_size=512,
        hidden_size=320,
        intermediate_size=640,
        layers_block_type=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mamba_num_heads=8,
        mamba_head_dim=80,
        n_groups=2,
        conv_kernel=4,
        ssm_state_size=128,
        chunk_size=256,
        use_cache=False,
    )
    return NemotronHForCausalLM._from_config(
        config, attn_implementation="flash_attention_2", dtype=torch.bfloat16
    ).cuda()


def _inputs(actor, docs):
    lengths = [doc.numel() for doc in docs]
    data = dict(
        tokens=docs,
        total_lengths=lengths,
        response_lengths=[n - 1 for n in lengths],
        loss_masks=[torch.ones_like(doc[1:], dtype=torch.int) for doc in docs],
    )
    batch = rollout.get_batch(
        rollout.DataIterator(data, micro_batch_size=len(docs)), list(data), qkv_format="thd", get_position_ids=True
    )
    return actor._get_model_inputs_args(batch)


def _measure(model, inputs, start, target):
    """Only the last document contributes to the loss. Exclude the boundary and padding predictions."""
    model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(model.training):
        logits = model(**inputs).logits[0, start : start + target.numel() - 1].float()
        logp = logits.log_softmax(-1).gather(-1, target[1:, None]).flatten()
        stats = {"logp": logp.detach()}
        if model.training:
            (-logp.mean()).backward()
            mixer = model.model.layers[0].mixer
            stats["projection"] = mixer.in_proj.weight.grad.float().clone()
            stats["conv"] = mixer.conv1d.weight.grad.float().clone()
    return stats


@pytest.mark.parametrize("training", [False, True], ids=["ref", "actor_checkpointed"])
def test_packed_nemotron_h_isolates_the_last_document(monkeypatch, training):
    state = SimpleNamespace(cp=SimpleNamespace(rank=0, size=1), tp=SimpleNamespace(rank=0, size=1))
    monkeypatch.setattr(rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)
    torch.manual_seed(471)
    model = _model().train(training)
    actor = object.__new__(FSDPTrainRayActor)
    actor.arch_adapter = resolve_arch_adapter(model.config)
    actor.arch_adapter.patch_model(model, None)
    if training:
        model.gradient_checkpointing_enable()

    target = torch.randint(1, 512, (97,), device="cuda")
    solo = _measure(model, {"input_ids": target[None], "use_cache": False}, 0, target)
    for length in (255, 256, 257):
        prefix = torch.randint(1, 512, (length,), device="cuda")
        inputs = _inputs(actor, [prefix, target])
        packed = _measure(model, inputs, length, target)
        # Hold attention boundaries fixed and remove only Mamba's document IDs.
        control = _measure(model, {k: v for k, v in inputs.items() if k != "seq_idx"}, length, target)
        for name, reference in solo.items():
            error = (packed[name] - reference).norm()
            leak = (control[name] - reference).norm()
            print(f"{training=} {length=} {name=} L2 error {error.item()} without seq_idx {leak.item()}")
            # BF16 scan order differs across chunk offsets. Demand a clear improvement over the leaking row.
            assert torch.isfinite(leak) and error < 0.5 * leak, (name, length, error, leak)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
