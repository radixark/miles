"""Compare the full-model Megatron training forward/backward on one GPU and a local HF checkpoint.

torchrun --standalone --nproc-per-node=1 tests/manual/bench_score_centering_lm_head.py /models/Qwen3-4B --tokens 4096

Replays one fixed teacher-forced sequence and its filtered top-k support. No optimizer or rollout is timed.
"""

import argparse
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state
from tests.fast.fixtures.score_centering_fixtures import _args
from transformers import AutoTokenizer

from miles.backends.megatron_utils.lm_head import lm_head_forward_kwargs
from miles.backends.training_utils.loss.hub.score_centering_loss import score_centering_loss_function
from miles.utils.megatron_bridge_utils import load_auto_bridge


def _load_model(checkpoint):
    bridge = load_auto_bridge(checkpoint)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.params_dtype = torch.bfloat16
    provider.bf16 = True
    provider.gradient_accumulation_fusion = False  # standalone module without Megatron DDP's main_grad buffers
    provider.hidden_dropout = provider.attention_dropout = 0.0
    provider._pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    provider.finalize()
    model = provider.provide().to("cuda", dtype=torch.bfloat16)
    bridge.load_hf_weights([model])
    model.train()
    model.role = "actor"
    return model, provider.vocab_size


@torch.no_grad()
def _make_replay(opts, model, vocab):
    tokenizer = AutoTokenizer.from_pretrained(opts.checkpoint)
    text = (Path(opts.checkpoint) / "README.md").read_text()
    pattern = tokenizer.encode(text, add_special_tokens=False)
    tokens = torch.tensor((pattern * (opts.tokens // len(pattern) + 1))[: opts.tokens], device="cuda")
    positions = torch.arange(opts.tokens, device="cuda").unsqueeze(0)
    inputs = dict(input_ids=tokens.unsqueeze(0), position_ids=positions, attention_mask=None)
    logits = model(**inputs)[0, :-1, :vocab]
    values, support = logits.topk(opts.support)
    del logits
    # A fixed behavior distribution different from the trainer. Train only on in-support targets.
    log_q = (values.float() / 1.15).log_softmax(-1)
    matches = support == tokens[1:, None]
    active = matches.any(-1)
    rollout_logp = log_q.gather(1, matches.long().argmax(-1, keepdim=True)).squeeze(1)
    advantages = active.float()  # one sequence from a group with positive advantage
    batch = {
        "unconcat_tokens": [tokens],
        "total_lengths": [len(tokens)],
        "response_lengths": [len(active)],
        "loss_masks": [active],
        "rollout_log_probs": [rollout_logp],
        "advantages": [advantages],
        "rollout_topk_token_ids": [support.cpu()],
        "rollout_topk_log_probs": [log_q.cpu()],
    }
    args = _args(
        vocab_size=vocab,
        use_sampling_support_replay=True,
        rollout_temperature=1.0,
        rollout_top_logprobs_num=opts.support,
        log_probs_chunk_size=-1,
    )

    return inputs, batch, args


def _step(backend, *, model, inputs, batch, args, loss_ready=None):
    active = batch["loss_masks"][0]
    model.zero_grad(set_to_none=True)
    use_head = backend in ("fused_lm_head", "fp32_reference")
    kwargs, head = lm_head_forward_kwargs(
        SimpleNamespace(log_probs_backend="fused_lm_head" if use_head else "torch"), [model]
    )
    output = model(**inputs, **kwargs)
    if backend == "fp32_reference":
        # Round the FP32 projection to the model's output dtype. Keep GEMM accumulation fp32 in both directions.
        weight = head.output_weight if head.output_weight is not None else head.output_layer.weight
        output = torch.nn.functional.linear(output.float(), weight.float()).to(output.dtype)
        if head.scale_logits is not None:
            output = head.scale_logits(output)
        head = None
    data = batch if head is None else dict(batch, lm_head=head)
    loss, _ = score_centering_loss_function(args, data, output, lambda x: (x * active).sum() / active.sum())
    if loss_ready is not None:
        loss_ready.record()
    loss.backward()
    return loss.detach()


def _snapshot(model):
    return {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}


def _compare(model, reference):
    min_cos, max_rel = 1.0, 0.0
    worst = ""
    diff_sq = ref_sq = 0.0
    compared = set()
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        compared.add(name)
        ref = reference[name].to(device=param.device, dtype=torch.float32).flatten()
        actual = param.grad.float().flatten()
        norm = ref.norm().item()
        if norm:
            delta = (actual - ref).norm().item()
            relative = delta / norm
            diff_sq += delta**2
            ref_sq += norm**2
            if relative > max_rel:
                worst = name
            cosine = torch.nn.functional.cosine_similarity(actual, ref, dim=0).item()
            min_cos, max_rel = min(cosine, min_cos), max(relative, max_rel)
        else:
            assert not actual.count_nonzero(), name
    assert compared == reference.keys() and compared
    print(
        f"params={len(compared)} min_cos={min_cos:.7f} max_rel={max_rel:.7f} "
        f"max_rel_param={worst} global_rel={(diff_sq/ref_sq)**0.5:.7f}",
        flush=True,
    )
    return (diff_sq / ref_sq) ** 0.5


def _verify(opts, model, step, active):
    torch.backends.cuda.matmul.allow_tf32 = False
    gold_loss = step("fp32_reference")
    gold = _snapshot(model)
    dense_loss = step("torch")
    print("dense vs fp32 head", flush=True)
    dense_error = _compare(model, gold)
    dense = _snapshot(model)
    loss = step("fused_lm_head")
    print("selected vs fp32 head", flush=True)
    selected_error = _compare(model, gold)
    print("selected vs dense", flush=True)
    pair_error = _compare(model, dense)
    print(
        f"tokens={opts.tokens} active={active.sum().item()} support={opts.support} "
        f"dense_loss={dense_loss.item():.8g} selected_loss={loss.item():.8g} fp32_head_loss={gold_loss.item():.8g}",
        flush=True,
    )
    torch.testing.assert_close(loss, dense_loss, rtol=0.005, atol=0.0005)
    # Compare the BF16 implementation against the measured BF16 dense baseline's error on the same graph.
    assert selected_error <= max(0.002, 1.5 * dense_error) and pair_error < 0.02


def _measure(opts, model, step):
    times = {"torch": [], "fused_lm_head": []}
    peaks = {key: [] for key in times}
    head_forward = {key: [] for key in times}
    head_backward = {key: [] for key in times}
    hidden_ready, loss_ready, hidden_grad_ready = (torch.cuda.Event(enable_timing=True) for _ in range(3))

    def mark_decoder_output(module, inputs, hidden):
        # Bound the head and the SC objective inside the same full-model step as the wall-time measurement.
        hidden_ready.record()
        hidden.register_hook(lambda grad: hidden_grad_ready.record())

    hook = model.decoder.register_forward_hook(mark_decoder_output)
    for i in range(opts.warmup + opts.iterations):
        for backend in list(times) if i % 2 == 0 else reversed(times):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            step(backend, loss_ready=loss_ready)
            end.record()
            torch.cuda.synchronize()
            if i >= opts.warmup:
                times[backend].append(start.elapsed_time(end))
                peaks[backend].append(torch.cuda.max_memory_allocated() / 2**30)
                head_forward[backend].append(hidden_ready.elapsed_time(loss_ready))
                head_backward[backend].append(loss_ready.elapsed_time(hidden_grad_ready))
    hook.remove()
    for backend in times:
        print(
            f"{backend}: median_ms={statistics.median(times[backend]):.2f} peak_GiB={max(peaks[backend]):.2f} "
            f"head_and_loss_fwd_ms={statistics.median(head_forward[backend]):.2f} "
            f"head_and_loss_bwd_ms={statistics.median(head_backward[backend]):.2f} "
            f"timings_ms={[round(t, 2) for t in times[backend]]}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--support", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    opts = parser.parse_args()
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 1
    torch.cuda.set_device(0)
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(42)
    make_parallel_state()
    model, vocab = _load_model(opts.checkpoint)
    inputs, batch, args = _make_replay(opts, model, vocab)
    step = partial(_step, model=model, inputs=inputs, batch=batch, args=args)
    _verify(opts, model, step, batch["loss_masks"][0])
    _measure(opts, model, step)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
