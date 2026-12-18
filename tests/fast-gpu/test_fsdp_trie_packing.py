"""A trie-packed micro-batch must score every sample as if it ran alone, on the real flash-attn kernels, and train
on gradients as accurate as standard packing's.

The CPU tests check the layout against a plain-PyTorch reference; this runs the FSDP actor's own input
builder and logits path on tiny models with the real kernels:

- Qwen3 with and without a sliding-window layer: full attention on FA4's masked kernel, sliding windows
  on flash-attn
- Qwen3.5's GatedDeltaNet layers on causal_conv1d and fla
- Qwen3-VL with images and a video, its vision tower on flash-attn
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=500, suite="stage-b-2-gpu-h200", labels=["fsdp"], hardware=["hopper"], num_gpus=1)

import contextlib
import functools
import inspect
import random
import sys
from statistics import geometric_mean
from types import SimpleNamespace

import pytest
import torch
from causal_conv1d import causal_conv1d_fn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from tests.fast.backends.fsdp_utils.test_trie_attention import random_trie_layout
from tests.fast.backends.fsdp_utils.test_trie_packing_hf import _tiny_vl_model, _vl_samples
from tests.fast.backends.training_utils.reference_trie_attention import reference_trie_attention
from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig, Qwen3Config, Qwen3NextConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM
from triton.runtime.autotuner import Autotuner

from miles.backends.fsdp_utils import actor as fsdp_actor
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.fsdp_utils.adaptations.trie_attention import (
    _FORWARD_KEY_TILES,
    _KEY_TILES,
    FLASH_ATTN_MODULES,
    SLIDING_WINDOW_START_MULTIPLE,
    TrieAttentionArgs,
    register_trie_attention,
    trie_attention_forward,
    trie_attn_implementation,
)
from miles.backends.fsdp_utils.adaptations.trie_gather import gather_rows, trie_chains
from miles.backends.fsdp_utils.adaptations.trie_linear_attention import (
    DELTA_RULE_CHUNK,
    TrieLinearSchedule,
    _delta_rule_kernel,
    _levels,
    install_trie_linear_attention,
    trie_causal_conv1d,
    trie_chunk_gated_delta_rule,
)
from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.data import rollout as data_utils
from miles.backends.training_utils.data.token_space_media_process import resolved_multimodal_train_inputs
from miles.backends.training_utils.data.trie_batch import trie_sample_fields
from miles.backends.training_utils.data.trie_packing import build_trie_layout
from miles.utils.trie_packing import pack_trie_bins

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _fla_autotuners() -> list[Autotuner]:
    """The autotuned kernels of the fla modules loaded, each unwrapped from its heuristics."""
    tuners = {}
    for name, module in list(sys.modules.items()):
        if name.startswith("fla."):
            for value in list(vars(module).values()):
                for _ in range(4):  # a kernel's heuristics wrap its autotuner, which wraps its jit function
                    if isinstance(value, Autotuner) or not hasattr(value, "fn"):
                        break
                    value = value.fn
                if isinstance(value, Autotuner):
                    tuners[id(value)] = value
    return list(tuners.values())


@pytest.fixture(autouse=True, scope="module")
def _fla_kernels_on_one_config():
    """Each fla kernel on its first config. fla autotunes on first use, compiling and timing every candidate config,
    forward and backward, and again for each new key (its L2 norm's grows with a call's rows), which took most of
    this file's time. These tests check the trie's schedule, not fla's tuning."""
    with pytest.MonkeyPatch.context() as patch:
        for tuner in _fla_autotuners():
            patch.setattr(tuner, "configs", tuner.configs[:1])
        yield


_VOCAB = 512
_WINDOW = 24
# Trie and solo runs differ only by bf16 rounding (kernel launch shapes); a leak between samples or a wrong
# position moves the response log-probs by orders of magnitude more.
_LOG_PROB_ATOL = 2e-2
_GRAD_RTOL = 3e-2
# A GatedDeltaNet gate parameter (A_log, dt_bias) holds one value per head, so its gradient sums over every token of
# the row; summed in different orders, the trie's and the solo runs' land up to 3.1% apart (Qwen3.5-MoE; standard
# packing's 1.1%), though both are as far from fp64 (test_trie_row_gradients_are_as_accurate_as_standard_packing).
_GATE_GRAD_RTOL = 5e-2
# Trie and standard packing round differently, so on one batch either can land a few percent nearer fp64; over the
# eight batches trie's error is 1.01x standard packing's (geometric mean), and 1.12x when a shared row's gradient
# copies are summed in bf16.
_ACCURACY_RATIO = 1.05
# A shared token's dq, dk and dv are rounded to bf16 once in the trie, where one run computes them, and once per
# sample's copy in standard packing, before the copies are summed; that leaves the input gradients about 0.6% apart.
_DELTA_RULE_GRAD_RTOL = 2e-2
# fla autotunes its in-kernel L2 norm of q and k on each call's size, and some of its configurations round
# differently, so the trie's calls and standard packing's call can each pick one that moves a path's outputs: by at
# most 5.4e-4 in norm on these rows (grpo_large; only it and short_segment_chain have calls large enough to be tuned
# apart), where a segment run from a wrong state is off by far more. This file runs one config per kernel for speed
# (_fla_kernels_on_one_config); the check holds without that.
_DELTA_RULE_OUTPUT_RTOL = 5e-3


def _actor_for(model, *, trie_packing: bool):
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = SimpleNamespace(trie_packing=trie_packing)
    actor.arch_adapter = resolve_arch_adapter(model.config)
    return actor


def _samples(seed: int) -> dict:
    """Two prompts of three samples, a shared system prompt; prompts longer than the window plus flash-attn's
    128-key tile, so window gathers drop ancestors."""
    rng = random.Random(seed)
    system = [rng.randrange(1, _VOCAB) for _ in range(180)]
    tokens, total_lengths, response_lengths = [], [], []
    for _ in range(2):
        prompt = system + [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(10, 30))]
        for _ in range(3):
            response = [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(5, 20))]
            tokens.append(torch.tensor(prompt + response))
            total_lengths.append(len(prompt) + len(response))
            response_lengths.append(len(response))
    return {
        "tokens": tokens,
        # on the GPU, as the actor's rollout data is
        "loss_masks": [torch.ones(length, dtype=torch.int, device="cuda") for length in response_lengths],
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
    }


_MODELS = pytest.mark.parametrize(
    "kind",
    [
        "full",
        "sliding",
        "gated_deltanet",
        "qwen3_5_moe",
        "qwen3_next",
    ],
)


def _tiny_model(kind: str):
    """A tiny model of each ``_MODELS`` kind, in bf16 on the GPU:

    - full, sliding: Qwen3, with sliding-window attention on every other layer for ``sliding``
    - gated_deltanet: Qwen3.5, mixing GatedDeltaNet and attention layers
    - qwen3_5_moe, qwen3_next: the same mix, with every layer's MLP over experts and a shared expert; Qwen3-Next's
      attention gates its output and rotates part of each head
    """
    torch.manual_seed(0)
    common = dict(
        vocab_size=_VOCAB,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
    )
    if kind in ("gated_deltanet", "qwen3_5_moe", "qwen3_next"):
        hybrid = common | dict(
            layer_types=["linear_attention", "full_attention"] * 2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
        )
        # every token routed to every expert: in bf16 a router's 2nd and 3rd choices tie or sit 1e-3 apart, so any
        # two equivalent computations, the trie and each sample alone included, would route some tokens apart
        experts = dict(
            moe_intermediate_size=256, shared_expert_intermediate_size=256, num_experts=4, num_experts_per_tok=4
        )
        model_cls, config = {
            "gated_deltanet": (Qwen3_5ForCausalLM, lambda: Qwen3_5TextConfig(**hybrid)),
            "qwen3_5_moe": (Qwen3_5MoeForCausalLM, lambda: Qwen3_5MoeTextConfig(**experts, **hybrid)),
            "qwen3_next": (Qwen3NextForCausalLM, lambda: Qwen3NextConfig(**experts, **hybrid)),
        }[kind]
        model = model_cls._from_config(config(), attn_implementation="flash_attention_2", dtype=torch.bfloat16)
        install_trie_linear_attention(model)
        return model.cuda()
    sliding = kind == "sliding"
    config = Qwen3Config(
        sliding_window=_WINDOW if sliding else None,
        use_sliding_window=sliding,
        layer_types=["sliding_attention", "full_attention"] * 2 if sliding else ["full_attention"] * 4,
        **common,
    )
    model = Qwen3ForCausalLM._from_config(config, attn_implementation="flash_attention_2", dtype=torch.bfloat16)
    return model.cuda()


@pytest.fixture
def single_rank(monkeypatch):
    state = SimpleNamespace(cp=SimpleNamespace(rank=0, size=1), tp=SimpleNamespace(rank=0, size=1))
    monkeypatch.setattr(data_utils, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)


def _response_log_probs(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.float(), dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def _solo_log_probs(model, samples) -> list[torch.Tensor]:
    """Each sample alone, as standard (unpacked) training scores it, on the logical 1D positions FSDP passes."""
    model.set_attn_implementation("flash_attention_2")
    out = []
    for index, total in enumerate(samples["total_lengths"]):
        tokens, response = samples["tokens"][index].cuda(), samples["response_lengths"][index]
        positions = torch.arange(total, device="cuda")[None]
        media = (
            resolved_multimodal_train_inputs(samples["multimodal_train_inputs"])[index]
            if "multimodal_train_inputs" in samples
            else {}
        )
        inputs = {name: value.cuda() for name, value in media.items()}
        logits = model(
            input_ids=tokens[None],
            # a VL model would otherwise derive positions of its own from the media
            position_ids=positions,
            use_cache=False,
            **inputs,
        ).logits
        out.append(_response_log_probs(logits[0, total - response - 1 : total - 1], tokens[-response:]))
    return out


def _trie_log_probs(model, samples) -> list[torch.Tensor]:
    """The micro-batch as one trie row, through the actor's input builder and response-only logits."""
    register_trie_attention("flash_attention_2")
    model.set_attn_implementation(trie_attn_implementation(model.config, "flash_attention_2"))
    samples.update(trie_sample_fields(samples))  # as get_data_iterator does
    iterator = data_utils.DataIterator(samples, micro_batch_indices=[list(range(len(samples["tokens"])))])
    batch = data_utils.get_batch(iterator, list(samples), pad_multiplier=128, qkv_format="thd", trie_packing=True)
    layout = batch["trie_layout"]
    model_args = _actor_for(model, trie_packing=True)._get_model_inputs_args(batch)
    text_config = model.config.get_text_config()
    if "sliding_attention" in (getattr(text_config, "layer_types", None) or ()):
        window = model_args["miles_trie_attn_args"].window(text_config.sliding_window - 1)
        all_keys = trie_chains(layout.positions).key_index.numel()
        assert window.key_index.numel() < all_keys, "no window gather dropped an ancestor"
    logits = model(**model_args).logits[0]
    targets = torch.cat(
        [sample[-length:] for sample, length in zip(samples["tokens"], samples["response_lengths"], strict=True)]
    ).cuda()
    return list(_response_log_probs(logits, targets).split(samples["response_lengths"]))


@_MODELS
def test_trie_row_scores_each_sample_as_if_alone(single_rank, kind):
    model = _tiny_model(kind).eval()
    samples = _samples(0)
    with torch.no_grad():
        solo = _solo_log_probs(model, samples)
        trie = _trie_log_probs(model, samples)

    for got, want in zip(trie, solo, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=_LOG_PROB_ATOL)


@_MODELS
def test_fully_sharded_trie_row_scores_each_sample_as_if_alone(nccl_world, single_rank, kind):
    """Under FSDP2, as the actor trains: its input casting hands each wrapped layer a rebuilt copy of the trie
    row."""
    fsdp_args = SimpleNamespace(backend=SimpleNamespace(fp16=False))
    model = fsdp_actor.apply_fsdp2(_tiny_model(kind).eval(), args=fsdp_args)
    samples = _samples(0)
    with torch.no_grad():
        solo = _solo_log_probs(model, samples)
        trie = _trie_log_probs(model, samples)

    for got, want in zip(trie, solo, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=_LOG_PROB_ATOL)


@_MODELS
def test_trie_row_gradients_match_the_solo_sum(single_rank, kind):
    """A shared token's gradient sums over every sample that reads it, once."""
    model = _tiny_model(kind)
    samples = _samples(1)

    model.zero_grad()
    torch.stack([log_probs.sum() for log_probs in _solo_log_probs(model, samples)]).sum().backward()
    solo = {name: parameter.grad.float().clone() for name, parameter in model.named_parameters()}
    model.zero_grad()
    torch.stack([log_probs.sum() for log_probs in _trie_log_probs(model, samples)]).sum().backward()

    for name, parameter in model.named_parameters():
        error = (parameter.grad.float() - solo[name]).norm() / solo[name].norm().clamp(min=1e-12)
        bound = _GATE_GRAD_RTOL if name.endswith(("A_log", "dt_bias")) else _GRAD_RTOL
        assert error <= bound, f"{name}: relative gradient error {error:.3g}"


def _grpo_samples(seed: int) -> tuple[dict, list[float]]:
    """Four prompts of eight samples under a shared system prompt, short responses, and advantages that are
    zero-mean per prompt, as GRPO's are: a shared token's gradient is then a sum that nearly cancels."""
    rng = random.Random(seed)
    system = [rng.randrange(1, _VOCAB) for _ in range(200)]
    tokens, response_lengths, advantages = [], [], []
    for _ in range(4):
        prompt = system + [rng.randrange(1, _VOCAB) for _ in range(300)]
        group = torch.tensor([rng.gauss(0, 1) for _ in range(8)], dtype=torch.float64)
        advantages += ((group - group.mean()) / group.std()).tolist()
        for _ in range(8):
            response = [rng.randrange(1, _VOCAB) for _ in range(rng.randrange(10, 40))]
            tokens.append(torch.tensor(prompt + response))
            response_lengths.append(len(response))
    samples = {
        "tokens": tokens,
        # on the GPU, as the actor's rollout data is
        "loss_masks": [torch.ones(length, dtype=torch.int, device="cuda") for length in response_lengths],
        "total_lengths": [len(sample) for sample in tokens],
        "response_lengths": response_lengths,
    }
    return samples, advantages


def _grpo_loss(log_probs: list[torch.Tensor], advantages: list[float]) -> torch.Tensor:
    """GRPO's policy loss at ratio 1."""
    return sum(
        advantage * sample_log_probs.double().mean()
        for advantage, sample_log_probs in zip(advantages, log_probs, strict=True)
    ) / len(advantages)


@contextlib.contextmanager
def _plain_pytorch_kernels(model):
    """The model's modeling module on its plain-PyTorch functions, in place of any wrapper bound over them."""
    modeling = sys.modules[type(model).__module__]
    bound = {
        name: function
        for name, function in vars(modeling).items()
        if callable(function) and hasattr(function, "__wrapped__")
    }
    for name, function in bound.items():
        setattr(modeling, name, inspect.unwrap(function))
    try:
        yield
    finally:
        for name, function in bound.items():
            setattr(modeling, name, function)


def _fp64_gradients(model, samples, advantages) -> dict[str, torch.Tensor]:
    """The GRPO loss's gradient in fp64, each sample alone, from the model's weights: on eager attention and experts
    (grouped_mm takes no fp64) and the modeling module's plain-PyTorch functions.
    Its linear-attention kernels compute in fp32 inside, far below bf16's rounding.
    """
    reference = (
        type(model)
        ._from_config(model.config, attn_implementation="eager", experts_implementation="eager", dtype=torch.float64)
        .cuda()
    )
    reference.load_state_dict({name: value.double() for name, value in model.state_dict().items()})
    log_probs = []
    with _plain_pytorch_kernels(reference):
        for tokens, total, response in zip(
            samples["tokens"], samples["total_lengths"], samples["response_lengths"], strict=True
        ):
            tokens = tokens.cuda()
            logits = reference(input_ids=tokens[None], use_cache=False).logits[0, total - response - 1 : total - 1]
            log_probs.append(torch.log_softmax(logits, dim=-1).gather(-1, tokens[-response:, None]).squeeze(-1))
        _grpo_loss(log_probs, advantages).backward()
    return {name: parameter.grad for name, parameter in reference.named_parameters()}


def _packed_log_probs(model, samples) -> list[torch.Tensor]:
    """Standard packing: the micro-batch's samples back to back in one varlen row, response-only logits."""
    model.set_attn_implementation("flash_attention_2")
    iterator = data_utils.DataIterator(samples, micro_batch_indices=[list(range(len(samples["tokens"])))])
    batch = data_utils.get_batch(iterator, list(samples), pad_multiplier=128, qkv_format="thd", get_position_ids=True)
    starts = batch["cu_seqlens_host"][: len(samples["tokens"])]  # the row's padding follows as one more segment
    rows = torch.cat(
        [
            torch.arange(start + total - response - 1, start + total - 1)
            for start, total, response in zip(
                starts, samples["total_lengths"], samples["response_lengths"], strict=True
            )
        ]
    )
    model_args = _actor_for(model, trie_packing=False)._get_model_inputs_args(batch)
    logits = model(**model_args, logits_to_keep=rows.cuda()).logits[0]
    targets = torch.cat(
        [sample[-length:] for sample, length in zip(samples["tokens"], samples["response_lengths"], strict=True)]
    ).cuda()
    return list(_response_log_probs(logits, targets).split(samples["response_lengths"]))


def _relative_error(grads: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> float:
    difference = sum((grads[name].double() - want).square().sum() for name, want in reference.items())
    return (difference / sum(want.square().sum() for want in reference.values())).sqrt().item()


@_MODELS
def test_trie_row_gradients_are_as_accurate_as_standard_packing(nccl_world, single_rank, kind):
    """With fp32 master weights and bf16 compute, as the actor trains, a trie row's gradient is no further from an
    fp64 reference than standard packing's, over GRPO batches where shared tokens are read by many segments."""
    weights = _tiny_model(kind)
    fsdp_args = SimpleNamespace(backend=SimpleNamespace(fp16=False))
    model = fsdp_actor.apply_fsdp2(_tiny_model(kind).float(), args=fsdp_args)
    ratios = []
    for seed in range(8):
        samples, advantages = _grpo_samples(seed)
        reference = _fp64_gradients(weights, samples, advantages)
        errors = []
        for log_probs in (_packed_log_probs, _trie_log_probs):
            model.zero_grad(set_to_none=True)
            _grpo_loss(log_probs(model, samples), advantages).backward()
            errors.append(
                _relative_error(
                    {name: parameter.grad.full_tensor() for name, parameter in model.named_parameters()}, reference
                )
            )
        ratios.append(errors[1] / errors[0])

    assert geometric_mean(ratios) <= _ACCURACY_RATIO, f"trie / standard packing error per batch: {ratios}"


def test_images_merge_on_content_and_each_is_fed_once(single_rank):
    """Prompts differing only in their image stay apart, a shared image is fed to the vision tower once, and
    images and a video in responses land at their placeholders."""
    model = _tiny_vl_model().to("cuda", torch.bfloat16)
    # on the GPU ahead of the micro-batches, as prepare_rollout_data rebuilds them
    samples = _vl_samples(device="cuda")

    model.zero_grad()
    solo = torch.cat(_solo_log_probs(model, samples))
    solo.sum().backward()
    solo_grads = {
        name: parameter.grad.float().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    model.zero_grad()
    trie = torch.cat(_trie_log_probs(model, samples))
    trie.sum().backward()

    torch.testing.assert_close(trie, solo, rtol=0, atol=_LOG_PROB_ATOL)
    assert {name for name, parameter in model.named_parameters() if parameter.grad is not None} == set(solo_grads)
    for name, parameter in model.named_parameters():
        if name in solo_grads:
            error = (parameter.grad.float() - solo_grads[name]).norm() / solo_grads[name].norm().clamp(min=1e-12)
            assert error <= _GRAD_RTOL, f"{name}: relative gradient error {error:.3g}"


def test_gather_rows_sums_a_shared_rows_copies_in_fp32():
    """A row gathered by many segments gets one fp32 sum of its copies' gradients, rounded to bf16 once, where
    index_select's own backward rounds after every copy (CUDA's atomic bf16 adds) and lands far from the sum."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    source = torch.randn(4, 2, 64, device="cuda", generator=generator).bfloat16()
    rows = torch.tensor([0] * 2000 + [1, 2, 3], device="cuda")
    grad = torch.randn(len(rows), 2, 64, device="cuda", generator=generator).bfloat16()
    exact = torch.zeros(source.shape, dtype=torch.float64, device="cuda").index_add_(0, rows, grad.double())

    assert torch.equal(gather_rows(source, rows), source.index_select(0, rows))
    errors = {}
    for name, gather in (
        ("gather_rows", gather_rows),
        ("index_select", lambda leaf, rows: leaf.index_select(0, rows)),
    ):
        leaf = source.clone().requires_grad_()
        gather(leaf, rows).backward(grad)
        assert leaf.grad.dtype == torch.bfloat16
        errors[name] = ((leaf.grad.double() - exact).norm() / exact.norm()).item()
    # measured: gather_rows about 1.7e-3 (one bf16 rounding), index_select 28-40 times that
    assert errors["gather_rows"] < 2**-8, errors
    assert errors["index_select"] > 10 * errors["gather_rows"], errors


def _two_prompt_row():
    """Two prompts of three samples sharing a 180-token system prompt, padded to 128."""
    tokens = [sample.tolist() for sample in _samples(2)["tokens"]]
    (bin_trie,) = pack_trie_bins(tokens, max_bin_width=sum(len(sample) for sample in tokens))
    return build_trie_layout(bin_trie, pad_multiple=128)


# Rows for the kernels: GRPO-shaped ones, rows of random shape, and rows of unusual shape (one token, a fork at every
# token, many roots, samples sharing nothing) that put segment ends and tile edges everywhere.
_ROWS = {
    "two_prompts": _two_prompt_row,
    "grpo_large": lambda: random_trie_layout("grpo_large", pad_multiple=128),
    **{f"random_{seed}": functools.partial(random_trie_layout, seed) for seed in (3, 8, 17)},
    **{
        name: functools.partial(random_trie_layout, name)
        for name in ("one_token", "fork_at_every_token", "many_roots", "no_sharing")
    },
}


def _check_trie_attention(row, window, head_dim, value_head_dim, flash_attn_module, heads=4, kv_heads=2):
    """Outputs and gradients of trie attention over ``_ROWS[row]`` against the fp64 reference."""
    layout = _ROWS[row]()
    trie = TrieAttentionArgs(layout, torch.device("cuda"))
    if window is not None and int(layout.positions.max()) >= window + SLIDING_WINDOW_START_MULTIPLE:
        all_keys = trie_chains(layout.positions).key_index.numel()
        assert trie.window(window - 1).key_index.numel() < all_keys, "no window gather dropped an ancestor"
    generator = torch.Generator(device="cuda").manual_seed(0)
    q, k = (
        torch.randn(1, count, layout.num_tokens, head_dim, device="cuda", generator=generator)
        for count in (heads, kv_heads)
    )
    v = torch.randn(1, kv_heads, layout.num_tokens, value_head_dim, device="cuda", generator=generator)
    weight = torch.randn(layout.num_tokens, heads, value_head_dim, device="cuda", generator=generator)
    leaves = [tensor.bfloat16().requires_grad_() for tensor in (q, k, v)]

    got, _ = trie_attention_forward(
        None, *leaves, None, sliding_window=window, flash_attn_module=flash_attn_module, miles_trie_attn_args=trie
    )
    (got[0].float() * weight).sum().backward()

    exact = [leaf.detach()[0].transpose(0, 1).double().requires_grad_() for leaf in leaves]
    want = reference_trie_attention(*exact, layout, window_left=None if window is None else window - 1)
    (want * weight.double()).sum().backward()
    torch.testing.assert_close(got[0].double(), want.detach(), rtol=0, atol=2e-2)
    # each gradient's error relative to its fp64 norm, floored at 0.1% of the largest: a query that sees only itself
    # has no dq or dk in fp64 (its one weight is 1), where the kernel leaves rounding noise about 1e-7 of dv
    floor = 1e-3 * max(reference.grad.norm() for reference in exact)
    errors = [
        ((leaf.grad[0].transpose(0, 1).double() - reference.grad).norm() / max(reference.grad.norm(), floor)).item()
        for leaf, reference in zip(leaves, exact, strict=True)
    ]
    # measured: about 3e-3 for dq, dk and dv alike (bf16 rounding)
    assert max(errors) < 1e-2, errors


@pytest.mark.parametrize("head_dim", sorted(_KEY_TILES))
@pytest.mark.parametrize("row", sorted(_ROWS))
def test_full_trie_attention_matches_the_reference(row, head_dim):
    """Full attention runs on FA4's masked kernel, whichever flash-attn the sliding layers use, at every head dim it
    accepts."""
    pytest.importorskip("flash_attn.cute")
    _check_trie_attention(row, None, head_dim, head_dim, FLASH_ATTN_MODULES["flash_attention_2"])


@pytest.mark.parametrize(
    ("head_dim", "value_head_dim", "heads", "kv_heads"),
    [(64, 32, 4, 2), (128, 128, 8, 1), (256, 256, 2, 2)],
    ids=["narrower_values", "eight_queries_per_key", "one_query_per_key"],
)
def test_full_trie_attention_matches_the_reference_with_other_head_shapes(head_dim, value_head_dim, heads, kv_heads):
    pytest.importorskip("flash_attn.cute")
    _check_trie_attention(
        "two_prompts", None, head_dim, value_head_dim, FLASH_ATTN_MODULES["flash_attention_2"], heads, kv_heads
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_full_trie_attention_rounds_as_standard_packing_where_forks_fall_on_tiles(head_dim):
    """Full attention runs over the row with each chain starting on a key tile as its sample starts in standard packing
    (AlignedRow), so FA4 sums each query's keys in standard packing's tiles: where every fork falls on a tile, the trie
    row's outputs are standard packing's on FA4 bit for bit."""
    flash_attn_4 = pytest.importorskip("flash_attn.cute")
    tile, heads, kv_heads = _FORWARD_KEY_TILES[head_dim], 8, 2
    rng = random.Random(0)
    prompt = [rng.randrange(1, _VOCAB) for _ in range(20 * tile)]
    # three samples forking at 20 tiles (their first response tokens differ), one more forking off the first at 23
    responses = [[_VOCAB + sample] + [rng.randrange(1, _VOCAB) for _ in range(5 * tile - 1)] for sample in range(3)]
    tokens = [prompt + response for response in responses]
    tokens.append(tokens[0][: 23 * tile] + [2 * _VOCAB] + [rng.randrange(1, _VOCAB) for _ in range(2 * tile - 1)])
    (packed,) = pack_trie_bins(tokens, None)
    layout = build_trie_layout(packed, pad_multiple=128)
    paths = [path.cuda() for path in layout.sample_paths]
    generator = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(layout.num_tokens, count, head_dim, device="cuda", generator=generator).bfloat16()
        for count in (heads, kv_heads, kv_heads)
    )

    trie_out, _ = trie_attention_forward(
        None,
        *(tensor.transpose(0, 1)[None] for tensor in (q, k, v)),
        None,
        flash_attn_module=FLASH_ATTN_MODULES["flash_attention_4"],
        miles_trie_attn_args=TrieAttentionArgs(layout, torch.device("cuda")),
    )
    lengths = torch.tensor([0] + [len(path) for path in paths], device="cuda").cumsum(0).int()
    standard_out, _ = flash_attn_4.flash_attn_varlen_func(
        *(torch.cat([tensor[path] for path in paths]) for tensor in (q, k, v)),
        cu_seqlens_q=lengths,
        cu_seqlens_k=lengths,
        max_seqlen_q=max(map(len, paths)),
        max_seqlen_k=max(map(len, paths)),
        causal=True,
    )
    for path, standard in zip(paths, standard_out.split([len(path) for path in paths]), strict=True):
        assert torch.equal(trie_out[0, path], standard)


@pytest.mark.parametrize("window", [8, _WINDOW, 200])
@pytest.mark.parametrize("row", ["two_prompts", "grpo_large", "random_8", "fork_at_every_token", "many_roots"])
@pytest.mark.parametrize("attn_implementation", sorted(FLASH_ATTN_MODULES))
def test_sliding_trie_attention_matches_the_reference(attn_implementation, row, window):
    pytest.importorskip(FLASH_ATTN_MODULES[attn_implementation])
    _check_trie_attention(row, window, 64, 64, FLASH_ATTN_MODULES[attn_implementation])


def _chunk_edge_row():
    """Samples forking from a 128-token prompt one token before, at and after the first chunk boundary and at the
    second, with continuations of 1, 63, 64, 65 and 129 tokens: segments ending on, just short of and just past the
    chunk grid, and a 1-token segment that crosses it."""
    prompt = list(range(1, 129))
    samples = [
        prompt[:63] + list(range(2000, 2064)),
        prompt[:64] + list(range(3000, 3065)),
        prompt[:65] + [4000],
        prompt + list(range(5000, 5063)),
        prompt + list(range(6000, 6129)),
    ]
    (bin_trie,) = pack_trie_bins(samples, max_bin_width=10**9)
    return build_trie_layout(bin_trie, pad_multiple=128)


def _short_segment_chain_row():
    """A sample forking off every 10 tokens of a 300-token prompt: a chain of 30 segments shorter than a chunk, each
    run starting part-way into an ancestor, 30 levels deep."""
    prompt = list(range(1, 301))
    samples = [prompt[: 10 * depth] + [1000 + depth] * 3 for depth in range(1, 31)]
    (bin_trie,) = pack_trie_bins(samples, max_bin_width=10**9)
    return build_trie_layout(bin_trie, pad_multiple=128)


# Rows for GatedDeltaNet's kernels: the attention rows, and rows that put segment ends around the chunk grid.
_LINEAR_ATTENTION_ROWS = {**_ROWS, "chunk_edges": _chunk_edge_row, "short_segment_chain": _short_segment_chain_row}


def _assert_close_in_norm(
    got: torch.Tensor, want: torch.Tensor, name: str, rtol: float = _DELTA_RULE_GRAD_RTOL
) -> None:
    """``got`` within ``rtol`` of ``want`` in norm; both zero passes, as a gate's gradient is where
    every sequence is one token from a zero state."""
    difference, scale = (got.double() - want.double()).norm(), want.double().norm()
    assert difference <= rtol * scale, f"{name}: |difference| {difference:.3g}, |want| {scale:.3g}"


def _check_delta_rule(schedule, num_tokens: int, paths: list[torch.Tensor], standard_kernel=None, heads=32, dim=128):
    """The trie's delta rule over a row against standard packing's call over the samples' paths back to back:
    every path's outputs within ``_DELTA_RULE_OUTPUT_RTOL`` in norm, and gradients as close as two bf16 summation
    orders get. ``standard_kernel`` defaults to the kernel the trie runs."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, num_tokens, heads, dim, device="cuda", generator=generator).bfloat16() for _ in range(3))
    decay = torch.logspace(-4, -1, heads, device="cuda")  # slow to fast, as trained heads decay
    g = -decay * (0.5 + torch.rand(1, num_tokens, heads, device="cuda", generator=generator))
    beta = torch.rand(1, num_tokens, heads, device="cuda", generator=generator).bfloat16()
    weights = [torch.randn(1, len(path), heads, dim, device="cuda", generator=generator) for path in paths]
    standard_kernel = standard_kernel or _delta_rule_kernel(q, k, v, g, beta)

    trie_inputs = [tensor.clone().requires_grad_() for tensor in (q, k, v, g, beta)]
    trie = trie_chunk_gated_delta_rule(*trie_inputs, schedule, use_qk_l2norm_in_kernel=True)
    trie_outputs = [trie[:, path] for path in paths]

    standard_inputs = [tensor.clone().requires_grad_() for tensor in (q, k, v, g, beta)]
    rows = torch.cat(paths)
    cu_seqlens = torch.tensor([0, *torch.tensor([len(path) for path in paths]).cumsum(0)], device="cuda").int()
    standard, _ = standard_kernel(
        *(gather_rows(tensor[0], rows).unsqueeze(0) for tensor in standard_inputs[:3]),
        g=gather_rows(standard_inputs[3][0], rows).unsqueeze(0),
        beta=gather_rows(standard_inputs[4][0], rows).unsqueeze(0),
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    standard_outputs = standard.split([len(path) for path in paths], dim=1)

    for index, (got, want) in enumerate(zip(trie_outputs, standard_outputs, strict=True)):
        _assert_close_in_norm(got, want, f"path {index}", rtol=_DELTA_RULE_OUTPUT_RTOL)
    sum((output.float() * weight).sum() for output, weight in zip(trie_outputs, weights, strict=True)).backward()
    sum((output.float() * weight).sum() for output, weight in zip(standard_outputs, weights, strict=True)).backward()
    for name, got, want in zip(("q", "k", "v", "g", "beta"), trie_inputs, standard_inputs, strict=True):
        _assert_close_in_norm(got.grad, want.grad, f"d{name}")


def test_trie_delta_rule_matches_standard_packing_on_the_actors_kernels():
    """The trie's delta rule against standard packing's call on the kernels the actor runs (FlashQLA on Hopper, else
    fla).

    The root is no multiple of the chunk long, one segment lies inside a chunk, and the root alone in a call is what
    FlashQLA cuts for its intra-card context parallel, where standard packing's call of four sequences is not.
    """
    parents = (-1, 0, 1, 1, 0, 4, 4)
    lengths = (1000, 10, 300, 200, 30, 100, 64)
    q_bounds = [0]
    for length in lengths:
        q_bounds.append(q_bounds[-1] + length)
    paths = []
    for leaf in (2, 3, 5, 6):
        segment, token_indices = leaf, []
        while segment >= 0:
            token_indices = list(range(q_bounds[segment], q_bounds[segment + 1])) + token_indices
            segment = parents[segment]
        paths.append(torch.tensor(token_indices, device="cuda"))
    schedule = SimpleNamespace(levels=_levels(parents, q_bounds, torch.device("cuda"), chunk=DELTA_RULE_CHUNK))
    _check_delta_rule(schedule, q_bounds[-1], paths, standard_kernel=chunk_gated_delta_rule)


@pytest.mark.parametrize("flash_qla", [True, False], ids=["flash_qla", "fla"])
@pytest.mark.parametrize("row", sorted(_LINEAR_ATTENTION_ROWS))
def test_trie_delta_rule_matches_standard_packing_on_each_row(monkeypatch, row, flash_qla):
    """The segments, levels and runs the schedule cuts from a row, on the kernel the trie runs: FlashQLA without its
    context parallel on Hopper, and fla's own kernel where FlashQLA is off (``FLA_FLASH_QLA=0``), as on GPUs it
    does not serve."""
    if not flash_qla:
        monkeypatch.setenv("FLA_FLASH_QLA", "0")
    layout = _LINEAR_ATTENTION_ROWS[row]()
    schedule = TrieLinearSchedule(layout, torch.device("cuda"))
    paths = [path.cuda() for path in layout.sample_paths]
    _check_delta_rule(schedule, layout.num_tokens, paths)


@pytest.mark.parametrize("kernel_size", [2, 3, 4])
# causal_conv1d's channel-last backward refuses a call of one token, which no padded micro-batch row is
@pytest.mark.parametrize("row", sorted(set(_LINEAR_ATTENTION_ROWS) - {"one_token"}))
def test_trie_convolution_matches_standard_packing_on_each_row(row, kernel_size):
    """The short convolution over a trie row against standard packing's call over the samples' paths back to back,
    reset per sample: every path's outputs bit for bit, and gradients as close as two bf16 summation orders get."""
    layout = _LINEAR_ATTENTION_ROWS[row]()
    schedule = TrieLinearSchedule(layout, torch.device("cuda"))
    paths = [path.cuda() for path in layout.sample_paths]
    channels = 64
    generator = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(1, channels, layout.num_tokens, device="cuda", generator=generator).bfloat16()
    weight = torch.randn(channels, kernel_size, device="cuda", generator=generator).bfloat16()
    bias = torch.randn(channels, device="cuda", generator=generator).bfloat16()
    weights = [torch.randn(1, channels, len(path), device="cuda", generator=generator) for path in paths]

    trie_inputs = [tensor.clone().requires_grad_() for tensor in (hidden, weight, bias)]
    trie = trie_causal_conv1d(*trie_inputs, "silu", schedule)
    trie_outputs = [trie[:, :, path] for path in paths]

    standard_inputs = [tensor.clone().requires_grad_() for tensor in (hidden, weight, bias)]
    lengths = torch.tensor([len(path) for path in paths], device="cuda")
    seq_idx = torch.repeat_interleave(torch.arange(len(paths), device="cuda", dtype=torch.int32), lengths)
    # channel-last, which causal_conv1d needs to reset at seq_idx boundaries
    gathered = gather_rows(standard_inputs[0][0].transpose(0, 1), torch.cat(paths)).transpose(0, 1).unsqueeze(0)
    standard = causal_conv1d_fn(
        gathered, standard_inputs[1], standard_inputs[2], seq_idx=seq_idx.unsqueeze(0), activation="silu"
    )
    standard_outputs = standard.split(lengths.tolist(), dim=2)

    for got, want in zip(trie_outputs, standard_outputs, strict=True):
        assert torch.equal(got, want), f"max |trie - standard| {(got.float() - want.float()).abs().max().item():.3g}"
    sum((output.float() * weight).sum() for output, weight in zip(trie_outputs, weights, strict=True)).backward()
    sum((output.float() * weight).sum() for output, weight in zip(standard_outputs, weights, strict=True)).backward()
    for name, got, want in zip(("hidden", "weight", "bias"), trie_inputs, standard_inputs, strict=True):
        _assert_close_in_norm(got.grad, want.grad, f"d{name}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
