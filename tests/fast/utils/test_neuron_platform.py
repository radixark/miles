import sys
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config, parse_megatron_test_config

from miles import platforms
from miles.backends.torchtitan_utils import arguments as torchtitan_arguments
from miles.platforms import neuron
from miles.platforms.neuron import NeuronPlatform
from miles.utils.arguments import parse_args

_ACCELERATOR_MEMORY_CALLS = ("empty_cache", "memory_allocated", "memory_reserved", "get_memory_info")


@pytest.fixture
def neuron_platform(monkeypatch):
    """A NeuronPlatform built against a stub `torch.neuron`; what its constructor patches is restored afterwards."""
    for name in _ACCELERATOR_MEMORY_CALLS:
        monkeypatch.setattr(torch.accelerator, name, getattr(torch.accelerator, name))
    stub = SimpleNamespace(empty_cache=None, memory_allocated=None, memory_reserved=None)
    monkeypatch.setattr(torch, "neuron", stub, raising=False)
    return NeuronPlatform()


@pytest.fixture
def on_neuron(monkeypatch, neuron_platform):
    """Argument parsing asks the Neuron platform for its own reasons; the process keeps CUDA's capabilities."""
    monkeypatch.setattr(platforms.current_platform, "validate_args", neuron_platform.validate_args)


@pytest.fixture
def with_neuron_capabilities(monkeypatch, on_neuron):
    """The process platform also takes the NeuronPlatform facts that validate_platform_args reads."""
    for fact in ("triton_kernels", "weight_transfer_modes"):
        monkeypatch.setattr(platforms.current_platform, fact, getattr(NeuronPlatform, fact))


def _run(**overrides) -> Namespace:
    """The options the refusals read, as a torchtitan run on its own cores has them."""
    served = dict(
        offload_train=False,
        offload_rollout=False,
        train_backend="torchtitan",
        debug_deterministic_collective=False,
        distributed_backend="neuron:neuron,cpu:gloo",
        record_memory_history=False,
        memory_recorder="torch",
        profile_target=["train_overall"],
        debug_rollout_only=False,
    )
    return Namespace(**(served | overrides))


def test_miles_accelerator_neuron_selects_the_in_tree_platform(monkeypatch, neuron_platform):
    monkeypatch.setenv("MILES_ACCELERATOR", "neuron")
    assert type(platforms._select_platform()) is NeuronPlatform


@pytest.mark.parametrize(
    "distributed_backend",
    [None, "neuron", "neuron:neuron,cpu:gloo", "cpu:gloo,neuron:neuron", "CPU:Gloo,Neuron:NEURON"],
)
@pytest.mark.parametrize("train_backend", ["torchtitan", "fsdp"])
def test_a_run_on_its_own_cores_is_served(neuron_platform, train_backend, distributed_backend):
    args = _run(train_backend=train_backend, distributed_backend=distributed_backend)
    assert neuron.refusals(args) == []
    assert neuron_platform.validate_args(args) is None


def test_a_host_offload_of_the_train_state_is_served(neuron_platform):
    """The torch-native backends move the train state to the host themselves; nothing in that path is CUDA's."""
    assert neuron.refusals(_run(offload_train=True)) == []


def test_a_rollout_offload_is_served_where_the_engines_have_their_own_cores(neuron_platform):
    """Off --colocate no engine shares a device with the trainer, so none offloads."""
    assert neuron.refusals(_run(offload_rollout=True)) == []
    assert neuron.refusals(_run(offload_train=True, offload_rollout=True)) == []


@pytest.mark.parametrize(
    "overrides, option",
    [
        (dict(train_backend="megatron", distributed_backend="neuron"), "--train-backend megatron"),
        (dict(train_backend="megatron", distributed_backend=None), "--train-backend megatron"),
        (
            dict(debug_deterministic_collective=True, distributed_backend="det_nccl"),
            "--debug-deterministic-collective",
        ),
        (dict(distributed_backend="nccl"), "--distributed-backend nccl"),
        (dict(distributed_backend="cpu:gloo,neuron:nccl"), "--distributed-backend cpu:gloo,neuron:nccl"),
        # torch lower-cases a backend name, so any spelling of NCCL reaches NCCL
        (dict(distributed_backend="NCCL"), "--distributed-backend NCCL"),
        (dict(distributed_backend="Nccl"), "--distributed-backend Nccl"),
        (dict(distributed_backend="cpu:gloo,neuron:NCCL"), "--distributed-backend cpu:gloo,neuron:NCCL"),
        (dict(distributed_backend="CUDA:Nccl,cpu:gloo"), "--distributed-backend CUDA:Nccl,cpu:gloo"),
        (dict(record_memory_history=True, memory_recorder="torch"), "--record-memory-history"),
    ],
)
def test_each_option_no_neuron_run_can_serve_is_refused_alone(neuron_platform, overrides, option):
    reasons = neuron.refusals(_run(**overrides))
    assert len(reasons) == 1 and reasons[0].startswith(option)
    with pytest.raises(ValueError) as refused:
        neuron_platform.validate_args(_run(**overrides))
    assert str(refused.value) == f"{neuron.REFUSAL_HEADER}\n- {reasons[0]}"


def test_the_memray_recorder_is_served(neuron_platform):
    assert neuron.refusals(_run(record_memory_history=True, memory_recorder="memray")) == []


@pytest.mark.parametrize(
    "overrides",
    [dict(profile_target=["train_actor", "train_log_probs"]), dict(debug_rollout_only=True)],
    ids=["another-profile-target", "rollout-only"],
)
def test_a_memory_history_the_run_never_records_is_served(neuron_platform, overrides):
    """The trainer starts the recorder only for the train_overall target, and only in a run that trains."""
    assert neuron.refusals(_run(record_memory_history=True, memory_recorder="torch", **overrides)) == []


def test_one_refusal_names_each_of_the_platforms_own_reasons(neuron_platform):
    """One error holds at most three reasons: the deterministic collective and a named NCCL are one branch."""
    args = _run(train_backend="megatron", distributed_backend="nccl", record_memory_history=True)
    with pytest.raises(ValueError) as refused:
        neuron_platform.validate_args(args)
    header, *reasons = str(refused.value).split("\n- ")
    assert header == neuron.REFUSAL_HEADER
    assert [reason.split(":")[0].split(" (")[0] for reason in reasons] == [
        "--train-backend megatron",
        "--distributed-backend nccl",
        "--record-memory-history with --memory-recorder torch",
    ]


def test_parsing_serves_an_unset_world_backend_and_refuses_a_named_nccl_on_neuron(on_neuron):
    """An unset --distributed-backend resolves in the trainer to the platform's own backend, not to NCCL."""
    assert parse_fsdp_test_config().distributed_backend is None
    config = parse_fsdp_test_config("--distributed-backend", "neuron:neuron,cpu:gloo")
    assert config.distributed_backend == "neuron:neuron,cpu:gloo"
    for named in ("nccl", "NCCL"):
        with pytest.raises(ValueError, match=rf"cannot serve this run:\n- --distributed-backend {named}: NCCL is"):
            parse_fsdp_test_config("--distributed-backend", named)


def test_parsing_refuses_megatron_on_neuron_where_megatron_lm_is_importable(on_neuron):
    """Megatron is the default backend: a Neuron run that names none is told so, and nothing about its unset world."""
    with pytest.raises(ValueError) as refused:
        parse_megatron_test_config()
    header, *reasons = str(refused.value).split("\n- ")
    assert header == neuron.REFUSAL_HEADER
    assert [reason.split(":")[0] for reason in reasons] == ["--train-backend megatron (the default)"]


def test_parsing_a_torchtitan_run_asks_the_neuron_platform(monkeypatch, on_neuron):
    """torchtitan reaches the reasons inside its own platform checks: its parser sets every name they read."""
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    argv = ["test", "--train-backend", "torchtitan", "--rollout-batch-size", "2", "--num-rollout", "1"]
    argv += ["--actor-num-gpus-per-node", "1", "--micro-batch-size", "1", "--rollout-max-response-len", "1024"]
    monkeypatch.setattr(sys, "argv", argv)
    assert parse_args().distributed_backend is None
    monkeypatch.setattr(sys, "argv", [*argv, "--distributed-backend", "nccl", "--record-memory-history"])
    with pytest.raises(ValueError) as refused:
        parse_args()
    header, *reasons = str(refused.value).split("\n- ")
    assert header == neuron.REFUSAL_HEADER
    assert [reason.split(":")[0] for reason in reasons] == [
        "--distributed-backend nccl",
        "--record-memory-history with --memory-recorder torch",
    ]


def test_parsing_refuses_a_colocated_run_on_neuron_before_the_platforms_own_reasons(with_neuron_capabilities):
    """--colocate needs no Neuron reason: validate_platform_args refuses it for a platform that lists its modes."""
    for argv in (("--colocate",), ("--colocate", "--debug-train-only")):
        with pytest.raises(ValueError, match="--update-weight-transfer-mode disk-delta to disaggregated .*--colocate"):
            parse_fsdp_test_config(*argv)


@pytest.mark.parametrize("option", ["--offload", "--offload-rollout"])
def test_parsing_serves_a_rollout_offload_no_engine_takes_part_in(on_neuron, option):
    """Off --colocate the run configuration marks no engine for offload and turns the memory saver off in each."""
    config = parse_fsdp_test_config("--distributed-backend", "neuron", "--rollout-num-gpus", "4", option)
    assert config.offload_rollout is True
    groups = [group for model in config.sglang.models for group in model.server_groups]
    assert groups
    assert [(group.needs_offload, group.overrides["enable_memory_saver"]) for group in groups] == [
        (False, False)
    ] * len(groups)


def test_parsing_refuses_the_torch_memory_recorder_on_neuron(on_neuron):
    with pytest.raises(ValueError, match="- --record-memory-history with --memory-recorder torch"):
        parse_fsdp_test_config("--distributed-backend", "neuron", "--record-memory-history")
    parse_fsdp_test_config("--distributed-backend", "neuron", "--record-memory-history", "--memory-recorder", "memray")
    parse_fsdp_test_config(
        "--distributed-backend", "neuron", "--record-memory-history", "--profile-target", "train_actor"
    )


def _titan_capability_args(**overrides) -> Namespace:
    base = dict(
        multimodal_keys=None,
        log_probs_backend="torch",
        colocate=False,
        update_weight_transfer_mode="broadcast",
        seq_length=8192,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=8192,
        micro_batch_size=1,
        tensor_model_parallel_size=1,
        titan_fp8_recipe=None,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        dp_replicate_size=1,
    )
    return Namespace(**(base | overrides))


_CAPABILITIES = ("dynamic_shapes", "flex_attention", "triton_kernels", "trains_multimodal_encoders")


def test_torchtitan_refuses_the_triton_and_multimodal_options_on_neuron(monkeypatch):
    """No Triton and no FlexAttention kernel on NeuronCores: the capability checks say so at parsing."""
    assert NeuronPlatform.triton_kernels is False and NeuronPlatform.trains_multimodal_encoders is False
    for capability in _CAPABILITIES:
        monkeypatch.setattr(platforms.current_platform, capability, getattr(NeuronPlatform, capability))
    monkeypatch.setattr(platforms.current_platform, "device_type", "neuron")
    torchtitan_arguments._validate_platform_args(_titan_capability_args())
    with pytest.raises(ValueError, match="--log-probs-backend fused is a Triton kernel; on neuron"):
        torchtitan_arguments._validate_platform_args(_titan_capability_args(log_probs_backend="fused"))
    with pytest.raises(ValueError, match="multimodal training is not supported on neuron yet"):
        torchtitan_arguments._validate_platform_args(_titan_capability_args(multimodal_keys='{"image": "image"}'))
