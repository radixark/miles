import dataclasses
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.bridge_precision_fixtures import BRIDGE_PRECISION_ARG_DEFAULTS

from miles.backends.megatron_utils.model_provider import _apply_bridge_runtime_config


def _runtime_args(**overrides):
    values = {
        **BRIDGE_PRECISION_ARG_DEFAULTS,
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 8,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "sequence_parallel": False,
        "context_parallel_size": 1,
        "calculate_per_token_loss": False,
        "variable_seq_lengths": True,
        "cross_entropy_loss_fusion": False,
        "cross_entropy_fusion_impl": "native",
        "attention_softmax_in_fp32": True,
        "gradient_accumulation_fusion": True,
        "fp32_residual_connection": False,
        "deterministic_mode": True,
        "recompute_granularity": "full",
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
        "recompute_modules": None,
        "cpu_offloading_num_layers": 0,
        "distribute_saved_activations": False,
        "tp_comm_overlap": False,
        "fp8": "e4m3",
        "fp8_recipe": "mxfp8",
        "attention_backend": "auto",
        "dsa_kernel_backend": "cudnn",
        "mtp_num_layers": None,
        "mtp_detach_heads": True,
        "mtp_use_repeated_layer": False,
        "moe_token_dispatcher_type": "alltoall",
        "decoder_first_pipeline_num_layers": 4,
        "decoder_last_pipeline_num_layers": 3,
        "pipeline_model_parallel_layout": None,
        "moe_router_bias_update_rate": None,
        "moe_aux_loss_coeff": None,
        "moe_router_load_balancing_type": None,
        "moe_z_loss_coeff": None,
        "moe_router_freeze_gate": False,
        "freeze_e_score_correction_bias": False,
        "moe_router_dtype": None,
    }
    values.update(overrides)
    return SimpleNamespace(
        backend=SimpleNamespace(**values),
        enable_mtp_training=False,
        dsa_attention_backend=values.get("dsa_attention_backend"),
        routed_expert_qat=values.get("routed_expert_qat"),
        no_moe_permute_fusion=values.get("no_moe_permute_fusion", False),
        use_indexer_replay=values.get("use_indexer_replay", False),
        use_rollout_indexer_replay=values.get("use_rollout_indexer_replay", False),
    )


@dataclasses.dataclass
class _Provider:
    dsa_kernel_backend: str = "none"
    mtp_num_layers: int | None = 1
    experimental_attention_variant: str = "dsv4_hybrid"
    moe_expert_fake_quant: str | None = None
    moe_grouped_gemm: bool = True
    use_transformer_engine_op_fuser: bool = False
    delay_wgrad_compute: bool = False
    overlap_dispatch_backward_with_experts_wgrad: bool = False
    cuda_graph_impl: str = "none"
    enable_cuda_graph: bool = False
    external_cuda_graph: bool = False
    fp4: str | None = None
    # as the DeepSeek-V4 Bridge provider builds them: no router freezes, fp32 router
    moe_router_freeze_gate: bool = False
    freeze_e_score_correction_bias: bool = False
    moe_router_dtype: str | None = "fp32"


@dataclasses.dataclass
class _ProviderWithoutFakeQuantField:
    dsa_kernel_backend: str = "none"
    mtp_num_layers: int | None = 1
    experimental_attention_variant: str = "dsv4_hybrid"
    moe_grouped_gemm: bool = True
    fp4: str | None = None


def _provider():
    return _Provider()


def test_bridge_runtime_preserves_native_variant_and_disables_unrequested_mtp():
    provider = _provider()

    _apply_bridge_runtime_config(provider, _runtime_args())

    assert provider.experimental_attention_variant == "dsv4_hybrid"
    assert provider.dsa_kernel_backend == "cudnn"
    assert provider.mtp_num_layers is None
    assert provider.moe_expert_fake_quant is None


@pytest.mark.parametrize("backend", [None, "none", "tilelang", "cudnn"])
def test_bridge_runtime_resolves_native_dsv4_kernel_default(backend):
    provider = _provider()

    _apply_bridge_runtime_config(provider, _runtime_args(dsa_kernel_backend=backend, dsa_attention_backend="tilelang"))

    assert provider.dsa_kernel_backend == (backend or "cudnn")


def test_bridge_runtime_freezes_the_router_as_scripts_run_deepseek_v4_asks():
    """run_deepseek_v4.py always passes both ("bias-update during RL is forbidden"); the provider sets neither."""
    provider = _provider()

    _apply_bridge_runtime_config(
        provider, _runtime_args(moe_router_freeze_gate=True, freeze_e_score_correction_bias=True)
    )

    assert provider.moe_router_freeze_gate is True
    assert provider.freeze_e_score_correction_bias is True


def test_bridge_runtime_keeps_a_provider_frozen_router_when_the_flags_are_absent():
    provider = dataclasses.replace(_provider(), moe_router_freeze_gate=True, freeze_e_score_correction_bias=True)

    _apply_bridge_runtime_config(provider, _runtime_args())

    assert provider.moe_router_freeze_gate is True
    assert provider.freeze_e_score_correction_bias is True


@pytest.mark.parametrize(
    ("provider_dtype", "requested", "expected"),
    [("fp32", None, "fp32"), (None, None, None), (None, "fp32", "fp32"), ("fp32", "fp64", "fp64")],
)
def test_bridge_runtime_overrides_the_router_dtype_only_when_stated(provider_dtype, requested, expected):
    provider = dataclasses.replace(_provider(), moe_router_dtype=provider_dtype)

    _apply_bridge_runtime_config(provider, _runtime_args(moe_router_dtype=requested))

    assert provider.moe_router_dtype == expected


def test_bridge_runtime_sets_routed_expert_fake_quant_when_enabled():
    provider = _provider()

    _apply_bridge_runtime_config(provider, _runtime_args(routed_expert_qat="mxfp4"))

    assert provider.moe_expert_fake_quant == "mxfp4"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("moe_grouped_gemm", False, "grouped-GEMM routed experts"),
        ("use_transformer_engine_op_fuser", True, "op fuser"),
        ("cuda_graph_impl", "local", "CUDA graphs"),
        ("cuda_graph_impl", "transformer_engine", "CUDA graphs"),
        ("cuda_graph_impl", "full_iteration", "CUDA graphs"),
        ("enable_cuda_graph", True, "CUDA graphs"),
        ("external_cuda_graph", True, "CUDA graphs"),
    ],
)
def test_bridge_runtime_rejects_fake_quant_that_would_bypass_the_hook(field, value, message):
    provider = _provider()
    setattr(provider, field, value)

    with pytest.raises(ValueError, match=message):
        _apply_bridge_runtime_config(provider, _runtime_args(routed_expert_qat="mxfp4"))


@pytest.mark.parametrize("field", ["delay_wgrad_compute", "overlap_dispatch_backward_with_experts_wgrad"])
def test_bridge_runtime_accepts_fake_quant_with_delayed_weight_gradients(field):
    """Delayed wgrad reads the saved activations and output gradients, not the rounded weights."""
    provider = _provider()
    setattr(provider, field, True)

    _apply_bridge_runtime_config(provider, _runtime_args(routed_expert_qat="mxfp4"))

    assert provider.moe_expert_fake_quant == "mxfp4"


def test_bridge_runtime_rejects_fake_quant_without_a_first_microbatch_signal():
    with pytest.raises(ValueError, match="FP8 or FP4 training recipe"):
        _apply_bridge_runtime_config(_provider(), _runtime_args(routed_expert_qat="mxfp4", fp8=None))


def test_bridge_runtime_rejects_fake_quant_on_a_megatron_without_the_field():
    with pytest.raises(ValueError, match="no moe_expert_fake_quant field"):
        _apply_bridge_runtime_config(_ProviderWithoutFakeQuantField(), _runtime_args(routed_expert_qat="mxfp4"))


@pytest.mark.parametrize("flag", ["OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG", "OPEN_TRAINING_INT4_FAKE_QAT_FLAG"])
def test_bridge_runtime_rejects_combining_fake_quant_formats(monkeypatch, flag):
    monkeypatch.setenv(flag, "1")

    with pytest.raises(ValueError, match="cannot be combined"):
        _apply_bridge_runtime_config(_provider(), _runtime_args(routed_expert_qat="mxfp4"))
