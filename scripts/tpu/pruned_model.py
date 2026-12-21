"""Test-only TorchTitan builder that sizes prefix CI snapshots outside ``miles/``."""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import deepseek_v3, qwen3_5
from torchtitan.models.common.moe import MoE

_PACKAGES = {
    "qwen3_5_moe": qwen3_5,
    "deepseek_v3": deepseek_v3,
}


def size_model_to_hf_config(model, *, hf_config, parallelism: ParallelismConfig) -> None:
    """Trim decoder layers or routed experts to match a reduced prefix HF checkpoint."""
    text = hf_config.get_text_config()
    n_layers = getattr(text, "num_hidden_layers", None)  # config-access-exempt: HF configs vary by model family
    if n_layers is not None and n_layers != len(model.layers):
        if type(n_layers) is not int or not 1 <= n_layers <= len(model.layers):
            raise ValueError(f"Invalid num_hidden_layers {n_layers!r} for model with {len(model.layers)} layers")
        if (
            getattr(hf_config, "model_type", None)
            == "qwen3_5_moe"  # config-access-exempt: HF configs vary by model family
            and parallelism.context_parallel_degree != 1
        ):
            raise ValueError("Qwen3.5 GDN requires context parallel degree 1")
        model.layers = model.layers[:n_layers]

    n_experts = getattr(text, "num_experts", None)  # config-access-exempt: Qwen3.5 uses num_experts
    if n_experts is None:
        n_experts = getattr(text, "n_routed_experts", None)  # config-access-exempt: DeepSeek uses n_routed_experts
    if n_experts is None:
        return
    for _, moe, _, _ in model.traverse(MoE.Config):
        if n_experts == moe.num_experts:
            continue
        if type(n_experts) is not int or not moe.router.top_k < n_experts <= moe.num_experts:
            raise ValueError(
                f"Invalid expert count {n_experts!r} for MoE with top_k={moe.router.top_k} and "
                f"flavor num_experts={moe.num_experts}"
            )
        if n_experts % parallelism.expert_parallel_degree != 0:
            raise ValueError(
                f"Expert count {n_experts} must be divisible by expert_parallel_degree "
                f"{parallelism.expert_parallel_degree}"
            )
        num_expert_groups = getattr(
            moe.router, "num_expert_groups", None
        )  # config-access-exempt: only DeepSeek routers configure expert groups
        if num_expert_groups is not None and (
            n_experts % num_expert_groups != 0 or n_experts // num_expert_groups < 2
        ):
            raise ValueError(f"Expert count {n_experts} is incompatible with num_expert_groups={num_expert_groups}")
        moe.num_experts = n_experts
        moe.router.num_experts = n_experts
        moe.router.gate.out_features = n_experts
        moe.routed_experts.w13.group_size = n_experts
        moe.routed_experts.w2.group_size = n_experts
        moe.routed_experts.token_dispatcher.num_experts = n_experts


def build_model_config(flavor: str, *, hf_config, parallelism: ParallelismConfig, seq_len: int, attn_backend: str):
    package = _PACKAGES.get(hf_config.model_type)
    if package is None:
        raise ValueError(f"Unsupported pruned model type {hf_config.model_type!r}")
    model = package.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len, attn_backend=attn_backend)
    size_model_to_hf_config(model, hf_config=hf_config, parallelism=parallelism)
    return model
