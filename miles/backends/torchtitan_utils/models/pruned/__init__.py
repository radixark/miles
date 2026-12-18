"""Build the native TorchTitan graph for a depth-reduced checkpoint."""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import deepseek_v3, qwen3_5


def build_model_config(flavor: str, *, hf_config, parallelism: ParallelismConfig, seq_len: int, attn_backend: str):
    # Only these families can be renumbered without carrying layer-indexed residual state.
    if hf_config.model_type == "qwen3_5_moe":
        if parallelism.context_parallel_degree != 1:
            raise ValueError("Qwen3.5 GDN requires context parallel degree 1")
        package = qwen3_5
    elif hf_config.model_type == "deepseek_v3":
        package = deepseek_v3
    else:
        raise ValueError(f"Unsupported pruned model type {hf_config.model_type!r}")

    config = package.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len, attn_backend=attn_backend)
    text = hf_config.get_text_config()
    ids = hf_config.miles_source_layer_ids
    if (
        not ids
        or len(ids) != text.num_hidden_layers
        or any(type(i) is not int or not 0 <= i < len(config.layers) for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError(f"Invalid source layer IDs for {flavor}: {ids!r}")
    # The checkpoint already uses compact IDs. Select before building parameters, sharding or loading weights.
    config.layers = [config.layers[i] for i in ids]
    return config
