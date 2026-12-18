"""Build the native TorchTitan graph for a depth-reduced checkpoint."""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import deepseek_v3, qwen3_5


def build_model_config(flavor: str, *, hf_config, parallelism: ParallelismConfig, seq_len: int, attn_backend: str):
    text = hf_config.get_text_config()
    ids = hf_config.miles_source_layer_ids
    if (
        not ids
        or len(ids) != text.num_hidden_layers
        or any(type(i) is not int or i < 0 for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError(f"Invalid source layer IDs for {flavor}: {ids!r}")
    if hf_config.model_type in {"qwen4_exp", "qwen4_moe"}:
        from .qwen4 import qwen4_config

        return qwen4_config(text, ids, seq_len, hf_config._name_or_path)
    if hf_config.model_type == "deepseek_v4":
        from .deepseek_v4 import v4_config

        return v4_config(text, ids, parallelism, seq_len)
    if hf_config.model_type == "glm5_next":
        from .. import glm5_next

        if (
            ids != [0, 3, 4]
            or text.hc_mult != 4
            or text.layer_types != ["linear_attention", "indexed_attention", "linear_attention"]
            or text.mlp_layer_types != ["dense", "sparse", "sparse"]
        ):
            raise ValueError("Expected the GLM-5.3 KDA/dense, indexed/MoE and KDA/MoE blocks")
        return glm5_next.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len, hf_config=hf_config)
    if hf_config.model_type == "gemma4":
        from .gemma import gemma_config

        if ids != [0, 5]:
            raise ValueError("Expected the first sliding/global Gemma 4 pair")
        return gemma_config(text, seq_len)

    if hf_config.model_type == "qwen3_5_moe":
        if parallelism.context_parallel_degree != 1:
            raise ValueError("Qwen3.5 GDN requires context parallel degree 1")
        package = qwen3_5
    elif hf_config.model_type == "kimi_k3":
        from torchtitan.models import kimi_k3

        if (
            ids != [0, 1, 3, 12]
            or text.attn_res_block_size <= 0
            or text.linear_attn_config["kda_layers"] != [1, 2, 4]
            or text.linear_attn_config["full_attn_layers"] != [3]
        ):
            raise ValueError("Expected the Kimi-K3 KDA/KDA/MLA/KDA schedule")
        package = kimi_k3
    elif hf_config.model_type == "deepseek_v3":
        package = deepseek_v3
    else:
        raise ValueError(f"Unsupported pruned model type {hf_config.model_type!r}")

    config = package.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len, attn_backend=attn_backend)
    if ids[-1] >= len(config.layers):
        raise ValueError(f"Invalid source layer IDs for {flavor}: {ids!r}")
    config.layers = [config.layers[i] for i in ids]
    if hf_config.model_type == "kimi_k3":
        # The entry at original layer 12 closes the previous attention-residual block.
        for i, layer in enumerate(config.layers):
            boundary = layer.layer_id % layer.attn_res_block_size == 0
            if boundary != (i % text.attn_res_block_size == 0):
                raise ValueError(f"Kimi residual boundary changed at source layer {ids[i]}")
            layer.layer_id = i
            layer.attn_res_block_size = text.attn_res_block_size
            if i > 0:
                # The dense first layer is unchanged. Route and dispatch to the same selected bank.
                moe = layer.feed_forward
                if text.num_experts_per_token != moe.router.top_k:
                    raise ValueError("Kimi routing top-k differs from the selected decoder")
                n = text.num_experts
                if not moe.router.top_k <= n <= moe.num_experts or n % parallelism.expert_parallel_degree:
                    raise ValueError(f"Invalid Kimi expert bank size {n}")
                moe.num_experts = moe.router.num_experts = moe.router.gate.out_features = n
                experts = moe.routed_experts
                experts.w13.group_size = experts.w2.group_size = experts.token_dispatcher.num_experts = n
    return config
