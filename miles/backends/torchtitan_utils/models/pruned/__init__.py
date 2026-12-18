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
        from miles.backends.torchtitan_utils.models import qwen4

        expected = ["indexed_attention" if i % 4 == 3 else "linear_attention" for i in ids]
        if ids not in ([0, 1, 3], list(range(4)), list(range(8))) or text.layer_types != expected:
            raise ValueError("Qwen4 GDN and QSA do not match the selected layers")
        return qwen4.build_model_config(flavor, hf_config=hf_config, parallelism=parallelism, seq_len=seq_len)
    if hf_config.model_type == "deepseek_v4":
        from miles.backends.torchtitan_utils.models import deepseek_v4_flash

        if ids not in ([0, 2, 3, 4], list(range(6)), list(range(8))):
            raise ValueError("Unexpected V4 Flash source layers")
        config = deepseek_v4_flash.flash_config(parallelism, seq_len)
        config.layers = [config.layers[i] for i in ids]
        config.compress_ratios = tuple(config.compress_ratios[i] for i in ids)
        return deepseek_v4_flash.configure_packed_layers(config, text)
    if hf_config.model_type == "glm5_next":
        from miles.backends.torchtitan_utils.models import glm5_next

        if (
            ids not in ([0, 3, 4], list(range(6)), list(range(8)))
            or text.hc_mult != 4
            or text.layer_types != ["indexed_attention" if i % 4 == 3 else "linear_attention" for i in ids]
            or text.mlp_layer_types != ["dense" if i < 3 else "sparse" for i in ids]
        ):
            raise ValueError("Expected the GLM-5.3 KDA/dense, indexed/MoE and KDA/MoE blocks")
        return glm5_next.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len, hf_config=hf_config)
    if hf_config.model_type == "gemma4":
        from miles.backends.torchtitan_utils.models import gemma4

        if ids not in ([0, 5], list(range(6)), list(range(12))):
            raise ValueError("Expected a sliding/global pair or one or two Gemma 4 periods")
        expected = ["full_attention" if i % 6 == 5 else "sliding_attention" for i in ids]
        if text.layer_types != expected:
            raise ValueError("Gemma 4 attention does not match the selected layers")
        return gemma4.build_model_config(flavor, hf_config=hf_config, parallelism=parallelism, seq_len=seq_len)

    if hf_config.model_type == "qwen3_5_moe":
        if parallelism.context_parallel_degree != 1:
            raise ValueError("Qwen3.5 GDN requires context parallel degree 1")
        package = qwen3_5
    elif hf_config.model_type == "kimi_k3":
        from torchtitan.models import kimi_k3

        if (
            ids not in ([0, 1, 3, 12], [0, 1, 2, 3, 12], [0, 1, 2, 3, 7, 11, 12, 15])
            or text.attn_res_block_size <= 0
            or text.linear_attn_config["kda_layers"] != [j for j, i in enumerate(ids, 1) if i % 4 != 3]
            or text.linear_attn_config["full_attn_layers"] != [j for j, i in enumerate(ids, 1) if i % 4 == 3]
        ):
            raise ValueError("Expected Kimi-K3 KDA and MLA at the selected source positions")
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
