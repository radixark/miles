from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform.base import convert_config_type
from torchtitan.models import gpt_oss

from miles import platforms
from miles.backends.torchtitan_utils.models.gpt_oss.gpt_oss_moe import TpuGptOssGroupedLinear
from miles.backends.torchtitan_utils.models.gpt_oss.linear import TpuGptOssOutput, TpuGptOssQKV


def build_model_config(flavor: str, *, parallelism: ParallelismConfig, **kwargs) -> gpt_oss.GptOssModel.Config:
    model = gpt_oss.build_model_config(flavor, parallelism=parallelism, **kwargs)
    if platforms.current_platform.grouped_mm and not platforms.current_platform.dynamic_shapes:
        for layer in model.layers:
            if parallelism.context_parallel_degree > 1:
                attention = layer.attention
                attention.qkv_linear.wqkv = convert_config_type(attention.qkv_linear.wqkv, TpuGptOssQKV)
                attention.wo = convert_config_type(attention.wo, TpuGptOssOutput)
            experts = layer.feed_forward.routed_experts
            experts.w13 = convert_config_type(experts.w13, TpuGptOssGroupedLinear)
            experts.w2 = convert_config_type(experts.w2, TpuGptOssGroupedLinear)
    return model
