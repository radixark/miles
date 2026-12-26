import glob
import os
import shutil

from examples.lora.run_lora_native import ScriptArgs, _prepare, _train
from safetensors import safe_open
from tests.ci.ci_register import register_cuda_ci

# Native (raw-mode) LoRA on the 2-layer Kimi-K2.5 prune: MLA adapters on the
# multimodal-shelled checkpoint under TP2 / PP2 / EP4 / DP2 (stage 0 holds the
# dense layer, stage 1 the MoE layer). Prepare covers the whole K2.5 pipeline
# this repo owns — INT4 -> BF16 dequant (which must strip quantization_config,
# or SGLang serves the BF16 weights through its CompressedTensors path with a
# context-free forward), the kimi_k25 mbridge conversion, and the
# language_model-prefixed weight-sync naming. PP=2 exercises streaming PP
# adapter export on both weight sync (checksum-verified) and --save PEFT
# export. The logprobs checker is disabled like the other pruned-toy CIs: the
# toy's rollout entropy legitimately exceeds the checker's real-model bound.

register_cuda_ci(
    est_time=700, suite="stage-c-8-gpu-h100", labels=["megatron", "model-scripts", "lora"], hardware=["hopper"]
)

_EXPECTED_PEFT_KEYS = {
    f"base_model.model.language_model.model.layers.{layer}.self_attn.{proj}.{factor}.weight"
    for layer in (0, 1)
    for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
    for factor in ("lora_A", "lora_B")
}


def _save_dir(args: ScriptArgs) -> str:
    return f"{args.output_dir}/kimi-k25-2layer-lora-native-ci/{args.run_id}"


def _args() -> ScriptArgs:
    args = ScriptArgs.from_env(
        model_name="Kimi-K2.5-2layer",
        model_dir="/root/models",
        num_nodes=1,
        num_gpus_per_node=8,
        pipeline_model_parallel_size=2,
        num_rollout=2,
        enable_wandb=False,
    )
    args.extra_args = (
        "--ci-test --no-enable-sample-ownership-checker --ci-disable-logprobs-checker "
        "--check-weight-update-skip-list vision_tower. mm_projector. "
        f"--save {_save_dir(args)} --save-interval 2 "
    )
    return args


def _verify_saved_adapter(save_dir: str) -> None:
    adapter_dirs = sorted(glob.glob(f"{save_dir}/iter_*/adapter"))
    assert adapter_dirs, f"--save wrote no adapter under {save_dir}"
    for adapter_dir in adapter_dirs:
        assert os.path.isfile(f"{adapter_dir}/adapter_config.json"), adapter_dir
        with safe_open(f"{adapter_dir}/adapter_model.safetensors", framework="pt") as f:
            keys = set(f.keys())
        assert keys == _EXPECTED_PEFT_KEYS, (
            f"unexpected PEFT keys in {adapter_dir}: "
            f"missing={sorted(_EXPECTED_PEFT_KEYS - keys)}, extra={sorted(keys - _EXPECTED_PEFT_KEYS)}"
        )


def prepare(args: ScriptArgs):
    _prepare(args)


def execute(args: ScriptArgs):
    save_dir = _save_dir(args)
    shutil.rmtree(save_dir, ignore_errors=True)
    try:
        _train(args)
        _verify_saved_adapter(save_dir)
    finally:
        shutil.rmtree(save_dir, ignore_errors=True)


if __name__ == "__main__":
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    args = _args()
    prepare(args)
    execute(args)
