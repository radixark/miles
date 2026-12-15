"""Ergo RL launcher: full-parameter or LoRA GRPO with a bf16 Megatron trainer and quantized sglang rollout.

Blackwell defaults to online-MXFP8 DeepGEMM rollout; H200 defaults to MXFP4 Marlin rollout and FA3 attention.
Requires a bf16 or MXFP4 Ergo checkpoint at {model_dir}/{model_name}; prepare-download fetches the bf16 export
(Ergo-4layer is its first four layers: the dense layer 0, MoE layers 1-3 with all 256 experts, layer 3 global;
Ergo-4layer-64experts keeps the first 64 routed experts of each MoE layer).

Args:
    --model-name: Ergo, Ergo-4layer or Ergo-4layer-64experts
    --recipe: dapo-math-lora (the day-0 example: LoRA r32/a64 on dapo-math, AIME eval every 10 steps, 100 steps)
    --hf-checkpoint: the bf16 or MXFP4 Ergo checkpoint, default {model_dir}/{model_name}
    --train-mode: full, or lora (attention wqkv/wo, the shared expert and the routed experts); --lora-train-only keeps
        serving the base
    --no-lora-routed-experts: adapt attention and the shared expert only, without per-expert A and B
    --rollout-bf16 / --no-rollout-fp32-lm-head: serve the experts unquantized / the lm head in bf16
    --mode: debug_minimal trains with SGD on a few short samples
    --tp-size-override / --ep-size-override / --pipeline-parallel-size / --context-parallel-size: the trainer layout;
        experts shard over every GPU of a pipeline stage, CP ranks included
    --rollout-tp-size: GPUs per sglang engine, which is also its EP size
    --no-offload-train: keep the trainer on the GPUs, e.g. the toy rehearsing the full model's 4-node layout

python scripts/run_ergo.py prepare-download --model-name Ergo-4layer
python scripts/run_ergo.py prepare-torch-dist --model-name Ergo-4layer
python scripts/run_ergo.py train --model-name Ergo-4layer --mode debug_minimal
python scripts/run_ergo.py train --model-name Ergo-4layer --mode debug_minimal --train-mode lora
MILES_SCRIPT_EXTERNAL_RAY=1 python scripts/run_ergo.py train --model-name Ergo --recipe dapo-math-lora \
    --hardware GB300 --num-nodes 4 --hf-checkpoint /path/to/ergo
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

_HF_REPO = {
    "Ergo": "Amazon-FMR/Ergo-bf16",
    "Ergo-4layer": "Pinaster/Ergo-4layer",
    "Ergo-4layer-64experts": "Pinaster/Ergo-4layer-64experts",
}
_MEGATRON_MODEL_TYPE = {
    "Ergo": "ergo",
    "Ergo-4layer": "ergo-4layer",
    "Ergo-4layer-64experts": "ergo-4layer-64experts",
}
_NUM_LAYERS = {"Ergo": 64, "Ergo-4layer": 4, "Ergo-4layer-64experts": 4}
_NUM_QUERY_GROUPS = 8
_NUM_EXPERTS = {"Ergo": 256, "Ergo-4layer": 256, "Ergo-4layer-64experts": 64}
# validated on 4 GB300 nodes: trainer TP8/EP16, one TP16/EP16 engine
_FULL_MODEL_GPUS = 16
# the day-0 adapter; all-linear adds the routed experts
_ATTENTION_AND_SHARED_EXPERT_TARGETS = (
    "attn,model.layers.*.feed_forward.shared_up_proj,model.layers.*.feed_forward.shared_down_proj"
)


@dataclass(frozen=True)
class _Recipe:
    task: str
    reward_model: str
    train_mode: str
    lora_rank: int
    lora_alpha: int
    rollout_batch_size: int
    n_samples_per_prompt: int
    rollout_max_response_len: int
    global_batch_size: int
    lr: float
    num_rollout: int
    eval_interval: int
    sglang_enable_shared_experts_attn_tp: bool


# the day-0 example: LoRA GRPO on dapo-math with AIME eval, as Kimi K3's validated LoRA run
_RECIPES = {
    "dapo-math-lora": _Recipe(
        task="dapo-math",
        reward_model="deepscaler",
        train_mode="lora",
        lora_rank=32,
        lora_alpha=64,
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        rollout_max_response_len=4096,
        global_batch_size=64,
        lr=1e-5,
        num_rollout=100,
        eval_interval=10,
        # shards the shared expert over the engine's TP group: 15.7 GiB/GPU off the 240 GiB handoff peak
        sglang_enable_shared_experts_attn_tp=True,
    )
}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    mode: Literal["normal", "debug_minimal"] = "normal"
    run_id: str = U.create_run_id()
    model_name: Literal["Ergo", "Ergo-4layer", "Ergo-4layer-64experts"] = "Ergo-4layer"
    # fills every recipe field left unset below
    recipe: Literal["custom", "dapo-math-lora"] = "custom"
    train_mode: Literal["full", "lora"] | None = None
    task: Literal["gsm8k", "dapo-math"] | None = None
    hardware: Literal["auto", "H200", "B200", "B300", "GB200", "GB300"] = "auto"
    num_gpus_per_node: int | None = None

    data_dir: str = "/root/datasets"
    model_dir: str = "/root/models"
    # None: {model_dir}/{model_name}
    hf_checkpoint: str | None = None
    save_dir: str = "/personal/checkpoints"
    megatron_path: str = "/root/Megatron-LM"

    pipeline_parallel_size: int = 1
    context_parallel_size: int = 1
    tp_size_override: int | None = None
    ep_size_override: int | None = None
    rollout_tp_size: int | None = None
    # None: offload, except the resident full-parameter toy
    offload_train: bool | None = None
    # serve the experts in bf16 instead of MXFP8 (Blackwell) / MXFP4 (H200), to isolate quantization gaps
    rollout_bf16: bool = False
    # the engine's lm head in fp32; the trainer's logits are bf16
    rollout_fp32_lm_head: bool = True
    sglang_context_length: int = 32768
    sglang_chunked_prefill_size: int = 8192
    sglang_enable_shared_experts_attn_tp: bool | None = None

    reward_model: Literal["deterministic_random", "deepscaler", "math"] | None = None
    num_rollout: int | None = None
    rollout_batch_size: int | None = None
    n_samples_per_prompt: int | None = None
    rollout_max_response_len: int | None = None
    global_batch_size: int | None = None
    max_tokens_per_gpu: int | None = None
    lr: float | None = None
    eval_interval: int | None = None
    skip_saving: bool = False

    # adapters on attention wqkv/wo, the shared expert and the routed experts, the projections the engine serves LoRA on
    lora_rank: int | None = None
    lora_alpha: int | None = None
    # train the adapter but keep serving the frozen base, the unserved leg of a served/unserved A/B
    lora_train_only: bool = False
    # None: on for LoRA, the routed-expert adapter the day-0 recipe is validated with
    lora_routed_experts: bool | None = None

    # None: on for the full-parameter toy, whose base sync every rollout can afford to verify
    check_weight_update_equal: bool | None = None
    # None: on for a served adapter
    check_lora_weight_equal: bool | None = None
    # replay the rollout's expert choice in the trainer; without it the train/rollout KL is ~4x higher
    enable_r3: bool = True
    extra_args: str = ""

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        self.num_gpus_per_node = self.num_gpus_per_node or U.NUM_GPUS_OF_HARDWARE[self.hardware]
        if self.recipe != "custom":
            for name, value in vars(_RECIPES[self.recipe]).items():
                if getattr(self, name) is None:  # config-access-exempt: the recipe names ScriptArgs fields
                    setattr(self, name, value)
        if self.train_mode is None:
            self.train_mode = "full"
        if self.task is None:
            self.task = "dapo-math"
        if self.lora_rank is None:
            self.lora_rank = 32
        if self.lora_alpha is None:
            self.lora_alpha = 32
        if self.hf_checkpoint is None:
            self.hf_checkpoint = f"{self.model_dir}/{self.model_name}"
        if self.rollout_tp_size is None:
            # the full model's MXFP8 engine needs 16 GPUs' HBM beside the offloaded trainer's handoff
            self.rollout_tp_size = min(_NUM_QUERY_GROUPS, self.num_gpus) if self.is_4layer else _FULL_MODEL_GPUS
        if self.offload_train is None:
            self.offload_train = not self.resident_trainer
        if self.lr is None:
            self.lr = 1e-5 if self.is_lora else 1e-6
        if self.check_weight_update_equal is None:
            self.check_weight_update_equal = self.is_4layer and not self.is_lora
        if self.lora_routed_experts is None:
            self.lora_routed_experts = self.is_lora
        if self.check_lora_weight_equal is None:
            self.check_lora_weight_equal = self.is_lora and not self.lora_train_only
        if self.lora_train_only and not self.is_lora:
            raise ValueError("--lora-train-only needs --train-mode lora")
        if self.lora_routed_experts and not self.is_lora:
            raise ValueError("--lora-routed-experts needs --train-mode lora")

        num_experts = _NUM_EXPERTS[self.model_name]
        if self.num_gpus % self.rollout_tp_size != 0 or num_experts % self.rollout_tp_size != 0:
            raise ValueError(
                f"rollout_tp_size {self.rollout_tp_size} must divide {self.num_gpus} GPUs and {num_experts} experts"
            )
        # CP is all-to-all (Ulysses), the only Transformer Engine CP that takes both THD and a sliding window:
        # each CP rank attends with its share of the TP rank's KV heads over the whole sequence
        if _NUM_QUERY_GROUPS % (self.tensor_parallel_size * self.context_parallel_size):
            raise ValueError(
                f"TP{self.tensor_parallel_size} x CP{self.context_parallel_size} does not divide the "
                f"{_NUM_QUERY_GROUPS} KV heads"
            )
        model_parallel = self.tensor_parallel_size * self.pipeline_parallel_size * self.context_parallel_size
        if (
            self.num_gpus % model_parallel != 0
            or (self.num_gpus // self.pipeline_parallel_size) % self.expert_parallel_size
        ):
            raise ValueError(
                f"TP{self.tensor_parallel_size} PP{self.pipeline_parallel_size} CP{self.context_parallel_size} "
                f"EP{self.expert_parallel_size} does not tile {self.num_gpus} GPUs"
            )
        if self.is_4layer:
            return
        if self.num_gpus != _FULL_MODEL_GPUS and (self.tp_size_override is None or self.ep_size_override is None):
            raise NotImplementedError(
                f"The full-model layout is validated on {_FULL_MODEL_GPUS} GPUs; pass --tp-size-override and "
                f"--ep-size-override for {self.num_gpus}"
            )

    @property
    def is_hopper(self) -> bool:
        return self.hardware == "H200"

    @property
    def hopper_mxfp4(self) -> bool:
        return self.is_hopper and not self.rollout_bf16

    @property
    def is_lora(self) -> bool:
        return self.train_mode == "lora"

    @property
    def resident_trainer(self) -> bool:
        """The full-parameter toy trainer (bf16 params, fp32 grads and masters: ~188 GB/GPU at TP4/EP4) backed up to
        pinned host memory overflows the node's ~944 GB, so it stays on the GPUs and the engine takes 20% of HBM."""
        return self.is_4layer and not self.is_lora

    @property
    def is_4layer(self) -> bool:
        return _NUM_LAYERS[self.model_name] == 4

    @property
    def num_gpus(self) -> int:
        return self.num_nodes * self.num_gpus_per_node

    @property
    def megatron_model_type(self) -> str:
        return _MEGATRON_MODEL_TYPE[self.model_name]

    @property
    def tensor_parallel_size(self) -> int:
        if self.tp_size_override is not None:
            return self.tp_size_override
        return min(_NUM_QUERY_GROUPS, self.num_gpus)

    @property
    def expert_parallel_size(self) -> int:
        if self.ep_size_override is not None:
            return self.ep_size_override
        return self.num_gpus // self.pipeline_parallel_size


def _download_dataset(args: ScriptArgs) -> None:
    backend = args.create_backend()
    if args.task == "gsm8k":
        backend.hf_download_dataset("zhuzilin/gsm8k", data_dir=args.data_dir)
    else:
        backend.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=args.data_dir)
    if args.eval_interval is not None:
        backend.hf_download_dataset("zhuzilin/aime-2024", data_dir=args.data_dir)


@app.command()
@U.dataclass_cli
def prepare_data(args: ScriptArgs) -> None:
    _download_dataset(args)


def _prepare_download(args: ScriptArgs) -> None:
    """bf16 checkpoint + task datasets. Idempotent: hf skips existing blobs."""
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    if args.hf_checkpoint == f"{args.model_dir}/{args.model_name}":
        backend.exec_command_cpu(f"hf download {_HF_REPO[args.model_name]} --local-dir {args.hf_checkpoint}")
    _download_dataset(args)


@app.command()
@U.dataclass_cli
def prepare_download(args: ScriptArgs) -> None:
    _prepare_download(args)


def _prepare_torch_dist(args: ScriptArgs) -> None:
    """bf16 export -> torch_dist; the output re-shards at load."""
    if not args.is_4layer:
        raise NotImplementedError("The full model (2.2 TB bf16) needs a multi-node conversion that is not wired yet")
    # EP alone shards the routed experts that dominate the toy
    backend = args.create_backend()
    backend.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=args.num_gpus_per_node,
        extra_args=(
            "--bf16 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 "
            f"--expert-model-parallel-size {args.num_gpus_per_node} --expert-tensor-parallel-size 1 "
            "--megatron-to-hf-mode raw "
        ),
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
    )


@app.command()
@U.dataclass_cli
def prepare_torch_dist(args: ScriptArgs) -> None:
    _prepare_torch_dist(args)


def _train(args: ScriptArgs) -> None:
    if args.hopper_mxfp4 and args.lora_routed_experts and not args.lora_train_only:
        raise ValueError(
            "H200 MXFP4 Marlin rollout does not support serving Ergo routed-expert LoRA; "
            "pass --no-lora-routed-experts, use --rollout-bf16 with a BF16 checkpoint, or run on Blackwell"
        )
    is_debug = args.mode == "debug_minimal"
    if args.task == "gsm8k":
        dataset, input_key = Path(args.data_dir) / "gsm8k" / "train.parquet", "messages"
    else:
        dataset, input_key = Path(args.data_dir) / "dapo-math-17k" / "dapo-math-17k.jsonl", "prompt"

    # the full model and H200 MXFP4 loads read the trainer base straight from --hf-checkpoint via mbridge expert slabs
    ref_load = (
        f"{args.model_dir}/{args.model_name}_torch_dist"
        if args.is_4layer and not args.hopper_mxfp4
        else args.hf_checkpoint
    )
    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} "
        f"--ref-load {ref_load} "
        "--megatron-to-hf-mode raw "
        "--model-name ergo "
    )

    reward_model = args.reward_model or (
        "math" if args.task == "gsm8k" else ("deterministic_random" if is_debug else "deepscaler")
    )
    num_rollout = args.num_rollout if args.num_rollout is not None else (3 if is_debug else 3000)
    rollout_batch_size = args.rollout_batch_size if args.rollout_batch_size is not None else (8 if is_debug else 32)
    n_samples_per_prompt = (
        args.n_samples_per_prompt if args.n_samples_per_prompt is not None else (4 if is_debug else 8)
    )
    rollout_max_response_len = (
        args.rollout_max_response_len if args.rollout_max_response_len is not None else (1024 if is_debug else 8192)
    )
    global_batch_size = args.global_batch_size if args.global_batch_size is not None else (32 if is_debug else 256)
    rollout_args = (
        f"--prompt-data {dataset} "
        f"--input-key {input_key} "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--balance-data "
        f"--rm-type {reward_model} "
        f"--num-rollout {num_rollout} "
        f"--rollout-batch-size {rollout_batch_size} "
        f"--n-samples-per-prompt {n_samples_per_prompt} "
        f"--rollout-max-response-len {rollout_max_response_len} "
        "--rollout-temperature 1 "
        # the response keeps the CONTROL pieces the reward finds the answer by
        "--custom-generate-function-path miles_plugins.models.ergo.rollout.generate "
        f"--global-batch-size {global_batch_size} "
    )
    if args.eval_interval is not None:
        # AIME with the sampling Ergo is served with
        rollout_args += (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data aime {Path(args.data_dir) / 'aime-2024' / 'aime-2024.jsonl'} "
            "--eval-input-key prompt "
            "--n-samples-per-eval-prompt 1 "
            "--eval-temperature 1.0 "
            "--eval-top-p 0.99 "
            f"--eval-max-response-len {rollout_max_response_len} "
        )

    max_tokens_per_gpu = (
        args.max_tokens_per_gpu if args.max_tokens_per_gpu is not None else (4096 if args.is_4layer else 8192)
    )
    perf_args = (
        f"--tensor-model-parallel-size {args.tensor_parallel_size} "
        "--sequence-parallel "
        f"--pipeline-model-parallel-size {args.pipeline_parallel_size} "
        f"--context-parallel-size {args.context_parallel_size} "
        f"--expert-model-parallel-size {args.expert_parallel_size} "
        # the expert output norm needs each expert's whole output
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {max_tokens_per_gpu} "
    )
    if args.context_parallel_size > 1:
        perf_args += "--cp-comm-type a2a "

    optimizer_args = (
        f"--optimizer sgd --sgd-momentum 0 --lr {args.lr} --lr-decay-style constant --weight-decay 0 "
        if is_debug
        else (
            f"--optimizer adam --lr {args.lr} --lr-decay-style constant "
            "--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 "
            "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "
        )
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.0 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.0 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )
    if args.enable_r3:
        grpo_args += "--use-rollout-routing-replay "

    # Each expert must produce its full output before the per-expert norm, so engine EP equals engine TP.
    sglang_args = (
        f"--rollout-num-gpus-per-engine {args.rollout_tp_size} "
        f"--sglang-ep-size {args.rollout_tp_size} "
        f"--sglang-moe-runner-backend {'marlin' if args.hopper_mxfp4 else 'deep_gemm'} "
        # all-reduce EP, the backend validated for serving (Ergo otherwise picks DeepEP v2 when EP > 1)
        "--sglang-moe-a2a-backend none "
        f"--sglang-attention-backend {'fa3' if args.is_hopper else 'trtllm_mha'} "
        f"--sglang-mem-fraction-static {0.2 if args.resident_trainer else 0.7} "
        f"--sglang-context-length {args.sglang_context_length} "
        f"--sglang-chunked-prefill-size {args.sglang_chunked_prefill_size} "
        # the full-attention layers keep every token; the sliding-window pool needs only a window per request
        "--sglang-swa-full-tokens-ratio 0.05 "
        # the engine's weight-update endpoints require it; the key only has to agree between miles and its engines
        f"--sglang-admin-api-key ergo-{args.run_id} "
    )
    if not args.rollout_bf16:
        sglang_args += f"--sglang-quantization {'mxfp4' if args.is_hopper else 'mxfp8'} "
    if args.rollout_fp32_lm_head:
        sglang_args += "--sglang-enable-fp32-lm-head "
    if args.sglang_enable_shared_experts_attn_tp:
        sglang_args += "--sglang-enable-shared-experts-attn-tp "

    misc_args = (
        "--accumulate-allreduce-grads-in-fp32 "
        "--colocate "
        f"--{'' if args.offload_train else 'no-'}offload-train "
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
    )
    if not args.is_4layer:
        # H200 cannot hold both copies on the GPU during colocated handoff; keep their overlap in host memory.
        misc_args += f"--colocate-memory-peak-device {'cpu' if args.is_hopper else 'gpu'} "
    if not args.rollout_bf16:
        # Quantized rollout weights need not match the trainer's storage format.
        misc_args += "--check-weight-update-allow-quant-error "
    if args.check_weight_update_equal:
        misc_args += "--check-weight-update-equal "
    if not args.skip_saving:
        misc_args += f"--save {args.save_dir}/{args.run_id} --save-interval 50 "

    lora_args = ""
    if args.is_lora:
        lora_args = (
            f"--lora-rank {args.lora_rank} "
            f"--lora-alpha {args.lora_alpha} "
            f"--target-modules {'all-linear' if args.lora_routed_experts else _ATTENTION_AND_SHARED_EXPERT_TARGETS} "
            "--no-gradient-accumulation-fusion "
            # host mirror of the rollout base, so releasing it does not re-ship the frozen base every step
            "--lora-base-cpu-backup "
            "--sglang-lora-backend csgmv "
        )
        if args.lora_train_only:
            lora_args += "--lora-train-only "
        if args.check_lora_weight_equal:
            lora_args += "--check-lora-weight-equal "

    train_args = (
        f"{ckpt_args} "
        f"{lora_args} "
        f"{rollout_args} "
        f"{perf_args} "
        f"{grpo_args} "
        f"{optimizer_args} "
        f"{sglang_args} "
        f"{misc_args} "
        f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{args.extra_args} "
    )
    backend = args.create_backend()
    backend.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        extra_env_vars={
            "NCCL_TIMEOUT": "3600",
            # sglang's membind pins the whole TMS host backup to one NUMA node, which cannot hold it
            "SGLANG_NUMA_BIND_V2": "0",
        },
        megatron_path=args.megatron_path,
    )


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs) -> None:
    _train(args)


if __name__ == "__main__":
    app()
