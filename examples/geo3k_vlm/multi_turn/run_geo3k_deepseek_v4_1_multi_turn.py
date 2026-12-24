"""Multi-turn geo3k image RL for DeepSeek-V4.1 in token space through the TITO session server.

This launcher wires DeepSeek-V4.1's multimodal provider (frozen vision tower, THD packing, image Engram/routing rules)
onto ``examples.geo3k_vlm.multi_turn.session_rollout`` through Miles Session Server v2 (``--use-session-server v2``,
``--tito-model deepseekv41``, ``--session-fit-max-seq-len``). Defaults mirror the validated 8-GPU colocated BF16 LoRA
geo3k run (``rank=16``, ``alpha=32``, ``lr=3e-5``, ``batch=32x8=256``, ``max_seq_len=6144``, R3 + deterministic mode).

Prerequisites:
    - A BF16 multimodal DeepSeek-V4.1 HF checkpoint with vision weights kept, present at ``--hf-checkpoint``
      (defaults to ``<model_dir>/DeepSeek-V4.1-bf16-mm``) on every node.
    - An SGLang build supporting DeepSeek-V4.1 and ``--enable-token-space-processor``.
    - ``--data-dir`` mounted on every SGLang engine and trainer rank so ``--shared-media-dir`` is shared.

Args:
    --hf-checkpoint: Path to the BF16 multimodal DeepSeek-V4.1 HF checkpoint.
    --train-mode: ``lora`` (default) or ``full``.
    --max-seq-len: Training sequence length cap (default 6144); `--session-fit-max-seq-len` budgets each turn's reply before new image expansion, and collection truncates to this cap.
    --num-rollout: Training rollouts (default 100).
    --num-gpus-per-node: GPUs per node (auto-detected from ``--hardware`` when omitted).

Example:
    python examples/geo3k_vlm/multi_turn/run_geo3k_deepseek_v4_1_multi_turn.py --hf-checkpoint /root/models/DeepSeek-V4.1-bf16-mm
"""

from dataclasses import dataclass, field
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

DATASET = "VeraIsHere/geo3k_imgurl_processed"
_MEGATRON_MODEL_TYPE = {"DeepSeek-V4.1": "deepseek-v4.1", "DeepSeek-V4.1-4layer": "deepseek-v4.1-4layer"}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = U.create_run_id()
    model_name: Literal["DeepSeek-V4.1", "DeepSeek-V4.1-4layer"] = "DeepSeek-V4.1"
    hf_checkpoint: str | None = None
    data_dir: str = "/root/datasets"
    model_dir: str = "/root/models"
    save_dir: str = "/root/models"
    megatron_path: str = "/root/Megatron-LM"

    train_mode: Literal["lora", "full"] = "lora"
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: str = "attn,mlp"
    experts_shared_outer_loras: bool = False
    exclude_modules: str | None = None
    lr: float | None = None

    num_gpus_per_node: int | None = None
    hardware: Literal["auto", "H200", "B200", "B300", "GB200", "GB300"] = "auto"
    tp_size: int = 4
    pp_size: int = 1
    cp_size: int = 1
    sequence_parallel: bool = True
    ep_size: int | None = None
    rollout_num_nodes: int = 0
    rollout_gpus_per_engine: int | None = None
    colocate_memory_peak_device: Literal["cpu", "gpu"] | None = None

    num_rollout: int = 100
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    global_batch_size: int | None = None
    over_sampling_batch_size: int = 512
    enable_dynamic_sampling: bool = True
    max_seq_len: int = 6144
    max_turns: int = 3
    thinking_mode: Literal["chat", "thinking"] = "chat"
    rollout_temperature: float = 0.8

    recompute: Literal["none", "full", "selective"] = "full"
    grad_reduce_bf16: bool = False
    check_weight_update: bool = True
    enable_r3: bool = True
    train_deterministic: bool = True
    save_interval: int = 50
    skip_saving: bool = False

    sglang_mem_fraction_static: float = 0.6
    sglang_cuda_graph: bool = True
    sglang_cuda_graph_max_bs: int = 128
    sglang_max_running_requests: int = 128
    sglang_radix_cache: bool = False
    sglang_engram_host_table: bool = False
    extra_args: str = ""

    colocate: bool = field(init=False)
    actor_num_nodes: int = field(init=False)
    actor_num_gpus_per_node: int = field(init=False)
    rollout_num_gpus: int = field(init=False)

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        self.num_gpus_per_node = self.num_gpus_per_node or U.NUM_GPUS_OF_HARDWARE[self.hardware]
        assert 0 <= self.rollout_num_nodes < self.num_nodes
        self.colocate = self.rollout_num_nodes == 0
        self.actor_num_nodes = self.num_nodes - self.rollout_num_nodes
        self.actor_num_gpus_per_node = self.num_gpus_per_node
        if self.ep_size is None:
            self.ep_size = self.actor_num_nodes * self.num_gpus_per_node // self.pp_size
        if self.colocate:
            self.rollout_num_gpus = self.num_nodes * self.num_gpus_per_node
            self.sglang_engram_host_table = True
        else:
            self.rollout_num_gpus = self.rollout_num_nodes * self.num_gpus_per_node
        if self.train_mode == "lora" and self.lora_rank <= 0:
            raise ValueError(f"--lora-rank must be positive when --train-mode=lora; got {self.lora_rank}.")
        if self.n_samples_per_prompt < 2:
            raise ValueError(
                "--n-samples-per-prompt must be >= 2 for mean-centered GRPO; " f"got {self.n_samples_per_prompt}."
            )
        if self.hf_checkpoint is None:
            self.hf_checkpoint = f"{self.model_dir}/{self.model_name}-bf16-mm"
        if self.exclude_modules is None and not self.experts_shared_outer_loras:
            self.exclude_modules = "*.ffn.experts.*"
        if self.lr is None:
            self.lr = 3e-5 if self.train_mode == "lora" else 1e-6

    @property
    def megatron_model_type(self) -> str:
        return _MEGATRON_MODEL_TYPE[self.model_name]


def _parallel_args(args: ScriptArgs) -> str:
    return (
        f"--tensor-model-parallel-size {args.tp_size} "
        f"--pipeline-model-parallel-size {args.pp_size} "
        f"--context-parallel-size {args.cp_size} "
        f"{'--allgather-cp ' if args.cp_size > 1 else ''}"
        f"{'--sequence-parallel ' if args.sequence_parallel else ''}"
        f"--expert-model-parallel-size {args.ep_size} "
        "--expert-tensor-parallel-size 1 "
    )


def prepare(args: ScriptArgs):
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    backend.hf_download_dataset(DATASET, data_dir=args.data_dir)


def execute(args: ScriptArgs):
    backend = args.create_backend()
    is_lora = args.train_mode == "lora"
    data_dir = f"{args.data_dir}/geo3k_imgurl_processed"
    load_save_path = f"{args.save_dir}/{args.run_id}/checkpoints"

    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} "
        f"--ref-load {args.hf_checkpoint} "
        "--custom-model-provider-path miles_plugins.models.deepseek_v4_1.mm_towers.deepseek_v4_1_mm_model_provider "
    )
    if not args.skip_saving:
        ckpt_args += (
            f"--load {load_save_path} "
            f"--save {load_save_path} "
            f"--save-interval {args.save_interval} "
            f"--save-retain-interval {args.save_interval} "
        )

    lora_args = ""
    if is_lora:
        exclude_arg = f'--exclude-modules "{args.exclude_modules}" ' if args.exclude_modules else ""
        experts_arg = "--experts-shared-outer-loras " if args.experts_shared_outer_loras else ""
        lora_args = (
            f"--lora-rank {args.lora_rank} "
            f"--lora-alpha {args.lora_alpha} "
            f'--target-modules "{args.target_modules}" '
            f"{exclude_arg}"
            f"{experts_arg}"
            "--no-gradient-accumulation-fusion "
            # host mirror of the rollout base, so releasing it does not re-ship the base every step
            "--lora-base-cpu-backup "
            "--check-lora-weight-equal "
        )

    rollout_args = (
        f"--prompt-data {data_dir}/train.parquet "
        "--input-key problem "
        "--label-key answer "
        """--multimodal-keys '{"image": "images"}' """
        f"--shared-media-dir {data_dir}/media "
        "--rm-type math "
        f"""--apply-chat-template-kwargs '{{"thinking_mode": "{args.thinking_mode}"}}' """
        "--custom-generate-function-path examples.geo3k_vlm.multi_turn.session_rollout.generate "
        f"--max-turns {args.max_turns} "
        "--rollout-interaction-env-path examples.geo3k_vlm.multi_turn.env_geo3k "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--rollout-temperature {args.rollout_temperature} "
        f"{f'--global-batch-size {args.global_batch_size} ' if args.global_batch_size is not None else '--num-steps-per-rollout 1 '}"
        "--balance-data "
        f"--rollout-max-response-len {args.max_seq_len} "
        f"--max-seq-len {args.max_seq_len} "
    )
    if args.enable_dynamic_sampling:
        rollout_args += (
            f"--over-sampling-batch-size {args.over_sampling_batch_size} "
            "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std "
        )

    # The TITO session server renders the DeepSeek-V4.1 template from message dicts, keeps expanded media
    # checkpoints across turns, fits each turn to --max-seq-len, injects lora_path, and manages incremental R3.
    session_args = (
        "--use-session-server v2 "
        "--session-fit-max-seq-len "
        "--tito-model deepseekv41 "
        "--custom-agent-function-path examples.geo3k_vlm.multi_turn.session_rollout.run_agent "
        "--custom-agent-function-mode inline "
    )

    multimodal_args = (
        "--multimodal-token-space-processing "
        "--trainer-mm-processor-worker-num 4 --trainer-mm-io-worker-num 4 "
        "--sglang-enable-token-space-processor "
        "--sglang-mm-processor-worker-num 8 "
        "--sglang-mm-enable-dp-encoder "
        "--sglang-enable-token-space-preprocess-cache "
        f"--sglang-token-space-preprocess-cache-dir {data_dir}/feature_cache "
        "--sglang-mm-preprocess-cache-size-mb 16384 "
        "--sglang-token-space-preprocess-cache-trust-url "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )

    optimizer_args = (
        "--optimizer adam "
        f"--lr {args.lr} "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    perf_args = _parallel_args(args) + "--micro-batch-size 1 "

    engine_gpus = args.rollout_gpus_per_engine or args.num_gpus_per_node
    sglang_args = (
        f"--rollout-num-gpus-per-engine {engine_gpus} "
        f"--sglang-tp-size {engine_gpus} "
        "--sglang-dp-size 1 "
        f"--sglang-ep-size {engine_gpus} "
        "--sglang-attention-backend dsv4 "
        "--sglang-moe-runner-backend auto "
        "--sglang-reasoning-parser deepseek-v41 "
        f"{f'--sglang-cuda-graph-max-bs-decode {args.sglang_cuda_graph_max_bs} ' if args.sglang_cuda_graph else '--sglang-disable-decode-cuda-graph --sglang-disable-prefill-cuda-graph '}"
        f"--sglang-max-running-requests {args.sglang_max_running_requests} "
        f"{'' if args.sglang_radix_cache else '--sglang-disable-radix-cache '}"
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        "--router-health-success-threshold 1 "
        "--router-health-check-interval-secs 15 "
        "--router-health-failure-threshold 40 "
    )
    if is_lora:
        sglang_args += f"--sglang-lora-backend triton --sglang-max-lora-rank {args.lora_rank} "
    if args.sglang_engram_host_table:
        replication = "none" if engine_gpus > args.num_gpus_per_node else "per_node"
        sglang_args += f'--sglang-engram-config \'{{"placement": "cpu", "replication": "{replication}"}}\' '

    extra_env_vars = {
        "SGLANG_SKIP_CHECKPOINT_LOAD_CHECK": "1",
        "NCCL_CUMEM_ENABLE": "1",
        "SGLANG_DSV4_FP4_EXPERTS": "0",
        "SGLANG_HEALTH_CHECK_TIMEOUT": "900",
        "SGLANG_DG_CACHE_DIR_PER_PROCESS": "1",
        "TILELANG_CACHE_DIR": "/tmp/tilelang_cache",
        "TRITON_CACHE_DIR": "/tmp/triton_cache",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
        "SGLANG_OPT_FP8_WO_A_GEMM": "0",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
        "SGLANG_OPT_FUSE_WQA_WKV": "0",
        "SGLANG_DISABLE_MULTIMEM_AG": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "PYTHONFAULTHANDLER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    }

    peak_device = args.colocate_memory_peak_device or ("gpu" if args.hardware == "GB300" else "cpu")
    # checking the full weights makes every LoRA sync re-send the whole base
    check_base_weights = args.check_weight_update and not is_lora
    misc_args = (
        f"--update-weight-buffer-size {1 * 1024 ** 3} "
        f"--actor-num-nodes {args.actor_num_nodes} "
        f"--actor-num-gpus-per-node {args.actor_num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--train-memory-margin-bytes 3221225472 "
        f"{'--grad-reduce-in-bf16' if args.grad_reduce_bf16 else '--accumulate-allreduce-grads-in-fp32'} "
        f"{f'--colocate --colocate-memory-peak-device {peak_device} ' if args.colocate else f'--rollout-num-gpus {args.rollout_num_gpus} '}"
        "--dsv4-impl miles "
        "--model-name deepseekv41 "
        "--qkv-format thd "
        "--moe-router-freeze-gate "
        "--freeze-e-score-correction-bias "
        f"{'--check-weight-update-equal --check-weight-update-skip-list engram_hasher. engram.embed. ' if check_base_weights else ''}"
        "--rollout-health-check-interval 300 "
        "--rollout-health-check-timeout 300 "
        "--transformer-impl transformer_engine "
        "--bf16 "
    )
    if args.recompute == "full":
        misc_args += "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    elif args.recompute == "selective":
        misc_args += "--recompute-granularity selective --recompute-modules moe mlp "
    if args.enable_r3:
        misc_args += "--use-rollout-routing-replay "
    if 129280 % (64 * args.tp_size):
        misc_args += f"--make-vocab-size-divisible-by {256 // args.tp_size} "
    if args.train_deterministic:
        misc_args += "--deterministic-mode "
        extra_env_vars |= {
            "NCCL_ALGO": "Ring",
            "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }

    train_args = (
        f"{ckpt_args} "
        f"{lora_args} "
        f"{rollout_args} "
        f"{session_args} "
        f"{multimodal_args} "
        f"{grpo_args} "
        f"{optimizer_args} "
        f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{perf_args} "
        f"{sglang_args} "
        f"{misc_args} "
        f"{args.extra_args} "
    )

    backend.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        extra_env_vars=extra_env_vars,
        megatron_path=args.megatron_path,
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
