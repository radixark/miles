"""GLM LoopLM 754B GRPO LoRA training, colocated SGLang rollout, on Megatron (TP, CP, EP) or torchtitan (FSDP + EP).

The engines and the trainer both load ``zai-org/GLM-5.4-BF16``. FP8 rollout is an option (``--engine-base fp8``):
``prepare`` converts the FP8 checkpoint from the bf16 one, and the trainer then loads that checkpoint's bf16 cast, or on
torchtitan with ``--train-base fp8`` the FP8 checkpoint itself, keeping the frozen base in FP8 and dequantizing where it
is used (W8A16). Either way the trainer's base holds the weights the engines serve. A weight sync sends the adapters
only, and the engines keep the frozen base on the host across the rollout / training swap. Training replays the rollout's expert routing; the indexer top-k is not replayed (its host
buffers do not fit beside a 754B trainer). On Megatron the model is miles' own spec
(``scripts/models/glm5.4-754B.py``, the raw weight conversion) or, with ``--megatron-to-hf-mode bridge``,
Megatron-Bridge with Megatron-Core's DSA; see ``docs/models/glm/glm5-4.md``.

Requires:
  * ``zai-org/GLM-5.4-BF16`` (1.5 TB) at ``{model_dir}/GLM-5.4-BF16`` on every node. ``zai-org/GLM-5.4`` is MXFP8,
    which H200 cannot serve;
  * for FP8 rollout, the checkpoint that ``prepare --engine-base fp8`` converts to ``{model_dir}/GLM-5.4-FP8`` (0.76 TB,
    one scale per 128 x 128 block), and unless the train base is FP8 its bf16 cast in ``{model_dir}/GLM-5.4-FP8-bf16``
    (1.5 TB). Run it once per node when ``model_dir`` is node-local;
  * H200 nodes. The full model was run on 4 nodes x 8 GPUs with 1.95 TB of host memory each: 108-111 GB per GPU
    and 1.62 TB of host memory per node at 32 samples of up to 1024 response tokens;
  * for more than one node, a Ray cluster that already spans the nodes (``MILES_SCRIPT_EXTERNAL_RAY=1``), with
    ``MASTER_ADDR`` and ``--object-store-host`` set to the head node's address, which every node must reach.

Args:
    --model-name: ``GLM-5.4`` (754B, 4 nodes) or its 15-layer cut
        ``GLM-5.4-15layer-16experts-bf16`` (1 node, plumbing only; not published).
    --model-dir / --data-dir: where the checkpoints and the dataset live.
    --reward: ``deepscaler`` scores the answers; ``random`` only exercises the rollout / training alignment.
    --num-rollout, --rollout-batch-size, --n-samples-per-prompt, --global-batch-size, --rollout-max-response-len,
    --seq-length: the size of a rollout and of a training step.
    --loss-type: ``policy_loss`` (GRPO) or ``score_centering``, which centers the policy gradient on the rollout's
        top-128 log-probs with clipped importance weights (TIS) and drops the per-group reward normalization.
    --length-penalty-coeff: above 0, a correct answer's training reward shrinks with its length relative to the
        shortest correct answer of its prompt; ``rollout/raw_reward`` stays the unshaped score.
    --lr: Adam's constant learning rate.
    --lora-routed-experts: also adapt every routed expert. torchtitan only.
    --check-lora-weight-equal / --no-check-lora-weight-equal: compare the SHA-256 of every synced adapter tensor.
    --eval-interval: above 0, evaluate AIME 2024 before training and every ``eval_interval`` rollouts.
    --object-store-host: the address of the Mooncake master that holds the replayed routing.
    --save-interval / --skip-saving: the adapters and their optimizer state are saved under
        ``{output_dir}/{run_id}/checkpoints`` every ``save_interval`` rollouts.
    --optimizer-offload: keep the frozen base weights on the host during training; needed for 32K-token sequences.
    --engine-base: ``bf16`` (default) or ``fp8``. bf16 is served from one engine over every GPU, at 100 GB per GPU.
        FP8 rollouts are about 20% shorter, but the FP8 kernels also quantize the activations, which the trainer
        computes in bf16; that is most of the training/rollout logprob difference on the 754B model, and it grows as the
        policy trains.
    --train-base: ``bf16`` (default) or ``fp8``, which needs ``--engine-base fp8``. ``fp8`` needs no cast and holds
        about a quarter of the base's memory on the trainer (24 GB instead of 94 GB per GPU on the 754B layout).
        torchtitan only.
    --train-backend: ``megatron`` (default), at TP 2, CP 4 and the recipe's EP, or ``torchtitan``. A bf16 base leaves
        torchtitan less than 1 GiB on the fullest GPU of the 754B layout, so give it ``--train-base fp8`` for a long run.
    --megatron-to-hf-mode: on Megatron, ``raw`` (default) builds miles' own spec and loads bf16 weights; ``bridge``
        builds the model through Megatron-Bridge from the engines' checkpoint, dequantizing FP8 as it loads.

Example:
    python scripts/run_glm_loop_754b_lora.py prepare
    export MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=<head ip>
    python scripts/run_glm_loop_754b_lora.py train --object-store-host <head ip>
    python scripts/run_glm_loop_754b_lora.py train --object-store-host <head ip> --megatron-to-hf-mode bridge
    python scripts/run_glm_loop_754b_lora.py train --model-name GLM-5.4-15layer-16experts-bf16

    # FP8 rollout with an FP8 torchtitan base
    python scripts/run_glm_loop_754b_lora.py prepare --engine-base fp8 --train-backend torchtitan --train-base fp8
    python scripts/run_glm_loop_754b_lora.py train --object-store-host <head ip> \
        --engine-base fp8 --train-backend torchtitan --train-base fp8 --lora-routed-experts \
        --loss-type score_centering --length-penalty-coeff 0.1 --lr 1e-4 \
        --num-rollout 50 --rollout-batch-size 16 --n-samples-per-prompt 16 --global-batch-size 256 \
        --rollout-max-response-len 4096 --eval-interval 20 --no-check-lora-weight-equal
"""

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer

from miles.utils.external_utils import command_utils as U


@dataclass(frozen=True)
class Recipe:
    # the node count the model was run on; the trainer spans all of them
    num_nodes: int
    # directories under --model-dir: the released weights, and the FP8 ones converted from them (None: bf16 only)
    bf16_checkpoint: str
    fp8_checkpoint: str | None
    # GPUs of one engine. DP attention keeps every attention weight on every GPU, so bf16 spreads the experts wider
    bf16_engine_num_gpus: int
    fp8_engine_num_gpus: int
    # the trainer's expert-parallel degree; it divides the trainer's GPUs and the routed expert count
    ep_size: int
    # the scripts/models/ definition Megatron builds the model from
    megatron_model_type: str
    # KV pool of one engine rank, in tokens
    engine_max_total_tokens: int
    object_store_segment: str
    engine_extra_args: str = ""

    def sglang_args(self, *, lora_rank: int, engine_base: str, multimodal: bool = False) -> str:
        num_gpus = self.bf16_engine_num_gpus if engine_base == "bf16" else self.fp8_engine_num_gpus
        # Token-space multimodal runs require the default vision attention backend on both sides and DP-replicated
        # vision encoding to match the unsharded trainer vision tower; text-only runs never call the vision tower.
        mm_args = "--sglang-mm-enable-dp-encoder " if multimodal else "--sglang-mm-attention-backend triton_attn "
        return (
            f"--rollout-num-gpus-per-engine {num_gpus} "
            "--sglang-decode-log-interval 1000 "
            # the trainer is off the GPUs while the engines generate
            "--sglang-mem-fraction-static 0.7 "
            f"--sglang-attn-dp-size {num_gpus} "
            f"--sglang-ep-size {num_gpus} "
            "--sglang-moe-dense-tp-size 1 "
            "--sglang-enable-dp-lm-head "
            # a key per sample spreads the requests over the DP ranks; the default policy keeps requests that share
            # a prefix on one rank until it is 64 requests ahead, and every dapo prompt shares the template's prefix
            "--sglang-router-policy consistent_hashing "
            # the DSA backends the loop model was checked with against the HF reference
            "--sglang-dsa-topk-backend flashinfer "
            f"{mm_args}"
            f"--sglang-max-total-tokens {self.engine_max_total_tokens} "
            "--sglang-cuda-graph-max-bs-decode 64 "
            # adapters are served on the Triton MoE runner with the shared expert kept apart from the routed ones
            "--sglang-lora-backend triton "
            f"--sglang-max-lora-rank {lora_rank} "
            "--sglang-moe-runner-backend triton "
            "--sglang-disable-shared-experts-fusion "
            f"{self.engine_extra_args}"
        )


RECIPES = {
    "GLM-5.4": Recipe(
        num_nodes=4,
        bf16_checkpoint="GLM-5.4-BF16",
        fp8_checkpoint="GLM-5.4-FP8",
        bf16_engine_num_gpus=32,
        fp8_engine_num_gpus=16,
        ep_size=32,
        megatron_model_type="glm5.4-754B",
        engine_max_total_tokens=65536,
        object_store_segment="32gb",
        # The engine picks an FP8 KV cache for this model on its own; the recipe was validated with bf16. A
        # second-pass slot keeps a 128-token window, so its pool needs a fraction of the full one.
        engine_extra_args="--sglang-kv-cache-dtype bfloat16 --sglang-swa-full-tokens-ratio 0.16 ",
    ),
    "GLM-5.4-15layer-16experts-bf16": Recipe(
        num_nodes=1,
        bf16_checkpoint="GLM-5.4-15layer-16experts-bf16",
        fp8_checkpoint=None,
        bf16_engine_num_gpus=2,
        fp8_engine_num_gpus=2,
        ep_size=8,
        megatron_model_type="glm5.4-754B_15layer",
        engine_max_total_tokens=65536,
        object_store_segment="16gb",
    ),
}

_LAYERS = "model.language_model.layers.*"
# Rank-16 adapters on the four attention projections that take one, the dense MLPs and the shared experts. kv_b_proj,
# the indexer, the routers and the damp gates stay frozen, and so do the routed experts without --lora-routed-experts.
TARGET_MODULES = ",".join(
    [f"{_LAYERS}.self_attn.{name}" for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")]
    + [f"{_LAYERS}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
    + [f"{_LAYERS}.mlp.shared_experts.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
)
_ROUTED_EXPERT_MODULES = ",".join(f"{_LAYERS}.mlp.experts.{name}" for name in ("gate_up_proj", "down_proj"))


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = U.create_run_id()
    model_name: Literal["GLM-5.4", "GLM-5.4-15layer-16experts-bf16"] = "GLM-5.4"
    hardware: Literal["auto", "H200"] = "auto"

    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    object_store_host: str = "127.0.0.1"

    reward: Literal["deepscaler", "random"] = "deepscaler"
    num_rollout: int = 3000
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 4
    global_batch_size: int = 32
    rollout_max_response_len: int = 1024
    # torchtitan sizes its rotary tables from it: the longest prompt plus the whole response
    seq_length: int = 8192

    loss_type: Literal["policy_loss", "score_centering"] = "policy_loss"
    length_penalty_coeff: float = 0.0
    lr: float = 1e-5
    eval_interval: int = 0

    lora_rank: int = 16
    lora_alpha: int = 32
    lora_routed_experts: bool = False
    check_lora_weight_equal: bool = True

    save_interval: int = 50
    skip_saving: bool = False
    optimizer_offload: bool = False
    engine_base: Literal["bf16", "fp8"] = "bf16"
    # fp8: the trainer keeps the engines' FP8 checkpoint as its frozen base (W8A16)
    train_base: Literal["bf16", "fp8"] = "bf16"
    train_backend: Literal["megatron", "torchtitan"] = "megatron"
    # Megatron only: raw builds miles' own spec, bridge builds the model through Megatron-Bridge
    megatron_to_hf_mode: Literal["raw", "bridge"] = "raw"

    extra_args: str = ""

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        self.num_gpus_per_node = U.NUM_GPUS_OF_HARDWARE[self.hardware]
        assert self.seq_length > self.rollout_max_response_len, "seq_length must leave room for a prompt"
        assert (
            self.engine_base == "bf16" or self.recipe.fp8_checkpoint is not None
        ), f"--engine-base fp8 needs an FP8 checkpoint, and {self.model_name} is bf16 only"
        assert (
            self.train_base == "bf16" or self.engine_base == "fp8"
        ), "--train-base fp8 keeps the engines' checkpoint as its base, so it needs --engine-base fp8"
        # Megatron's raw conversion loads the base without dequantizing it
        assert (
            self.train_base == "bf16" or self.train_backend == "torchtitan"
        ), "--train-base fp8 needs --train-backend torchtitan"
        assert (
            self.megatron_to_hf_mode == "raw" or self.train_backend == "megatron"
        ), "--megatron-to-hf-mode bridge needs --train-backend megatron"
        assert (
            not self.lora_routed_experts or self.train_backend == "torchtitan"
        ), "--lora-routed-experts needs --train-backend torchtitan"

    @property
    def recipe(self) -> Recipe:
        return RECIPES[self.model_name]

    @property
    def bf16_checkpoint(self) -> str:
        return f"{self.model_dir}/{self.recipe.bf16_checkpoint}"

    @property
    def fp8_checkpoint(self) -> str:
        return f"{self.model_dir}/{self.recipe.fp8_checkpoint}"

    @property
    def fp8_cast_checkpoint(self) -> str:
        return f"{self.fp8_checkpoint}-bf16"

    @property
    def engine_checkpoint(self) -> str:
        return self.fp8_checkpoint if self.engine_base == "fp8" else self.bf16_checkpoint

    @property
    def train_checkpoint(self) -> str:
        # the weights the engines serve: beside FP8 engines a bf16 base is their cast, not the release, which differs
        # from them by the FP8 rounding
        needs_cast = self.engine_base == "fp8" and self.train_base == "bf16"
        return self.fp8_cast_checkpoint if needs_cast else self.engine_checkpoint


def _edit_config(args: ScriptArgs, checkpoint: str, edit: str) -> None:
    code = (
        "import json, sys; path = sys.argv[1]; config = json.load(open(path)); "
        f"{edit}; json.dump(config, open(path, 'w'), indent=2)"
    )
    args.create_backend().exec_command_cpu(f"python3 -c {shlex.quote(code)} {Path(checkpoint) / 'config.json'}")


def _convert_to_fp8(args: ScriptArgs) -> None:
    """Write the FP8 checkpoint of the engines from the released bf16 one."""
    target = args.fp8_checkpoint
    # the conversion clears its target first, which may hold another download
    assert Path(f"{target}.done").exists() or not Path(target).exists(), (
        f"--engine-base fp8 converts {args.bf16_checkpoint} to {target}, which exists and is not a finished conversion; "
        f"delete it, or create {target}.done to use it as it is"
    )
    args.create_backend().exec_command_gpu_once(
        f"python {U.repo_base_dir}/tools/convert_hf_to_fp8.py --model-dir {args.bf16_checkpoint} "
        # the release keeps the vision tower and the loop gates in bf16
        f"--save-dir {target} --block-size 128 128 --extra-high-precision-layers-hf visual. loop_region_gate",
        path_dst=target,
    )
    # The converter declares power-of-two scales for a model with an indexer, though it writes fp32 ones, and the
    # engines would round their activation scales to them. It lists the vision layers by their checkpoint names only,
    # while the engines fuse some under other names.
    _edit_config(
        args,
        target,
        "fp8 = config['quantization_config']; fp8.pop('scale_fmt', None); "
        "fp8['modules_to_not_convert'] = sorted({*fp8['modules_to_not_convert'], 'visual'})",
    )


def _cast_fp8_to_bf16(args: ScriptArgs) -> None:
    """Write the bf16 trainer base that holds the values of the engines' FP8 checkpoint."""
    backend = args.create_backend()
    backend.fp8_cast_bf16(args.fp8_checkpoint, args.fp8_cast_checkpoint)
    # the cast copies config.json, which still declares the FP8 layers
    _edit_config(args, args.fp8_cast_checkpoint, "config.pop('quantization_config', None)")


def _prepare(args: ScriptArgs) -> None:
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {args.data_dir}")
    backend.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=args.data_dir)
    backend.hf_download_dataset("zhuzilin/aime-2024", data_dir=args.data_dir)
    if args.engine_base == "fp8":
        _convert_to_fp8(args)
        if args.train_base == "bf16":
            _cast_fp8_to_bf16(args)


def _train(args: ScriptArgs) -> None:
    recipe = args.recipe

    ckpt_args = f"--hf-checkpoint {args.engine_checkpoint} "
    if args.train_backend == "megatron" and args.megatron_to_hf_mode == "bridge":
        # the bridge builds the model from --hf-checkpoint and initializes from it, dequantizing FP8
        ckpt_args += "--megatron-to-hf-mode bridge "
    elif args.train_backend == "megatron":
        # a fresh raw-mode run initializes from --ref-load, which loads an HF directory through mbridge
        ckpt_args += f"--ref-load {args.train_checkpoint} "
    elif args.train_checkpoint != args.engine_checkpoint:
        ckpt_args += f"--titan-train-hf-checkpoint {args.train_checkpoint} "
    if not args.skip_saving:
        ckpt_args += f"--save {args.output_dir}/{args.run_id}/checkpoints --save-interval {args.save_interval} "

    rollout_args = (
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        f"--rm-type {args.reward} "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        "--rollout-temperature 1 "
        f"--global-batch-size {args.global_batch_size} "
        "--balance-data "
    )
    if args.length_penalty_coeff > 0:
        rollout_args += f"--length-penalty-coeff {args.length_penalty_coeff} "

    eval_args = ""
    if args.eval_interval > 0:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data aime {args.data_dir}/aime-2024/aime-2024.jsonl "
            "--n-samples-per-eval-prompt 4 "
            f"--eval-max-response-len {args.rollout_max_response_len} "
            "--eval-top-p 1 "
        )

    perf_args = _torchtitan_perf_args(args) if args.train_backend == "torchtitan" else _megatron_perf_args(args)
    if recipe.num_nodes > 1:
        # NCCL's PXN routes a rank's cross-node connections through another rank's proxy thread, which deadlocks
        # the first all_to_all after a checkpoint load whose collectives were all rooted at rank 0
        perf_args += f"--train-env-vars {shlex.quote(json.dumps({'NCCL_PXN_DISABLE': '1'}))} "

    grpo_args = (
        "--advantage-estimator grpo "
        "--kl-loss-coef 0.00 "
        "--kl-coef 0.00 "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--use-rollout-routing-replay "
    )
    if args.loss_type == "score_centering":
        grpo_args += (
            "--loss-type score_centering "
            "--score-centering-is tis "
            "--rollout-top-logprobs-num 128 "
            "--use-rollout-logprobs "
            "--disable-grpo-std-normalization "
            "--calculate-per-token-loss "
            # score centering reads the rollout's full distribution
            "--rollout-top-p 1.0 "
            "--rollout-top-k -1 "
        )

    optimizer_args = (
        "--optimizer adam "
        f"--lr {args.lr} "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )
    if args.optimizer_offload:
        optimizer_args += "--optimizer-cpu-offload "

    targets = f"{TARGET_MODULES},{_ROUTED_EXPERT_MODULES}" if args.lora_routed_experts else TARGET_MODULES
    lora_args = (
        f"--lora-rank {args.lora_rank} "
        f"--lora-alpha {args.lora_alpha} "
        f"--target-modules {targets} "
        # the engines keep the frozen base on the host across the swap, so a sync sends only the adapters
        "--lora-base-cpu-backup "
    )
    if args.check_lora_weight_equal:
        lora_args += "--check-lora-weight-equal "

    sglang_args = recipe.sglang_args(lora_rank=args.lora_rank, engine_base=args.engine_base)

    misc_args = (
        f"--actor-num-nodes {recipe.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate "
        # the replayed routing travels through the output store
        f"{U.get_mooncake_object_store_args(master_host=args.object_store_host, global_segment_size=recipe.object_store_segment)}"
        "--use-output-store "
    )

    args.create_backend().execute_train(
        train_args=(
            f"{ckpt_args} "
            f"{rollout_args} "
            f"{eval_args} "
            f"{perf_args} "
            f"{grpo_args} "
            f"{optimizer_args} "
            f"{lora_args} "
            f"{sglang_args} "
            f"{misc_args} "
            f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
            f"{args.extra_args} "
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        # the bridge takes the same model args: miles checks their effective-slot --num-layers against the engines'
        # config, and the bridge builds the physical layers from the checkpoint, never reading --spec
        megatron_model_type=recipe.megatron_model_type if args.train_backend == "megatron" else None,
    )


def _torchtitan_perf_args(args: ScriptArgs) -> str:
    return (
        "--train-backend torchtitan "
        "--titan-model-name glm_loop "
        # the model is sized from the checkpoint's config.json; the flavor only names the run
        f"--titan-model-flavor {args.model_name} "
        f"--seq-length {args.seq_length} "
        # PP is not supported for this model: FSDP over every GPU, experts split over ep_size of them
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        # the bf16 base alone takes 94 GB of a GPU (FSDP holds it in fp32); CP splits the activations beside it
        "--context-parallel-size 2 "
        f"--expert-model-parallel-size {args.recipe.ep_size} "
        "--micro-batch-size 1 "
        "--gradient-checkpointing "
        f"--update-weight-buffer-size {512 * 1024 * 1024} "
    )


def _megatron_perf_args(args: ScriptArgs) -> str:
    # PP is not supported for this model. Miles' DSA takes CP with the allgather layout only; Megatron-Core's DSA
    # under the bridge was validated with the default zigzag layout.
    cp_layout = "--allgather-cp " if args.megatron_to_hf_mode == "raw" else ""
    return (
        f"--seq-length {args.seq_length} "
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 4 "
        f"{cp_layout}"
        f"--expert-model-parallel-size {args.recipe.ep_size} "
        "--expert-tensor-parallel-size 1 "
        "--moe-token-dispatcher-type alltoall "
        "--micro-batch-size 1 "
        "--qkv-format thd "
        # a loop layer runs once per cycle; the spec recomputes whole layers only
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--accumulate-allreduce-grads-in-fp32 "
        f"--update-weight-buffer-size {512 * 1024 * 1024} "
    )


app = typer.Typer()


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Download the datasets and, for FP8 rollout, convert the checkpoints. Run once per node."""
    _prepare(args)


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    """Run GRPO LoRA training on prepared checkpoints."""
    _train(args)


@app.command()
@U.dataclass_cli
def full_train(args: ScriptArgs):
    """Prepare, then train."""
    _prepare(args)
    _train(args)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
