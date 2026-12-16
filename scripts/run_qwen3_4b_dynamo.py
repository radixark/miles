"""Compare Dynamo KV routing and SGLang cache-aware routing on the same Qwen3-4B GRPO recipe.

Requires converted Megatron weights and DAPO data. Dynamo also needs the sidecar
integration builds recorded in examples/dynamo_sidecar/dynamo.json and reachable
etcd/NATS services. See the example README for the pending upstream dependencies.

Args:
  --router: dynamo or cache_aware; both use four trainer GPUs and two TP2 engines.
  --dynamo-config: Deployment manifest mounted at the same path in the training job.
  --model-dir / --data-dir / --output-dir: Checkpoint, dataset and result roots.
  --hardware: GPU profile; pass explicitly when launching from a CPU-only driver.
  --enable-mis: Enable token-level MIS and rejection sampling in both comparisons.
  --num-rollout: Number of synchronous GRPO batches (default: 20).

  python scripts/run_qwen3_4b_dynamo.py --hardware H200 --router dynamo
"""

import shlex
from dataclasses import dataclass, field
from typing import Literal

import typer

from miles.utils.external_utils import command_utils as U


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: U.create_run_id())
    router: Literal["dynamo", "cache_aware"] = "dynamo"
    dynamo_config: str = f"{U.repo_base_dir}/examples/dynamo_sidecar/dynamo.json"
    hardware: Literal["H100", "H200", "B200"] = "H200"
    num_gpus_per_node: int | None = None
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    num_rollout: int = 20
    enable_mis: bool = False
    extra_args: str = ""

    def __post_init__(self):
        self.hardware = U.resolve_hardware(self)
        self.num_gpus_per_node = self.num_gpus_per_node or U.NUM_GPUS_OF_HARDWARE[self.hardware]
        if self.num_nodes != 1 or self.num_gpus_per_node != 8:
            raise ValueError("This comparison uses one eight-GPU node: four trainer GPUs and four rollout GPUs")


def execute(args: ScriptArgs):
    initial_weights = shlex.quote(f"{args.model_dir}/Qwen3-4B_torch_dist")
    run_dir = f"{args.output_dir}/{args.run_id}"
    run_checkpoint = shlex.quote(f"{run_dir}/checkpoints")
    checkpoint = (
        f"--hf-checkpoint {shlex.quote(args.model_dir + '/Qwen3-4B')} "
        f"--ref-load {initial_weights} --load {run_checkpoint} --save {run_checkpoint} --save-interval 10 "
    )
    router = (
        f"--router dynamo --dynamo-config {shlex.quote(args.dynamo_config)} "
        if args.router == "dynamo"
        else "--router sglang --sglang-router-policy cache_aware "
    )
    rollout = (
        f"--prompt-data {shlex.quote(args.data_dir + '/dapo-math-17k/dapo-math-17k.jsonl')} "
        "--input-key prompt --label-key label --apply-chat-template --rollout-shuffle "
        """--apply-chat-template-kwargs '{"enable_thinking": false}' """
        "--rm-type math --rollout-batch-size 4 --n-samples-per-prompt 4 "
        "--global-batch-size 16 --rollout-max-response-len 4096 --rollout-temperature 1 "
        f"--num-rollout {args.num_rollout} --rollout-num-gpus 4 --rollout-num-gpus-per-engine 2 "
    )
    performance = (
        "--tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 "
        "--use-dynamic-batch-size --max-tokens-per-gpu 8192 "
    )
    algorithm = "--advantage-estimator grpo --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28 "
    if args.enable_mis:
        algorithm += (
            "--use-tis --use-rs --tis-level token --rs-level token --tis-mode truncate "
            "--tis-lower-bound 0.5 --tis-upper-bound 2.0 --rs-veto-threshold 1.0e-4 --tis-batch-normalize "
            "--custom-tis-function-path examples.infra_features.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp "
        )
    optimizer = (
        "--optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 "
    )
    misc = (
        "--attention-dropout 0 --hidden-dropout 0 --attention-backend flash "
        "--actor-num-nodes 1 --actor-num-gpus-per-node 4 --seed 42 "
        "--sglang-page-size 16 --sglang-mem-fraction-static 0.7 "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--save-debug-rollout-data {shlex.quote(run_dir + '/rollout_{rollout_id}.pt')} "
    )
    args.create_backend().execute_train(
        train_args=checkpoint
        + router
        + rollout
        + performance
        + algorithm
        + optimizer
        + misc
        + U.get_default_wandb_args(__file__, run_id=args.run_id)
        + " "
        + args.extra_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type="qwen3-4B",
        megatron_path=args.megatron_path,
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
