"""Run Qwen3-4B GRPO on eight GPUs with Miles-managed Dynamo sidecars.

Requires converted Megatron weights, DAPO Math, etcd and NATS. See examples/dynamo_sidecar.

Args:
  --layout: Separate training and rollout GPUs (dedicated), split prefill and decode (pd), or share GPUs (colocate).
  --dynamo-config: Path to the Dynamo manifest.
  --enable-mis: Enable token-level importance sampling and rejection sampling.

  python scripts/run_qwen3_4b_dynamo.py --hardware H100 --num-rollout 5
"""

import shlex
from dataclasses import dataclass, field
from typing import Literal

import typer

from miles.utils.external_utils import command_utils as U


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: U.create_run_id())
    dynamo_config: str = f"{U.repo_base_dir}/examples/dynamo_sidecar/dynamo.json"
    layout: Literal["dedicated", "pd", "colocate"] = "dedicated"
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
            raise ValueError("This example uses one eight-GPU node")

    @property
    def gpus_per_role(self) -> int:
        return 8 if self.layout == "colocate" else 4


def execute(args: ScriptArgs):
    router = f"--router dynamo --dynamo-config {shlex.quote(args.dynamo_config)} "
    if args.layout == "pd":
        router += (
            "--prefill-num-servers 1 --sglang-disaggregation-transfer-backend mooncake "
            "--pause-generation-mode in_place "
        )
    elif args.layout == "colocate":
        router += "--colocate "

    initial_weights = shlex.quote(f"{args.model_dir}/Qwen3-4B_torch_dist")
    run_dir = f"{args.output_dir}/{args.run_id}"
    run_checkpoint = shlex.quote(f"{run_dir}/checkpoints")
    checkpoint = (
        f"--hf-checkpoint {shlex.quote(args.model_dir + '/Qwen3-4B')} "
        f"--ref-load {initial_weights} --load {run_checkpoint} --save {run_checkpoint} --save-interval 10 "
    )
    rollout = (
        f"--prompt-data {shlex.quote(args.data_dir + '/dapo-math-17k/dapo-math-17k.jsonl')} "
        "--input-key prompt --label-key label --apply-chat-template --rollout-shuffle "
        """--apply-chat-template-kwargs '{"enable_thinking": false}' """
        "--rm-type math --rollout-batch-size 4 --n-samples-per-prompt 4 "
        "--global-batch-size 16 --rollout-max-response-len 4096 --rollout-temperature 1 "
        f"--num-rollout {args.num_rollout} --rollout-num-gpus {args.gpus_per_role} --rollout-num-gpus-per-engine 2 "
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
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.gpus_per_role} --seed 42 "
        "--sglang-page-size 16 --sglang-mem-fraction-static 0.7 "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--save-debug-rollout-data {shlex.quote(run_dir + '/rollout_{rollout_id}.pt')} "
    )
    wandb = U.get_default_wandb_args(__file__, run_id=args.run_id)
    args.create_backend().execute_train(
        train_args=f"{checkpoint}{router}{rollout}{performance}{algorithm}{optimizer}{misc}{wandb} {args.extra_args}",
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type="qwen3-4B",
        megatron_path=args.megatron_path,
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
