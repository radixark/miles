"""Small Megatron run shared by the colocated and separate-GPU PD tests."""

from tests.utils.dirs import get_test_data_dir, get_test_model_dir

from miles.utils.external_utils import command_utils


def check_decode_versions(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    # Fresh weights start at version 0. Each synchronous rollout trains exactly one global batch.
    assert samples
    for sample in samples:
        versions = {span.version for span in sample.all_weight_version_spans}
        assert versions == {str(rollout_id)}, f"{rollout_id=} {versions=}"
    return False


def run_pd_training(*, test_file: str, num_gpus: int, layout_args: str, train_script: str) -> None:
    backend = command_utils.default_config().create_backend()
    model = "Qwen2.5-0.5B-Instruct"
    checkpoint = f"{get_test_model_dir()}/{model}"
    data_dir = get_test_data_dir()
    backend.exec_command_cpu(f"hf download Qwen/{model} --local-dir {checkpoint}")
    backend.hf_download_dataset("zhuzilin/gsm8k", data_dir=data_dir)

    # Start from the same HF weights so --ci-test can check the first transfer on each engine.
    backend.execute_train(
        train_script=train_script,
        num_gpus_per_node=num_gpus,
        megatron_model_type="qwen2.5-0.5B",
        train_args=(
            f"--hf-checkpoint {checkpoint} --ref-load {checkpoint} --megatron-to-hf-mode bridge "
            f"--prompt-data {data_dir}/gsm8k/train.parquet --input-key messages --label-key label "
            "--apply-chat-template --rollout-shuffle --rm-type math "
            "--rollout-batch-size 8 --n-samples-per-prompt 4 --global-batch-size 32 "
            "--rollout-max-response-len 512 --rollout-temperature 0.8 "
            "--advantage-estimator grpo --optimizer adam --lr 1e-6 --lr-decay-style constant "
            "--attention-dropout 0.0 --hidden-dropout 0.0 --attention-backend flash "
            "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
            "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 "
            "--use-dynamic-batch-size --max-tokens-per-gpu 4096 "
            "--actor-num-nodes 1 "
            "--pause-generation-mode in_place --namespaced-radix-cache "
            "--sglang-disaggregation-transfer-backend mooncake_tcp "
            "--sglang-mem-fraction-static 0.3 --sglang-max-running-requests 32 "
            "--ci-test "
            f"{layout_args} {command_utils.get_default_wandb_args(test_file)}"
        ),
    )
