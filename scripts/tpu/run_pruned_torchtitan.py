"""Run a pinned decoder subset through TPU rollout, GRPO and ICI weight transfer.

Use the Miles TPU image with access to the pinned Hugging Face repositories. Set the same
SGLANG_ADMIN_API_KEY in both shells. Run prepare once, then keep sglang running while train runs
in the other shell.

Args:
    --model-name: Policy to prepare, serve and train. Defaults to Qwen3.5-35B-A3B.
    --recipe: Use two_step for PR validation or smoke for the three-rollout nightly check.
    --model-dir: Local directory shared by all three commands for model weights.
        Inkling2-8layer-64e-bf16 uses the local Megatron BF16 slice or --prepared-checkpoint.
    --data-dir: Local directory for the math datasets.
    --kv-cache-dtype: GLM-5.3-Flash requires fp8_e4m3. Other policies default to bfloat16.

Example:
    python -m scripts.tpu.run_pruned_torchtitan prepare --model-name Qwen3.5-35B-A3B
    python -m scripts.tpu.run_pruned_torchtitan sglang --model-name Qwen3.5-35B-A3B --recipe two_step
    python -m scripts.tpu.run_pruned_torchtitan train --model-name Qwen3.5-35B-A3B --recipe two_step
"""

import re
from dataclasses import dataclass
from ipaddress import IPv4Address
from shlex import quote
from typing import Literal

import typer
from scripts.tpu.pruned_checkpoints import CHECKPOINTS, checkpoint
from scripts.tpu.torchtitan_launch import (
    QWEN35_ENGINE_ARGS,
    QWEN35_ENGINE_ENV,
    ScriptArgs,
    TitanTpuModel,
    execute_train,
    prepare_model_and_data,
    serve_sglang,
)

from miles.utils.external_utils import command_utils

# The four original Kimi layers require 176 GiB of BF16 weights before Adam and gradients.
KIMI_EXPERTS = 128

Policy = Literal[
    "Qwen3.5-35B-A3B",
    "Qwen3.5-122B-A10B",
    "Qwen3.5-397B-A17B",
    "DeepSeek-V3.1",
    "DeepSeek-R1-0528",
    "gemma-4-31B-it",
    "gemma-4-26B-A4B-it",
    "DeepSeek-V4-Flash",
    "GLM-5.3-Flash",
    "Kimi-K3",
    "Qwen4-35B-A3B",
]


@dataclass
class PrunedArgs(ScriptArgs):
    model_name: Literal[Policy, "Inkling2-8layer-64e-bf16"] = "Qwen3.5-35B-A3B"
    recipe: Literal["two_step", "smoke"] = "two_step"
    kv_cache_dtype: str | None = None

    # A preconverted checkpoint placed under model_dir on both hosts.
    prepared_checkpoint: str | None = None
    trainer_host: str | None = None
    engine_host: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.trainer_host is not None or self.engine_host is not None:
            if not self.trainer_host or not self.engine_host or self.trainer_host == self.engine_host:
                raise ValueError("Provide distinct --trainer-host and --engine-host IPv4 addresses")
            for host in (self.trainer_host, self.engine_host):
                address = IPv4Address(host)
                if address.is_loopback or address.is_unspecified or address.is_multicast:
                    raise ValueError(f"Expected a reachable host address, got {host}")
            if self.opd or self.true_on_policy:
                raise ValueError("Two hosts cannot use --opd or --true-on-policy")
        if self.prepared_checkpoint is not None and not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._-]*", self.prepared_checkpoint
        ):
            raise ValueError("--prepared-checkpoint must be a directory name under --model-dir")
        if self.model_name == "Inkling2-8layer-64e-bf16":
            if self.true_on_policy or self.train_fp8 or self.rollout_fp8 or self.opd:
                raise ValueError("Inkling2 supports BF16 training with rollout routing replay")
            if self.prepared_checkpoint is None:
                self.prepared_checkpoint = self.model_name
        if self.max_running_requests is None:
            if self.model_name == "Qwen4-35B-A3B":
                self.max_running_requests = 4
            elif self.model_name.startswith(("gemma-", "GLM-", "Kimi-", "DeepSeek-V4")):
                self.max_running_requests = 16
        if self.model_name == "GLM-5.3-Flash":
            if self.kv_cache_dtype not in (None, "fp8_e4m3"):
                raise ValueError("GLM-5.3-Flash sparse MLA requires --kv-cache-dtype fp8_e4m3")
            self.kv_cache_dtype = "fp8_e4m3"
        elif self.kv_cache_dtype is None:
            self.kv_cache_dtype = ScriptArgs.kv_cache_dtype

    @property
    def slice_hosts(self) -> tuple[str, ...]:
        if self.trainer_host and self.engine_host:
            return self.trainer_host, self.engine_host
        return super().slice_hosts

    @property
    def single_file(self) -> bool:
        return CHECKPOINTS[self.model_name].get("single_file", False)

    @property
    def checkpoint_name(self) -> str:
        if self.prepared_checkpoint is not None:
            return self.prepared_checkpoint
        repo, revision = checkpoint(self.model_name)
        suffix = repo.rsplit("/", 1)[-1].removeprefix(f"{self.model_name}-").removesuffix("-TPU")
        # A previous download can leave an index behind even when hf download excludes it.
        layout = "-single" if self.single_file else ""
        name = f"{self.model_name}-{suffix}-{revision[:12]}{layout}"
        if self.model_name == "Kimi-K3":
            name += f"-{KIMI_EXPERTS}e"
        return name

    @property
    def model(self) -> TitanTpuModel:
        name = self.checkpoint_name
        ep = self.engine_devices
        train_args = "--optimizer-cpu-offload "
        if len(self.slice_hosts) == 2:
            train_args += "--rollout-external-engine-discovery-timeout 1800 "
        if self.model_name == "Inkling2-8layer-64e-bf16":
            return TitanTpuModel(
                name=name,
                titan_model_name="inkling2",
                titan_model_flavor="small",
                is_moe=True,
                sglang_args=f"--ep-size {ep} --context-length 2048 --page-size 128 "
                "--attention-backend pallas_tpu_rpa_v3 --moe-runner-backend pallas_tpu_fused_rs "
                "--mamba-track-interval 128 --max-mamba-cache-size 64 --max-running-requests 4 "
                "--torch-compile-max-bs 4 --tpu-compile-bs 1 2 4 --tpu-compile-tokens 512 2048 "
                # Keep enough window pages for all four requests across live weight updates.
                "--max-total-tokens 16384 --swa-full-tokens-ratio 1.0 ",
                rollout_args="--rm-type deterministic_random ",
                train_args=train_args + f"--sglang-ep-size {ep} ",
                chat_template_kwargs="",
                smoke_context=2048,
            )
        if self.model_name == "Qwen4-35B-A3B":
            # Dense rollout attention is exact within the QSA token budget.
            return TitanTpuModel(
                name=name,
                titan_model_name="pruned",
                titan_model_flavor=self.model_name,
                is_moe=True,
                sglang_args=f"--ep-size {ep} --page-size 64 --language-model-only --trust-remote-code "
                "--attention-backend pallas_tpu_rpa_v3 "
                "--tpu-compile-bs 1 2 4 --tpu-compile-tokens 512 2048 --max-total-tokens 16384 ",
                sglang_env="SGLANG_TPU_VIT_PRECOMPILE_SIZES='' ",
                compile_tracer="dynamo",
                rollout_args="--rm-type deterministic_random ",
                train_args=train_args + f"--sglang-ep-size {ep} ",
                smoke_context=2048,
            )
        if self.model_name.startswith(("gemma-", "GLM-", "Kimi-")) or self.model_name == "DeepSeek-V4-Flash":
            gemma = self.model_name.startswith("gemma-")
            env = "SGLANG_TPU_VIT_PRECOMPILE_SIZES='' "
            if self.model_name == "Kimi-K3":
                env += "SGLANG_TPU_K3_LIVE_KDA=1 SGLANG_TPU_ENABLE_K3_ATTN_RES_KERNEL=0 SGLANG_K3_SHARDED_MOE=0 "
            if self.model_name == "GLM-5.3-Flash":
                # libtpu 0.0.50 can corrupt SparseCore buffers in pooled DSA (sglang-torchtpu #1137).
                env += 'LIBTPU_INIT_ARGS="$LIBTPU_INIT_ARGS --xla_tpu_buffer_assignment_enable_fast_merge_fallback=false" '
                env += "SGLANG_TPU_ENABLE_GLM5_NEXT_FUSED_MHC=1 SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL=1 "
            dense = self.model_name == "gemma-4-31B-it"
            if gemma:
                engine = "--attention-backend pallas_tpu_rpa_v3 --page-size 128 --disable-radix-cache "
                if not dense:
                    engine += f"--ep-size {ep} "
            elif self.model_name == "DeepSeek-V4-Flash":
                engine = f"--attention-backend dsv4 --page-size 64 --disable-radix-cache --ep-size {ep} "
            elif self.model_name == "Kimi-K3":
                engine = (
                    "--attention-backend pallas_tpu_mla --page-size 128 --trust-remote-code "
                    "--max-mamba-cache-size 64 --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype bfloat16 --disable-shared-experts-fusion "
                    f"--watchdog-timeout 3600 --ep-size {ep} "
                )
            else:
                engine = (
                    "--attention-backend pallas_tpu_mla_sparse --page-size 128 --language-model-only "
                    "--max-mamba-cache-size 64 --mamba-radix-cache-strategy extra_buffer --disable-shared-experts-fusion "
                    f"--enable-attn-tp-input-scattered --ep-size {ep} "
                )
            return TitanTpuModel(
                name=name,
                titan_model_name="pruned",
                titan_model_flavor=self.model_name,
                sglang_args=engine + "--tpu-compile-tokens 128 256 512 1024 2048 --max-total-tokens 65536 "
                "--tpu-compile-bs 1 4 8 16 ",
                sglang_env=env,
                is_moe=not dense,
                compile_tracer="dynamo",
                rollout_args="--rm-type deterministic_random ",
                train_args=train_args
                + ("" if dense else f"--sglang-ep-size {ep} ")
                + ("" if gemma else f"--expert-model-parallel-size {ep} "),
                smoke_context=3072,
            )
        qwen = self.model_name.startswith("Qwen3.5-")
        return TitanTpuModel(
            name=name,
            titan_model_name="qwen3_5" if qwen else "deepseek_v3",
            is_moe=True,
            titan_model_flavor=self.model_name.removeprefix("Qwen3.5-") if qwen else "671B",
            sglang_args=f"--ep-size {ep} " + (QWEN35_ENGINE_ARGS if qwen else "--attention-backend pallas_tpu_mla "),
            sglang_env=QWEN35_ENGINE_ENV if qwen else "",
            # under the direct tracer the engine refuses weight updates: its programs bind MLA's w_kc and w_vc
            compile_tracer="direct" if qwen else "dynamo",
            # stable hash bit gives GRPO signal on pruned outputs
            rollout_args="--rm-type deterministic_random ",
            train_args=train_args + f"--sglang-ep-size {ep} --expert-model-parallel-size {ep} ",
        )


def _prepare(args: PrunedArgs) -> None:
    path = f"{args.model_dir}/{args.checkpoint_name}"
    if args.prepared_checkpoint is not None:
        prepare_model_and_data(
            args, [f"test -s {quote(path)}/config.json && test -s {quote(path)}/model.safetensors.index.json"]
        )
        return

    repo, revision = checkpoint(args.model_name)
    quantized = args.model_name.startswith(("DeepSeek-V4", "GLM-", "Kimi-"))
    src = f"{path}-fp8" if quantized else path
    commands = [f"hf download {repo} --revision {revision} --local-dir {quote(src)}"]
    if args.single_file:
        commands[0] += " --exclude model.safetensors.index.json"
    if quantized:
        extra = f" --kimi-experts {KIMI_EXPERTS}" if args.model_name == "Kimi-K3" else ""
        commands.append(f"python3 -m scripts.tpu.prepare_deepseek_bf16 {quote(src)} {quote(path)}{extra}")
    prepare_model_and_data(args, commands)


app = typer.Typer()


@app.command()
@command_utils.dataclass_cli
def prepare(args: PrunedArgs):
    """Fetch the pinned snapshot and data before starting the engine."""
    _prepare(args)


@app.command()
@command_utils.dataclass_cli
def sglang(args: PrunedArgs):
    """Serve the same reduced checkpoint as the trainer."""
    serve_sglang(args, args.model)


@app.command()
@command_utils.dataclass_cli
def train(args: PrunedArgs):
    """Train against the live engine and send updated weights between rollouts."""
    _prepare(args)
    execute_train(args, args.model, launcher_file=__file__)


if __name__ == "__main__":
    app()
