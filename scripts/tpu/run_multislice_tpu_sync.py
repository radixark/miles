"""Multi-slice TPU v7x GRPO launcher: TorchTitan trainer + SGLang-TorchTPU rollout over tpu-sync or tpu-delta.

Runs independent physical TPU slices for the TorchTitan trainer (`--num-nodes` hosts, 8 TensorCores
each) and SGLang-TorchTPU external rollout servers (`--rollout-hosts`, each running
`8 // tp_size` engines). Weights move across slices over DCN via `--update-weight-transfer-mode
custom` using either `tpu_weight_sync.integrations.miles.raiden.UpdateWeightTpuSync` (`tpu-sync`,
default) or `tpu_weight_sync.integrations.miles.delta.UpdateWeightTpuDelta` (`tpu-delta`) from
`radixark/tpu-weight-sync`, with zero full-model All-Gather on the trainer.

Roles (run one command per host role; export the same `SGLANG_ADMIN_API_KEY` on every host):
  * `prepare`: download the HF checkpoint, and for a math run the DAPO / AIME datasets, once onto shared
    storage; an agent run (`--agent-prompt-data`) fetches the checkpoint only.
  * `sglang`: run on each `2x2x1` rollout host; serves `8 // tp_size` SGLang engines in the foreground.
  * `worker`: run on trainer worker hosts; pass `--trainer-hosts` (recommended: derives rank from local
    IP and rejects rank 0 or order mismatches) or an explicit `--node-rank 1 .. num_nodes-1`, joins Ray
    with `MILES_RAY_NODE_RANK`, and blocks.
  * `train`: run on trainer head host (rank 0); starts Ray (or uses `MILES_SCRIPT_EXTERNAL_RAY=1`),
    waits for all trainer hosts' devices when `--num-nodes > 1`, and submits `train.py` (or
    `train_async.py` with `--fully-async`). Note: when `MILES_SCRIPT_EXTERNAL_RAY=1`, `InfoActor` reads
    `MILES_RAY_NODE_RANK` from each node's already-running raylet process, so every trainer host must
    export `MILES_RAY_NODE_RANK=<0..num_nodes-1>` (matching `--trainer-hosts` order, head = `0`) before
    `ray start`.

Args:
  --model-name: Qwen3-4B, Qwen3.5-0.8B, or Qwen3.5-35B-A3B; also the checkpoint directory under
    --model-dir. Note: Qwen3.5-0.8B on DAPO-Math-17k with max_resp=4096 hits ~90-97% truncation
    (`grad_norm=0`) and is intended for fast connectivity/weight-sync smoke runs (`two_step` /
    `smoke`); for 0.8B convergence runs, raise `--rollout-max-response-len` via `--extra-args` or
    switch to an easier dataset (e.g. GSM8K).
  --recipe: two_step, smoke, bench, full (100 rollouts + eval), or epoch (one pass over dapo-math-17k
    with `--num-epoch 1` + eval, matching the single-host Qwen3-4B ICI recipe).
  --num-nodes: trainer slice host count (1 for 2x2x1, 2 for 2x2x2, 4 for 2x2x4, ...; inferred from
    --trainer-hosts when omitted, defaults to 1).
  --head-ip: IP of trainer host 0 (Ray head and torch.distributed MASTER_ADDR); defaults to
    --trainer-hosts[0] when --trainer-hosts is set (required by `train` and `worker` unless
    --trainer-hosts is given; must match --trainer-hosts[0] when both are given).
  --node-rank: optional explicit 1-based slice position for `worker` hosts (`train` always uses rank 0);
    when --trainer-hosts is also passed, validated against the local host's index in --trainer-hosts.
  --worker-ip: optional local IP override for matching this host against --trainer-hosts in `worker`
    (auto-detected on the route to --head-ip when omitted).
  --trainer-hosts: comma-separated unique trainer host IPs in physical TPU slice order, starting with
    --head-ip (required when --num-nodes > 1; defaults to --head-ip when --num-nodes == 1).
  --trainer-topology: TORCH_TPU_TOPOLOGY for the trainer slice (defaults to 2,2,1,2 / 2,2,2,2 /
    2,2,4,2 for 1 / 2 / 4 hosts; validated against `num_nodes * num_gpus_per_node`).
  --rollout-hosts: comma-separated unique IPs of the `2x2x1` rollout hosts (required by `train` unless
    --rollout-engine-addrs is given; each host serves `8 // tp_size` engines starting at --sglang-port
    with stride --sglang-port-stride).
  --rollout-engine-addrs: optional explicit space- or comma-separated `http://host:port` list
    overriding the addresses derived from --rollout-hosts.
  --tp-size / --ep-size: per-engine TP / EP size (defaults per model; ep_size must be 1 or tp_size).
  --max-running-requests / --sglang-extra-args: optional overrides for `--max-running-requests` /
    `--torch-compile-max-bs` and extra flags appended to `sglang.launch_server`.
  --rollout-fp8 / --train-fp8 / --titan-fp8-recipe: online channelwise W8A8 FP8 on rollout and/or
    trainer (rollout_fp8 defaults to True for Qwen3.5-35B-A3B, False for dense models).
  --fully-async: launch `train_async.py` with `--fully-async`.
  --routing-replay: enable MoE rollout routing replay (`--enable-return-routed-experts` /
    `--use-rollout-routing-replay`).
  --optimizer-cpu-offload: offload optimizer state to host RAM (`--optimizer-cpu-offload`). Combine
    with `--extra-args "--titan-params-on-device"` to keep params/grads on device under `HostAdamW`
    when extra HBM headroom is needed (fused AdamW on 0-element FSDP shards is fixed in `dev-tpu` via #5332).
  --weight-transfer-protocol: cross-slice weight-sync protocol (`tpu-sync` or `tpu-delta`; defaults
    to `tpu-sync`). `tpu-delta` supports BF16-to-BF16 sync only and rejects `--train-fp8`.
  --tpu-sync-parallelism / --tpu-sync-group-size / --tpu-sync-registration-timeout /
    --tpu-sync-release-staging-hbm: validated tpu-sync transfer flags forwarded to `train.py`.
  --tpu-sync-return-after-d2h: overlap encode/send/install after D2H staging for `tpu-delta`.
  --discovery-timeout / --weight-update-timeout: forwarded as
    `--rollout-external-engine-discovery-timeout` and `--update-weight-engine-request-timeout`.
  --model-dir / --data-dir / --compile-cache-dir / --extra-args: checkpoint, dataset, compile
    cache, and extra `train.py` flags. On multi-node trainers (`--num-nodes > 1`), `--data-dir`
    (and pre-staged `--model-dir`) must be on shared storage visible to all trainer hosts since Ray
    can schedule `RolloutExecutor` onto any worker node. Note: when passing
    `--check-weight-update-equal` on Qwen3.5 models, also pass
    `--check-weight-update-skip-list axis_map` (non-persistent `rotary_emb.axis_map` buffers are
    randomized by `reset_tensors` and not restored by weight sync; checkpoint `visual.*` towers are
    synced via `TitanHfWeightIterator`).
  --custom-agent-function-path / --agent-prompt-data / --use-session-server / --tito-model: `train`
    (all four) submits a multi-turn session-server agent run on a JSONL of chat `messages` (readable on
    every trainer host) instead of the math task, its reward and its eval; the reward and other agent
    flags go in `--extra-args`, agent env in `--extra-env-vars`. `--max-seq-len` is the model's sequence
    length less one response. `sglang --tito-model` serves with the family's reasoning and tool-call
    parsers and refuses a different one in `--sglang-extra-args`; a family that binds none needs them there.

Examples:
  # 8 chips (1x 2x2x1 trainer + 1x 2x2x1 rollout) Qwen3-4B (1-epoch parity with single-host ICI):
  python3 scripts/tpu/run_multislice_tpu_sync.py prepare --model-name Qwen3-4B
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py sglang --model-name Qwen3-4B
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py train --model-name Qwen3-4B \
      --head-ip <trainer0_ip> --rollout-hosts <rollout0_ip> --recipe epoch

  # 32 chips (1x 2x2x4 trainer + 4x 2x2x1 rollout) Qwen3.5-35B-A3B online FP8:
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py sglang --model-name Qwen3.5-35B-A3B
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py worker \
      --trainer-hosts <t0>,<t1>,<t2>,<t3>
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py train --model-name Qwen3.5-35B-A3B \
      --trainer-hosts <t0>,<t1>,<t2>,<t3> --rollout-hosts <r0>,<r1>,<r2>,<r3> --recipe full

  # 8 chips (1x 2x2x1 trainer + 1x 2x2x1 rollout) Qwen3.5-0.8B multi-turn agent with the prefix cache:
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py sglang --model-name Qwen3.5-0.8B \
      --tito-model qwen35 --no-disable-radix-cache
  SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py train --model-name Qwen3.5-0.8B \
      --head-ip <trainer0_ip> --rollout-hosts <rollout0_ip> --recipe two_step \
      --custom-agent-function-path my_agent.run --agent-prompt-data <messages.jsonl> \
      --use-session-server v1 --tito-model qwen35 --extra-args "--custom-rm-path my_agent.reward"
"""

import math
import os
import shlex
import socket
from dataclasses import dataclass, field
from types import ModuleType
from typing import Literal, get_args

import typer
from scripts.tpu.torchtitan_launch import (
    QWEN35_ENGINE_ARGS,
    QWEN35_ENGINE_ENV,
    QWEN35_FP8_ENGINE_ENV,
    QWEN35_TITAN_FP8_FILTER,
    TitanFp8Recipe,
    _clear_chip_masks,
    _extra_args_int,
    _extra_args_value,
    prepare_model_and_data,
    tpu_engine_flags,
    tpu_slice_env,
    tpu_trainer_env,
)

from miles.utils.external_utils import command_utils

WeightTransferProtocol = Literal["tpu-sync", "tpu-delta"]

_V7X_DEVICES_PER_HOST = 8
_DEFAULT_TRAINER_TOPOLOGIES: dict[int, str] = {
    1: "2,2,1,2",
    2: "2,2,2,2",
    4: "2,2,4,2",
}
_DAPO_EVAL_DATA = "aime-2024-dapo"
_DAPO_ROLLOUT_ARGS = "--rm-type dapo --reward-key score --eval-reward-key acc "
# The agent argv drops the math recipe's --rm-type; one of these must come from --extra-args.
_REWARD_FLAGS = ("--custom-rm-path", "--rm-type")
# Opens a session per sample and calls --custom-agent-function-path (docs/user-guide/agentic-rollout.md).
_AGENT_GENERATE_FUNCTION = "miles.rollout.generate_hub.agentic_tool_call.generate"

# TPU-relevant defaults mirrored from miles/ray/specs/inference.py (compute_inference_engine_env_vars)
# so externally launched sglang engines match miles-launched ones; caller env vars still win.
# The remaining defaults there are GPU/CUDA-only (DeepGEMM, CUDA graph, NVSHMEM), and
# SGLANG_HEALTH_CHECK_TIMEOUT is intentionally omitted because external_engine_provider.py assumes
# SGLang's default for externally managed engines.
_EXTERNAL_ENGINE_ENV_DEFAULTS: dict[str, str] = {
    # Keep /health off the generation queue so sgl-router does not mark engines dead during weight syncs.
    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
    "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
    # Keep server-side idle connections open past the HTTP client's 5s expiry (#3982).
    "SGLANG_TIMEOUT_KEEP_ALIVE": "60",
}


@dataclass(frozen=True)
class _MultiSliceModel:
    name: str
    titan_model_name: str
    titan_model_flavor: str
    default_tp: int
    default_ep: int
    seq_len: int
    default_max_resp: int
    default_rollout_bs: int
    default_n_samples: int
    max_running_requests: int
    default_mem_fraction_static: float
    default_rollout_fp8: bool = False
    default_disable_radix_cache: bool = False
    sglang_args: str = ""
    sglang_env: str = ""
    sglang_fp8_env: str = ""
    titan_fp8_filter_fqns: str = ""
    rollout_args: str = "--rm-type math "
    eval_data: str = "aime-2024"
    needs_dapo_eval: bool = False
    train_args: str = ""


_MODELS: dict[str, _MultiSliceModel] = {
    "Qwen3-4B": _MultiSliceModel(
        name="Qwen3-4B",
        titan_model_name="qwen3",
        titan_model_flavor="4B",
        default_tp=4,
        default_ep=1,
        seq_len=8192,
        default_max_resp=7168,
        default_rollout_bs=16,
        default_n_samples=8,
        max_running_requests=128,
        default_mem_fraction_static=0.70,
        train_args="--titan-fsdp-gather-once ",
    ),
    "Qwen3.5-0.8B": _MultiSliceModel(
        name="Qwen3.5-0.8B",
        titan_model_name="qwen3_5",
        titan_model_flavor="0.8B",
        default_tp=2,
        default_ep=1,
        seq_len=8192,
        default_max_resp=4096,
        default_rollout_bs=128,
        default_n_samples=16,
        max_running_requests=256,
        default_mem_fraction_static=0.70,
        default_disable_radix_cache=True,
        sglang_args=QWEN35_ENGINE_ARGS,
        sglang_env=QWEN35_ENGINE_ENV,
        rollout_args=_DAPO_ROLLOUT_ARGS,
        eval_data=_DAPO_EVAL_DATA,
        needs_dapo_eval=True,
        train_args="--titan-fsdp-gather-once ",
    ),
    "Qwen3.5-35B-A3B": _MultiSliceModel(
        name="Qwen3.5-35B-A3B",
        titan_model_name="qwen3_5",
        titan_model_flavor="35B-A3B",
        default_tp=2,
        default_ep=2,
        seq_len=16384,
        default_max_resp=4096,
        default_rollout_bs=128,
        default_n_samples=16,
        max_running_requests=128,
        # TP=2/EP=2 + online FP8 reload (#2431): leaves room for transient BF16 restore + tpu-sync staging
        # during the weight-update window on a 96 GiB TPU v7x chip.
        default_mem_fraction_static=0.32,
        default_rollout_fp8=True,
        # Qwen3.5 has 30/40 GDN/Mamba layers; with RadixCache enabled SGLang reserves 5 Mamba slots
        # per request, clamping concurrency to 38 at mem_fraction_static=0.32 instead of 128.
        default_disable_radix_cache=True,
        sglang_args=QWEN35_ENGINE_ARGS,
        sglang_env=QWEN35_ENGINE_ENV,
        sglang_fp8_env=QWEN35_FP8_ENGINE_ENV,
        titan_fp8_filter_fqns=QWEN35_TITAN_FP8_FILTER,
        rollout_args=_DAPO_ROLLOUT_ARGS,
        eval_data=_DAPO_EVAL_DATA,
        needs_dapo_eval=True,
    ),
}


@dataclass(frozen=True)
class _Recipe:
    # None: one pass over the prompt set (--num-epoch 1)
    num_rollout: int | None
    rollout_batch_size: int | None
    n_samples_per_prompt: int | None
    enable_eval: bool


_RECIPES: dict[str, _Recipe] = {
    "two_step": _Recipe(2, 8, 4, enable_eval=False),
    "smoke": _Recipe(3, 8, 4, enable_eval=False),
    "bench": _Recipe(4, None, None, enable_eval=False),
    "full": _Recipe(100, None, None, enable_eval=True),
    "epoch": _Recipe(None, None, None, enable_eval=True),
}


def _split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace(",", " ").split() if item.strip()]


def _tito_tokenizer() -> ModuleType:
    # Imported on use: it loads sglang and torch, which no role of a run without --tito-model needs.
    from miles.utils.chat_template_utils import tito_tokenizer

    return tito_tokenizer


def _reward_flag_values(extra_args: str) -> dict[str, str]:
    """The reward flags `--extra-args` sets and their values, as argparse reads `--flag V` and `--flag=V`.

    A flag without a value (last on the line, followed by another flag, or `--flag=`) is refused here: argparse
    would refuse it too, but only in the submitted job.
    """
    tokens = shlex.split(extra_args)
    values: dict[str, str] = {}
    for index, token in enumerate(tokens):
        flag, joined, value = token.partition("=")
        if flag not in _REWARD_FLAGS:
            continue
        if not joined:
            value = tokens[index + 1] if index + 1 < len(tokens) else ""
            if value.startswith("-"):
                value = ""
        if not value:
            raise ValueError(f"--extra-args {flag} needs a value: `{flag} V` or `{flag}=V`")
        values[flag] = value
    return values


def _validate_topology_devices(topology: str, expected_devices: int) -> None:
    parts = [part.strip() for part in topology.split(",") if part.strip()]
    try:
        dims = [int(part) for part in parts]
    except ValueError as err:
        raise ValueError(
            f"--trainer-topology {topology!r} must be comma-separated positive integers (e.g. '2,2,4,2')"
        ) from err
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"--trainer-topology {topology!r} must be comma-separated positive integers (e.g. '2,2,4,2')")
    devices = math.prod(dims)
    if devices != expected_devices:
        raise ValueError(
            f"--trainer-topology {topology!r} has {devices} devices, expected {expected_devices} "
            f"(num_nodes * num_gpus_per_node)"
        )


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: command_utils.create_run_id())
    model_name: Literal["Qwen3-4B", "Qwen3.5-0.8B", "Qwen3.5-35B-A3B"] = "Qwen3-4B"
    recipe: Literal["two_step", "smoke", "bench", "full", "epoch"] = "full"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    num_nodes: int | None = None
    head_ip: str = ""
    # Optional explicit 1-based rank for `worker`; derived/verified from `--trainer-hosts` when set.
    node_rank: int | None = None
    worker_ip: str = ""
    num_gpus_per_node: int = _V7X_DEVICES_PER_HOST
    trainer_hosts: str = ""
    trainer_topology: str = ""
    rollout_hosts: str = ""
    rollout_engine_addrs: str = ""
    tp_size: int | None = None
    ep_size: int | None = None
    sglang_port: int = 30000
    sglang_port_stride: int = 10
    nccl_port_base: int = 31000
    slice_port_base: int = 30100
    mem_fraction_static: float | None = None
    max_running_requests: int | None = None
    disable_radix_cache: bool | None = None
    kv_cache_dtype: str = "bfloat16"
    sglang_env_script: str = "/sgl-workspace/sglang/benchmark/tpu/common_env.sh"
    sglang_extra_args: str = ""
    compile_cache_dir: str = ""
    compile_warmup: bool = True
    rollout_fp8: bool | None = None
    train_fp8: bool = False
    titan_fp8_recipe: TitanFp8Recipe | None = None
    fully_async: bool = False
    routing_replay: bool = False
    optimizer_cpu_offload: bool = False
    weight_transfer_protocol: WeightTransferProtocol = "tpu-sync"
    tpu_sync_parallelism: int = 8
    tpu_sync_group_size: int = 16
    tpu_sync_registration_timeout: float = 120.0
    tpu_sync_release_staging_hbm: bool = True
    tpu_sync_return_after_d2h: bool = False
    discovery_timeout: float = 1800.0
    weight_update_timeout: float = 600.0
    update_weights_timeout: float | None = None
    graceful_ray_stop: bool = True
    # Multi-turn agent run through the session server; `train` needs all four, `sglang` reads --tito-model.
    custom_agent_function_path: str = ""
    agent_prompt_data: str = ""
    use_session_server: Literal["v1", "v2"] | None = None
    tito_model: str = ""
    extra_args: str = ""

    def __post_init__(self) -> None:
        if self.model_name not in _MODELS:
            raise ValueError(f"--model-name {self.model_name!r}: expected one of {tuple(_MODELS)}")
        if self.recipe not in _RECIPES:
            raise ValueError(f"--recipe {self.recipe!r}: expected one of {tuple(_RECIPES)}")
        if self.num_nodes is not None and self.num_nodes < 1:
            raise ValueError(f"--num-nodes must be >= 1, got {self.num_nodes}")
        if self.num_gpus_per_node < 1 or self.num_gpus_per_node > _V7X_DEVICES_PER_HOST:
            raise ValueError(
                f"--num-gpus-per-node must be in 1..{_V7X_DEVICES_PER_HOST}, got {self.num_gpus_per_node}"
            )
        if self.effective_tp_size not in (1, 2, 4, 8):
            raise ValueError(f"--tp-size must be one of (1, 2, 4, 8), got {self.effective_tp_size}")
        if self.effective_ep_size not in (1, self.effective_tp_size):
            raise ValueError(
                f"--ep-size must be 1 or --tp-size ({self.effective_tp_size}) for tpu-sync, "
                f"got {self.effective_ep_size}"
            )
        if self.titan_fp8_recipe is not None and not self.train_fp8:
            raise ValueError("--titan-fp8-recipe requires --train-fp8")
        if self.titan_fp8_recipe is not None and self.titan_fp8_recipe not in get_args(TitanFp8Recipe):
            raise ValueError(
                f"--titan-fp8-recipe {self.titan_fp8_recipe!r}: expected one of {get_args(TitanFp8Recipe)}"
            )
        if self.train_fp8 and not self.effective_rollout_fp8:
            raise ValueError("--train-fp8 requires --rollout-fp8")
        if self.weight_transfer_protocol not in get_args(WeightTransferProtocol):
            raise ValueError(
                f"--weight-transfer-protocol {self.weight_transfer_protocol!r}: "
                f"expected one of {get_args(WeightTransferProtocol)}"
            )
        if self.weight_transfer_protocol == "tpu-delta" and (
            self.effective_rollout_fp8 or self.train_fp8 or self.titan_fp8_recipe is not None
        ):
            raise ValueError(
                "tpu-delta supports BF16-to-BF16 weight sync only; disable --rollout-fp8/--train-fp8/--titan-fp8-recipe"
            )
        if self.tpu_sync_return_after_d2h and self.weight_transfer_protocol != "tpu-delta":
            raise ValueError("--tpu-sync-return-after-d2h is only supported with --weight-transfer-protocol tpu-delta")
        if self.tpu_sync_parallelism <= 0:
            raise ValueError(f"--tpu-sync-parallelism must be positive, got {self.tpu_sync_parallelism}")
        if self.tpu_sync_group_size <= 0:
            raise ValueError(f"--tpu-sync-group-size must be positive, got {self.tpu_sync_group_size}")
        if self.tpu_sync_registration_timeout <= 0:
            raise ValueError(
                f"--tpu-sync-registration-timeout must be positive, got {self.tpu_sync_registration_timeout}"
            )
        if self.discovery_timeout <= 0:
            raise ValueError(f"--discovery-timeout must be positive, got {self.discovery_timeout}")
        if self.weight_update_timeout <= 0:
            raise ValueError(f"--weight-update-timeout must be positive, got {self.weight_update_timeout}")
        if self.update_weights_timeout is not None and self.update_weights_timeout <= 0:
            raise ValueError(f"--update-weights-timeout must be positive, got {self.update_weights_timeout}")
        if self.sglang_port_stride <= 0:
            raise ValueError(f"--sglang-port-stride must be positive, got {self.sglang_port_stride}")
        if self.max_running_requests is not None and self.max_running_requests <= 0:
            raise ValueError(f"--max-running-requests must be positive, got {self.max_running_requests}")

        hosts = _split_csv(self.trainer_hosts)
        if hosts:
            if len(set(hosts)) != len(hosts):
                raise ValueError(f"--trainer-hosts contains duplicate entries: {hosts}")
            if self.head_ip and hosts[0] != self.head_ip:
                raise ValueError(
                    f"--trainer-hosts[0] ({hosts[0]!r}) must match --head-ip ({self.head_ip!r}) "
                    "so rank 0 aligns with physical TPU slice order"
                )
            if self.num_nodes is not None and len(hosts) != self.num_nodes:
                raise ValueError(f"--trainer-hosts has {len(hosts)} host(s), expected --num-nodes ({self.num_nodes})")
        elif self.effective_num_nodes > 1:
            raise ValueError("--trainer-hosts must list all --num-nodes trainer hosts in slice order")

        rhosts = _split_csv(self.rollout_hosts)
        if rhosts and len(set(rhosts)) != len(rhosts):
            raise ValueError(f"--rollout-hosts contains duplicate entries: {rhosts}")

        if not self.trainer_topology and self.effective_num_nodes not in _DEFAULT_TRAINER_TOPOLOGIES:
            raise ValueError(
                f"--trainer-topology is required for --num-nodes {self.effective_num_nodes} "
                f"(built-in defaults cover {sorted(_DEFAULT_TRAINER_TOPOLOGIES)})"
            )
        _validate_topology_devices(self.resolved_trainer_topology, self.effective_num_nodes * self.num_gpus_per_node)
        self._validate_agent_args()

    def _validate_agent_args(self) -> None:
        if self.tito_model:
            tito_models = tuple(t.value for t in _tito_tokenizer().TITOTokenizerType)
            if self.tito_model not in tito_models:
                raise ValueError(f"--tito-model {self.tito_model!r}: expected one of {tito_models}")
        if self.use_session_server is not None and self.use_session_server not in ("v1", "v2"):
            raise ValueError(f"--use-session-server {self.use_session_server!r}: expected v1 or v2")
        partners = {
            "--agent-prompt-data": self.agent_prompt_data,
            "--use-session-server": self.use_session_server,
            "--tito-model": self.tito_model,
        }
        if not self.custom_agent_function_path:
            # --tito-model alone is the `sglang` role's flag; `train` refuses it without an agent.
            if given := [flag for flag, value in partners.items() if value and flag != "--tito-model"]:
                raise ValueError(f"{', '.join(given)} requires --custom-agent-function-path")
            return
        if missing := [flag for flag, value in partners.items() if not value]:
            raise ValueError(f"--custom-agent-function-path requires {', '.join(missing)}")
        # without a reward flag miles fails at the first scored group, after the model and engines are up
        if not _reward_flag_values(self.extra_args):
            raise ValueError(
                "--custom-agent-function-path needs a reward: --custom-rm-path or --rm-type in --extra-args"
            )
        if _RECIPES[self.recipe].enable_eval:
            raise ValueError(
                f"--recipe {self.recipe} evaluates on a single-turn math set, which an agent run cannot answer; "
                "use two_step, smoke or bench and set the run length in --extra-args"
            )
        if self.effective_max_response_len >= self.model.seq_len:
            raise ValueError(
                f"--extra-args --rollout-max-response-len {self.effective_max_response_len} leaves no room for a "
                f"prompt in the {self.model.seq_len}-token context of {self.model_name}"
            )

    @property
    def effective_num_nodes(self) -> int:
        if self.num_nodes is not None:
            return self.num_nodes
        hosts = _split_csv(self.trainer_hosts)
        return len(hosts) if hosts else 1

    @property
    def model(self) -> _MultiSliceModel:
        return _MODELS[self.model_name]

    @property
    def effective_max_response_len(self) -> int:
        """The preset's response length, or the one `--extra-args --rollout-max-response-len` sets (it comes last)."""
        override = _extra_args_int(self.extra_args, "--rollout-max-response-len")
        return self.model.default_max_resp if override is None else override

    @property
    def effective_tp_size(self) -> int:
        return self.model.default_tp if self.tp_size is None else self.tp_size

    @property
    def effective_ep_size(self) -> int:
        return self.model.default_ep if self.ep_size is None else self.ep_size

    @property
    def effective_rollout_fp8(self) -> bool:
        return self.model.default_rollout_fp8 if self.rollout_fp8 is None else self.rollout_fp8

    @property
    def effective_mem_fraction_static(self) -> float:
        return self.model.default_mem_fraction_static if self.mem_fraction_static is None else self.mem_fraction_static

    @property
    def effective_max_running_requests(self) -> int:
        return self.model.max_running_requests if self.max_running_requests is None else self.max_running_requests

    @property
    def effective_disable_radix_cache(self) -> bool:
        return self.model.default_disable_radix_cache if self.disable_radix_cache is None else self.disable_radix_cache

    @property
    def effective_update_weights_timeout(self) -> float:
        if self.update_weights_timeout is not None:
            return self.update_weights_timeout
        # Rank 0 runs init/prepare, registration wait, transfer, and install sequentially.
        return 3.0 * self.weight_update_timeout + self.tpu_sync_registration_timeout

    @property
    def engines_per_rollout_host(self) -> int:
        return _V7X_DEVICES_PER_HOST // self.effective_tp_size

    @property
    def resolved_head_ip(self) -> str:
        if self.head_ip:
            return self.head_ip
        hosts = _split_csv(self.trainer_hosts)
        if hosts:
            return hosts[0]
        raise ValueError(
            "Pass --head-ip or --trainer-hosts (cross-slice tpu-sync cannot bind the trainer head to loopback)"
        )

    @property
    def resolved_trainer_hosts(self) -> list[str]:
        return _split_csv(self.trainer_hosts) or [self.resolved_head_ip]

    @property
    def resolved_trainer_topology(self) -> str:
        return self.trainer_topology or _DEFAULT_TRAINER_TOPOLOGIES[self.effective_num_nodes]

    @property
    def resolved_engine_addrs(self) -> list[str]:
        if self.rollout_engine_addrs:
            return _split_csv(self.rollout_engine_addrs)
        return [
            f"http://{host}:{self.sglang_port + slot * self.sglang_port_stride}"
            for host in _split_csv(self.rollout_hosts)
            for slot in range(self.engines_per_rollout_host)
        ]


def _trainer_slicebuilder_addresses(args: ScriptArgs) -> str:
    return ",".join(
        f"{host}:{args.slice_port_base + dev}"
        for host in args.resolved_trainer_hosts
        for dev in range(args.num_gpus_per_node)
    )


def _trainer_env(args: ScriptArgs) -> dict[str, str]:
    return tpu_trainer_env(
        topology=args.resolved_trainer_topology,
        slicebuilder_addresses=_trainer_slicebuilder_addresses(args),
        compile_cache_dir=args.compile_cache_dir,
        # Each slice declares its own topology via TORCH_TPU_SLICEBUILDER_ADDRESSES; skip GCE metadata queries
        # so multi-slice hosts do not read conflicting single-VM metadata.
        extra_env={"TPU_SKIP_MDS_QUERY": "true"},
    )


def _tito_parser_args(args: ScriptArgs) -> str:
    """The parsers miles binds to --tito-model, less those --sglang-extra-args names (a different one is refused)."""
    if not args.tito_model:
        return ""
    given = {
        flag: _extra_args_value(args.sglang_extra_args, flag) for flag in ("--reasoning-parser", "--tool-call-parser")
    }
    reasoning_parser, tool_call_parser = _tito_tokenizer().resolve_reasoning_and_tool_call_parser(
        args.tito_model, given["--reasoning-parser"], given["--tool-call-parser"]
    )
    bound = {"--reasoning-parser": reasoning_parser, "--tool-call-parser": tool_call_parser}
    return "".join(f"{flag} {value} " for flag, value in bound.items() if value is not None and given[flag] is None)


def _sglang_slot_command(args: ScriptArgs, slot: int, *, exec_python: bool = False) -> str:
    model = args.model
    tp_size = args.effective_tp_size
    ep_size = args.effective_ep_size
    rollout_fp8 = args.effective_rollout_fp8
    engines = args.engines_per_rollout_host
    max_reqs = args.effective_max_running_requests
    port = args.sglang_port + slot * args.sglang_port_stride
    nccl_port = args.nccl_port_base + slot * 100
    base_gpu_id = slot * tp_size
    sb_addrs = ",".join(f"127.0.0.1:{args.slice_port_base + dev}" for dev in range(_V7X_DEVICES_PER_HOST))

    slice_env = tpu_slice_env(
        topology="2,2,1,2",
        slicebuilder_addresses=sb_addrs,
    )
    env_parts = [
        *(f"{key}={shlex.quote(value)}" for key, value in slice_env.items()),
        # Independent rollout slices declare their own slice builders instead of querying GCE metadata.
        "TPU_SKIP_MDS_QUERY=true",
        # the batched ragged paged attention reads this KV layout fastest; the cache stays bf16
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1",
        *(
            f"{key}={shlex.quote(os.environ.get(key, default))}"
            for key, default in _EXTERNAL_ENGINE_ENV_DEFAULTS.items()
        ),
        # Match the trainer's temperature-scaled logprobs, overriding inherited environment settings.
        "SGLANG_RETURN_ORIGINAL_LOGPROB=0",
    ]
    if engines > 1:
        env_parts.append(
            f"SGLANG_TPU_SHARED_SLICE={base_gpu_id},{_V7X_DEVICES_PER_HOST},"
            f"127.0.0.1:{args.slice_port_base + _V7X_DEVICES_PER_HOST}"
        )
    if args.compile_cache_dir:
        # the store keys the environment; these two are new on every launch, so keyed, no run would find another's
        env_parts.append("SGLANG_TPU_LOWERED_GRAPH_UNKEYED_ENV=SGLANG_ADMIN_API_KEY,TORCH_TPU_INTERNAL_TOPMOST_PID")
        env_parts.append(f"TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT={args.compile_cache_dir}/engine_slot{slot}")
    if model.sglang_env:
        env_parts.append(model.sglang_env.strip())
    if rollout_fp8 and model.sglang_fp8_env:
        env_parts.append(model.sglang_fp8_env.strip())

    extra_sglang = f"{args.sglang_extra_args.strip()} " if args.sglang_extra_args.strip() else ""

    cmd = (
        f"{' '.join(env_parts)} "
        f"{'exec ' if exec_python else ''}python3 -m sglang.launch_server "
        f"--model-path {args.model_dir}/{model.name} "
        f"{tpu_engine_flags(kv_cache_dtype=args.kv_cache_dtype, context_length=model.seq_len)}"
        f"--tp-size {tp_size} "
        f"--base-gpu-id {base_gpu_id} "
        "--gpu-id-step 1 "
        f"--mem-fraction-static {args.effective_mem_fraction_static} "
        f"--max-running-requests {max_reqs} "
        f"--torch-compile-max-bs {max_reqs} "
        f"{'--disable-radix-cache ' if args.effective_disable_radix_cache else ''}"
        f"{model.sglang_args}"
        f"{f'--ep-size {ep_size} ' if ep_size > 1 else ''}"
        f"{'--quantization fp8 --tpu-fp8-runtime channelwise ' if rollout_fp8 else ''}"
        f"{'--enable-return-routed-experts ' if args.routing_replay else ''}"
        f"{f'--unsafe-load-torch-compile-bundle {args.compile_cache_dir}/engine_slot{slot} ' if args.compile_cache_dir else ''}"
        f"{_tito_parser_args(args)}"
        f"{extra_sglang}"
        f"--host 0.0.0.0 --port {port} --nccl-port {nccl_port}"
    )
    return cmd


def _prepare(args: ScriptArgs) -> None:
    """Fetch the checkpoint; the math sets too unless the run brings its own prompts (`--agent-prompt-data`)."""
    model = args.model
    dataset_cmds: list[str] = []
    if model.needs_dapo_eval:
        eval_file = f"{args.data_dir}/{_DAPO_EVAL_DATA}/{_DAPO_EVAL_DATA}.jsonl"
        dataset_cmds.append(
            f"[ -f {eval_file} ] || python3 tools/add_dapo_answer_instruction.py "
            f"--src {args.data_dir}/aime-2024/aime-2024.jsonl --dst {eval_file}"
        )
    prepare_model_and_data(
        args,
        [f"hf download Qwen/{model.name} --local-dir {args.model_dir}/{model.name}"],
        dataset_cmds,
        math_datasets=not args.custom_agent_function_path,
    )


def _resolve_local_ip(head_ip: str) -> str:
    """Determine this host's IP on the route to head_ip (UDP connect sends no packets)."""
    bare = head_ip.strip("[]")
    family = socket.AF_INET6 if ":" in bare else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect((bare, 6379))
            return sock.getsockname()[0]
        except OSError:
            return socket.gethostbyname(socket.gethostname())


def _resolve_worker_rank(args: ScriptArgs) -> int:
    """Resolve and validate the worker's 1-based Ray node rank."""
    hosts = _split_csv(args.trainer_hosts)
    if hosts:
        local_ip = args.worker_ip.strip() or _resolve_local_ip(args.resolved_head_ip)
        if local_ip not in hosts:
            raise ValueError(
                f"Local IP {local_ip!r} is not in --trainer-hosts ({hosts}); "
                "pass --worker-ip if this host has multiple interfaces"
            )
        derived_rank = hosts.index(local_ip)
        if derived_rank == 0:
            raise ValueError(
                f"Local IP {local_ip!r} is --trainer-hosts[0] (head / rank 0); run `train` here, not `worker`"
            )
        if args.node_rank is not None and args.node_rank != derived_rank:
            raise ValueError(
                f"--node-rank ({args.node_rank}) disagrees with --trainer-hosts index ({derived_rank}) "
                f"for local IP {local_ip!r}"
            )
        return derived_rank
    if args.node_rank is None:
        raise ValueError("worker requires --trainer-hosts (recommended) or an explicit --node-rank >= 1")
    if args.node_rank < 1:
        raise ValueError(f"worker --node-rank must be >= 1 (head is rank 0), got {args.node_rank}")
    return args.node_rank


def _wait_for_head_port(args: ScriptArgs) -> None:
    U = args.create_backend()
    head_ip = args.resolved_head_ip
    # Use Python's stdlib socket rather than `nc`, which is not installed in radixark/miles:dev-tpu.
    probe = (
        "python3 -c 'import socket, sys; socket.create_connection((sys.argv[1], 6379), timeout=2).close()' "
        f"{shlex.quote(head_ip)} 2>/dev/null; echo $?"
    )
    for _ in range(60):
        # exec_command_cpu raises on a non-zero exit, so the probe reports through stdout.
        if U.exec_command_cpu(probe, capture_output=True).strip() == "0":
            return
        print(f"waiting for head {head_ip}:6379 ...")
        U.exec_command_cpu("sleep 5")
    raise TimeoutError(f"Timed out waiting for Ray head {head_ip}:6379 after 300s")


def _wait_for_ray_gpus(args: ScriptArgs, expected_gpus: int) -> None:
    """The head reports only its own devices until workers join, and a job submitted then gets fewer nodes."""
    U = args.create_backend()
    for _ in range(120):
        if f"{expected_gpus}.0 GPU" in U.exec_command_cpu("ray status 2>/dev/null || true", capture_output=True):
            print(f"[ray] cluster ready: {expected_gpus} GPUs")
            break
        U.exec_command_cpu("sleep 5")
    # Submit either way: the job's own resource error names the shortfall, and this leaves it in the log.
    U.exec_command_cpu("ray status")


def _math_task_args(args: ScriptArgs) -> str:
    model = args.model
    return (
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        """--apply-chat-template-kwargs '{"enable_thinking":false}' """
        "--rollout-shuffle "
        f"{model.rollout_args}"
    )


def _sequence_budget_args(args: ScriptArgs) -> str:
    """The prompt budget of a math run, or the sample budget of an agent run.

    A math prompt is bounded by `--rollout-max-prompt-len`: the context less the preset's response. An agent may
    start a turn anywhere under `--max-seq-len`, and that turn's response must still fit the engine's context (the
    preset's sequence length, also the longest sample the trainer takes), so its budget is the context less the
    response length in effect, the one `--extra-args --rollout-max-response-len` sets included. An explicit
    `--max-seq-len` in `--extra-args` stands as given.
    """
    model = args.model
    if not args.custom_agent_function_path:
        return f"--rollout-max-prompt-len {model.seq_len - model.default_max_resp} "
    if _extra_args_value(args.extra_args, "--max-seq-len") is not None:
        return ""
    return f"--max-seq-len {model.seq_len - args.effective_max_response_len} "


def _agent_task_args(args: ScriptArgs) -> str:
    """The prompts stay `messages` lists (no --apply-chat-template): the session server renders every turn."""
    return (
        f"--prompt-data {shlex.quote(args.agent_prompt_data)} "
        "--input-key messages "
        """--apply-chat-template-kwargs '{"enable_thinking":false}' """
        "--rollout-shuffle "
        f"--custom-generate-function-path {_AGENT_GENERATE_FUNCTION} "
        f"--custom-agent-function-path {shlex.quote(args.custom_agent_function_path)} "
        f"--use-session-server {args.use_session_server} "
        f"--tito-model {args.tito_model} "
    )


app = typer.Typer()


@app.command()
@command_utils.dataclass_cli
def prepare(args: ScriptArgs) -> None:
    """Download the model checkpoint, and for a math run the DAPO / AIME datasets."""
    _prepare(args)


@app.command()
@command_utils.dataclass_cli
def sglang(args: ScriptArgs) -> None:
    """Serve `8 // tp_size` SGLang-TorchTPU engines on an independent `2x2x1` rollout host."""
    U = args.create_backend()
    engines = args.engines_per_rollout_host
    unset_masks = "unset TPU_VISIBLE_CHIPS TPU_CHIPS_PER_HOST_BOUNDS TPU_HOST_BOUNDS && "
    preamble = f"{unset_masks}source {shlex.quote(args.sglang_env_script)} && "
    if engines == 1:
        U.exec_command_cpu(preamble + _sglang_slot_command(args, slot=0))
        return
    launches = " ".join(
        f"({_sglang_slot_command(args, slot, exec_python=True)}) & pids+=($!);" for slot in range(engines)
    )
    U.exec_command_cpu(
        f"{preamble}{{ pids=(); {launches} "
        "trap 'kill \"${pids[@]}\" 2>/dev/null || true' INT TERM; "
        'wait -n; rc=$?; kill "${pids[@]}" 2>/dev/null || true; wait; exit $rc; }'
    )


@app.command()
@command_utils.dataclass_cli
def worker(args: ScriptArgs) -> None:
    """Trainer worker role: join the head's Ray cluster with MILES_RAY_NODE_RANK and block."""
    head_ip = args.resolved_head_ip
    node_rank = _resolve_worker_rank(args)
    U = args.create_backend()
    stop_cmd = "ray stop --grace-period 60" if args.graceful_ray_stop else "ray stop --force"
    U.exec_command_cpu(f"{stop_cmd} || true")
    _wait_for_head_port(args)
    U.exec_command_cpu(
        "unset TPU_VISIBLE_CHIPS TPU_CHIPS_PER_HOST_BOUNDS TPU_HOST_BOUNDS && "
        f"export PYTHONUNBUFFERED=1 MILES_RAY_NODE_RANK={node_rank} && "
        f"ray start --address={head_ip}:6379 "
        f"--num-gpus={args.num_gpus_per_node} "
        "--disable-usage-stats "
        "--block"
    )


@app.command()
@command_utils.dataclass_cli
def train(args: ScriptArgs) -> None:
    """Trainer head role (rank 0): prepare, start/join Ray, and submit the tpu-sync GRPO job."""
    head_ip = args.resolved_head_ip
    engine_addrs = args.resolved_engine_addrs
    if not engine_addrs:
        raise ValueError("train requires --rollout-hosts or --rollout-engine-addrs")
    if args.tito_model and not args.custom_agent_function_path:
        raise ValueError("train: --tito-model requires --custom-agent-function-path")
    _prepare(args)
    _clear_chip_masks()
    U = args.create_backend()
    model = args.model
    recipe = _RECIPES[args.recipe]

    rollout_bs = model.default_rollout_bs if recipe.rollout_batch_size is None else recipe.rollout_batch_size
    n_samples = model.default_n_samples if recipe.n_samples_per_prompt is None else recipe.n_samples_per_prompt
    global_bs = rollout_bs * n_samples
    num_nodes = args.effective_num_nodes
    total_rollout_gpus = len(engine_addrs) * args.effective_tp_size
    total_trainer_gpus = num_nodes * args.num_gpus_per_node

    os.environ["MASTER_ADDR"] = head_ip  # backend-parity-exempt: the Ray backend reads it here
    os.environ["MILES_RAY_NODE_RANK"] = "0"  # backend-parity-exempt: ray start on this host reads it

    ckpt_args = f"--hf-checkpoint {args.model_dir}/{model.name}"

    rollout_args = (
        f"{_agent_task_args(args) if args.custom_agent_function_path else _math_task_args(args)}"
        f"{'--num-epoch 1 ' if recipe.num_rollout is None else f'--num-rollout {recipe.num_rollout} '}"
        f"--rollout-batch-size {rollout_bs} "
        f"--n-samples-per-prompt {n_samples} "
        f"--rollout-max-response-len {model.default_max_resp} "
        f"{_sequence_budget_args(args)}"
        "--rollout-temperature 1 "
        f"--global-batch-size {global_bs} "
    )

    eval_args = ""
    if recipe.enable_eval:
        eval_args = (
            "--eval-interval 10 "
            f"--eval-prompt-data aime {args.data_dir}/{model.eval_data}/{model.eval_data}.jsonl "
            "--n-samples-per-eval-prompt 4 "
            f"--eval-max-response-len {model.default_max_resp} "
            "--eval-top-p 1 "
        )

    grpo_args = "--advantage-estimator grpo --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 "

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        f"{'--optimizer-cpu-offload ' if args.optimizer_cpu_offload else ''}"
    )

    sglang_args = (
        f"--rollout-external-engine-addrs {' '.join(engine_addrs)} "
        f"--rollout-external-engine-discovery-timeout {args.discovery_timeout} "
        f"--rollout-num-gpus {total_rollout_gpus} "
        f"--rollout-num-gpus-per-engine {args.effective_tp_size} "
        f"{f'--sglang-ep-size {args.effective_ep_size} ' if args.effective_ep_size > 1 else ''}"
    )

    if args.weight_transfer_protocol == "tpu-delta":
        return_flag = (
            "--tpu-sync-return-after-d2h" if args.tpu_sync_return_after_d2h else "--no-tpu-sync-return-after-d2h"
        )
        tpu_sync_args = (
            "--update-weight-transfer-mode custom "
            "--custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.delta.UpdateWeightTpuDelta "
            f"--update-weight-engine-request-timeout {args.weight_update_timeout} "
            f"--update-weights-timeout {args.effective_update_weights_timeout} "
            f"--tpu-sync-registration-timeout {args.tpu_sync_registration_timeout} "
            f"{return_flag} "
        )
    else:
        release_flag = (
            "--tpu-sync-release-staging-hbm"
            if args.tpu_sync_release_staging_hbm
            else "--no-tpu-sync-release-staging-hbm"
        )
        tpu_sync_args = (
            "--update-weight-transfer-mode custom "
            "--custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.raiden.UpdateWeightTpuSync "
            f"--update-weight-engine-request-timeout {args.weight_update_timeout} "
            f"--update-weights-timeout {args.effective_update_weights_timeout} "
            f"--tpu-sync-parallelism {args.tpu_sync_parallelism} "
            f"--tpu-sync-group-size {args.tpu_sync_group_size} "
            f"--tpu-sync-registration-timeout {args.tpu_sync_registration_timeout} "
            f"{release_flag} "
        )

    fp8_filter = f"--titan-fp8-filter-fqns {model.titan_fp8_filter_fqns} " if model.titan_fp8_filter_fqns else ""
    fp8_args = f"--titan-fp8-recipe {args.titan_fp8_recipe or 'rowwise_with_gw_hp'} {fp8_filter}"
    train_backend_args = (
        "--train-backend torchtitan "
        f"--titan-model-name {model.titan_model_name} "
        f"--titan-model-flavor {model.titan_model_flavor} "
        f"--seq-length {model.seq_len} "
        "--micro-batch-size 1 "
        "--gradient-checkpointing "
        "--distributed-backend tpu_dist "
        f"{'--compile-warmup ' if args.compile_warmup else ''}"
        f"{'--use-rollout-routing-replay ' if args.routing_replay else ''}"
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {model.seq_len} "
        f"{fp8_args if args.train_fp8 else ''}"
        f"{model.train_args}"
    )

    misc_args = (
        f"--actor-num-nodes {num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"{'--fully-async ' if args.fully_async else ''}"
    )

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{eval_args} "
        f"{grpo_args} "
        f"{optimizer_args} "
        f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{sglang_args} "
        f"{tpu_sync_args} "
        f"{train_backend_args} "
        f"{misc_args} "
        f"{args.extra_args} "
    )

    before_submit = (lambda: _wait_for_ray_gpus(args, total_trainer_gpus)) if num_nodes > 1 else None
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=None,
        train_script="train_async.py" if args.fully_async else "train.py",
        extra_env_vars=_trainer_env(args),
        before_ray_job_submit=before_submit,
    )


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
