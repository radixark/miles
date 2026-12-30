"""Benchmark GPU-delta compression and receiver updates from one NVFP4 HF base.

Usage, defaults, saved-delta replay, profiling and timing scopes: tests/manual/gpu_delta/README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import orjson
import zstandard
from miles_gpu_delta.trainer.client import clear_gpu_delta_state, get_gpu_delta_info
from miles_gpu_delta.trainer.session import activate_publication, engine_identities
from miles_gpu_delta.utils.publication import (
    CODECS,
    DTYPE_BYTES,
    FRAME_BYTES,
    PublicationWriter,
    canonical_json,
    checkpoint_plan_digest,
    configured_codec,
    configured_skip_payload_hash,
    read_checkpoint_plan,
    read_publication_metadata,
    read_safetensors_headers,
    seal_publication,
    sha256,
    validate_frame_bytes,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """First-class rollout serving configuration for GPU-delta end-to-end benchmarking."""

    name: str
    description: str
    default_ports: tuple[int, ...]
    allowed_engine_counts: tuple[int, ...]
    dp_attention: bool
    scale_parallel_keys: tuple[str, ...]
    default_draft_self: bool
    server_args: dict[str, object]
    draft_args: dict[str, object]
    server_env: dict[str, str]


BENCHMARK_CONFIGS: dict[str, BenchmarkConfig] = {
    # GLM-5.2 NVFP4 W4A16 recipe (CuTe DSL + no MoE A2A avoids MegaMoE dependency on public branches).
    "glm5.2": BenchmarkConfig(
        name="glm5.2",
        description="GLM-5.2 NVFP4 W4A16 (2x EP4/DP4 or 1x EP8/DP8, FlashMLA DSA, EAGLE MTP)",
        default_ports=(31000, 31100),
        allowed_engine_counts=(1, 2),
        dp_attention=True,
        scale_parallel_keys=("tp_size", "attn_dp_size", "ep_size"),
        default_draft_self=True,
        server_args={
            "dtype": "bfloat16",
            "kv_cache_dtype": "fp8_e4m3",
            "tp_size": 8,
            "attn_dp_size": 8,
            "ep_size": 8,
            "pp_size": 1,
            "enable_dp_lm_head": True,
            "enable_fp32_lm_head": True,
            "attention_backend": "dsa",
            "dsa_prefill_backend": "flashmla_sparse",
            "dsa_decode_backend": "flashmla_kv",
            "dsa_topk_backend": "flashinfer",
            "moe_runner_backend": "flashinfer_cutedsl",
            "moe_a2a_backend": "none",
            "moe_dense_tp_size": 1,
            "disable_shared_experts_fusion": True,
            "mem_fraction_static": 0.83,
            "max_running_requests": 128,
            "page_size": 64,
            "chunked_prefill_size": 32768,
            "max_prefill_tokens": 32768,
            "cuda_graph_backend_prefill": "disabled",
            "disable_flashinfer_autotune": True,
            "cuda_graph_backend_decode": "full",
            "cuda_graph_bs_decode": [1],
            "cuda_graph_max_bs_decode": 1,
            "reasoning_parser": "glm45",
            "tokenizer_worker_num": 1,
            "weight_cache_mode": "off",
            "weight_loader_prefetch_checkpoints": True,
            "weight_loader_prefetch_num_threads": 4,
            # Leave headroom above SGLang's 300 s default watchdog for gpu-delta edge cases.
            "watchdog_timeout": 600,
            "trust_remote_code": True,
            "skip_server_warmup": True,
        },
        draft_args={
            "speculative_algorithm": "EAGLE",
            "speculative_num_steps": 3,
            "speculative_eagle_topk": 1,
            "speculative_num_draft_tokens": 4,
            "speculative_moe_runner_backend": "triton",
            "speculative_moe_a2a_backend": "none",
            "speculative_dsa_topk_backend": "sgl-kernel",
            "speculative_draft_model_quantization": "unquant",
            "enable_draft_weights_cpu_backup": True,
        },
        server_env={
            "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN": "0",
            "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "1",
            "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION": "0",
            "SGLANG_DSA_FUSE_TOPK": "1",
            "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "0",
            "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK": "large",
            "INDEXER_ROPE_NEOX_STYLE": "0",
            "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_RUST_BUILD_MODE": "never",
            "SGLANG_BUILD_RUST_EXTS": "none",
            "PYTHONUNBUFFERED": "1",
        },
    ),
    # Kimi-K3.1-Pro NVFP4 W4A16 RL recipe (TP8 / EP2xETP4 / DCP8, HiCache write_through, lean bs=[8] CG).
    "k3.1": BenchmarkConfig(
        name="k3.1",
        description="Kimi-K3.1-Pro NVFP4 W4A16 (1x TP8 / EP2xETP4 / DCP8, FlashInfer CuTe DSL, HiCache)",
        default_ports=(31000,),
        allowed_engine_counts=(1,),
        dp_attention=False,
        scale_parallel_keys=(),
        default_draft_self=False,
        server_args={
            "dtype": "bfloat16",
            "kv_cache_dtype": "fp8_e4m3",
            "quantization": "modelopt_fp4",
            "tp_size": 8,
            "ep_size": 2,
            "pp_size": 1,
            "dcp_size": 8,
            "dcp_comm_backend": "fi_a2a",
            "dcp_replicate_q_proj": True,
            "moe_runner_backend": "flashinfer_cutedsl",
            "moe_a2a_backend": "none",
            "moe_dense_tp_size": 8,
            "enable_shared_experts_attn_tp": True,
            "disable_shared_experts_fusion": True,
            "language_only": True,
            "enable_fp32_lm_head": True,
            "bf16_gemm_backend": "cutedsl",
            "disable_flashinfer_autotune": True,
            "context_length": 1_047_552,
            "dsa_prefill_backend": "flashmla_kv",
            "dsa_decode_backend": "flashmla_kv",
            "dsa_topk_backend": "sgl-kernel",
            "linear_attn_prefill_backend": "triton",
            "mem_fraction_static": 0.89,
            "mamba_radix_cache_strategy": "extra_buffer_lazy",
            "mamba_full_memory_ratio": 2.2,
            "mamba_ssm_dtype": "float32",
            "max_running_requests": 64,
            "enable_hierarchical_cache": True,
            "hicache_ratio": 4.0,
            "hicache_write_policy": "write_through",
            "reasoning_parser": "kimi_k3",
            "tool_call_parser": "kimi_k3",
            "weight_loader_prefetch_checkpoints": True,
            "weight_loader_prefetch_num_threads": 4,
            # Leave headroom above SGLang's 300 s default watchdog for gpu-delta edge cases.
            "watchdog_timeout": 600,
            "cuda_graph_backend_prefill": "disabled",
            "cuda_graph_backend_decode": "full",
            "cuda_graph_bs_decode": [8],
            "cuda_graph_max_bs_decode": 8,
            "tokenizer_worker_num": 1,
            "weight_cache_mode": "off",
            "trust_remote_code": True,
            "skip_server_warmup": True,
        },
        draft_args={
            "speculative_algorithm": "DFLASH",
            "speculative_dflash_block_size": 8,
            "speculative_draft_kv_cache_dtype": "fp8_e4m3",
            "speculative_draft_attention_backend": "cutedsl_mla",
            "speculative_draft_load_format": "auto",
            "enable_linear_replayssm_spec": True,
            "speculative_draft_model_quantization": "unquant",
            "speculative_moe_runner_backend": "triton",
        },
        server_env={
            "SGLANG_JIT_ROUTE_RADIX": "1",
            "SGLANG_K3_SHARDED_MOE": "0",
            "SGLANG_RAGGED_VERIFY_MODE": "static",
            "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN": "0",
            "NVSHMEM_DISABLE_NCCL": "1",
            "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "0",
            "SGLANG_DSA_FUSE_TOPK": "1",
            "SGLANG_OPT_USE_TOPK_V2": "1",
            "SGLANG_TOPK_V2_MODE": "2",
            "SGLANG_ENABLE_DSA_DCP_FUSED_TOPK": "0",
            "SGLANG_OPT_USE_PREFILL_LITE_TOPK": "0",
            "FLASHINFER_NVFP4_4OVER6": "1",
            "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256": "1",
            "FLASHINFER_NVFP4_4OVER6_ERR_MODE": "MSE",
            "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1",
            "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH": "1",
            "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "1",
            "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "1",
            "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION": "0",
            "HASHINFER_DISABLE_PRESETS": "0",
            "SGLANG_MOE_NVFP4_DISPATCH": "0",
            "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE": "0",
            "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_RUST_BUILD_MODE": "never",
            "SGLANG_BUILD_RUST_EXTS": "none",
            "PYTHONUNBUFFERED": "1",
        },
    ),
}


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _engine_specs(ports):
    if len(ports) not in (1, 2) or len(set(ports)) != len(ports) or any(not 0 < port < 65536 for port in ports):
        raise ValueError("--ports requires one or two distinct valid TCP ports")
    size = 8 // len(ports)
    return [
        {
            "engine_id": f"engine-{i:05d}",
            "port": port,
            "parallel_size": size,
            "gpu_ids": ",".join(str(gpu) for gpu in range(i * size, (i + 1) * size)),
        }
        for i, port in enumerate(ports)
    ]


def _validate_identities(identities, engine_count, config: BenchmarkConfig):
    size = 8 // engine_count
    if sum(len(group) for group in identities.participants) != 8 or len(identities.participants) != engine_count:
        raise ValueError("Expected eight original participants across the requested engines")
    expected_dp = set(range(size)) if config.dp_attention else {0}
    for engine, participants in enumerate(identities.participants):
        if (
            len(participants) != size
            or identities.engine_ids[engine] != f"engine-{engine:05d}"
            or {p["dp_rank"] for p in participants} != expected_dp
            or {p["tp_rank"] for p in participants} != set(range(size))
            or any(p["pp_rank"] != 0 for p in participants)
        ):
            raise ValueError("Engine participant topology differs from the requested TP/DP/EP layout")
    arena_ids = [{p["host_cache_id"] for p in participants} for participants in identities.participants]
    if any(len(ids) != 1 for ids in arena_ids) or len(set().union(*arena_ids)) != engine_count:
        raise ValueError("Each benchmark engine must own one distinct host arena")


def _tensor_index(model):
    headers = read_safetensors_headers(sorted(model.glob("*.safetensors")))
    return {
        name: {"shard": path.name, "offset": offset, "nbytes": nbytes, "dtype": dtype, "shape": shape}
        for name, (path, offset, nbytes, dtype, shape) in headers.items()
    }


def _mutate(raw, name, dtype, seed, version, rate):
    """Finite LSB perturbations; leave scale/routing metadata and static draft alone.

    Packed FP4 toggles a low-nibble value bit; BF16/FP32 toggles only the least
    significant mantissa byte. The explicit per-frame RNG avoids model-size RNG
    arrays. This synthetic distribution is not a claim about real RL deltas.
    """
    result = raw.copy()
    if not name.endswith(".weight") or dtype not in {"U8", "I8", "BF16", "F16", "F32"}:
        return result
    itemsize = DTYPE_BYTES[dtype]
    key = hashlib.sha256(f"{seed}:{version}:{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    for start in range(0, result.size, FRAME_BYTES):
        count = min(FRAME_BYTES, result.size - start) // itemsize
        if count:
            n = max(1, round(rate * count))
            positions = np.unique(rng.integers(0, count, size=n)) * itemsize + start
            result[positions] ^= np.uint8(1)
    return result


def _calibrate(plan, seed, target_ratio):
    # Calibrate on representative frame geometries, including BF16 lane spacing.
    # Full publication overhead is measured after encoding, never silently forced
    # to the requested ratio by changing the Snappy target independently.
    compressor = zstandard.ZstdCompressor(level=1)
    samples = [t for t in plan if t["name"].endswith(".weight") and t["dtype"] in {"U8", "BF16", "F32"}]
    samples = samples[:: max(1, len(samples) // 24)][:24]
    if not samples:
        raise ValueError("No supported mutable weights in checkpoint inventory")
    low, high = 0.000001, 0.02
    for _ in range(16):
        rate = (low + high) / 2
        total = encoded = 0
        for tensor in samples:
            raw = np.zeros(FRAME_BYTES, dtype=np.uint8)
            delta = _mutate(raw, name=tensor["name"], dtype=tensor["dtype"], seed=seed, version=1, rate=rate)
            encoded += len(compressor.compress(delta))
            total += raw.size
        if encoded / total < target_ratio:
            low = rate
        else:
            high = rate
    return (low + high) / 2


def _sample_positions(rng, length, density):
    """Exact i.i.d. Bernoulli(density) byte offsets via geometric inter-arrival gaps (sorted, unique)."""
    if length <= 0 or density <= 0.0:
        return np.empty(0, dtype=np.int64)
    if density >= 1.0:
        return np.arange(length, dtype=np.int64)
    chunks, cursor = [], 0
    while cursor < length:
        remaining = length - cursor
        expected = max(64, int(math.ceil(remaining * density * 1.15)) + 64)
        gaps = rng.geometric(density, size=expected)
        pos = cursor + np.cumsum(gaps, dtype=np.int64) - 1
        if pos[-1] >= length:
            pos = pos[: int(np.searchsorted(pos, length, side="left"))]
            if pos.size:
                chunks.append(pos)
            break
        chunks.append(pos)
        cursor = int(pos[-1]) + 1
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def _prepared_settings(args):
    files = []
    for path in sorted(args.model.iterdir()):
        if path.is_file() and path.suffix in {".json", ".py", ".model", ".tiktoken", ".safetensors"}:
            stat = path.stat()
            files.append({"path": path.name, "nbytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    if args.changed_density is not None:
        return {
            "mode": "synthetic_density",
            "model": str(args.model.resolve()),
            "base_files": files,
            "seed": args.seed,
            "changed_density": args.changed_density,
            "encode_versions": 1 if args.repeat_single_delta else args.versions,
            "sampler_sha256": sha256(
                (inspect.getsource(_sample_positions) + inspect.getsource(_fill_synthetic_batch)).encode()
            ),
        }
    return {
        "model": str(args.model.resolve()),
        "base_files": files,
        "seed": args.seed,
        "ratio": args.ratio,
        "versions": args.versions,
        "mutation_sha256": sha256(inspect.getsource(_mutate).encode()),
        "mutation_frame_bytes": FRAME_BYTES,
    }


def _prepare_owner(args, owner, index, rate):
    """CPU-only preparation; owners write disjoint canonical ranges."""
    cache = args.prepared_inputs
    outputs = [(cache / "data" / f"v{version}.bin").open("r+b") for version in range(1, args.versions)]
    try:
        for tensor in owner["tensors"]:
            spec = index[tensor["name"]]
            with (args.model / spec["shard"]).open("rb") as source:
                source.seek(spec["offset"])
                current = np.frombuffer(source.read(spec["nbytes"]), dtype=np.uint8)
            if current.size != spec["nbytes"]:
                raise ValueError(f"Incomplete base tensor: {tensor['name']}")
            for version in range(1, args.versions + 1):
                current = _mutate(current, tensor["name"], spec["dtype"], args.seed, version, rate)
                if version < args.versions:
                    output = outputs[version - 1]
                    output.seek(spec["prepared_offset"])
                    output.write(current)
                else:
                    with (cache / "target-checkpoint" / spec["shard"]).open("r+b") as target:
                        target.seek(spec["offset"])
                        target.write(current)
    finally:
        for output in outputs:
            output.close()


def _prepare_inputs(args):
    """Materialize each cumulative target once, then publish READY last."""
    import torch

    started, cache = time.monotonic(), args.prepared_inputs
    settings = _prepared_settings(args)
    inventory_path = cache / "inventory" / "inventory.json"
    plan = read_checkpoint_plan(args.model)
    digest = checkpoint_plan_digest(args.model, plan)
    inventory_path.parent.mkdir()
    _save(inventory_path, {"tensors": plan, "plan_digest": digest})
    base_index, index, canonical_bytes = _tensor_index(args.model), {}, 0
    for tensor in plan:
        spec = base_index[tensor["name"]]
        if tensor["shape"] != spec["shape"] or tensor["dtype"] != spec["dtype"]:
            raise ValueError(f"Inventory/checkpoint mismatch: {tensor['name']}")
        index[tensor["name"]] = spec | {"prepared_offset": canonical_bytes}
        canonical_bytes += spec["nbytes"]
    if args.changed_density is not None:
        if (cache / "READY.json").exists():
            raise ValueError(f"Prepared input cache already contains data; use a new directory: {cache}")
        paths = [inventory_path]
        for path in paths:
            with path.open("rb") as file:
                os.fsync(file.fileno())
        manifest = {
            "settings": settings,
            "rate": args.changed_density,
            "plan_digest": digest,
            "canonical_bytes": canonical_bytes,
            "files": [{"path": str(path.relative_to(cache)), "nbytes": path.stat().st_size} for path in paths],
            "preparation_wall_s": time.monotonic() - started,
        }
        pending = cache / "READY.json.pending"
        with pending.open("x") as file:
            json.dump(manifest, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(pending, cache / "READY.json")
        pending.unlink()
        return manifest
    data, target = cache / "data", cache / "target-checkpoint"
    if (cache / "READY.json").exists() or target.exists() or (data.exists() and any(data.iterdir())):
        raise ValueError(f"Prepared input cache already contains data; use a new directory: {cache}")
    data.mkdir(exist_ok=True)
    target.mkdir()
    for file in settings["base_files"]:
        shutil.copy2(args.model / file["path"], target / file["path"])
    index_path = data / "index.json"
    _save(index_path, index)
    raw_paths = [data / f"v{version}.bin" for version in range(1, args.versions)]
    for path in raw_paths:
        with path.open("xb") as output:
            output.truncate(canonical_bytes)
    rate = _calibrate(plan, args.seed, args.ratio)
    owner_count = torch.cuda.device_count() if args.sender_gpus is None else args.sender_gpus
    if owner_count < 1:
        raise ValueError("Input preparation requires at least one sender owner")
    owners = [owner for owner in _partition_plan(plan, owner_count) if owner["groups"]]
    if len(owners) == 1:
        _prepare_owner(args, owners[0], index, rate)
    else:
        with ProcessPoolExecutor(
            max_workers=len(owners), mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
        ) as pool:
            futures = [pool.submit(_prepare_owner, args, owner, index, rate) for owner in owners]
            for future in futures:
                future.result()
    paths = [inventory_path, index_path, *raw_paths, *sorted(target.iterdir())]
    for path in paths:
        with path.open("rb") as file:
            os.fsync(file.fileno())
    manifest = {
        "settings": settings,
        "rate": rate,
        "plan_digest": digest,
        "canonical_bytes": canonical_bytes,
        "files": [{"path": str(path.relative_to(cache)), "nbytes": path.stat().st_size} for path in paths],
        "preparation_wall_s": time.monotonic() - started,
    }
    pending = cache / "READY.json.pending"
    with pending.open("x") as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.link(pending, cache / "READY.json")
    pending.unlink()
    return manifest


def _load_prepared_inputs(args):
    cache = args.prepared_inputs
    if not (cache / "READY.json").is_file():
        raise ValueError(f"Prepared input cache is incomplete; use a new directory: {cache}")
    manifest = json.loads((cache / "READY.json").read_text())
    if manifest["settings"] != _prepared_settings(args):
        raise ValueError("Prepared input settings differ from the requested immutable base or mutations")
    for file in manifest["files"]:
        path = cache / file["path"]
        if not path.is_file() or path.stat().st_size != file["nbytes"]:
            raise ValueError(f"Prepared input file is missing or has changed size: {path}")
    inventory = json.loads((cache / "inventory" / "inventory.json").read_text())
    digest = checkpoint_plan_digest(args.model, inventory["tensors"])
    if (
        digest != inventory["plan_digest"]
        or digest != manifest["plan_digest"]
        or inventory["tensors"] != read_checkpoint_plan(args.model)
    ):
        raise ValueError("Prepared input inventory plan differs from READY")
    return manifest


def _host_memory_stats() -> dict[str, int]:
    """Read this process's host RSS/HWM/pin counters from Linux ``/proc/self/status`` and PyTorch."""
    import torch

    stats = {
        "vm_rss_bytes": 0,
        "vm_hwm_bytes": 0,
        "vm_lck_bytes": 0,
        "vm_pin_bytes": 0,
        "caching_host_alloc_current_bytes": 0,
        "caching_host_alloc_peak_bytes": 0,
        "caching_host_alloc_calls": 0,
    }
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        key_map = {
            "VmRSS:": "vm_rss_bytes",
            "VmHWM:": "vm_hwm_bytes",
            "VmLck:": "vm_lck_bytes",
            "VmPin:": "vm_pin_bytes",
        }
        for line in status_path.read_text().splitlines():
            for prefix, field in key_map.items():
                if line.startswith(prefix):
                    stats[field] = int(line.split()[1]) * 1024
                    break
    if torch.cuda.is_available():
        host_stats = torch.cuda.host_memory_stats()
        stats["caching_host_alloc_current_bytes"] = int(host_stats.get("allocated_bytes.current", 0))
        stats["caching_host_alloc_peak_bytes"] = int(host_stats.get("allocated_bytes.peak", 0))
        stats["caching_host_alloc_calls"] = int(host_stats.get("num_host_alloc", 0))
    return stats


def _pgid_host_memory_stats(pgids: list[int]) -> dict[str, int]:
    """Sum ``VmRSS`` and ``VmHWM`` across live processes belonging to ``pgids``."""
    target = set(pgids)
    rss = hwm = procs = 0
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat_path.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) not in target or fields[0] in {"Z", "X"}:
            continue
        try:
            status_text = (stat_path.parent / "status").read_text()
        except OSError:
            continue
        procs += 1
        for line in status_text.splitlines():
            if line.startswith("VmRSS:"):
                rss += int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                hwm += int(line.split()[1]) * 1024
    return {"vm_rss_bytes": rss, "vm_hwm_bytes": hwm, "process_count": procs}


def _read_prepared_tensor_into(args, spec, version, array):
    if version == 0:
        path, offset = args.model / spec["shard"], spec["offset"]
    elif version == args.versions:
        path, offset = args.prepared_inputs / "target-checkpoint" / spec["shard"], spec["offset"]
    else:
        path, offset = args.prepared_inputs / "data" / f"v{version}.bin", spec["prepared_offset"]
    with path.open("rb") as file:
        file.seek(offset)
        if file.readinto(array) != spec["nbytes"]:
            raise ValueError(f"Incomplete prepared tensor: {path} at {offset}")


def _read_prepared_tensor(args, spec, version, pinned):
    if pinned:
        import torch

        result = torch.empty(spec["nbytes"], dtype=torch.uint8, pin_memory=True)
        array = result.numpy()
    else:
        result = array = np.empty(spec["nbytes"], dtype=np.uint8)
    _read_prepared_tensor_into(args, spec, version, array)
    return result


def _fixture_snapshot(args, index, tensor, version, pinned=False):
    spec = index[tensor["name"]]
    return (
        _read_prepared_tensor(args, spec, version - 1, pinned),
        _read_prepared_tensor(args, spec, version, pinned),
    )


def _publication_accounting(publication):
    path = Path(publication["manifest_path"])
    manifest = read_publication_metadata(path)
    payload_bytes = sum(item["nbytes"] for item in manifest["files"])
    inner_bytes = sum(frame["encoded_bytes"] for tensor in manifest["tensors"] for frame in tensor["frames"])
    outer_bytes = sum(tensor.get("outer", {}).get("encoded_bytes", 0) for tensor in manifest["tensors"])
    raw_bytes = sum(tensor.get("raw", {}).get("encoded_bytes", 0) for tensor in manifest["tensors"])
    metadata_bytes = {
        name + "_bytes": (path.parent / filename).stat().st_size
        for name, filename in (("catalog", "catalog.json"), ("metadata", "metadata.safetensors"))
    }
    sizes = {
        **metadata_bytes,
        "raw_tensor_count": sum(tensor["encoding"] == "xor_raw_bytes" for tensor in manifest["tensors"]),
        "raw_mask_bytes": raw_bytes,
        "matrix_payload_bytes": outer_bytes,
        "inner_arena_bytes": sum(tensor.get("outer", {}).get("decoded_bytes", 0) for tensor in manifest["tensors"]),
        "outer_zstd_frames": sum(len(tensor.get("outer", {}).get("frames", [])) for tensor in manifest["tensors"]),
        "encoded_frame_bytes": inner_bytes,
        "payload_file_bytes": payload_bytes,
        "alignment_bytes": payload_bytes - raw_bytes - outer_bytes,
        "manifest_bytes": path.stat().st_size,
        "publication_bytes": payload_bytes + path.stat().st_size + sum(metadata_bytes.values()),
    }
    return sizes


def _group_key(name):
    if match := re.search(r"(?:^|\.)layers\.(\d+)\.", name):
        return 0, int(match[1])
    if "embed_tokens." in name:
        return 1, 0
    if "lm_head." in name:
        return 2, 0
    return 3, 0


def _partition_plan(plan, owner_count):
    groups = {}
    for tensor in plan:
        groups.setdefault(_group_key(tensor["name"]), []).append(tensor)
    ordered = sorted(groups)
    count, remainder = divmod(len(ordered), owner_count)
    owners, start = [], 0
    for owner in range(owner_count):
        stop = start + count + (owner < remainder)
        keys = ordered[start:stop]
        tensors = [tensor for key in keys for tensor in sorted(groups[key], key=lambda item: item["name"])]
        owners.append(
            {
                "owner": owner,
                "gpu": owner,
                "groups": [
                    f"layer:{key[1]}" if key[0] == 0 else ("embedding", "lm_head", "other")[key[0] - 1] for key in keys
                ],
                "tensors": tensors,
                "canonical_bytes": sum(math.prod(t["shape"]) * DTYPE_BYTES[t["dtype"]] for t in tensors),
            }
        )
        start = stop
    return owners


def _encode_version(args, owner, index, encoder, metadata, version):
    raw_plan, matrix_plan = [], []
    for tensor in owner["tensors"]:
        if tensor["encoding"] == "xor_raw_bytes":
            raw_plan.append(tensor)
        elif tensor["encoding"] == "xor_bytes":
            matrix_plan.append(tensor)
        else:
            raise ValueError(f"Unsupported GPU-delta encoding {tensor['encoding']!r} for {tensor['name']!r}")
    writer = PublicationWriter(
        args.output / metadata["codec"] / f"v{version}",
        **metadata,
        owner=owner["owner"],
        base_version=version - 1,
        target_version=version,
        publication_id=f"{metadata['stream_id']}:{version}",
    )
    from miles_gpu_delta.utils.transfer import PinnedByteBuffer

    started, changed, input_read_s = time.monotonic(), 0, 0.0
    batch_wall_s, publication_write_s = 0.0, 0.0
    batch_limit = 512 * 1024**2
    before_buf = PinnedByteBuffer(owner["gpu"], align_bytes=16 << 20, shrink_after=0)
    after_buf = PinnedByteBuffer(owner["gpu"], align_bytes=16 << 20, shrink_after=0)
    matrix_plan_by_name = {tensor["name"]: tensor for tensor in matrix_plan}
    batches, cur_batch, cur_bytes = [], [], 0
    for tensor in matrix_plan:
        spec = index[tensor["name"]]
        cur_batch.append((tensor["name"], spec))
        cur_bytes += spec["nbytes"]
        # A batching target, not an overall memory cap: a larger tensor stays whole;
        # compact inner payloads stream out in bounded chunks via StreamingPublisher.
        if cur_bytes >= batch_limit:
            batches.append(cur_batch)
            cur_batch, cur_bytes = [], 0
    if cur_batch:
        batches.append(cur_batch)
    publisher = encoder.open_streaming_publisher(writer, matrix_plan_by_name)
    try:
        for tensor in raw_plan:
            reading = time.monotonic()
            before, after = _fixture_snapshot(args, index, tensor, version)
            input_read_s += time.monotonic() - reading
            writing = time.monotonic()
            entry = writer.add_raw_xor_tensor(tensor["name"], np.bitwise_xor(before, after), tensor)
            publication_write_s += time.monotonic() - writing
            changed += entry["changed_bytes"]
        for batch_specs in batches:
            reading = time.monotonic()
            offsets, total = [], 0
            batch_names = []
            for name, spec in batch_specs:
                nbytes = spec["nbytes"]
                offset = (total + 15) // 16 * 16 if nbytes else total
                offsets.append((spec, offset, nbytes))
                batch_names.append(name)
                total = offset + nbytes
            before_slab = before_buf.view(total)
            after_slab = after_buf.view(total)
            before_np = before_slab.numpy()
            after_np = after_slab.numpy()
            batch_pairs = []
            for spec, offset, nbytes in offsets:
                if nbytes:
                    _read_prepared_tensor_into(args, spec, version - 1, before_np[offset : offset + nbytes])
                    _read_prepared_tensor_into(args, spec, version, after_np[offset : offset + nbytes])
                batch_pairs.append((before_slab[offset : offset + nbytes], after_slab[offset : offset + nbytes]))
            input_read_s += time.monotonic() - reading
            publisher.submit(batch_names, encoder.encode_device(batch_pairs))
            batch_pairs = None
        summary = publisher.finish()
        batch_wall_s += summary.encode_wall_s + summary.submit_wait_s
        changed += summary.changed_bytes
        publication_write_s += summary.publish_tail_s
        writing = time.monotonic()
        shard = writer.finish_shard()
        publication_write_s += time.monotonic() - writing
    finally:
        publisher.abort()
        before_buf.clear()
        after_buf.clear()
        writer.close()
    finalization = encoder.finalization_metrics
    metrics = {key: owner[key] for key in ("owner", "gpu", "groups", "canonical_bytes")}
    metrics.update(
        pid=os.getpid(),
        batch_wall_s=batch_wall_s,
        finalization=finalization,
        publication_write_s=publication_write_s,
        compression_and_publication_s=batch_wall_s + finalization["finalize_wall_s"] + publication_write_s,
        matrix_hash_write_s=writer.payload_metrics["matrix_hash_write_s"],
        payload_checksum_format=writer.metadata["payload_checksum_format"],
        input_read_s=input_read_s,
        owner_elapsed_s=time.monotonic() - started,
        host_memory=_host_memory_stats(),
    )
    return {"version": version, "changed_bytes": changed, "shard": shard, "metrics": metrics}


def _fill_synthetic_batch(rng, after_np, spans, density):
    """Synthesize deterministic sparse XOR masks into ``after_np`` and return touched offsets.

    Packed FP4/int8 weights (U8/I8) draw uniform nonzero bytes (1..255) at exact Bernoulli(density).
    FP8 block scales (F8_*) flip only the sign bit (0x80) so finite checkpoint scales can never
    XOR into NaN/Inf during real-checkpoint generation checks. Multi-byte float matrices
    (BF16/F16/F32) perturb only the least-significant mantissa byte (1..15) at element rate
    ``itemsize * density``, preserving both the requested changed-byte fraction and finite values.
    """
    touched = []
    byte_run_start = byte_run_end = None

    def flush_byte_run():
        nonlocal byte_run_start, byte_run_end
        if byte_run_start is not None:
            pos = _sample_positions(rng, byte_run_end - byte_run_start, density)
            if pos.size:
                pos = pos + byte_run_start
                after_np[pos] = rng.integers(1, 256, size=pos.size, dtype=np.uint8)
                touched.append(pos)
            byte_run_start = byte_run_end = None

    for offset, nbytes, dtype in spans:
        itemsize = DTYPE_BYTES[dtype]
        if itemsize == 1 and not dtype.startswith("F8_"):
            if byte_run_start is None:
                byte_run_start = offset
            byte_run_end = offset + nbytes
        elif itemsize == 1:
            flush_byte_run()
            pos = _sample_positions(rng, nbytes, density)
            if pos.size:
                pos = pos + offset
                after_np[pos] = np.uint8(0x80)
                touched.append(pos)
        else:
            flush_byte_run()
            elem_count = nbytes // itemsize
            elem_rate = min(1.0, density * itemsize)
            elems = _sample_positions(rng, elem_count, elem_rate)
            if elems.size:
                pos = offset + elems * itemsize
                after_np[pos] = rng.integers(1, 16, size=pos.size, dtype=np.uint8)
                touched.append(pos)
    flush_byte_run()
    if not touched:
        return np.empty(0, dtype=np.int64)
    return touched[0] if len(touched) == 1 else np.concatenate(touched)


def _encode_version_synthetic(args, owner, encoder, metadata, version):
    """Encode one owner's full canonical shard from deterministic sparse deltas without disk copies."""
    density = args.changed_density
    # Seed is independent of codec/arm so every codec encodes the exact same byte-for-byte delta.
    seed_bytes = hashlib.sha256(f"{args.seed}:{version}:{owner['owner']}:{density!r}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    raw_plan, matrix_plan = [], []
    max_matrix_bytes = 0
    for tensor in owner["tensors"]:
        nbytes = math.prod(tensor["shape"]) * DTYPE_BYTES[tensor["dtype"]]
        if tensor["encoding"] == "xor_raw_bytes":
            raw_plan.append((tensor, nbytes))
        elif tensor["encoding"] == "xor_bytes":
            matrix_plan.append((tensor, nbytes))
            if nbytes > max_matrix_bytes:
                max_matrix_bytes = nbytes
        else:
            raise ValueError(f"Unsupported GPU-delta encoding {tensor['encoding']!r} for {tensor['name']!r}")
    writer = PublicationWriter(
        args.output / metadata["codec"] / f"v{version}",
        **metadata,
        owner=owner["owner"],
        base_version=version - 1,
        target_version=version,
        publication_id=f"{metadata['stream_id']}:{version}",
    )
    started, changed, input_read_s = time.monotonic(), 0, 0.0
    batch_wall_s, publication_write_s = 0.0, 0.0
    from miles_gpu_delta.utils.memory import PinnedHostSlab

    batch_limit = 512 * 1024**2
    slab_cap = max(batch_limit, max_matrix_bytes)
    before_owner = PinnedHostSlab(slab_cap, device_index=owner["gpu"], pin=True) if matrix_plan else None
    after_owner = PinnedHostSlab(slab_cap, device_index=owner["gpu"], pin=True) if matrix_plan else None
    before_slab = before_owner.tensor if before_owner is not None else None
    after_slab = after_owner.tensor if after_owner is not None else None
    after_np = after_slab.numpy() if after_slab is not None else None
    prev_touched = np.empty(0, dtype=np.int64)
    zero_4 = np.zeros(4, dtype=np.uint8)
    lsb_4 = np.array([1, 0, 0, 0], dtype=np.uint8)
    matrix_plan_by_name = {tensor["name"]: tensor for tensor, _ in matrix_plan}
    publisher = encoder.open_streaming_publisher(writer, matrix_plan_by_name)
    try:
        # Raw tensors: mutate 1D norms/vectors (>= 1 LSB byte) so every derived/computed refresh
        # path fires, and mutate scalar weight_scale_2 entries at Bernoulli(density).
        if raw_plan:
            scalar_draws = rng.random(len(raw_plan))
            for idx, (tensor, nbytes) in enumerate(raw_plan):
                reading = time.monotonic()
                if nbytes == 4:
                    mask = lsb_4 if scalar_draws[idx] < density else zero_4
                elif nbytes == 0:
                    mask = np.empty(0, dtype=np.uint8)
                else:
                    mask = np.zeros(nbytes, dtype=np.uint8)
                    itemsize = DTYPE_BYTES[tensor["dtype"]]
                    count = nbytes // itemsize
                    if count:
                        n = min(count, max(1, round(density * nbytes)))
                        positions = rng.choice(count, size=n, replace=False) * itemsize
                        mask[positions] = np.uint8(1)
                input_read_s += time.monotonic() - reading
                writing = time.monotonic()
                entry = writer.add_raw_xor_tensor(tensor["name"], mask, tensor)
                publication_write_s += time.monotonic() - writing
                changed += entry["changed_bytes"]

        # Matrix tensors: synthesize batches directly into reusable pinned slabs, then run the
        # exact production GpuBatchEncoder + StreamingPublisher pipeline.
        batch_names, batch_spans, batch_pairs, batch_bytes = [], [], [], 0

        def flush_batch():
            nonlocal batch_names, batch_spans, batch_pairs, batch_bytes, prev_touched, input_read_s
            if not batch_spans:
                return
            reading = time.monotonic()
            if prev_touched.size:
                after_np[prev_touched] = 0
            prev_touched = _fill_synthetic_batch(rng, after_np, batch_spans, density)
            input_read_s += time.monotonic() - reading
            publisher.submit(batch_names, encoder.encode_device(batch_pairs))
            batch_names, batch_spans, batch_pairs, batch_bytes = [], [], [], 0

        for tensor, nbytes in matrix_plan:
            if batch_spans and batch_bytes + nbytes > batch_limit:
                flush_batch()
            offset = batch_bytes
            batch_names.append(tensor["name"])
            batch_spans.append((offset, nbytes, tensor["dtype"]))
            batch_pairs.append((before_slab[offset : offset + nbytes], after_slab[offset : offset + nbytes]))
            batch_bytes += nbytes
            if batch_bytes >= batch_limit:
                flush_batch()
        flush_batch()

        summary = publisher.finish()
        batch_wall_s += summary.encode_wall_s + summary.submit_wait_s
        changed += summary.changed_bytes
        publication_write_s += summary.publish_tail_s
        writing = time.monotonic()
        shard = writer.finish_shard()
        publication_write_s += time.monotonic() - writing
    finally:
        publisher.abort()
        before_slab = after_slab = after_np = None
        if before_owner is not None:
            before_owner.close()
        if after_owner is not None:
            after_owner.close()
        writer.close()
    finalization = encoder.finalization_metrics
    metrics = {key: owner[key] for key in ("owner", "gpu", "groups", "canonical_bytes")}
    metrics.update(
        pid=os.getpid(),
        batch_wall_s=batch_wall_s,
        finalization=finalization,
        publication_write_s=publication_write_s,
        compression_and_publication_s=batch_wall_s + finalization["finalize_wall_s"] + publication_write_s,
        matrix_hash_write_s=writer.payload_metrics["matrix_hash_write_s"],
        payload_checksum_format=writer.metadata["payload_checksum_format"],
        input_read_s=input_read_s,
        owner_elapsed_s=time.monotonic() - started,
        host_memory=_host_memory_stats(),
    )
    return {"version": version, "changed_bytes": changed, "shard": shard, "metrics": metrics}


def _encode_owner(args, owner, index, metadata):
    # Spawned workers own CUDA contexts; the parent seals their publications.
    import torch
    from miles_gpu_delta.utils.encoder import GpuBatchEncoder

    results = []
    encode_versions = 1 if args.repeat_single_delta else args.versions
    try:
        torch.cuda.set_device(owner["gpu"])
        encoder = GpuBatchEncoder(
            torch.device("cuda", owner["gpu"]), codec=metadata["codec"], frame_bytes=args.frame_bytes
        )
        for version in range(1, encode_versions + 1):
            if args.changed_density is not None:
                result = _encode_version_synthetic(args, owner, encoder, metadata, version)
            else:
                result = _encode_version(args, owner, index, encoder, metadata, version)
            (args.output / f"owner-{owner['owner']:05d}-v{version}.json").write_bytes(
                orjson.dumps(result, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_APPEND_NEWLINE)
            )
            results.append(result)
        return results
    except BaseException as error:
        _save(args.output / f"owner-{owner['owner']:05d}-failed.json", {"error": repr(error)})
        raise


def _fixture(args):
    import torch

    codec = configured_codec()
    inventory = json.loads(args.inventory.read_text())
    plan, digest = inventory["tensors"], inventory["plan_digest"]
    index = None if args.changed_density is not None else _read(args.prepared_inputs / "data" / "index.json")
    visible = torch.cuda.device_count()
    owner_count = visible if args.sender_gpus is None else args.sender_gpus
    if not 0 < owner_count <= visible:
        raise ValueError("sender GPUs must be positive and available in CUDA_VISIBLE_DEVICES")
    owners = [owner for owner in _partition_plan(plan, owner_count) if owner["groups"]]
    assignments = [owner | {"tensors": [t["name"] for t in owner["tensors"]]} for owner in owners]
    _save(args.output / "owner-plan.json", assignments)
    metadata = {
        "stream_id": sha256(
            canonical_json({"seed": args.seed, "plan": digest, "rate": args.mutation_rate, "arm": args.arm_name})
        ),
        "plan_digest": digest,
        "codec": codec,
        "frame_bytes": args.frame_bytes,
    }
    if len(owners) == 1:
        results = [_encode_owner(args, owners[0], index, metadata)]
    else:
        with ProcessPoolExecutor(
            max_workers=len(owners), mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
        ) as pool:
            futures = [pool.submit(_encode_owner, args, owner, index, metadata) for owner in owners]
            results = [future.result() for future in futures]
    _seal_fixture(args, plan, metadata, assignments, results)


def _seal_fixture(args, plan, metadata, assignments, results):
    codec = metadata["codec"]
    denominator = sum(math.prod(t["shape"]) * DTYPE_BYTES[t["dtype"]] for t in plan)
    encode_versions = 1 if args.repeat_single_delta else args.versions
    report = {
        "plan_digest": metadata["plan_digest"],
        "rate": args.mutation_rate,
        "requested_zstd_ratio": None if args.changed_density is not None else args.ratio,
        "changed_density": args.changed_density,
        "repeat_single_delta": args.repeat_single_delta,
        "seed": args.seed,
        "stream_id": metadata["stream_id"],
        "target_checkpoint": None if args.changed_density is not None else str(args.target.resolve()),
        "input_cache_id": args.input_cache_id,
        "rounds": [],
        "codec": codec,
        "arm": args.arm_name,
        "sender_gpus": len(results),
        "sender_owners": assignments,
        "owner_plan": "owner-plan.json",
    }
    for version in range(1, encode_versions + 1):
        records = [owner[version - 1] for owner in results]
        started = time.monotonic()
        publication = seal_publication(args.output / codec / f"v{version}", [record["shard"] for record in records])
        seal_s = time.monotonic() - started
        sizes = _publication_accounting(publication)
        changed = sum(record["changed_bytes"] for record in records)
        row = {
            "version": version,
            "publications": {codec: publication},
            "canonical_bytes": denominator,
            "changed_bytes": changed,
            "changed_byte_fraction": changed / denominator,
            "accounting": {codec: sizes},
            "ratios": {codec: sizes["publication_bytes"] / denominator},
            "encoded_frame_ratios": {codec: sizes["encoded_frame_bytes"] / denominator},
            "owner_elapsed_s": max(record["metrics"]["owner_elapsed_s"] for record in records),
            "seal_s": seal_s,
            "compression": {"owners": [record["metrics"] for record in records]},
        }
        report["rounds"].append(row)
        _save(args.output / "fixture.json", report)
        print(json.dumps({key: value for key, value in row.items() if key != "publications"}), flush=True)


def _record_producer(args):
    """The producer spec that a --reuse-fixtures replay names with its reviewed SHA256."""
    argv = [str(Path(__file__).resolve())]
    for name in (
        "config",
        "model",
        "output",
        "prepared_inputs",
        "versions",
        "seed",
        "ratio",
        "frame_bytes",
        "sender_gpus",
    ):
        argv.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
    if args.changed_density is not None:
        argv.extend(["--changed-density", str(args.changed_density)])
    if args.repeat_single_delta:
        argv.append("--repeat-single-delta")
    argv.extend(["--codecs", *args.codecs, "--hashing", *args.hashing])
    spec = {"argv": argv, "cache_files": {f"{args.prepared_inputs.name}/READY.json": args.input_cache_id}}
    with (args.output / "producer-spec.json").open("x") as output:
        json.dump(spec, output, indent=2, allow_nan=False)
        output.write("\n")


def _saved_fixtures(args):
    """Check a completed fresh-encoding run's saved fixtures against its reviewed producer spec and this run.

    The reviewed SHA256 pins only the spec: the producer's argv, whose --output must be the saved run, and the
    SHA256 of these prepared inputs' READY.json. Each arm's fixture.json is checked, not pinned: it must cover
    versions 1 through --versions (or version 1 under --repeat-single-delta) at this frame size with payload
    hashing on. Receivers authenticate each manifest and, with hashing on, every payload file before applying it.
    """
    data = args.reuse_producer_spec.read_bytes()
    spec = json.loads(data)
    argv = spec["argv"]
    if (
        sha256(data) != args.reuse_producer_spec_sha256
        or argv[argv.index("--output") + 1] != str(args.reuse_fixtures)
        or spec["cache_files"].get(f"{args.prepared_inputs.name}/READY.json") != args.input_cache_id
    ):
        raise ValueError("Producer spec differs from its reviewed SHA256, the saved run or the prepared inputs")
    producer = {"spec": {"path": str(args.reuse_producer_spec), "sha256": args.reuse_producer_spec_sha256}}
    expected_versions = 1 if args.repeat_single_delta else args.versions
    expected_target = None if args.changed_density is not None else str(args.prepared_inputs / "target-checkpoint")
    references = {}
    for arm in args.arms:
        directory = args.reuse_fixtures / "arms" / arm["name"] / "fixture"
        fixture = _read(directory / "fixture.json")
        rounds = [
            (p.get("target_version"), p.get("frame_bytes"), p.get("payload_checksum_format"))
            for p in (row["publications"].get(arm["codec"], {}) for row in fixture["rounds"])
        ]
        if (
            fixture["input_cache_id"] != args.input_cache_id
            or fixture["target_checkpoint"] != expected_target
            or rounds != [(version, args.frame_bytes, "sha256") for version in range(1, expected_versions + 1)]
        ):
            raise ValueError(f"Saved fixture differs from this run's inputs, versions, frames or hashing: {directory}")
        references[arm["name"]] = {"mode": "saved_delta_apply", "path": str(directory), "producer": producer}
    return references


def _resolve_fixture(arm_output):
    """An arm's fixture directory and, for a replay, its saved-delta reference."""
    reference = arm_output / "fixture-reuse.json"
    if not reference.exists():
        return arm_output / "fixture", None
    value = _read(reference)
    return Path(value["path"]), value


class _BenchmarkClient:
    """Engine-scoped HTTP client implementing the Miles GPU-delta request interface."""

    def __init__(self, server_url):
        self.http = httpx.AsyncClient(base_url=server_url, trust_env=False, timeout=1200)

    async def _make_request(self, endpoint, payload=None):
        if payload is None:
            response = await self.http.get(endpoint)
        elif endpoint == "update_weights_from_gpu_delta":
            # Preparation has a server-side deadline. A client read timeout would leave the update uncertain.
            response = await self.http.post(endpoint, json=payload, timeout=httpx.Timeout(1200.0, read=None))
        else:
            response = await self.http.post(endpoint, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            if response.text:
                error.add_note(response.text)
            raise
        return response.json() if response.content else None


async def _ready(client, process, timeout):
    async def poll():
        while True:
            if process.poll() is not None:
                raise RuntimeError("Engine exited during startup; inspect retained server log")
            try:
                response = await client.http.get("/health", timeout=2)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)

    await asyncio.wait_for(poll(), timeout=timeout)


async def _freeze_gc(client):
    response = await client.http.post("/freeze_gc", timeout=60)
    response.raise_for_status()


def _group_alive(pgid):
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            continue
        if int(fields[2]) == pgid and fields[0] not in {"Z", "X"}:
            return True
    return False


def _stop_engine(process):
    # Drain the owned group even if its launcher exited before its workers.
    # Large HiCache + 8-GPU CUDA context teardowns can stay in kernel mmput() for >60s.
    for sig, timeout in ((signal.SIGTERM, 30), (signal.SIGKILL, 120)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait()
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            process.poll()  # Reap the launcher; do not mistake its zombie for live work.
            if not _group_alive(process.pid):
                process.wait()
                return
            time.sleep(0.1)
    raise RuntimeError(f"Benchmark engine process group {process.pid} did not exit")


@asynccontextmanager
async def _engines(args, model):
    processes, logs, clients = [], [], []
    commands = []
    cfg = BENCHMARK_CONFIGS[args.config]
    try:
        specs = _engine_specs(args.ports)
        for engine, spec in enumerate(specs):
            port = spec["port"]
            with socket.socket() as sock:
                # Match the server's reuse policy when a previous arm leaves TIME_WAIT sockets.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
            server_args = cfg.server_args | {
                **{key: spec["parallel_size"] for key in cfg.scale_parallel_keys},
                "model_path": str(model),
                "host": "127.0.0.1",
                "port": port,
                "random_seed": 1238,
            }
            if args.draft_model is not None:
                server_args |= cfg.draft_args | {"speculative_draft_model_path": str(args.draft_model)}
            config_path = args.output / f"engine-{engine}.json"
            _save(config_path, server_args)
            code = "import json,sys; from sglang.srt.server_args import ServerArgs; from sglang.srt.entrypoints.http_server import launch_server; launch_server(ServerArgs(**json.load(open(sys.argv[1]))))"
            command = [sys.executable, "-c", code, str(config_path)]
            env = os.environ | cfg.server_env | {"CUDA_VISIBLE_DEVICES": spec["gpu_ids"]}
            log = (args.output / f"engine-{engine}.log").open("x")
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            processes.append(process)
            logs.append(log)
            clients.append(_BenchmarkClient(f"http://127.0.0.1:{port}"))
            commands.append(spec | {"command": command, "pid": process.pid})
        _save(
            args.output / "launch.json",
            {
                "config": cfg.name,
                "engines": commands,
                "receiver_validate_payload_hash": not configured_skip_payload_hash(),
                "feature_env": {
                    key: os.environ.get(key)
                    for key in (
                        "GPU_DELTA_SORT_BEFORE_HW_DECOMPRESS",
                        "GPU_DELTA_LAYERS_PER_BATCH",
                        "GPU_DELTA_CPU_WORKERS",
                        "GPU_DELTA_HOST_CACHE_DIR",
                        "GPU_DELTA_FRAME_BYTES",
                        "SGLANG_ENABLE_NVTX_OPERATIONS",
                    )
                },
            },
        )
        started = time.monotonic()
        await asyncio.gather(*[_ready(c, p, args.startup_timeout) for c, p in zip(clients, processes, strict=True)])
        _save(
            args.output / "startup.json",
            {
                "engine_startup_s": time.monotonic() - started,
                "servers": await asyncio.gather(*[c._make_request("get_server_info") for c in clients]),
            },
        )
        await asyncio.gather(*[_freeze_gc(client) for client in clients])
        yield clients, [process.pid for process in processes]
    finally:
        # Close every transport even after partial startup or a failed request.
        # Only the benchmark's own fresh process groups; the devbox is retained.
        try:
            results = await asyncio.gather(
                *[client.http.aclose() for client in clients],
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            try:
                await asyncio.gather(*[asyncio.to_thread(_stop_engine, process) for process in processes])
            finally:
                for log in logs:
                    log.close()


async def _generation(clients, config: BenchmarkConfig):
    records = []
    engine_ids = [f"engine-{i:05d}" for i in range(len(clients))]
    dp_count = 8 // len(clients) if config.dp_attention else 1
    for dp_rank in range(dp_count):
        payload = {
            "text": "Explain why water freezes at low temperatures in one sentence.",
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {"temperature": 0, "max_new_tokens": 32},
        }
        if config.dp_attention:
            payload["routed_dp_rank"] = dp_rank
        values = await asyncio.gather(*[client._make_request("generate", payload) for client in clients])
        records.append({"dp_rank": dp_rank, "engine_ids": engine_ids, "engines": values})
    return records


def _capture_range(enabled):
    """The coordinator's nsys capture range around one update of every engine."""
    if not enabled:
        return nullcontext()
    from torch.cuda import nvtx  # Only a profiled update imports the NVTX API.

    return nvtx.range("gpu_delta_benchmark_capture")


async def _run(args, *, oracle):
    cfg = BENCHMARK_CONFIGS[args.config]
    codec = configured_codec()
    fixture = json.loads((args.fixture / "fixture.json").read_text()) if args.fixture else None
    model = Path(fixture["target_checkpoint"]) if oracle else args.model
    async with _engines(args, model) as (clients, engine_pgids):
        if oracle:
            _save(args.output / "target-generation.json", await _generation(clients, cfg))
            return
        descriptions = await asyncio.gather(
            *[get_gpu_delta_info(c, engine_id=f"engine-{i:05d}") for i, c in enumerate(clients)]
        )
        identities = engine_identities(descriptions)
        digest = fixture["plan_digest"]
        _validate_identities(identities, len(clients), cfg)
        _save(args.output / "inventory.json", {"descriptions": descriptions, "plan_digest": digest})
        _save(args.output / "base-generation.json", await _generation(clients, cfg))
        if args.repeat_single_delta:
            round_v1 = fixture["rounds"][0]
            steps = [(step, round_v1, step % 2 == 0) for step in range(1, args.versions + 1)]
        else:
            steps = [(row["version"], row, False) for row in fixture["rounds"]]
        for step, version_row, reverse in steps:
            profiled = args.nsys and step == args.profile_version
            started = time.monotonic()
            try:
                with _capture_range(profiled):
                    if profiled:
                        await asyncio.sleep(0.2)  # Let nsys start collecting the engine processes.
                        started = time.monotonic()
                    receipt = await activate_publication(
                        clients, identities, version_row["publications"][codec], reverse=reverse
                    )
                result = {
                    "version": step,
                    "publication_version": version_row["version"],
                    "reverse": reverse,
                    "coordinator_s": time.monotonic() - started,
                    "codec": codec,
                    "measurement_phase": "first-use-allocation" if step == 1 else "warm-update",
                    "receipt": receipt,
                    "receiver_host_memory": _pgid_host_memory_stats(engine_pgids),
                    "profiled": profiled,
                }
                _save(args.output / f"update-{step}.json", result)
            except Exception as error:
                _save(
                    args.output / f"update-{step}-failed.json",
                    {"error": repr(error), "elapsed_s": time.monotonic() - started},
                )
                raise
            # Untimed functional check; exact storage checks belong to primitive
            # tests. Generation equality alone does not prove every weight byte.
            _save(args.output / f"generation-{step}.json", await _generation(clients, cfg))
        cleared = await asyncio.gather(*[clear_gpu_delta_state(client) for client in clients])
        _save(args.output / "clear-state.json", cleared)
        if any(not reply["success"] for reply in cleared):
            raise RuntimeError("Receiver state release failed")


def _read(path):
    return json.loads(path.read_text())


def _seconds(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid timing: {value}")
    return value


def _generations(records, routes, version=None, dp_attention=True):
    selected = {}
    for record in records:
        rank = record["dp_rank"]
        for engine, response in zip(record["engine_ids"], record["engines"], strict=True):
            route = (engine, rank)
            meta, tokens = response["meta_info"], response["output_ids"]
            actual_dp = meta.get("dp_rank")
            if route in selected or (actual_dp != rank if dp_attention else actual_dp not in (None, rank)):
                raise ValueError("Duplicate or incorrectly routed generation")
            output = meta["output_token_logprobs"]
            if not tokens or len(tokens) != meta["completion_tokens"] or len(output) != len(tokens):
                raise ValueError("Incomplete generation output/logprobs")
            if any(row[1] != token or not math.isfinite(row[0]) for row, token in zip(output, tokens, strict=True)):
                raise ValueError("Unaligned or nonfinite output logprobs")
            inputs = meta["input_token_logprobs"]
            if len(inputs) != meta["prompt_tokens"]:
                raise ValueError("Incomplete prompt logprobs; request logprob_start_len=0")
            if any(not (i == 0 and row[0] is None) and not math.isfinite(row[0]) for i, row in enumerate(inputs)):
                raise ValueError("Nonfinite input logprobs")
            actual_version = str(meta["weight_version"])
            if version is not None and actual_version != str(version):
                raise ValueError("Generation used the wrong weight version")
            end = 0
            for span in meta["weight_versions"]:
                if (
                    span["start"] != end
                    or not end < span["end"] <= len(tokens)
                    or str(span["version"]) != actual_version
                ):
                    raise ValueError("Mixed or incomplete generation version spans")
                end = span["end"]
            if end != len(tokens) or meta["prompt_tokens"] <= 0:
                raise ValueError("Incomplete generation version/prompt coverage")
            selected[route] = {
                "text": response["text"],
                "output_ids": tokens,
                "prompt_tokens": meta["prompt_tokens"],
                "input_token_logprobs": inputs,
                "output_token_logprobs": output,
            }
    if set(selected) != routes:
        raise ValueError("Missing or unexpected generation routes")
    return selected


def _compare(left, right):
    rows = []
    for engine, rank in sorted(left):
        a, b = left[engine, rank], right[engine, rank]
        equal = {key: a[key] == b[key] for key in a}
        rows.append({"engine_id": engine, "dp_rank": rank, "equal": equal, "exact": all(equal.values())})
    return {"status": "PASS" if all(row["exact"] for row in rows) else "FAILED", "routes": rows}


def _apply_metrics(timings):
    """Kernel cache and paused setup measurements."""
    fields = {
        "kernel_prepare_s": "host_apply_kernel_prepare_s",
        "kernel_cache_misses": "apply_kernel_cache_misses",
        "kernel_cache_reused": "apply_kernel_cache_reused",
        "setup_s": "paused_setup_host_s",
        "apply_host_s": "paused_apply_host_wall_s",
        "descriptor_h2d_bytes": "apply_descriptor_h2d_bytes",
        "apply_metadata_h2d_bytes": "apply_metadata_h2d_bytes",
    }
    result = {name: _seconds(timings[field]) for name, field in fields.items()}
    # Four fixed kernel families can each miss once; reuse is a boolean counter.
    for name, allowed in (("kernel_cache_misses", (0, 1, 2, 3, 4)), ("kernel_cache_reused", (0, 1))):
        if result[name] not in allowed:
            raise ValueError(f"Invalid per-update kernel counter: {name}")
    return result


def _rank_rows(update, publication, identities):
    receipt = update["receipt"]
    reverse = bool(update.get("reverse", False))
    stages = []
    for key, state in (("receipts", "APPLIED"), ("resumed_receipts", "RESUMED")):
        by_rank = {row["identity"]["rank_id"]: row for row in receipt[key]}
        if len(by_rank) != len(receipt[key]) or set(by_rank) != set(identities):
            raise ValueError("Missing or duplicate rank receipts")
        for rank, row in by_rank.items():
            if row["identity"] != identities[rank] or row["state"] != state or not row["result"]["applied"]:
                raise ValueError("Rank identity or apply/resume state differs")
            if row["session_id"] != receipt["session_id"]:
                raise ValueError("Rank session differs")
            if bool(row.get("reverse", False)) != reverse:
                raise ValueError("Rank reverse flag differs from update request")
            for field in (
                "manifest_sha256",
                "stream_id",
                "base_stream_id",
                "base_version",
                "target_version",
                "plan_digest",
            ):
                if row[field] != publication[field]:
                    raise ValueError(f"Rank publication differs: {field}")
            if row["result"]["target_version"] != publication["target_version"]:
                raise ValueError("Applied target differs")
        stages.append(by_rank)
    rows = []
    for rank, resumed in stages[1].items():
        timing = resumed["scheduler_timing"]
        start, fence, end = (timing[key] for key in ("pause_started_ns", "reader_fence_completed_ns", "resumed_ns"))
        if resumed["generation_paused"] or end is None or not start <= fence <= end:
            raise ValueError("Scheduler pause did not complete")
        pause = _seconds(timing["blocked_s"])
        if not math.isclose(pause, (end - start) / 1e9, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Scheduler pause endpoints differ from reported duration")
        if start != stages[0][rank]["scheduler_timing"]["pause_started_ns"]:
            raise ValueError("Apply and resume pause endpoints differ")
        metrics = resumed["result"]["timings"]
        rows.append(
            {
                "identity": identities[rank],
                "outer_cpu_s": _seconds(metrics["host_rank_outer_zstd_decode_s"]),
                "plain_copy_s": _seconds(metrics["host_rank_encoded_copy_s"]),
                "prepare_s": _seconds(metrics["host_prepare_s"]),
                "pause_s": pause,
                "encoded_cache_build_s": _seconds(metrics.get("host_encoded_cache_build_s", 0.0)),
                "prepared_cache_layout_s": _seconds(metrics.get("host_prepared_cache_layout_s", 0.0)),
                "prepared_cache_build_s": _seconds(metrics.get("host_prepared_cache_build_s", 0.0)),
                "plan_validate_s": _seconds(metrics.get("host_plan_validate_s", 0.0)),
                "tensor_prepare_s": _seconds(metrics.get("host_tensor_prepare_s", 0.0)),
                "raw_pack_s": _seconds(metrics.get("host_raw_pack_s", 0.0)),
                "metadata_prepare_s": _seconds(metrics.get("host_metadata_prepare_s", 0.0)),
                "apply_identity_s": _seconds(metrics.get("host_apply_identity_s", 0.0)),
                "matrix_enqueue_s": _seconds(metrics.get("host_matrix_enqueue_s", 0.0)),
                "refresh_images_s": _seconds(metrics.get("host_refresh_images_s", 0.0)),
                "apply_completion_wait_s": _seconds(metrics.get("host_apply_completion_wait_s", 0.0)),
                "decoded_buffers": _seconds(metrics.get("decoded_buffers", 0)),
                "decoded_scratch_bytes": _seconds(metrics.get("decoded_scratch_bytes", 0)),
                "compressed_input_h2d_bytes": _seconds(metrics.get("compressed_input_h2d_bytes", 0)),
                "decoder_metadata_h2d_bytes": _seconds(metrics.get("decoder_metadata_h2d_bytes", 0)),
                "skip_payload_hash": metrics["host_encoded_cache_skip_payload_hash"],
                "receipt": resumed,
                **_apply_metrics(metrics),
            }
        )
    return sorted(
        rows, key=lambda row: (row["identity"]["engine_id"], row["identity"]["dp_rank"], row["identity"]["tp_rank"])
    )


def _owner_compression(metrics):
    final = metrics["finalization"]
    host_mem = metrics.get("host_memory") or {}
    return {
        "compression_and_publication_s": _seconds(metrics["compression_and_publication_s"]),
        "publication_write_s": _seconds(metrics["publication_write_s"]),
        "batch_wall_s": _seconds(metrics["batch_wall_s"]),
        "finalization_wall_s": _seconds(final["finalize_wall_s"]),
        "outer_wall_s": _seconds(final["outer_zstd_wall_s"]),
        "pack_d2h_wall_s": _seconds(final["pack_d2h_wall_s"]),
        "input_read_s": _seconds(metrics["input_read_s"]),
        "owner_elapsed_s": _seconds(metrics["owner_elapsed_s"]),
        "host_vm_rss_bytes": int(host_mem.get("vm_rss_bytes", 0)),
        "host_vm_hwm_bytes": int(host_mem.get("vm_hwm_bytes", 0)),
        "host_caching_alloc_current_bytes": int(host_mem.get("caching_host_alloc_current_bytes", 0)),
        "host_caching_alloc_peak_bytes": int(host_mem.get("caching_host_alloc_peak_bytes", 0)),
        "host_caching_alloc_calls": int(host_mem.get("caching_host_alloc_calls", 0)),
        "raw_metrics": metrics,
    }


def _compression(row):
    owners = [_owner_compression(value) for value in row["compression"]["owners"]]
    mem_keys = (
        "host_vm_rss_bytes",
        "host_vm_hwm_bytes",
        "host_caching_alloc_current_bytes",
        "host_caching_alloc_peak_bytes",
        "host_caching_alloc_calls",
    )
    return {
        "owner_max": {key: _maximum(owners, key) for key in owners[0] if key != "raw_metrics"},
        "owner_sum": {key: sum(owner[key] for owner in owners) for key in mem_keys},
        "seal_s": _seconds(row["seal_s"]),
        "owners": owners,
    }


def _maximum(rows, key):
    return max(row[key] for row in rows)


def _format(value, scale=1):
    return f"{value * scale:.3f}"


def _report_table(headers, rows):
    return [
        "|" + "|".join(headers) + "|",
        "|" + "|".join("---" for _ in headers) + "|",
        *("|" + "|".join(map(str, row)) + "|" for row in rows),
        "",
    ]


def _markdown(summary):
    versions = [(arm, row) for arm in summary["arms"] for row in arm["versions"]]
    lines = [
        "# GPU delta end-to-end benchmark",
        "",
        f"Status: **{summary['status']}**. Final target oracle: {summary['final_target_validation']}.",
        "",
        f"Prepared inputs: `{summary['inputs']['path']}`; reused: {summary['inputs']['reused']}.",
        "",
    ]
    lines += _report_table(
        [
            "Codec",
            "Frame KiB",
            "SHA",
            "Step",
            "Sender timing origin",
            "Compression s",
            "Seal s",
            "Sender RSS GiB",
            "Sender HWM GiB",
            "HostAlloc Peak GiB",
            "Prepare s",
            "Pause ms",
            "Scratch MiB",
            "Inner GiB",
            "Outer GiB",
            "Payload GiB",
        ],
        (
            [
                arm["codec"],
                row["frame_bytes"] / 1024,
                "off" if arm["skip_payload_hash"] else "on",
                f"{row['version']}{' (rev)' if row.get('reverse') else ''}{' (profiled)' if row['profiled'] else ''}",
                row["compression"]["measurement_scope"],
                _format(row["compression"]["owner_max"]["compression_and_publication_s"]),
                _format(row["compression"]["seal_s"]),
                _format(row["compression"]["owner_sum"]["host_vm_rss_bytes"], scale=1 / 2**30),
                _format(row["compression"]["owner_sum"]["host_vm_hwm_bytes"], scale=1 / 2**30),
                _format(row["compression"]["owner_sum"]["host_caching_alloc_peak_bytes"], scale=1 / 2**30),
                _format(row["receiver_max"]["prepare_s"]),
                _format(row["receiver_max"]["pause_s"], scale=1000),
                _format(row["receiver_max"]["decoded_scratch_bytes"], scale=1 / 2**20),
                _format(row["accounting"]["encoded_frame_bytes"], scale=1 / 2**30),
                (
                    "absent"
                    if CODECS[arm["codec"]][1] is None
                    else _format(row["accounting"]["matrix_payload_bytes"], scale=1 / 2**30)
                ),
                _format(row["accounting"]["payload_file_bytes"], scale=1 / 2**30),
            ]
            for arm, row in versions
        ),
    )
    return "\n".join(lines) + "\n"


def _arm_report(output, arm, oracle_records, config: BenchmarkConfig, total_versions=None):
    fixture_directory, reuse = _resolve_fixture(output)
    fixture = _read(fixture_directory / "fixture.json")
    codec = arm["codec"]
    checksum = "none" if arm["skip_payload_hash"] else "sha256"
    inventory = _read(output / "receiver" / "inventory.json")
    if inventory["plan_digest"] != fixture["plan_digest"]:
        raise ValueError("Activation and fixture canonical digests differ")
    original = [rank["identity"] for engine in inventory["descriptions"] for rank in engine["participants"]]
    identities = {identity["rank_id"]: identity for identity in original}
    routes = {(identity["engine_id"], identity["dp_rank"]) for identity in original}
    expected_routes = len(original) if config.dp_attention else len(inventory["descriptions"])
    if not identities or len(identities) != len(original) or len(routes) != expected_routes:
        raise ValueError("Missing or duplicate receiver identities/routes")
    repeat_single = bool(fixture.get("repeat_single_delta", False))
    if repeat_single:
        step_count = (
            total_versions if total_versions is not None else len(list((output / "receiver").glob("update-*.json")))
        )
        step_rows = [(step, fixture["rounds"][0]) for step in range(1, step_count + 1)]
    else:
        step_rows = [(row["version"], row) for row in fixture["rounds"]]
    versions = []
    selected = None
    for step, row in step_rows:
        publication = row["publications"][codec]
        if publication["payload_checksum_format"] != checksum:
            raise ValueError("Sender publication hash policy differs from arm")
        update = _read(output / "receiver" / f"update-{step}.json")
        ranks = _rank_rows(update, publication, identities)
        if any(rank["skip_payload_hash"] != arm["skip_payload_hash"] for rank in ranks):
            raise ValueError("Receiver hash policy differs from arm")
        compression = _compression(row)
        compression["measurement_scope"] = (
            "historical_saved_fixture"
            if reuse
            else ("reused_v1_delta" if repeat_single and step > 1 else "current_run")
        )
        expected_gen_ver = 0 if update.get("reverse") else publication["target_version"]
        selected = _generations(
            _read(output / "receiver" / f"generation-{step}.json"),
            routes,
            expected_gen_ver,
            dp_attention=config.dp_attention,
        )
        versions.append(
            {
                "version": step,
                "publication_version": row["version"],
                "reverse": bool(update.get("reverse", False)),
                "frame_bytes": publication["frame_bytes"],
                "sender_payload_checksum_format": checksum,
                "receiver_skip_payload_hash": arm["skip_payload_hash"],
                "canonical_bytes": row["canonical_bytes"],
                "changed_bytes": row["changed_bytes"],
                "accounting": row["accounting"][codec],
                "compression": compression,
                "coordinator_s": _seconds(update["coordinator_s"]),
                "receiver_max": {
                    key: _maximum(ranks, key)
                    for key in (
                        "outer_cpu_s",
                        "plain_copy_s",
                        "prepare_s",
                        "pause_s",
                        "encoded_cache_build_s",
                        "prepared_cache_layout_s",
                        "prepared_cache_build_s",
                        "plan_validate_s",
                        "tensor_prepare_s",
                        "raw_pack_s",
                        "metadata_prepare_s",
                        "apply_identity_s",
                        "matrix_enqueue_s",
                        "refresh_images_s",
                        "apply_completion_wait_s",
                        "decoded_buffers",
                        "decoded_scratch_bytes",
                        "compressed_input_h2d_bytes",
                        "decoder_metadata_h2d_bytes",
                        "kernel_prepare_s",
                        "kernel_cache_misses",
                        "kernel_cache_reused",
                        "setup_s",
                        "apply_host_s",
                        "descriptor_h2d_bytes",
                        "apply_metadata_h2d_bytes",
                    )
                },
                "ranks": ranks,
                "receiver_host_memory": update.get("receiver_host_memory") or {},
                "profiled": update["profiled"],
            }
        )
    if not versions:
        raise ValueError("No fixture updates")
    comparison = (
        _compare(selected, _generations(oracle_records, routes, dp_attention=config.dp_attention))
        if oracle_records is not None
        else {"status": "NOT_RUN", "reason": "Final target oracle disabled; use --validate-final-target"}
    )
    return arm | {
        "status": "NOT_VALIDATED" if comparison["status"] == "NOT_RUN" else comparison["status"],
        "fixture_origin": reuse or {"mode": "fresh_encoding", "path": str(fixture_directory)},
        "update_checks": "PASS",
        "plan_digest": fixture["plan_digest"],
        "seed": fixture["seed"],
        "rate": fixture["rate"],
        "stream_id": fixture["stream_id"],
        "target_checkpoint": fixture["target_checkpoint"],
        "input_cache_id": fixture["input_cache_id"],
        "sender_count": fixture["sender_gpus"],
        "sender_owners": fixture["sender_owners"],
        "comparison": comparison,
        "versions": versions,
    }


def _write_report(output: Path, arms, config: BenchmarkConfig, validate_final_target=True, total_versions=None):
    oracle = _read(output / "oracle" / "target-generation.json") if validate_final_target else None
    reports = [
        _arm_report(
            output / "arms" / arm["name"],
            arm,
            oracle,
            config=config,
            total_versions=total_versions,
        )
        for arm in arms
    ]
    status = (
        ("PASS" if all(arm["status"] == "PASS" for arm in reports) else "FAILED")
        if validate_final_target
        else "NOT_VALIDATED"
    )
    inputs = _read(output / "inputs.json")
    summary = {
        "status": status,
        "inputs": inputs,
        "arms": reports,
        "final_target_validation": status if validate_final_target else "NOT_RUN",
    }
    _save(output / "summary.json", summary)
    (output / "REPORT.md").write_text(_markdown(summary))
    if status == "FAILED":
        raise ValueError("Final selected generation differs from target checkpoint; see summary.json")
    return summary


def _phase(phase, args, directory, settings, arm):
    os.setsid()  # The parent forwards Ctrl-C once while this process drains its workers.
    # Process exit releases each phase's CUDA context before the next phase starts.
    os.environ.update(settings)
    stage_output = args.output / directory
    stage_output.parent.mkdir(parents=True, exist_ok=True)
    with stage_output.with_suffix(".log").open("x") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        stage = argparse.Namespace(
            **(
                vars(args)
                | {
                    "output": stage_output,
                    "inventory": args.prepared_inputs / "inventory" / "inventory.json",
                    "fixture": (
                        _resolve_fixture(args.output / "arms" / arm["name"])[0] if phase in {"run", "oracle"} else None
                    ),
                    "target": args.prepared_inputs / "target-checkpoint",
                    "arm_name": arm["name"],
                }
            )
        )
        stage.output.mkdir()
        if phase == "prepare":
            _prepare_inputs(stage)
        elif phase == "fixture":
            _fixture(stage)
        elif phase == "run":
            asyncio.run(_run(stage, oracle=False))
        elif phase == "oracle":
            asyncio.run(_run(stage, oracle=True))
        else:
            raise ValueError(f"Unknown benchmark phase {phase!r}")


def _run_phase(phase, args, directory, arm, records):
    settings = {
        "GPU_DELTA_CODEC": arm["codec"],
        "GPU_DELTA_SKIP_PAYLOAD_HASH": "1" if arm["skip_payload_hash"] else "0",
    }
    process = multiprocessing.get_context("spawn").Process(
        target=_phase, args=(phase, args, directory, settings, arm), name=phase
    )
    record = {"phase": phase, "arm": arm["name"], "environment": settings, "status": "RUNNING"}
    records.append(record)
    _save(args.output / "workflow.json", {"arms": args.arms, "phases": records})
    print(f"{phase}: {args.output / directory}", flush=True)
    started = time.monotonic()
    process.start()
    record["pid"] = process.pid
    _save(args.output / "workflow.json", {"arms": args.arms, "phases": records})
    try:
        process.join()
    except KeyboardInterrupt:
        if process.is_alive():
            os.kill(process.pid, signal.SIGINT)
        process.join()
        raise
    record.update(
        exit_code=process.exitcode,
        wall_s=time.monotonic() - started,
        status="PASS" if process.exitcode == 0 else "FAILED",
    )
    _save(args.output / "workflow.json", {"arms": args.arms, "phases": records})
    if process.exitcode != 0:
        raise RuntimeError(f"{phase} failed; see {(args.output / directory).with_suffix('.log')}")


def _end_to_end(args):
    records = []
    if args.sender_gpus is None:
        import torch

        args.sender_gpus = torch.cuda.device_count()
    reused = args.prepared_inputs.exists()
    if args.reuse_fixtures and not reused:
        raise ValueError("Saved-delta apply requires the preserved prepared-input cache; encoding is disabled")
    if not reused:
        args.prepared_inputs.mkdir(parents=True)
        _run_phase("prepare", args, args.prepared_inputs / "data", args.arms[0], records)
    prepared = _load_prepared_inputs(args)
    args.mutation_rate = prepared["rate"]
    args.input_cache_id = sha256((args.prepared_inputs / "READY.json").read_bytes())
    _save(
        args.output / "inputs.json",
        {"path": str(args.prepared_inputs), "id": args.input_cache_id, "reused": reused, "preparation": prepared},
    )
    _save(args.output / "arguments.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if args.reuse_fixtures:
        references = _saved_fixtures(args)
    else:
        _record_producer(args)
    for arm in args.arms:
        directory = Path("arms") / arm["name"]
        if args.reuse_fixtures:
            (args.output / directory).mkdir(parents=True)
            _save(args.output / directory / "fixture-reuse.json", references[arm["name"]])
            records.append({"phase": "fixture", "arm": arm["name"], "status": "REUSED"})
        else:
            _run_phase("fixture", args, directory / "fixture", arm, records)
        _run_phase("run", args, directory / "receiver", arm, records)
    if args.validate_final_target:
        _run_phase("oracle", args, Path("oracle"), args.arms[0], records)
    else:
        records.append({"phase": "oracle", "status": "NOT_RUN", "reason": "--validate-final-target not selected"})
        _save(args.output / "workflow.json", {"arms": args.arms, "phases": records})
    _write_report(
        args.output,
        args.arms,
        config=BENCHMARK_CONFIGS[args.config],
        validate_final_target=args.validate_final_target,
        total_versions=args.versions,
    )
    print((args.output / "REPORT.md").read_text(), flush=True)


def _run_nsys(args):
    environment = {
        "SGLANG_ENABLE_NVTX_OPERATIONS": "1",
        "NSYS_NVTX_PROFILER_REGISTER_ONLY": "0",
    }
    command = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx,osrt,python-gil",
        "--sample=system-wide",
        "--cpuctxsw=system-wide",
        "--python-sampling=true",
        "--python-sampling-frequency=100",
        "--capture-range=nvtx",
        "--nvtx-capture=gpu_delta_benchmark_capture",
        "--capture-range-end=stop",
        "--kill=none",
        "--wait=all",
        "--discard-environment=true",
        "--output",
        str(args.output / "receiver-profile"),
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--output",
        str(args.output),
        "--_nsys-child",
    ]
    _save(args.output / "nsys-command.json", {"argv": command, "environment": environment})
    os.execvpe(command[0], command, os.environ | environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config_help = "; ".join(f"{name}: {cfg.description}" for name, cfg in BENCHMARK_CONFIGS.items())
    parser.add_argument(
        "--config",
        choices=tuple(BENCHMARK_CONFIGS),
        default="glm5.2",
        help=f"Rollout serving config ({config_help})",
    )
    parser.add_argument("--model", type=Path, required=True, help="Existing NVFP4 HF serving checkpoint")
    parser.add_argument(
        "--draft-model",
        type=Path,
        help="Optional speculative draft checkpoint (defaults to --model when config enables self-draft; omitted otherwise)",
    )
    parser.add_argument("--output", type=Path, help="New output directory; generated automatically if omitted")
    parser.add_argument(
        "--prepared-inputs", type=Path, help="Create or reuse a completed input cache; defaults to OUTPUT/inputs"
    )
    parser.add_argument(
        "--reuse-fixtures", type=Path, help="Saved-delta apply mode: existing encoder run root; skip encoding"
    )
    parser.add_argument(
        "--reuse-producer-spec", type=Path, help="Reviewed producer-spec.json of the --reuse-fixtures run"
    )
    parser.add_argument("--reuse-producer-spec-sha256", help="Reviewed SHA256 of --reuse-producer-spec")
    parser.add_argument(
        "--validate-final-target",
        action="store_true",
        help="Load the full target checkpoint and compare selected outputs on all routes (expensive)",
    )
    parser.add_argument("--codecs", choices=CODECS, nargs="+", default=["gap-zstd"], help="Sender/receiver codecs")
    parser.add_argument("--frame-bytes", type=int, default=FRAME_BYTES, help="Inner frame bytes; at most 4 MiB")
    parser.add_argument("--sender-gpus", type=int, help="Compression GPUs; defaults to all visible GPUs")
    parser.add_argument(
        "--hashing",
        choices=("on", "off"),
        nargs="+",
        default=["on", "off"],
        help="Payload SHA policy on both sender and receiver",
    )
    parser.add_argument("--versions", type=int, default=3)
    parser.add_argument(
        "--changed-density",
        type=float,
        help="Synthesize deterministic sparse XOR deltas directly at this changed-byte fraction (e.g. 0.008)",
    )
    parser.add_argument(
        "--repeat-single-delta",
        action="store_true",
        help="Encode one publication (v1) and replay it across --versions consecutive receiver steps via reverse toggles",
    )
    parser.add_argument(
        "--nsys",
        action="store_true",
        help="Launch Nsight Systems with CPU/GIL/CUDA tracing for one warm receiver update",
    )
    parser.add_argument(
        "--profile-version",
        type=int,
        default=2,
        help="Warm update captured by --nsys (default: 2); does not enable profiling by itself",
    )
    parser.add_argument("--_nsys-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument(
        "--ratio", type=float, default=0.002, help="CPU Zstd calibration target for synthetic mutation rate"
    )
    parser.add_argument(
        "--ports",
        type=int,
        nargs="+",
        help="Engine TCP port(s); defaults to the selected --config's default ports",
    )
    parser.add_argument("--startup-timeout", type=float, default=3600)
    args = parser.parse_args()
    cfg = BENCHMARK_CONFIGS[args.config]
    if args.ports is None:
        args.ports = list(cfg.default_ports)
    if len(args.ports) not in cfg.allowed_engine_counts:
        allowed = ", ".join(str(count) for count in cfg.allowed_engine_counts)
        parser.error(f"--config {cfg.name} requires {allowed} engine port(s)")
    if args.changed_density is not None and not 0 < args.changed_density <= 1.0:
        parser.error("--changed-density must be in (0, 1]")
    if args.validate_final_target and (args.changed_density is not None or args.repeat_single_delta):
        parser.error("--validate-final-target requires full prepared inputs and distinct versions")
    if args.reuse_fixtures:
        if not (args.prepared_inputs and args.reuse_producer_spec and args.reuse_producer_spec_sha256):
            parser.error("--reuse-fixtures requires --prepared-inputs and both --reuse-producer-spec options")
        if args.hashing != ["on"]:
            parser.error("--reuse-fixtures replays SHA-on publications; pass --hashing on")
        args.reuse_fixtures = args.reuse_fixtures.resolve(strict=True)
        args.reuse_producer_spec = args.reuse_producer_spec.resolve(strict=True)
    elif args.reuse_producer_spec or args.reuse_producer_spec_sha256:
        parser.error("--reuse-producer-spec options require --reuse-fixtures")
    args.model = args.model.resolve(strict=True)
    if args.draft_model is not None:
        args.draft_model = args.draft_model.resolve(strict=True)
    elif cfg.default_draft_self:
        args.draft_model = args.model
    args.output = (
        args.output or Path("gpu-delta-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    ).resolve()
    args.prepared_inputs = (args.prepared_inputs or args.output / "inputs").resolve()
    args.arms = [
        {"name": f"{codec}-hash-{hashing}", "codec": codec, "skip_payload_hash": hashing == "off"}
        for codec in dict.fromkeys(args.codecs)
        for hashing in dict.fromkeys(args.hashing)
    ]
    if args.nsys:
        if not args.reuse_fixtures or len(args.arms) != 1 or args.validate_final_target:
            parser.error("--nsys requires saved fixtures, one arm and no final-target oracle")
        if not 2 <= args.profile_version <= args.versions:
            parser.error("--profile-version must select a warm update from 2 through --versions")
    try:
        validate_frame_bytes(args.frame_bytes)
    except ValueError as error:
        parser.error(str(error))
    if args.sender_gpus is not None and args.sender_gpus < 1:
        parser.error("--sender-gpus must be positive")
    try:
        _engine_specs(args.ports)
    except ValueError as error:
        parser.error(str(error))
    if args.versions < 1 or not 0 < args.ratio < 0.1:
        parser.error("versions must be positive and ratio in (0, 0.1)")
    if args.prepared_inputs == args.output or args.prepared_inputs in args.output.parents:
        parser.error("--output must be outside the prepared-input cache")
    # The launcher owns the new directory; its profiled child reuses it.
    if not args._nsys_child:
        args.output.mkdir(parents=True, exist_ok=False)
    if args.nsys and not args._nsys_child:
        _run_nsys(args)
    else:
        _end_to_end(args)


if __name__ == "__main__":
    main()
