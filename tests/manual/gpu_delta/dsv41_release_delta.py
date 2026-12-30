"""Apply one checksummed GPU-delta publication to a running DeepSeek-V4.1 release-encoding engine, then its reverse.

The engine serves the immutable checkpoint ``--model`` (block-32 UE8M0 FP8 dense, MXFP4 routed experts). The
publication flips finite low bits of the selected layer's block-32 FP8 projections and scales (``wo_a`` included,
which the receiver recomputes), MXFP4 experts on several EP ranks, shared experts and a BF16 norm; every other
canonical tensor is published unchanged. Payloads carry SHA256 owner-file checksums the receiver verifies.

``--pattern .`` flips every canonical tensor, a full-size, initial-sync-like update.

Passes when every rank applies both publications and prompt logprobs move after the update and return bit-exact
after the reverse. Needs a free CUDA GPU per encoder owner (``--owners``); run from the Miles checkout:

    CUDA_VISIBLE_DEVICES=4 python tests/manual/gpu_delta/dsv41_release_delta.py \
        --model /path/to/dsv41-checkpoint --url http://host:port --output /tmp/dsv41-delta
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import multiprocessing
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import torch
from miles_gpu_delta.trainer.client import clear_gpu_delta_state, get_gpu_delta_info
from miles_gpu_delta.trainer.session import activate_publication, engine_identities
from miles_gpu_delta.utils.encoder import GpuBatchEncoder
from miles_gpu_delta.utils.publication import (
    DTYPE_BYTES,
    PublicationWriter,
    canonical_json,
    checkpoint_plan_digest,
    make_checkpoint_reader,
    read_canonical_tensor,
    read_checkpoint_plan,
    seal_publication,
    sha256,
    write_encoded_batch,
)

_PROMPT = "Explain why water freezes at low temperatures in one sentence."


class _Client:
    def __init__(self, url):
        self.http = httpx.AsyncClient(base_url=url, trust_env=False, timeout=httpx.Timeout(1200.0, read=None))

    async def _make_request(self, endpoint, payload=None):
        response = await (self.http.get(endpoint) if payload is None else self.http.post(endpoint, json=payload))
        if response.is_error:
            raise RuntimeError(f"{endpoint}: HTTP {response.status_code}: {response.text[:2000]}")
        return response.json() if response.content else None


def _selected(layer, experts):
    expert_ids = "|".join(str(expert) for expert in experts)
    return re.compile(
        rf"^layers\.{layer}\.(?:attn\.(?:wq_a|wkv|wq_b|wo_a|wo_b)\.(?:weight|scale)|attn_norm\.weight"
        rf"|ffn\.shared_experts\.w[123]\.(?:weight|scale)|ffn\.experts\.(?:{expert_ids})\.w[123]\.(?:weight|scale))$"
    )


def _mask(name, spec, raw, rate):
    """XOR mask of finite low-bit flips at about ``rate`` of the elements; None for a dtype it cannot flip.

    UE8M0 codes never reach NaN (255), FP8 E4M3 never reaches NaN (0x7F/0xFF), BF16/F32 flip their lowest
    mantissa bit and packed FP4 bytes any low nibble bit.
    """
    if spec["dtype"] not in ("BF16", "F32", "F8_E4M3", "U8"):
        return None
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    step = {"BF16": 2, "F32": 4}.get(spec["dtype"], 1)
    elements = raw.size // step
    positions = np.unique(rng.integers(0, elements, size=max(1, round(rate * elements)))) * step
    values = raw[positions]
    if spec.get("checkpoint_dtype") == "F8_E8M0":
        positions = positions[values < 254]
    elif spec["dtype"] == "F8_E4M3":
        positions = positions[(values & 0x7F) < 0x7E]
    mask = np.zeros_like(raw)
    mask[positions] = 1
    return mask


def _publish(args, plan, digest, selected, version):
    """One owner per visible encoder GPU, each over a byte-balanced share of the plan."""
    shares = [[] for _ in range(args.owners)]
    loads = [0] * args.owners
    for spec in sorted(plan, key=_nbytes, reverse=True):
        owner = loads.index(min(loads))
        shares[owner].append(spec)
        loads[owner] += _nbytes(spec)
    if args.owners == 1:
        results = [_publish_owner(args, shares[0], digest, selected, version, 0)]
    else:
        with ProcessPoolExecutor(args.owners, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [
                pool.submit(_publish_owner, args, share, digest, selected, version, owner)
                for owner, share in enumerate(shares)
            ]
            results = [future.result() for future in futures]
    changed = {name: count for _, owner_changed, _ in results for name, count in owner_changed.items()}
    skipped = [name for _, _, owner_skipped in results for name in owner_skipped]
    return seal_publication(args.output / f"v{version}", [shard for shard, _, _ in results]), changed, skipped


def _publish_owner(args, plan, digest, selected, version, owner):
    os.environ["GPU_DELTA_SKIP_PAYLOAD_HASH"] = "0"
    torch.cuda.set_device(owner)
    stream_id = sha256(canonical_json({"harness": "dsv41_release_delta", "plan": digest}))
    writer = PublicationWriter(
        args.output / f"v{version}",
        stream_id=stream_id,
        base_version=version - 1,
        target_version=version,
        plan_digest=digest,
        codec=args.codec,
        owner=owner,
        publication_id=f"{stream_id}:{version}",
    )
    reader = make_checkpoint_reader(args.model)
    encoder = GpuBatchEncoder(torch.device("cuda", owner), codec=args.codec)
    changed, skipped = {}, []
    pending, pending_bytes = [], 0

    def flush():
        finalized = encoder.finish_device([item for _, item, _ in pending])
        write_encoded_batch(
            writer,
            ((spec["name"], result, spec) for (spec, _, _), result in zip(pending, finalized, strict=True)),
            encoder.take_last_slab(),
        )
        pending.clear()

    try:
        for spec in plan:
            name = spec["name"]
            mask = None
            if selected.match(name):
                raw = read_canonical_tensor(reader, name, spec)
                mask = _mask(name, spec, raw, args.rate)
                if mask is None:
                    skipped.append(name)
            if mask is None:
                if spec["encoding"] == "xor_raw_bytes":
                    writer.add_raw_xor_tensor(name, np.zeros(_nbytes(spec), dtype=np.uint8), spec)
                else:
                    writer.add_encoded_tensor(name, [], b"", None, 0, spec)
                continue
            changed[name] = int(np.count_nonzero(mask))
            if spec["encoding"] == "xor_raw_bytes":
                writer.add_raw_xor_tensor(name, mask, spec)
                continue
            before = torch.from_numpy(raw).pin_memory()
            after = torch.from_numpy(raw ^ mask).pin_memory()
            pending.append((spec, encoder.encode_device([(before, after)])[0], (before, after)))
            pending_bytes += raw.size
            if pending_bytes >= args.batch_bytes:
                flush()
                pending_bytes = 0
        if pending:
            flush()
        shard = writer.finish_shard()
    finally:
        writer.close()
        reader.close()
    return shard, changed, skipped


def _nbytes(spec):
    return int(np.prod(spec["shape"], dtype=np.int64)) * DTYPE_BYTES[spec["dtype"]]


async def _logprobs(client):
    reply = await client._make_request(
        "generate",
        {
            "text": _PROMPT,
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {"temperature": 0, "max_new_tokens": 16},
        },
    )
    meta = reply["meta_info"]
    return {"input": meta["input_token_logprobs"], "output": meta["output_token_logprobs"], "text": reply["text"]}



async def _apply_measure_and_reverse(client, identities, publication, report):
    """Activate forward, measure logprobs, and always attempt reverse if forward activation succeeded."""
    started = time.monotonic()
    receipt = await activate_publication([client], identities, publication, reverse=False)
    report["update_1"] = {"reverse": False, "s": round(time.monotonic() - started, 2), "receipt": receipt}
    reversed_applied = False
    try:
        report["logprobs_1"] = await _logprobs(client)
        started = time.monotonic()
        receipt = await activate_publication([client], identities, publication, reverse=True)
        reversed_applied = True
        report["update_2"] = {"reverse": True, "s": round(time.monotonic() - started, 2), "receipt": receipt}
        report["logprobs_2"] = await _logprobs(client)
    finally:
        if not reversed_applied:
            try:
                await activate_publication([client], identities, publication, reverse=True)
            except Exception as reverse_error:
                report["reverse_cleanup_error"] = repr(reverse_error)
        try:
            report["cleared"] = await clear_gpu_delta_state(client)
        except Exception as clear_error:
            report["clear_cleanup_error"] = repr(clear_error)


async def _main(args):
    os.environ["GPU_DELTA_SKIP_PAYLOAD_HASH"] = "0"
    args.output.mkdir(parents=True, exist_ok=False)
    plan = read_checkpoint_plan(args.model)
    digest = checkpoint_plan_digest(args.model, plan)
    selected = re.compile(args.pattern) if args.pattern else _selected(args.layer, args.experts)
    started = time.monotonic()
    publication, changed, skipped = _publish(args, plan, digest, selected, 1)
    published = {
        "published_s": round(time.monotonic() - started, 1),
        "plan_tensors": len(plan),
        "changed_tensors": len(changed),
        "changed_bytes": sum(changed.values()),
        "skipped": skipped,
    }
    print(json.dumps(published), flush=True)
    if len(changed) < 10:
        raise RuntimeError(f"selection matched too few tensors: {sorted(changed)}")

    client = _Client(args.url)
    description = await get_gpu_delta_info(client, engine_id=args.engine_id)
    identities = engine_identities([description])
    base = await _logprobs(client)
    report = {"participants": len(identities.participants[0]), "published": published, "changed_bytes": changed}
    await _apply_measure_and_reverse(client, identities, publication, report)
    report["base"] = base
    moved = report["logprobs_1"]["input"] != base["input"]
    restored = report["logprobs_2"]["input"] == base["input"] and report["logprobs_2"]["output"] == base["output"]
    report.update(moved=moved, restored=restored)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"participants": report["participants"], "moved": moved, "restored": restored}), flush=True)
    if not (moved and restored):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-id", default="probe")
    parser.add_argument("--codec", default="bitcomp")
    parser.add_argument("--layer", type=int, default=39)
    parser.add_argument("--experts", type=int, nargs="+", default=[0, 127, 255, 383])
    parser.add_argument("--pattern", help="regex of canonical names to flip instead of --layer/--experts")
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--batch-bytes", type=int, default=1 << 30)
    parser.add_argument("--owners", type=int, default=1, help="encoder processes, one per visible GPU")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
