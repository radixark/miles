"""Native host-arena and complete receiver checks.

Manual-only: Linux, CUDA, nvCOMP 6, Torch, Snappy, LZ4 and Zstandard are required.
Bitcomp uses one GPU and the Miles producer, without requiring DE. The two-engine
DE test requires two SM100/SM103 GPUs; its barriers coordinate the oracle, not
production preparation.
"""

import mmap
import multiprocessing
import os
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import lz4.block
import numpy as np
import pytest
import snappy
import zstandard as zstd


def storage_identity(value):
    return value.data_ptr(), value.untyped_storage().data_ptr(), value.stride(), value.device


def tiny_receiver(monkeypatch, directory, rank_id, weights, extra):
    """A DeepseekV3-shaped receiver with one U8 layer per `weights` matrix plus `extra` parameters.

    Every parameter keeps its tensor's device, shape and strides, so CPU-resident
    and padded views reach the receiver unchanged. F32 parameters keep an F32
    canonical dtype; every other parameter is U8. Parameter storage identities are
    taken before the backend exists, so admission cannot rebind one unnoticed.
    Also returns the canonical shadow store the backend and its DeltaSession share.
    """
    import torch

    from miles_gpu_delta.receiver import receiver
    from miles_gpu_delta.receiver.bindings import CanonicalShadows
    from miles_gpu_delta.receiver.checkpoint import CanonicalCheckpoint
    from miles_gpu_delta.receiver.receiver import GpuDeltaBackend
    from miles_gpu_delta.utils.host import host_cache_id
    from miles_gpu_delta.utils.publication import static_policy

    device = torch.device("cuda", torch.cuda.current_device())
    model = torch.nn.Module()
    model.config = SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])
    model.num_fused_shared_experts = 0
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in weights])
    for layer, weight in zip(model.model.layers, weights, strict=True):
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    for name, value in extra.items():
        setattr(model.model, name, torch.nn.Parameter(value, requires_grad=False))
    inventory = {
        name: {"dtype": "F32" if value.dtype == torch.float32 else "U8", "shape": list(value.shape)}
        for name, value in model.named_parameters()
    }
    policy = static_policy({"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": len(weights)})
    checkpoint = CanonicalCheckpoint(inventory, policy, {}, "a" * 64)
    monkeypatch.setattr(receiver, "read_canonical_checkpoint", lambda _: checkpoint)
    for name, value in (
        ("GPU_DELTA_HOST_CACHE_DIR", str(Path(directory) / "cache")),
        ("GPU_DELTA_CPU_WORKERS", "4"),
        ("GPU_DELTA_LAYERS_PER_BATCH", "1"),
        # The producer reads its payload hash policy when each writer is constructed.
        ("GPU_DELTA_SKIP_PAYLOAD_HASH", "0"),
    ):
        monkeypatch.setenv(name, value)
    identity = dict(
        engine_id=directory,
        rank_id=rank_id,
        host_cache_id=host_cache_id(directory),
        pid=os.getpid(),
        tp_rank=0,
        dp_rank=0,
        pp_rank=0,
    )
    # The serving worker's CUDA device comes from its model runner, never from a parameter.
    runner = SimpleNamespace(model=model, device="cuda", gpu_id=device.index)
    identities = {name: storage_identity(value) for name, value in model.named_parameters()}
    shadow_store = {}
    backend = GpuDeltaBackend(runner, identity, CanonicalShadows(shadow_store, create=True))
    return model, inventory, identity, backend, identities, shadow_store


def publish(
    encoder, codec, directory, stream_id, base_version, target_version, inventory, before, after, base_stream_id=None
):
    """Seal the canonical XOR publication between `before` and `after` byte views of every tensor."""
    from miles_gpu_delta.utils.publication import PublicationWriter, plan_digest

    definitions = [
        dict(name=name, **meta, encoding="xor_raw_bytes" if len(meta["shape"]) <= 1 else "xor_bytes")
        for name, meta in inventory.items()
    ]
    matrices = [row for row in definitions if row["encoding"] == "xor_bytes"]
    encoded = encoder.finish_device(
        encoder.encode_device([(before[row["name"]], after[row["name"]]) for row in matrices])
    )
    writer = PublicationWriter(
        directory,
        stream_id,
        base_version,
        target_version,
        plan_digest(definitions, "a" * 64),
        codec,
        frame_bytes=encoder.frame_bytes,
        base_stream_id=base_stream_id,
    )
    try:
        for row, result in zip(matrices, encoded, strict=True):
            writer.add_encoded_tensor(row["name"], *result[:4], row)
        for row in definitions:
            if row["encoding"] == "xor_raw_bytes":
                mask = np.bitwise_xor(before[row["name"]].numpy(), after[row["name"]].numpy())
                writer.add_raw_xor_tensor(row["name"], mask, row)
        return writer.finish()
    finally:
        writer.close()


@pytest.mark.parametrize("codec", ["bitcomp", "bitcomp-zstd", "gap", "gap-zstd"])
@pytest.mark.parametrize("residency", ["cuda", "mixed"])
def test_bitcomp_receiver_double_buffer_exact_updates_and_stale_target(codec, residency, monkeypatch):
    """Real producer/receiver, five batches, omitted frames and small XOR masks."""
    import torch

    from miles_gpu_delta.utils.encoder import GpuBatchEncoder

    device = torch.device("cuda", torch.cuda.current_device())
    frame_bytes = 1 << 16
    # Five one-layer batches; each row ends in a 140-byte frame after an unchanged middle frame.
    weights = [torch.zeros((1, 2 * frame_bytes + 140), dtype=torch.uint8, device=device) for _ in range(5)]
    # model.raw is the first parameter (direct parameters precede the layers); it
    # does not determine the serving worker's CUDA device.
    raw_device = "cpu" if residency == "mixed" else device
    host_storage = host_padding = None
    if residency == "mixed":
        columns, pitch, offset = frame_bytes + 72, frame_bytes + 88, 4
        host_storage = torch.full((2 * pitch + offset,), 165, dtype=torch.uint8)
        weight = host_storage.as_strided((2, columns), (pitch, 1), offset)
        weight.zero_()
        weights[0] = weight
        host_padding = torch.ones_like(host_storage, dtype=torch.bool)
        host_padding.as_strided(weight.shape, weight.stride(), offset).fill_(False)
    encoder = GpuBatchEncoder(device, codec=codec, frame_bytes=frame_bytes)
    with (
        tempfile.TemporaryDirectory(prefix="gpu-delta-bitcomp-", dir="/dev/shm") as directory,
        ThreadPoolExecutor(max_workers=1) as prepare_executor,
    ):
        model, inventory, identity, backend, identities, _ = tiny_receiver(
            monkeypatch,
            directory,
            "bitcomp-original-rank",
            weights,
            extra={
                "raw": torch.zeros(17, dtype=torch.uint8, device=raw_device),
                "scalar": torch.zeros((), dtype=torch.uint8, device=raw_device),
            },
        )
        prepared = None
        try:
            for version in range(1, 4):
                before = {
                    name: value.detach().cpu().flatten().pin_memory() for name, value in model.named_parameters()
                }
                after = {name: value.clone().pin_memory() for name, value in before.items()}
                for name, value in after.items():
                    if name in {"model.raw", "model.scalar"}:
                        value.bitwise_xor_(version)
                    else:
                        value[:frame_bytes:4096].bitwise_xor_(version)
                        value[-140:].bitwise_xor_(version + 7)
                descriptor = publish(
                    encoder,
                    codec,
                    Path(directory) / str(version),
                    "tiny-receiver",
                    version - 1,
                    version,
                    inventory,
                    before,
                    after,
                )
                metadata = dict(
                    descriptor,
                    session_id="tiny-receiver",
                    validate_payload_hash=True,
                    participants=[identity],
                )
                # Match the scheduler's persistent preparation worker: CUDA
                # allocations on this foreground thread do not bind its context.
                prepared = prepare_executor.submit(backend.prepare, metadata).result()
                assert not prepared.hardware
                assert not prepared.decode_plan.decoded_slots and not prepared.decode_plan.input_slots
                assert backend.host_arena.tensor.is_pinned()
                assert prepared.timings["compressed_batches"] == 5
                is_gap = codec in {"gap", "gap-zstd"}
                expected_zero_bytes = (0 if residency == "cuda" else frame_bytes) if is_gap else 5 * frame_bytes
                assert prepared.timings["decoded_zero_bytes"] == expected_zero_bytes
                assert prepared.timings["host_batch_plan_reused"] == int(version > 1)
                for name, value in model.named_parameters():
                    assert torch.equal(value.cpu().flatten(), before[name])
                if version == 1 and residency == "mixed":
                    prepared.close()
                    for name, value in model.named_parameters():
                        assert torch.equal(value.cpu().flatten(), before[name])
                    prepared = prepare_executor.submit(backend.prepare, metadata).result()
                if version == 3:
                    model.model.layers[0].weight = torch.nn.Parameter(
                        model.model.layers[0].weight.clone(), requires_grad=False
                    )
                    with pytest.raises(RuntimeError, match="parameter identity changed"):
                        prepared.apply()
                    for name, value in model.named_parameters():
                        assert torch.equal(value.cpu().flatten(), before[name])
                    prepared.close()
                else:
                    result = prepared.apply()
                    assert result["applied"] and result["target_version"] == version
                    assert result["timings"]["compressed_input_buffers"] == 2
                    if is_gap and residency == "cuda":
                        assert result["timings"]["decoded_buffers"] == 0
                        assert result["timings"]["decoded_scratch_bytes"] == 0
                    else:
                        assert result["timings"]["decoded_buffers"] == 1
                        assert result["timings"]["decoded_scratch_bytes"] > 0
                    assert result["timings"]["compressed_input_h2d_bytes"] > 0
                    assert result["timings"]["de_host_input_bytes"] == 0
                    for name, value in model.named_parameters():
                        assert torch.equal(value.cpu().flatten(), after[name])
                        assert storage_identity(value) == identities[name]
                    prepared.close(True)
                if host_storage is not None:
                    assert torch.all(host_storage[host_padding] == 165)
                prepared = None
        finally:
            if prepared is not None:
                prepared.close()
            backend.close()


def test_hf_relative_snapshots_are_reversible_with_the_same_update_api(monkeypatch):
    """Apply A, cancel A, skip B, apply C, cancel C, and apply an HF no-op."""
    import shutil
    from unittest.mock import patch

    import torch

    from miles_gpu_delta.receiver.bindings import DerivedImage
    from miles_gpu_delta.receiver.derived import DerivedUpdate, plan_updates
    from miles_gpu_delta.receiver.session import DeltaSession
    from miles_gpu_delta.utils import apply
    from miles_gpu_delta.utils.encoder import GpuBatchEncoder

    device = torch.device("cuda", torch.cuda.current_device())
    frame_bytes = 1 << 16
    encoder = GpuBatchEncoder(device, codec="bitcomp-zstd", frame_bytes=frame_bytes)
    with tempfile.TemporaryDirectory(prefix="gpu-delta-snapshot-", dir="/dev/shm") as directory:
        root = Path(directory)
        # 7-byte tail frames, a CPU raw vector and F32 scalars on CPU and CUDA
        # whose derived values are refreshed.
        model, inventory, identity, backend, identities, shadow_store = tiny_receiver(
            monkeypatch,
            directory,
            "snapshot-original",
            [torch.zeros((1, frame_bytes + 7), dtype=torch.uint8, device=device) for _ in range(2)],
            extra={
                "vector": torch.arange(17, dtype=torch.uint8),
                "scalar": torch.tensor(1.5),
                "scalar_gpu": torch.tensor(1.5, device=device),
            },
        )
        derived = torch.zeros_like(model.model.scalar_gpu)
        derived_cpu = torch.zeros_like(model.model.scalar)
        derived_vector = torch.zeros_like(model.model.vector, device=device)
        backend.layout.finish()
        sources = (model.model.scalar, model.model.scalar_gpu)
        backend.layout.derived_updates = plan_updates(
            [
                DerivedUpdate(
                    sources, (derived, derived_cpu), lambda values: (values[0] + values[1], values[0] + values[1])
                )
            ],
            sources,
        )
        backend.layout.derived_targets = frozenset(map(id, sources))
        backend.layout.derived.append(DerivedImage("host-vector", derived_vector, model.model.vector))
        consumers = (derived, derived_cpu, derived_vector)
        consumer_pointers = [value.data_ptr() for value in consumers]
        session = DeltaSession(identity, backend, shadow_store)
        base = {
            name: value.detach().reshape(-1).view(torch.uint8).cpu().pin_memory()
            for name, value in model.named_parameters()
        }
        published = {}
        worker = None
        try:
            for operation in ("A", "undo-A", "C", "undo-C", "HF"):
                undo = operation.startswith("undo-")
                label = operation.removeprefix("undo-")
                values = {name: value.clone().pin_memory() for name, value in base.items()}
                if label != "HF" and not undo:
                    values["model.layers.1.weight"][::127].bitwise_xor_(13 if label == "A" else 27)
                    if label == "A":
                        values["model.layers.0.weight"][::19].bitwise_xor_(6)
                        values["model.vector"].bitwise_xor_(43)
                    scalar = torch.tensor(3.0 if label == "A" else 7.5).reshape(-1).view(torch.uint8)
                    values["model.scalar"].copy_(scalar)
                    values["model.scalar_gpu"].copy_(scalar)
                if undo:
                    descriptor = published[label]
                else:
                    descriptor = published[label] = publish(
                        encoder,
                        "bitcomp-zstd",
                        root / label,
                        "eval-snapshots",
                        0,
                        len(published) + 1,
                        inventory,
                        base,
                        values,
                    )
                request = dict(
                    descriptor, session_id=operation, reverse=undo, validate_payload_hash=True, participants=[identity]
                )
                before = {name: value.detach().clone() for name, value in model.named_parameters()}
                before_derived = [value.clone() for value in consumers]
                assert session.prepare(request).result()["state"] == "PREPARED"
                prepared = session._update.prepared
                for name, value in model.named_parameters():
                    assert torch.equal(value, before[name])
                for value, old in zip(consumers, before_derived, strict=True):
                    assert torch.equal(value, old)
                if worker is None:
                    worker = backend.host_arena._worker
                assert backend.host_arena._worker is worker
                if operation != "A":
                    assert prepared.timings["apply_kernel_cache_misses"] == 0
                with patch.object(apply, "_compiled", side_effect=AssertionError("paused compilation")):
                    assert session.apply(operation, lambda: None, lambda: None, lambda: True)["state"] == "APPLIED"
                assert session.resume(operation, lambda version: None)["state"] == "RESUMED"
                session._update.release_future.result()
                for name, value in model.named_parameters():
                    assert torch.equal(value.detach().reshape(-1).view(torch.uint8).cpu(), values[name])
                    assert storage_identity(value) == identities[name]
                assert derived.item() == model.model.scalar.item() * 2
                assert derived_cpu.item() == derived.item()
                assert torch.equal(derived_vector.cpu(), model.model.vector)
                assert [value.data_ptr() for value in consumers] == consumer_pointers
                if undo or label == "HF":
                    shutil.rmtree(root / label)
            assert session.clear()["state"] == "CLEARED"
        finally:
            session._executor.shutdown(wait=True)
            if session._update.prepared is not None:
                session._update.prepared.close()
            backend.close()


@pytest.mark.parametrize("failure", ["during_apply", "decoder_status"])
def test_bitcomp_failed_transaction_requires_fresh_receiver_recovery(failure, monkeypatch):
    """Exercise transaction recovery around real CUDA writes, not fake payloads."""
    import torch

    from miles_gpu_delta.receiver.session import DeltaSession
    from miles_gpu_delta.utils.encoder import GpuBatchEncoder

    device = torch.device("cuda", torch.cuda.current_device())
    frame_bytes = 1 << 20
    encoder = GpuBatchEncoder(device, codec="bitcomp-zstd", frame_bytes=frame_bytes)
    sessions = []
    with tempfile.TemporaryDirectory(prefix="gpu-delta-ft-", dir="/dev/shm") as directory:
        root = Path(directory)

        def receiver(incarnation):
            # One 1 MiB frame per layer batch, so a failure can follow a partial apply.
            # Layer 1 and the raw vector are CPU-resident behind paused CUDA mirrors.
            model, inventory, identity, backend, _, shadow_store = tiny_receiver(
                monkeypatch,
                directory,
                f"native-receiver-{incarnation}",
                [
                    torch.zeros((1, frame_bytes), dtype=torch.uint8, device=device),
                    torch.zeros((1, frame_bytes), dtype=torch.uint8),
                ],
                extra={"raw": torch.zeros(17, dtype=torch.uint8)},
            )
            sessions.append(DeltaSession(identity, backend, shadow_store))
            return model, inventory, sessions[-1]

        def fill_update(model, inventory, session, version):
            before = {name: value.detach().cpu().flatten().pin_memory() for name, value in model.named_parameters()}
            after = {name: torch.full_like(value, 16 + version).pin_memory() for name, value in before.items()}
            descriptor = publish(
                encoder,
                "bitcomp-zstd",
                root / str(version),
                "native-ft-stream" if version == 1 else "restored-trainer",
                version - 1,
                version,
                inventory,
                before,
                after,
                base_stream_id=None if version == 1 else "native-ft-stream",
            )
            metadata = dict(
                descriptor,
                session_id=f"native-ft-update-{version}",
                reverse=False,
                validate_payload_hash=True,
                participants=[session.identity],
            )
            return metadata, before, after

        def prepare(session, metadata):
            session.prepare(metadata).result(timeout=90)
            assert session.status()["state"] == "PREPARED", session.status()

        def assert_weights(model, expected):
            for name, value in model.named_parameters():
                assert torch.equal(value.detach().cpu().flatten(), expected[name]), name

        try:
            model, inventory, session = receiver("original")
            metadata, before, after = fill_update(model, inventory, session, 1)
            prepare(session, metadata)
            assert_weights(model, before)
            prepared = session._update.prepared
            apply_batch = prepared._apply_batch
            applications, resumed = [], []

            def checked_batch(batch):
                apply_batch(batch)
                applications.append(batch)
                if failure == "during_apply":
                    raise RuntimeError("injected failure after the first CUDA batch")
                if failure == "decoder_status" and len(applications) == 2:
                    prepared.error.fill_(1)

            monkeypatch.setattr(prepared, "_apply_batch", checked_batch)
            with pytest.raises(RuntimeError, match="injected|decompression failed"):
                session.apply(metadata["session_id"], lambda: None, lambda: None, None)
            torch.cuda.synchronize(device)
            assert session.status()["state"] == "POISONED"
            assert session.committed == (None, 0)
            assert len(applications) == (2 if failure == "decoder_status" else 1)
            assert torch.equal(
                model.model.layers[0].weight.cpu().flatten(),
                after["model.layers.0.weight"],
            )
            assert torch.equal(
                model.model.layers[1].weight.cpu().flatten(),
                before["model.layers.1.weight"],
            )
            assert torch.equal(model.model.raw, before["model.raw"])
            with pytest.raises(ValueError):
                session.apply(metadata["session_id"], lambda: None, lambda: None, None)
            with pytest.raises(ValueError):
                session.resume(metadata["session_id"], resumed.append)
            assert not resumed
            session._executor.shutdown(wait=True)
            if session._update.prepared is not None:
                session._update.prepared.close()
            session.backend.close()
            # Replacement starts from actual fresh model storage and a new rank
            # identity; only this incarnation may consume the base-zero payload.
            model, inventory, session = receiver("replacement")
            metadata = dict(metadata, participants=[session.identity])
            prepare(session, metadata)
            resumed = []
            session.apply(metadata["session_id"], lambda: None, lambda: None, None)
            session.resume(metadata["session_id"], resumed.append)
            assert_weights(model, after)
            metadata, before, after = fill_update(model, inventory, session, 2)
            prepare(session, metadata)
            assert_weights(model, before)
            session.apply(metadata["session_id"], lambda: None, lambda: None, None)
            session.resume(metadata["session_id"], resumed.append)
            assert session.committed == ("restored-trainer", 2) and resumed == [1, 2]
            assert_weights(model, after)
        finally:
            for session in sessions:
                session._executor.shutdown(wait=True)
                if session._update is not None and session._update.prepared is not None:
                    session._update.prepared.close()
                if session.backend is not None:
                    session.backend.close()


def test_bitcomp_prewrite_reset_reuses_committed_receiver(monkeypatch):
    import torch

    from miles_gpu_delta.receiver.bindings import CanonicalShadows
    from miles_gpu_delta.receiver.receiver import GpuDeltaBackend
    from miles_gpu_delta.receiver.session import DeltaSession
    from miles_gpu_delta.utils.encoder import GpuBatchEncoder

    device = torch.device("cuda", torch.cuda.current_device())
    codec, stream, frame_bytes = "bitcomp-zstd", "same-engine", 1 << 16
    encoder = GpuBatchEncoder(device, codec=codec, frame_bytes=frame_bytes)
    with tempfile.TemporaryDirectory(prefix="gpu-delta-prewrite-", dir="/dev/shm") as directory:
        model, inventory, identity, backend, originals, shadows = tiny_receiver(
            monkeypatch, directory, "rank", [torch.zeros((1, frame_bytes), device=device, dtype=torch.uint8)], {}
        )
        session = DeltaSession(identity, backend, shadows)
        name, weight = next(model.named_parameters())
        runner = SimpleNamespace(model=model, device="cuda", gpu_id=device.index)
        try:
            for version in (1, 2):
                before = weight.detach().cpu().flatten().pin_memory()
                after = torch.full_like(before, version).pin_memory()
                publication = publish(
                    encoder,
                    codec,
                    Path(directory) / str(version),
                    stream,
                    version - 1,
                    version,
                    inventory,
                    {name: before},
                    {name: after},
                    base_stream_id=stream if version == 2 else None,
                )
                request = dict(
                    publication,
                    session_id=f"apply-{version}",
                    reverse=False,
                    validate_payload_hash=True,
                    participants=[identity],
                )
                if version == 2:
                    receipt = session.prepare(request).result(timeout=90)
                    assert receipt["state"] == "PREPARED"
                    cohort = session.backend.host_arena.directory
                    assert cohort.is_dir()
                    assert session.abort(request["session_id"])["state"] == "ABORTED"
                    assert session.clear()["version"] == 1
                    session.release_cache()
                    assert not cohort.exists()
                    assert session.committed == (stream, 1) and torch.equal(weight.detach().cpu().flatten(), before)
                    session.reattach(
                        lambda rank, store, create: GpuDeltaBackend(runner, rank, CanonicalShadows(store, create))
                    )
                assert session.prepare(request).result(timeout=90)["state"] == "PREPARED"
                session.apply(request["session_id"], lambda: None, lambda: None, None)
                assert session.resume(request["session_id"], lambda _: None)["version"] == version
                assert torch.equal(weight.detach().cpu().flatten(), after)
                assert session.identity == identity and storage_identity(weight) == originals[name]
        finally:
            session._executor.shutdown(wait=True)
            if session._update is not None and session._update.prepared is not None:
                session._update.prepared.close()
            if session.backend is not None:
                session.backend.close()


def _pinned_mapping_consumer(rank, path, expected, barrier, output):
    import torch

    from miles_gpu_delta.utils.memory import HostMapping

    torch.cuda.set_device(rank)
    stream = torch.cuda.Stream()
    mapping = None
    allocation = None
    tensor = None
    try:
        # Serialize shared tmpfs pin across ranks to avoid concurrent FOLL_LONGTERM CMA/Movable migration.
        if rank == 1:
            barrier.wait(timeout=90)
        with Path(path).open("r+b") as source:
            inode = (os.fstat(source.fileno()).st_dev, os.fstat(source.fileno()).st_ino)
            mapping = mmap.mmap(source.fileno(), 0)
        allocation = HostMapping(mapping)
        tensor = torch.frombuffer(allocation.view, dtype=torch.uint8)
        allocation.pin()
        if rank == 0:
            barrier.wait(timeout=90)
        assert tensor.is_pinned()
        with torch.cuda.stream(stream):
            copied = tensor.to("cuda", non_blocking=True)
        stream.synchronize()
        assert bytes(copied.cpu().numpy()) == expected
        barrier.wait(timeout=90)
        if rank == 0:
            tensor = None
            allocation.close()
        barrier.wait(timeout=90)
        if rank == 1:
            # Unregistering one rank must leave its peer's registration usable.
            with torch.cuda.stream(stream):
                copied = tensor.to("cuda", non_blocking=True)
            stream.synchronize()
            assert bytes(copied.cpu().numpy()) == expected
        output.put((rank, inode))
    finally:
        stream.synchronize()
        tensor = None
        if allocation is not None:
            allocation.close()
        if mapping is not None:
            mapping.close()


def test_shared_pinned_mapping_survives_peer_unregister():
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="gpu-delta-shared-pin-", dir="/dev/shm") as directory:
        path = Path(directory) / "prepared.bin"
        expected = random.Random(189).randbytes(1 << 20)
        path.write_bytes(expected)
        barrier, output = context.Barrier(2), context.Queue()
        children = [
            context.Process(
                target=_pinned_mapping_consumer,
                args=(rank, str(path), expected, barrier, output),
            )
            for rank in range(2)
        ]
        try:
            for child in children:
                child.start()
            rows = [output.get(timeout=120) for _ in children]
            for child in children:
                child.join(timeout=30)
                assert child.exitcode == 0
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                    child.join(timeout=15)
        assert {row[0] for row in rows} == {0, 1}
        assert len({row[1] for row in rows}) == 1
        assert path.read_bytes() == expected


def _publication(directory, version, repeat, codec):
    """Real Snappy or LZ4 inner frames; the DE oracle decodes Snappy after 1 MiB outer Zstd chunks."""
    from miles_gpu_delta.utils.publication import PublicationWriter

    expected = {f"tensor-{i}": random.Random(i + version).randbytes(256 * repeat) for i in range(8)}
    writer = PublicationWriter(
        directory,
        "native-shared-stream",
        version - 1,
        version,
        "native-host-plan",
        codec,
        frame_bytes=(1 << 19) if version < 3 else (1 << 20),
    )
    try:
        for name, value in expected.items():
            if codec == "snappy-zstd":
                inner = snappy.compress(value)
            else:
                inner = lz4.block.compress(value, store_size=False)
            payload, outer_frames = bytearray(), []
            for offset in range(0, len(inner), 1 << 20) if codec == "snappy-zstd" else ():
                chunk = inner[offset : offset + (1 << 20)]
                payload.extend(bytes((-len(payload)) % 16))
                compressed = zstd.ZstdCompressor(write_checksum=True).compress(chunk)
                outer_frames.append(
                    dict(
                        encoded_offset=len(payload),
                        encoded_bytes=len(compressed),
                        decoded_offset=offset,
                        decoded_bytes=len(chunk),
                    )
                )
                payload.extend(compressed)
            payload = bytes(payload) if outer_frames else inner
            writer.add_encoded_tensor(
                name,
                [dict(encoded_offset=0, encoded_bytes=len(inner), decoded_offset=0, decoded_bytes=len(value))],
                payload,
                dict(encoded_bytes=len(payload), decoded_bytes=len(inner), frames=outer_frames),
                len(value),
                dict(dtype="U8", shape=[1, 1 << 20]),
            )
        expected["raw"] = b"unaligned-raw-target"
        writer.add_raw_xor_tensor("raw", expected["raw"], dict(dtype="U8", shape=[len(expected["raw"])]))
        descriptor = writer.finish()
    finally:
        writer.close()
    return Path(descriptor["manifest_path"]), descriptor["manifest_sha256"], expected


def _consumer(rank, engine, workers, publications, cache, barrier, output):
    import torch

    from miles_gpu_delta.utils import host as host
    from miles_gpu_delta.utils import host_worker as host_worker
    from miles_gpu_delta.utils import memory as memory
    from miles_gpu_delta.utils.codec import NvcompDecoder
    from miles_gpu_delta.utils.publication import CODECS

    os.environ["GPU_DELTA_HOST_CACHE_DIR"] = cache
    # Exercise the exact capacity-growth algorithm with small oracle tensors in this rank.
    # Production's coarser alignment is not a wire/codec requirement.
    host_worker._CAPACITY_ALIGNMENT = 1 << 20
    torch.cuda.set_device(rank % 2)
    device = torch.device("cuda", rank % 2)
    os.environ["GPU_DELTA_CPU_WORKERS"] = str(workers)
    identity = host.host_cache_id(engine)
    participants = [
        dict(
            engine_id=engine,
            rank_id=f"{engine}-original-{local}",
            host_cache_id=identity,
            pid=100 + local,
            tp_rank=local,
            dp_rank=0,
            pp_rank=0,
        )
        for local in range(2)
    ]
    arena = host.HostArena(engine, device.index, participants[rank % 2])
    stream = torch.cuda.Stream(device=device)
    records = []
    try:
        names = {f"tensor-{i}" for i in range(4 * (rank % 2), 4 * (rank % 2 + 1))} | {"raw"}
        for version, (path, digest, expected) in enumerate(publications, 1):
            metadata = dict(
                stream_id="native-shared-stream",
                base_stream_id=None if version == 1 else "native-shared-stream",
                session_id=f"update-{version}",
                base_version=version - 1,
                target_version=version,
                plan_digest="native-host-plan",
                validate_payload_hash=True,
                participants=participants,
            )
            barrier.wait(timeout=90)
            metrics = {}
            publication = arena.prepare_publication(
                metadata | dict(manifest_path=str(path), manifest_sha256=digest),
                metrics,
            )
            codec = publication.header["codec"]
            if version == 1:
                ordinals = {entry["name"]: i for i, entry in enumerate(publication.read_catalog()["tensors"])}
            selected = [ordinals[name] for name in sorted(names)]
            snapshot = arena.prepare_local(publication, selected, metrics)
            assert metrics["host_rank_staging_copy_bytes"] == int(
                publication.tensors["prepared_nbytes"][selected].sum()
            )
            source = arena.tensor
            frames, offsets, size = [], {}, 0
            for name in sorted(names):
                ordinal = ordinals[name]
                if name == "raw":
                    assert bytes(snapshot.get(ordinal)) == expected[name]
                    continue
                size = (size + 15) // 16 * 16
                offsets[name] = size
                row = publication.tensors[ordinal]
                assert row["frame_count"] == 1
                frame = publication.frames[:, row["frame_start"]]
                frames.append(
                    (
                        int(snapshot.offsets[ordinal] + frame[0]),
                        int(frame[1]),
                        int(frame[2]),
                        size + int(frame[3]),
                    )
                )
                size += len(expected[name])
            decoder = NvcompDecoder(device, CODECS[codec][0])
            table = np.asarray(frames, dtype=np.int64).T.copy()
            plan = decoder.prepare_batches(table, [len(frames)], source, stream)
            # DE writes only to hardware-decompression-capable outputs; bind_outputs does not recheck them.
            decoded = [memory.device_empty(size, dtype=torch.uint8, device=device) for _ in range(2)]
            stream.wait_stream(torch.cuda.current_stream(device))
            plans = plan.bind_outputs(decoded)
            with torch.cuda.stream(stream):
                plans[0].enqueue()
                complete = torch.cuda.Event()
                complete.record(stream)
            complete.synchronize()
            assert plans[0].statuses.tolist() == [0] * len(frames)
            assert plans[0].actual_sizes.tolist() == [frame[2] for frame in frames]
            host_copy = decoded[0].cpu()
            for name, offset in offsets.items():
                assert bytes(host_copy[offset : offset + len(expected[name])].numpy()) == expected[name]
            # Substitute the Miles all-original-engine-rank completion barrier with
            # an explicit two-process completion barrier in this isolated oracle.
            barrier.wait(timeout=90)
            snapshot.close(True)
            source = None
            assert arena.allocation is not None
            del plan, plans, decoded
            driver = arena.allocation.driver
            properties = memory._check(
                driver.cuMemGetAllocationPropertiesFromHandle(arena.allocation.handle),
                "native allocation properties",
            )
            granularity = memory._check(
                driver.cuMemGetAllocationGranularity(
                    properties,
                    driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                ),
                "native allocation granularity",
            )
            records.append(
                dict(
                    host_cache_id=identity,
                    mapping_pointer=arena.tensor.data_ptr(),
                    metrics=metrics,
                    allocation_granularity=granularity,
                )
            )
        stream.synchronize()
        arena.close()
        assert arena.allocation is None and arena.mapping is None
        assert arena.shared_allocation is None
        output.put(dict(rank=rank, engine_id=engine, updates=records, final_unmapped=True))
    finally:
        stream.synchronize()
        arena.close()


def test_two_engines_reuse_host_de_capacity_and_grow(monkeypatch):
    context = multiprocessing.get_context("spawn")
    # The producer reads its payload hash policy when each writer is constructed.
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "0")
    with tempfile.TemporaryDirectory(prefix="gpu-delta-native-", dir="/dev/shm") as directory:
        root = Path(directory)
        publications = []
        for version, repeat in enumerate((2048, 1024, 4096), 1):
            path, digest, expected = _publication(
                root / str(version), version, repeat, ("lz4", "snappy-zstd", "lz4")[version - 1]
            )
            publications.append((str(path), digest, expected))
        barriers, output = [context.Barrier(2), context.Barrier(2)], context.Queue()
        processes = [
            context.Process(
                target=_consumer,
                args=(
                    rank,
                    f"engine-{rank // 2}",
                    4,  # CPU workers per engine host
                    publications,
                    str(root / "cache"),
                    barriers[rank // 2],
                    output,
                ),
            )
            for rank in range(4)
        ]
        try:
            for process in processes:
                process.start()
            records = [output.get(timeout=240) for _ in processes]
            for process in processes:
                process.join(timeout=90)
                assert process.exitcode == 0
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=15)
        assert len({record["updates"][0]["host_cache_id"] for record in records}) == 2
        from miles_gpu_delta.utils import host_worker

        for record in records:
            a, b, c = record["updates"]
            with monkeypatch.context() as patched:
                patched.setattr(host_worker, "_CAPACITY_ALIGNMENT", 1 << 20)
                previous = None
                for row in (a, c):
                    expected, generation = host_worker.grown_capacity(
                        previous, row["metrics"]["host_rank_arena_bytes"]
                    )
                    granularity = row["allocation_granularity"]
                    expected = (expected + granularity - 1) // granularity * granularity
                    assert row["metrics"]["host_rank_capacity_bytes"] == expected
                    previous = {"generation": generation, "capacity": expected}
            assert a["mapping_pointer"] == b["mapping_pointer"]
            assert b["metrics"]["host_rank_mapping_reused"] == 1
            assert c["metrics"]["host_rank_allocation_calls"] == 1
            assert c["metrics"]["host_rank_capacity_bytes"] > a["metrics"]["host_rank_capacity_bytes"]
            assert [row["metrics"]["host_rank_capacity_generation"] for row in record["updates"]] == [1, 1, 2]
            assert all(
                row["metrics"]["host_rank_arena_bytes"] <= row["metrics"]["host_rank_capacity_bytes"]
                for row in record["updates"]
            )
            assert record["final_unmapped"]


def _shared_policy_publication(directory, version, raw_bytes_each):
    """Build a real ``lz4-zstd`` publication crossing production 64 MiB alignment and 1 MiB Zstd-direct threshold."""
    from miles_gpu_delta.utils.publication import PublicationWriter

    rng = np.random.default_rng(1000 + version)
    # 2 MiB outer-Zstd encoded tensor triggers _ZstdDirectPool (>= 1 MiB) on every publication.
    encoded_chunk = rng.integers(0, 256, 2 << 20, dtype=np.uint8).tobytes()
    inner_frames = [lz4.block.compress(encoded_chunk[i : i + (1 << 20)], store_size=False) for i in (0, 1 << 20)]
    inner_blob = bytearray()
    frame_meta = []
    for idx, frame in enumerate(inner_frames):
        inner_blob.extend(bytes((-len(inner_blob)) % 16))
        frame_meta.append(
            dict(
                encoded_offset=len(inner_blob),
                encoded_bytes=len(frame),
                decoded_offset=idx << 20,
                decoded_bytes=1 << 20,
            )
        )
        inner_blob.extend(frame)
    inner_bytes = bytes(inner_blob)
    compressor = zstd.ZstdCompressor(level=1, write_checksum=True)
    outer_payload = bytearray()
    outer_frames = []
    for offset in range(0, len(inner_bytes), 1 << 20):
        chunk = inner_bytes[offset : offset + (1 << 20)]
        outer_payload.extend(bytes((-len(outer_payload)) % 16))
        compressed = compressor.compress(chunk)
        outer_frames.append(
            dict(
                encoded_offset=len(outer_payload),
                encoded_bytes=len(compressed),
                decoded_offset=offset,
                decoded_bytes=len(chunk),
            )
        )
        outer_payload.extend(compressed)

    writer = PublicationWriter(
        directory,
        "shared-policy-stream",
        version - 1,
        version,
        "shared-policy-plan",
        "lz4-zstd",
        frame_bytes=1 << 20,
    )
    expected = {"zstd-matrix": inner_bytes}
    try:
        writer.add_encoded_tensor(
            "zstd-matrix",
            frame_meta,
            bytes(outer_payload),
            dict(encoded_bytes=len(outer_payload), decoded_bytes=len(inner_bytes), frames=outer_frames),
            len(encoded_chunk),
            dict(dtype="U8", shape=[2, 1 << 20]),
        )
        for idx in range(8):
            raw = rng.integers(0, 256, raw_bytes_each, dtype=np.uint8).tobytes()
            name = f"raw-{idx}"
            expected[name] = raw
            writer.add_raw_xor_tensor(name, raw, dict(dtype="U8", shape=[raw_bytes_each]))
        descriptor = writer.finish()
    finally:
        writer.close()
    return Path(descriptor["manifest_path"]), descriptor["manifest_sha256"], expected


def _shared_policy_consumer(rank, publications, cache, barrier, output):
    import torch

    from miles_gpu_delta.utils import host as host

    os.environ["GPU_DELTA_HOST_CACHE_DIR"] = cache
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    os.environ["GPU_DELTA_CPU_WORKERS"] = "2"
    engine = "shared-policy-engine"
    identity = host.host_cache_id(engine)
    participants = [
        dict(
            engine_id=engine,
            rank_id=f"{engine}-original-{local}",
            host_cache_id=identity,
            pid=200 + local,
            tp_rank=local,
            dp_rank=0,
            pp_rank=0,
        )
        for local in range(2)
    ]
    arena = host.HostArena(engine, device.index, participants[rank])
    stream = torch.cuda.Stream(device=device)
    records = []
    try:
        names = ["zstd-matrix"] + [f"raw-{i}" for i in range(4 * rank, 4 * (rank + 1))]
        for version, (path, digest, expected) in enumerate(publications, 1):
            request = dict(
                stream_id="shared-policy-stream",
                base_stream_id=None if version == 1 else "shared-policy-stream",
                session_id=f"update-{version}",
                base_version=version - 1,
                target_version=version,
                plan_digest="shared-policy-plan",
                validate_payload_hash=True,
                participants=participants,
                manifest_path=str(path),
                manifest_sha256=digest,
            )
            barrier.wait(timeout=90)
            metrics = {}
            publication = arena.prepare_publication(request, metrics)
            if version == 1:
                ordinals = {entry["name"]: i for i, entry in enumerate(publication.read_catalog()["tensors"])}
            selected = [ordinals[name] for name in names]
            snapshot = arena.prepare_local(publication, selected, metrics, hardware=False)
            assert arena.shared_allocation is not None and arena.shared_allocation.registered
            assert arena.tensor.is_pinned()
            # Exercise real async CUDA H2D copy from the shared pinned tmpfs arena on every step.
            for name in names:
                ordinal = ordinals[name]
                start = int(snapshot.offsets[ordinal])
                length = int(publication.tensors["prepared_nbytes"][ordinal])
                with torch.cuda.stream(stream):
                    gpu_copy = arena.tensor[start : start + length].to(device, non_blocking=True)
                stream.synchronize()
                assert bytes(gpu_copy.cpu().numpy()) == expected[name]
            barrier.wait(timeout=90)
            prepared_meta = publication.index["prepared"]
            snapshot.close(True)
            records.append(
                dict(
                    version=version,
                    file=prepared_meta["file"],
                    ino=prepared_meta["identity"][1],
                    capacity=prepared_meta["capacity"],
                    generation=prepared_meta["generation"],
                    alloc_bytes=metrics["host_prepared_cache_allocation_bytes"],
                    alloc_calls=metrics["host_prepared_cache_allocation_calls"],
                    rank_reused=metrics["host_rank_mapping_reused"],
                )
            )
        arena.close()
        output.put(dict(rank=rank, records=records))
    finally:
        stream.synchronize()
        arena.close()


def test_shared_prepared_grows_in_place_and_shrinks_across_cuda_ranks(monkeypatch):
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    context = multiprocessing.get_context("spawn")
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "0")
    with tempfile.TemporaryDirectory(prefix="gpu-delta-shared-policy-", dir="/dev/shm") as directory:
        root = Path(directory)
        # Exercises real 64 MiB production alignment & forked _ZstdDirectPool helpers:
        # v1: ~98 MiB -> 128 MiB cold (1.125x); v2: ~106 MiB (+8%, fits cold headroom);
        # v3: ~178 MiB -> 256 MiB (extends same prepared-1.bin inode in place, +128 MiB delta);
        # v4..v7: ~34 MiB (<= 256 // 4 = 64 MiB) -> shrinks to fresh 64 MiB prepared-3.bin on v7.
        raw_sizes = (12 << 20, 13 << 20, 22 << 20, 4 << 20, 4 << 20, 4 << 20, 4 << 20)
        publications = []
        for version, raw_bytes in enumerate(raw_sizes, 1):
            path, digest, expected = _shared_policy_publication(root / str(version), version, raw_bytes)
            publications.append((str(path), digest, expected))
        barrier, output = context.Barrier(2), context.Queue()
        processes = [
            context.Process(
                target=_shared_policy_consumer,
                args=(rank, publications, str(root / "cache"), barrier, output),
            )
            for rank in range(2)
        ]
        try:
            for process in processes:
                process.start()
            results = sorted((output.get(timeout=240) for _ in processes), key=lambda item: item["rank"])
            for process in processes:
                process.join(timeout=90)
                assert process.exitcode == 0
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=15)

        owner_rows = results[0]["records"]
        peer_rows = results[1]["records"]
        # v1 -> v2: small drift reuses cold allocation without reallocation or re-pinning.
        assert owner_rows[1]["generation"] == owner_rows[0]["generation"] == 1
        assert owner_rows[1]["alloc_calls"] == 0 and owner_rows[1]["rank_reused"] == 1
        assert peer_rows[1]["rank_reused"] == 1
        # v3: growth extends the exact same tmpfs inode in place and allocates only incremental bytes.
        assert owner_rows[2]["generation"] == 2
        assert owner_rows[2]["file"] == owner_rows[0]["file"]
        assert owner_rows[2]["ino"] == owner_rows[0]["ino"]
        assert owner_rows[2]["capacity"] > owner_rows[0]["capacity"]
        assert owner_rows[2]["alloc_bytes"] == owner_rows[2]["capacity"] - owner_rows[0]["capacity"]
        # v4..v6: stay at generation 2 during hysteresis window; v7 shrinks to a fresh smaller inode.
        assert [row["generation"] for row in owner_rows[3:6]] == [2, 2, 2]
        assert owner_rows[6]["generation"] == 3
        assert owner_rows[6]["capacity"] < owner_rows[2]["capacity"]
        assert owner_rows[6]["file"] != owner_rows[2]["file"]
        assert owner_rows[6]["ino"] != owner_rows[2]["ino"]
        assert [row["generation"] for row in peer_rows] == [1, 1, 2, 2, 2, 2, 3]
