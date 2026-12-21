"""Typed CUDA host-allocation admission and cleanup mocks."""

import ctypes
import mmap
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from miles_gpu_delta.utils import memory as memory


@pytest.mark.parametrize("pin,registration_failure", [(False, False), (True, False), (True, True)])
def test_shared_host_registration_owns_mapping_until_close(monkeypatch, pin, registration_failure):
    mapping = mmap.mmap(-1, 4096)
    calls = []
    contexts = [13]

    def register(address, size, flags):
        assert size == len(mapping) and flags == 0
        calls.append(("register", address))
        return (int(registration_failure),)

    def unregister(address):
        assert not mapping.closed and contexts[-1] == 13
        calls.append(("unregister", address))
        return (0,)

    def push(context):
        contexts.append(context)
        calls.append(("push", context))
        return (0,)

    def pop():
        context = contexts.pop()
        calls.append(("pop", context))
        return 0, context

    monkeypatch.setattr(
        memory,
        "_driver",
        lambda: SimpleNamespace(
            cuMemHostRegister=register,
            cuMemHostUnregister=unregister,
            cuCtxGetCurrent=lambda: (0, contexts[-1]),
            cuCtxPushCurrent=push,
            cuCtxPopCurrent=pop,
        ),
    )
    allocation = memory.HostMapping(mapping)
    assert not allocation.registered
    if registration_failure:
        with pytest.raises(RuntimeError, match="cuMemHostRegister"):
            allocation.pin()
        assert not allocation.registered
        allocation.close()
        assert len(calls) == 1
    else:
        allocation.view[:4] = b"test"
        escaped = allocation.view[:4]
        if pin:
            allocation.pin()
            allocation.pin()  # Reusing a warm mapping must not register again.
            assert allocation.registered
            assert ctypes.string_at(allocation.address, 4) == b"test"
        assert allocation.mapping is mapping and bytes(escaped) == b"test"
        assert mapping[:4] == b"test"
        assert allocation.capacity == 4096
        contexts[-1] = 29  # Explicit clear can run on a different caller thread.
        allocation.close()
        allocation.close()
        assert contexts == [29]
        assert allocation.mapping is None and allocation.view is None
        assert bytes(escaped) == b"test"
        escaped.release()
        assert calls == (
            [
                ("register", allocation.address),
                ("push", 13),
                ("unregister", allocation.address),
                ("pop", 13),
            ]
            if pin
            else []
        )
    assert not mapping.closed  # This local owner outlives the allocation wrapper.
    mapping.close()
    assert mapping.closed


class Driver:
    CUdevice_attribute = SimpleNamespace(
        CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED=141,
        CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID=134,
    )
    CUpointer_attribute = SimpleNamespace(CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE=21)
    CUmemAllocationType = SimpleNamespace(CU_MEM_ALLOCATION_TYPE_PINNED=1)
    CUmemAllocationHandleType = SimpleNamespace(CU_MEM_HANDLE_TYPE_NONE=0)
    CUmemLocationType = SimpleNamespace(CU_MEM_LOCATION_TYPE_HOST_NUMA=3, CU_MEM_LOCATION_TYPE_DEVICE=1)
    CUmemAllocationGranularity_flags = SimpleNamespace(CU_MEM_ALLOC_GRANULARITY_MINIMUM=0)
    CUmemAccess_flags = SimpleNamespace(CU_MEM_ACCESS_FLAGS_PROT_READWRITE=3, CU_MEM_ACCESS_FLAGS_PROT_READ=1)
    CU_MEM_CREATE_USAGE_HW_DECOMPRESS = 2

    def __init__(self, failure=None):
        self.calls = []
        self.backing = ctypes.create_string_buffer(8192)
        self.failure = failure

    @staticmethod
    def CUmemAllocationProp():
        return SimpleNamespace(location=SimpleNamespace(), allocFlags=SimpleNamespace())

    @staticmethod
    def CUmemAccessDesc():
        return SimpleNamespace(location=SimpleNamespace())

    def cuDeviceGetAttribute(self, attribute, device):
        assert attribute in (141, 134) and device == 2
        return 0, 1 if attribute == 141 else 7

    def cuMemGetAllocationGranularity(self, properties, mode):
        assert mode == 0
        assert (
            properties.type,
            properties.requestedHandleTypes,
            properties.location.type,
        ) == (
            1,
            0,
            3,
        )
        assert properties.location.id == 7 and properties.allocFlags.usage == 2
        return 0, 4096

    def cuMemCreate(self, size, properties, flags):
        assert size == 8192 and flags == 0
        self.calls.append("create")
        return 0, 11

    def cuMemAddressReserve(self, size, alignment, hint, flags):
        assert (size, alignment, hint, flags) == (8192, 0, 0, 0)
        self.calls.append("reserve")
        return 0, ctypes.addressof(self.backing)

    def cuMemMap(self, address, size, offset, handle, flags):
        self.calls.append("map")
        return (1 if self.failure == "map" else 0,)

    def cuMemSetAccess(self, address, size, descriptors, count):
        assert count == 2
        assert [(x.location.type, x.location.id, x.flags) for x in descriptors] == [
            (3, 0, 3),
            (1, 2, 1),
        ]
        self.calls.append("access")
        return (0,)

    def cuPointerGetAttribute(self, output, attribute, address):
        # The mapped pointer, not the creation request, must admit HW-DE support.
        assert attribute == 21 and address == ctypes.addressof(self.backing)
        self.calls.append("capability")
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint))[0] = self.failure != "capability"
        return 0

    def cuMemUnmap(self, address, size):
        self.calls.append("unmap")
        return (0,)

    def cuMemAddressFree(self, address, size):
        self.calls.append("free_address")
        return (0,)

    def cuMemRelease(self, handle):
        self.calls.append("release")
        return (0,)


@pytest.mark.parametrize("failure", [None, "map", "capability"])
def test_original_host_vmm_admission_and_cleanup(monkeypatch, failure):
    driver = Driver(failure)
    # Stand in for the ctypes driver symbol: CPU tests never load libcuda.
    monkeypatch.setattr(memory, "_pointer_attribute_query", lambda: driver.cuPointerGetAttribute)
    with patch.object(memory, "_driver", return_value=driver):
        if failure:
            error = "cuMemMap" if failure == "map" else "not hardware-decompression capable"
            with pytest.raises(RuntimeError, match=error):
                memory.HostAllocation(4097, 2)
        else:
            allocation = memory.HostAllocation(4097, 2)
            assert allocation.capacity == 8192
            allocation.view[:4] = b"test"
            assert bytes(driver.backing[:4]) == b"test"
            allocation.close()
            allocation.close()
    expected = ["create", "reserve", "map"]
    if failure != "map":
        expected += ["access", "capability", "unmap"]
    assert driver.calls == expected + ["free_address", "release"]


def test_cuda_driver_initialization_is_cached_and_checks_status(monkeypatch):
    calls = []
    driver = SimpleNamespace(cuInit=lambda flags: (calls.append(flags) or 0,))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    memory._driver.cache_clear()
    try:
        assert memory._driver() is driver
        assert memory._driver() is driver
        assert calls == [0]
        memory._driver.cache_clear()
        driver.cuInit = lambda flags: (1,)
        with pytest.raises(RuntimeError, match="cuInit failed"):
            memory._driver()
        assert memory._driver.cache_info().currsize == 0
    finally:
        memory._driver.cache_clear()


@pytest.mark.parametrize("status,capable", [(0, 1), (0, 0), (1, 1)])
def test_de_capability_uses_the_cached_driver_symbol_abi(monkeypatch, status, capable):
    calls, libraries = [], []

    def query(output, attribute, pointer):
        calls.append((attribute, pointer))
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint))[0] = capable
        return status

    def load(name):
        libraries.append(name)
        return SimpleNamespace(cuPointerGetAttribute=query)

    monkeypatch.setattr(memory, "_driver", Driver)
    monkeypatch.setattr(memory.ctypes, "CDLL", load)
    memory._pointer_attribute_query.cache_clear()
    try:
        for _ in range(2):
            if status or not capable:
                with pytest.raises(RuntimeError, match="CUDA 1" if status else "not hardware-decompression capable"):
                    memory.require_de_capable(0x123456780000)
            else:
                memory.require_de_capable(0x123456780000)
    finally:
        memory._pointer_attribute_query.cache_clear()
    assert calls == [(21, 0x123456780000)] * 2
    # A fake symbol never enforces argtypes: (void *value, int attribute, uint64 CUdeviceptr) -> CUresult.
    assert libraries == ["libcuda.so.1"]
    assert query.argtypes == [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    assert query.restype is ctypes.c_int


class DeviceDriver:
    def __init__(self, events, context=13, device=2):
        self.events, self.context, self.device = events, context, device

    def cuCtxGetCurrent(self):
        return 0, self.context

    def cuCtxGetDevice(self):
        return 0, self.device

    def cuMemAlloc(self, size):
        self.events.append(("alloc", size))
        return 0, 4096

    def cuCtxPushCurrent(self, context):
        self.events.append(("push", context))
        return (0,)

    def cuMemFree(self, address):
        self.events.append(("free", address))
        return (0,)

    def cuCtxPopCurrent(self):
        self.events.append("pop")
        return 0, self.context


def test_device_owner_fences_both_streams_and_restores_context(monkeypatch):
    import torch

    events = []
    driver = DeviceDriver(events)
    stream = SimpleNamespace(cuda_stream=5, synchronize=lambda: events.append("producer"))
    monkeypatch.setattr(memory, "_driver", lambda: driver)
    monkeypatch.setattr(memory, "require_de_capable", lambda p: events.append(("admit", p)))
    owner = memory._DeviceAllocation(123, torch.device("cuda:2"), stream)
    assert owner.__cuda_array_interface__ == {
        "shape": (123,),
        "typestr": "|u1",
        "data": (4096, False),
        "version": 3,
    }
    tensor = SimpleNamespace(untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 4096))
    reader = SimpleNamespace(
        device=torch.device("cuda:2"),
        cuda_stream=6,
        synchronize=lambda: events.append("reader"),
    )
    memory.record_device_stream(tensor, reader)
    memory.record_device_stream(tensor, reader)
    owner._release()
    owner._release()
    assert events == [
        ("alloc", 123),
        ("admit", 4096),
        ("push", 13),
        "producer",
        "reader",
        ("free", 4096),
        "pop",
    ]
    assert owner.address == 0


@pytest.mark.parametrize(
    "context,device,error",
    [(0, 2, "current context"), (13, 1, "context/device mismatch")],
)
def test_device_owner_rejects_wrong_context_before_allocation(monkeypatch, context, device, error):
    import torch

    events = []
    monkeypatch.setattr(memory, "_driver", lambda: DeviceDriver(events, context, device))
    with pytest.raises(RuntimeError, match=error):
        memory._DeviceAllocation(123, torch.device("cuda:2"), SimpleNamespace(cuda_stream=5))
    assert events == []


def test_device_owner_admission_failure_frees_and_failed_fence_never_frees(monkeypatch):
    import torch

    events = []
    monkeypatch.setattr(memory, "_driver", lambda: DeviceDriver(events))
    stream = SimpleNamespace(cuda_stream=5, synchronize=lambda: events.append("fence"))

    def reject(pointer):
        raise RuntimeError("not DE capable")

    monkeypatch.setattr(memory, "require_de_capable", reject)
    with pytest.raises(RuntimeError, match="not DE capable"):
        memory._DeviceAllocation(123, torch.device("cuda:2"), stream)
    assert events == [("alloc", 123), ("push", 13), "fence", ("free", 4096), "pop"]
    events.clear()
    monkeypatch.setattr(memory, "require_de_capable", lambda _: None)
    owner = memory._DeviceAllocation(123, torch.device("cuda:2"), stream)

    def failed_fence():
        events.append("failed fence")
        raise RuntimeError("stream incomplete")

    stream.synchronize = failed_fence
    with pytest.raises(RuntimeError, match="stream incomplete"):
        owner._release()
    owner._release()  # No uncertain cleanup retry or premature free.
    assert events == [("alloc", 123), ("push", 13), "failed fence", "pop"]


def test_device_empty_validates_shape_dtype_device_and_handles_zero(monkeypatch):
    import torch

    monkeypatch.setattr(memory, "_driver", lambda: pytest.fail("driver called"))
    for shape, dtype, device, message in [
        ((1,), torch.uint8, "cpu", "explicit CUDA"),
        ((1,), torch.uint8, "cuda", "explicit CUDA"),
        ((-1,), torch.uint8, "cuda:0", "nonnegative"),
        ((1,), torch.float32, "cuda:0", "dtype"),
    ]:
        with pytest.raises(ValueError, match=message):
            memory.device_empty(shape, dtype=dtype, device=device)
    sentinel = object()
    calls = []
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: calls.append((shape, kw)) or sentinel)
    assert memory.device_empty((0, 4), dtype=torch.int64, device="cuda:0") is sentinel
    assert calls == [((0, 4), {"dtype": torch.int64, "device": torch.device("cuda:0")})]


@pytest.mark.parametrize("pin,registration_failure", [(False, False), (True, False), (True, True)])
def test_pinned_host_slab_registration_in_place_unpin_and_close(monkeypatch, pin, registration_failure):
    import torch

    from miles_gpu_delta.utils import transfer

    calls = []
    contexts = [17]

    def register(address, size, flags):
        assert flags == 0 and size >= 4096 and size % mmap.PAGESIZE == 0
        calls.append(("register", address, size))
        return (int(registration_failure),)

    def unregister(address):
        assert contexts[-1] == 17
        calls.append(("unregister", address))
        return (0,)

    def push(context):
        contexts.append(context)
        calls.append(("push", context))
        return (0,)

    def pop():
        context = contexts.pop()
        calls.append(("pop", context))
        return 0, context

    monkeypatch.setattr(
        memory,
        "_driver",
        lambda: SimpleNamespace(
            cuMemHostRegister=register,
            cuMemHostUnregister=unregister,
            cuCtxGetCurrent=lambda: (0, contexts[-1]),
            cuCtxPushCurrent=push,
            cuCtxPopCurrent=pop,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _: memory.contextlib.nullcontext())
    monkeypatch.setattr(transfer, "preferred_device_numa", lambda _: memory.contextlib.nullcontext())

    with pytest.raises(ValueError, match="nonnegative"):
        memory.PinnedHostSlab(-1)

    empty = memory.PinnedHostSlab(0, device_index=0, pin=pin)
    assert empty.capacity == 0 and empty.tensor.numel() == 0 and not empty.registered
    empty.unpin()
    empty.close()

    if registration_failure:
        with pytest.raises(RuntimeError, match="cuMemHostRegister"):
            memory.PinnedHostSlab(5000, device_index=0, pin=True)
        assert len(calls) == 1 and calls[0][0] == "register"
        return

    slab = memory.PinnedHostSlab(5000, device_index=0, pin=pin)
    assert slab.nbytes == 5000 and slab.capacity >= 5000 and slab.capacity % mmap.PAGESIZE == 0
    assert slab.registered is pin
    slab.tensor[:4].copy_(torch.tensor([11, 22, 33, 44], dtype=torch.uint8))
    escaped = slab.tensor[:4]

    contexts[-1] = 31  # Unpin may run from another thread.
    slab.unpin()
    slab.unpin()  # Idempotent.
    assert not slab.registered and contexts == [31]
    # Unpinning in place preserves exact bytes without copying.
    assert slab.tensor[:4].tolist() == [11, 22, 33, 44]
    assert escaped.tolist() == [11, 22, 33, 44]

    # Escaped view prevents immediate BufferError failure on close and stays readable.
    slab.close()
    assert slab.tensor is None and slab._mapping is None
    assert escaped.tolist() == [11, 22, 33, 44]
    del escaped

    expected = [("register", slab.address, slab.capacity), ("push", 17), ("unregister", slab.address), ("pop", 17)]
    assert calls == (expected if pin else [])


def test_chunked_pinned_slab_and_pinned_byte_buffer_shrink(monkeypatch):
    import torch

    from miles_gpu_delta.utils import transfer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    chunked = memory.ChunkedPinnedSlab(chunk_bytes=64, pin=False, align=16)
    a = chunked.alloc(10)
    b = chunked.alloc(20)
    c = chunked.alloc(100)  # Exceeds chunk_bytes -> dedicated chunk.
    z = chunked.alloc(0)
    assert a.numel() == 10 and b.numel() == 20 and c.numel() == 100 and z.numel() == 0
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    assert (b.data_ptr() - a.data_ptr()) == 16
    assert c.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
    assert len(chunked._slabs) == 2
    a.fill_(7)
    b.fill_(9)
    assert a.tolist() == [7] * 10 and b.tolist() == [9] * 20
    chunked.unpin()
    chunked.close()
    assert chunked._slabs == []

    buf = transfer.PinnedByteBuffer(align_bytes=4096, shrink_min_bytes=16384, shrink_after=2)
    big = buf.view(32768)
    assert buf.capacity == 32768 and big.numel() == 32768
    del big
    # First small use does not shrink yet (avoids thrashing on a one-off small step).
    small1 = buf.view(4096)
    assert buf.capacity == 32768 and small1.numel() == 4096
    del small1
    # Second consecutive small use <= capacity // 4 shrinks down with 2x headroom.
    small2 = buf.view(4096)
    assert buf.capacity == 8192 and small2.numel() == 4096
    del small2
    buf.clear()
    assert buf.capacity == 0
