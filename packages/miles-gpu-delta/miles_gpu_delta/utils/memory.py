"""CUDA-only host registration and hardware-decompression device allocations.

Prepared input shares a tmpfs mapping. CUDA decoders register it for H2D copies;
DE decoders copy local spans into their original rank-private capable arenas.
Device buffers use cuMemAlloc directly, without changing PyTorch's allocator.
"""

import contextlib
import ctypes
import logging
import math
import mmap
import sys
import weakref
from functools import cache

logger = logging.getLogger(__name__)
_device_owners = weakref.WeakValueDictionary()
_MADV_HUGEPAGE = 14
_HUGEPAGE_THRESHOLD = 2 << 20


@cache
def _driver():
    from cuda.bindings import driver

    _check(driver.cuInit(0), "cuInit")
    return driver


def _check(result, operation):
    code = result[0]
    if code:
        raise RuntimeError(f"GPU-delta CUDA driver {operation} failed: CUDA {code}")
    return result[1] if len(result) > 1 else None


@cache
def _pointer_attribute_query():
    # Some cuda-bindings releases (13.3.1) export this attribute but reject it in
    # their typed result dispatcher, so query the driver API directly. CUdeviceptr
    # is uint64; IS_HW_DECOMPRESS_CAPABLE writes an unsigned-int boolean.
    query = ctypes.CDLL("libcuda.so.1").cuPointerGetAttribute
    query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    query.restype = ctypes.c_int
    return query


def require_de_capable(pointer):
    attribute = _driver().CUpointer_attribute.CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE
    capable = ctypes.c_uint(0)
    status = _pointer_attribute_query()(ctypes.byref(capable), int(attribute), int(pointer))
    if not _check((status, capable.value), "IS_HW_DECOMPRESS_CAPABLE"):
        raise RuntimeError("GPU-delta pointer is not hardware-decompression capable")


class _DeviceAllocation:
    """Foreign tensor storage owns this object, including through escaped views.

    Never retain the wrapping tensor here or free while a tensor alias survives.
    Finalization drains recorded streams even on partial-construction failures;
    the normal receiver path already joins them before dropping its leases.
    """

    def __init__(self, size, device, stream):
        self.address = 0
        self.release_attempted = False
        self.device = device
        self.driver = driver = _driver()
        self.streams = {stream.cuda_stream: stream}
        self.context = _check(driver.cuCtxGetCurrent(), "cuCtxGetCurrent")
        if not int(self.context):
            raise RuntimeError("GPU-delta device allocation requires a current context")
        if int(_check(driver.cuCtxGetDevice(), "cuCtxGetDevice")) != device.index:
            raise RuntimeError("GPU-delta device allocation context/device mismatch")
        self.size = size
        self.address = int(_check(driver.cuMemAlloc(size), "cuMemAlloc"))
        try:
            require_de_capable(self.address)
        except BaseException:
            self._release()
            raise
        _device_owners[self.address] = self

    @property
    def __cuda_array_interface__(self):
        # Newly allocated bytes have no producer work. PyTorch's CAI importer
        # retains this owner in the storage deleter; stream safety is explicit.
        return {
            "shape": (self.size,),
            "typestr": "|u1",
            "data": (self.address, False),
            "version": 3,
        }

    def _release(self):
        if not self.address or self.release_attempted:
            return
        # Cleanup failure is retained as a leak rather than an uncertain retry.
        self.release_attempted = True
        driver = self.driver
        _check(driver.cuCtxPushCurrent(self.context), "cuCtxPushCurrent")
        try:
            for stream in self.streams.values():
                stream.synchronize()
            _check(driver.cuMemFree(self.address), "cuMemFree")
            self.address = 0
        finally:
            _check(driver.cuCtxPopCurrent(), "cuCtxPopCurrent")

    def __del__(self):
        try:
            self._release()
        except Exception:
            # A failed fence/free must never trigger replay of a committed XOR.
            # Do not force-free a buffer whose stream completion is uncertain.
            logger.exception("GPU-delta device allocation cleanup failed")


def device_empty(shape, dtype, device):
    """Allocate only a DE-facing tensor outside the global Torch allocator."""
    import torch

    device = torch.device(device)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if device.type != "cuda" or device.index is None:
        raise ValueError("GPU-delta device allocation requires an explicit CUDA device")
    if any(not isinstance(size, int) or size < 0 for size in shape):
        raise ValueError("GPU-delta device allocation requires nonnegative dimensions")
    if dtype not in (torch.uint8, torch.int32, torch.int64):
        raise ValueError("Unsupported GPU-delta device allocation dtype")
    size = math.prod(shape) * dtype.itemsize
    if not size:
        # cuMemAlloc(0) is invalid. Empty tensors have no DE-addressable storage.
        return torch.empty(shape, dtype=dtype, device=device)
    with torch.cuda.device(device):
        # Establish the existing PyTorch primary context; create no new context.
        stream = torch.cuda.current_stream(device)
        owner = _DeviceAllocation(size, device, stream)
        value = torch.as_tensor(owner, dtype=torch.uint8, device=device)
        if value.data_ptr() != owner.address or value.device != device:
            raise RuntimeError("GPU-delta CUDA array import must preserve storage")
        return value.view(dtype).reshape(shape)


def record_device_stream(tensor, stream):
    """Record foreign-storage readers; Tensor.record_stream only covers Torch pools."""
    owner = _device_owners.get(tensor.untyped_storage().data_ptr())
    if owner is not None:
        if stream.device != owner.device:
            raise ValueError("GPU-delta allocation consumer stream/device mismatch")
        owner.streams[stream.cuda_stream] = stream


class HostMapping:
    """Own an engine-shared mapping; ``pin`` registers it for CUDA H2D reads.

    The caller drains CPU tasks and H2D readers before closing or replacing the
    mapping. Registration persists across publications that fit this capacity.
    """

    def __init__(self, mapping):
        self.mapping = mapping
        self.capacity = len(mapping)
        self.view = memoryview(mapping)
        self.registered = False

    def pin(self):
        """Register the existing CPU mapping once, without replacing its views."""
        if not self.registered:
            self.driver = driver = _driver()
            self.context = _check(driver.cuCtxGetCurrent(), "cuCtxGetCurrent")
            self.address = ctypes.addressof(ctypes.c_ubyte.from_buffer(self.mapping))
            _check(
                driver.cuMemHostRegister(self.address, self.capacity, 0),
                "cuMemHostRegister",
            )
            self.registered = True

    def close(self):
        if self.registered:
            driver = self.driver
            # Clear may run on another thread; the model owns this context.
            _check(driver.cuCtxPushCurrent(self.context), "cuCtxPushCurrent")
            try:
                _check(driver.cuMemHostUnregister(self.address), "cuMemHostUnregister")
                self.registered = False
            finally:
                _check(driver.cuCtxPopCurrent(), "cuCtxPopCurrent")
        if self.view is not None:
            self.view.release()
            self.view = None
        # A drained worker's exception traceback can still retain a byte view.
        # Let its final reference close the mmap rather than invalidating that
        # lease or failing cleanup with BufferError from outstanding exports.
        self.mapping = None


class HostAllocation:
    """One rank's original mapping; close after CPU tasks and GPU readers drain."""

    def __init__(self, capacity, device):
        self.driver = driver = _driver()
        self.handle = self.address = 0
        self.capacity = capacity
        self.mapped = False
        self.view = None
        try:
            supported = _check(
                driver.cuDeviceGetAttribute(
                    driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                    device,
                ),
                "HOST_NUMA_VMM_SUPPORTED",
            )
            if not supported:
                raise RuntimeError("GPU-delta requires CUDA HOST_NUMA VMM support")
            numa = _check(
                driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device),
                "HOST_NUMA_ID",
            )
            properties = driver.CUmemAllocationProp()
            properties.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            properties.requestedHandleTypes = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
            properties.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
            properties.location.id = max(0, numa)
            properties.allocFlags.usage = driver.CU_MEM_CREATE_USAGE_HW_DECOMPRESS
            granularity = _check(
                driver.cuMemGetAllocationGranularity(
                    properties,
                    driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                ),
                "cuMemGetAllocationGranularity",
            )
            self.capacity = (capacity + granularity - 1) // granularity * granularity
            self.handle = _check(driver.cuMemCreate(self.capacity, properties, 0), "cuMemCreate")
            self.address = _check(
                driver.cuMemAddressReserve(self.capacity, 0, 0, 0),
                "cuMemAddressReserve",
            )
            _check(
                driver.cuMemMap(self.address, self.capacity, 0, self.handle, 0),
                "cuMemMap",
            )
            self.mapped = True
            host_access = driver.CUmemAccessDesc()
            host_access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
            host_access.location.id = 0  # Ignored for host access.
            host_access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            device_access = driver.CUmemAccessDesc()
            device_access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            device_access.location.id = device
            device_access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
            _check(
                driver.cuMemSetAccess(self.address, self.capacity, [host_access, device_access], 2),
                "cuMemSetAccess",
            )
            require_de_capable(self.address)
            self.view = memoryview((ctypes.c_ubyte * self.capacity).from_address(int(self.address))).cast("B")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.view is not None:
            self.view.release()
            self.view = None
        if self.mapped:
            _check(self.driver.cuMemUnmap(self.address, self.capacity), "cuMemUnmap")
            self.mapped = False
        if int(self.address):
            _check(
                self.driver.cuMemAddressFree(self.address, self.capacity),
                "cuMemAddressFree",
            )
            self.address = 0
        if int(self.handle):
            _check(self.driver.cuMemRelease(self.handle), "cuMemRelease")
            self.handle = 0


class PinnedHostSlab:
    """Exact-sized anonymous host mapping with optional CUDA pinning and in-place unpinning.

    Unlike ``torch.empty(..., pin_memory=True)``, allocations avoid PyTorch's
    ``CachingHostAllocator`` power-of-2 size rounding and permanent cache retention:
    ``unpin()`` deregisters pages in place without copying bytes, and ``close()``
    returns RSS directly to the OS once external views are released.
    """

    def __init__(self, nbytes: int, device_index: int | None = None, pin: bool = True):
        import torch

        if nbytes < 0:
            raise ValueError("GPU-delta host slab size must be nonnegative")
        self.nbytes = nbytes
        self.capacity = 0
        self.address = 0
        self.registered = False
        self.driver = None
        self.context = None
        self._mapping = None
        if not nbytes:
            self.tensor = torch.empty(0, dtype=torch.uint8, device="cpu")
            return
        page = mmap.PAGESIZE
        capacity = (nbytes + page - 1) // page * page
        mapping = mmap.mmap(-1, capacity, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
        self.capacity = capacity
        self._mapping = mapping
        try:
            if sys.platform == "linux" and capacity >= _HUGEPAGE_THRESHOLD:
                with contextlib.suppress(OSError, AttributeError):
                    mapping.madvise(_MADV_HUGEPAGE)
            # Pass a memoryview so PyTorch's storage deleter holds an active PEP 3118 export
            # on the mmap: close() can never unmap memory while any tensor view still survives.
            self.tensor = torch.frombuffer(memoryview(mapping), dtype=torch.uint8)[:nbytes]
            self.address = self.tensor.data_ptr()
            if pin and torch.cuda.is_available():
                from miles_gpu_delta.utils.transfer import preferred_device_numa

                dev = torch.cuda.current_device() if device_index is None else device_index
                with torch.cuda.device(dev):
                    driver = _driver()
                    context = _check(driver.cuCtxGetCurrent(), "cuCtxGetCurrent")
                    if not int(context):
                        torch.cuda._lazy_init()
                        torch.cuda.set_device(dev)
                        context = _check(driver.cuCtxGetCurrent(), "cuCtxGetCurrent")
                    if not int(context):
                        torch.empty(0, dtype=torch.uint8, device=torch.device("cuda", dev))
                        context = _check(driver.cuCtxGetCurrent(), "cuCtxGetCurrent")
                    with preferred_device_numa(dev):
                        _check(driver.cuMemHostRegister(self.address, capacity, 0), "cuMemHostRegister")
                    self.driver = driver
                    self.context = context
                    self.registered = True
        except BaseException:
            self.close()
            raise

    def unpin(self) -> None:
        """Deregister host pages from CUDA in place, keeping bytes readable in pageable RAM."""
        if not self.registered:
            return
        driver = self.driver
        _check(driver.cuCtxPushCurrent(self.context), "cuCtxPushCurrent")
        try:
            _check(driver.cuMemHostUnregister(self.address), "cuMemHostUnregister")
            self.registered = False
        finally:
            _check(driver.cuCtxPopCurrent(), "cuCtxPopCurrent")

    def close(self) -> None:
        """Unpin and release the mapping; unmaps immediately when no external views survive."""
        self.unpin()
        self.tensor = None
        if self._mapping is not None:
            mapping, self._mapping = self._mapping, None
            with contextlib.suppress(BufferError):
                mapping.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.unpin()


class ChunkedPinnedSlab:
    """Bump-allocated host slabs for streaming captures whose total size is unknown upfront."""

    def __init__(
        self, chunk_bytes: int = 256 << 20, device_index: int | None = None, pin: bool = True, align: int = 16
    ):
        if chunk_bytes <= 0 or align <= 0:
            raise ValueError("GPU-delta chunked host slab requires positive chunk_bytes and align")
        self._chunk_bytes = chunk_bytes
        self._device_index = device_index
        self._pin = pin
        self._align = align
        self._slabs: list[PinnedHostSlab] = []
        self._cursor = 0

    def alloc(self, nbytes: int):
        import torch

        if nbytes < 0:
            raise ValueError("GPU-delta host slab allocation must be nonnegative")
        if not nbytes:
            return torch.empty(0, dtype=torch.uint8, device="cpu")
        align = self._align
        offset = (self._cursor + align - 1) // align * align if self._slabs else 0
        if not self._slabs or offset + nbytes > self._slabs[-1].nbytes:
            slab = PinnedHostSlab(max(self._chunk_bytes, nbytes), device_index=self._device_index, pin=self._pin)
            self._slabs.append(slab)
            offset = 0
        view = self._slabs[-1].tensor[offset : offset + nbytes]
        self._cursor = offset + nbytes
        return view

    def unpin(self) -> None:
        for slab in self._slabs:
            slab.unpin()

    def close(self) -> None:
        for slab in self._slabs:
            slab.close()
        self._slabs.clear()
        self._cursor = 0
