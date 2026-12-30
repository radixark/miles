import subprocess
import sys

import pytest

_SCRIPT = """
import ctypes, gc, sys
import torch
from miles.utils import memory_utils

torch.accelerator.synchronize = torch.accelerator.empty_cache = torch._C._host_emptyCache = lambda: None


def rss_mib():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmRSS")) >> 10


kept = [bytearray(60_000) for _ in range(5_000)]
del kept[1:-1]  # the last block keeps glibc from shrinking the heap by itself
gc.collect()
freed = rss_mib()
memory_utils.clear_memory(clear_host_memory=sys.argv[1] == "host")
print(freed - rss_mib())
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and needs glibc")
@pytest.mark.parametrize("scope,returned", [("host", True), ("device", False)])
def test_clearing_host_memory_returns_freed_heap_pages(scope: str, returned: bool) -> None:
    """glibc keeps the ~280 MiB these blocks used, so without a trim a long run only ever grows."""
    result = subprocess.run([sys.executable, "-c", _SCRIPT, scope], capture_output=True, text=True, check=True)

    assert (int(result.stdout.split()[-1]) > 200) == returned, result.stdout
