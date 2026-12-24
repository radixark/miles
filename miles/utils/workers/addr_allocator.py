import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ProbeFreePortBlock = Callable[..., Awaitable[int]]

_MAX_PROBE_ROUNDS = 8


@dataclass
class PortAllocator:
    _next_port_of_ip: dict[str, int] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # a probe, called as probe(start_port=..., count=...), runs on its node and answers the first free block from there
    async def alloc(
        self,
        probe_free_port_block: ProbeFreePortBlock,
        *,
        node_ip: str,
        consecutive: int = 1,
        peers: tuple[tuple[ProbeFreePortBlock, str], ...] = (),
    ) -> int:
        """Allocate a block on ``node_ip``. ``peers`` are (probe, node ip) of other nodes that use the block under
        the same port numbers: the block is then free on every one of them and no later allocation there gets it."""
        nodes = ((probe_free_port_block, node_ip), *peers)
        async with self._lock:
            # Each node scans from the cursor within its own service port range and wraps
            # back to the range's start; a node without a cursor yet starts there.
            cursors = [self._next_port_of_ip[ip] for _, ip in nodes if ip in self._next_port_of_ip]
            start_port = max(cursors) if cursors else None
            for _ in range(_MAX_PROBE_ROUNDS):
                ports: list[int] = await asyncio.gather(
                    *[probe(start_port=start_port, count=consecutive) for probe, _ in nodes]
                )
                if len(set(ports)) == 1:
                    break
                start_port = max(ports)
            else:
                raise RuntimeError(f"no block of {consecutive} ports is free on all of {[ip for _, ip in nodes]}")
            for _, ip in nodes:
                self._next_port_of_ip[ip] = ports[0] + consecutive
            return ports[0]
