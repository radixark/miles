import json
import os
import socket
import time

import pytest
import torch.distributed as dist
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.utils import distributed_utils

_HOLD_S = 0.3


def _record_turns(rank: int, world_size: int, port: int) -> None:
    out_dir = os.environ["TURNS_OUT_DIR"]
    nodes = json.loads(os.environ["TURNS_NODES"])
    # each spawned process is one rank; give it the node name the case assigns
    socket.gethostname = lambda: nodes[rank]
    init_gloo(rank, world_size, port=port)
    distributed_utils.GLOO_GROUP = None
    distributed_utils.init_gloo_group()
    with distributed_utils.one_rank_per_node_at_a_time():
        start = time.monotonic()
        time.sleep(_HOLD_S)
        end = time.monotonic()
    with open(os.path.join(out_dir, f"{rank}.json"), "w") as f:
        json.dump({"node": nodes[rank], "start": start, "end": end}, f)
    dist.destroy_process_group()


def _overlap(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


@pytest.mark.parametrize(
    "nodes",
    [
        ["a", "a", "b", "b"],  # ranks contiguous per node
        ["a", "b", "a", "b"],  # ranks interleaved across nodes
        ["a", "a", "a", "b"],  # uneven: node b finishes its single turn first
    ],
)
def test_ranks_on_one_node_take_turns_and_nodes_run_together(tmp_path, monkeypatch, nodes):
    monkeypatch.setenv("TURNS_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("TURNS_NODES", json.dumps(nodes))
    run_multiprocess(_record_turns, world_size=len(nodes))

    turns = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(len(nodes))]
    # a rank's turn is its position among the ranks of its node: same turn -> concurrent, otherwise ordered
    expected_turn = [nodes[:rank].count(nodes[rank]) for rank in range(len(nodes))]
    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):
            assert _overlap(turns[i], turns[j]) == (expected_turn[i] == expected_turn[j]), (i, j, turns)
