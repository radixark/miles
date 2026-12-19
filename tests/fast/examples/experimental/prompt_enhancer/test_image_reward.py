"""`ImageRewardScorer` starting a scorer server under another python and scoring through it; the stand-in server
answers as `scorer_server.py` does, without ImageReward."""

import json
import subprocess
import sys
import textwrap

import pytest
import torch
from examples.experimental.prompt_enhancer.image_reward import ImageRewardScorer

from .conftest import png

_STAND_IN = textwrap.dedent(
    """
    import argparse, base64, binascii, json, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    parser.add_argument("--host")
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.device == "broken":
        sys.exit(3)
    with open(sys.argv[0] + ".argv", "w") as f:
        json.dump(sys.argv[1:], f)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._send(200, {"ok": True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                image = base64.b64decode(body["image_b64"], validate=True)
            except binascii.Error:
                self.send_error(400)
                return
            if not image.startswith(b"\\x89PNG"):
                self.send_error(400)
                return
            self._send(200, {"image_reward": len(body["prompt"]) / 10})

        def _send(self, status, reply):
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    """
)


@pytest.fixture
def stand_in(tmp_path):
    path = tmp_path / "server.py"
    path.write_text(_STAND_IN)
    return path


def test_each_image_is_scored_against_its_prompt_on_the_workers_device(stand_in):
    scorer = ImageRewardScorer(device=torch.device("cpu"), python=sys.executable, server_script=str(stand_in))

    assert scorer.score_batch([png(4, 4), png(8, 8)], ["a cat", "a red dog"]) == [0.5, 0.9]
    argv = json.loads((stand_in.parent / "server.py.argv").read_text())
    assert argv[argv.index("--device") + 1] == "cpu" and argv[argv.index("--host") + 1] == "127.0.0.1"


def test_an_image_the_server_cannot_read_scores_none(stand_in):
    scorer = ImageRewardScorer(device=torch.device("cpu"), python=sys.executable, server_script=str(stand_in))

    assert scorer.score_batch([b"not a png", png(4, 4)], ["a cat", "a cat"]) == [None, 0.5]


def test_a_worker_whose_server_exited_exits_so_its_pool_restarts_it(stand_in):
    worker = textwrap.dedent(
        f"""
        import sys, torch
        from examples.experimental.prompt_enhancer.image_reward import ImageRewardScorer
        scorer = ImageRewardScorer(device=torch.device("cpu"), python=sys.executable, server_script={str(stand_in)!r})
        scorer._process.kill()
        scorer._process.wait()
        try:
            scorer.score_batch([b"png"], ["a cat"])
        except Exception:
            sys.exit(2)
        sys.exit(0)
        """
    )

    result = subprocess.run([sys.executable, "-c", worker], capture_output=True, text=True, timeout=120)

    assert result.returncode == 1, result.stderr[-2000:]


def test_a_server_that_exits_before_it_is_ready_fails_the_worker(stand_in):
    with pytest.raises(RuntimeError, match="exited with 3 before it was ready"):
        ImageRewardScorer(device="broken", python=sys.executable, server_script=str(stand_in))
