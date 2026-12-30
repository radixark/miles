"""Tests for tests/ci/github_runner/gpu-job-lock.sh, run beneath a process named Runner.Worker."""

import os
import select
import subprocess
import sys
from pathlib import Path

import pytest

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Runner hooks read Linux /proc and use flock")

HOOK = Path(__file__).resolve().parents[1] / "github_runner" / "gpu-job-lock.sh"

WORKER = """
import ctypes, subprocess, sys
ctypes.CDLL(None).prctl(15, b"Runner.Worker", 0, 0, 0)
subprocess.run(["bash", sys.argv[1]], stdout=subprocess.DEVNULL, check=True)
print("acquired", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def workers(tmp_path):
    processes = []

    def start(devices):
        env = {**os.environ, "GPU_LEASE_DIR": str(tmp_path)}
        if devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = devices
        proc = subprocess.Popen(
            [sys.executable, "-c", WORKER, str(HOOK)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        processes.append(proc)
        return proc

    yield start
    for proc in processes:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=5)


def acquired(proc):
    assert select.select([proc.stdout], [], [], 5)[0], "GPU lock was not granted"
    assert proc.stdout.readline() == b"acquired\n", proc.stderr.read()


def blocked(proc):
    assert not select.select([proc.stdout], [], [], 2)[0], "Overlapping GPU sets were admitted"


def finish(proc):
    proc.communicate(timeout=5)
    assert proc.returncode == 0


def test_later_runner_on_the_same_devices_waits_for_the_first_job(workers):
    first = workers("0,1")
    acquired(first)
    second = workers("1,0")
    blocked(second)
    finish(first)
    acquired(second)
    finish(second)


def test_only_overlapping_device_sets_wait(workers):
    first = workers("0,1")
    acquired(first)
    overlapping = workers("1,2")
    disjoint = workers("3")
    acquired(disjoint)
    blocked(overlapping)
    finish(first)
    acquired(overlapping)
    finish(overlapping)
    finish(disjoint)


def test_cancelled_waiter_releases_the_devices_it_already_locked(workers):
    holder = workers("1")
    acquired(holder)
    waiter = workers("0,1")
    blocked(waiter)
    waiter.kill()
    waiter.communicate(timeout=5)
    acquired(workers("0"))
    finish(holder)


def test_runner_without_pinned_devices_fails(workers):
    proc = workers(None)
    _, stderr = proc.communicate(timeout=5)
    assert proc.returncode != 0
    assert b"runner must pin CUDA_VISIBLE_DEVICES" in stderr
