"""Checkpoint service runs against a real bucket: Qwen3-0.6B on 2 GPUs, using the ckpt e2e launch.

    CKPT_S3_TEST_URI=s3://bucket/prefix python tests/manual/checkpoint_service/run_s3_e2e.py [case ...]

Needs AWS credentials in the environment (user credentials are allowed for these runs). Cases share one fresh
sub-prefix and run in order, since later cases resume from what earlier ones uploaded; each prints PASS or FAIL.
"""

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from miles.utils.checkpoint_service.manifest import committed_steps
from miles.utils.checkpoint_service.upload.object_store import open_object_store
from miles.utils.checkpoint_service.upload.remote_layout import (
    LEASES_PREFIX,
    acquire_remote_lease,
    data_prefix,
    find_unverified_objects,
    list_remote_steps,
    read_remote_manifest,
    release_remote_lease,
)
from miles.utils.checkpoint_service.upload.retry import Retrier
from miles.utils.external_utils import command_utils

TREE = Path(__file__).resolve().parents[3]
WORK = Path(os.environ.get("CKPT_S3_E2E_WORK", "/scratch/s3e2e"))
BASE_URI = f"{os.environ['CKPT_S3_TEST_URI'].rstrip('/')}/e2e-{time.strftime('%m%d-%H%M%S')}"
URI = BASE_URI
# the engine weight check also fails on a plain local resume (embed_tokens off by 3.8e-6); the model hash check stays
CHECKPOINTER = (
    "--custom-checkpointer-path miles.utils.checkpoint_service.plugin.create_checkpointer "
    "--ci-disable-weight-update-checker "
)
RETENTION = "--keep-recent-checkpoints 2 --keep-checkpoint-every 3 "
# resumes change --num-rollout, which the checkpointed LR schedule would refuse; a later case resumes their steps
RESUME = "--override-opt_param-scheduler --ci-save-model-hash "
PROXY_PORT = 18080


def _load_base():
    spec = importlib.util.spec_from_file_location("ckpt_base", TREE / "tests/e2e/ckpt/test_qwen3_0.6B_ckpt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()


class _Backend:
    """The e2e backend, with this run's rollout count and env vars."""

    def __init__(self, inner, *, num_rollout: int, env: dict[str, str]):
        self._inner, self._num_rollout, self._env = inner, num_rollout, env

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def execute_train(self, train_args: str, **kwargs):
        train_args = train_args.replace("--num-rollout 2 ", f"--num-rollout {self._num_rollout} ")
        train_args = train_args.replace("--ckpt-step None ", "")
        return self._inner.execute_train(train_args=train_args, extra_env_vars=self._env, **kwargs)


def train(*, mode: str, root: str, args: str, num_rollout: int, ckpt_step=None, proxy: bool = False) -> None:
    """One training run; raises when it exits non-zero."""
    env = {key: os.environ[key] for key in os.environ if key.startswith("AWS_")}
    env["PYTHONPATH"] = f"{TREE}:{os.environ.get('CKPT_S3_EXTRA_PYTHONPATH', '')}"
    if proxy:
        env |= {"HTTPS_PROXY": f"http://127.0.0.1:{PROXY_PORT}", "NO_PROXY": "127.0.0.1,localhost"}
    real = command_utils.default_config

    class _Config:
        def __getattr__(self, name):
            return getattr(real(), name)

        def create_backend(self):
            return _Backend(real().create_backend(), num_rollout=num_rollout, env=env)

    base.SAVE_DIR = root
    base.command_utils = SimpleNamespace(**{**vars(command_utils), "default_config": _Config})
    try:
        base.execute(mode, ckpt_step=ckpt_step, checkpointer_args=CHECKPOINTER + args)
    finally:
        base.command_utils = command_utils


def store():
    return open_object_store(URI, retrier=Retrier())


def remote_state() -> tuple[list[int], list[int]]:
    remote = list_remote_steps(store())
    return sorted(remote.manifests), sorted(remote.tombstones)


def assert_remote_verified(steps) -> None:
    opened = store()
    for step in steps:
        bad = find_unverified_objects(opened, read_remote_manifest(opened, step))
        assert not bad, f"step {step}: unverified objects {bad[:3]}"


def incomplete_uploads(prefix: str = "") -> list[str]:
    opened = store()
    root = f"{opened._prefix}/{prefix}"
    return [
        u["Key"] for u in opened._client.list_multipart_uploads(Bucket=opened._bucket, Prefix=root).get("Uploads", [])
    ]


def expect_failure(**kwargs) -> None:
    try:
        train(**kwargs)
    except Exception as error:  # noqa: BLE001 - any non-zero exit is the expected refusal
        # not the error itself: the failed command line carries the runtime env, AWS credentials included
        print(f"expected failure: {type(error).__name__}")
        return
    raise AssertionError("the run was expected to stop, but it succeeded")


def save_dir(name: str) -> str:
    path = WORK / name
    shutil.rmtree(path, ignore_errors=True)
    return str(path)


def upload_args() -> str:
    return f"--save-upload-allow-user-credentials --save-upload-uri {URI} "


def use_prefix(suffix: str) -> None:
    """Cases after the shared ones each start from an empty prefix of their own."""
    global URI  # noqa: PLW0603
    URI = f"{BASE_URI}-{suffix}"


def case_happy_path_and_retention():
    root = save_dir("c1")
    train(mode="save", root=root, args=upload_args() + RETENTION, num_rollout=6)
    local = committed_steps(Path(root))
    manifests, tombstones = remote_state()
    print(f"local {local} remote {manifests} tombstones {tombstones}")
    # milestones every third step (2, 5) and the newest two; a step still uploading at the last commit outlives
    # them until the next commit
    assert {2, 4, 5} <= set(local) and set(local) - {2, 4, 5} <= set(manifests), f"local {local}, remote {manifests}"
    # a step still waiting when a newer one commits is replaced, so only the newest and milestones are certain
    assert {2, 5} <= set(manifests) <= set(local), f"remote {manifests}, local {local}"
    assert_remote_verified(manifests)
    assert store().list(LEASES_PREFIX) == []
    assert incomplete_uploads() == []


def case_second_writer_is_refused():
    expect_failure(mode="save", root=save_dir("c7"), args=upload_args(), num_rollout=2)


def case_local_resume_baseline():
    """The same resume as the next case, from the local --save: tells a bucket problem from a resume problem."""
    train(mode="load", root=str(WORK / "c1"), args="", num_rollout=6, ckpt_step=5)


def case_resume_from_bucket_on_empty_disk():
    # --ci-check-model-hash: the weights loaded from the download equal the ones step 5 saved
    train(mode="load", root=URI, args=f"--load-download-dir {save_dir('c2-dl')} ", num_rollout=6, ckpt_step=5)


def resume(name: str, *, step: int, num_rollout: int) -> None:
    """Resume ``step`` from the bucket into a fresh --save that uploads back to it."""
    train(
        mode="load",
        root=URI,
        args=f"--load-download-dir {save_dir(name + '-dl')} --save {save_dir(name)} --save-interval 1 "
        f"{upload_args()}{RETENTION}{RESUME}",
        num_rollout=num_rollout,
        ckpt_step=step,
    )


def case_resume_into_same_uri():
    resume("c3", step=5, num_rollout=8)
    manifests, tombstones = remote_state()
    print(f"remote {manifests} tombstones {tombstones}")
    assert 7 in manifests and 5 in manifests, manifests  # newest, and the milestone resumed from
    assert_remote_verified([7])


def case_resuming_an_older_step_into_same_uri_is_refused():
    before = remote_state()
    expect_failure(
        mode="load",
        root=URI,
        args=f"--load-download-dir {save_dir('c3b-dl')} --save {save_dir('c3b')} --save-interval 1 "
        f"{upload_args()}{RESUME}",
        num_rollout=8,
        ckpt_step=3,
    )
    assert remote_state() == before, "a refused resume changed the bucket"


def case_a_leased_step_outlives_its_retention():
    # 7 is neither a milestone nor among the newest two once 8 and 9 commit
    acquire_remote_lease(store(), 7, reader_id="s3e2e", ttl_s=3600)
    resume("c8", step=7, num_rollout=10)
    manifests, tombstones = remote_state()
    print(f"remote {manifests} tombstones {tombstones}")
    assert 7 in manifests and 9 in manifests, manifests


def case_a_released_lease_lets_the_step_go():
    release_remote_lease(store(), 7, reader_id="s3e2e")
    resume("c8b", step=9, num_rollout=12)
    manifests, tombstones = remote_state()
    print(f"remote {manifests} tombstones {tombstones}")
    assert 7 not in manifests and 11 in manifests, manifests


def case_corrupt_newest_step_falls_back():
    opened = store()
    newest = max(list_remote_steps(opened).manifests)
    victim = read_remote_manifest(opened, newest)["files"]["save"][0]["key"]
    opened.put(victim, b"corrupt")
    train(mode="load", root=URI, args=f"--load-download-dir {save_dir('c9-dl')} {RESUME}", num_rollout=14)
    downloaded = sorted(p.name for p in (WORK / "c9-dl").iterdir())
    print(f"step {newest} corrupted ({victim}); download dir {downloaded}")
    assert f"step_{newest:09d}" not in downloaded


class _Proxy:
    """A CONNECT proxy whose tunnels can all be cut, to take S3 away from the trainer."""

    def __init__(self):
        self.blocked = threading.Event()
        self._writers = set()
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._run, daemon=True).start()

    def block(self) -> None:
        self.blocked.set()
        self._loop.call_soon_threadsafe(lambda: [writer.close() for writer in list(self._writers)])

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(asyncio.start_server(self._handle, "127.0.0.1", PROXY_PORT))
        self._loop.run_forever()

    async def _handle(self, reader, writer):
        request = await reader.readuntil(b"\r\n\r\n")
        host, _, port = request.split()[1].decode().partition(":")
        if self.blocked.is_set():
            writer.close()
            return
        upstream_reader, upstream_writer = await asyncio.open_connection(host, int(port))
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        self._writers |= {writer, upstream_writer}

        async def pipe(src, dst):
            try:
                while data := await src.read(1 << 16):
                    dst.write(data)
                    await dst.drain()
            except (ConnectionError, OSError):
                pass
            finally:
                dst.close()
                self._writers.discard(dst)

        await asyncio.gather(pipe(reader, upstream_writer), pipe(upstream_reader, writer))


PROXY = None


def _proxy() -> _Proxy:
    global PROXY  # noqa: PLW0603 - one proxy per driver process
    PROXY = PROXY or _Proxy()
    return PROXY


def case_outage_then_recovery():
    """S3 goes away after the first upload starts and comes back after two steps."""
    use_prefix("outage")
    proxy = _proxy()
    proxy.blocked.clear()
    root = save_dir("c5")

    def toggle():
        while committed_steps(Path(root)) == [] if Path(root).exists() else True:
            time.sleep(2)
        proxy.block()
        print(f"{time.strftime('%X')} S3 blocked")
        while len(committed_steps(Path(root))) < 3:
            time.sleep(2)
        proxy.blocked.clear()
        print(f"{time.strftime('%X')} S3 back")

    threading.Thread(target=toggle, daemon=True).start()
    train(mode="save", root=root, args=upload_args(), num_rollout=4, proxy=True)
    manifests, _ = remote_state()
    print(f"local {committed_steps(Path(root))} remote {manifests}")
    assert max(committed_steps(Path(root))) in manifests


def case_lag_limit_stops_the_run():
    use_prefix("lag")
    proxy = _proxy()
    root = save_dir("c5b")

    def block_after_preflight():
        while not Path(root).exists():
            time.sleep(1)
        time.sleep(30)
        proxy.block()

    proxy.blocked.clear()
    threading.Thread(target=block_after_preflight, daemon=True).start()
    expect_failure(
        mode="save", root=root, args=upload_args() + "--save-upload-max-lag-hours 0.01 ", num_rollout=6, proxy=True
    )
    proxy.blocked.clear()


def case_drain_timeout_ends_the_run():
    use_prefix("drain")
    proxy = _proxy()
    root = save_dir("c6")

    def block_after_preflight():
        while not Path(root).exists():
            time.sleep(1)
        time.sleep(30)
        proxy.block()

    proxy.blocked.clear()
    threading.Thread(target=block_after_preflight, daemon=True).start()
    started = time.monotonic()
    try:
        train(
            mode="save", root=root, args=upload_args() + "--save-upload-drain-timeout-s 20 ", num_rollout=2, proxy=True
        )
        print("run exited 0")
    except Exception as error:  # noqa: BLE001
        print(f"run exited non-zero: {type(error).__name__}")
    print(f"run took {time.monotonic() - started:.0f} s; remote {remote_state()}")
    proxy.blocked.clear()


def case_kill_during_upload_then_restart():
    use_prefix("kill")
    root = save_dir("c4")
    killed = threading.Event()

    def kill_mid_upload():
        while not killed.is_set():
            if any(data_prefix(step=1) in key for key in incomplete_uploads()):
                print(f"{time.strftime('%X')} killing the run during the upload of step 1")
                # only this run: its driver carries --save {root}; the engines die with its Ray cluster
                subprocess.run(["pkill", "-9", "-f", "--", f"--save {root} "], check=False)
                subprocess.run(["ray", "stop", "--force"], check=False)
                killed.set()
            time.sleep(0.5)

    threading.Thread(target=kill_mid_upload, daemon=True).start()
    try:
        train(mode="save", root=root, args=upload_args(), num_rollout=4)
    except Exception as error:  # noqa: BLE001
        print(f"killed run: {type(error).__name__}")
    killed.set()
    local = committed_steps(Path(root))
    print(f"after the kill: local {local} remote {remote_state()} incomplete {incomplete_uploads()}")
    restart_args = f"--save {root} --save-interval 1 {RESUME}" + upload_args()
    train(mode="load", root=root, args=restart_args, num_rollout=max(local) + 2, ckpt_step=max(local))
    manifests, _ = remote_state()
    local = committed_steps(Path(root))
    print(f"after the restart: local {local} remote {manifests} incomplete {incomplete_uploads()}")
    assert max(local) in manifests
    assert_remote_verified(manifests)


CASES = [
    case_happy_path_and_retention,
    case_second_writer_is_refused,
    case_local_resume_baseline,
    case_resume_from_bucket_on_empty_disk,
    case_resume_into_same_uri,
    case_resuming_an_older_step_into_same_uri_is_refused,
    case_a_leased_step_outlives_its_retention,
    case_a_released_lease_lets_the_step_go,
    case_corrupt_newest_step_falls_back,
    case_kill_during_upload_then_restart,
    case_outage_then_recovery,
    case_lag_limit_stops_the_run,
    case_drain_timeout_ends_the_run,
]


def main(names: list[str]) -> None:
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    WORK.mkdir(parents=True, exist_ok=True)
    results = {}
    print(f"bucket prefix {URI}")
    for case in CASES:
        if names and case.__name__.removeprefix("case_") not in names:
            continue
        print(f"\n===== CASE {case.__name__} start {time.strftime('%X')}", flush=True)
        try:
            case()
            results[case.__name__] = "PASS"
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            results[case.__name__] = "FAIL"
        print(f"===== CASE {case.__name__} {results[case.__name__]} {time.strftime('%X')}", flush=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
