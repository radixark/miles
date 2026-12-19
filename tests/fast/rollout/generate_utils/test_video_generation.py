import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import requests
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.sglang_utils.sglang_config import ModelConfig
from miles.rollout.generate_utils import video_generation
from miles.rollout.generate_utils.video_generation import (
    VideoGenerationClient,
    VideoGenerationRefused,
    VideoGenerationUnavailable,
    VideoRequest,
    video_generation_client,
)
from miles.router.config import MilesRouterConfig
from miles.router.router import MilesRouter
from miles.utils.http_utils import find_available_port
from miles.utils.retry_utils import NonRetryableError
from miles.utils.test_utils.mock_video_engine import MockVideoEngine
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])


class _Env:
    def __init__(self, engines: list[MockVideoEngine]):
        config = MilesRouterConfig(
            host="127.0.0.1",
            port=find_available_port(22000),
            max_connections=100,
            timeout=None,
            health_check_interval=60.0,
            health_check_failure_threshold=3,
        )
        self.router = MilesRouter(config)
        self.server = UvicornThreadServer(self.router.app, host=config.host, port=config.port)
        self.server.start()
        self.engines = engines
        for engine in engines:
            requests.post(f"{self.server.url}/workers", json={"url": engine.start().url}, timeout=5).raise_for_status()

    def client(self, clip_dir, **kwargs) -> VideoGenerationClient:
        options = dict(deadline_secs=30.0, poll_interval_secs=0.05, retry_initial_delay_secs=0.05)
        return VideoGenerationClient(self.server.url, clip_dir=str(clip_dir), **{**options, **kwargs})

    def stop(self) -> None:
        for engine in self.engines:
            engine.stop()
        self.server.stop()


@pytest.fixture
def make_env():
    envs = []

    def make(num_engines: int = 1, **engine_kwargs) -> _Env:
        ports = [find_available_port(32000 + 100 * i) for i in range(num_engines)]
        envs.append(_Env([MockVideoEngine(port=port, **engine_kwargs) for port in ports]))
        return envs[-1]

    yield make
    for env in envs:
        env.stop()


_REQUEST = VideoRequest(prompt="a cat on a table", seed=7, seconds=5)


class TestGenerateVideo:
    async def test_returns_the_clip_path_and_deletes_the_job(self, make_env, tmp_path):
        env = make_env(job_seconds=0.2)
        request = VideoRequest(
            prompt="<Subject 1> walks",
            seed=7,
            seconds=5,
            reference_images=("/data/cat.png", "/data/room.png"),
            first_frame="/data/first.png",
            last_frame="/data/last.png",
            num_inference_steps=30,
            fields={"task": "ref2va", "target": {"short_edge": 768}},
        )

        path = await env.client(tmp_path).generate_video(request)

        (engine,) = env.engines
        (job_id,) = engine.accepted_ids
        assert path == str(tmp_path / f"{job_id}.mp4") and os.path.exists(path)
        assert engine.submissions == [
            {
                "task": "ref2va",
                "target": {"short_edge": 768},
                "num_inference_steps": 30,
                "prompt": "<Subject 1> walks",
                "seed": 7,
                "seconds": 5,
                "num_outputs_per_prompt": 1,
                "output_path": str(tmp_path),
                "conditions": [
                    {"type": "image", "role": "keyframe", "uri": "file:///data/first.png", "frame_index": 0},
                    {"type": "image", "role": "keyframe", "uri": "file:///data/last.png", "frame_index": -1},
                    {"type": "image", "role": "reference", "uri": "file:///data/cat.png"},
                    {"type": "image", "role": "reference", "uri": "file:///data/room.png"},
                ],
            }
        ]
        assert engine.deleted_ids == [job_id]

    async def test_a_control_video_goes_as_video_path(self, make_env, tmp_path):
        env = make_env()

        request = VideoRequest(prompt="a", seed=0, seconds=4, control_video="/d/c.mp4")

        await env.client(tmp_path).generate_video(request)

        (body,) = env.engines[0].submissions
        assert body["video_path"] == "/d/c.mp4" and "conditions" not in body

    async def test_a_refused_request_is_not_retried(self, make_env, tmp_path):
        env = make_env()
        request = VideoRequest(prompt="a", seed=0, seconds=4, negative_prompt="blurry")

        with pytest.raises(VideoGenerationRefused, match="400"):
            await env.client(tmp_path, max_retries=3).generate_video(request)

        assert len(env.engines[0].submissions) == 1

    async def test_a_failed_job_is_resubmitted_with_the_same_seed_then_unavailable(self, make_env, tmp_path):
        env = make_env(fail_jobs=True)

        with pytest.raises(VideoGenerationUnavailable, match="CUDA out of memory"):
            await env.client(tmp_path, max_retries=2).generate_video(_REQUEST)

        (engine,) = env.engines
        assert [body["seed"] for body in engine.submissions] == [7, 7, 7]
        assert engine.submissions[0] == engine.submissions[1] == engine.submissions[2]
        assert sorted(engine.deleted_ids) == sorted(engine.accepted_ids)

    async def test_the_deadline_raises_unavailable_and_deletes_the_job(self, make_env, tmp_path):
        env = make_env(job_seconds=3600)

        with pytest.raises(VideoGenerationUnavailable, match="deadline"):
            await env.client(tmp_path, deadline_secs=0.5).generate_video(_REQUEST)

        (engine,) = env.engines
        assert len(engine.accepted_ids) == 1 and engine.deleted_ids == engine.accepted_ids

    async def test_retry_backoff_stays_within_the_deadline(self, make_env, tmp_path):
        env = make_env(fail_jobs=True)
        client = env.client(tmp_path, deadline_secs=1.0, max_retries=3, retry_initial_delay_secs=30.0)
        start = asyncio.get_running_loop().time()

        with pytest.raises(VideoGenerationUnavailable, match="deadline"):
            await client.generate_video(_REQUEST)

        assert asyncio.get_running_loop().time() - start < 3.0
        assert len(env.engines[0].submissions) == 1

    async def test_a_slow_delete_stays_within_the_cleanup_grace(self, make_env, tmp_path, monkeypatch):
        monkeypatch.setattr(video_generation, "_CLEANUP_GRACE_SECS", 0.5)
        env = make_env(job_seconds=3600, delete_trickle_secs=4.0)
        (engine,) = env.engines
        client = VideoGenerationClient(engine.url, clip_dir=str(tmp_path), deadline_secs=0.3, poll_interval_secs=0.05)
        start = asyncio.get_running_loop().time()

        with pytest.raises(VideoGenerationUnavailable, match="deadline"):
            await client.generate_video(_REQUEST)

        assert asyncio.get_running_loop().time() - start < 2.0
        assert engine.deleted_ids == engine.accepted_ids

    @pytest.mark.parametrize("where", ["missing", "outside"])
    async def test_a_clip_not_visible_here_is_fetched_through_the_router(self, make_env, tmp_path, where):
        engine_kwargs = {"write_clips": False} if where == "missing" else {"clip_dir_override": str(tmp_path / "away")}
        os.makedirs(tmp_path / "away")
        env = make_env(**engine_kwargs)

        path = await env.client(tmp_path / "clips").generate_video(_REQUEST)

        (engine,) = env.engines
        (job_id,) = engine.accepted_ids
        assert path == str(tmp_path / "clips" / f"{job_id}.mp4")
        with open(path, "rb") as f:
            assert f.read() == engine.clip_bytes
        assert engine.deleted_ids == [job_id]

    async def test_a_fetched_clip_that_cannot_be_saved_is_unavailable_without_a_resubmit(self, make_env, tmp_path):
        env = make_env(write_clips=False)
        (tmp_path / "file").write_text("")

        with pytest.raises(VideoGenerationUnavailable, match="could not save job"):
            await env.client(tmp_path / "file" / "clips", max_retries=1).generate_video(_REQUEST)

        (engine,) = env.engines
        assert len(engine.submissions) == 1 and engine.deleted_ids == engine.accepted_ids

    async def test_a_clip_that_cannot_be_fetched_is_resubmitted_then_unavailable(self, make_env, tmp_path):
        env = make_env(write_clips=False, serve_content=False)

        with pytest.raises(VideoGenerationUnavailable, match="not a file here, and fetching it answered HTTP 500"):
            await env.client(tmp_path, max_retries=1).generate_video(_REQUEST)

        (engine,) = env.engines
        assert len(engine.submissions) == 2 and sorted(engine.deleted_ids) == sorted(engine.accepted_ids)

    async def test_a_default_is_sent_unless_the_call_sets_the_field(self, make_env, tmp_path):
        env = make_env()
        defaults = {"task": "ref2va", "target": {"short_edge": 512}, "num_inference_steps": 8, "guidance_scale": 5.0}
        request = VideoRequest(
            prompt="a", seed=0, seconds=4, num_inference_steps=30, fields={"target": {"short_edge": 768}}
        )

        await env.client(tmp_path, request_defaults=defaults).generate_video(request)

        (body,) = env.engines[0].submissions
        assert (body["task"], body["target"], body["num_inference_steps"]) == ("ref2va", {"short_edge": 768}, 30)
        assert (body["guidance_scale"], body["prompt"], body["output_path"]) == (5.0, "a", str(tmp_path))

    def test_a_default_may_not_set_what_each_call_sets(self, make_env, tmp_path):
        with pytest.raises(ValueError, match=r"\['output_path', 'seconds'\]"):
            make_env().client(tmp_path, request_defaults={"seconds": 4, "output_path": "/x", "task": "ref2va"})

    @pytest.mark.parametrize(
        "request_, match",
        [
            (VideoRequest(prompt="a", seed=-1, seconds=4), "seed"),
            (VideoRequest(prompt="a", seed=2**32, seconds=4), "seed"),
            (VideoRequest(prompt="a", seed=0, seconds=0), "whole second"),
            (VideoRequest(prompt="a", seed=0, seconds=4, reference_images=("cat.png",)), "absolute"),
            (VideoRequest(prompt="a", seed=0, seconds=4, fields={"output_path": "/tmp"}), "output_path"),
        ],
    )
    async def test_an_invalid_request_is_refused_before_any_call(self, make_env, tmp_path, request_, match):
        env = make_env()

        with pytest.raises(ValueError, match=match):
            await env.client(tmp_path).generate_video(request_)

        assert env.engines[0].submissions == []


class TestUnavailableEngine:
    async def test_a_killed_engines_jobs_finish_on_another_with_their_seeds(self, make_env, tmp_path):
        env = make_env(num_engines=2, job_seconds=1.0)
        client = env.client(tmp_path, max_poll_failures=2)
        killed, survivor = env.engines

        calls = [
            asyncio.create_task(client.generate_video(VideoRequest(prompt="a", seed=seed, seconds=4)))
            for seed in range(4)
        ]
        await asyncio.sleep(0.4)
        assert len(killed.accepted_ids) == 2
        await asyncio.to_thread(killed.stop)
        paths = await asyncio.gather(*calls)

        assert all(os.path.exists(path) for path in paths)
        killed_seeds = sorted(body["seed"] for body in killed.submissions)
        resubmitted = [body for body in survivor.submissions if body["seed"] in killed_seeds]
        assert sorted(body["seed"] for body in resubmitted) == killed_seeds
        assert all(body in killed.submissions for body in resubmitted)
        assert len(survivor.accepted_ids) == 4

    async def test_a_job_lost_with_its_engine_is_resubmitted(self, make_env, tmp_path):
        env = make_env(num_engines=2, job_seconds=0.5)
        removed, survivor = env.engines
        call = asyncio.create_task(env.client(tmp_path).generate_video(_REQUEST))
        await asyncio.sleep(0.2)
        assert len(removed.accepted_ids) == 1
        survivor.job_seconds = 0.0

        requests.post(f"{env.server.url}/remove_worker", json={"url": removed.url}, timeout=5).raise_for_status()
        path = await call

        assert os.path.basename(path) == f"{survivor.accepted_ids[0]}.mp4"
        assert survivor.submissions == removed.submissions

    async def test_no_engine_at_all_is_unavailable(self, make_env, tmp_path):
        env = make_env(num_engines=0)

        with pytest.raises(VideoGenerationUnavailable, match="503"):
            await env.client(tmp_path, max_retries=1).generate_video(_REQUEST)


class TestFactory:
    async def test_the_named_models_router_and_request_settings_are_used(self, make_env, tmp_path):
        env = make_env()
        h3 = ModelConfig(
            name="h3",
            model_path="/models/h3",
            server_groups=[],
            update_weights=False,
            request_defaults={"task": "ref2va"},
            request_timeout_secs=10.0,
        )
        args = _args({"policy": ("127.0.0.1", 1), "h3": ("127.0.0.1", env.server.port)}, h3)

        client = video_generation_client(args, "h3", clip_dir=str(tmp_path), poll_interval_secs=0.05)
        await client.generate_video(_REQUEST)

        assert len(env.engines[0].accepted_ids) == 1
        assert env.engines[0].submissions[0]["task"] == "ref2va" and client._deadline_secs == 10.0

    def test_a_model_without_settings_gets_the_clients_defaults(self, tmp_path):
        args = _args({"h3": ("127.0.0.1", 1)})

        assert video_generation_client(args, "h3", clip_dir=str(tmp_path))._deadline_secs == 1800.0

    def test_an_unknown_model_never_falls_back_to_the_policy(self, tmp_path):
        args = _args({"policy": ("127.0.0.1", 1)})

        with pytest.raises(NonRetryableError, match=r"'h3'.*\['policy'\]"):
            video_generation_client(args, "h3", clip_dir=str(tmp_path), deadline_secs=10)


def _args(routers: dict, *models: ModelConfig) -> SimpleNamespace:
    return SimpleNamespace(
        sglang_model_routers=routers,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        sglang=make_sglang_config().model_copy(update={"models": list(models)}),
    )


def test_the_module_does_not_import_torch():
    code = "import sys, miles.rollout.generate_utils.video_generation\nsys.exit(1 if 'torch' in sys.modules else 0)\n"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
