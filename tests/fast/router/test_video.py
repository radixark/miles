import time

import pytest
import requests
from tests.ci.ci_register import register_cpu_ci

from miles.router import video
from miles.router.config import MilesRouterConfig
from miles.router.router import MilesRouter
from miles.utils.http_utils import find_available_port
from miles.utils.test_utils.mock_video_engine import CLIP_BYTES, MockVideoEngine
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])


class VideoRouterEnv:
    def __init__(self, router: MilesRouter, server: UvicornThreadServer, engines: list[MockVideoEngine]):
        self.router = router
        self.server = server
        self.engines = engines

    @property
    def url(self) -> str:
        return self.server.url

    def submit(self, **body) -> str:
        response = requests.post(f"{self.url}/v1/videos", json={"prompt": "a cat", "seed": 0, **body}, timeout=5)
        assert response.status_code == 200, response.text
        return response.json()["id"]

    def poll(self, job_id: str) -> requests.Response:
        return requests.get(f"{self.url}/v1/videos/{job_id}", timeout=5)

    def stats(self) -> dict:
        return requests.get(f"{self.url}/list_video_jobs", timeout=5).json()["workers"]

    def owner(self, job_id: str) -> MockVideoEngine:
        (engine,) = [e for e in self.engines if job_id in e.accepted_ids]
        return engine


def _start_env(num_engines: int, **engine_kwargs) -> VideoRouterEnv:
    config = MilesRouterConfig(
        host="127.0.0.1",
        port=find_available_port(21000),
        max_connections=100,
        timeout=None,
        health_check_interval=60.0,
        health_check_failure_threshold=3,
    )
    router = MilesRouter(config)
    server = UvicornThreadServer(router.app, host=config.host, port=config.port)
    server.start()
    engines = []
    for _ in range(num_engines):
        engine = MockVideoEngine(port=find_available_port(31000 + 100 * len(engines)), **engine_kwargs).start()
        engines.append(engine)
        requests.post(f"{server.url}/workers", json={"url": engine.url}, timeout=5).raise_for_status()
    return VideoRouterEnv(router, server, engines)


@pytest.fixture
def make_env():
    envs = []

    def make(num_engines: int = 2, **engine_kwargs) -> VideoRouterEnv:
        envs.append(_start_env(num_engines, **engine_kwargs))
        return envs[-1]

    yield make
    for env in envs:
        for engine in env.engines:
            engine.stop()
        env.server.stop()


class TestJobAffinity:
    def test_polls_downloads_and_deletes_reach_the_engine_that_took_the_job(self, make_env):
        env = make_env(num_engines=2, job_seconds=0.5)
        job_ids = [env.submit() for _ in range(8)]
        assert all(engine.accepted_ids for engine in env.engines)
        time.sleep(0.5)

        for job_id in job_ids:
            assert env.poll(job_id).json()["status"] == "completed"
            content = requests.get(f"{env.url}/v1/videos/{job_id}/content", timeout=5)
            assert content.content == CLIP_BYTES
            assert requests.delete(f"{env.url}/v1/videos/{job_id}", timeout=5).status_code == 200

        for engine in env.engines:
            assert engine.unknown_requests == []
            assert sorted(engine.polled_ids) == sorted(engine.accepted_ids)
            assert sorted(engine.deleted_ids) == sorted(engine.accepted_ids)
        assert sum(len(e.accepted_ids) for e in env.engines) == 8

    def test_a_poll_reaches_the_owner_even_when_another_engine_is_idler(self, make_env):
        env = make_env(num_engines=2)
        job_id = env.submit()
        env.router.worker_request_counts[env.owner(job_id).url] += 10

        assert env.poll(job_id).json()["status"] == "completed"
        assert requests.get(f"{env.url}/v1/videos/{job_id}/content", timeout=5).content == CLIP_BYTES
        assert requests.delete(f"{env.url}/v1/videos/{job_id}", timeout=5).status_code == 200

        assert all(engine.unknown_requests == [] for engine in env.engines)

    def test_open_jobs_count_as_load(self, make_env):
        env = make_env(num_engines=2, job_seconds=3600)

        for _ in range(6):
            env.submit()

        assert [len(e.accepted_ids) for e in env.engines] == [3, 3]
        assert {url: s["open_jobs"] for url, s in env.stats().items()} == {e.url: 3 for e in env.engines}

    def test_a_finished_job_stops_counting(self, make_env):
        env = make_env(num_engines=2)
        first = env.submit()
        env.engines[0].job_seconds = env.engines[1].job_seconds = 3600
        second = env.submit()
        assert env.owner(first) is not env.owner(second)

        assert env.poll(first).json()["status"] == "completed"
        third = env.submit()

        assert env.owner(third) is env.owner(first)

    def test_an_early_download_keeps_the_job_counted(self, make_env):
        env = make_env(num_engines=2, job_seconds=3600)
        job_id = env.submit()

        assert requests.get(f"{env.url}/v1/videos/{job_id}/content", timeout=5).status_code == 404
        second = env.submit()

        assert env.stats()[env.owner(job_id).url]["open_jobs"] == 1
        assert env.owner(second) is not env.owner(job_id)

    def test_a_finished_deleted_job_stops_counting_and_is_forgotten(self, make_env):
        env = make_env(num_engines=1)
        job_id = env.submit()
        assert env.poll(job_id).json()["status"] == "completed"

        assert requests.delete(f"{env.url}/v1/videos/{job_id}", timeout=5).status_code == 200

        assert env.poll(job_id).status_code == 404
        assert env.stats()[env.engines[0].url]["open_jobs"] == 0
        assert env.engines[0].unknown_requests == []

    def test_a_job_deleted_unfinished_counts_until_the_idle_limit(self, make_env, monkeypatch):
        env = make_env(num_engines=2, job_seconds=3600)
        job_id = env.submit()
        owner = env.owner(job_id)

        assert requests.delete(f"{env.url}/v1/videos/{job_id}", timeout=5).status_code == 200
        second = env.submit()

        assert env.poll(job_id).status_code == 404
        assert env.owner(second) is not owner
        assert env.stats()[owner.url] == {"open_jobs": 1, "tracked_jobs": 0, "abandoned_jobs": 1, "accepted_jobs": 1}
        monkeypatch.setattr(video, "IDLE_JOB_SECONDS", 0.0)
        assert env.stats()[owner.url]["open_jobs"] == 0
        assert env.router.worker_request_counts[owner.url] == 0

    def test_an_unknown_job_never_reaches_an_engine(self, make_env):
        env = make_env(num_engines=2)

        assert env.poll("no-such-job").status_code == 404

        assert all(engine.unknown_requests == [] for engine in env.engines)

    def test_a_refused_submission_is_passed_through_and_not_tracked(self, make_env):
        env = make_env(num_engines=1)

        response = requests.post(f"{env.url}/v1/videos", json={"prompt": "a", "negative_prompt": "b"}, timeout=5)

        assert response.status_code == 400
        assert env.stats()[env.engines[0].url] == {
            "open_jobs": 0,
            "tracked_jobs": 0,
            "abandoned_jobs": 0,
            "accepted_jobs": 0,
        }
        assert env.router.worker_request_counts[env.engines[0].url] == 0


class TestUnavailableEngine:
    def test_a_job_on_a_stopped_engine_answers_503(self, make_env):
        env = make_env(num_engines=2, job_seconds=3600)
        job_ids = [env.submit() for _ in range(2)]
        dead = env.engines[0]
        dead.stop()

        statuses = {job_id: env.poll(job_id).status_code for job_id in job_ids}

        assert statuses == {job_id: 503 if env.owner(job_id) is dead else 200 for job_id in job_ids}

    def test_a_job_on_a_dead_engine_answers_503_without_forwarding(self, make_env):
        env = make_env(num_engines=1, job_seconds=3600)
        job_id = env.submit()
        env.router.dead_workers.add(env.engines[0].url)

        assert env.poll(job_id).status_code == 503

        assert env.engines[0].polled_ids == []

    def test_deleting_a_job_whose_engine_is_gone_forgets_it(self, make_env):
        env = make_env(num_engines=1, job_seconds=3600)
        job_id = env.submit()
        env.engines[0].stop()

        assert requests.delete(f"{env.url}/v1/videos/{job_id}", timeout=5).status_code == 503

        assert env.poll(job_id).status_code == 404
        assert env.stats()[env.engines[0].url]["abandoned_jobs"] == 1

    def test_removing_an_engine_drops_its_jobs(self, make_env):
        env = make_env(num_engines=2, job_seconds=3600)
        job_ids = [env.submit() for _ in range(2)]
        removed = env.engines[0]

        requests.post(f"{env.url}/remove_worker", json={"url": removed.url}, timeout=5).raise_for_status()

        assert {job_id: env.poll(job_id).status_code for job_id in job_ids} == {
            job_id: 404 if env.owner(job_id) is removed else 200 for job_id in job_ids
        }

    def test_a_submission_an_engine_cannot_accept_goes_to_another(self, make_env):
        env = make_env(num_engines=2, job_seconds=3600)
        env.engines[0].stop()

        job_ids = [env.submit() for _ in range(3)]

        assert all(env.owner(job_id) is env.engines[1] for job_id in job_ids)
        assert env.router.worker_request_counts == {env.engines[0].url: 0, env.engines[1].url: 3}

    def test_submitting_with_no_engine_answers_503(self, make_env):
        env = make_env(num_engines=0)

        assert requests.post(f"{env.url}/v1/videos", json={"prompt": "a"}, timeout=5).status_code == 503


def test_an_unpolled_job_stops_counting(make_env, monkeypatch):
    env = make_env(num_engines=1, job_seconds=3600)
    job_id = env.submit()
    monkeypatch.setattr(video, "IDLE_JOB_SECONDS", 0.0)

    stats = env.stats()[env.engines[0].url]

    assert stats["open_jobs"] == 0 and stats["tracked_jobs"] == 0
    assert env.router.worker_request_counts[env.engines[0].url] == 0
    assert env.poll(job_id).status_code == 404
