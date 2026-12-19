from __future__ import annotations

import asyncio
import base64
import json
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.sglang_utils.sglang_config import ModelConfig
from miles.rollout.generate_utils.image_generation import (
    ImageGenerationClient,
    ImageGenerationUnavailable,
    ImageRequest,
    image_generation_client,
)
from miles.utils.retry_utils import NonRetryableError
from miles.utils.test_utils.mock_image_engine import MockImageEngine as _FakeEngine
from miles.utils.test_utils.mock_image_engine import ScriptedReply as _Reply
from miles.utils.test_utils.mock_image_engine import png_bytes as _png


@pytest.fixture
def engine_factory():
    engines: list[_FakeEngine] = []

    def make(*replies: _Reply) -> _FakeEngine:
        engines.append(_FakeEngine(list(replies)))
        return engines[-1]

    yield make
    for engine in engines:
        engine.close()


_REQUEST = ImageRequest(prompt="a red cube", seed=1234, width=64, height=32)


def _client(url: str, **kwargs) -> ImageGenerationClient:
    kwargs = {"timeout_secs": 5.0, "max_retries": 2, "retry_initial_delay_secs": 0.01, **kwargs}
    return ImageGenerationClient(url, **kwargs)


class TestRequest:
    def test_posts_one_png_request_and_returns_its_bytes(self, engine_factory):
        engine = engine_factory()
        request = ImageRequest(
            prompt="a red cube", seed=7, width=64, height=32, num_inference_steps=8, guidance_scale=0.0
        )

        png = asyncio.run(_client(engine.url).generate_image(request))

        assert png == _png(64, 32)
        assert engine.requests == [
            {
                "prompt": "a red cube",
                "seed": 7,
                "width": 64,
                "height": 32,
                "num_inference_steps": 8,
                "guidance_scale": 0.0,
                "n": 1,
                "response_format": "b64_json",
                "output_format": "png",
            }
        ]

    def test_unset_optional_fields_are_left_to_the_engine(self, engine_factory):
        engine = engine_factory()

        asyncio.run(_client(engine.url).generate_image(_REQUEST))

        assert set(engine.requests[0]) == {
            "prompt",
            "seed",
            "width",
            "height",
            "n",
            "response_format",
            "output_format",
        }


class TestRequestDefaults:
    def test_a_default_is_sent_unless_the_call_sets_the_field(self, engine_factory):
        engine = engine_factory()
        defaults = {"width": 64, "height": 32, "num_inference_steps": 4, "guidance_scale": 1.5, "cfg_normalization": 1}
        request = ImageRequest(prompt="a red cube", seed=7, num_inference_steps=8)

        png = asyncio.run(_client(engine.url, request_defaults=defaults).generate_image(request))

        assert png == _png(64, 32)
        (body,) = engine.requests
        assert body == {
            "width": 64,
            "height": 32,
            "num_inference_steps": 8,
            "guidance_scale": 1.5,
            "cfg_normalization": 1,
            "prompt": "a red cube",
            "seed": 7,
            "n": 1,
            "response_format": "b64_json",
            "output_format": "png",
        }

    def test_a_default_size_is_checked_like_the_calls_own(self, engine_factory):
        engine = engine_factory(_Reply(size=(64, 64)))
        request = ImageRequest(prompt="a red cube", seed=7)

        with pytest.raises(NonRetryableError, match="asked for a 64x32 image, the engine made 64x64"):
            asyncio.run(_client(engine.url, request_defaults={"width": 64, "height": 32}).generate_image(request))

    @pytest.mark.parametrize("sent", [{"width": 64}, {"height": 32}])
    def test_a_lone_dimension_is_checked(self, engine_factory, sent):
        engine = engine_factory(_Reply(size=(16, 16)))
        request = ImageRequest(prompt="a red cube", seed=7, **sent)

        with pytest.raises(NonRetryableError, match="the engine made 16x16"):
            asyncio.run(_client(engine.url).generate_image(request))

    def test_a_lone_dimension_leaves_the_other_to_the_engine(self, engine_factory):
        engine = engine_factory(_Reply(size=(64, 48)))

        png = asyncio.run(_client(engine.url).generate_image(ImageRequest(prompt="a red cube", seed=7, width=64)))

        assert png == _png(64, 48)

    def test_with_no_size_the_engine_picks_it(self, engine_factory):
        engine = engine_factory()

        png = asyncio.run(_client(engine.url).generate_image(ImageRequest(prompt="a red cube", seed=7)))

        assert png == _png(16, 16) and "width" not in engine.requests[0]

    def test_a_default_may_not_set_what_the_client_sets(self):
        with pytest.raises(ValueError, match=r"\['n', 'seed'\]"):
            _client("http://127.0.0.1:1", request_defaults={"seed": 1, "n": 2, "width": 64})


class TestErrors:
    @pytest.mark.parametrize("status", [400, 404, 408, 422, 429])
    def test_a_4xx_is_not_retried(self, engine_factory, status):
        engine = engine_factory(_Reply(status=status))

        with pytest.raises(NonRetryableError, match=f"{status}.*scripted {status}"):
            asyncio.run(_client(engine.url).generate_image(_REQUEST))
        assert len(engine.requests) == 1

    @pytest.mark.parametrize("status", [500, 502, 503])
    def test_a_5xx_is_retried_then_reported_unavailable(self, engine_factory, status):
        engine = engine_factory(*[_Reply(status=status)] * 4)

        with pytest.raises(ImageGenerationUnavailable, match=f"3 attempts failed.*HTTP {status}"):
            asyncio.run(_client(engine.url, max_retries=2).generate_image(_REQUEST))
        assert len(engine.requests) == 3

    def test_a_5xx_then_an_image_succeeds(self, engine_factory):
        engine = engine_factory(_Reply(status=503), _Reply(status=500))

        png = asyncio.run(_client(engine.url, max_retries=2).generate_image(_REQUEST))

        assert png == _png(64, 32)
        assert len(engine.requests) == 3

    def test_a_timeout_is_retried_then_reported_unavailable(self, engine_factory):
        engine = engine_factory(*[_Reply(delay_secs=1.0)] * 2)

        with pytest.raises(ImageGenerationUnavailable, match="2 attempts failed.*no answer within 0.2s"):
            asyncio.run(_client(engine.url, timeout_secs=0.2, max_retries=1).generate_image(_REQUEST))
        assert len(engine.requests) == 2

    def test_no_retries_means_one_attempt(self, engine_factory):
        engine = engine_factory(_Reply(status=500))

        with pytest.raises(ImageGenerationUnavailable, match="1 attempts failed"):
            asyncio.run(_client(engine.url, max_retries=0).generate_image(_REQUEST))
        assert len(engine.requests) == 1

    def test_an_unreachable_engine_is_reported_unavailable(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        with pytest.raises(ImageGenerationUnavailable, match="2 attempts failed"):
            asyncio.run(_client(f"http://127.0.0.1:{port}", max_retries=1).generate_image(_REQUEST))

    def test_a_size_mismatch_is_not_retried(self, engine_factory):
        engine = engine_factory(_Reply(size=(64, 64)))

        with pytest.raises(NonRetryableError, match="asked for a 64x32 image, the engine made 64x64"):
            asyncio.run(_client(engine.url).generate_image(_REQUEST))
        assert len(engine.requests) == 1

    @pytest.mark.parametrize(
        "body, match",
        [
            (b"not json", "not JSON"),
            (json.dumps({"data": []}).encode(), "expected one image"),
            (json.dumps({"data": [{"url": "http://x"}]}).encode(), "not a PNG"),
            (json.dumps({"data": [{"b64_json": "%%%"}]}).encode(), "not base64"),
            (
                json.dumps({"data": [{"b64_json": base64.b64encode(b"\xff\xd8\xff\xe0jpeg").decode()}]}).encode(),
                "not a PNG",
            ),
        ],
    )
    def test_an_answer_that_is_not_one_png_is_not_retried(self, engine_factory, body, match):
        engine = engine_factory(_Reply(body=body))

        with pytest.raises(NonRetryableError, match=match):
            asyncio.run(_client(engine.url).generate_image(_REQUEST))
        assert len(engine.requests) == 1


class TestConcurrency:
    def test_the_cap_bounds_requests_in_flight(self, engine_factory):
        engine = engine_factory(*[_Reply(delay_secs=0.2)] * 6)
        client = _client(engine.url, max_concurrency=2)

        async def run() -> list[bytes]:
            return await asyncio.gather(*(client.generate_image(_REQUEST) for _ in range(6)))

        assert asyncio.run(run()) == [_png(64, 32)] * 6
        assert engine.max_in_flight == 2


class TestFactory:
    def test_the_named_models_router_and_request_settings_are_used(self, engine_factory):
        generator, policy = engine_factory(), engine_factory()
        args = _args(
            {"policy": _host_port(policy.url), "generator": _host_port(generator.url)},
            _generator(request_defaults={"width": 64, "height": 32}, request_timeout_secs=12.0),
        )

        client = image_generation_client(args, "generator")
        asyncio.run(client.generate_image(ImageRequest(prompt="a red cube", seed=1)))

        assert len(generator.requests) == 1 and policy.requests == []
        assert (generator.requests[0]["width"], generator.requests[0]["height"]) == (64, 32)
        assert client._timeout_secs == 12.0

    def test_explicit_arguments_win_over_the_models_settings(self):
        args = _args({"generator": ("127.0.0.1", 1)}, _generator(request_timeout_secs=12.0))

        assert image_generation_client(args, "generator", timeout_secs=5.0)._timeout_secs == 5.0

    def test_a_model_without_settings_gets_the_clients_defaults(self):
        args = _args({"generator": ("127.0.0.1", 1)})

        assert image_generation_client(args, "generator")._timeout_secs == 300.0

    def test_an_unknown_model_never_falls_back_to_the_policy(self):
        args = _args({"policy": ("127.0.0.1", 1)})

        with pytest.raises(NonRetryableError, match=r"'generator'.*\['policy'\]"):
            image_generation_client(args, "generator", timeout_secs=5.0)

    def test_an_ipv6_router_is_bracketed(self):
        args = _args({"generator": ("::1", 30000)})

        client = image_generation_client(args, "generator", timeout_secs=5.0)

        assert client.url == "http://[::1]:30000/v1/images/generations"


def _generator(**settings) -> ModelConfig:
    return ModelConfig(
        name="generator", model_path="/models/z-image", server_groups=[], update_weights=False, **settings
    )


def _args(routers: dict, *models: ModelConfig) -> SimpleNamespace:
    policy_host, policy_port = routers.get("policy", ("127.0.0.1", 1))
    return SimpleNamespace(
        sglang_model_routers=routers,
        sglang_router_ip=policy_host,
        sglang_router_port=policy_port,
        sglang=make_sglang_config().model_copy(update={"models": list(models)}),
    )


def test_the_module_does_not_import_torch():
    code = (
        "import sys, miles.rollout.generate_utils.image_generation\n" "sys.exit(1 if 'torch' in sys.modules else 0)\n"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def _host_port(url: str) -> tuple[str, int]:
    host, port = url.removeprefix("http://").rsplit(":", 1)
    return host, int(port)
