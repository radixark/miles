import asyncio
import logging
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.backends.sglang_utils.sglang_api_client import (
    WorkerType,
    resolve_rollout_abort_headers,
    validate_sglang_abort_auth,
)
from miles.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig
from miles.rollout.inference_rollout import inference_rollout_train
from miles.utils.output_store.plan import StorePlanError


class TestAbort:
    @pytest.mark.parametrize("controller_fails", [False, True])
    async def test_dynamo_aborts_managed_engines_and_still_runs_cleanup(self, monkeypatch, controller_fails):
        args = Namespace(
            partial_rollout=True,
            dynamo_config=object(),
            sglang_router_ip="train-a",
            sglang_router_port=8000,
            sglang_model_routers={
                "policy-a": ("train-a", 8000),
                "policy-b": ("train-b", 8000),
                "eval": ("eval", 8000),
            },
        )
        controller = SimpleNamespace(abort_model=AsyncMock())
        if controller_fails:
            controller.abort_model.side_effect = ConnectionError("controller unavailable")
        provider = SimpleNamespace(get_handle=Mock(return_value=controller))
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=provider)
        discover = AsyncMock(side_effect=AssertionError("Dynamo has no SGLang /workers endpoint"))
        hook = AsyncMock()
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", discover)
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", hook)
        sample = SimpleNamespace(response="partial", metadata={})

        async def partial_group():
            return [sample]

        pending = asyncio.create_task(partial_group())
        result = await inference_rollout_train.abort(state, {pending}, rollout_id=17)

        controller.abort_model.assert_awaited_once_with(model_id="policy-a")
        provider.get_handle.assert_called_once_with(inference_rollout_train.inference_controller_worker_name())
        discover.assert_not_awaited()
        hook.assert_awaited_once_with(args)
        assert result == [[sample]]
        assert sample.metadata["start_rollout_id"] == 17

    async def test_dynamo_requires_the_controller_provider_before_router_discovery(self, monkeypatch):
        state = SimpleNamespace(
            args=Namespace(dynamo_config=object()), aborted=False, inference_controller_provider=None
        )
        discover = AsyncMock()
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", discover)

        with pytest.raises(ValueError, match="inference-controller provider"):
            await inference_rollout_train.abort(state, set(), rollout_id=0)
        discover.assert_not_awaited()

    @pytest.mark.parametrize("routers", [None, {}, {"a": ("router", 8000), "b": ("router", 8000)}])
    async def test_dynamo_refuses_unknown_or_ambiguous_router_scope(self, monkeypatch, routers):
        controller = SimpleNamespace(abort_model=AsyncMock(), abort_all=AsyncMock())
        state = SimpleNamespace(
            args=Namespace(
                dynamo_config=object(),
                sglang_router_ip="router",
                sglang_router_port=8000,
                sglang_model_routers=routers,
            ),
            aborted=False,
            inference_controller_provider=SimpleNamespace(get_handle=Mock(return_value=controller)),
        )
        with pytest.raises(ValueError, match="Dynamo abort requires"):
            await inference_rollout_train.abort(state, set(), rollout_id=0)
        controller.abort_model.assert_not_awaited()
        controller.abort_all.assert_not_awaited()

    async def test_one_unresponsive_worker_does_not_stop_abort_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """One failed worker abort still runs the agent hook and returns pending partial groups."""
        args = Namespace(
            partial_rollout=True,
            dynamo_config=None,
            rollout_external=False,
            sglang=make_sglang_config(api_key="test-api", admin_api_key="test-admin"),
            sglang_model_routers=None,
            sglang_router_ip="router",
            sglang_router_port=30000,
        )
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=None)
        sample = SimpleNamespace(response="partial", metadata={})
        hook_calls: list[Namespace] = []
        posted_calls: list[tuple[str, dict[str, str] | None]] = []
        hook_finished = asyncio.Event()

        async def fake_get(url: str) -> dict[str, list[dict[str, str]]]:
            return {"workers": [{"url": "http://healthy"}, {"url": "http://unresponsive"}]}

        async def fake_post(url: str, payload: dict[str, bool], *, headers: dict[str, str] | None = None) -> None:
            assert payload == {"abort_all": True}
            posted_calls.append((url, headers))
            if "unresponsive" in url:
                raise ConnectionError("worker cannot answer")

        async def fake_agent_abort_hook(hook_args: Namespace) -> None:
            hook_calls.append(hook_args)
            hook_finished.set()

        async def finish_group() -> list[SimpleNamespace]:
            await hook_finished.wait()
            return [sample]

        pending = asyncio.create_task(finish_group())
        await asyncio.sleep(0)
        monkeypatch.setattr(inference_rollout_train, "get", fake_get)
        monkeypatch.setattr(inference_rollout_train, "post", fake_post)
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", fake_agent_abort_hook)

        with caplog.at_level(logging.WARNING, logger=inference_rollout_train.__name__):
            aborted_groups = await inference_rollout_train.abort(state, {pending}, rollout_id=17)

        expected_headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": "Bearer test-admin",
        }
        assert posted_calls == [
            ("http://healthy/abort_request", expected_headers),
            ("http://unresponsive/abort_request", expected_headers),
        ]
        assert hook_calls == [args]
        assert aborted_groups == [[sample]]
        assert sample.metadata["start_rollout_id"] == 17
        assert "Failed to abort worker at http://unresponsive: worker cannot answer" in caplog.text

    def test_abort_headers_respect_group_overrides_model_router_and_external_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Per-group overrides win for the router's model; SGLANG_ADMIN_API_KEY applies only to external engines."""
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "env-admin")
        group_a = ServerGroupConfig(
            worker_type=WorkerType.REGULAR,
            num_gpus_per_engine=1,
            pp_size=1,
            needs_offload=False,
            overrides={"admin_api_key": "group-a-admin"},
        )
        group_b = ServerGroupConfig(
            worker_type=WorkerType.REGULAR,
            num_gpus_per_engine=1,
            pp_size=1,
            needs_offload=False,
            overrides={},
        )
        cfg = SglangConfig(
            models=[
                ModelConfig(name="policy-a", model_path=None, server_groups=[group_a], update_weights=True),
                ModelConfig(name="policy-b", model_path=None, server_groups=[group_b], update_weights=True),
            ],
            base_args={"api_key": "base-api", "admin_api_key": None},
        )
        routers = {"policy-a": ("router-a", 8000), "policy-b": ("router-b", 8000)}

        # Policy A uses its group override; Miles-launched Policy B ignores SGLANG_ADMIN_API_KEY and falls back to api_key.
        headers_a = resolve_rollout_abort_headers(
            Namespace(
                sglang=cfg,
                sglang_model_routers=routers,
                sglang_router_ip="router-a",
                sglang_router_port=8000,
                rollout_external=False,
            )
        )
        headers_b = resolve_rollout_abort_headers(
            Namespace(
                sglang=cfg,
                sglang_model_routers=routers,
                sglang_router_ip="router-b",
                sglang_router_port=8000,
                rollout_external=False,
            )
        )
        headers_ext = resolve_rollout_abort_headers(
            Namespace(
                sglang=make_sglang_config(api_key="base-api", admin_api_key=None),
                sglang_model_routers=None,
                sglang_router_ip="router",
                sglang_router_port=8000,
                rollout_external=True,
            )
        )
        headers_none = resolve_rollout_abort_headers(
            Namespace(
                sglang=make_sglang_config(api_key=None, admin_api_key=None),
                sglang_model_routers=None,
                sglang_router_ip="router",
                sglang_router_port=8000,
                rollout_external=False,
            )
        )

        assert headers_a is not None and headers_a["Authorization"] == "Bearer group-a-admin"
        assert headers_b is not None and headers_b["Authorization"] == "Bearer base-api"
        assert headers_ext is not None and headers_ext["Authorization"] == "Bearer env-admin"
        assert headers_none is None

    def test_abort_headers_reject_conflicting_group_credentials(self) -> None:
        prefill = ServerGroupConfig(
            worker_type=WorkerType.PREFILL,
            num_gpus_per_engine=1,
            pp_size=1,
            needs_offload=False,
            overrides={"admin_api_key": "secret-a"},
        )
        decode = ServerGroupConfig(
            worker_type=WorkerType.DECODE,
            num_gpus_per_engine=1,
            pp_size=1,
            needs_offload=False,
            overrides={"admin_api_key": "secret-b"},
        )
        cfg = SglangConfig(
            models=[
                ModelConfig(name="default", model_path=None, server_groups=[prefill, decode], update_weights=True)
            ],
            base_args={"api_key": None, "admin_api_key": None},
        )
        with pytest.raises(AssertionError, match="one effective SGLang auth token") as exc_info:
            validate_sglang_abort_auth(cfg)
        assert "secret-a" not in str(exc_info.value) and "secret-b" not in str(exc_info.value)
        with pytest.raises(AssertionError, match="one effective SGLang auth token") as exc_info:
            resolve_rollout_abort_headers(
                Namespace(
                    sglang=cfg,
                    sglang_model_routers=None,
                    sglang_router_ip="router",
                    sglang_router_port=8000,
                    rollout_external=False,
                )
            )
        assert "secret-a" not in str(exc_info.value) and "secret-b" not in str(exc_info.value)

        frozen_eval_cfg = SglangConfig(
            models=[
                ModelConfig(name="actor", model_path=None, server_groups=[prefill], update_weights=True),
                ModelConfig(name="eval", model_path="/eval", server_groups=[prefill, decode], update_weights=False),
            ],
            base_args={"api_key": None, "admin_api_key": None},
        )
        validate_sglang_abort_auth(frozen_eval_cfg)


class TestGroupErrors:
    async def test_a_non_retryable_group_error_stops_the_rollout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A broken contract fails every group the same way: raise instead of resubmitting forever."""
        args = Namespace(
            rollout_global_dataset=True,
            dynamic_sampling_filter_path=None,
            rollout_batch_size=1,
            n_samples_per_prompt=1,
            over_sampling_batch_size=1,
        )
        submitted: list[asyncio.Task] = []

        async def failing_group() -> list:
            raise StorePlanError("the request asked for routed_experts, but the response's output store ref has none")

        def fake_submit(state, samples, callback) -> list[asyncio.Task]:
            submitted.append(asyncio.ensure_future(failing_group()))
            return submitted[-1:]

        class Scheduler:
            sample_done_callback = None

            def has_capacity(self, *, pending_groups: int, group_budget: int) -> bool:
                # Bounded, so a loop that swallows the error ends instead of resubmitting forever.
                return pending_groups == 0 and len(submitted) < 3

            def on_submit(self, samples) -> None:
                pass

            async def wait_for_progress(self, pendings):
                return await asyncio.wait(pendings)

        async def no_dumper(args) -> None:
            pass

        monkeypatch.setattr(inference_rollout_train.dumper_utils, "configure_sglang", no_dumper)
        monkeypatch.setattr(inference_rollout_train, "load_function", lambda path: None)
        monkeypatch.setattr(inference_rollout_train, "make_submission_scheduler", lambda args, default: Scheduler())
        monkeypatch.setattr(inference_rollout_train, "submit_generate_tasks", fake_submit)

        with pytest.raises(StorePlanError):
            await inference_rollout_train.generate_rollout_async(SimpleNamespace(args=args), 0, lambda n: [[None]])
        assert len(submitted) == 1
