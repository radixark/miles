import asyncio
import copy
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.router.dynamo.serving_registry import DynamoServingRegistry
from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.workers.worker_spec import HostAndPort


async def _register(registry, *, worker_url, weight_version):
    await registry.register(
        worker_url=worker_url, worker_type=WorkerType.REGULAR, bootstrap_port=None, weight_version=weight_version
    )


@pytest.fixture
async def admission(monkeypatch):
    status = {
        "status": "ok",
        "session": "sidecar-1",
        "revision": 0,
        "applied_revision": 0,
        "published": False,
        "admitted": False,
        "engine_ready": True,
        "last_error": None,
        "observed": {"engine_instance_id": 1, "observation_epoch": 1, "weight_version": "5"},
        "expected": None,
    }
    calls = []

    def handle(request):
        action = request.url.path.rsplit("/", 1)[1]
        payload = json.loads(request.content)
        calls.append((action, payload))
        if action != "status":
            assert payload["session"] == status["session"]
            assert payload["revision"] > status["revision"]
            status.update(
                revision=payload["revision"],
                applied_revision=payload["revision"],
                admitted=action == "admit",
                published=action == "admit",
                expected=payload.get("expected"),
            )
        return httpx.Response(200, json=copy.deepcopy(status))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(GeneralHttpClientProvider, "client", lambda: client)
    provider = AsyncMock()
    provider.get_addrs.return_value = {"dynamo_system": HostAndPort(host="127.0.0.1", port=15000)}
    registry = DynamoServingRegistry(provider=provider, worker_name="engine-0", api_key=None, timeout_seconds=0.1)
    yield registry, status, calls
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [WorkerType.REGULAR, WorkerType.PREFILL, WorkerType.DECODE])
async def test_update_withdraws_then_admits_trainer_version(admission, role):
    registry, status, calls = admission
    await registry.unregister(worker_url="http://engine:8000")
    assert status["admitted"] is False
    await registry.register(worker_url="http://engine:8000", worker_type=role, bootstrap_port=None, weight_version="5")
    assert [action for action, _ in calls if action != "status"] == ["withdraw", "admit"]
    assert status["expected"]["weight_version"] == "5"
    assert status["published"] is True


@pytest.mark.asyncio
async def test_wrong_version_is_not_admitted(admission):
    registry, status, calls = admission
    with pytest.raises((RuntimeError, TimeoutError)):
        await _register(registry, worker_url="http://engine:8000", weight_version="6")
    assert not any(action == "admit" for action, _ in calls)


@pytest.mark.asyncio
async def test_restart_requires_new_session_and_explicit_approval(admission):
    registry, status, calls = admission
    await _register(registry, worker_url="http://engine:8000", weight_version="5")
    status.update(session="sidecar-2", revision=0, applied_revision=0, admitted=False, published=False)
    status["observed"]["engine_instance_id"] = 2
    with pytest.raises(RuntimeError, match="reconciled"):
        await _register(registry, worker_url="http://engine:8000", weight_version="5")
    replacement = DynamoServingRegistry(
        provider=registry.provider, worker_name="engine-0", api_key=None, timeout_seconds=0.1
    )
    await _register(replacement, worker_url="http://engine:8000", weight_version="5")
    commands = [payload for action, payload in calls if action == "admit"]
    assert commands[-1]["session"] == "sidecar-2"
    assert commands[-1]["expected"]["engine_instance_id"] == 2


@pytest.mark.asyncio
async def test_training_register_requires_an_explicit_trainer_version(admission):
    registry, status, calls = admission
    with pytest.raises(ValueError, match="completed weight version"):
        await registry.register(worker_url="http://engine:8000", worker_type=WorkerType.REGULAR, bootstrap_port=None)
    assert calls == []


@pytest.mark.asyncio
async def test_lost_grant_reaches_native_health_check(admission):
    registry, status, calls = admission
    await _register(registry, worker_url="http://engine:8000", weight_version="5")
    await registry.check_health(worker_url="http://engine:8000", serving=True)
    status.update(admitted=False, published=False)
    with pytest.raises(RuntimeError, match="revoked"):
        await registry.check_health(worker_url="http://engine:8000", serving=True)


@pytest.mark.asyncio
async def test_started_sidecar_can_lag_engine_readiness(admission, monkeypatch):
    registry, status, calls = admission
    original = GeneralHttpClientProvider.client()
    post = original.post
    attempts = 0

    async def late_start(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("sidecar is still starting")
        return await post(*args, **kwargs)

    monkeypatch.setattr(original, "post", late_start)
    monkeypatch.setattr("miles.router.dynamo.serving_registry.asyncio.sleep", AsyncMock())
    await _register(registry, worker_url="http://engine:8000", weight_version="5")
    assert status["published"] is True


@pytest.mark.asyncio
async def test_rollout_only_update_admits_the_engine_reported_version(admission, monkeypatch):
    registry, status, calls = admission
    registry.require_trainer_version = False
    monkeypatch.setattr(
        "miles.router.dynamo.serving_registry.SGLangApiClient.get_weight_version", AsyncMock(return_value="5")
    )

    await registry.unregister(worker_url="http://engine:8000")
    await _register(registry, worker_url="http://engine:8000", weight_version=None)

    assert [action for action, _ in calls if action != "status"] == ["withdraw", "admit"]
    assert status["published"] is True
    assert status["expected"]["weight_version"] == "5"


@pytest.mark.asyncio
async def test_normal_training_rejects_a_missing_first_version(admission):
    registry, status, calls = admission
    with pytest.raises(ValueError, match="completed weight version"):
        await _register(registry, worker_url="http://engine:8000", weight_version=None)
    assert not any(action == "admit" for action, _ in calls)
    assert status["published"] is False


@pytest.mark.parametrize("engine_version", [None, ""])
@pytest.mark.asyncio
async def test_rollout_only_rejects_an_empty_engine_version(admission, monkeypatch, engine_version):
    registry, status, calls = admission
    registry.require_trainer_version = False
    monkeypatch.setattr(
        "miles.router.dynamo.serving_registry.SGLangApiClient.get_weight_version",
        AsyncMock(return_value=engine_version),
    )
    with pytest.raises(ValueError, match="non-empty weight version"):
        await _register(registry, worker_url="http://engine:8000", weight_version=None)
    assert not any(action == "admit" for action, _ in calls)
    assert status["published"] is False


@pytest.fixture
def route_errors(admission, monkeypatch):
    client = GeneralHttpClientProvider.client()
    original_post = client.post

    def install(codes):
        responses = iter(codes)

        async def post(url, **kwargs):
            code = next(responses, 200)
            if code != 200:
                return httpx.Response(code, request=httpx.Request("POST", url))
            return await original_post(url, **kwargs)

        monkeypatch.setattr(client, "post", post)

    return install


@pytest.mark.asyncio
async def test_initial_status_404_waits_for_the_admission_route(admission, route_errors):
    registry, status, calls = admission
    registry.timeout_seconds = 1
    route_errors([404])
    await registry.unregister(worker_url="http://engine:8000")
    assert registry._session == "sidecar-1"
    assert [action for action, _ in calls if action != "status"] == ["withdraw"]


@pytest.mark.asyncio
async def test_established_session_status_404_is_not_retried(admission, route_errors):
    registry, status, calls = admission
    await _register(registry, worker_url="http://engine:8000", weight_version="5")
    route_errors([404])
    with pytest.raises(httpx.HTTPStatusError) as error:
        await registry.unregister(worker_url="http://engine:8000")
    assert error.value.response.status_code == 404
    assert [action for action, _ in calls if action != "status"] == ["admit"]


@pytest.mark.asyncio
async def test_mutation_404_is_not_retried_as_route_readiness(admission, route_errors):
    registry, status, calls = admission
    route_errors([200, 404])
    with pytest.raises(httpx.HTTPStatusError) as error:
        await registry.unregister(worker_url="http://engine:8000")
    assert error.value.response.status_code == 404
    assert not any(action == "withdraw" for action, _ in calls)


@pytest.mark.asyncio
async def test_initial_status_404_is_bounded_by_the_control_deadline(admission, route_errors):
    registry, status, calls = admission
    registry.timeout_seconds = 0.01
    route_errors([404] * 20)
    with pytest.raises(TimeoutError):
        await registry.unregister(worker_url="http://engine:8000")
    assert registry._session is None
    assert not any(action in {"admit", "withdraw"} for action, _ in calls)


@pytest.mark.asyncio
async def test_initial_authentication_failure_is_not_route_readiness(admission, route_errors):
    registry, status, calls = admission
    route_errors([401])
    with pytest.raises(httpx.HTTPStatusError) as error:
        await registry.unregister(worker_url="http://engine:8000")
    assert error.value.response.status_code == 401
    assert registry._session is None


@pytest.mark.parametrize("action", ["admit", "withdraw"])
@pytest.mark.parametrize("code", [400, 409, 500])
@pytest.mark.asyncio
async def test_mutation_rejections_fail_once_with_the_server_reason(admission, monkeypatch, action, code):
    registry, status, calls = admission
    client = GeneralHttpClientProvider.client()
    original_post = client.post
    commands = []

    async def reject(url, **kwargs):
        if url.endswith(f"/{action}"):
            commands.append(copy.deepcopy(kwargs["json"]))
            return httpx.Response(
                code, json={"message": "sidecar session mismatch"}, request=httpx.Request("POST", url)
            )
        return await original_post(url, **kwargs)

    monkeypatch.setattr(client, "post", reject)
    with pytest.raises(httpx.HTTPStatusError, match="sidecar session mismatch") as error:
        await registry._change_admission(admit=action == "admit", expected_version="5")
    assert error.value.response.status_code == code
    assert len(commands) == 1
    assert registry._session == "sidecar-1"


@pytest.mark.parametrize("failure", ["status-500", "mutation-503", "lost-mutation-response"])
@pytest.mark.asyncio
async def test_safe_retries_keep_the_original_command(admission, monkeypatch, failure):
    registry, status, calls = admission
    registry.timeout_seconds = 1
    client = GeneralHttpClientProvider.client()
    original_post = client.post
    attempts = []
    failed = False

    async def transient(url, **kwargs):
        nonlocal failed
        action = url.rsplit("/", 1)[1]
        if action == "withdraw":
            attempts.append(copy.deepcopy(kwargs["json"]))
        if not failed and action == ("status" if failure == "status-500" else "withdraw"):
            failed = True
            if failure == "lost-mutation-response":
                # The command reached the sidecar, but its response did not reach Miles.
                await original_post(url, **kwargs)
                raise httpx.ReadError("reply lost")
            return httpx.Response(500 if action == "status" else 503, request=httpx.Request("POST", url))
        if failure == "lost-mutation-response" and action == "withdraw":
            return httpx.Response(200, json=copy.deepcopy(status), request=httpx.Request("POST", url))
        return await original_post(url, **kwargs)

    monkeypatch.setattr(client, "post", transient)
    await registry.unregister(worker_url="http://engine:8000")
    expected = {"session": "sidecar-1", "revision": 1}
    assert attempts == [expected] * (1 if failure == "status-500" else 2)


@pytest.mark.asyncio
async def test_control_deadline_retains_last_server_error(admission, monkeypatch):
    registry, status, calls = admission
    registry.timeout_seconds = 0.01

    async def unavailable(url, **kwargs):
        return httpx.Response(503, text="admission is shutting down", request=httpx.Request("POST", url))

    monkeypatch.setattr(GeneralHttpClientProvider.client(), "post", unavailable)
    with pytest.raises(TimeoutError, match="admission is shutting down") as error:
        await registry.unregister(worker_url="http://engine:8000")
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.asyncio
async def test_external_cancellation_is_not_replaced_with_a_timeout(admission, monkeypatch):
    registry, status, calls = admission
    waiting = asyncio.Event()

    async def cancelled(url, **kwargs):
        waiting.set()
        await asyncio.Future()

    monkeypatch.setattr(GeneralHttpClientProvider.client(), "post", cancelled)
    task = asyncio.create_task(registry.unregister(worker_url="http://engine:8000"))
    await asyncio.wait_for(waiting.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_confirmed_withdrawal_cleanup_does_not_need_a_live_sidecar(admission, monkeypatch):
    registry, status, calls = admission
    await registry.unregister(worker_url="http://engine:8000")
    monkeypatch.setattr(GeneralHttpClientProvider.client(), "post", AsyncMock(side_effect=httpx.ConnectError("gone")))
    await registry.unregister(worker_url="http://engine:8000")
    assert [action for action, _ in calls if action != "status"] == ["withdraw"]


@pytest.mark.asyncio
async def test_uncertain_admit_is_withdrawn_before_the_error_returns(admission, monkeypatch):
    registry, status, calls = admission
    registry.timeout_seconds = 0.01
    client = GeneralHttpClientProvider.client()
    original = client.post
    sent = False

    async def lose_admit_replies(url, **kwargs):
        nonlocal sent
        if url.endswith("/admit"):
            if not sent:
                await original(url, **kwargs)
                sent = True
            raise httpx.ReadError("admit reply lost")
        return await original(url, **kwargs)

    monkeypatch.setattr(client, "post", lose_admit_replies)
    with pytest.raises(TimeoutError, match="admit reply lost"):
        await _register(registry, worker_url="http://engine:8000", weight_version="5")
    assert status["published"] is False
    assert [action for action, _ in calls if action != "status"] == ["admit", "withdraw"]
    await registry.unregister(worker_url="http://engine:8000")
    assert len([action for action, _ in calls if action == "withdraw"]) == 1


@pytest.mark.asyncio
async def test_cancelled_admit_withdraws_possible_publication(admission, monkeypatch):
    registry, status, calls = admission
    registry.timeout_seconds = 1
    client = GeneralHttpClientProvider.client()
    original = client.post
    published = asyncio.Event()

    async def block_admit_reply(url, **kwargs):
        result = await original(url, **kwargs)
        if url.endswith("/admit"):
            published.set()
            await asyncio.Future()
        return result

    monkeypatch.setattr(client, "post", block_admit_reply)
    task = asyncio.create_task(_register(registry, worker_url="http://engine:8000", weight_version="5"))
    await asyncio.wait_for(published.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert status["published"] is False
    assert [action for action, _ in calls if action != "status"] == ["admit", "withdraw"]
