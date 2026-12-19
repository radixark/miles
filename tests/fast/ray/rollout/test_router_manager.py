from __future__ import annotations

import asyncio
from argparse import Namespace
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import pytest
from tests.fast.ray.rollout.conftest import make_args

import miles.ray.rollout.router_manager as router_manager
from miles.ray.rollout.router_manager import resolve_router_addrs, wait_router_ready, wait_session_server_ready
from miles.rollout.session.types import SessionServerInstance
from miles.utils.workers.worker_spec import HostAndPort, NamedHostAndPorts

_TWO_MODEL_CONFIG = """\
sglang:
  - name: actor
    server_groups:
      - worker_type: regular
        num_gpus: 8
        num_gpus_per_engine: 2
  - name: ref
    model_path: /fake/ref-model
    update_weights: false
    server_groups:
      - worker_type: regular
        num_gpus: 4
        num_gpus_per_engine: 4
"""


_EVAL_FIRST_CONFIG = """\
sglang:
  - name: eval
    model_path: /fake/eval-model
    update_weights: false
    server_groups:
      - worker_type: regular
        num_gpus: 4
        num_gpus_per_engine: 4
  - name: actor
    server_groups:
      - worker_type: regular
        num_gpus: 8
        num_gpus_per_engine: 2
"""


def _make_two_model_args(tmp_path: Path) -> Namespace:
    config_path = tmp_path / "sglang_config.yaml"
    config_path.write_text(_TWO_MODEL_CONFIG)
    return make_args(
        sglang_config=str(config_path),
        rollout_num_gpus=12,
        num_gpus_per_node=8,
        sglang_router_ip=None,
        sglang_router_port=None,
        sglang_model_routers=None,
    )


_ROUTER_PROVIDERS = [object()]


class TestResolveRouterAddrs:
    async def test_all_model_routers_are_waited_concurrently(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """All model router waits start before either router becomes ready."""
        args = _make_two_model_args(tmp_path)
        started = [asyncio.Event(), asyncio.Event()]
        released = [asyncio.Event(), asyncio.Event()]
        probed: list[tuple[str, int]] = []

        class _FakeProvider:
            def __init__(self, model_idx: int) -> None:
                self.model_idx = model_idx

            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                started[self.model_idx].set()
                await released[self.model_idx].wait()
                return {"primary": HostAndPort(host="10.0.0.9", port=30000 + self.model_idx)}

        async def _probe(host: str, port: int, *, timeout: float) -> None:
            probed.append((host, port))

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_tcp_ready_async", _probe)
        task = asyncio.create_task(resolve_router_addrs(args, router_providers=[_FakeProvider(0), _FakeProvider(1)]))

        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), timeout=1.0)
        finally:
            for event in released:
                event.set()
            await task

        assert probed == [("10.0.0.9", 30000), ("10.0.0.9", 30001)]

    async def test_records_every_models_router_on_args(self, monkeypatch):
        """The driver-visible router contract (primary ip/port, per-model map) is written exactly once, here."""
        args = make_args(sglang_router_ip=None, sglang_router_port=None, sglang_model_routers=None)

        async def _fake_wait_router_ready(*, model_idx: int, provider) -> HostAndPort:
            return HostAndPort(host="10.0.0.9", port=30000 + model_idx)

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_router_ready", _fake_wait_router_ready)

        router_addrs = await resolve_router_addrs(args, router_providers=_ROUTER_PROVIDERS)

        assert router_addrs == {"default": HostAndPort(host="10.0.0.9", port=30000)}
        assert (args.sglang_router_ip, args.sglang_router_port) == ("10.0.0.9", 30000)
        assert args.sglang_model_routers == {"default": ("10.0.0.9", 30000)}

    async def test_resolving_again_in_the_same_process_answers_from_the_record(self, monkeypatch):
        """The driver and an in-process controller may both resolve; the second call must not re-wait."""
        args = make_args(sglang_router_ip=None, sglang_router_port=None, sglang_model_routers=None)
        waited: list[int] = []

        async def _fake_wait_router_ready(*, model_idx: int, provider) -> HostAndPort:
            waited.append(model_idx)
            return HostAndPort(host="10.0.0.9", port=30000 + model_idx)

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_router_ready", _fake_wait_router_ready)

        first = await resolve_router_addrs(args, router_providers=_ROUTER_PROVIDERS)
        second = await resolve_router_addrs(args, router_providers=_ROUTER_PROVIDERS)

        assert second == first
        assert waited == [0]

    async def test_every_model_gets_its_own_router_and_model_zero_is_the_primary(self, monkeypatch, tmp_path: Path):
        """Each model has its own router, and the driver-wide ip/port must be the first model's, not the last."""
        args = _make_two_model_args(tmp_path)
        waited: list[int] = []

        providers: list[object] = []
        two_model_providers = [object(), object()]

        async def _fake_wait_router_ready(*, model_idx: int, provider) -> HostAndPort:
            waited.append(model_idx)
            providers.append(provider)
            return HostAndPort(host="10.0.0.9", port=30000 + model_idx)

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_router_ready", _fake_wait_router_ready)

        router_addrs = await resolve_router_addrs(args, router_providers=two_model_providers)

        assert waited == [0, 1]
        assert providers == two_model_providers
        assert router_addrs == {
            "actor": HostAndPort(host="10.0.0.9", port=30000),
            "ref": HostAndPort(host="10.0.0.9", port=30001),
        }
        assert args.sglang_model_routers == {"actor": ("10.0.0.9", 30000), "ref": ("10.0.0.9", 30001)}
        assert (args.sglang_router_ip, args.sglang_router_port) == ("10.0.0.9", 30000)

    async def test_the_policy_is_the_primary_even_after_an_eval_model(self, monkeypatch, tmp_path: Path):
        config_path = tmp_path / "sglang_config.yaml"
        config_path.write_text(_EVAL_FIRST_CONFIG)
        args = make_args(
            sglang_config=str(config_path),
            rollout_num_gpus=8,
            num_gpus_per_node=8,
            eval_num_gpus=4,
            sglang_router_ip=None,
            sglang_router_port=None,
            sglang_model_routers=None,
        )

        async def _fake_wait_router_ready(*, model_idx: int, provider) -> HostAndPort:
            return HostAndPort(host="10.0.0.9", port=30000 + model_idx)

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_router_ready", _fake_wait_router_ready)

        await resolve_router_addrs(args, router_providers=[object(), object()])

        assert [model.role for model in args.sglang.models] == ["eval", "policy"]
        assert (args.sglang_router_ip, args.sglang_router_port) == ("10.0.0.9", 30001)

    async def test_an_externally_configured_router_is_rejected(self):
        """External router mode was removed, so a pre-set router address means a misconfigured run."""
        args = make_args(sglang_router_ip="10.0.0.1", sglang_router_port=3000, sglang_model_routers=None)

        with pytest.raises(AssertionError, match="external router mode was removed"):
            await resolve_router_addrs(args, router_providers=_ROUTER_PROVIDERS)


class TestRouterProvidersPerModel:
    async def test_a_multi_model_run_needs_one_provider_per_model(self, tmp_path: Path):
        """One provider answers for exactly one pool, so reusing model zero's would look up the wrong router."""
        args = _make_two_model_args(tmp_path)

        with pytest.raises(AssertionError, match="its own provider"):
            await resolve_router_addrs(args, router_providers=_ROUTER_PROVIDERS)


def _recording_probe(waited: list[tuple[str, int]]) -> Callable[..., Coroutine[Any, Any, None]]:
    async def _probe(host: str, port: int, timeout: float) -> None:
        waited.append((host, port))

    return _probe


class TestWaitRouterReady:
    async def test_returns_the_provider_addr_after_the_tcp_wait(self, monkeypatch):
        """The router address is looked up from the worker manager by the spec worker name."""
        requested: list[str] = []

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                requested.append(worker_name)
                return {"primary": HostAndPort(host="10.0.0.9", port=12345)}

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        addr = await wait_router_ready(model_idx=1, provider=_FakeProvider())

        assert requested == ["inference-router-1-00000-00000"]
        assert waited == [("10.0.0.9", 12345)]
        assert addr == HostAndPort(host="10.0.0.9", port=12345)

    async def test_an_unreachable_router_port_fails_instead_of_returning_an_address(self, monkeypatch):
        """A router whose port never opens must fail startup rather than be reported ready."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                return {"primary": HostAndPort(host="10.0.0.9", port=12345)}

        async def _refuse(host: str, port: int, *, timeout: float) -> None:
            raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_tcp_ready_async", _refuse)

        with pytest.raises(RuntimeError, match="10.0.0.9:12345 not ready"):
            await wait_router_ready(model_idx=1, provider=_FakeProvider())

    async def test_a_failed_router_addr_lookup_fails_before_any_tcp_wait(self, monkeypatch):
        """A router the worker manager cannot resolve must abort startup, not be probed anyway."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                raise RuntimeError("router worker is not registered")

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        with pytest.raises(RuntimeError, match="not registered"):
            await wait_router_ready(model_idx=1, provider=_FakeProvider())
        assert waited == []


class TestWaitSessionServerReady:
    async def test_session_server_address_resolution_and_readiness_are_concurrent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """All address lookups and then all readiness probes start concurrently."""
        lookup_started = [asyncio.Event(), asyncio.Event()]
        lookups_released = asyncio.Event()
        probe_started = [asyncio.Event(), asyncio.Event()]
        probes_released = asyncio.Event()

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                index = int(worker_name.split("-")[2])
                lookup_started[index].set()
                await lookups_released.wait()
                return {"primary": HostAndPort(host="10.0.0.9", port=5005 + index)}

        async def _probe(host: str, port: int, *, timeout: float) -> None:
            index = port - 5005
            probe_started[index].set()
            await probes_released.wait()

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_tcp_ready_async", _probe)
        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=2,
            run_uuid="00112233445566aa",
        )
        task = asyncio.create_task(wait_session_server_ready(args, provider=_FakeProvider()))

        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in lookup_started)), timeout=1.0)
            lookups_released.set()
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in probe_started)), timeout=1.0)
        finally:
            lookups_released.set()
            probes_released.set()
            await task

    async def test_disabled_session_server_does_not_create_a_provider_or_publish_addresses(self, monkeypatch):
        """Disabling the session server publishes no addr / instance-id fields and resolves no addrs."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                raise AssertionError("the disabled branch must not resolve any addrs")

        args = make_args(use_session_server=False)
        await wait_session_server_ready(args, provider=_FakeProvider())

        assert not hasattr(args, "session_server_instances")

    async def test_enabled_without_hf_checkpoint_raises(self):
        """Enabling the session server without a tokenizer source fails fast."""
        args = make_args(use_session_server=True, hf_checkpoint=None)
        with pytest.raises(ValueError, match="hf-checkpoint"):
            await wait_session_server_ready(args, provider=None)

    @pytest.mark.parametrize("workers", [0, -1])
    async def test_a_non_positive_worker_count_is_rejected(self, workers):
        """A zero count published an empty address list, so the run only failed once a session was requested."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                raise AssertionError("a non-positive worker count must not resolve any addrs")

        args = make_args(use_session_server=True, hf_checkpoint="/fake/model", session_server_workers=workers)
        with pytest.raises(ValueError, match="session-server-workers"):
            await wait_session_server_ready(args, provider=_FakeProvider())

    async def test_publishes_the_manager_addrs_and_instance_ids(self, monkeypatch):
        """The driver-side contract (ip, ports, instance ids) comes from the worker manager addrs."""
        requested: list[str] = []

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                requested.append(worker_name)
                return {"primary": HostAndPort(host="10.0.0.9", port=5004 + len(requested))}

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=2,
            run_uuid="00112233445566aa",
        )
        await wait_session_server_ready(args, provider=_FakeProvider())

        assert requested == ["session-server-00000-00000", "session-server-00001-00000"]
        assert args.session_server_instances == [
            SessionServerInstance(addr="10.0.0.9:5005", instance_id="00112233445566aa-0"),
            SessionServerInstance(addr="10.0.0.9:5006", instance_id="00112233445566aa-1"),
        ]
        assert waited == [("10.0.0.9", 5005), ("10.0.0.9", 5006)]

    async def test_servers_on_different_hosts_are_each_addressed_in_full(self, monkeypatch):
        """Placement may spread the servers across hosts, so no instance may be addressed by a
        port under a host borrowed from another one."""

        class _FakeProvider:
            def __init__(self):
                self._counter = 0

            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                self._counter += 1
                return {"primary": HostAndPort(host=f"10.0.0.{self._counter}", port=5005)}

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=2,
            run_uuid="00112233445566aa",
        )
        await wait_session_server_ready(args, provider=_FakeProvider())

        assert args.session_server_instances == [
            SessionServerInstance(addr="10.0.0.1:5005", instance_id="00112233445566aa-0"),
            SessionServerInstance(addr="10.0.0.2:5005", instance_id="00112233445566aa-1"),
        ]
        assert waited == [("10.0.0.1", 5005), ("10.0.0.2", 5005)]

    async def test_instances_carry_each_host_external_address(self, monkeypatch):
        """Each instance keeps its own node's external address; a shared one would send agents to the wrong instance."""

        class _FakeProvider:
            def __init__(self):
                self._counter = 0

            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                self._counter += 1
                return {
                    "primary": HostAndPort(
                        host=f"10.0.0.{self._counter}",
                        port=5005,
                        external_host=f"100.64.0.{self._counter}",
                    )
                }

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=2,
            run_uuid="00112233445566aa",
        )
        await wait_session_server_ready(args, provider=_FakeProvider())

        assert args.session_server_instances == [
            SessionServerInstance(
                addr="10.0.0.1:5005", external_addr="100.64.0.1:5005", instance_id="00112233445566aa-0"
            ),
            SessionServerInstance(
                addr="10.0.0.2:5005", external_addr="100.64.0.2:5005", instance_id="00112233445566aa-1"
            ),
        ]
        # Readiness is the driver's own probe, so it runs against the cluster addresses.
        assert waited == [("10.0.0.1", 5005), ("10.0.0.2", 5005)]

    async def test_a_shared_external_host_publishes_every_instance_there(self, monkeypatch):
        """--session-server-external-host names every instance's external address; the driver keeps its own."""

        class _FakeProvider:
            def __init__(self):
                self._port = 5004

            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                self._port += 1
                return {"primary": HostAndPort(host="10.0.0.9", port=self._port)}

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=2,
            run_uuid="00112233445566aa",
            session_server_external_host="100.64.0.1",
        )
        await wait_session_server_ready(args, provider=_FakeProvider())

        assert [instance.external_addr for instance in args.session_server_instances] == [
            "100.64.0.1:5005",
            "100.64.0.1:5006",
        ]
        assert waited == [("10.0.0.9", 5005), ("10.0.0.9", 5006)]

    async def test_hosts_sharing_one_external_host_fail_before_any_readiness_wait(self, monkeypatch):
        """Instances on different hosts published at one external host would send agents to the wrong one."""

        class _FakeProvider:
            def __init__(self):
                self._counter = 0

            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                self._counter += 1
                return {
                    "primary": HostAndPort(
                        host=f"10.0.0.{self._counter}", port=5004 + self._counter, external_host="100.64.0.1"
                    )
                }

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=2,
            run_uuid="00112233445566aa",
        )
        with pytest.raises(ValueError, match="MILES_NODE_EXTERNAL_IP on each node"):
            await wait_session_server_ready(args, provider=_FakeProvider())

        assert waited == []

    async def test_one_unreachable_instance_fails_the_whole_readiness_wait(self, monkeypatch):
        """A single session server whose port never opens fails startup even if its siblings are up."""

        class _FakeProvider:
            def __init__(self):
                self._counter = 0

            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                self._counter += 1
                return {"primary": HostAndPort(host="10.0.0.9", port=5004 + self._counter)}

        async def _refuse_one(host: str, port: int, *, timeout: float) -> None:
            if port == 5006:
                raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_tcp_ready_async", _refuse_one)

        args = make_args(use_session_server=True, hf_checkpoint="/fake/model", session_server_workers=2)
        with pytest.raises(RuntimeError, match="10.0.0.9:5006 not ready"):
            await wait_session_server_ready(args, provider=_FakeProvider())

    async def test_a_failed_instance_addr_lookup_fails_before_any_tcp_wait(self, monkeypatch):
        """A session server the worker manager cannot resolve aborts startup before any TCP probe."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                raise RuntimeError("session-server worker is not registered")

        waited: list[tuple[str, int]] = []
        monkeypatch.setattr(
            "miles.ray.rollout.router_manager.wait_tcp_ready_async",
            _recording_probe(waited),
        )

        args = make_args(use_session_server=True, hf_checkpoint="/fake/model", session_server_workers=2)
        with pytest.raises(RuntimeError, match="not registered"):
            await wait_session_server_ready(args, provider=_FakeProvider())
        assert waited == []


class TestTheWaitCoversWhatEachServerDoesBeforeItBinds:
    async def test_a_session_server_is_given_longer_than_a_router(self, monkeypatch):
        """A router binds its port first thing. A session server imports transformers and loads the
        tokenizer and chat template first, and it is scheduled by the platform before any of that, so
        holding it to the router's budget reports a server that is merely still starting as unreachable."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                return {"primary": HostAndPort(host="10.0.0.9", port=5004)}

        budgets: list[float] = []

        async def record_budget(host, port, timeout) -> None:
            budgets.append(timeout)

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_tcp_ready_async", record_budget)

        await wait_router_ready(model_idx=0, provider=_FakeProvider())
        router_budget = budgets.pop()

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=1,
            run_uuid="00112233445566aa",
        )
        await wait_session_server_ready(args, provider=_FakeProvider())

        assert budgets == [router_manager._SESSION_SERVER_READY_TIMEOUT_SECONDS]
        assert budgets[0] > router_budget

    async def test_a_session_server_that_never_binds_still_fails(self, monkeypatch):
        """The budget is there to cover a slow start, not to wait out one that is never coming."""

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                return {"primary": HostAndPort(host="10.0.0.9", port=5004)}

        def _refuse(host: str, port: int, timeout: float) -> None:
            raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")

        monkeypatch.setattr("miles.ray.rollout.router_manager.wait_tcp_ready_async", _refuse)
        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=1,
            run_uuid="00112233445566aa",
        )

        with pytest.raises(RuntimeError, match="not ready after"):
            await wait_session_server_ready(args, provider=_FakeProvider())

    async def test_auth_without_a_resolvable_token_fails_before_address_lookup(self, monkeypatch):
        """A driver without the control token must fail startup before waiting on session servers."""
        monkeypatch.delenv("MILES_SESSION_SERVER_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("MILES_SESSION_SERVER_AUTH_TOKEN_FILE", raising=False)
        lookups: list[str] = []

        class _FakeProvider:
            async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
                lookups.append(worker_name)
                return {"primary": HostAndPort(host="10.0.0.9", port=5004)}

        args = make_args(
            use_session_server=True,
            hf_checkpoint="/fake/model",
            session_server_workers=1,
            session_server_auth=True,
        )

        with pytest.raises(ValueError, match="no control token"):
            await wait_session_server_ready(args, provider=_FakeProvider())
        assert lookups == []
