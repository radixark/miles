from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry, track_server_cell

from miles.ray.rollout.cell_state import CellAddrInfo, StatePendingWeights
from miles.ray.rollout.server_cell import ABORT_REQUEST_TIMEOUT_SECONDS, ServerCell, ServerCellMetadata
from miles.utils.http_utils import GeneralHttpClientProvider

pytestmark = pytest.mark.usefixtures("dispose_tracked_server_cells")


class TestServerCellAbortAll:
    @pytest.mark.parametrize("admin_key", [None, "test-admin"])
    async def test_abort_all_forwards_the_bounded_request_to_the_engine(self, monkeypatch, admin_key):
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "external-only")
        url = "http://10.0.0.1:30000/abort_request"
        response = httpx.Response(200, json={"ok": True}, request=httpx.Request("POST", url))
        post = AsyncMock(return_value=response)
        monkeypatch.setattr(GeneralHttpClientProvider, "client", lambda: SimpleNamespace(post=post))
        cell = track_server_cell(
            ServerCell(
                args=make_args(),
                meta=ServerCellMetadata(
                    model_id="default",
                    worker_type="regular",
                    cell_id="inference-engine-0-0-0",
                    num_gpus_per_engine=1,
                    gpu_offset=0,
                    sglang_api_key="secret",
                    sglang_admin_api_key=admin_key,
                    worker_name="inference-engine-0-0-0-0",
                    needs_offload=False,
                    update_weights=True,
                    health_check_timeout_seconds=20,
                    workers_hash="pseudo-hash-0",
                ),
                serving_registry=make_serving_registry(None),
                provider=None,
            )
        )
        cell._state = StatePendingWeights(
            addr_info=CellAddrInfo(
                server_url="http://10.0.0.1:30000",
                bootstrap_port=None,
                gate_url=None,
            )
        )

        actual = await cell.abort_all()

        assert actual == {"ok": True}
        post.assert_awaited_once()
        assert post.await_args.args == (url,)
        assert post.await_args.kwargs["json"] == {"abort_all": True}
        assert post.await_args.kwargs["timeout"] == ABORT_REQUEST_TIMEOUT_SECONDS
        assert post.await_args.kwargs["headers"]["Authorization"] == f"Bearer {admin_key or 'secret'}"


class TestServerCellAdminKey:
    @pytest.mark.parametrize(
        ("flag", "expected"),
        [("from-flag", "from-flag"), (None, None), ("", "")],
        ids=["flag", "no-flag-ignores-env", "empty-flag"],
    )
    def test_the_cell_client_uses_the_metadata_key_and_ignores_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, flag, expected
    ) -> None:
        """A managed engine may not hold SGLANG_ADMIN_API_KEY (sglang-miles never reads it), so the cell never adds it."""
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "from-env")
        cell = track_server_cell(
            ServerCell(
                args=make_args(),
                meta=ServerCellMetadata(
                    model_id="default",
                    worker_type="regular",
                    cell_id="inference-engine-0-0-0",
                    num_gpus_per_engine=1,
                    gpu_offset=0,
                    sglang_api_key="normal",
                    sglang_admin_api_key=flag,
                    worker_name="inference-engine-0-0-0-0",
                    needs_offload=False,
                    update_weights=True,
                    health_check_timeout_seconds=20,
                    workers_hash="pseudo-hash-0",
                ),
                serving_registry=make_serving_registry(),
                provider=None,
            )
        )

        client = cell._build_api_client("http://10.0.0.1:30000")

        assert (client.api_key, client.admin_api_key) == ("normal", expected)
        assert client._headers["Authorization"] == f"Bearer {expected or 'normal'}"
        assert "normal" not in repr(client)
        assert "normal" not in repr(cell.meta)
