import asyncio

from tests.fast.dist_utils import find_free_port

from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer


def _client_port_recording_app(ports: list[int]):
    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        while (await receive()).get("more_body"):
            pass
        ports.append(scope["client"][1])
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"ok"})

    return app


def test_idle_connection_is_dropped_before_the_server_keep_alive_closes_it():
    # The server keeps uvicorn's default 5 s keep-alive, as sglang does by default.
    ports: list[int] = []
    server = UvicornThreadServer(_client_port_recording_app(ports), host="127.0.0.1", port=find_free_port())
    server.start()

    async def run() -> None:
        loop = asyncio.get_running_loop()
        client = GeneralHttpClientProvider.client()
        try:
            await client.post(f"{server.url}/update")
            await asyncio.sleep(0.2)
            await client.post(f"{server.url}/update")
            await asyncio.sleep(GeneralHttpClientProvider._KEEPALIVE_EXPIRY + 0.5)
            await client.post(f"{server.url}/update")
        finally:
            await client.aclose()
            GeneralHttpClientProvider._clients.pop(loop, None)

    try:
        asyncio.run(run())
    finally:
        server.stop()

    assert GeneralHttpClientProvider._KEEPALIVE_EXPIRY < 5.0
    # back-to-back requests still reuse the connection; one idle past the expiry is not reused
    assert ports[0] == ports[1]
    assert ports[2] != ports[1]
