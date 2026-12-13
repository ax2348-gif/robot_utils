"""Loopback recorder, short windows and one-to-many binary proxy. No robot required."""
import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from robot_utils.frontend.client import Registry, create_client
from robot_utils.frontend.feeds import Streams
from robot_utils.frontend.recording import Settings
from robot_utils.nodes.common.protocol import RecordReader, pack_record

LOCAL = "http://127.0.0.1:8188"
ORIGIN = "http://robot.invalid"


class Frames(httpx.AsyncByteStream):
    async def __aiter__(self):
        i = 0
        while True:
            i += 1
            yield pack_record(dict(type="frame", stream="color", encoding="jpeg", seq=i,
                                   width=10, height=10, t_sensor=i/10, t_capture=i/10), b"image")
            await asyncio.sleep(.02)


def recorder(root, calls, **settings):
    def serve(req):
        calls.append(req)
        assert req.method == "GET"
        if req.url.path.endswith("/stream"):
            return httpx.Response(200, stream=Frames())
        return httpx.Response(200, json={})
    config = Registry(recording=Settings(directory=root, telemetry=("arm_left/stream",), **settings))
    return TestClient(create_client(ORIGIN, config, transport=httpx.MockTransport(serve)), base_url=LOCAL)


def wait(c, phase):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        s = c.get("/local/state").json()
        if s["state"] == phase:
            return s
        time.sleep(.025)
    pytest.fail(str(s))


def test_machine_session(tmp_path):
    calls = []
    path = "/local/"
    with recorder(tmp_path, calls) as c:
        assert c.get(path+"state").json()["state"] == "idle"
        assert c.get(path+"frame.jpg").status_code == 404
        assert c.get(path+"browse/api/library").json()["items"] == []
        assert not calls
        assert c.post(path+"start", json={"task": "cross"}, headers={"origin": "https://bad.invalid"}).status_code == 403
        assert c.post(path+"start", json={"task": "<img>"}).status_code == 422
        assert c.post(path+"start", json={"task": "test", "out": "/tmp"}).status_code == 422
        r = c.post(path+"start", json={"task": "test", "color": True})
        assert r.status_code == 202
        key = r.json()["id"]
        assert c.post(path+"start", json={"task": "second"}).status_code == 409
        wait(c, "recording")
        assert c.post(path+"stop", json={"id": "previous"}).status_code == 409
        assert c.get(path+"browse/api/library").json()["items"] == []
        assert c.get(path+"browse/api/recording", params={"key": key}).status_code == 404
        assert c.get(path+"frame.jpg").content == b"image"
        assert c.get(path+"window/camera.color?seconds=10").status_code == 422
        assert RecordReader().feed(c.get(path+"window/camera.color").content)[0][1] == b"image"
        assert len([req for req in calls if req.url.path.endswith("/stream")]) == 2
        done = c.post(path+"stop", json={"id": key}).json()
        assert done["state"] == "stopped" and done["bytes"] > 0 and not done["feeds"]
        assert c.get(path+"frame.jpg").status_code == 404
        assert c.get(path+"browse/api/library").json()["items"][0]["key"] == key
        assert c.get(path+"browse/api/frame", params=dict(key=key, stream="camera.color", i=0)).content == b"image"
    session = tmp_path / "recordings" / key
    assert json.loads((session / "session.json").read_text())["stop_reason"] == "requested"
    assert not session.stat().st_mode & 0o077
    with recorder(tmp_path, []) as c:
        assert c.get(path+"browse/api/library").json()["items"][0]["key"] == key


def test_timed_telemetry_shutdown_and_reserve(tmp_path):
    calls = []
    with recorder(tmp_path, calls) as c:
        assert c.post("/local/start", json={"task": "timer", "duration_s": .35}).is_success
        assert wait(c, "stopped")["reason"] == "duration reached"
        c.post("/local/start", json={"task": "shutdown"})
        latest = wait(c, "recording")
    assert not any("camera" in req.url.path for req in calls)
    meta = tmp_path / "recordings" / latest["id"] / "session.json"
    assert json.loads(meta.read_text())["stop_reason"] == "proxy shutdown"
    with recorder(tmp_path, [], reserve_mb=10**12) as c:
        assert c.post("/local/start", json={"task": "full"}).status_code == 507


def test_shared_source_replays_schema_and_drops_only_slow_reader(tmp_path):
    calls = []
    schema = pack_record(dict(type="schema", schema=1, fields=["x"]))
    raw = pack_record(dict(type="rows", schema=1), b"12345678")

    class Rows(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield schema + raw
            await more.wait()
            for _ in range(140):
                yield raw
                await asyncio.sleep(0)
            await asyncio.Event().wait()

    def handler(req):
        calls.append(req)
        return httpx.Response(200, stream=Rows())

    async def check():
        async with httpx.AsyncClient(base_url=ORIGIN, transport=httpx.MockTransport(handler)) as upstream:
            broker = Streams(upstream, Settings(directory=tmp_path).specs(), "1.1 test")
            url = httpx.URL(ORIGIN + "/nodes/arm_left/stream?batch_ms=50")
            r1 = await broker.open(url)
            r2 = await broker.open(url)
            assert len(calls) == 1
            first, second = r1.aiter_raw(), r2.aiter_raw()
            assert await anext(first) == await anext(second) == schema
            assert await anext(first) == raw
            more.set()
            for _ in range(140):
                assert await anext(first) == raw
            with pytest.raises(httpx.ReadError):
                await anext(second)
            assert broker.stats()["arm_left"]["subscribers"] == 1
            await r1.aclose()
            assert not broker.sources
    more = asyncio.Event()
    asyncio.run(check())


def test_credentialed_and_different_queries_stay_separate(tmp_path):
    def serve(req):
        return httpx.Response(200, content=pack_record({"type": "ping"}),
                              headers={"X-Source": req.headers.get("authorization", "direct")})
    cfg = Registry(recording=Settings(directory=tmp_path))
    with TestClient(create_client(ORIGIN, cfg, transport=httpx.MockTransport(serve)), base_url=LOCAL) as c:
        path = "/nodes/arm_left/stream"
        assert c.get(path).headers["X-Source"] == "direct"
        assert c.get(path+"?batch_ms=50", headers={"authorization": "secret"}).headers["X-Source"] == "secret"
        assert "X-Source" not in c.get(path+"?batch_ms=50").headers
