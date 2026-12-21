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


def test_agent_overlay_shares_recorder_and_preserves_robot_api(tmp_path):
    calls = []
    agent = "/nodes/agent_interface/"
    node = "/nodes/recorder/"
    registry = {"nodes": [{"name": "3d_perception"}, {"name": "agent_interface", "needs": ["3d_perception"]},
                          {"name": "arm_left"}, {"name": "camera"}]}

    def serve(req):
        path = req.url.path
        calls.append((req.method, path))
        assert "overlays/" not in path and "/recording/" not in path and "/observations/" not in path
        if path == "/api/nodes":
            return httpx.Response(200, json=registry)
        if path == agent + "guide.md":
            return httpx.Response(200, text="Original guide")
        if path.endswith("/openapi.json"):
            return httpx.Response(200, json={"paths": {"/look": {"post": {}}}, "info": {"title": "Robot"}})
        if path.endswith("/stream"):
            return httpx.Response(200, stream=Frames())
        if path == agent + "look":
            return httpx.Response(409, json={"detail": "upstream"})
        return httpx.Response(200, json={})

    config = Registry(recording=Settings(directory=tmp_path, telemetry=("arm_left/stream",)),
                      client_nodes=[{"name": "hand_view", "kind": "marker_overlay"}],
                      pages={"3d_perception": "hand_view"}, agent_overlay="hand_view")
    with TestClient(create_client(ORIGIN, config, transport=httpx.MockTransport(serve)), base_url=LOCAL) as c:
        assert c.post(agent+"look").status_code == 409
        assert calls == [("POST", agent+"look")]
        assert c.get(agent+"recording/state").json()["state"] == "idle"
        assert calls[1] == ("GET", "/api/nodes")
        assert {path for method, path in calls[2:]} == {
            agent+"openapi.json", "/nodes/3d_perception/openapi.json"}
        body = c.get("/api/nodes").json()
        assert body["client"]["recording"] == node
        assert body["nodes"][1]["needs"] == ["3d_perception"]
        assert body["nodes"][-2]["needs"] == ["arm_left", "camera"]
        assert [v["target"] for v in body["client"]["overlays"]] == ["3d_perception", "agent_interface"]
        assert not c.get(node+"meta").json()["actuated"]
        guide = c.get(agent+"guide.md").text
        assert "Original guide" in guide and "/observations/window" in guide
        paths = c.get(agent+"openapi.json").json()["paths"]
        assert "/look" in paths and "/observations/stream" in paths
        ids = [op["operationId"] for path in paths.values() for op in path.values() if "operationId" in op]
        assert len(ids) == len(set(ids)) == 10
        assert "202" in paths["/recording/start"]["post"]["responses"]
        assert len(c.get(agent+"meta").json()["workstation"]["paths"]) == 10
        assert c.get(agent+"observations/frame.jpg").status_code == 404
        assert c.post(agent+"recording/start", json={"task":"x"}, headers={"origin":"https://bad.invalid"}).status_code == 403
        assert c.post(agent+"recording/start", json={"task":"x", "color":1}).status_code == 422
        started = c.post(agent+"recording/start", json={"task":"x", "color":True})
        assert started.status_code == 202
        key = started.json()["id"]
        assert wait(c, "recording")["id"] == key == c.get(node+"state").json()["id"]
        assert c.get(agent+"observations/frame.jpg").content == b"image"
        data = c.get(agent+"observations/window/arm_left").content
        assert RecordReader().feed(data)[0][1] == b"image"
        assert len([url for method, url in calls if url.endswith("/stream")]) == 2
        assert c.post(agent+"recording/stop", json={"id":key}).json()["state"] == "stopped"
        assert c.get(node+"browse/api/library").json()["items"][0]["key"] == key
        assert calls.count(("POST", agent+"look")) == 1


def test_upstream_recorder_collision_keeps_local_alias(tmp_path):
    def serve(req):
        if req.url.path == "/api/nodes":
            return httpx.Response(200, json={"nodes":[{"name":"recorder"},{"name":"agent_interface"},
                                                      {"name":"3d_perception"}]})
        return httpx.Response(200, json={"upstream": True})

    config = Registry(recording=Settings(directory=tmp_path), agent_overlay="hand_view",
                      client_nodes=[{"name": "hand_view", "kind": "marker_overlay"}])
    with TestClient(create_client(ORIGIN, config, transport=httpx.MockTransport(serve)), base_url=LOCAL) as c:
        registry = c.get("/api/nodes").json()
        assert registry["client"]["recording"] == "/local/"
        assert registry["client"]["overlays"] == []
        assert c.get("/nodes/recorder/state").json()["upstream"]
        assert c.get("/nodes/agent_interface/meta").json() == {"upstream": True}
        assert c.get("/local/state").json()["state"] == "idle"


@pytest.mark.parametrize("existing", ["/recording/start", "/observations/window/arm_left",
                                      "/observations/window/{stream}"])
def test_agent_api_collisions_preserve_original_handler(tmp_path, existing):
    def serve(req):
        if req.url.path == "/api/nodes":
            return httpx.Response(200, json={"nodes": [{"name":"agent_interface"}, {"name":"3d_perception"}]})
        if req.url.path.endswith("openapi.json"):
            return httpx.Response(200, json={"paths": {existing: {}}})
        return httpx.Response(200, json={"original": True})

    config = Registry(recording=Settings(directory=tmp_path), agent_overlay="hand_view",
                      client_nodes=[{"name": "hand_view", "kind": "marker_overlay"}])
    with TestClient(create_client(ORIGIN, config, transport=httpx.MockTransport(serve)), base_url=LOCAL) as c:
        result = c.get("/api/nodes").json()["client"]
        assert result["overlay_errors"]["agent_interface"] == "upstream owns " + existing
        assert c.post("/nodes/agent_interface/recording/start", json={"task": "check"}).json()["original"]
        assert c.get("/local/state").json()["state"] == "idle"


def test_lidar_requires_loopback(tmp_path):
    with recorder(tmp_path, []) as c:
        assert not c.get("/local/state").json()["lidar_available"]
        assert c.post("/local/start", json={"task": "lidar", "lidar": True}).status_code == 409


def test_raw_lidar_recording(tmp_path):
    from robot_utils.collect.records import header_time, time_field_name
    from robot_utils.nodes.lidar.node import replay, simulate

    packet = next(simulate())
    calls = []

    class Sweeps(httpx.AsyncByteStream):
        async def __aiter__(self):
            for seq, sensor in enumerate([None, 98., 101.]):
                yield pack_record(dict(type="frame", stream="packets", encoding="raw", seq=seq,
                                       blocks=1, packet_t=[100.+seq], t_sensor=sensor, t_capture=100.+seq,
                                       width=len(packet), height=1, dropped=2 if seq == 0 else 0, complete=False),
                                  packet)
            yield pack_record(dict(type="ping", t_send=102.))
            await asyncio.sleep(10)

    def serve(req):
        calls.append(req)
        if req.url.host == "127.0.0.1":
            assert str(req.url) == "http://127.0.0.1:8192/stream?streams=packets&every=true"
            return httpx.Response(200, stream=Sweeps())
        assert req.url.host == "robot.invalid"
        if req.url.path == "/nodes/estimator/time":
            if sum(r.url.path == req.url.path for r in calls) == 1:
                raise httpx.ReadTimeout("cold clock connection")
            return httpx.Response(200, json={"mono": time.monotonic()+200})
        if req.url.path.endswith("/stream"):
            return httpx.Response(200, stream=Frames())
        return httpx.Response(200, json={})

    config = Registry(recording=Settings(directory=tmp_path, telemetry=("arm_left/stream",)),
                      client_nodes=[dict(name="lidar", kind="loopback", port=8192)])
    with TestClient(create_client(ORIGIN, config, transport=httpx.MockTransport(serve)), base_url=LOCAL) as c:
        assert c.get("/local/state").json()["lidar_available"]
        key = c.post("/local/start", json={"task": "scan", "lidar": True}).json()["id"]
        wait(c, "recording")
        assert c.get("/local/window/lidar.packets").status_code == 200
        done = c.post("/local/stop", json={"id": key}).json()
        assert done["streams"]["lidar.packets"]["partial"] == 3
        assert done["streams"]["lidar.packets"]["dropped"] == 2
        assert c.get("/local/browse/api/library").json()["items"][0]["key"] == key
        assert sum(req.url.host == "127.0.0.1" for req in calls) == 1
    session = tmp_path / "recordings" / key
    meta = json.loads((session / "session.json").read_text())
    assert meta["stats"]["lidar.packets"]["partial"] == 3
    path = next(session.glob("lidar.packets.*.bin"))
    assert next(replay(path)) == packet
    data = RecordReader().feed(path.read_bytes())
    ping, _ = data.pop()
    assert ping["type"] == "ping" and header_time(ping) == pytest.approx(302, abs=.05)
    assert [header_time(h) for h, _ in data] == pytest.approx([300, 300, 301], abs=.05)
    assert [h["recording_clamped"] for h, _ in data] == [False, True, False]
    for i, (h, payload) in enumerate(data):
        assert h["packet_t"] == [100+i] and h["t_capture"] == 100+i and payload == packet
        assert time_field_name(h) == "t_recording"


def test_lidar_imu_clock_and_description(tmp_path):
    import numpy as np

    from robot_utils.collect.records import rows_times

    fields = ["t_sensor", "t_capture", "ax"]
    samples = np.asarray([[np.nan, 32., 1.5], [33., 34., 1.6]], dtype="<f8")
    device = dict(mode="hardware", root="sensor", frames={"sensor": dict(parent=None)},
                  mount=dict(parent="base", translation=[0., 0., 1.3], rotation=np.eye(3).tolist(), nominal=True),
                  imu=dict(available=True, calibrated=False, frame="imu"))
    robot = dict(frames={"base": dict(parent=None)}, frames_in_base={"base": np.eye(4).tolist()})
    offline = False

    class Samples(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield pack_record(dict(type="imu", fields=fields, n=2, units={"ax": "m/s^2"}, dropped=1,
                                   dtype="<f8"), samples.tobytes())
            await asyncio.sleep(10)

    def serve(req):
        if req.url.host == "127.0.0.1":
            assert "authorization" not in req.headers
            if req.url.path == "/description":
                return httpx.Response(503 if offline else 200, json=device)
            assert str(req.url) == "http://127.0.0.1:8192/imu/stream?raw=true"
            return httpx.Response(200, stream=Samples())
        if req.url.path == "/api/nodes":
            return httpx.Response(200, json={"nodes": [{"name": "description"}]})
        if req.url.path == "/nodes/description/description":
            return httpx.Response(200, json=robot)
        if req.url.path == "/nodes/estimator/time":
            return httpx.Response(200, json={"mono": time.monotonic()+100})
        if req.url.path.endswith("/stream"):
            return httpx.Response(200, stream=Frames())
        return httpx.Response(200, json={})

    config = Registry(recording=Settings(directory=tmp_path, telemetry=("arm_left/stream",)),
                      client_nodes=[dict(name="lidar", kind="loopback", port=8192)])
    with TestClient(create_client(ORIGIN, config, transport=httpx.MockTransport(serve)), base_url=LOCAL) as c:
        path = "/nodes/description/"
        doc = c.get(path+"description", headers={"Authorization": "Bearer example"}).json()
        assert "lidarInfo" in c.get(path, headers={"accept": "text/html"}).text
        assert "lidar/imu" not in doc["frames"]
        assert doc["frames_in_base"]["lidar/sensor"][2][3] == 1.3
        assert not doc["lidars"]["lidar"]["imu"]["calibrated"]
        assert c.get(path+"transform?to=lidar/sensor").json()["xyz"] == [0., 0., 1.3]
        assert c.get(path+"transform?to=lidar/imu").status_code == 400
        device["imu"]["calibrated"] = True
        device["frames"]["imu"] = dict(parent="sensor", rotation=np.eye(3).tolist(), translation=[.01, 0., 0.])
        doc = c.get(path+"description").json()
        assert doc["frames"]["lidar/imu"]["parent"] == "lidar/sensor"
        assert c.get(path+"transform?to=lidar/imu").json()["xyz"] == [.01, 0., 1.3]
        offline = True
        assert c.get(path+"description").json() == robot
        offline = False
        key = c.post("/local/start", json={"task": "raw imu", "lidar_imu": True}).json()["id"]
        wait(c, "recording")
        done = c.post("/local/stop", json={"id": key}).json()
        assert done["streams"]["lidar.imu"]["dropped"] == 1
    session = tmp_path / "recordings" / key
    assert json.loads((session / "description.json").read_text()) == doc
    h, data = RecordReader().feed(next(session.glob("lidar.imu.*.bin")).read_bytes())[0]
    assert h["fields"] == [*fields, "t_recording"]
    assert np.array_equal(np.frombuffer(data, "<f8").reshape(2, 4)[:, :3], samples, equal_nan=True)
    assert rows_times(data, h["fields"]) == pytest.approx([132, 133], abs=.05)
