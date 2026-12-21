import asyncio
import io
import itertools

import httpx
import numpy as np
from fastapi.testclient import TestClient

from robot_utils.frontend.client import Registry, create_client
from robot_utils.nodes.common.protocol import iter_records
from robot_utils.nodes.lidar.codec import ORIGIN, R, cloud
from robot_utils.nodes.lidar.node import Lidar, replay, simulate
from robot_utils.nodes.lidar.server import create_app, record


def test_frame_and_pose():
    np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-7)
    data = bytearray(next(simulate()))
    data[40:48] = bytes.fromhex("01f4465000000000")  # 1 m along native -X
    np.testing.assert_allclose(cloud(data)[0, :3], ORIGIN - R[:, 0], atol=1e-6)
    app = create_app(Lidar(fake=True))
    with TestClient(app) as c:
        assert c.get("/meta").json()["actuated"] is False
        assert c.get("/health").json()["ok"]
        assert c.get("/extrinsics").json()["nominal"]
        assert c.get("/stream?streams=no").status_code == 400
        response = c.get("/stream?streams=packets,cloud&every=true&duration_s=0.3")
        records = [(h, b) for h, b in iter_records(io.BytesIO(response.content)) if h["type"] == "frame"]
        assert len(records) >= 4
        for h, b in records:
            assert h["t_capture"] <= h["t_publish"] <= h["t_send"]
            assert h["dropped"] == 0 and h["t_sensor"] is None
            assert h["complete"] and len(b) == (62640 if h["stream"] == "packets" else 120000)
        assert c.get("/state").json()["clients"] == 0
        assert c.get("/frame/cloud").status_code == 200
        assert c.get("/frame/cloud?max_age=0.000000001").status_code == 503


def test_loss_recovery_and_replay(tmp_path):
    packets = list(itertools.islice(simulate(), 120))
    node = Lidar(fake=True)
    node.consume(packets[:7] + [b"broken"] + packets[8:60])
    assert node.hub.latest(["cloud"]) == {}
    assert node.state()["partial"] == 2
    assert node.invalid == node.gaps == 1
    node.consume(packets[60:])
    frames = node.hub.latest()
    assert frames["cloud"].frameset == frames["packets"].frameset
    assert frames["packets"].data == b"".join(packets[60:])
    path = tmp_path / "raw.ru"
    path.write_bytes(record(frames["packets"], "fake", 0))
    assert list(itertools.islice(replay(path), 60)) == packets[60:]


def test_wrap_and_queue_overflow():
    async def run():
        node = Lidar(fake=True)
        node.hub.attach(asyncio.get_running_loop())
        sub = node.hub.subscribe_frames(["packets"], 1, 1000000)
        packets = list(itertools.islice(simulate(), 120))
        for i, p in enumerate(packets):
            packets[i] = p[:12] + ((65532 + i) % 65536).to_bytes(2, "big") + p[14:]
        node.consume(packets)
        await asyncio.sleep(0)
        [(frame, dropped)] = sub.take(1)
        assert frame.seq == 2 and dropped == 1 and node.gaps == 0
        node.hub.unsubscribe_frames(sub)

    asyncio.run(run())


def test_workstation_route():
    def handler(r):
        if r.url.path == "/api/nodes":
            return httpx.Response(200, json={"nodes": []})
        if r.url.path == "/api/tools":
            return httpx.Response(200, json={"tools": [dict(name="upstream")]})
        assert r.url.host == "127.0.0.1" and r.url.port == 8192
        assert r.headers["x-forwarded-prefix"] == "/nodes/lidar"
        assert "authorization" not in r.headers
        return httpx.Response(200, json={"path": r.url.path})

    registry = Registry.model_validate({"client_nodes": [dict(kind="loopback", name="lidar", port=8192)]})
    app = create_client("http://robot.invalid", registry, transport=httpx.MockTransport(handler))
    with TestClient(app, base_url="http://127.0.0.1:8189") as c:
        assert c.get("/nodes/lidar/state", headers={"Authorization": "secret"}).json() == {"path": "/state"}
        assert [t["name"] for t in c.get("/api/tools").json()["tools"]] == ["upstream", "point_cloud"]
        assert "../nodes/lidar/stream" in c.get("/tools/point_cloud.html").text
