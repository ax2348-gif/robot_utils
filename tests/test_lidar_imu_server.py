import asyncio
import io
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robot_utils.nodes.common.protocol import iter_records
from robot_utils.nodes.lidar.client import LidarClient
from robot_utils.nodes.lidar.imu_server import FIELDS, add_imu_routes
from robot_utils.nodes.orbbec.hub import Hub
from robot_utils.nodes.orbbec.protocol import IMU_FIELDS


def app_for(hub):
    app = FastAPI()
    add_imu_routes(app, SimpleNamespace(hub=hub, imu_state=lambda: dict(state="waiting")))
    return app


def samples(start, count):
    rows = np.zeros((count, len(FIELDS)))
    rows[:, 0] = np.arange(start, start + count)
    rows[:, 2:4] = np.nan
    rows[:, -2:] = [0xF1234567, 0x89ABCDEF]
    return rows


def test_raw_json():
    hub = Hub()
    hub.publish_imu(samples(10, 2))
    with TestClient(app_for(hub)) as client:
        assert client.get("/imu/state").json()["state"] == "waiting"
        fields = client.get("/imu/fields?raw=true").json()
        latest = client.get("/imu/latest?n=1").json()
        assert fields["fields"] == latest["fields"] == list(FIELDS)
        assert FIELDS[: len(IMU_FIELDS)] == IMU_FIELDS
        assert [latest["units"][k] for k in FIELDS] == fields["units"]
        assert set(fields["doc"]) == set(FIELDS)
        [row] = latest["samples"]
        assert row[0] == 11 and row[2:4] == [None, None]
        for endpoint in ("stream", "fields", "latest"):
            assert client.get(f"/imu/{endpoint}?raw=false").status_code == 400
        assert client.get("/imu/stream?duration_s=0.01").content == b""
        assert hub.clients == 0


def test_stream_overflow_and_client():
    class BurstHub(Hub):
        def subscribe_imu(self, max_samples, channel):
            sub = super().subscribe_imu(max_samples, channel)
            self.attach(asyncio.get_running_loop())
            for start in (0, 50, 100):
                self.publish_imu(samples(start, 50))
            return sub

    hub = BurstHub()
    with TestClient(app_for(hub)) as client:
        response = client.get("/imu/stream?raw=true&duration_s=0.1&batch_ms=5&max_backlog=100")
        assert response.status_code == 200
        assert hub.clients == 0 and not hub._imu_subs["raw"]

    def records(path, **params):
        assert path == "/imu/stream" and params["raw"]
        yield {"type": "ping"}, b"", 1
        for h, p in iter_records(io.BytesIO(response.content)):
            yield h, p, 2

    [(h, rows, received)] = LidarClient.imu(SimpleNamespace(records=records))
    assert h["kind"] == "raw" and received == 2
    assert (h["dropped"], h["seq_first"], h["seq_last"], h["n"]) == (50, 50, 149, 100)
    assert rows.dtype.names == FIELDS
    assert np.isnan(rows.t_sensor).all()
    assert (int(rows.t_device_hi[0]) << 32) | int(rows.t_device_lo[0]) == 0xF123456789ABCDEF
