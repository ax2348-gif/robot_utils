from io import BytesIO
from itertools import islice

from fastapi.testclient import TestClient

from robot_utils.nodes.common.protocol import iter_records
from robot_utils.nodes.lidar.node import Lidar, simulate
from robot_utils.nodes.lidar.server import create_app, record


def test_filtered_cloud_and_raw_share_stamp():
    node = Lidar()
    packets = [
        p[:15] + (1000 + i * 632).to_bytes(4, "big") + bytes(4) + b"\x04" + p[24:]
        for i, p in enumerate(islice(simulate(), 60))
    ]
    node.configure({"min_range_m": 4})
    node.consume(packets)
    raw, cloud = [node.hub.latest()[k] for k in ("packets", "cloud")]
    assert raw.data == b"".join(packets)
    assert cloud.h == 0 and cloud.data == b""
    for frame in (raw, cloud):
        h, _ = next(iter_records(BytesIO(record(frame, "hardware", 0))))
        assert h["t_device_us"] == 1000 + 59 * 632
        assert h["timing"]["status"] == "warming"
        assert h["settings"]["min_range_m"] == 4
    assert "packet_device_us" not in node.state()["timing"]
    node.configure({"min_range_m": 0})
    assert list(node.hub.latest()) == ["packets"]
    assert raw.settings["min_range_m"] == 4


def test_sensor_and_processing_settings():
    with TestClient(create_app(Lidar(fake=True))) as c:
        assert not c.get("/catalog").json()["hardware"]
        assert c.post("/settings", json={"min_range_m": 1}).status_code == 200
        assert c.post("/settings", json={"max_range_m": 0.5}).status_code == 400
        assert c.get("/settings").json()["max_range_m"] is None
        for invalid in [{"min_strength": True}, {"min_strength": 256}, {"other": 1}]:
            assert c.post("/settings", json=invalid).status_code == 422
        assert c.post("/properties", json={"id": "scan_speed", "value": 600}).status_code == 400
        assert c.post("/properties", json={"id": "tail_filter_level", "value": 2}).json()["value"] == 2
        assert {r["name"]: r["value"] for r in c.get("/properties").json()}["tail_filter_level"] == 2
        assert c.get("/state").json()["device_settings"]["tail_filter_level"] == 2
