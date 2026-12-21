import numpy as np
import pytest

from robot_utils.nodes.lidar import codec
from robot_utils.nodes.lidar_slam.inputs import Clock, Sweep, deskew, planar


def packet(start=0):
    raw = np.zeros((60, codec.SIZE), dtype="u1")
    raw[:, :10] = np.frombuffer(codec.MAGIC, "u1")
    raw[:, 11] = np.arange(1, 61)
    raw[:, 14] = 2
    raw[:, 23] = 4
    ticks = ((np.round(np.arange(60) * 632.2).astype(np.int64) + start) % 2**32).astype(">u4")
    ticks[3] = ticks[2]
    raw[:, 15:19] = ticks.view("u1").reshape(60, 4)
    return raw


def test_clock_rollover_and_repair():
    c = Clock()

    def sweep(t):
        rx = np.arange(60) * 0.0006322 + t * 1e-6 + 10
        rx[1:6] += 0.02
        return c.blocks(
            dict(packet_t=rx, recording_sync=dict(offset=-2, uncertainty=0.004)), packet(2**32 - 25000 + t).tobytes()
        )

    a, n, u, _ = sweep(0)
    assert n == 1 and u == 4
    assert a[0] == pytest.approx(8)
    np.testing.assert_allclose(sweep(50000)[0] - a, 0.05)
    with pytest.raises(ValueError):
        sweep(50000)


def test_deskew_and_range():
    raw = packet()
    raw[:, 40:48] = np.array([1000, 9000, 0, 1], dtype=">u2").view("u1")
    raw[:, 48:56] = np.array([450, 9000, 0, 1], dtype=">u2").view("u1")
    poses = [[0, 0, 0, 0, 1, True], [0.04, 0.04, 0, 0, 1, True]]

    def run():
        return deskew(
            raw.tobytes(),
            dict(pose=dict(rotation=np.eye(3), translation_m=[0, 0, 1])),
            np.linspace(0, 0.04, 60),
            poses,
            1,
            15,
        )

    t, p = run()
    assert len(p) == 60
    np.testing.assert_allclose(p[[0, -1]], [[-0.04, 2, 1], [0, 2, 1]], atol=1e-6)
    assert t[0, 3] == 0.04
    poses[-1][-1] = False
    assert run() is None


def test_round_trip(tmp_path):
    pytest.importorskip("small_gicp")
    pytest.importorskip("gtsam")
    from robot_utils.nodes.lidar_slam.engine import Mapper

    p = np.random.default_rng(42).uniform(-3, 3, (2400, 3))

    def sample(i):
        x = i * 0.3
        return Sweep(i, planar(x, 0, 0), p - [x, 0, 0], 0, 1, 2, i)

    m = Mapper()
    for i in range(3):
        assert m.step(sample(i))
    path = tmp_path / "test.npz"
    m.save(path)
    with pytest.raises(FileExistsError):
        m.save(path)
    fixed = Mapper(path, True)
    assert fixed.step(sample(1))
    assert fixed.pose[0, 3] == pytest.approx(0.3, abs=0.02)
    with pytest.raises(ValueError):
        fixed.save(path)
    copy = Mapper(path, seed=planar(0.6, 0, 0))
    assert copy.step(sample(2))
    assert len(copy.poses) == 4


def test_api(tmp_path):
    pytest.importorskip("small_gicp")
    pytest.importorskip("gtsam")
    from fastapi.testclient import TestClient

    from robot_utils.nodes.lidar_slam.server import create_app

    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/health").json()["ok"]
        assert c.get("/state").json()["state"] == "idle"
        assert c.get("/meta").json()["actuated"] is False
        for bad in [dict(session="../outside"), dict(mode="extend"), dict(near=2, far=1)]:
            assert c.post("/start", json=bad).status_code == 422


def test_proximity_boundaries():
    from robot_utils.nodes.lidar_slam.proximity import classify

    raw = packet()
    raw[:5, 40:48] = np.array([[r, 9000, 0, 1] for r in (0, 499, 500, 750, 1000)], dtype=">u2").view("u1")
    flags = classify(dict(pose=dict(rotation=np.eye(3))), raw.tobytes())
    assert flags[:5, 0].tolist() == [0, 9, 10, 11, 12]
