import json
import struct
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from robot_utils.nodes.lidar_obstacles.grid import DTYPE, Grid
from robot_utils.nodes.lidar_obstacles.server import Runner, create_app
from robot_utils.nodes.lidar_slam.inputs import Sweep, planar


def scan(i, x=0.0, tilt=(0.0, 0.0), epoch=1):
    u, v = np.meshgrid(np.arange(0.35, 1.7, 0.045), np.arange(-1.0, 1.0, 0.045))
    p = np.c_[u.ravel() - x, v.ravel(), np.zeros(u.size)]
    p = np.vstack([p, [1 - x, 0, 0.06], [1.1 - x, 0, 0.32], [4.4, 0, 0.1]])
    return Sweep(i * 0.05, planar(x, 0, 0), p, 0, 1, 1, i, epoch, tilt)


def test_registration_and_slip():
    g = Grid()
    assert g.update(scan(0))[0]["front_m"] is None
    m, p = g.update(scan(1, 0.02))
    assert m["front_m"] == 0.98
    assert max(p["x_cm"]) < 200 and p["height_mm"].max() == 60
    m, _ = g.update(scan(2, 0.04, (0.07, 0.0)))
    assert m["slip_risk"] and m["sweeps"] == 1
    assert g.update(scan(3))[0]["sweeps"] == 1
    assert g.update(scan(4, epoch=2))[0]["sweeps"] == 1
    assert g.update(scan(12, epoch=2))[0]["sweeps"] == 1
    with pytest.raises(ValueError, match="IMU"):
        g.update(scan(13, tilt=None))


def test_low_step_and_expiry():
    g = Grid()
    for i in range(20):
        s = scan(i)
        s.points[(s.points[:, 0] > 0.9) & (s.points[:, 0] < 1.3) & (abs(s.points[:, 1]) < 0.3), 2] = 0.018
        m, p = g.update(s)
    assert m["span_ms"] <= 600
    assert np.any((p["hazard"] == 1) & (p["height_mm"] < 25))
    for i in range(20, 36):
        s = scan(i)
        s.points = s.points[s.points[:, 2] == 0]
        m, p = g.update(s)
    assert m["hazards"] == 0


def test_binary_and_stale():
    runner = Runner("")
    g = Grid()
    g.update(scan(0))
    m, p = g.update(scan(1))
    with TestClient(create_app("", runner)) as c:
        assert c.get("/grid").status_code == 503
        runner.frame = (m, p, time.monotonic())
        raw = c.get("/grid").content
        n = struct.unpack("<I", raw[:4])[0]
        assert json.loads(raw[4 : 4 + n])["seq"] == 1
        np.testing.assert_array_equal(np.frombuffer(raw[4 + n :], DTYPE), p)
        assert c.get("/cell?x=1&y=0").json()["cell"]["hazard"] == 1
        assert c.get("/cell?x=0&y=0").json()["cell"] is None
        runner.frame = (m, p, time.monotonic() - 1)
        assert c.get("/grid").status_code == 503


def test_remembered_points_under_frame_are_unobservable():
    g = Grid()
    g.update(scan(0))
    g.recent[(15, 8)] = (0., np.array([.29, .17]))
    assert g.update(scan(1))[0]["remembered_xy_m"] == [[.29, .17]]
    assert g.update(scan(2, .09))[0]["remembered_xy_m"] == []
    assert g.update(scan(3))[0]["remembered_xy_m"] == [[.29, .17]]
