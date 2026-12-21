import math

import numpy as np
import pytest

from robot_utils.nodes.lidar_slam.tilt import BASE, BIAS, FloorTrim, Tilt, level, slip_risk


def test_gyro_bump_and_gravity():
    a = Tilt()
    for k in range(30):
        rate = 0 if k < 20 else math.radians(40)
        a.add(k * 0.01, k, BASE.T @ np.array([0.0, 0.0, 9.68]), BIAS + BASE.T @ np.array([0, rate, 0]))
    roll, pitch = a.rows[-1][1:]
    assert roll == pytest.approx(0, abs=0.0001)
    assert math.degrees(pitch) == pytest.approx(4, abs=0.002)
    assert slip_risk((roll, pitch))
    p = np.array([[math.cos(pitch), 0, math.sin(pitch)]])
    np.testing.assert_allclose(level(p, roll, pitch), [[1, 0, 0]], atol=1e-6)
    a.add(0.31, 31, BASE.T @ [0, 0, 9.68], BIAS)
    assert len(a.rows) == 1


def test_level_floor_drift_only():
    f = FloorTrim()
    xy = np.random.default_rng(33).uniform(-1, 1, (500, 2))
    p = np.c_[xy, 0.01 * xy[:, 1]]
    f.observe(p, (0, 0.08))
    assert f.seen == 0
    f.observe(p, (0, 0))
    np.testing.assert_allclose(f.bias, [-0.01, 0], atol=1e-5)
    assert not slip_risk(f.bias)


def test_slip_recovery():
    pytest.importorskip("small_gicp")
    pytest.importorskip("gtsam")
    from robot_utils.nodes.lidar_slam.engine import Mapper
    from robot_utils.nodes.lidar_slam.inputs import Sweep, planar

    points = np.random.default_rng(10).uniform(-3, 3, (2300, 3))

    def run(tilt, adaptive=True):
        m = Mapper()
        m.check_slip = adaptive
        for i in range(25):
            sweep = Sweep(
                0.05 * i, planar(0.04 if i >= 20 else 0, 0, 0), points, 0, 0, 0, i, tilt_rad=(0, tilt if i == 20 else 0)
            )
            assert m.step(sweep)
        assert m.slip_risk == (bool(tilt) or adaptive)
        x = m.pose[0, 3]
        assert m.step(Sweep(1.6, planar(0.04, 0, 0), points, 0, 0, 0, 28, tilt_rad=(0, 0)))
        assert not m.slip_risk
        return x

    baseline = abs(run(0, False))
    assert abs(run(0.05, False)) < baseline * 0.5
    assert abs(run(0)) < baseline * 0.5
