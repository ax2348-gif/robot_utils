"""Offline tests of mahony.py on synthetic IMU data (CPython, numpy for the ground truth only)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mahony import Mahony, wrap  # noqa: E402

G = 9.80665
DT = 0.01


# --- ground truth -------------------------------------------------------------------------------------------------
def qmul(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return np.array([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                     a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                     a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                     a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0])


def qexp(w, dt):
    """Rotation by angular velocity w over dt."""
    th = np.linalg.norm(w) * dt
    if th < 1e-12:
        return np.array([1.0, 0, 0, 0])
    ax = w / np.linalg.norm(w)
    return np.concatenate([[math.cos(th / 2)], math.sin(th / 2) * ax])


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def from_euler(roll, pitch, yaw):
    qx = np.array([math.cos(roll / 2), math.sin(roll / 2), 0, 0])
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    return qmul(qz, qmul(qy, qx))


def euler(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class Sim:
    """True orientation, stepped by body or world angular velocity; produces gyro/accel as the MPU6886 would."""

    def __init__(self, q, bias=(0, 0, 0), gyro_noise=0.0, accel_noise=0.0, seed=0):
        self.q = np.asarray(q, float)
        self.bias = np.asarray(bias, float)
        self.gn, self.an = gyro_noise, accel_noise
        self.rng = np.random.default_rng(seed)

    def step(self, w_body=None, w_world=None, lin_acc_world=(0, 0, 0)):
        R = rot(self.q)
        if w_world is not None:
            w_body = R.T @ np.asarray(w_world, float)
        w_body = np.zeros(3) if w_body is None else np.asarray(w_body, float)
        self.q = qmul(self.q, qexp(w_body, DT))
        self.q /= np.linalg.norm(self.q)
        R = rot(self.q)
        f = R.T @ (np.array([0, 0, G]) + np.asarray(lin_acc_world, float))     # specific force
        gyro = w_body + self.bias + self.gn * self.rng.standard_normal(3)
        acc = f + self.an * self.rng.standard_normal(3)
        return (*map(float, gyro), *map(float, acc))


def run(f, sim, n, **kw):
    for _ in range(n):
        gx, gy, gz, ax, ay, az = sim.step(**kw)
        f.update(gx, gy, gz, ax, ay, az, DT)


def tilt_err(f, sim):
    """Angle (rad) between the true and estimated world-up in the body frame (yaw-independent)."""
    v_true = rot(sim.q)[2]
    v_est = rot(np.array(f.quaternion()))[2]
    return math.acos(max(-1.0, min(1.0, float(v_true @ v_est))))


# --- tests --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("roll,pitch", [(0.5, -0.3), (-1.0, 0.6), (2.5, 0.2), (0.0, 1.2)])
def test_static_tilt_converges(roll, pitch):
    sim = Sim(from_euler(roll, pitch, 0.7), gyro_noise=0.005, accel_noise=0.05)
    f = Mahony(kp=1.0, ki=0.05)
    run(f, sim, 800)                                      # 8 s from identity
    r, p, _ = f.euler()
    assert abs(wrap(r - roll)) < math.radians(1.0)
    assert abs(p - pitch) < math.radians(1.0)


def test_reset_from_accel_is_level_immediately():
    sim = Sim(from_euler(-0.8, 0.4, 2.0))
    _, _, _, ax, ay, az = sim.step()
    f = Mahony()
    f.reset(ax, ay, az)
    r, p, y = f.euler()
    assert abs(r + 0.8) < 1e-9 and abs(p - 0.4) < 1e-9 and abs(y) < 1e-9


def test_static_bias_is_estimated():
    """Lying flat, a bias in x/y: P-only leaves a tilt offset b/kp; the integral removes the bias and the offset."""
    b = (0.03, -0.02, 0.0)
    errs = {}
    for ki in (0.0, 0.2):
        sim = Sim(from_euler(0.1, -0.1, 0), bias=b, gyro_noise=0.002, accel_noise=0.02)
        f = Mahony(kp=1.0, ki=ki)
        run(f, sim, 6000)                                 # 60 s
        errs[ki] = tilt_err(f, sim)
        if ki:
            # the integral term is minus the bias
            assert np.allclose(f.bias()[:2], [-b[0], -b[1]], atol=0.002)
    assert errs[0.0] > math.radians(1.5)                  # ~ |b|/kp = 0.036 rad
    assert errs[0.2] < math.radians(0.3)


def test_bias_learned_while_moving_reduces_yaw_drift():
    """A bias about the vertical is unobservable at rest; rocking the device makes the whole 3-D bias observable.
    After the rocking, lying flat, yaw drifts much less with the integral term than without. The vertical part is
    learned only as fast as the tilting excites it (here tilts up to ~1 rad; 120 s gets ~85 % of it): slow, so
    calibrate_gyro() at rest stays the first line of defence."""
    b = np.array([0.02, -0.015, 0.03])
    drift = {}
    for ki in (0.0, 0.1):
        sim = Sim(from_euler(0, 0, 0), bias=b, gyro_noise=0.002, accel_noise=0.02)
        f = Mahony(kp=1.0, ki=ki)
        for i in range(12000):                            # 120 s of rocking (+-1 rad/s roll/pitch rates)
            t = i * DT
            w = [math.sin(2 * math.pi * 0.31 * t), math.sin(2 * math.pi * 0.23 * t + 1.0), 0.0]
            gx, gy, gz, ax, ay, az = sim.step(w_body=w)
            f.update(gx, gy, gz, ax, ay, az, DT)
        sim.q = from_euler(0, 0, euler(sim.q)[2])         # put it down flat (the filter re-levels in a few s)
        run(f, sim, 500)
        y0_est, y0_true = f.euler()[2], euler(sim.q)[2]
        run(f, sim, 2000)                                 # 20 s at rest
        drift[ki] = abs(wrap((f.euler()[2] - y0_est) - (euler(sim.q)[2] - y0_true)))
        if ki:
            assert np.allclose(f.bias(), -b, atol=[0.002, 0.002, 0.006])
    assert drift[0.0] > 0.5                               # 0.03 rad/s * 20 s
    assert drift[0.1] < drift[0.0] / 4


def test_relative_yaw_tracks_rotation_about_vertical():
    pitch, roll = 0.3, -0.2
    sim = Sim(from_euler(roll, pitch, 1.3), gyro_noise=0.002, accel_noise=0.02)
    f = Mahony()
    f.reset(*sim.step()[3:])
    run(f, sim, 300)
    f.clutch()
    y, p, r = f.relative()
    assert abs(y) < 1e-9
    w = 0.8                                               # rad/s about world z
    for k, target in ((150, 1.2), (150, 2.4), (150, 3.6)):
        run(f, sim, k, w_world=(0, 0, w))
        y, p, r = f.relative()
        assert abs(wrap(y - target)) < math.radians(1.0), (y, target)
        assert abs(p - pitch) < math.radians(1.0) and abs(r - roll) < math.radians(1.0)
    assert y < 0                                          # 3.6 rad wrapped to -2.68
    run(f, sim, 450, w_world=(0, 0, -w))                  # back to the clutch
    assert abs(f.relative()[0]) < math.radians(1.0)


def test_relative_yaw_ignores_tilt():
    """Tilting (pitch/roll) after the clutch leaves relative yaw at zero."""
    sim = Sim(from_euler(0, 0, -2.0))
    f = Mahony()
    f.reset(*sim.step()[3:])
    f.clutch()
    run(f, sim, 100, w_body=(0, 0.5, 0))                  # pitch up 0.5 rad about the body y
    run(f, sim, 100, w_body=(0.4, 0, 0))                  # roll 0.4 rad about the body x
    y, p, r = f.relative()
    assert abs(y) < math.radians(0.5)
    assert abs(p - 0.5) < math.radians(1.0) and abs(r - 0.4) < math.radians(1.0)


def test_accel_gate_ignores_shake():
    """2 s of a hard horizontal shake (no rotation): gated, the attitude holds; ungated, it is dragged off."""
    errs, gated = {}, {}
    for gate in (0.15, None):
        sim = Sim(from_euler(0.2, 0.1, 0), gyro_noise=0.002, accel_noise=0.02)
        f = Mahony(kp=1.0, ki=0.05, gate=gate)
        f.reset(*sim.step()[3:])
        run(f, sim, 300)
        n_gated, worst = 0, 0.0
        for i in range(200):
            t = i * DT
            a = 2.5 * G * math.sin(2 * math.pi * 4 * t)
            gx, gy, gz, ax, ay, az = sim.step(lin_acc_world=(a, 0.6 * a, 0))
            f.update(gx, gy, gz, ax, ay, az, DT)
            n_gated += f.gated
            worst = max(worst, tilt_err(f, sim))
        errs[gate], gated[gate] = worst, n_gated
    assert gated[0.15] > 150 and gated[None] == 0
    assert errs[0.15] < math.radians(1.0)
    assert errs[None] > 3 * errs[0.15]


def test_gate_freezes_bias():
    f = Mahony(ki=0.5)
    f.ix = 0.01
    for _ in range(100):
        f.update(0.0, 0.0, 0.0, 3 * G, 0.0, 0.0, DT)       # |a| = 3 g: gated
    assert f.gated and f.bias() == (0.01, 0.0, 0.0)


def test_dt_guard():
    f = Mahony()
    q = f.quaternion()
    f.update(1.0, 0, 0, 0, 0, G, 0.0)
    assert f.quaternion() == q
    f.update(1.0, 0, 0, 0, 0, G, 5.0)                     # a stall: clamped to max_dt
    assert abs(f.euler()[0]) < 0.11
