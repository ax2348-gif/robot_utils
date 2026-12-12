"""The pivot calibration (camera x, y from the IMU's lever arm about each back wheel) with a simulated rigid base and
camera IMU (real time, no hardware): the fit, the composition into the camera pose, the checks, and the safety."""
import contextlib
import math
import threading
import time

import numpy as np
import pytest

from robot_utils.nodes.description.frames import make_T, rpy_to_matrix
from robot_utils.nodes.description.node import compose_camera, pivot_quality
from robot_utils.nodes.description.routines import (Aborted, PivotParams, fit_lever, pivot_points, pivot_xy, run_pivot,
                                                    validate_pivot)

OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
R_BD = rpy_to_matrix(math.radians(1.5), math.radians(20), math.radians(-7)) @ OPT     # base <- depth_optical
T_DI = np.array([0.012, -0.004, 0.006])                                              # the IMU in depth_optical
R_DI = rpy_to_matrix(0.02, -0.01, 0.03)                                               # depth_optical <- imu
CAM_XY = np.array([0.14, 0.03])                                                       # depth_optical in the base
P_IMU = np.array([*CAM_XY, 0.9]) + R_BD @ T_DI                                        # the IMU in the base
R_BI = R_BD @ R_DI                                                                    # base <- imu
G = 9.81


class PivotBase:
    """A rigid base following the commanded body twist (vx, vy, omega) with a first-order lag; 100 Hz ticks. It keeps
    the IMU's specific force and angular rate (IMU frame), as the camera would read them."""

    def __init__(self, lag=0.05, tilt_dps=0.0):
        self.lag, self.cmd, self.tw = lag, np.zeros(3), np.zeros(3)
        self.heading, self.f_imu, self.w_imu = 0.0, R_BI.T @ [0, 0, G], np.zeros(3)
        self.tilt = math.radians(tilt_dps)
        self.lock = threading.Lock()
        self.controlled, self.estops, self.steered = False, [], 0
        self.stop = threading.Event()
        self.ticks = []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t_prev = time.monotonic()
        while not self.stop.is_set():
            time.sleep(0.005)
            t = time.monotonic()
            dt, t_prev = t - t_prev, t
            with self.lock:
                cmd = self.cmd if self.controlled else np.zeros(3)
                dtw = (cmd - self.tw) / self.lag
                self.tw = self.tw + dtw * dt
                v, w, al = np.array([*self.tw[:2], 0.0]), self.tw[2], dtw[2]
                W, A = np.array([0, 0, w]), np.array([0, 0, al])
                # a point p of the body, in body axes: dv/dt + w x v + alpha x p + w x (w x p)
                a = np.array([*dtw[:2], 0.0]) + np.cross(W, v) + np.cross(A, P_IMU) + np.cross(W, np.cross(W, P_IMU))
                self.f_imu = R_BI.T @ (a + [0, 0, G])
                self.w_imu = R_BI.T @ (W + (np.array([self.tilt, 0, 0]) if self.controlled else 0))
                self.heading += w * dt
                self.ticks.append({"t_tick": t, "cmd_vx": cmd[0], "cmd_vy": cmd[1], "cmd_omega": cmd[2]})

    def state(self):
        return {"state": "running", "estop": {"latched": bool(self.estops)}, "lease": {"held": False}}

    @contextlib.contextmanager
    def control(self, who):
        self.controlled = True
        try:
            yield self
        finally:
            with self.lock:
                self.cmd = np.zeros(3)
            self.controlled = False

    def twist(self, vx, vy, w):
        with self.lock:
            self.cmd = np.array([vx, vy, w], float)

    def steer(self, vx, vy, w):
        self.steered += 1
        with self.lock:
            self.cmd = np.zeros(3)

    def estop(self, reason):
        self.estops.append(reason)

    def tick_rows(self, stop):
        i = 0
        while not stop.is_set():
            time.sleep(0.02)
            with self.lock:
                new, i = self.ticks[i:], len(self.ticks)
            if new:
                names = list(new[0])
                yield np.rec.fromarrays([np.array([r[n] for r in new]) for n in names], names=names), 0.0


class PivotCamera:
    def __init__(self, base: PivotBase, noise=0.02, vibration=0.0):
        self.base, self.noise, self.vibration = base, noise, vibration
        self.rng = np.random.default_rng(1)

    def description(self):
        return {"device": {"serial": "FAKE0002"}, "frames": {"depth_optical": {"parent": None},
                "imu": {"parent": "depth_optical", "rotation": R_DI.tolist(), "translation": T_DI.tolist()}}}

    def imu_rows(self, stop):
        bias_a, bias_g = np.array([0.05, -0.03, 0.08]), np.array([0.001, -0.0015, 0.004])
        while not stop.is_set():
            time.sleep(0.01)
            t = time.monotonic() - np.arange(10)[::-1] * 0.001
            with self.base.lock:
                f, w = self.base.f_imu.copy(), self.base.w_imu.copy()
            A = f + bias_a + self.rng.normal(0, self.noise, (10, 3))
            if self.vibration and self.base.controlled:
                A += self.rng.normal(0, self.vibration / np.sqrt(3), (10, 3))
            Gy = w + bias_g + self.rng.normal(0, 0.002, (10, 3))
            yield np.rec.fromarrays([t, A[:, 0], A[:, 1], A[:, 2], Gy[:, 0], Gy[:, 1], Gy[:, 2]],
                                    names=["t_sensor", "ax", "ay", "az", "gx", "gy", "gz"]), 0.0


FAST = dict(amplitude=0.25, frequency=0.3, cycles=4, align_s=0.2, settle_s=0.3, confirm=True)


@pytest.fixture
def rig():
    base = PivotBase()
    yield base, PivotCamera(base, vibration=0.4)
    base.stop.set()


def test_validation_refuses_unsafe_requests():
    for bad, msg in [(dict(confirm=False), "confirm"), (dict(amplitude=0.6, confirm=True), "amplitude"),
                     (dict(amplitude=0.5, frequency=0.25, confirm=True), "angular acceleration"),
                     (dict(frequency=0.1, confirm=True), "frequency"), (dict(cycles=1, confirm=True), "cycles")]:
        with pytest.raises(ValueError, match=msg):
            validate_pivot(PivotParams(**bad))
    validate_pivot(PivotParams(confirm=True))                   # the defaults pass


def test_fit_lever_recovers_the_lever_arm_with_bias_and_vibration():
    """Synthetic: a swing about a vertical axis; r across the axis comes back, whatever the constant term."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 40, 0.001)
    w0 = 2 * np.pi * 0.3
    om = 0.25 * w0 * np.sin(w0 * t)
    al = 0.25 * w0 * w0 * np.cos(w0 * t)
    R = rpy_to_matrix(0.3, -0.2, 1.0)                           # imu <- world
    r_w = np.array([0.31, -0.12, 0.4])                          # the IMU from the axis (z part unobservable)
    W, A = np.outer(om, [0, 0, 1]), np.outer(al, [0, 0, 1])
    a = np.cross(A, r_w) + np.cross(W, np.cross(W, r_w)) + [0, 0, G]
    acc = a @ R.T + [0.05, 0.02, -0.04] + rng.normal(0, 0.5, a.shape)      # ~the robot's in-band vibration
    gyro = W @ R.T + rng.normal(0, 0.003, W.shape)
    out = fit_lever(t, acc, gyro, 2.0, 38.0, 0.9)
    want = R @ np.array([0.31, -0.12, 0.0])
    assert np.linalg.norm(np.array(out["r_imu"]) - want) < 0.015, (out["r_imu"], want)   # ~0.5 cm per axis (seeds)
    assert out["residual_rms"] < out["signal_rms"]


def test_pivot_recovers_the_camera_xy_and_checks_the_wheels(rig):
    base, cam = rig
    meta, raw = run_pivot(cam, base, PivotParams(**FAST))
    assert [x["pivot"] for x in meta["pivots"]] == ["RL", "RR"] and base.steered and not base.estops
    xy = pivot_xy(meta, R_BD)
    assert np.allclose(xy["xy"], CAM_XY, atol=0.01), xy
    assert xy["ray_angle_deg"] > 20 and all(abs(s - 1) < 0.05 for s in xy["scale"])
    assert abs(xy["wheel_vector_angle_error_deg"]) < 5.0
    # the camera pose takes x, y from it, z from the ground run, the rotation from the others
    nominal = {"xyz": [0.1, 0.0, 0.8], "rpy": [0, 0, 0]}
    T, used = compose_camera(nominal, {"id": "g", "result": {"normal": (R_BD.T @ [0, 0, 1]).tolist(), "height": 0.9}},
                             None, {**meta, "id": "p"})
    assert used["pivot"] == "p" and T[2, 3] == pytest.approx(0.9)
    assert "imu_ax" in raw and len(raw["windows"]) == 2
    # a yaw error shows as the wheel vector's direction
    off = pivot_xy(meta, rpy_to_matrix(0, 0, math.radians(4)) @ R_BD)
    assert off["wheel_vector_angle_error_deg"] - xy["wheel_vector_angle_error_deg"] == pytest.approx(4.0, abs=0.05)


def test_pivot_aborts_and_estops_on_tilt():
    base = PivotBase(tilt_dps=12.0)                            # a wheel lifting: the body rolls while it turns
    try:
        with pytest.raises(Aborted, match="tilt rate"):
            run_pivot(PivotCamera(base), base, PivotParams(**FAST))
        assert base.estops and not base.controlled
    finally:
        base.stop.set()


def test_bearings_triangulate_through_a_distance_scale_error():
    """The robot's case: the measured distances 4-5 % long (chassis roll / gyro scale). c + R r estimates disagree;
    the bearings' intersection doesn't care."""
    c = {"RL": [-0.1656, 0.1656], "RR": [-0.1656, -0.1656]}
    cam = np.array([0.155, 0.079])
    meta = {"imu_in_depth": {"rotation": np.eye(3).tolist(), "translation": [0, 0, 0]},
            "pivots": [{"pivot": n, "point_base": c[n], "r_imu": (np.array([*(cam - c[n]), 0.0]) * k).tolist()}
                       for n, k in (("RL", 1.057), ("RR", 1.040))]}
    xy = pivot_xy(meta, np.eye(3))
    assert np.allclose(xy["xy"], cam, atol=1e-6) and xy["spread_m"] > 0.01
    assert xy["scale"] == pytest.approx([1 / 1.057, 1 / 1.040], abs=1e-3)


def test_quality_gate():
    fit = {"pivot": "RL", "residual_rms": 0.01, "signal_rms": 0.2}
    good = {"xy": [0.1, 0], "ray_angle_deg": 55.0, "distances_m": [0.32, 0.39], "scale": [0.95, 0.96],
            "wheel_vector_angle_error_deg": 0.5}
    assert not pivot_quality({"pivots": [fit, {**fit, "pivot": "RR"}]}, good)
    bad = pivot_quality({"pivots": [{**fit, "residual_rms": 0.15}, fit]},
                        {**good, "ray_angle_deg": 10.0, "scale": [0.9, 1.0], "wheel_vector_angle_error_deg": 5.0})
    assert len(bad) == 4 and "yaw calibration" in bad[-1]
    assert pivot_quality({"pivots": [fit]}, {"xy": [0, 0]}) == ["needs both back wheels"]


def test_pivot_points_are_the_back_wheels():
    p = pivot_points()
    assert set(p) == {"RL", "RR"} and p["RL"][0] < 0 and p["RR"][0] < 0 and p["RL"][1] == -p["RR"][1]
