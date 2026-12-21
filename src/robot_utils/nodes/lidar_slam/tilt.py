"""ME450 fixed-mast gravity estimate. Host receipt time, no dependence on SLAM."""

import math
from collections import deque

import numpy as np

# Fixed mast. Mean stationary specific force across December office sessions.
# Project IMU +Y into the horizontal plane. Axis signs checked against
# estimator acceleration on the office run. This is not a factory transform.
UP = np.array([-4.69, -0.05, 8.46])
UP /= np.linalg.norm(UP)
X = np.cross([0.0, 1.0, 0.0], UP)
X /= np.linalg.norm(X)
BASE = np.array([X, np.cross(UP, X), UP])
BIAS = np.deg2rad([0.075, -0.10, 0.16])


def tilt_error(angles):
    # Fixed mast's residual offset measured on the December office replay.
    return math.hypot(angles[0] - math.radians(-0.56), angles[1])


def slip_risk(angles):
    return tilt_error(angles) > math.radians(1.5)


def level(q, roll, pitch):
    """Rotate base-frame returns to roll/pitch-level axes about the base origin."""
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    x, y, z = q.T
    h = sr * y + cr * z
    return np.column_stack((cp * x + sp * h, cr * y - sr * z, -sp * x + cp * h))


class Tilt:
    def __init__(self):
        self.gravity = np.array([0.0, 0.0, 1.0])
        self.stamps = deque()
        self.rows = deque(maxlen=160)
        self.last = None
        self.count = 0
        self.idle = False

    def add(self, t, index, accel, gyro):
        if not np.isfinite([t, index, *accel, *gyro]).all():
            raise ValueError("Invalid head IMU")
        if self.last is not None:
            dt = t - self.last[0]
            if not 0 <= dt < 0.16 or (int(index) - self.last[1]) % 65536 != 1:
                self.__init__()
        self.last = (t, int(index))
        # The receiver runs at 100 Hz. Bursty UDP delivery must not turn one
        # gyro sample into 90 ms of rotation. Track the earliest recent phase.
        self.count += 1
        phase = t - 0.01 * self.count
        while self.stamps and self.stamps[-1][1] >= phase:
            self.stamps.pop()
        self.stamps.append((self.count, phase))
        while self.stamps[0][0] < self.count - 400:
            self.stamps.popleft()
        stamp = self.stamps[0][1] + 0.01 * self.count
        if self.rows and stamp <= self.rows[-1][0]:
            self.rows.clear()
        w = BASE @ (np.asarray(gyro) - BIAS)
        a = BASE @ accel
        g = self.gravity
        # Gravity in body axes obeys g_dot = g cross angular velocity.
        g = g + 0.01 * np.cross(g, w)
        length = np.linalg.norm(a)
        if abs(length - 9.68) < 0.65 and np.linalg.norm(w) < 0.12:
            gain = 0.03 if self.idle else 0.001
            g += gain * (a / length - g)
        self.gravity = g / np.linalg.norm(g)
        x, y, z = self.gravity
        self.rows.append((stamp, math.atan2(y, z), math.atan2(-x, math.hypot(y, z))))

    def read(self, records, ts, idle):
        self.idle = idle
        while not self.rows or self.rows[-1][0] < ts[-1]:
            item = next(records, None)
            if item is None:
                return None
            h, b = item
            if h["type"] == "ping":
                continue
            fields = h["fields"]
            cols = [fields.index(k) for k in ("t_capture", "frame_index", "ax", "ay", "az", "gx", "gy", "gz")]
            for row in np.frombuffer(b, "<f8").reshape(-1, len(fields))[:, cols]:
                gyro = row[5:]
                if not h.get("lidar_node_version") or h["lidar_node_version"] == "1.2.0":
                    gyro = np.deg2rad(gyro)
                self.add(row[0], row[1], row[2:5], gyro)
        if len(self.rows) < 15 or self.rows[0][0] > ts[0]:
            return None
        times, r, p = np.asarray(self.rows).T
        if np.any(np.diff(times[times >= ts[0] - 0.02]) > 0.035):
            return None
        return np.interp(ts, times, r), np.interp(ts, times, p)


class FloorTrim:
    """Track slow alignment error only with broad, nearly level ground support."""

    def __init__(self):
        self.bias = np.zeros(2)
        self.seen = 0

    def observe(self, points, angles):
        x, y, z = points.T
        keep = (np.abs(z) < 0.08) & (x * x + y * y < 2.2**2)
        for width in (0.032, 0.018):
            if keep.sum() < 220:
                return
            a = np.column_stack((x[keep], y[keep], np.ones(keep.sum())))
            coeff, _, _, singular = np.linalg.lstsq(a, z[keep], rcond=None)
            if singular[-1] < 0.2 * singular[0]:
                return
            u, v, h = coeff
            keep &= np.abs(z - u * x - v * y - h) < width
        residual = np.array([-v, u])
        if keep.sum() < 220 or abs(h) > 0.03 or np.linalg.norm(residual) > 0.035 or np.linalg.norm(angles) > 0.035:
            return
        gain = 1 / (self.seen + 1) if self.seen < 10 else 0.065
        self.bias = np.clip(self.bias + gain * residual, -0.026, 0.026)
        self.seen += 1
