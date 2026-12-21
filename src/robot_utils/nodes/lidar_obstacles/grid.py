"""Short-lived elevation evidence, reprojected from measured points on each update."""

import math
from collections import deque

import numpy as np

from ..lidar_slam.tilt import slip_risk
from ..swerve.constants import FRAME

RADIUS = 4.0
CEILING = 0.20
CELL = 0.01
HISTORY = 0.6
DTYPE = np.dtype(
    [
        ("x_cm", "<i2"),
        ("y_cm", "<i2"),
        ("height_mm", "<i2"),
        ("age_ms", "<u2"),
        ("hits", "<u2"),
        ("evidence", "u1"),
        ("hazard", "u1"),
    ]
)


def plane(p):
    # Robust residual fit after IMU levelling. Reject narrow strips and elevated fits.
    x, y, z = p.T
    mask = (x * x + y * y < 2.2**2) & (abs(z) < 0.038)
    for clip in (0.018, 0.011, 0.011):
        if mask.sum() < 120:
            raise ValueError("Insufficient floor support")
        a = np.column_stack((x[mask], y[mask], np.ones(mask.sum())))
        b, _, _, singular = np.linalg.lstsq(a, z[mask], rcond=None)
        if singular[-1] < 0.08 * singular[0]:
            raise ValueError("Narrow floor support")
        mask &= abs(z - x * b[0] - y * b[1] - b[2]) < clip
    if abs(b[2]) > 0.03 or np.linalg.norm(b[:2]) > 0.035:
        raise ValueError("Uncertain ground alignment")
    return b


class Grid:
    def __init__(self):
        self.history = deque(maxlen=14)
        self.prev = None
        self.recent = {}

    def update(self, s):
        if s.tilt_rad is None:
            self.history.clear()
            self.recent.clear()
            raise ValueError("Missing head IMU")
        if self.prev is not None:
            t, epoch, odom, tilt = self.prev
            dt = s.t - t
            if (
                slip_risk(s.tilt_rad)
                or slip_risk(tilt)
                or epoch != s.epoch
                or not 0 < dt <= 0.18
                or np.linalg.norm(s.odom[:2, 3] - odom[:2, 3]) > 0.03 + 1.5 * dt
                or np.linalg.norm(s.odom[:2, :2] - odom[:2, :2]) > 0.05 + 4 * dt
                or np.linalg.norm(np.subtract(s.tilt_rad, tilt)) > 0.035
            ):
                self.history.clear()
                self.recent.clear()
        self.prev = (s.t, s.epoch, s.odom, s.tilt_rad)
        while self.history and s.t - self.history[0][0] > HISTORY:
            self.history.popleft()
        r = s.odom[:2, :2]
        tr = s.odom[:2, 3]
        p = s.points
        p = p[(p[:, 2] > -0.12) & (p[:, 2] < CEILING) & (np.abs(p[:, :2]).max(axis=1) > 0.23)].copy()
        p[:, :2] = np.einsum("ij,kj->ki", r, p[:, :2]) + tr
        self.history.append((s.t, p))
        q = np.concatenate([row for _, row in self.history])
        ages = np.repeat([s.t - t for t, _ in self.history], [len(row) for _, row in self.history])
        q[:, :2] = np.einsum("ji,kj->ki", r, q[:, :2] - tr)
        keep = (np.sum(q[:, :2] ** 2, axis=1) <= RADIUS**2) & (np.abs(q[:, :2]).max(axis=1) > 0.23)
        q, ages = q[keep], ages[keep]
        b = plane(q)
        x, y, z = q.T
        h = (z - b[0] * x - b[1] * y - b[2]) * 1000
        w = np.exp(-ages / 0.3)
        ix, iy = np.rint(q[:, :2].T / CELL).astype(int)
        keys = (ix + 400) * 801 + iy + 400
        ids, first, inv, hits = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
        out = np.empty(len(ids), DTYPE)
        out["x_cm"], out["y_cm"] = ix[first], iy[first]
        # Keep separate peak evidence for thin elevated surfaces.
        out["height_mm"] = np.rint(np.bincount(inv, w * h) / np.bincount(inv, w))
        out["hits"] = np.minimum(hits, 65535)
        age = np.full(len(ids), np.inf)
        np.minimum.at(age, inv, ages)
        out["age_ms"] = np.rint(age * 1000)
        # Decayed beta evidence in 5 cm patches. Require support across sweeps.
        patch = ((ix + 400) // 5) * 161 + (iy + 400) // 5
        above = h >= 10
        total = np.bincount(patch, w)
        high = np.bincount(patch, w * above)
        score = (1 + high) / (2 + total)

        def persistent(mask):
            newest = np.full(len(total), np.inf)
            oldest = np.full(len(total), -np.inf)
            np.minimum.at(newest, patch[mask], ages[mask])
            np.maximum.at(oldest, patch[mask], ages[mask])
            return (oldest - newest > 0.025) & (newest < 0.25)

        small = persistent(h >= 30)
        broad = persistent(above) & (score > 0.65) & (high >= 3)
        idx = patch[first]
        out["evidence"] = np.rint(255 * score[idx])
        top = np.full(len(out), -np.inf)
        np.maximum.at(top, inv, h)
        out["hazard"] = (((top >= 30) & small[idx]) | ((top >= 10) & broad[idx])) & (age < 0.25)
        front = (out["hazard"] > 0) & (abs(out["y_cm"]) <= 27) & (out["x_cm"] > 0)
        # A thin cable may return only intermittently. Keep near-field
        # positives in odometry separately from the 600 ms observation grid.
        self.recent = {k: t for k, t in self.recent.items() if s.t - t[0] < 10}
        near = (out["hazard"] != 0) & (np.hypot(out["x_cm"], out["y_cm"]) < 85)
        local = np.column_stack((out["x_cm"][near], out["y_cm"][near])) / 100
        # Bin only for deduplication. Retain the measured position rather
        # than snapping a cable up to 14 mm closer to the turning corners.
        world = local @ r.T + tr
        for key, point in zip(np.rint(world * 50).astype(int), world):
            self.recent[tuple(key)] = (s.t, point)
        held = np.array([point for _, point in self.recent.values()]).reshape(-1, 2)
        remembered = (held - tr) @ r
        # Occluded under the current frame. History cannot observe what
        # supports the robot. Keep the record in odometry until it expires.
        remembered = remembered[np.abs(remembered).max(axis=1) > FRAME / 2]
        return dict(
            remembered_xy_m=np.round(remembered, 3).tolist(),
            slip_risk=bool(slip_risk(s.tilt_rad)),
            seq=s.seq,
            epoch=s.epoch,
            t=s.t,
            odom=[*tr.tolist(), math.atan2(r[1, 0], r[0, 0])],
            tilt_rad=s.tilt_rad,
            sweeps=len(self.history),
            span_ms=round((s.t - self.history[0][0]) * 1000),
            floor=b.tolist(),
            cells=len(out),
            hazards=int(out["hazard"].sum()),
            front_m=int(out["x_cm"][front].min()) / 100 if front.any() else None,
        ), out
