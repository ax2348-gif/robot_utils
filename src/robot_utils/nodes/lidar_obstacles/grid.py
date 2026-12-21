"""Short-lived elevation evidence, reprojected from measured points on each update."""

import math
from collections import deque

import numpy as np
from scipy.ndimage import minimum_filter

from ..lidar.codec import X as SENSOR_X

from ..lidar_slam.tilt import slip_risk
from ..swerve.constants import FRAME

RADIUS = 4.0
CEILING = 0.20
CELL = 0.01
HISTORY = 0.8
MIN_SPAN = 0.5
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


def correct_ring(points):
    """Compensate the measured range bias only when widely visible in this sweep."""
    x, y, z = points.T
    radius = np.hypot(x - SENSOR_X, y)
    # Check for a simultaneous rise and fall across independent azimuth sectors.
    sector = np.floor((np.arctan2(y, x - SENSOR_X) + np.pi) * 8 / np.pi).astype(int)
    bands = []
    for lo, hi in ((1.33, 1.45), (1.48, 1.62), (1.81, 1.93)):
        valid = (radius >= lo) & (radius < hi) & (abs(z) < 0.04)
        count = np.bincount(sector[valid], minlength=17)
        mean = np.bincount(sector[valid], z[valid], minlength=17) / np.maximum(1, count)
        mean[count < 3] = np.nan
        bands.append(mean)
    rise = bands[1] - np.maximum(bands[0], bands[2])
    if np.count_nonzero(rise > .008) >= 5:
        # This mast and sensor, metres. Correct before transforming to odometry.
        z -= np.interp(radius, [1.45, 1.48, 1.56, 1.65, 1.82], [0., .016, .016, .013, 0.])


class Grid:
    def __init__(self):
        self.history = deque(maxlen=18)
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
        correct_ring(p)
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
        # Vote once per sweep in each 5 cm patch, after odometry reprojection.
        # A dense burst in one scan must never count as temporal support.
        patch = ((ix + 400) // 5) * 161 + (iy + 400) // 5
        times = np.array([s.t - t for t, _ in self.history])
        sweep = np.searchsorted(-times, -ages)
        shape = (len(times), 161 * 161)
        key = sweep * shape[1] + patch
        count = np.bincount(key, minlength=shape[0] * shape[1]).reshape(shape)
        raised = np.bincount(key[h >= 10], minlength=count.size).reshape(shape)
        votes = raised * 2 > count
        score = votes.sum(axis=0) / np.maximum(1, (count > 0).sum(axis=0))

        def persistent(mask):
            newest = np.min(np.where(mask, times[:, None], np.inf), axis=0)
            oldest = np.max(np.where(mask, times[:, None], -np.inf), axis=0)
            return (oldest - newest >= MIN_SPAN - 1e-6) & (newest < 0.25) & (mask.sum(axis=0) >= 4)

        # Tall objects are sparsely sampled at distance. Pool only their
        # temporal votes over 10 cm, keeping the actual 1 cm hit locations.
        coarse = ((ix + 400) // 10) * 81 + (iy + 400) // 10
        tall_key = sweep * (81 * 81) + coarse
        tall = np.bincount(tall_key[h >= 30], minlength=len(times) * 81 * 81).reshape(len(times), -1) > 0
        confirmed_tall = persistent(tall)[coarse[first]]
        # Compare adjacent 5 cm patches rather than declaring an entire
        # gently raised floor hazardous. Require repeated spatial support.
        total = np.bincount(patch, minlength=shape[1])
        mean = np.bincount(patch, np.clip(h, -30, 50), minlength=shape[1]) / np.maximum(1, total)
        supported = (count > 0).sum(axis=0) >= 4
        floor = np.where(supported, mean, np.inf).reshape(161, 161)
        adjacent = minimum_filter(floor, footprint=[[0,1,0],[1,0,1],[0,1,0]], mode="constant", cval=np.inf)
        broad = persistent(votes) & (score >= 0.65) & (mean - adjacent.ravel() >= 10)
        idx = patch[first]
        out["evidence"] = np.rint(255 * score[idx])
        top = np.full(len(out), -np.inf)
        np.maximum.at(top, inv, h)
        out["hazard"] = (((top >= 30) & confirmed_tall) | ((top >= 10) & broad[idx])) & (age < 0.25)
        front = (out["hazard"] > 0) & (abs(out["y_cm"]) <= 27) & (out["x_cm"] > 0)
        # A thin cable may return only intermittently. Keep near-field
        # positives in odometry separately from the 800 ms observation grid.
        self.recent = {k: t for k, t in self.recent.items() if s.t - t[0] < 10}
        near = (out["hazard"] != 0) & (np.hypot(out["x_cm"], out["y_cm"]) < 85)
        local = np.column_stack((out["x_cm"][near], out["y_cm"][near])) / 100
        # Bin only for deduplication. Retain the measured position rather
        # than snapping a cable up to 14 mm closer to the turning corners.
        world = local @ r.T + tr
        for key, point, height in zip(np.rint(world * 50).astype(int), world, out['height_mm'][near]):
            self.recent[tuple(key)] = (s.t, point, int(height))
        heights = np.array([item[2] for item in self.recent.values()])
        held = np.array([item[1] for item in self.recent.values()]).reshape(-1, 2)
        remembered = (held - tr) @ r
        # Occluded under the current frame. History cannot observe what
        # supports the robot. Keep the record in odometry until it expires.
        visible = np.abs(remembered).max(axis=1) > FRAME / 2
        return dict(
            remembered_xy_m=np.round(remembered[visible], 3).tolist(),
            remembered_height_mm=heights[visible].tolist(),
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
