"""RGB-D observation, bounded scan-to-map correction and conservative floor evidence."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .registration import Search, localize, match, plus, rel, scan, tf, voxel
from .trajectory import NOISE, arc, spline


class Refused(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Refused(message)


def intrinsics(spec):
    k = np.array([[spec["fx"], 0.0, spec["cx"]], [0.0, spec["fy"], spec["cy"]], [0.0, 0.0, 1.0]])
    d = np.array([spec["distortion"].get(n, 0.0) for n in "k1 k2 p1 p2 k3 k4 k5 k6".split()], float)
    require(np.isfinite(k).all() and np.isfinite(d).all() and min(k[0, 0], k[1, 1]) > 0, "Bad intrinsics")
    return k, d


class Camera:
    def __init__(self, cal):
        require(
            cal.get("ready") and (cal.get("base_calibration") or {}).get("calibrated"),
            "Need calibrated RGB-D camera",
        )
        self.cal = cal
        t = np.asarray(cal["base_to_color"], float)
        require(t.shape == (4, 4) and np.isfinite(t).all(), "Invalid camera transform")
        self.R, self.t = t[:3, :3], t[:3, 3]
        self.color = intrinsics(cal["color"])
        self.size = (cal["color"]["width"], cal["color"]["height"])
        spec = cal["depth_grid"]
        w, h = spec["width"], spec["height"]
        require((w, h) == (640, 360), "Set 3D perception to the 640 × 360 registered grid")
        y, x = np.mgrid[:h, :w]
        pixels = np.stack([x, y], axis=-1).astype(float)
        undistorted = cv2.undistortPoints(pixels.reshape(-1, 1, 2), *intrinsics(spec)).reshape(-1, 2)
        self.rays = np.einsum("ij,kj->ik", np.c_[undistorted, np.ones(w * h)], self.R).reshape(h, w, 3)

    def points(self, z):
        return self.rays * z[..., None] + self.t

    def floor_click(self, uv, z):
        w, h = self.size
        u, v = uv
        require(0 <= u < w and 0 <= v < h, "Click inside the RGB image")
        x, y = int((int(u) + 0.5) * 640 / w), int((int(v) + 0.5) * 360 / h)
        patch = z[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        values = patch[patch > 0]
        require(len(values) >= 12 and z[y, x] > 0 and np.ptp(values) < 0.14, "Depth missing or on an edge")
        p = self.rays[y, x] * np.median(values) + self.t
        require(abs(p[2]) <= 0.035, "Select measured floor, away from objects")
        return p[:2]

    def project(self, xyz):
        optical = np.einsum("ij,jk->ik", xyz - self.t, self.R)
        uv = np.full((len(xyz), 2), np.nan)
        ok = optical[:, 2] > 0.10
        if ok.any():
            uv[ok] = cv2.projectPoints(optical[ok], np.zeros(3), np.zeros(3), *self.color)[0].reshape(-1, 2)
        return uv


@dataclass
class Frame:
    stamp: float
    odom: np.ndarray
    epoch: float
    rgb: np.ndarray
    z: np.ndarray
    camera: Camera
    received: float


class Grid:
    max_length = 8.0
    noise = NOISE

    def __init__(self, base, origin, resolution):
        self.base, self.origin, self.res = base, origin, resolution
        self.h, self.w = base.shape
        self.surface = base.copy()
        self.live = np.zeros_like(base, bool)
        self.update([])

    def index(self, p):
        return np.floor((np.asarray(p) - self.origin) / self.res).astype(int)

    def world(self, p):
        return self.origin + (np.asarray(p) + 0.5) * self.res

    def pixels(self, p):
        return (np.asarray(p) - self.origin) / self.res * [1, -1] + [-0.5, self.h - 0.5]

    def target(self, click):
        u, v = click
        require(0 <= u < self.w and 0 <= v < self.h, "Outside map")
        return self.world([int(u), self.h - 1 - int(v)])

    def update(self, observations):
        self.surface = self.base.copy()
        self.live.fill(False)
        for floor, _ in observations:
            self.live.flat[floor] = True
            self.surface[(self.surface == -1) & self.live] = 0
        for _, raised in observations:
            self.surface.flat[raised] = 100
        free = self.surface == 0
        free[[0, -1]] = False
        free[:, [0, -1]] = False
        self.clearance = (distance_transform_edt(free) - math.sqrt(0.5)) * self.res

    def check(self, a, b, radius):
        # Clearance is 1-Lipschitz. Account for subcell displacement and half the sampling interval.
        n = max(1, math.ceil(np.linalg.norm(b - a) / 0.015))
        samples = np.linspace(a, b, n + 1)
        ix = self.index(samples)
        if (ix < 0).any() or (ix >= [self.w, self.h]).any():
            return False
        delta = np.linalg.norm(self.world(ix) - samples, axis=1)
        return bool(np.all(self.clearance[ix[:, 1], ix[:, 0]] >= radius + delta + 0.0075))

    def clear_path(self, path, radius, turn):
        # At most half a sample interval from a tested point along each chord.
        d = arc(path)
        step = np.diff(d).max()
        ix = self.index(path)
        if (ix < 0).any() or (ix >= [self.w, self.h]).any():
            return False
        delta = np.linalg.norm(self.world(ix) - path, axis=1)
        needed = radius + self.noise.spread(d + step / 2, turn) + delta + step / 2
        return bool(np.all(self.clearance[ix[:, 1], ix[:, 0]] >= needed))

    def plan(self, start, target, radius, turn=0.0):
        length = np.linalg.norm(target - start)
        require(0.06 <= length <= self.max_length, "Choose a target within the planning range (minimum 6 cm)")
        require(self.check(start, start, radius + self.noise.spread(0)), "Start lacks clearance or mapped floor")
        require(
            self.check(target, target, radius + self.noise.spread(length, turn)),
            "Target lacks clearance for expected drift",
        )
        direct = spline([start, target], 1 / 3)
        if self.clear_path(direct, radius, turn):
            return direct
        a, b = tuple(self.index(start)), tuple(self.index(target))
        # Euclidean distance lower-bounds travelled distance for the search.
        # The final check below uses the full spline arc, including detours.
        yy, xx = np.ogrid[: self.h, : self.w]
        dist = np.hypot(xx - a[0], yy - a[1]) * self.res
        spare = self.clearance - radius - self.noise.spread(dist, turn)
        allowed = spare >= 0.008
        frontier, cost, back = [(0.0, a)], {a: 0.0}, {}
        while frontier:
            _, u = heapq.heappop(frontier)
            if u == b:
                break
            x, y = u
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                v = (x + dx, y + dy)
                if not (allowed[y + dy, x + dx] and allowed[y + dy, x] and allowed[y, x + dx]):
                    continue
                total = cost[u] + math.hypot(dx, dy) * (1 + 0.07 / (0.03 + spare[y + dy, x + dx]))
                if total < cost.get(v, math.inf):
                    cost[v], back[v] = total, u
                    heapq.heappush(frontier, (total + math.dist(v, b), v))
        require(b in back, "No connected corridor with this footprint")
        cells = [b]
        while cells[-1] != a:
            cells.append(back[cells[-1]])
        path = [start, *self.world(cells[::-1][1:-1]), target]
        # Try generous corner clearance first. Reject smoothing that cuts into obstacles.
        for extra in (0.10, 0.055, 0.02, 0.0):
            controls = [start]
            i = 0
            while i < len(path) - 1:
                for j in range(len(path) - 1, i, -1):
                    budget = radius + self.noise.spread(np.linalg.norm(path[j] - start), turn)
                    if self.check(path[i], path[j], budget + extra):
                        controls.append(path[j])
                        i = j
                        break
                else:
                    break
            if i != len(path) - 1:
                continue
            for shoulder in (0.42, 0.32, 0.20, 0.10):
                route = spline(controls, shoulder)
                if (
                    arc(route)[-1] <= self.max_length
                    and self.clear_path(route, radius, turn)
                    and np.linalg.norm(np.diff(route, axis=0), axis=1).min() > 0.0001
                ):
                    return route
        raise Refused("No continuous spline fits the footprint and drift allowance")


class Mapper:
    def __init__(self, directory: Path | None):
        self.reference = None
        if directory and directory.exists():
            with np.load(directory / "grid.npz", allow_pickle=False) as data:
                base = np.where(data["mat"], 100, data["state"]).astype(np.int8)
                self.grid = Grid(base, data["origin"], float(data["resolution"]))
            self.reference = Search(np.load(directory / "full-atlas.npy", allow_pickle=False).astype(float))
        else:
            self.grid = Grid(np.full((420, 420), -1, np.int8), np.array([-8.4, -8.4]), 0.04)
        self.history = deque(maxlen=36)
        self.scans = deque(maxlen=16)
        self.reseed_required = False
        self.pose = self.last = self.fix = None
        self.status = "Awaiting view"
        self.quality = {}
        self.trusted = False

    def add(self, frame, seed=None):
        self.trusted = False
        if self.last is not None:
            if self.last.epoch != frame.epoch or self.last.camera.cal != frame.camera.cal or seed is not None:
                self.__reset()
            else:
                require(frame.stamp > self.last.stamp, "Repeated or reversed camera time")
        rays = frame.camera.rays[::4, ::4].reshape(-1, 3)
        surfaces, _ = scan(frame.z[::4, ::4], (rays, frame.camera.t))
        if self.last is None:
            pose = np.asarray(seed, float) if seed is not None else frame.odom.copy() if self.reference else np.zeros(3)
        else:
            pose = plus(self.pose, rel(self.last.odom, frame.odom))
        # Only separated views contribute to the registration window.
        if self.reference:
            # Bring previous scans into the current robot frame, using T_current^-1 T_previous.
            window = [tf(s, rel(frame.odom, o)) for t, o, _, s in list(self.scans)[-6:] if frame.stamp - t < 45]
            result = localize(self.reference, voxel(np.vstack([*window, surfaces])), pose)
            ok, peak, margin, fraction, spread, strength, *candidate = result
            self.quality = dict(
                peak=float(peak),
                margin=float(margin),
                inliers=float(fraction),
                spread_m=float(spread),
                strength=float(strength),
            )
            # History can still fit after a pickup. Require support from this frame alone.
            new = np.asarray(candidate)
            if ok and window:
                check = self.reference.refine(surfaces, new)
                ok = False
                if check is not None:
                    fit, support, width = check
                    residual = rel(new, fit[0])
                    self.quality["current_inliers"] = float(support)
                    ok = (
                        support > 0.50
                        and width > 0.12
                        and fit[4] > 2
                        and np.linalg.norm(residual[:2]) < 0.06
                        and abs(residual[2]) < 0.05
                    )
            if ok and self.fix is not None:
                diff = rel(pose, new)
                if np.linalg.norm(diff[:2]) >= 0.18 or abs(diff[2]) >= 0.12:
                    self.reseed_required = True
            self.trusted = bool(ok and not self.reseed_required)
            if self.trusted:
                if self.fix is None:
                    self.history.clear()
                pose, self.fix = new, frame
                self.status = "Atlas fix"
            elif self.reseed_required:
                self.status = "Pose jump · reseed required"
            else:
                self.status = "No fresh fix · verify map position"
        else:
            self.status = "Local odometry"
            if self.scans:
                world = voxel(np.vstack([tf(s, p) for _, _, p, s in self.scans]))
                m = match(cKDTree(world[:, :3]), world, surfaces, pose)
                if m and m[2] > 0.16 and m[4] > 2 and np.linalg.norm(m[0] - pose) < 0.05:
                    pose = m[0]
                    self.status = "Local scan match"
            self.trusted = True
        if not self.scans or np.linalg.norm(rel(self.scans[-1][1], frame.odom)) > 0.055:
            self.scans.append((frame.stamp, frame.odom, pose, surfaces))
        self.last, self.pose = frame, pose
        while self.history and frame.stamp - self.history[0][0] > 30:
            self.history.popleft()
        if self.trusted:
            self.history.append((frame.stamp, self.evidence(frame)))
        self.grid.update([e for _, e in self.history])

    def __reset(self):
        self.history.clear()
        self.scans.clear()
        self.reseed_required = False
        self.pose = self.last = self.fix = None
        self.trusted = False
        self.grid.update([])

    def evidence(self, frame):
        z = frame.z
        p = frame.camera.points(z)
        good = (z > 0.28) & (z < 3.1) & (np.hypot(p[:, :, 0], p[:, :, 1]) > 0.34)
        xyz = p[good]
        ix = self.grid.index(tf(xyz, self.pose)[:, :2])
        x, y = ix.T
        within = (x >= 0) & (y >= 0) & (x < self.grid.w) & (y < self.grid.h)
        h = xyz[:, 2]

        def ids(valid):
            return np.unique((y * self.grid.w + x)[valid & within])

        return ids(abs(h) < 0.025), ids(((h > 0.04) & (h < 1.65)) | (h < -0.05))
