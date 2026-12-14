"""Experimental, read-only RGB-D consumer. All map additions go into a separate candidate file."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .consistency import depth_scan, floor_check
from .mapping import Refused
from .registration import Search, localize, match, plus, rel, tf, voxel, wrap
from .robot import Robot


def optimize(poses, edges):
    """Robust SE(2) least squares. Pose zero fixes the global gauge."""
    x = np.array(poses)
    i, j, d, precision, robust = map(np.array, zip(*edges))
    index = (3 * np.column_stack((i, j))[:, :, None] + np.arange(3)).reshape(-1, 6)
    rows = np.repeat(index, 6, axis=1).ravel()
    cols = np.tile(index, (1, 6)).ravel()
    for _ in range(6):
        u = rel(x[i], x[j])
        err = u - d
        err[:, 2] = wrap(err[:, 2])
        cost = np.einsum("ij,ijk,ik->i", err, precision, err)
        w = np.where(robust, 1 / (1 + cost / 16), 1.0)
        c, s = np.cos(x[i, 2]), np.sin(x[i, 2])
        jac = np.zeros((len(i), 3, 6))
        jac[:, 0, 0], jac[:, 0, 1] = -c, -s
        jac[:, 1, 0], jac[:, 1, 1] = s, -c
        jac[:, 2, 2] = -1
        jac[:, :, 3:] = -jac[:, :, :3]
        jac[:, 0, 2], jac[:, 1, 2] = u[:, 1], -u[:, 0]
        jt = jac.transpose(0, 2, 1) @ (precision * w[:, None, None])
        h = coo_matrix(((jt @ jac).ravel(), (rows, cols)), shape=(x.size, x.size)).tocsc()
        g = np.bincount(index.ravel(), np.einsum("ijk,ik->ij", jt, err).ravel(), minlength=x.size)
        dx = spsolve(h[3:, 3:], -g[3:]).reshape(-1, 3)
        if not np.isfinite(dx).all():
            raise ValueError("Degenerate graph")
        x[1:] += dx
        if abs(dx).max() < 2e-5:
            break
    return list(x)


class OnlineMap:
    """One bounded submap. No route, calibration or active-map write API."""

    def __init__(self, atlas, seed=None):
        self.atlas = Search(np.asarray(atlas, float))
        self.seed = None if seed is None else np.asarray(seed, float)
        if self.seed is not None and (self.seed.shape != (3,) or not np.isfinite(self.seed).all()):
            raise ValueError("Expected a finite map pose")
        self.last_sample = None
        self.tracking = False
        self.x = [np.zeros(3)]
        self.raw = []
        self.scans = []
        self.edges = []
        self.stamps = []
        self.pending = []
        self.anchors = []
        self.loops = 0
        self.lost = None
        self.epoch = None

    def _anchor(self, k, fix):
        if not self.anchors:
            # Require two separated fixes in agreement on the same rigid transform.
            for old, a in reversed(self.pending):
                travel = rel(self.x[old], self.x[k])
                if np.linalg.norm(travel[:2]) < 0.30:
                    continue
                diff = rel(plus(a, travel), fix)
                if np.linalg.norm(diff[:2]) < 0.10 and abs(diff[2]) < 0.065:
                    self.x[1:] = list(plus(a, rel(self.x[old], np.asarray(self.x[1:]))))
                    self.edges = [edge for edge in self.edges if edge[0] != 0]
                    self._pin(old, a)
                    self._pin(k, fix)
                    self.pending.clear()
                    return
            self.pending.append((k, fix))
            self.pending = self.pending[-15:]
        else:
            delta = rel(self.x[k], fix)
            if np.linalg.norm(delta[:2]) > 0.20 or abs(delta[2]) > 0.12:
                self.lost = "inconsistent map fix"
            elif np.linalg.norm(rel(self.x[self.anchors[-1]], self.x[k])) > 0.16:
                self._pin(k, fix)

    def _pin(self, k, fix):
        self.edges.append((0, k, fix, np.diag(1 / np.square([0.035, 0.035, 0.025])), True))
        self.anchors.append(k)

    def ingest(self, stamp, epoch, odom, cloud):
        """Consume one time-aligned pose and local XYZ/normal cloud. Returns True for a keyframe."""
        if self.lost:
            return False
        odom = np.asarray(odom, float)
        cloud = np.asarray(cloud, float)
        if odom.shape != (3,) or cloud.ndim != 2 or cloud.shape[1] != 6:
            self.lost = "invalid dimensions"
            return False
        if not np.isfinite(odom).all() or not np.isfinite(cloud).all() or not np.isfinite(stamp):
            self.lost = "invalid input"
            return False
        if self.last_sample is not None and not 0 < stamp - self.last_sample <= 60:
            self.lost = "camera discontinuity"
            return False
        self.last_sample = stamp
        if self.raw:
            step = rel(self.raw[-1], odom)
            if epoch != self.epoch or np.linalg.norm(step[:2]) > 0.45 or abs(step[2]) > 0.70:
                self.lost = "discontinuity"
                return False
            # A pickup may leave the wheel estimate completely unchanged.
            ref = Search(self.scans[-1])
            adjacent = match(ref.tree, ref.A, cloud, step)
            linked = adjacent is not None and adjacent[2] >= 0.10
            if (self.tracking or self.pending) and not linked:
                self.lost = "lost scan overlap"
                return False
            if np.linalg.norm(step[:2]) < 0.05 and abs(step[2]) < 0.07:
                return False
        if len(self.raw) >= 400:
            self.lost = "submap capacity reached"
            return False
        self.epoch = epoch
        k = len(self.x)
        if k == 1:
            self.x.append(np.array(self.seed if self.seed is not None else odom, float))
            self.edges.append((0, 1, self.x[-1].copy(), np.eye(3) * 1.0e5, False))
        else:
            self.x.append(plus(self.x[-1], step))
            sigma = 0.002 + 0.045 * np.linalg.norm(step[:2]) + 0.017 * abs(step[2])
            yaw = 0.0015 + 0.027 * np.linalg.norm(step[:2]) + 0.045 * abs(step[2])
            self.edges.append((k - 1, k, step, np.diag(1 / np.square([sigma, sigma, yaw])), False))
        self.stamps.append(stamp)
        self.raw.append(odom)
        self.scans.append(cloud)
        # Odometry predicts the local alignment. New geometric constraints update the whole submap.
        if k > 1 and linked:
            self.tracking = True
        for n in (1, 4, 9):
            if k <= n:
                continue
            if n == 1:
                m = adjacent
            else:
                ref = Search(self.scans[k - n - 1])
                guess = rel(self.x[k - n], self.x[k])
                m = match(ref.tree, ref.A, cloud, guess)
            if m:
                d, H, _, count, _ = m
                self.edges.append((k - n, k, d, H * min(1, 85 / count) / 0.051**2, True))
        if k > 22:
            candidates = [
                i
                for i in range(1, k - 20)
                if np.linalg.norm(self.x[i][:2] - self.x[k][:2]) < 0.65
                and abs(wrap(self.x[i][2] - self.x[k][2])) < 0.55
            ]
            for i in sorted(candidates, key=lambda i: np.linalg.norm(self.x[i][:2] - self.x[k][:2]))[:2]:
                d = rel(self.x[i], self.x[k])
                estimate = Search(self.scans[i - 1]).refine(cloud, d)
                if estimate:
                    m, support, width = estimate
                    if support > 0.65 and width > 0.2 and m[4] > 5 and np.linalg.norm(rel(d, m[0])) < 0.12:
                        self.edges.append((i, k, m[0], np.diag([500.0, 500.0, 900.0]), True))
                        self.loops += 1
                        break
        self.x = optimize(self.x, self.edges)
        recent = [tf(self.scans[j - 1], rel(self.x[k], self.x[j])) for j in range(max(1, k - 6), k + 1)]
        window = voxel(np.vstack(recent))
        good, *_, px, py, yaw = localize(self.atlas, window, self.x[k])
        if good and (self.tracking or k == 1):
            fix = np.array([px, py, yaw])
            single = self.atlas.refine(cloud, fix)
            if (
                single
                and single[1] > 0.45
                and single[2] > 0.12
                and single[0][4] > 2
                and np.linalg.norm(rel(single[0][0], fix)) < 0.075
            ):
                self._anchor(k, fix)
                self.x = optimize(self.x, self.edges)
        return True

    def status(self):
        return dict(
            keyframes=len(self.scans),
            edges=len(self.edges),
            loops=self.loops,
            anchors=len(self.anchors),
            aligned=bool(self.anchors and not self.lost),
            reason=self.lost,
        )

    def additions(self):
        """Novel surface voxels observed in three distinct views, separated in space."""
        if self.lost or not self.anchors:
            return np.empty((0, 6))
        bins = {}
        for pose, scan in zip(self.x[1:], self.scans):
            world = tf(scan, pose)
            novel = world[self.atlas.tree.query(world[:, :3])[0] > 0.11]
            for point in voxel(novel, (0.08, 0.08, 0.10)):
                key = tuple(np.floor(point[:3] / [0.08, 0.08, 0.10]).astype(int))
                entries = bins.setdefault(key, [])
                if len(entries) < 3 and all(np.linalg.norm(pose[:2] - v[0]) >= 0.10 for v in entries):
                    entries.append((pose[:2], point))
        return np.asarray([v[1][1] for v in bins.values() if len(v) >= 3]).reshape(-1, 6)

    def save(self, path):
        added = self.additions()
        # Exclusive creation only, never overwrite the source atlas or an earlier capture.
        with Path(path).open("xb") as out:
            np.savez_compressed(
                out,
                poses=np.asarray(self.x[1:]),
                stamps=self.stamps,
                odometry=self.raw,
                anchors=np.asarray(self.anchors, dtype=int) - 1,
                added_xyz_normals=added,
                status=json.dumps(self.status()),
            )
        return len(added)


async def collect(args):
    graph = OnlineMap(np.load(args.atlas, allow_pickle=False), args.seed)
    cal = None
    async with httpx.AsyncClient(base_url=args.nodes, trust_env=False, timeout=5.0) as client:
        sensor = Robot(client)
        until = time.monotonic() + args.seconds
        while time.monotonic() < until and not graph.lost:
            try:
                frame = await sensor.observe(survey=True)
            except (httpx.HTTPError, Refused) as exc:
                graph.lost = f"observation interrupted ({type(exc).__name__})"
                break
            if (cal is not None and frame.camera.cal != cal) or floor_check(frame)["status"] == "mismatch":
                graph.lost = "check camera calibration"
                break
            cal = frame.camera.cal
            if graph.ingest(frame.stamp, frame.epoch, frame.odom, depth_scan(frame)):
                status = graph.status()
                if status["aligned"] and status["keyframes"] % 10 == 0:
                    status["candidate_voxels"] = len(graph.additions())
                print(json.dumps(status), flush=True)
            await asyncio.sleep(0.35)
    print(graph.status(), "new surface voxels", graph.save(args.output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nodes", default="http://127.0.0.1:8189/nodes/")
    parser.add_argument("--seed", nargs=3, type=float)
    parser.add_argument("--seconds", type=float, default=60)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("Choose an unused output path")
    asyncio.run(collect(options))
