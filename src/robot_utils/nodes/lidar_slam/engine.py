"""Keyframe GICP with a sparse pose graph. All poses map child into parent."""

import math

import gtsam as g
import numpy as np
import small_gicp as sg

from .inputs import planar
from .tilt import slip_risk, tilt_error


def warp(t, p):
    return np.einsum("ij,kj->ki", t[:3, :3], p) + t[:3, 3]


def delta(a, b):
    return np.linalg.inv(a) @ b


def angle(t):
    return math.acos(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1, 1))


def cloud(p):
    return sg.preprocess_points(np.ascontiguousarray(p, dtype=float), downsampling_resolution=0.05, num_threads=1)


def match(target, source, guess, radius=0.24):
    result = sg.align(
        target[0],
        source,
        target[1],
        init_T_target_source=guess,
        registration_type="GICP",
        num_threads=1,
        max_iterations=20,
        max_correspondence_distance=radius,
    )
    t = result.T_target_source
    d = delta(guess, t)
    ratio = result.num_inliers / len(source.points())
    if (
        not result.converged
        or ratio < 0.5
        or not np.isfinite(t).all()
        or np.linalg.norm(d[:3, 3]) > radius * 1.6
        or angle(d) > 0.22
        or abs(t[2, 3]) > 0.18
        or t[2, 2] < 0.99
    ):
        return None, ratio
    return t, ratio


def noise(rot, pos):
    return g.noiseModel.Diagonal.Sigmas(np.array([rot] * 3 + [pos] * 3))


# Pose3 tangent order is roll, pitch, yaw, x, y, z. Planar wheel/IMU
# odometry does not measure height or tilt. Variances add along the path.
def motion_variance(dt, travel, turn):
    xy = 0.001**2 * dt + 0.022**2 * travel + 0.006**2 * turn
    # Allow for the observed ~0.1 deg/s stationary heading drift.
    # This is an uncertainty allowance, not a calibrated bias correction.
    yaw = 0.002**2 * dt + 0.006**2 * travel + 0.008**2 * turn
    return np.array([0.03**2, 0.03**2, yaw, xy, xy, 0.08**2])


SCAN_SIGMA = np.array([0.008] * 3 + [0.018] * 3)


def track(previous, covariance, odom, variance, scan):
    """One-step fixed-lag graph. Marginalize the old pose after each solve."""
    factors = g.NonlinearFactorGraph()
    values = g.Values()
    values.insert(0, g.Pose3(previous))
    values.insert(1, g.Pose3(previous @ odom))
    factors.add(g.PriorFactorPose3(0, g.Pose3(previous), g.noiseModel.Gaussian.Covariance(covariance)))
    factors.add(g.BetweenFactorPose3(0, 1, g.Pose3(odom), g.noiseModel.Diagonal.Variances(variance)))
    robust = g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(2.5), noise(0.008, 0.018))
    factors.add(g.PriorFactorPose3(1, g.Pose3(scan), robust))
    result = g.LevenbergMarquardtOptimizer(factors, values).optimize()
    return result.atPose3(1).matrix(), g.Marginals(factors, result).marginalCovariance(1)


class Unlocalized(ValueError):
    """No unique match to reference geometry."""


class Mapper:
    def __init__(self, path=None, fixed=False, seed=None, auto=False):
        self.auto = auto
        self.confirmations = 0
        self.retry_at = -np.inf
        self.link_previous = False
        self.reason = ""
        self.descriptors = []
        self.fixed = fixed
        self.poses = []
        self.scans = []
        self.graph = g.ISAM2()
        self.target = None
        self.last_odom = None
        self.key_variance = np.zeros(6)
        self.key_elapsed = 0.0
        self.covariance = np.diag(SCAN_SIGMA**2)
        self.loops = 0
        self.last_loop = -10
        self.slip_until = -np.inf
        self.innovation_m = 0.0
        self.disagreement = 0
        self.check_slip = True
        self.direction = np.zeros(2)
        self.slip_risk = False
        self.tilt_error = None
        self.misses = 0
        self.pose = np.eye(4) if seed is None else seed
        self.seed = seed
        self.overlap = 0.0
        self.anchor = None
        if path:
            with np.load(path, allow_pickle=False) as f:
                if int(f["version"]) != 1:
                    raise ValueError("Unknown map format")
                self.scans = list(np.split(f["points"], f["ends"][:-1]))
                self.poses = list(f["poses"])
            if not self.poses or len(self.poses) != len(self.scans):
                raise ValueError("Malformed map")
            factors = g.NonlinearFactorGraph()
            values = g.Values()
            for i, t in enumerate(self.poses):
                values.insert(i, g.Pose3(t))
                factors.add(g.PriorFactorPose3(i, g.Pose3(t), noise(0.0001, 0.0001)))
            self.graph.update(factors, values)
        self.loaded = len(self.poses)

    def save(self, path):
        if self.fixed or len(self.scans) <= self.loaded:
            raise ValueError("No new map geometry")
        with path.open("xb") as f:
            np.savez(
                f, version=1, points=np.vstack(self.scans), ends=np.cumsum(list(map(len, self.scans))), poses=self.poses
            )

    def nearest(self, t, indices=None):
        ids = np.arange(len(self.poses)) if indices is None else np.asarray(indices, dtype=int)
        if not ids.size:
            return []
        poses = np.asarray(self.poses)[ids]
        trace = np.einsum("nij,ij->n", poses[:, :3, :3], t[:3, :3])
        distance = np.linalg.norm(poses[:, :3, 3] - t[:3, 3], axis=1)
        return ids[np.argsort(distance + 0.2 * np.arccos(np.clip((trace - 1) / 2, -1, 1)))].tolist()

    def submap(self, ids):
        return cloud(np.vstack([warp(self.poses[i], self.scans[i]) for i in ids]))

    def locate(self, source):
        # Recorded keyframes provide candidate headings. Verify geometrically.
        guesses = [self.seed] if self.seed is not None else self.poses
        if len(guesses) > 24:
            # Shortlist similar local range images before expensive GICP.
            def descriptor(points):
                x, y, z = points[:, :3].T
                bins = np.histogram2d(
                    np.arctan2(y, x),
                    np.hypot(x, y),
                    bins=(24, 24),
                    range=((-np.pi, np.pi), (0, 12)),
                    weights=(z > 0.15).astype(float),
                )[0]
                return np.sqrt(bins.ravel() / max(1, bins.sum()))

            query = descriptor(source.points())
            self.descriptors.extend(descriptor(p) for p in self.scans[len(self.descriptors) :])
            costs = np.linalg.norm(np.asarray(self.descriptors) - query, axis=1)
            guesses = [self.poses[i] for i in np.argsort(costs)[:24]]
        candidates = []
        for guess in guesses:
            ids = self.nearest(guess)[:3]
            target = self.submap(ids)
            t, _ = match(target, source, guess, 0.42)
            if t is None:
                continue
            t, score = match(target, source, t, 0.11)
            if t is None and self.seed is not None:
                # Refinement can report nonconvergence at an exact optimum.
                # Require the same tight registration directly from the supplied seed.
                t, score = match(target, source, guess, 0.11)
            if t is not None and score > 0.65:
                candidates.append((score, t))
        if not candidates:
            raise Unlocalized("No verified match. Supply a closer pose seed.")
        score, t = max(candidates, key=lambda v: v[0])
        for s, u in candidates:
            if s > score - 0.05 and (np.linalg.norm(u[:3, 3] - t[:3, 3]) > 0.45 or angle(delta(u, t)) > 0.25):
                raise Unlocalized("Ambiguous map match. Supply a pose seed.")
        self.overlap = score
        self.anchor = self.nearest(t)[0]
        return t

    def insert(self, s, source, t):
        i = len(self.poses)
        factors = g.NonlinearFactorGraph()
        values = g.Values()
        values.insert(i, g.Pose3(t))
        base = t.copy()

        if i:
            base = planar(*t[:2, 3], math.atan2(t[1, 0], t[0, 0]))
        prior = (
            g.noiseModel.Diagonal.Sigmas(np.array([0.012, 0.012, 1e4, 1e4, 1e4, 0.025])) if i else noise(0.0001, 0.0001)
        )
        factors.add(g.PriorFactorPose3(i, g.Pose3(base), prior))

        def edge(j, d, n):
            factors.add(g.BetweenFactorPose3(j, i, g.Pose3(d), n))

        if i:
            j = self.anchor if i == self.loaded or (self.auto and not self.link_previous) else i - 1
            edge(j, delta(self.poses[j], t), noise(0.008, 0.018))
            if i > self.loaded and (not self.auto or self.link_previous):
                key_noise = self.key_variance.copy()
                key_noise[2] += (0.002 * self.key_elapsed) ** 2
                edge(j, delta(self.key_odom, s.odom), g.noiseModel.Diagonal.Variances(key_noise))
        # Verify an independent, temporally separated submap.
        loop = False
        if i >= self.loaded + 4 and i - self.last_loop >= 4:
            old = self.nearest(t, range(max(self.loaded, i - 12)))
            if old and np.linalg.norm(self.poses[old[0]][:3, 3] - t[:3, 3]) < 1.1:
                target = self.submap(old[:4])
                u, _ = match(target, source, t, 0.38)
                if u is not None:
                    u, score = match(target, source, u, 0.12)
                    if u is not None and score > 0.7:
                        robust = g.noiseModel.Robust.Create(
                            g.noiseModel.mEstimator.Huber.Create(2.0), noise(0.006, 0.016)
                        )
                        edge(old[0], delta(self.poses[old[0]], u), robust)
                        self.loops += 1
                        self.last_loop = i
                        loop = True
        self.graph.update(factors, values)
        if loop:
            for _ in range(3):
                self.graph.update()
        estimate = self.graph.calculateEstimate()
        self.poses = [estimate.atPose3(k).matrix() for k in range(i + 1)]
        self.scans.append(source.points()[:, :3].astype("f4"))
        self.key_odom = s.odom
        self.key_variance = np.zeros(6)
        self.key_elapsed = 0.0
        if not self.auto:
            self.target = self.submap(range(max(self.loaded, i - 4), i + 1))
        return self.poses[-1]

    def search(self, s, reason):
        self.reason = reason
        self.last_odom = None
        self.key_variance = np.zeros(6)
        self.key_elapsed = 0.0
        self.covariance = np.diag(SCAN_SIGMA**2)
        self.target = None
        self.seed = None
        self.confirmations = 0
        self.link_previous = False
        self.retry_at = s.t + 1
        self.misses = 0
        self.overlap = 0
        return False

    def working(self, s, source, t):
        # Keep observing the reference in known places. Grow only after
        # consecutive matches and outside the existing view coverage.
        self.confirmations += 1
        if self.confirmations >= 3:
            self.reason = ""
        distance = np.linalg.norm(t[:3, 3] - self.center) if self.target is not None else np.inf
        if self.confirmations != 3 and distance < 0.18 and angle(delta(self.origin, t)) < 0.14:
            return
        ids = self.nearest(t)
        self.anchor = ids[0]
        novel = all(
            np.linalg.norm(t[:3, 3] - self.poses[i][:3, 3]) > 0.45 or angle(delta(self.poses[i], t)) > 0.55
            for i in ids[:10]
        )
        if novel and not self.slip_risk and self.confirmations >= 3 and self.overlap >= 0.65:
            t = self.insert(s, source, t)
            self.link_previous = True
            ids = self.nearest(t)
        else:
            self.link_previous = False
        self.target = self.submap(ids[:6])
        self.center = t[:3, 3]
        self.origin = t
        return t

    def step(self, s):
        # Office replay on this mast. Nominal roll includes the residual
        # mounting offset in the floor-aligned LiDAR frame.
        self.tilt_error = None if s.tilt_rad is None else tilt_error(s.tilt_rad)
        if s.tilt_rad is not None and slip_risk(s.tilt_rad):
            self.slip_until = s.t + 0.30
        self.slip_risk = s.t <= self.slip_until
        confirmed = False
        self.innovation_m = 0.0
        if self.auto and s.t < self.retry_at:
            return False
        if len(s.points) < 300:
            if self.auto:
                return self.search(s, "Insufficient returns")
            raise ValueError("Insufficient points")
        source = cloud(s.points)[0]
        if self.last_odom is None:
            try:
                t = self.locate(source) if self.loaded else self.pose
            except Unlocalized as exc:
                if self.auto:
                    return self.search(s, str(exc))
                raise
        else:
            guess = self.pose @ delta(self.last_odom, s.odom)
            t, self.overlap = match(self.target, source, guess)
            if t is not None:
                # The previous estimate and odometry already account for travel.
                # Limit sudden ICP corrections in repetitive or moving scenes.
                change = delta(guess, t)
                self.innovation_m = float(np.linalg.norm(change[:2, 3]))
                # Persistent innovation accumulates when a level chassis pushes
                # against an obstruction. Check with a tighter correspondence
                # radius, disjoint spatial sectors and an odom-free seed.
                strong = (
                    self.check_slip
                    and self.innovation_m > 0.019
                    and self.overlap >= 0.78
                    and abs(change[2, 3]) < 0.025
                    and angle(change) < 0.025
                )
                direction = change[:2, 3] / max(self.innovation_m, 1e-9)
                if direction @ self.direction < 0.8:
                    self.disagreement = 0
                self.direction = direction
                self.disagreement = self.disagreement + 1 if strong else 0
                if strong and (self.innovation_m > 0.045 or self.disagreement >= 3):
                    split = s.points[:, 1] > 0

                    def agrees(points):
                        if len(points) < 150:
                            return False
                        other, ratio = match(self.target, cloud(points)[0], self.pose, 0.13)
                        return (
                            other is not None
                            and ratio >= 0.68
                            and np.linalg.norm(other[:3, 3] - t[:3, 3]) < 0.016
                            and angle(delta(t, other)) < 0.01
                        )

                    if agrees(s.points[split]) and agrees(s.points[~split]):
                        confirmed = True
                        self.slip_until = s.t + 0.30
                        self.slip_risk = True
                if np.linalg.norm(change[:3, 3]) > 0.095 or angle(change) > 0.04:
                    t = None
            if t is None:
                self.disagreement = 0
                self.misses += 1
                self.confirmations = 0
                if self.misses >= 10:
                    if self.auto:
                        return self.search(s, "Tracking lost")
                    raise ValueError("Tracking lost. Restart from a pose seed.")
                return False
        self.raw_match = t
        if self.last_odom is not None:
            movement = delta(self.last_odom, s.odom)
            variance = motion_variance(s.t - self.last_t, np.linalg.norm(movement[:2, 3]), angle(movement))
            if self.slip_risk:
                # Extra displacement uncertainty, largest on translation.
                # Leave scan acceptance and the estimator itself unchanged.
                scale = min(0.2, s.t - self.last_t) / 0.05
                variance[3:5] += max(0.015**2 * scale, min(0.09, self.innovation_m) ** 2 if confirmed else 0)
                variance[2] += 0.002**2 * scale
            self.key_variance += variance
            self.key_elapsed += s.t - self.last_t
            fused, covariance = track(self.pose, self.covariance, movement, variance, t)
        else:
            fused, covariance = t, np.diag(SCAN_SIGMA**2)
        # Hand the sparse graph raw scan observations, never a posterior
        # that already contains the same wheel/IMU measurement.
        before = len(self.poses)
        self.misses = 0
        if self.auto:
            updated = self.working(s, source, t)
            if updated is not None:
                t = updated
        elif self.fixed:
            if (
                self.target is None
                or np.linalg.norm(t[:3, 3] - self.center) > 0.32
                or angle(delta(self.origin, t)) > 0.3
            ):
                self.target = self.submap(self.nearest(t)[:6])
                self.center = t[:3, 3]
                self.origin = t
        elif self.slip_risk and self.last_odom is not None:
            pass  # Keep tracking but avoid a tilted keyframe.
        elif (
            self.last_odom is None
            or np.linalg.norm(t[:3, 3] - self.poses[-1][:3, 3]) > 0.24
            or angle(delta(t, self.poses[-1])) > 0.16
        ):
            t = self.insert(s, source, t)
        if len(self.poses) == before:
            t = fused
            self.covariance = covariance
        else:
            # Re-anchor after graph insertion, including any loop correction.
            self.covariance = np.diag(SCAN_SIGMA**2)
        self.pose = t
        self.last_t = s.t
        self.last_odom = s.odom
        return True
