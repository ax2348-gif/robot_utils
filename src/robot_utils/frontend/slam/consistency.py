"""Short-baseline checks independent of the path preview and the persistent map."""

import numpy as np

from .registration import Search, localize, rel, scan


def floor_check(frame):
    # Fit a wide, near-horizontal patch. A small or edge-on patch is inconclusive.
    z = frame.z[::4, ::4]
    p = frame.camera.rays[::4, ::4] * z[..., None] + frame.camera.t
    xyz = p[(z > 0.3) & (p[..., 0] > 0.6) & (p[..., 0] < 2.7) & (abs(p[..., 2]) < 0.17)]
    n = len(xyz)
    for tol in (0.055, 0.028, 0.018, 0.018):
        if len(xyz) < max(220, n * 0.45) or np.linalg.eigvalsh(np.cov(xyz[:, :2].T))[0] < 0.015:
            return {"status": "unknown"}
        A = np.c_[xyz[:, :2], np.ones(len(xyz))]
        plane = np.linalg.lstsq(A, xyz[:, 2], rcond=None)[0]
        err = np.einsum("ij,j->i", A, plane) - xyz[:, 2]
        xyz = xyz[abs(err) < tol]
    if len(xyz) < max(220, n * 0.45):
        return {"status": "unknown"}
    tilt = float(np.degrees(np.arctan(np.linalg.norm(plane[:2]))))
    bias = float(np.median(xyz[:, 2]))
    return dict(
        status="mismatch" if tilt > 1.5 or abs(bias) > 0.035 else "consistent",
        tilt_deg=tilt,
        median_z_m=bias,
        inliers=len(xyz),
    )


def depth_scan(frame):
    return scan(frame.z[::4, ::4], (frame.camera.rays[::4, ::4].reshape(-1, 3), frame.camera.t))[0]


def compare(a, b, odom):
    # Search from zero motion. Neither the odometry delta nor the map seeds ICP.
    result = localize(Search(a), b, np.zeros(3), radius=0.65, arc=0.85)
    ok, peak, margin, support, _, _, *motion = result
    if not ok:
        return {"status": "inconclusive"}
    e = rel(odom, np.array(motion))
    gap = float(np.linalg.norm(e[:2]))
    yaw = float(abs(np.degrees(e[2])))
    travel = float(np.linalg.norm(odom[:2]))
    bad = gap > 0.045 + 0.035 * travel or yaw > 3.5
    return dict(
        status="mismatch" if bad else "consistent",
        distance_m=travel,
        delta_m=gap,
        delta_deg=yaw,
        inliers=float(support),
    )


class MotionCheck:
    """No feedback into the estimator. A severe discrepancy latches across observations."""

    def __init__(self):
        self.anchor = None
        self.last = {"status": "unverified"}
        self.failure = None

    def add(self, frame):
        if self.failure:
            return
        a = self.anchor
        if (
            a is None
            or a.epoch != frame.epoch
            or a.camera.cal != frame.camera.cal
            or frame.stamp - a.stamp > 12
            or frame.stamp < a.stamp
        ):
            self.anchor = frame
            self.last = {"status": "unverified"}
            return
        delta = rel(a.odom, frame.odom)
        length = np.linalg.norm(delta[:2])
        if length < 0.19 and abs(delta[2]) < 0.24:
            return
        self.anchor = frame
        if length > 0.52 or abs(delta[2]) > 0.73:
            self.last = {"status": "inconclusive"}
            return
        self.last = compare(depth_scan(a), depth_scan(frame), delta)
        if self.last["status"] == "mismatch":
            self.failure = "Depth motion disagrees with odometry. Check the mount and calibration before restarting the planner."
