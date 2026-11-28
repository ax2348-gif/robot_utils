"""The operator's wrist point: where the teleop's clutch mapping reads each controller. Pure (numpy only).

The headset sends each controller's OpenXR **grip** pose (quest_env native/telemetry.cpp, ``.../input/grip/pose``):
its origin sits inside the fist, several cm from the anatomical wrist. Mapped as is, a pure rotation of the
operator's wrist also translates the robot's TCP (the robot turns its hand about a point offset from its wrist).
The teleop reads instead the **wrist point**, a fixed offset ``r`` (metres) in the grip frame, per physical hand:

    p_wrist = p_grip + R_grip @ r_hand        (LOCAL; the orientation stays R_grip)

so a rotation of the grip about the wrist point is a pure rotation of the target about the TCP (body_frozen.py,
"The wrist point"). ``r = 0`` is the grip origin (the behaviour before 2026-11-28).

**The default** (``DEFAULT``), from Meta body tracking recorded in the sim (``body.py``: joints
``left_hand_wrist`` / ``right_hand_wrist``, both they and the controller tracked), ``r = R_grip^T (p_wrist -
p_grip)``, medians per session:

    20261126-004212   left (-47, 48, 26) mm   right (47, 48, 26) mm
    20261126-025455   left (-41, 37, 16) mm   right (38, 43, 15) mm

Within a session the spread was 1-2 mm (the runtime's rigid hand model on the controller, not a live
measurement), between the two sessions ~15 mm. The default is their mean, mirrored in x between the hands (x right,
y up, z back in the grip frame): left (-0.043, 0.044, 0.021), right (+0.043, 0.044, 0.021). (12 of the 14 recorded
sessions never had the wrist joint tracked.)

**Calibration** (``solve_body``, ``solve_pivot``; samples from headset frames: ``sample``) gives an operator's own
offset; the node keeps named profiles (src/robot_utils/nodes/quest_teleop/operators.py) and applies the selected
one at each teleop Start.

- **Body tracking** (``solve_body``): the median of ``R_grip^T (p_wrist - p_grip)`` over the frames where the
  controller and that hand's wrist joint are both tracked. Refused with fewer than ``BODY_MIN_FRAMES`` such frames
  (the joint is usually inferred, not tracked, with controllers in hand) or a spread (the norm of the per-axis
  median absolute deviations) above ``BODY_MAX_SPREAD``.
- **Pivot** (``solve_pivot``): the operator keeps the forearm still and turns the wrist (pitch, yaw, roll) for ~10 s.
  The wrist is the point fixed in the grip frame (``r``) and in LOCAL (``c``): per frame ``p_i + R_i r = c``, i.e.
  ``[R_i, -I] [r; c] = -p_i``, stacked and solved by least squares. Reported: the residual RMS (of ``|p_i + R_i r -
  c|``) and the rotation spread (the standard deviations of the frames' rotation vectors about their mean rotation,
  along their principal axes, largest first). Refused with fewer than ``PIVOT_MIN_FRAMES``, a second spread below
  ``PIVOT_MIN_SPREAD`` (rotations about one axis only leave ``r`` along that axis unobservable), a residual RMS above
  ``PIVOT_MAX_RESIDUAL`` (the forearm moved), or ``|r|`` above ``MAX_NORM``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from . import body as B
from . import frames as F

HANDS = ("left", "right")
# the mean of two sessions' body-tracking medians, mirrored in x (the module docstring)
DEFAULT = {"left": (-0.043, 0.044, 0.021), "right": (0.043, 0.044, 0.021)}
NONE = {"left": (0.0, 0.0, 0.0), "right": (0.0, 0.0, 0.0)}
MAX_NORM = 0.15               # m: a wrist farther than this from the grip origin is not a wrist

BODY_MIN_FRAMES = 30          # frames with the controller and the wrist joint both tracked
BODY_MAX_SPREAD = 0.010       # m: the norm of the per-axis median absolute deviations
PIVOT_MIN_FRAMES = 100        # ~1.4 s at 72 Hz (ask for ~10 s)
PIVOT_MIN_SPREAD = 0.20       # rad (11 deg): the second principal standard deviation of the rotations
PIVOT_MAX_RESIDUAL = 0.015    # m: the RMS of |p_i + R_i r - c|


class CalibError(ValueError):
    """A calibration refused (too few frames, too little rotation, too large a residual ...): the message says why."""


def offset_vector(v) -> np.ndarray:
    """A validated offset: 3 finite numbers, norm at most ``MAX_NORM``; ValueError otherwise."""
    try:
        a = np.asarray(v, float).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(f"an offset is 3 numbers (metres), not {v!r}") from None
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"an offset is 3 finite numbers (metres), not {v!r}")
    if float(np.linalg.norm(a)) > MAX_NORM:
        raise ValueError(f"offset {[round(float(x), 4) for x in a]} is {np.linalg.norm(a):.3f} m from the grip "
                         f"origin (at most {MAX_NORM} m)")
    return a


def offsets(d) -> dict:
    """``{left: array(3), right: array(3)}`` from a mapping with both hands, validated (``offset_vector``)."""
    if not isinstance(d, dict):
        raise ValueError("offsets are {left: [x, y, z], right: [x, y, z]}")
    missing = [h for h in HANDS if h not in d]
    if missing:
        raise ValueError(f"no offset for the {' and '.join(missing)} hand")
    out = {}
    for h in HANDS:
        try:
            out[h] = offset_vector(d[h])
        except ValueError as e:
            raise ValueError(f"{h}: {e}") from None
    return out


def wrist_pose(pose, r):
    """The wrist point's pose from a grip pose ``(p, R)`` (LOCAL) and the hand's offset ``r`` (grip frame): ``(p + R
    r, R)``; ``r`` None: the pose unchanged."""
    if pose is None or r is None:
        return pose
    p, rot = pose
    return np.asarray(p, float) + rot @ np.asarray(r, float), rot


# -- calibration samples --------------------------------------------------------------------------------------


@dataclass
class Sample:
    """One frame's controller (grip pose, LOCAL) and, when tracked, the body's wrist joint position (LOCAL)."""
    p: np.ndarray
    r: np.ndarray
    wrist: Optional[np.ndarray] = None
    t: float = 0.0


def _tracked(h: dict) -> bool:
    """The controller is active and (when the frame says) its position and orientation are tracked."""
    if not h.get("active"):
        return False
    return all(h.get(k, True) is not False for k in ("position_tracked", "orientation_tracked"))


def sample(frame: dict, hand: str, body=None, t: Optional[float] = None) -> Optional[Sample]:
    """The calibration sample of one hand from a headset frame, or None when its controller is not tracked.
    ``body``: the frame's parsed body block (parsed here when None; a malformed block counts as none)."""
    h = (frame.get("hands") or {}).get(hand) or {}
    if not isinstance(h, dict) or not _tracked(h):
        return None
    pose = F.pose_from_matrix16(h.get("pose"))
    if pose is None:
        return None
    if body is None:
        try:
            body = B.parse_body(frame)
        except B.BodyError:
            body = None
    wrist = None
    if body is not None and body.available and body.active:
        j = body.joint(f"{hand}_hand_wrist")
        if j is not None and (j[2] & B.TRACKED) == B.TRACKED and np.all(np.isfinite(j[0])):
            wrist = np.asarray(j[0], float).copy()
    if t is None:
        ns = frame.get("sample_time_ns")
        t = ns * 1e-9 if isinstance(ns, int) else 0.0
    return Sample(pose[0], pose[1], wrist, float(t))


# -- the solvers ---------------------------------------------------------------------------------------------


def _mm(v) -> list:
    return [round(float(x) * 1e3, 1) for x in v]


def solve_body(samples: Sequence[Sample], min_frames: int = BODY_MIN_FRAMES, max_spread: float = BODY_MAX_SPREAD) -> dict:
    """The body tracker's wrist in the grip frame: the median over the samples that have the wrist joint (module
    docstring). ``{"r", "n", "spread_m", "mad_mm", "method"}``; CalibError when refused."""
    rs = np.array([s.r.T @ (s.wrist - s.p) for s in samples if s.wrist is not None]).reshape(-1, 3)
    n = len(rs)
    if n < min_frames:
        raise CalibError(f"body: {n} frames with the controller and the wrist joint both tracked, need {min_frames} "
                         f"(of {len(samples)} with the controller; with controllers in hand the runtime usually "
                         f"infers the wrist, never marks it tracked: use the pivot method)")
    r = np.median(rs, axis=0)
    mad = np.median(np.abs(rs - r), axis=0)
    spread = float(np.linalg.norm(mad))
    if spread > max_spread:
        raise CalibError(f"body: the wrist joint wandered in the grip frame (spread {spread * 1e3:.1f} mm, at most "
                         f"{max_spread * 1e3:.0f} mm): a window where the controller stayed in hand (offline: --t0 / "
                         f"--t1)")
    try:
        offset_vector(r)
    except ValueError as e:
        raise CalibError(f"body: {e}") from None
    return {"method": "body", "r": [float(x) for x in r], "n": n, "frames": len(samples),
            "spread_m": round(spread, 5), "mad_mm": _mm(mad)}


def rotation_spread(rots: Sequence[np.ndarray]) -> np.ndarray:
    """The standard deviations (rad) of the rotations' rotation vectors about their mean rotation, along their
    principal axes, largest first (3 numbers)."""
    rots = [np.asarray(r, float) for r in rots]
    m = F.orthonormalize(np.mean(rots, axis=0))
    v = np.array([_rotvec(m.T @ r) for r in rots])
    v = v - v.mean(axis=0)
    ev = np.linalg.eigvalsh(v.T @ v / max(1, len(v)))
    return np.sqrt(np.clip(ev[::-1], 0.0, None))


def _rotvec(r) -> np.ndarray:
    a = F.rotation_angle(r)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if a < 1e-9:
        return 0.5 * w
    s = math.sin(a)
    if abs(s) < 1e-6:                     # ~180 deg about the mean: not a wrist's range; the axis is ambiguous
        return np.zeros(3)
    return w * (a / (2.0 * s))


def solve_pivot(samples: Sequence[Sample], min_frames: int = PIVOT_MIN_FRAMES, min_spread: float = PIVOT_MIN_SPREAD,
                max_residual: float = PIVOT_MAX_RESIDUAL) -> dict:
    """The point fixed in the grip frame and in LOCAL while the forearm stays still (module docstring).
    ``{"r", "c", "n", "residual_rms_m", "residual_max_m", "spread_rad", "method"}``; CalibError when refused."""
    n = len(samples)
    if n < min_frames:
        raise CalibError(f"pivot: {n} frames with the controller tracked, need {min_frames} (turn the wrist for ~10 s)")
    rots = [s.r for s in samples]
    spread = rotation_spread(rots)
    if spread[1] < min_spread:
        raise CalibError(f"pivot: the wrist turned too little (rotation spread {math.degrees(spread[0]):.0f} deg, "
                         f"{math.degrees(spread[1]):.0f} deg, {math.degrees(spread[2]):.0f} deg; the second must be at "
                         f"least {math.degrees(min_spread):.0f} deg): turn it about at least two axes (pitch, yaw, "
                         f"roll), the forearm still")
    a = np.zeros((3 * n, 6))
    b = np.zeros(3 * n)
    for i, s in enumerate(samples):
        a[3 * i:3 * i + 3, :3] = s.r
        a[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -np.asarray(s.p, float)
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    r, c = x[:3], x[3:]
    e = np.array([s.p + s.r @ r - c for s in samples])
    d = np.linalg.norm(e, axis=1)
    rms = float(math.sqrt(np.mean(d * d)))
    out = {"method": "pivot", "r": [float(v) for v in r], "c": [float(v) for v in c], "n": n,
           "residual_rms_m": round(rms, 5), "residual_max_m": round(float(d.max()), 5),
           "spread_rad": [round(float(v), 4) for v in spread]}
    if rms > max_residual:
        raise CalibError(f"pivot: residual {rms * 1e3:.1f} mm RMS (at most {max_residual * 1e3:.0f} mm): keep the "
                         f"forearm still and turn only the wrist")
    try:
        offset_vector(r)
    except ValueError as e:
        raise CalibError(f"pivot: {e}") from None
    return out


SOLVERS = {"body": solve_body, "pivot": solve_pivot}


def solve(method: str, samples: Sequence[Sample]) -> dict:
    if method not in SOLVERS:
        raise ValueError(f"method must be one of {', '.join(SOLVERS)}, not {method!r}")
    return SOLVERS[method](samples)
