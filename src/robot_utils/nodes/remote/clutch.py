"""The remote's clutch (docs/remote_node.md "Clutch"): base commands from how the remote has turned since engagement.

The rule (the same as Quest teleop's): an engagement change without hand movement moves nothing. Engaging records the
remote's full orientation q0; while engaged the command comes only from the rotation since then, q q0^-1 (world
frame), so at the instant of engagement it is the identity and every command is exactly zero, for all three axes.
Disengaged there is no command at all (None), never a zero command standing in for one.

The rotation since engagement is split (swing-twist) into a twist about the world vertical (the yaw change) and a
swing about a horizontal axis (the tilt change). The swing is expressed in the heading frame at engagement: forward is
where the remote's FORWARD axis pointed (projected level) when the clutch engaged. Then:
    tilt forward (forward edge down) -> vx > 0;   tilt right (right side down) -> vy < 0 (vy: left positive);
    turn counter-clockwise (seen from above) -> wz > 0.
Each is shaped by a deadband and saturates at 1 (the command is unitless here: a share of the base's limits).

The tilt's frame follows the yaw mode (the drive's ``yaw_mode``):
- **rate** (``follow_yaw`` False): the heading frame at engagement. The remote's yaw is a rate command, not where the
  robot points, so forward stays the direction forward pointed when the clutch engaged.
- **angle** (``follow_yaw`` True): the heading frame turned by the yaw since engagement (d = twist * swing'). The
  robot's heading follows the remote's 1:1, so a tilt held while the remote turns keeps the same body-frame command
  (pitch then yaw, or yaw then pitch about the new left: the same forward).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

FORWARD = (0.0, 1.0, 0.0)          # the remote's forward axis in its body frame: +Y (M5Stack's diagram: the back edge)
TILT_DEADBAND = math.radians(4)
TILT_FULL = math.radians(25)
YAW_DEADBAND = math.radians(5)
YAW_FULL = math.radians(45)


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q)) or 1.0
    return tuple(v / n for v in q)


def rotate(q, v):
    """v rotated by q (body -> world for the remote's quaternion)."""
    return qmul(qmul(q, (0.0, v[0], v[1], v[2])), qconj(q))[1:]


def shape(x: float, dead: float, full: float) -> float:
    """0 inside the deadband, then linear to 1 at ``full``, saturating; the sign of x."""
    a = abs(x)
    if a <= dead:
        return 0.0
    return math.copysign(min(1.0, (a - dead) / (full - dead)), x)


def relative(q0, q, follow_yaw: bool = False) -> dict:
    """The rotation from q0 to q (world frame), as the yaw change about the vertical and the tilt change in q0's
    heading frame (``follow_yaw``: that frame turned by the yaw change): {yaw, tilt_fwd (forward edge down > 0),
    tilt_right (right side down > 0)} in rad."""
    q0, q = qnorm(q0), qnorm(q)
    d = qmul(q, qconj(q0))                                      # world-frame rotation since engagement
    if d[0] < 0:
        d = tuple(-v for v in d)                                # the short way round
    tw = math.hypot(d[0], d[3])
    twist = (d[0] / tw, 0.0, 0.0, d[3] / tw) if tw > 1e-9 else (1.0, 0.0, 0.0, 0.0)
    yaw = 2 * math.atan2(twist[3], twist[0])
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    s = qmul(d, qconj(twist))                                   # d = swing * twist: the swing's axis is horizontal
    sw = max(-1.0, min(1.0, s[0]))
    ang = 2 * math.acos(sw)
    sn = math.sqrt(max(0.0, 1 - sw * sw))
    rv = (0.0, 0.0, 0.0) if sn < 1e-9 else (s[1] / sn * ang, s[2] / sn * ang, s[3] / sn * ang)
    if follow_yaw:                                              # the swing in the turned frame: T^-1 S T
        rv = rotate(qconj(twist), rv)
    f = rotate(q0, FORWARD)                                     # forward at engagement, projected level
    h = math.atan2(f[1], f[0]) if math.hypot(f[0], f[1]) > 1e-6 else 0.0
    fwd, left = (math.cos(h), math.sin(h), 0.0), (-math.sin(h), math.cos(h), 0.0)
    about_fwd = rv[0] * fwd[0] + rv[1] * fwd[1]
    about_left = rv[0] * left[0] + rv[1] * left[1]
    # right-handed: +rotation about left tips the forward edge down; +rotation about forward tips the right side down
    return {"yaw": yaw, "tilt_fwd": about_left, "tilt_right": about_fwd}


@dataclass
class Clutch:
    q0: Optional[tuple] = None

    @property
    def engaged(self) -> bool:
        return self.q0 is not None

    def engage(self, q) -> None:
        self.q0 = qnorm(tuple(q))

    def release(self) -> None:
        self.q0 = None

    def command(self, q, follow_yaw: bool = False) -> Optional[dict]:
        """None while disengaged; else {vx, vy, wz} in [-1, 1] and the angles they came from (``follow_yaw``: the
        tilt in the heading frame turned by the yaw since engagement, for the yaw angle mode)."""
        if self.q0 is None:
            return None
        r = relative(self.q0, q, follow_yaw)
        return {"vx": shape(r["tilt_fwd"], TILT_DEADBAND, TILT_FULL),
                "vy": -shape(r["tilt_right"], TILT_DEADBAND, TILT_FULL),
                "wz": shape(r["yaw"], YAW_DEADBAND, YAW_FULL),
                "angles": {k: round(v, 4) for k, v in r.items()}}
