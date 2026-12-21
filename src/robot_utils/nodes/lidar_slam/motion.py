"""Short display-only continuation of a solved pose using the estimator clock."""

import math
import threading
import time
from collections import deque

import numpy as np

from .inputs import planar


class Motion:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = deque(maxlen=128)
        self.offset = None
        self.epoch = None

    def sync(self, offset):
        with self.lock:
            self.offset = offset

    def update(self, rows):
        with self.lock:
            for t, x, y, yaw, epoch, healthy, *velocity in rows:
                if not healthy or not all(map(math.isfinite, (t, x, y, yaw))):
                    self.rows.clear()
                    continue
                if self.epoch != epoch or self.rows and not 0 < t - self.rows[-1][0] <= 0.045:
                    self.rows.clear()
                self.epoch = epoch
                self.rows.append((t, x, y, yaw))
                self.velocity = velocity if len(velocity) == 3 and all(map(math.isfinite, velocity)) else None

    def project(self, status, now=None):
        if status.get("session") != "live" or status.get("state") != "running" or not status.get("localized"):
            return None
        with self.lock:
            rows = list(self.rows)
            offset = self.offset
            epoch = self.epoch
            velocity = self.velocity if rows else None
        if offset is None or epoch != status.get("epoch") or not rows:
            return None
        now = (time.monotonic() if now is None else now) + offset
        start = status["t"]
        end = rows[-1][0]
        if not (-0.02 <= now - end <= 0.15 and rows[0][0] <= start < end and now - start <= 0.5):
            return None
        transform = np.asarray(status["map_from_odom"])
        path = [[start, *np.asarray(status["pose"])[:3, 3].tolist()]]
        for t, x, y, yaw in rows:
            if t <= start:
                continue
            live = transform @ planar(x, y, yaw)
            path.append([t, *live[:3, 3].tolist()])
        dt = min(0.08, max(0.0, now - end)) if velocity else 0.0
        predicted = advance(live, velocity, dt) if velocity else live
        return dict(
            predicted_pose=predicted.tolist(),
            predicted_t=end + dt,
            velocity=velocity,
            t=end,
            pose=live.tolist(),
            path=path,
            lead_ms=round((end - start) * 1000, 1),
            age_ms=round((now - end) * 1000, 1),
            solved_age_ms=round((now - start) * 1000, 1),
        )


def advance(pose, velocity, dt):
    # Integrate constant body-frame twist for a short transport delay.
    vx, vy, omega = velocity
    half = 0.5 * omega * dt
    length = dt * math.sin(half) / half if abs(half) > 1e-8 else dt
    c, s = math.cos(half), math.sin(half)
    return pose @ planar(length * (c * vx - s * vy), length * (s * vx + c * vy), 2 * half)
