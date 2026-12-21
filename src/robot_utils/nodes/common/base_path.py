"""Bounded arc-length reference for a single pose goal. Pure math in the servo tick."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


class Curve(BaseModel):
    """A sampled spline in the estimator world frame. Samples have no stop semantics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    reset_id: float
    lease_id: int | None = None
    stream_t: float | None = Field(
        None, description="Receding horizon sample, robot monotonic seconds. Expires after 1.6 s."
    )
    previous_goal: int | None = Field(None, gt=0, description="Refresh only this active stream")

    xy: list[tuple[float, float]] = Field(min_length=1, max_length=512)

    def reference(self, start, goal, epoch, cap):
        if self.previous_goal is not None and self.stream_t is None:
            raise ValueError("refresh requires stream_t")
        if self.reset_id != epoch:
            raise ValueError("estimator reset since curve preview")
        if math.dist(start[:2], self.xy[0]) > 0.035 or math.dist(goal[:2], self.xy[-1]) > 0.001:
            raise ValueError("curve endpoints do not match current pose and goal")
        if len(self.xy) < 3:
            if len(self.xy) == 1 and self.stream_t is not None:
                return Reference(tuple(self.xy), (0.0,))
            raise ValueError("need three curve samples or a single streamed turn centre")
        lengths = [0.0]
        for a, b in zip(self.xy, self.xy[1:]):
            ds = math.dist(a, b)
            if not 1e-5 <= ds <= 0.04:
                raise ValueError("curve samples must be separated by 0.01 to 40 mm")
            lengths.append(lengths[-1] + ds)
        if lengths[-1] + math.dist(start[:2], self.xy[0]) > cap:
            raise ValueError("curve exceeds max_distance")
        return Reference(tuple(self.xy), tuple(lengths))


@dataclass(frozen=True)
class Reference:
    points: tuple
    lengths: tuple

    def at(self, s):
        if len(self.points) == 1:
            return self.points[0]
        i = min(len(self.points) - 2, max(0, bisect.bisect_right(self.lengths, s) - 1))
        f = (s - self.lengths[i]) / (self.lengths[i + 1] - self.lengths[i])
        (x, y), (u, v) = self.points[i : i + 2]
        return x + f * (u - x), y + f * (v - y)

    def follow(self, x, y, progress):
        if len(self.points) == 1:
            gap = math.dist((x, y), self.points[0])
            return 0.0, gap, self.points[0], gap
        # Project locally so a nearby, later branch cannot skip a bend.
        start = max(0, bisect.bisect_right(self.lengths, progress - 0.03) - 1)
        end = min(len(self.points) - 1, bisect.bisect_left(self.lengths, progress + 0.08))
        best, s = math.inf, progress
        for i in range(start, end):
            (u, v), (a, b) = self.points[i : i + 2]
            dx, dy = a - u, b - v
            t = min(1.0, max(0.0, ((x - u) * dx + (y - v) * dy) / (dx * dx + dy * dy)))
            gap = math.hypot(x - u - t * dx, y - v - t * dy)
            if gap < best:
                best = gap
                s = max(progress, self.lengths[i] + t * (self.lengths[i + 1] - self.lengths[i]))
        total = self.lengths[-1]
        target = self.at(min(total, s + 0.075))
        return s, best, target, max(total - s, math.dist((x, y), self.points[-1]))
