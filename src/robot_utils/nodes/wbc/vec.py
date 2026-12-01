"""Fast small-vector helpers for the WBC's control tick: ``cross`` and ``norm`` with numpy's results, but plain float
arithmetic for a single 3-vector, where numpy's general versions cost ~10x in call overhead (axis normalisation,
moveaxis). Rows (``(..., 3)``) fall back to numpy, whose overhead is then shared by the rows. Profiled 2026-12-01: on
the two-arm OpenArm the human-like terms' ``np.cross`` / ``np.linalg.norm`` calls were ~35% of a tick, and the tick
took ~9 ms of the Pi's 10 ms (a whole core)."""
from __future__ import annotations

import math

import numpy as np


def cross(a, b) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape == (3,) and b.shape == (3,):
        a0, a1, a2 = a.tolist()
        b0, b1, b2 = b.tolist()
        return np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))
    return np.cross(a, b)


def norm(v, axis=None, keepdims: bool = False):
    v = np.asarray(v, float)
    if v.ndim == 1 and axis in (None, -1, 0):
        n = math.sqrt(float(v @ v))
        return np.array([n]) if keepdims else n
    return np.linalg.norm(v, axis=axis, keepdims=keepdims)
