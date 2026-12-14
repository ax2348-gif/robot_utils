"""Metric spline sampling and a provisional dead-reckoning error budget."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline


def arc(path):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


@dataclass(frozen=True)
class Noise:
    # Illustrative standard deviations. Fit these against independently registered traversals.
    start_m: float = 0.015
    tracking_m: float = 0.012
    slip_m_per_sqrt_m: float = 0.014
    scale_fraction: float = 0.01
    yaw_rad: float = 0.012
    yaw_rad_per_sqrt_m: float = 0.01
    yaw_rad_per_sqrt_rad: float = 0.012
    multiplier: float = 2.0

    def spread(self, distance, turn=0.0):
        # Isotropic planning proxy. Integrating yaw random walk along the path gives s³/3.
        # Charge all turn-induced heading uncertainty up front even for synchronized motion.
        s = distance
        yaw_var = self.yaw_rad**2 + abs(turn) * self.yaw_rad_per_sqrt_rad**2
        variance = (
            self.start_m**2
            + self.tracking_m**2
            + self.slip_m_per_sqrt_m**2 * s
            + (self.scale_fraction * s) ** 2
            + yaw_var * s**2
            + self.yaw_rad_per_sqrt_m**2 * s**3 / 3
        )
        return self.multiplier * variance**0.5


NOISE = Noise()


def spline(knots, shoulder):
    """Clamped C2 cubic. Interior controls shape bends without prescribing stops."""
    xy = np.asarray(knots)
    controls = [xy[0]]
    for a, b in zip(xy, xy[1:]):
        controls.extend([a + shoulder * (b - a), b - shoulder * (b - a)])
    controls.append(xy[-1])
    t = np.r_[np.zeros(3), np.linspace(0.0, 1.0, len(controls) - 2), np.ones(3)]
    curve = BSpline(t, controls, 3)
    u = np.linspace(0.0, 1.0, max(2049, 64 * len(controls)))
    d = arc(curve(u))
    return curve(np.interp(np.linspace(0.0, d[-1], int(np.ceil(d[-1] / 0.02)) + 1), d, u))
