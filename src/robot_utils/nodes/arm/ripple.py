"""Angle-locked torque-ripple compensation: per joint, a feedforward torque that cancels a measured ripple locked to
the motor's rotor angle (e.g. the motor driver's 2x-electrical ripple), added to the MIT torque feedforward with
gravity and the stiction boost::

    tau_r_i = scale * amp_i * sin(2 pi q_mot_i / period_i + phase_i) * (1 - s((v_i - v_still) / (v_off - v_still)))

clipped to +-AMP_MAX. ``q_mot`` (the motor-side angle at the output: the ripple is locked to the rotor), ``v`` the |qd|
reading low-passed (``v_tau``), ``s`` the smoothstep: faded out at speed, where one tick of lag would turn it out of
phase and the arm's inertia averages the ripple anyway. Independent of the command, the error and the gains.

Sign: ``amp sin(...)`` is the torque the servo had to add to hold the joint (the step scans' holding torque, its
angle-periodic part), so the feedforward is + that.

Safety (the owner, 2026-12-07): no configuration can make it large. ``AMP_MAX`` (0.5 N m) is a constant here, not a
setting: an ``amp`` above it is refused when the file is loaded, ``scale`` is refused outside 0..1, and the sum is
clipped to +-AMP_MAX per joint every tick. Periods outside 1-200 mrad are refused.

History: the OpenArm's J1 / J2 (DM-J8009P-2EC, 21 pole pairs x 9:1) hold a 16.62 mrad (378 per output turn: 2x
electrical) ripple of 0.14-0.25 N m, phase locked across three step scans at different poses (+-7-13 deg); the
shoulder joints parked in its detents and moved between them in mm-scale steps (2026-12-07).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

AMP_MAX = 0.5          # N m: the hard cap of any joint's compensation (a constant: not a setting)
PERIOD_MIN, PERIOD_MAX = 0.001, 0.2   # rad at the output


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class Ripple:
    period: np.ndarray            # rad per joint (output side); unused where amp is 0
    amp: np.ndarray               # N m per joint (fitted, before scale); 0: none
    phase: np.ndarray             # rad per joint
    scale: float = 1.0            # 0..1: the share of the fit applied
    v_still: float = 0.15         # rad/s: the low-passed |qd| below this: full
    v_off: float = 0.4            # rad/s: above this: none
    v_tau: float = 0.05           # s: the |qd| low-pass
    enabled: bool = True
    _v: Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def from_config(cls, raw: Optional[dict], n: int) -> Optional["Ripple"]:
        """From a hardware file's ``ripple:`` block (None: none): ``joints: {jointK: {period, amp, phase}}`` (rad, N m,
        rad; joints left out get none), ``scale`` (0..1), ``v_still`` / ``v_off`` (rad/s), ``v_tau`` (s), ``enabled``."""
        if not raw:
            return None
        period, amp, phase = np.full(n, 0.0166), np.zeros(n), np.zeros(n)
        for name, t in (raw.get("joints") or {}).items():
            if not (isinstance(name, str) and name.startswith("joint") and name[5:].isdigit() and 1 <= int(name[5:]) <= n):
                raise ValueError(f"ripple: unknown joint {name!r} (joint1..joint{n})")
            i = int(name[5:]) - 1
            try:
                p, a, ph = float(t["period"]), float(t["amp"]), float(t.get("phase", 0.0))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"ripple {name}: period, amp (and phase) numbers ({e})") from None
            if not all(np.isfinite([p, a, ph])):
                raise ValueError(f"ripple {name}: finite numbers")
            if not PERIOD_MIN <= p <= PERIOD_MAX:
                raise ValueError(f"ripple {name}: period {p} outside {PERIOD_MIN}..{PERIOD_MAX} rad")
            if not 0.0 <= a <= AMP_MAX:
                raise ValueError(f"ripple {name}: amp {a} N m outside 0..{AMP_MAX} (AMP_MAX, a hard cap)")
            period[i], amp[i], phase[i] = p, a, ph
        s = cls(period, amp, phase, float(raw.get("scale", 1.0)), float(raw.get("v_still", 0.15)),
                float(raw.get("v_off", 0.4)), float(raw.get("v_tau", 0.05)), bool(raw.get("enabled", True)))
        if not (np.isfinite(s.scale) and 0.0 <= s.scale <= 1.0):
            raise ValueError(f"ripple: scale {s.scale} outside 0..1")
        if not 0 <= s.v_still < s.v_off:
            raise ValueError(f"ripple: need 0 <= v_still < v_off ({s.v_still} / {s.v_off})")
        if not (np.isfinite(s.v_tau) and s.v_tau >= 0):
            raise ValueError(f"ripple: v_tau >= 0 ({s.v_tau})")
        return s

    def reset(self) -> None:
        """Forget the velocity low-pass (servoing stopped)."""
        self._v = None

    def __call__(self, q_mot: np.ndarray, qd: np.ndarray, dt: float = 0.01) -> np.ndarray:
        if not self.enabled or self.scale == 0.0:
            return np.zeros_like(self.amp)
        av = np.abs(np.asarray(qd, float))
        av = np.where(np.isfinite(av), av, self.v_off)                  # an unknown velocity: none
        if self._v is None:
            self._v = av.copy()
        else:
            a = dt / (self.v_tau + dt) if self.v_tau > 0 else 1.0
            self._v = self._v + a * (av - self._v)
        wv = 1.0 - _smooth((self._v - self.v_still) / (self.v_off - self.v_still))
        q = np.asarray(q_mot, float)
        out = self.scale * self.amp * np.sin(2 * np.pi * q / self.period + self.phase) * wv
        out = np.where(np.isfinite(out), out, 0.0)
        return np.clip(out, -AMP_MAX, AMP_MAX)

    def public(self) -> dict:
        return {"enabled": self.enabled, "scale": self.scale, "period": self.period.tolist(), "amp": self.amp.tolist(),
                "phase": self.phase.tolist(), "v_still": self.v_still, "v_off": self.v_off, "v_tau": self.v_tau,
                "amp_max": AMP_MAX}
