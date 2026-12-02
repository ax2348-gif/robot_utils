"""The stiction boost: per joint, a torque toward the command scaled by the tracking error, while the joint is not
moving fast, so a slowly moving command breaks the joint free instead of waiting for kp x error to beat static friction.

Joint space only, from the MIT loop's own quantities: the error ``e = q_cmd - q_mot`` (what the motor's kp acts on) and
the motor-side velocity ``qd``::

    tau_i = torque_i * sign(e_i) * clip((|e_i| - e_on_i) / (e_full_i - e_on_i), 0, 1) * (1 - s((v_i - v_still) / (v_off - v_still)))

``v`` the |qd| reading low-passed (first order, ``v_tau``), ``s`` the smoothstep. Linear in the error from ``e_on`` (one
encoder count: position quantization at rest cannot flip it) to full at ``e_full`` (about half the joint error allowed),
capped beyond. The velocity cut is generous and smooth: it only keeps the boost out of fast motion (lag error is not
stiction). ``torque`` stays below the joint's static friction (the OpenArm: 0.8 x Anvil's identified friction), so the
boost alone never drives a joint: it only adds to kp x error.

History (2026-12-02, the OpenArm on the soft profile, kp 40 / 18): without a boost the hand stalled ~6 mm short of fine
moves (friction / kp: J4 1.09 Nm / 40). The first boost (a smoothstep on 1-3 mrad, gated by the raw |qd| at
0.02-0.06 rad/s) fixed that but trembled: the robot's velocity readings are quantized (J1/J2 0.022 rad/s steps, a
half-step offset, never 0) with still-noise of 0.006-0.03 rad/s, so the gate flipped 10-23 times a second per joint.
In the dynamic sim with Anvil's friction and that sensing (quantized, one tick old): the same tracking (slow ramps
0.013-0.027 rad without -> 0.0055, J4-bound), 0 torque jumps a second instead of 22-29, a third of the ripple.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class Stiction:
    torque: np.ndarray            # Nm per joint: the boost at full strength (below the joint's static friction)
    e_on: np.ndarray              # rad per joint: |q_cmd - q_mot| where the boost starts (linear from here)
    e_full: np.ndarray            # rad per joint: where it is full (capped beyond)
    v_still: float = 0.15         # rad/s: the low-passed |qd| below this: full
    v_off: float = 0.4            # rad/s: above this: none
    v_tau: float = 0.05           # s: the |qd| low-pass
    enabled: bool = True
    _v: Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def from_config(cls, raw: Optional[dict], n: int) -> Optional["Stiction"]:
        """From a hardware file's ``stiction:`` block (None: no boost): ``torque`` (n Nm), ``e_on`` / ``e_full`` (rad:
        one number or n), ``v_still`` / ``v_off`` (rad/s), ``v_tau`` (s), ``enabled`` (default true)."""
        if not raw:
            return None

        def per_joint(key, default=None):
            v = raw.get(key, default)
            a = np.broadcast_to(np.asarray(v, float), (n,)).copy() if np.ndim(v) == 0 else np.asarray(v, float)
            if a.shape != (n,) or not np.all(np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"stiction {key}: {n} finite numbers >= 0, not {v!r}")
            return a

        s = cls(per_joint("torque"), per_joint("e_on", 0.0004), per_joint("e_full", 0.003),
                float(raw.get("v_still", 0.15)), float(raw.get("v_off", 0.4)), float(raw.get("v_tau", 0.05)),
                bool(raw.get("enabled", True)))
        if np.any(s.e_full <= s.e_on):
            raise ValueError(f"stiction: e_full must exceed e_on per joint ({s.e_on.tolist()} / {s.e_full.tolist()})")
        if not 0 <= s.v_still < s.v_off:
            raise ValueError(f"stiction: need 0 <= v_still < v_off ({s.v_still} / {s.v_off})")
        if s.v_tau < 0:
            raise ValueError(f"stiction: v_tau >= 0 ({s.v_tau})")
        return s

    def reset(self) -> None:
        """Forget the velocity low-pass (servoing stopped)."""
        self._v = None

    def __call__(self, q_cmd: np.ndarray, q_mot: np.ndarray, qd: np.ndarray, dt: float = 0.01) -> np.ndarray:
        if not self.enabled:
            return np.zeros_like(self.torque)
        e = np.asarray(q_cmd, float) - np.asarray(q_mot, float)
        av = np.abs(np.asarray(qd, float))
        av = np.where(np.isfinite(av), av, self.v_off)                  # an unknown velocity: no boost
        if self._v is None:
            self._v = av.copy()
        else:
            a = dt / (self.v_tau + dt) if self.v_tau > 0 else 1.0
            self._v = self._v + a * (av - self._v)
        mag = np.clip((np.abs(e) - self.e_on) / (self.e_full - self.e_on), 0.0, 1.0)
        wv = 1.0 - _smooth((self._v - self.v_still) / (self.v_off - self.v_still))
        out = self.torque * np.sign(e) * mag * wv
        return np.where(np.isfinite(out), out, 0.0)

    def public(self) -> dict:
        return {"enabled": self.enabled, "torque": self.torque.tolist(), "e_on": self.e_on.tolist(),
                "e_full": self.e_full.tolist(), "v_still": self.v_still, "v_off": self.v_off, "v_tau": self.v_tau}
