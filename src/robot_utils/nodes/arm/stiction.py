"""The stiction boost: per joint, a torque toward the command while the joint is (nearly) still and its error is
significant, so a slowly moving command breaks the joint free instead of waiting for kp x error to beat static friction.

Joint space only, from the MIT loop's own quantities: the error ``q_cmd - q_mot`` (what the motor's kp acts on) and the
motor-side velocity ``qd``::

    tau_i = torque_i * sign(e_i) * s((|e_i| - e_on_i) / (e_full_i - e_on_i)) * (1 - s((|qd_i| - v_still) / (v_off - v_still)))

with ``s`` the smoothstep on [0, 1]. Below ``e_on`` nothing (no sign flipping around zero error, so nothing to chatter
about at rest); full from ``e_full``; gone once the joint moves faster than ``v_off`` (it is moving: kinetic friction
and kp take over), full below ``v_still``. ``torque`` stays below the joint's static friction (the OpenArm: 0.8 x
Anvil's identified friction), so the boost alone never drives a joint: it only adds to kp x error.

Why (2026-12-02, the OpenArm on the soft profile, kp 40 / 18): the hand followed slow fine moves only after
0.010-0.022 rad of joint error had built up (friction / kp: J4 1.09 Nm / 40); the hand stalled ~6 mm short. In the
dynamic sim with Anvil's friction, slow moves (1-3 mm/s at the hand) left 3-6 mm without the boost, ~1 mm with it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class Stiction:
    torque: np.ndarray            # Nm per joint: the boost at full strength (below the joint's static friction)
    e_on: np.ndarray              # rad per joint: |q_cmd - q_mot| where the boost starts
    e_full: np.ndarray            # rad per joint: where it is full
    v_still: float = 0.02         # rad/s: |qd| below this: full
    v_off: float = 0.06           # rad/s: above this: none
    enabled: bool = True

    @classmethod
    def from_config(cls, raw: Optional[dict], n: int) -> Optional["Stiction"]:
        """From a hardware file's ``stiction:`` block (None: no boost): ``torque`` (n Nm), ``e_on`` / ``e_full`` (rad:
        one number or n), ``v_still`` / ``v_off`` (rad/s), ``enabled`` (default true)."""
        if not raw:
            return None

        def per_joint(key, default=None):
            v = raw.get(key, default)
            a = np.broadcast_to(np.asarray(v, float), (n,)).copy() if np.ndim(v) == 0 else np.asarray(v, float)
            if a.shape != (n,) or not np.all(np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"stiction {key}: {n} finite numbers >= 0, not {v!r}")
            return a

        s = cls(per_joint("torque"), per_joint("e_on", 0.001), per_joint("e_full", 0.003),
                float(raw.get("v_still", 0.02)), float(raw.get("v_off", 0.06)), bool(raw.get("enabled", True)))
        if np.any(s.e_full <= s.e_on):
            raise ValueError(f"stiction: e_full must exceed e_on per joint ({s.e_on.tolist()} / {s.e_full.tolist()})")
        if not 0 <= s.v_still < s.v_off:
            raise ValueError(f"stiction: need 0 <= v_still < v_off ({s.v_still} / {s.v_off})")
        return s

    def __call__(self, q_cmd: np.ndarray, q_mot: np.ndarray, qd: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.zeros_like(self.torque)
        e = np.asarray(q_cmd, float) - np.asarray(q_mot, float)
        v = np.abs(np.asarray(qd, float))
        we = _smooth((np.abs(e) - self.e_on) / (self.e_full - self.e_on))
        wv = 1.0 - _smooth((v - self.v_still) / (self.v_off - self.v_still))
        out = self.torque * np.sign(e) * we * wv
        return np.where(np.isfinite(out), out, 0.0)

    def public(self) -> dict:
        return {"enabled": self.enabled, "torque": self.torque.tolist(), "e_on": self.e_on.tolist(),
                "e_full": self.e_full.tolist(), "v_still": self.v_still, "v_off": self.v_off}
