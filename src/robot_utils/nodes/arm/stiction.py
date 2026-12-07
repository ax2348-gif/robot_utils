"""The stiction boost: per joint, a torque toward the command scaled by the tracking error, while the joint is not
moving fast, so a slowly moving command breaks the joint free instead of waiting for kp x error to beat static friction.

Joint space only, from the MIT loop's own quantities: the error ``e = q_cmd - q_mot`` (what the motor's kp acts on) and
the motor-side velocity ``qd``::

    tau_i = torque_i * sign(e_i) * clip((|e_i| - e_on_i) / (e_full_i - e_on_i), 0, 1) * (1 - s((v_i - v_still) / (v_off - v_still)))

``v`` the |qd| reading low-passed (first order, ``v_tau``), ``s`` the smoothstep. Optional integral term (``i_max``,
2026-12-05 prototype): ``_integral``, added to the boost. Linear in the error from ``e_on`` (one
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


I_HARD_MAX = 1.5      # N m: the integral term's hard ceiling per joint (a constant: not a setting)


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
    i_max: Optional[np.ndarray] = None   # Nm per joint: the integral term's bound (None: no integral term)
    i_time: float = 0.2                  # s: from 0 to i_max at full rate
    i_shrink: bool = True                # each tick I *= min(1, |e_t| / |e_t-1|): no windup at zero error
    e_tau: float = 0.0                   # s: the boost and the integral read the error through this low-pass (0: raw)
    i_floor: Optional[np.ndarray] = None # Nm per joint: the shrink and the velocity fade stop at this magnitude (the
                                         # joint's moving friction): the integral rests there, in its own direction
    _v: Optional[np.ndarray] = field(default=None, repr=False)
    _ef: Optional[np.ndarray] = field(default=None, repr=False)
    _i: Optional[np.ndarray] = field(default=None, repr=False)
    _e_prev: Optional[np.ndarray] = field(default=None, repr=False)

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
                bool(raw.get("enabled", True)),
                None if raw.get("i_max") is None else per_joint("i_max"), float(raw.get("i_time", 0.2)),
                bool(raw.get("i_shrink", True)), float(raw.get("e_tau", 0.0)),
                None if raw.get("i_floor") is None else per_joint("i_floor"))
        if s.i_max is not None:
            # caps (the owner, 2026-12-07): the integral's bound below the joint's static friction (the boost's cap,
            # ~0.95 x it) and a constant hard ceiling; the floor within the bound
            if np.any(s.i_max > np.minimum(s.torque, I_HARD_MAX) + 1e-12):
                raise ValueError(f"stiction: i_max {s.i_max.tolist()} above the boost's cap (torque, below the static "
                                 f"friction) or I_HARD_MAX {I_HARD_MAX} N m")
            if s.i_floor is not None and np.any(s.i_floor > s.i_max + 1e-12):
                raise ValueError(f"stiction: i_floor {s.i_floor.tolist()} above i_max {s.i_max.tolist()}")
        elif s.i_floor is not None:
            raise ValueError("stiction: i_floor needs i_max (the integral term)")
        if not (np.isfinite(s.e_tau) and s.e_tau >= 0):
            raise ValueError(f"stiction: e_tau >= 0 ({s.e_tau})")
        if not (np.isfinite(s.i_time) and s.i_time > 0):
            raise ValueError(f"stiction: i_time > 0 ({s.i_time})")
        if np.any(s.e_full <= s.e_on):
            raise ValueError(f"stiction: e_full must exceed e_on per joint ({s.e_on.tolist()} / {s.e_full.tolist()})")
        if not 0 <= s.v_still < s.v_off:
            raise ValueError(f"stiction: need 0 <= v_still < v_off ({s.v_still} / {s.v_off})")
        if s.v_tau < 0:
            raise ValueError(f"stiction: v_tau >= 0 ({s.v_tau})")
        return s

    def reset(self) -> None:
        """Forget the velocity low-pass and the integral term (servoing stopped)."""
        self._v = None
        self._i = None
        self._e_prev = None
        self._ef = None

    def __call__(self, q_cmd: np.ndarray, q_mot: np.ndarray, qd: np.ndarray, dt: float = 0.01) -> np.ndarray:
        if not self.enabled:
            return np.zeros_like(self.torque)
        e = np.asarray(q_cmd, float) - np.asarray(q_mot, float)
        if self.e_tau > 0:
            # the error low-passed (first order, e_tau): a still joint's error flickers by one encoder count tens of
            # times a second, and the boost's ramp (full within ~1 mm at the fingertips) made each flicker a torque
            # step (2026-12-07: up to 0.28 Nm on J4, in the motor's own torque); the MIT loop's kp still sees it raw
            ef = np.where(np.isfinite(e), e, 0.0)
            a_e = dt / (self.e_tau + dt)
            self._ef = ef.copy() if self._ef is None else self._ef + a_e * (ef - self._ef)
            e = np.where(np.isfinite(e), self._ef, e)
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
        if self.i_max is not None:
            out = out + self._integral(e, wv, dt)
        return np.where(np.isfinite(out), out, 0.0)

    def _integral(self, e: np.ndarray, wv: np.ndarray, dt: float) -> np.ndarray:
        """The integral term: toward the command at i_max / i_time once |e| exceeds 2 e_on (linear from e_on, none
        inside one encoder count: quantization cannot feed it), only while the joint is still (the boost's velocity
        fade: motion lag never winds it up); bounded to +-i_max in either direction (it may also adjust down).

        Per tick, in order: (1) ``i_shrink``: its magnitude above ``i_floor`` scaled by |e| / e_ref when the error has
        fallen at least 2 e_on (two encoder counts) below its reference, or to zero counts; e_ref follows the error up and
        resets after a shrink, so a one-count flicker of a still joint's error does nothing (2026-12-05: the plain
        |e_t| / |e_t-1| cut it by a third or more 2-9 times a second at rest); (2) its magnitude above the floor scaled by
        the velocity fade, so the part beyond the moving friction drops as soon as the joint starts to slip (the release
        of static friction overshot); (3) integrated. (1) and (2) only ever shrink the magnitude, toward the floor and
        never through zero: the sign is never changed by them; only (3), the error staying beyond the deadband the other
        way, carries it through zero (a reversal, continuous). With a floor (the joint's moving friction; 2026-12-07)
        the integral rests at +-floor in the direction it last pushed: a slow steady slide keeps the push that the
        moving friction needs (without it the joints stalled and slipped through a steady 11 mrad/s sweep, the push
        while slipping falling below the moving friction), and the next move that way starts at once. Floor 0: it
        drains to 0 as before."""
        e = np.where(np.isfinite(e), e, 0.0)
        ae = np.abs(e)
        if self._i is None:
            self._i, self._e_prev = np.zeros_like(e), ae.copy()
        floor = self.i_floor if self.i_floor is not None else 0.0
        sgn = np.sign(self._i)

        def shrink_above_floor(k):                   # |I| -> min(|I|, floor) + (|I| - floor)+ x k; the sign kept
            mag = np.abs(self._i)
            return sgn * (np.minimum(mag, floor) + np.maximum(mag - floor, 0.0) * k)
        if self.i_shrink:
            drop = (self._e_prev - ae >= 2 * self.e_on - 1e-9) | (ae < 0.5 * self.e_on)
            ratio = np.where(drop & (self._e_prev > 0), ae / np.maximum(self._e_prev, 1e-12), 1.0)
            self._i = shrink_above_floor(np.minimum(ratio, 1.0))
            self._e_prev = np.where(drop | (ae > self._e_prev), ae, self._e_prev)
        self._i = shrink_above_floor(wv)
        rate = np.clip((ae - self.e_on) / np.maximum(self.e_on, 1e-12), 0.0, 1.0) * wv
        self._i = np.clip(self._i + np.sign(e) * rate * self.i_max / self.i_time * dt, -self.i_max, self.i_max)
        return self._i

    def public(self) -> dict:
        return {"enabled": self.enabled, "torque": self.torque.tolist(), "e_on": self.e_on.tolist(),
                "e_full": self.e_full.tolist(), "v_still": self.v_still, "v_off": self.v_off, "v_tau": self.v_tau,
                "i_max": None if self.i_max is None else self.i_max.tolist(), "i_time": self.i_time,
                "i_shrink": self.i_shrink, "e_tau": self.e_tau,
                "i_floor": None if self.i_floor is None else self.i_floor.tolist()}
