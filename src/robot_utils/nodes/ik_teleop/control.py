"""The split IK teleop controller (docs/plans/split_ik_teleop_v1.md): the operator's base reference drives the base
alone; each arm tracks its world target by IK on top of the base pose (which the arm cannot move). Pure: no I/O.

**Base.** ``commanded`` (a velocity, or a pose) and ``hint`` (pose / heading with their velocity feedforward) give a
reference ``v = v_ref + k (pose_ref - pose)`` (no error inside the tolerances), tracked within the speed octagon, the
yaw rate, the wheel speeds and the twist-rate limits; ``locked``, ``free``, a hold, no base: brake to zero. The EE
targets never move the base.

**Arms**, each tick per arm with a target:

1. ``solve_ik``: damped least squares from the previous solution (or the measured joints on a reseed), the base pose
   fixed, so the world target is reached relative to wherever the base is (the arm absorbs base motion within its
   workspace). Anvil's documented solver (``anvil.kinematics.solve_ik``, ``IkParams``; developer.anvil.bot, read
   2026-12-03): each step a DLS step with ``λ² = damping_lambda_sq + |e|²`` (meters and radians), then a lean of
   ``rest_gain`` of each joint's distance to ``rest_q`` projected into the tip's null space; a joint that would leave
   its limits is held on it and the step redone without it; no joint more than π/4 a step; a target farther than
   10 m stepped toward as one 10 m off; stops within ``residual_m`` / ``residual_rad`` or at ``max_iterations``;
   ended short with a joint on its limit: solved again from ``rest_q``, kept if that reaches.
2. One posture step a tick (null space, tip fixed): ``elbow_mode`` ``anvil``: the lean toward ``rest_q``; ``humanlike``:
   the WBC's human-like attractors (``wbc/humanlike.py``: the swivel model + the operator's elbow hint).
3. The command walks toward the solution no faster than the hand (its speed relative to the base) plus ``floor``:
   every arm link's origin and the TCP within ``(hand_speed + floor) dt`` a tick, the step scaled uniformly; within
   the joint speed caps.
4. The lead bound (the WBC's window around the measured joints) clamps the step.

Our reading where Anvil's reference is silent (``IkSettings`` notes): the null-space projection, the limit handling,
the floor, the per-tick posture gain at 100 Hz (``rest_gain_match``: their 500 Hz time constant kept).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pinocchio as pin

from ..wbc.controller import EEState, Output, QPController, Snapshot, shrink, wrap
from ..wbc.spec import effective_limits

ANVIL_LOOP_HZ = 500.0      # Anvil's control loop: their per-step rest_gain is per 2 ms tick
MAX_STEP = math.pi / 4     # rad: no joint moves more than this in one solve step (Anvil)
FAR = 10.0                 # m: a target farther off is stepped toward as one this far (Anvil)


@dataclass
class IkSettings:
    """The IK teleop's own settings (page / API). Anvil's ``IkParams`` defaults where they exist."""
    elbow_mode: str = "humanlike"          # humanlike | anvil
    max_iterations: int = 50               # Anvil: 1..200
    residual_m: float = 0.001
    residual_rad: float = 0.01
    damping_lambda_sq: float = 4e-4        # Anvil: >= 1e-6
    rest_gain: float = 0.02                # Anvil: share of the way to rest per solve step, 0..1
    rest_gain_match: bool = True           # the per-tick posture step keeps Anvil's 500 Hz time constant at our rate
    rest_q: dict = field(default_factory=dict)    # per arm (rad); missing: zeros (Anvil's SDK default)
    floor: float = 0.1                     # m/s: the walk's floor above the hand speed (Anvil's value is not public)
    vel_ff: float = 1.0                    # share of the command's rate sent as its velocity (Anvil's default: 0)
    k_base: float = 2.0                    # 1/s: base pose / heading error gain

    def check(self) -> "IkSettings":
        if self.elbow_mode not in ("humanlike", "anvil"):
            raise ValueError(f"elbow_mode: humanlike | anvil, not {self.elbow_mode!r}")
        if not 1 <= int(self.max_iterations) <= 200:
            raise ValueError("max_iterations: 1..200")
        for k in ("residual_m", "residual_rad", "floor"):
            v = getattr(self, k)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{k}: finite and > 0")
        if not (math.isfinite(self.damping_lambda_sq) and self.damping_lambda_sq >= 1e-6):
            raise ValueError("damping_lambda_sq: finite, >= 1e-6")
        if not 0.0 <= self.rest_gain <= 1.0:
            raise ValueError("rest_gain: 0..1")
        if not 0.0 <= self.vel_ff <= 1.0:
            raise ValueError("vel_ff: 0..1")
        if not (math.isfinite(self.k_base) and self.k_base >= 0):
            raise ValueError("k_base: finite, >= 0")
        for k, v in self.rest_q.items():
            if not np.all(np.isfinite(np.asarray(v, float))):
                raise ValueError(f"rest_q {k}: finite numbers")
        return self

    def updated(self, d: dict) -> "IkSettings":
        unknown = set(d) - set(asdict(self))
        if unknown:
            raise ValueError(f"unknown IK settings: {sorted(unknown)}")
        s = IkSettings(**{**asdict(self), **d})
        s.max_iterations = int(s.max_iterations)
        s.rest_q = {k: [float(x) for x in v] for k, v in s.rest_q.items()}
        return s.check()

    def public(self) -> dict:
        d = asdict(self)
        d["notes"] = {
            "documented": "Anvil's solve_ik / IkParams / EePoseController reference (developer.anvil.bot)",
            "our_reading": ["the lean projected into the tip Jacobian's null space (damped)",
                            "a joint at its limit: clamped, its column dropped, the step redone",
                            "floor: Anvil's value is not public",
                            "rest_gain_match: the per-tick posture step at Anvil's 500 Hz time constant",
                            "rest_q for the OpenArm: Anvil's description is not public (zeros: their SDK default)"]}
        return d


@dataclass
class IkResult:
    q: np.ndarray
    converged: bool
    iterations: int
    residual_m: float
    residual_rad: float
    at_limit: bool
    restarted: bool = False


def _pose_error(T: pin.SE3, p, R) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(p, float) - T.translation, pin.log3(np.asarray(R, float) @ T.rotation.T)


def _damped_pinv(J: np.ndarray, lam2: float) -> np.ndarray:
    return J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))


def solve_ik(m, base, arms: dict, ee: str, p, R, s: IkSettings, rest: np.ndarray, lean: bool = True,
             max_iterations: Optional[int] = None) -> IkResult:
    """Anvil's documented solve (module docstring), for arm ``ee`` with the base and the other arms fixed. ``arms``:
    every arm's joints (the seed for ``ee``). ``lean``: the rest lean in each step (``elbow_mode`` anvil)."""
    iq, iv = m.arm_q[ee], m.arm_v[ee]
    lo, hi = m.arm_limits(ee)
    rest = np.clip(np.asarray(rest, float), lo, hi)
    n_it = int(max_iterations or s.max_iterations)

    def run(seed):
        qa = np.clip(np.asarray(seed, float), lo, hi)            # a seed outside the limits: the nearest inside
        others = {k: v for k, v in arms.items() if k != ee}
        it, ep, er = 0, None, None
        while True:
            q = m.config(base, {**others, ee: qa})
            m.update(q)
            ep, er = _pose_error(m.data.oMf[m.tcp[ee]], p, R)
            if (np.linalg.norm(ep) <= s.residual_m and np.linalg.norm(er) <= s.residual_rad) or it >= n_it:
                break
            n = float(np.linalg.norm(ep))
            if n > FAR:
                ep = ep * (FAR / n)
            e = np.concatenate([ep, er])
            J = m.jacobian(q, ee)[:, iv]
            lam2 = s.damping_lambda_sq + float(e @ e)
            free = np.ones(len(qa), bool)
            for _ in range(len(qa)):                               # hold joints on their limits, the others make up
                Jf = J[:, free]
                dq = np.zeros(len(qa))
                dq[free] = _damped_pinv(Jf, lam2) @ e
                if lean and s.rest_gain > 0:
                    Nf = np.eye(int(free.sum())) - _damped_pinv(Jf, s.damping_lambda_sq) @ Jf
                    dq[free] += Nf @ (s.rest_gain * (rest - qa)[free])
                big = float(np.max(np.abs(dq)))
                if big > MAX_STEP:
                    dq *= MAX_STEP / big
                q_new = qa + dq
                hit = free & ((q_new < lo) | (q_new > hi))
                if not hit.any():
                    break
                free &= ~hit
                qa = np.where(hit, np.clip(q_new, lo, hi), qa)     # held on its limit
                if not free.any():
                    q_new = qa
                    break
            qa = np.clip(q_new, lo, hi)
            it += 1
        at_lim = bool(np.any((qa <= lo + 1e-9) | (qa >= hi - 1e-9)))
        return IkResult(qa, bool(np.linalg.norm(ep) <= s.residual_m and np.linalg.norm(er) <= s.residual_rad), it,
                        float(np.linalg.norm(ep)), float(np.linalg.norm(er)), at_lim)

    r = run(arms[ee])
    if not r.converged and r.at_limit:                             # the bend may not reach: start over from rest
        r2 = run(rest)
        if r2.converged:
            r2.restarted = True
            return r2
    return r


class IkController(QPController):
    """The split controller (module docstring). A ``QPController`` for its plumbing only (the arms' caps, kp and
    lead bound as the node sets them, the base helpers, the human-like posture terms); never solves the QP."""

    name = "ik"

    def __init__(self, model, cfg, wheels, settings: Optional[IkSettings] = None):
        super().__init__(model, cfg, wheels)
        self.ik = (settings or IkSettings()).check()
        self.sol: dict = {}            # per arm: the last IK solution (the next solve's seed)
        self.seed_id: dict = {}        # per arm: the target id the solution follows (a new one: reseed)

    def reset(self) -> None:
        super().reset()
        self.sol.clear()
        self.seed_id.clear()

    def configure(self, changes: dict) -> dict:
        """New IK settings over the current ones (``IkSettings.updated``: ValueError for unknown keys or bad values;
        the node's generic controller-settings hook); the next solve reseeds."""
        self.ik = self.ik.updated(changes)
        self.sol.clear()
        self.seed_id.clear()
        return self.ik.public()

    def rest(self, ee: str) -> np.ndarray:
        n = len(self.m.arm_q[ee])
        r = self.ik.rest_q.get(ee)
        return np.zeros(n) if r is None else np.asarray(r, float)[:n]

    def posture_gain(self) -> float:
        g = self.ik.rest_gain
        if not self.ik.rest_gain_match:
            return g
        return 1.0 - (1.0 - g) ** (ANVIL_LOOP_HZ * self.cfg.dt)

    # -- the base ------------------------------------------------------------------------------------

    def base_step(self, snap: Snapshot, dt: float) -> tuple[np.ndarray, Optional[str]]:
        fixed, why = self._fixed_twist(snap, dt)
        if fixed is not None:
            return fixed, why
        speed, omega, accel = effective_limits(snap.hints, self.cfg)
        x, y, yaw = snap.base
        p_ref, yaw_ref, v_ref, tol_p, tol_y = self._base_refs(snap)
        if v_ref is None and p_ref is None and yaw_ref is None:          # free: no reference, brake
            return self._step_toward(snap.base_prev, np.zeros(3), accel, dt), "no reference"
        v = np.zeros(3) if v_ref is None else np.asarray(v_ref, float).copy()
        k = self.ik.k_base
        if p_ref is not None:
            v[:2] += k * shrink(np.asarray(p_ref) - [x, y], tol_p)
        if yaw_ref is not None:
            v[2] += k * shrink(wrap(yaw_ref - yaw), tol_y)
        c, s_ = math.cos(yaw), math.sin(yaw)
        body = np.array([c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1], v[2]])
        body = self._limit_twist(body, speed, omega)
        return self._step_toward(snap.base_prev, body, accel, dt), None

    # -- the arms ------------------------------------------------------------------------------------

    def _link_jacobians(self, q: np.ndarray, ee: str) -> list:
        """3 x n position Jacobians (arm columns) of the arm's joint origins and its TCP, at q."""
        m = self.m
        pin.computeJointJacobians(m.model, m.data, q)
        pin.updateFramePlacements(m.model, m.data)
        iv = m.arm_v[ee]
        out = []
        for jid in range(1, m.model.njoints):
            if m.model.joints[jid].idx_v in iv:
                out.append(pin.getJointJacobian(m.model, m.data, jid, pin.LOCAL_WORLD_ALIGNED)[:3, iv])
        out.append(pin.getFrameJacobian(m.model, m.data, m.tcp[ee], pin.LOCAL_WORLD_ALIGNED)[:3, iv])
        return out

    def _hand_speed(self, snap: Snapshot, e: EEState, p_cmd: np.ndarray) -> float:
        """The hand's translation speed relative to the base (the target's feedforward minus the base's motion at
        the hand): what the arm has to move."""
        v = np.asarray(e.target.v[:3], float)
        x, y, yaw = snap.base
        bp = np.asarray(snap.base_prev, float)
        c, s_ = math.cos(yaw), math.sin(yaw)
        vb = np.array([c * bp[0] - s_ * bp[1], s_ * bp[0] + c * bp[1], 0.0])
        r = p_cmd - np.array([x, y, p_cmd[2]])
        vb += np.cross([0.0, 0.0, bp[2]], r)
        return float(np.linalg.norm(v - vb))

    def _posture_step(self, snap, name, e, q_full, qa, diag, dt) -> np.ndarray:
        """One posture step on the solution, in the tip's null space (module docstring, 2)."""
        m, s = self.m, self.ik
        iv = m.arm_v[name]
        lo, hi = m.arm_limits(name)
        m.update(q_full)
        J = m.jacobian(q_full, name)[:, iv]
        N = np.eye(len(qa)) - _damped_pinv(J, s.damping_lambda_sq) @ J
        if s.elbow_mode == "anvil" or name not in self.human.arms:
            d = self.posture_gain() * (self.rest(name) - qa)
        else:
            human, cfg = self.human, self.cfg
            human.cfg = cfg
            human.prepare(q_full)
            _, sv, Vt = np.linalg.svd(J)
            basis = Vt[int(np.sum(sv > 1e-6 * max(sv[0], 1e-12))):].T
            terms = human.terms(name, snap.base, np.asarray(e.target.v[:3], float), dt, diag, basis, e.target,
                                snap.t, e.swivel_hint)
            wn = float(sum(w for w, _ in terms))
            vp = sum((w * v for w, v in terms), np.zeros(len(qa))) / wn if wn > 0 else np.zeros(len(qa))
            cap = cfg.null_posture_speed
            hs = ((diag.get("swivel") or {}).get(name) or {}).get("hint")
            if hs and hs["weight"] > 0:
                cap += hs["weight"] * max(cfg.swivel_hint_speed - cap, 0.0)
            nv_ = float(np.linalg.norm(vp))
            if nv_ > cap:
                vp *= cap / nv_
            d = vp * dt
        return np.clip(qa + N @ d, lo, hi)

    def _arm(self, snap: Snapshot, name: str, e: EEState, arms: dict, diag: dict, dt: float) -> tuple:
        """(dq, qd, limited) for one arm this tick."""
        m, s = self.m, self.ik
        n = len(e.q_cmd)
        q_cmd = np.asarray(e.q_cmd, float)
        tg = e.target
        reseed = name not in self.sol or self.seed_id.get(name) != tg.id
        if reseed:      # a new target stream (an engagement, arming): from the measured joints (Anvil's reseed_ik)
            seed = np.asarray(e.q_meas, float) if e.q_meas is not None and np.all(np.isfinite(e.q_meas)) else q_cmd
        else:
            seed = self.sol[name]
        lean = s.elbow_mode == "anvil" or name not in self.human.arms
        rest = self.rest(name) if lean else np.asarray(e.posture, float)[:n]
        r = solve_ik(m, snap.base, {**arms, name: seed}, name, tg.p, tg.R, s, rest, lean=lean)
        qa = r.q
        if n > 6:                                                    # one posture step a tick
            qa = self._posture_step(snap, name, e, m.config(snap.base, {**arms, name: qa}), qa, diag, dt)
        self.sol[name], self.seed_id[name] = qa.copy(), tg.id
        # the walk: every link within (hand speed + floor) dt, the joints within their caps
        q_full = m.config(snap.base, arms)
        m.update(q_full)
        p_cmd = np.array(m.data.oMf[m.tcp[name]].translation)
        v_lim = self._hand_speed(snap, e, p_cmd) + s.floor
        dq = qa - q_cmd
        moved = max((float(np.linalg.norm(Jk @ dq)) for Jk in self._link_jacobians(q_full, name)), default=0.0)
        scale = 1.0 if moved <= v_lim * dt else v_lim * dt / moved
        vm = self.caps[name][0]
        big = float(np.max(np.abs(dq) / (vm * dt)))
        if big > 1.0:
            scale = min(scale, 1.0 / big)
        dq = dq * scale
        limited = "none"
        lb = self._lead_bounds(name, e, -vm, vm, dt)                  # the lead bound clamps the step
        if lb is not None:
            Ll, Ul, ld = lb
            qd_c = np.clip(dq / dt, Ll, Ul)
            if np.any(np.abs(qd_c - dq / dt) > 1e-9):
                limited = "lead"
                diag["lead_binding"] = True
            dq = qd_c * dt
            diag.setdefault("lead", {})[name] = {k: [float(v) for v in vv] for k, vv in ld.items()}
        lo, hi = m.arm_limits(name)
        dq = np.clip(q_cmd + dq, lo, hi) - q_cmd
        if r.at_limit and limited == "none":
            limited = "joint_limit"
        if not r.converged:
            limited = "reach"
        diag.setdefault("ik", {})[name] = {"converged": r.converged, "iterations": r.iterations,
                                           "residual_m": r.residual_m, "residual_rad": r.residual_rad,
                                           "restarted": r.restarted, "reseed": reseed, "walk_scale": scale,
                                           "v_lim": v_lim}
        diag["solves"] = diag.get("solves", 0) + r.iterations
        return dq, s.vel_ff * dq / dt, limited

    # -- the tick ------------------------------------------------------------------------------------

    def step(self, snap: Snapshot) -> Output:
        t0 = time.perf_counter()
        try:
            out = self._ik_step(snap)
        except Exception as e:  # noqa: BLE001 - a failure is a fault, never an exception in the loop
            out = self._zero(snap, "error", f"{type(e).__name__}: {e}")
        out.solve_ms = (time.perf_counter() - t0) * 1e3
        return out

    def _ik_step(self, snap: Snapshot) -> Output:
        dt = snap.dt or self.cfg.dt
        m = self.m
        diag: dict = {"err_pos": {}, "err_rot": {}, "manip": {}, "reach": {}, "limited_ees": {}}
        twist, why = self.base_step(snap, dt)
        arms = {k: np.asarray(e.q_cmd, float) for k, e in snap.ees.items()}
        dq, qd = {}, {}
        limited = "none"
        hold = snap.hold
        for name, e in snap.ees.items():
            n = len(e.q_cmd)
            if hold or e.target is None:
                dq[name], qd[name] = np.zeros(n), np.zeros(n)
                self.sol.pop(name, None)
                continue
            tg = e.target
            if not (np.all(np.isfinite(tg.p)) and np.all(np.isfinite(tg.R)) and np.all(np.isfinite(tg.v))):
                raise ValueError(f"{name}: non-finite target")
            dq[name], qd[name], lim = self._arm(snap, name, e, arms, diag, dt)
            if lim != "none":
                diag["limited_ees"][name] = lim
                order = ["reach", "joint_limit", "lead"]
                if limited == "none" or order.index(lim) < order.index(limited):
                    limited = lim
        # the commanded EE after this tick's step vs the target (the stream's err columns)
        q_next = m.config(snap.base, {k: arms[k] + dq[k] for k in arms})
        m.update(q_next)
        for name, e in snap.ees.items():
            if e.target is None:
                continue
            ep, er = _pose_error(m.data.oMf[m.tcp[name]], e.target.p, e.target.R)
            diag["err_pos"][name], diag["err_rot"][name] = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        diag["wheel_max"] = self._wheel_max(twist)
        return Output("ok", np.asarray(twist, float), dq, qd, base_fixed=why, limited_by=limited, diag=diag)
