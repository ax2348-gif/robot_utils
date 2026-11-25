"""Reconfiguration out of a joint-limit local minimum (a redundant arm; docs/wbc.md "Reconfiguration").

The QP is a velocity-level controller: driving the hand straight at a target can run a joint into its limit, and the
arm stops there although the target is reachable in another configuration (measured on the OpenArm: 36 of 89
kinematically reachable, collision-free pull-up-top poses, every one stuck at a joint limit; the proximity, swivel,
effort and centering terms made no difference). Per arm:

- **stalled**: the EE error above ``reconf_err`` (position) or ``reconf_rot`` (orientation), not improving by 2 mm /
  1 deg over ``reconf_stall_s``, with an arm joint within ``reconf_limit_band`` of a limit;
- **search**: an IK for the current target within the joint limits (the WBC's, margins included), damped least
  squares from several seeds (the stuck configuration excluded as an answer), ``reconf_iters`` iterations per tick
  so a tick stays short; among the solutions the nearest to the current joints;
- **move**: a joint-space attractor toward that solution, ``½ w |q' - v|²`` with ``v = k (q* - q)`` capped at
  ``reconf_speed``, over the whole arm (not the null space: leaving the local minimum needs the hand to leave its
  path for a moment, by at most ``reconf_excursion`` more than it was off), until within 0.03 rad; then the EE task
  finishes from there. Aborted when the target moves
  ``reconf_abort_pos`` / ``reconf_abort_rot`` from the one searched for, or after ``reconf_timeout``; after an
  attempt the arm waits ``reconf_cooldown`` before the next.

It changes nothing while the arm is not stuck. Like the rest of the WBC it checks no collisions (the owner's rule:
no collision constraint); the joint box, the lead bound and the speed caps stay hard rows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pinocchio as pin


@dataclass
class _State:
    phase: str = "idle"                 # idle | search | move
    hist: list = field(default_factory=list)   # (t, err_pos, err_rot)
    since: float = 0.0
    target: Optional[tuple] = None      # (p, R) searched for
    seeds: list = field(default_factory=list)
    qs: Optional[np.ndarray] = None     # the seed being iterated
    it: int = 0
    sols: list = field(default_factory=list)
    q_star: Optional[np.ndarray] = None
    err0: float = 0.0                   # the EE error when the move began
    cooldown_until: float = -math.inf
    count: int = 0


class Reconfigurer:
    def __init__(self, m, cfg, seed: int = 0):
        self.m, self.cfg = m, cfg
        self.data = m.model.createData()
        self.st: dict[str, _State] = {}
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self.st.clear()

    def state(self, name: str) -> _State:
        return self.st.setdefault(name, _State())

    # -- IK, a few iterations per tick ---------------------------------------------------------------

    def _tcp_err(self, name, q_full, p, R, w):
        m, d = self.m, self.data
        pin.forwardKinematics(m.model, d, q_full)
        pin.updateFramePlacements(m.model, d)
        T = d.oMf[m.tcp[name]]
        e = np.concatenate([p - T.translation, pin.log3(R @ T.rotation.T)])
        return e * w, T

    def _iterate(self, name, st: _State, q_full, w):
        """Some DLS iterations of the current seed; returns when the tick's budget is spent."""
        m, d, cfg = self.m, self.data, self.cfg
        lo, hi = m.arm_limits(name)
        iq, iv = m.arm_q[name], m.arm_v[name]
        p, R = st.target
        for _ in range(cfg.reconf_iters):
            if st.qs is None:
                if not st.seeds or len(st.sols) >= 3:
                    return True                              # done
                st.qs, st.it = st.seeds.pop(0), 0
            q = q_full.copy()
            q[iq] = st.qs
            e, _ = self._tcp_err(name, q, p, R, w)
            pe, re = np.linalg.norm(e[:3] / max(w[0], 1e-9)), np.linalg.norm(e[3:]) / max(np.max(w[3:]), 1e-9)
            if pe < 0.002 and re < math.radians(2):
                st.sols.append(st.qs.copy())
                st.qs = None
                continue
            if st.it >= 120:
                st.qs = None
                continue
            pin.computeJointJacobians(m.model, d, q)
            J = pin.getFrameJacobian(m.model, d, m.tcp[name], pin.LOCAL_WORLD_ALIGNED)[:, iv] * w[:, None]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            st.qs = np.clip(st.qs + np.clip(dq, -0.3, 0.3), lo, hi)
            st.it += 1
        return False

    # -- per tick --------------------------------------------------------------------------------------

    def update(self, name: str, t: float, q_full: np.ndarray, q_arm: np.ndarray, tg, w: np.ndarray,
               err_pos: float, err_rot: float, nominal) -> Optional[tuple]:
        """The joint attractor (w, v) for the arm this tick, or None. ``w``: the task row weights (6)."""
        cfg, m = self.cfg, self.m
        st = self.state(name)
        lo, hi = m.arm_limits(name)
        if tg is None or not cfg.reconfigure:
            st.phase = "idle"
            st.hist.clear()
            return None
        if st.phase != "idle":
            p0, R0 = st.target
            if (np.linalg.norm(tg.p - p0) > cfg.reconf_abort_pos
                    or np.linalg.norm(pin.log3(tg.R @ R0.T)) > cfg.reconf_abort_rot
                    or t - st.since > cfg.reconf_timeout):
                st.phase, st.cooldown_until = "idle", t + cfg.reconf_cooldown
                st.hist.clear()
                return None
        if st.phase == "idle":
            st.hist.append((t, err_pos, err_rot))
            while st.hist and st.hist[0][0] < t - cfg.reconf_stall_s:
                st.hist.pop(0)
            far = err_pos > cfg.reconf_err or err_rot > cfg.reconf_rot
            if not far or t < st.cooldown_until or len(st.hist) < 2 or t - st.hist[0][0] < 0.9 * cfg.reconf_stall_s:
                return None
            improved = (st.hist[0][1] - err_pos > 0.002) or (st.hist[0][2] - err_rot > math.radians(1))
            at_limit = bool(np.any(np.minimum(q_arm - lo, hi - q_arm) < cfg.reconf_limit_band))
            if improved or not at_limit:
                return None
            st.phase, st.since, st.target = "search", t, (np.array(tg.p, float), np.array(tg.R, float))
            seeds = [np.clip(np.asarray(nominal, float), lo, hi)]
            seeds += [lo + self.rng.random(len(lo)) * (hi - lo) for _ in range(cfg.reconf_seeds)]
            st.seeds, st.qs, st.sols, st.q_star = seeds, None, [], None
            st.count += 1
        if st.phase == "search":
            if self._iterate(name, st, q_full, w):
                good = [s for s in st.sols if np.max(np.abs(s - q_arm)) > 0.05]   # not the stuck configuration
                if not good:
                    st.phase, st.cooldown_until = "idle", t + cfg.reconf_cooldown
                    st.hist.clear()
                    return None
                st.q_star = min(good, key=lambda s: float(np.sum(np.abs(s - q_arm))))
                st.phase, st.err0 = "move", err_pos
            else:
                return None
        # move
        dqs = st.q_star - q_arm
        if np.max(np.abs(dqs)) < 0.03 or err_pos > st.err0 + cfg.reconf_excursion:
            st.phase, st.cooldown_until = "idle", t + cfg.reconf_cooldown
            st.hist.clear()
            return None
        v = cfg.reconf_k * dqs
        n = float(np.max(np.abs(v)))
        if n > cfg.reconf_speed:
            v *= cfg.reconf_speed / n
        return cfg.reconf_weight, v
