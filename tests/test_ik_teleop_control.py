"""The split IK teleop controller (nodes/ik_teleop/control.py; docs/plans/split_ik_teleop_v1.md): Anvil's documented
IK, the walk at the hand's speed + a floor, the base driven by its reference alone, world targets held through base
motion, the two elbow modes."""
import math

import numpy as np
import pinocchio as pin
import pytest

from robot_utils.nodes.ik_teleop.control import MAX_STEP, IkController, IkSettings, ff_scale, rot_weight, solve_ik

POSTURE = [0.0, 0.0, 0.0, 1.5708, 0.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def wmodel():
    from robot_utils.nodes.wbc.model import WbcModel, ee_specs, fetch_urdf
    urdf, _ = fetch_urdf("local", "openarm_bimanual")
    return WbcModel(urdf, ee_specs("openarm_bimanual"))


class Rig:
    """The controller in a loop with perfect tracking: per tick the node's integration (q_cmd += dq), the base pose
    integrated from the commanded twist (or given), a target per EE from ``goal(t)`` (world SE3)."""

    def __init__(self, m, settings=None, base_mode="locked", hints_extra=None, q0=None, cfg_over=None, lag=None):
        from robot_utils.nodes.swerve.constants import MODULES
        from robot_utils.nodes.wbc.node import posture_of, robot_wbc_defaults
        from robot_utils.nodes.wbc.spec import make_config, parse_hints
        self.m = m
        self.cfg = make_config({**robot_wbc_defaults("openarm_bimanual"), **(cfg_over or {})})
        self.ctl = IkController(m, self.cfg, [(mo.x, mo.y) for mo in MODULES], settings)
        self.q = {e: np.array(q0 or POSTURE, float) for e in m.ees}
        self.posture = {e: posture_of("ready", m.ees[e], 7) for e in m.ees}
        self.base = np.zeros(3)
        self.twist = np.zeros(3)
        self.hints = parse_hints({"base": {"mode": base_mode, **(hints_extra or {})}}, self.cfg, list(m.ees), {},
                                 {e: 7 for e in m.ees})
        self.t = 0.0
        self.outs = []
        self.qd_meas = {e: np.zeros(7) for e in m.ees}      # perfect tracking: the arm moves as commanded
        self.lag = lag                                        # (tau s, max rad/s): the arm follows the command late
        self.qm = {e: self.q[e].copy() for e in m.ees}

    def tcp(self, e):
        return self.m.fk(self.m.config(tuple(self.base), self.q), e)

    def step(self, targets, base_override=None, swivel=None, hint_age=0.0):
        from robot_utils.nodes.wbc.controller import EEState, Snapshot
        from robot_utils.nodes.wbc.targets import Target
        tg = {e: (None if targets.get(e) is None else
                  Target(targets[e][0], targets[e][1], np.asarray(targets[e][2] if len(targets[e]) > 2 else np.zeros(6)),
                         1.0, None, targets[e][4] if len(targets[e]) > 4 else 0.0, "reactive",
                         targets[e][3] if len(targets[e]) > 3 else 1))
              for e in self.m.ees}
        snap = Snapshot(self.t, tuple(self.base), self.twist.copy(),
                        {e: EEState(self.q[e].copy(), np.zeros(7), tg[e], self.hints.ee(e, self.cfg), self.posture[e],
                                    q_meas=(self.qm if self.lag else self.q)[e].copy(), qd_meas=self.qd_meas[e].copy(), meas_age=0.0,
                                    swivel_hint=(swivel or {}).get(e))
                         for e in self.m.ees}, self.hints, hold=False, velocity_age=0.0, hint_age=hint_age)
        out = self.ctl.step(snap)
        assert out.status == "ok", out.reason
        for e in self.m.ees:
            self.q[e] = self.q[e] + out.dq[e]
            self.qd_meas[e] = out.dq[e] / self.cfg.dt
            if self.lag:                                      # first order toward the command, speed-capped
                tau, vmax = self.lag
                step = np.clip((self.q[e] - self.qm[e]) * min(1.0, self.cfg.dt / tau), -vmax * self.cfg.dt, vmax * self.cfg.dt)
                self.qm[e] = self.qm[e] + step
                self.qd_meas[e] = step / self.cfg.dt
        self.twist = out.base_twist
        dt = self.cfg.dt
        if base_override is not None:
            self.base = np.asarray(base_override, float)
        else:
            c, s = math.cos(self.base[2]), math.sin(self.base[2])
            self.base = self.base + dt * np.array([c * self.twist[0] - s * self.twist[1],
                                                   s * self.twist[0] + c * self.twist[1], self.twist[2]])
        self.t += dt
        self.outs.append(out)
        return out


def test_solve_ik_converges_from_a_warm_seed(wmodel):
    m, s = wmodel, IkSettings(max_iterations=10)       # the solver itself (the per-tick cap, default 5, aside)
    q = {e: np.array(POSTURE) for e in m.ees}
    T = m.fk(m.config((0, 0, 0), q), "arm_right")
    goal = T.translation + [0.05, -0.04, 0.06]
    R = pin.exp3(np.array([0.2, -0.1, 0.15])) @ T.rotation
    r = solve_ik(m, (0, 0, 0), q, "arm_right", goal, R, s, np.zeros(7))
    assert r.converged and r.iterations < 20, r
    Tg = m.fk(m.config((0, 0, 0), {**q, "arm_right": r.q}), "arm_right")
    assert np.linalg.norm(Tg.translation - goal) <= s.residual_m
    lo, hi = m.arm_limits("arm_right")
    assert np.all(r.q >= lo) and np.all(r.q <= hi)


def test_unreachable_target_is_best_effort_and_within_limits(wmodel):
    m, s = wmodel, IkSettings()
    q = {e: np.array(POSTURE) for e in m.ees}
    T = m.fk(m.config((0, 0, 0), q), "arm_left")
    r = solve_ik(m, (0, 0, 0), q, "arm_left", T.translation + [2.0, 0, 0], T.rotation, s, np.zeros(7))
    lo, hi = m.arm_limits("arm_left")
    assert not r.converged and np.all(np.isfinite(r.q)) and np.all(r.q >= lo) and np.all(r.q <= hi)


@pytest.mark.parametrize("mode", ["humanlike", "anvil"])
def test_tracks_a_step_and_holds_still_once_there(wmodel, mode):
    r = Rig(wmodel, IkSettings(elbow_mode=mode))
    T0 = {e: r.tcp(e) for e in wmodel.ees}
    goal = {e: (T0[e].translation + [0.04, 0.03 * (1 if e == "arm_left" else -1), -0.03], T0[e].rotation)
            for e in wmodel.ees}
    for _ in range(300):
        out = r.step(goal)
    for e in wmodel.ees:
        assert out.diag["err_pos"][e] < 2e-3, (e, out.diag["err_pos"][e])
    for _ in range(700):                                   # the elbow settles (humanlike: at <= 0.3 rad/s)
        r.step(goal)
    q_end = {e: r.q[e].copy() for e in wmodel.ees}
    for _ in range(100):                                   # settled: no self-motion
        r.step(goal)
    for e in wmodel.ees:
        assert np.max(np.abs(r.q[e] - q_end[e])) < (0.02 if mode == "anvil" else 5e-3), (e, r.q[e] - q_end[e])


def test_walk_follows_the_hand_speed_plus_the_floor(wmodel):
    """A target jump with the hand still (no feedforward): the hand closes at about the floor; with the hand's speed
    in the feedforward, as fast as that."""
    slow = Rig(wmodel, IkSettings(floor=0.05, walk="anvil"))       # Anvil's walk
    T0 = slow.tcp("arm_right")
    goal = {"arm_right": (T0.translation + [0.05, 0, 0], T0.rotation), "arm_left": None}
    for _ in range(20):                                    # 0.2 s at <= 0.05 m/s: <= 10 mm of the 50
        slow.step(goal)
    d_slow = np.linalg.norm(slow.tcp("arm_right").translation - T0.translation)
    assert d_slow < 0.0125, d_slow
    fast = Rig(wmodel, IkSettings(floor=0.05, walk="anvil"))
    goal_ff = {"arm_right": (T0.translation + [0.05, 0, 0], T0.rotation, np.array([0.5, 0, 0, 0, 0, 0])),
               "arm_left": None}
    for _ in range(20):
        fast.step(goal_ff)
    d_fast = np.linalg.norm(fast.tcp("arm_right").translation - T0.translation)
    assert d_fast > 0.045, d_fast


def test_world_target_held_through_base_motion(wmodel):
    """The base drifts 3 cm and turns 3 deg under a still world target: the hand stays (the arm absorbs it)."""
    r = Rig(wmodel)
    T0 = r.tcp("arm_right")
    goal = {"arm_right": (T0.translation.copy(), T0.rotation.copy()), "arm_left": None}
    for k in range(200):
        a = min(k / 100, 1.0)
        r.step(goal, base_override=(0.03 * a, -0.01 * a, math.radians(3) * a))
    T = r.tcp("arm_right")
    assert np.linalg.norm(T.translation - T0.translation) < 2e-3
    assert np.linalg.norm(pin.log3(T.rotation @ T0.rotation.T)) < 0.02


def test_base_follows_its_reference_and_ignores_the_ee(wmodel):
    """mode commanded 0.3 m/s forward: the base reaches it within the accel limit; an EE target far ahead does not
    pull the base (locked: stays at zero)."""
    r = Rig(wmodel, base_mode="commanded", hints_extra={"velocity": {"vx": 0.3, "vy": 0, "omega": 0,
                                                                      "frame": "base", "ttl": 1.0}})
    T0 = r.tcp("arm_right")
    goal = {"arm_right": (T0.translation + [0.5, 0, 0], T0.rotation), "arm_left": None}
    for _ in range(100):
        out = r.step(goal)
    assert abs(out.base_twist[0] - 0.3) < 1e-6 and abs(out.base_twist[1]) < 1e-9
    lk = Rig(wmodel, base_mode="locked")
    for _ in range(100):
        out = lk.step(goal)
    assert np.allclose(out.base_twist, 0) and out.limited_by == "reach"


def test_base_hint_pose_with_feedforward(wmodel):
    r = Rig(wmodel, base_mode="hint", hints_extra={"target": {"pose": {"x": 0.2, "y": 0.1, "frame": "world",
                                                                        "tol": 0.0},
                                                               "heading": {"yaw": 0.2, "frame": "world", "tol": 0.0}}})
    for _ in range(600):
        r.step({})
    assert np.linalg.norm(r.base[:2] - [0.2, 0.1]) <= 0.051 and abs(r.base[2] - 0.2) < 5e-3, r.base   # 5 cm dead zone


def test_anvil_elbow_leans_to_rest_with_the_hand_still(wmodel):
    """elbow_mode anvil: the elbow settles toward rest_q in about a second (Anvil's time constant kept), the tip
    within its residual."""
    rest = [0.3, 0.1, 0.4, 1.2, 0.0, 0.0, 0.0]
    r = Rig(wmodel, IkSettings(elbow_mode="anvil", rest_q={"arm_right": rest}))
    T0 = r.tcp("arm_right")
    goal = {"arm_right": (T0.translation.copy(), T0.rotation.copy()), "arm_left": None}
    q_start = r.q["arm_right"].copy()
    for _ in range(150):
        r.step(goal)
    q15 = r.q["arm_right"].copy()
    for _ in range(150):
        r.step(goal)
    T = r.tcp("arm_right")
    assert np.linalg.norm(T.translation - T0.translation) < 2e-3
    assert np.linalg.norm(q15 - q_start) > 0.05                         # it leaned
    assert np.linalg.norm(r.q["arm_right"] - q15) < 0.25 * np.linalg.norm(q15 - q_start)   # mostly settled at 1.5 s


def test_humanlike_elbow_hint_turns_the_swivel_hand_still(wmodel):
    """elbow_mode humanlike: the operator's elbow hint (dpsi 0 -> 0.5 rad) turns the right elbow, the hand within
    2 mm; without the hint the elbow goes elsewhere."""
    from robot_utils.nodes.wbc.swivel_geom import HintInput

    def run(hint):
        r = Rig(wmodel, IkSettings(elbow_mode="humanlike"))
        T0 = r.tcp("arm_right")
        goal = {"arm_right": (T0.translation.copy(), T0.rotation.copy()), "arm_left": None}
        psi = []
        for k in range(300):
            d = 0.5 * min(max((k * 0.01 - 0.2) / 0.5, 0.0), 1.0)
            out = r.step(goal, swivel={"arm_right": HintInput(1, d, 2.0, 1.0, 0.0)} if hint else None)
            psi.append(r.ctl.human.psi_acc.get("arm_right", math.nan))
        return r, T0, np.array(psi)
    r, T0, psi = run(True)
    _, _, psi0 = run(False)
    assert np.linalg.norm(r.tcp("arm_right").translation - T0.translation) < 2e-3
    assert abs((psi[-1] - psi[0]) - 0.5) < 0.05, psi[-1] - psi[0]
    assert abs(psi0[-1] - psi[-1]) > 0.1                  # the model alone goes elsewhere


def test_two_arms_solve_fast(wmodel):
    import time
    r = Rig(wmodel)
    T0 = {e: r.tcp(e) for e in wmodel.ees}
    ts = []
    for k in range(200):
        goal = {e: (T0[e].translation + 0.05 * np.array([math.sin(k / 30), math.cos(k / 40) - 1, 0]), T0[e].rotation,
                    0.05 * np.array([math.cos(k / 30) / 30 / 0.01, -math.sin(k / 40) / 40 / 0.01, 0, 0, 0, 0]))
                for e in wmodel.ees}
        t0 = time.perf_counter()
        r.step(goal)
        ts.append(time.perf_counter() - t0)
    print(f"\nsolve p50 {np.median(ts) * 1e3:.2f} ms, p99 {np.percentile(ts, 99) * 1e3:.2f} ms")
    assert np.percentile(ts, 99) < 0.010


def test_settings_check():
    s = IkSettings()
    assert s.updated({"elbow_mode": "anvil", "floor": 0.2}).elbow_mode == "anvil"
    for bad in ({"elbow_mode": "x"}, {"max_iterations": 0}, {"rest_gain": 2}, {"damping_lambda_sq": 0},
                {"nope": 1}, {"floor": -1}, {"rot_weight": 0}, {"step_ik_iters": 0}, {"limit_mode": "x"},
                {"limit_margin": 0}, {"limit_damping": -1}):
        with pytest.raises(ValueError):
            s.updated(bad)


def test_presets():
    s = IkSettings(floor=0.3, k_base=3.0)
    a = s.updated({"preset": "anvil"})
    assert (a.elbow_mode, a.vel_ff, a.floor, a.tcp_max_mps, a.rest_q, a.k_base) == ("anvil", 0.0, 0.09, 1.5, {}, 3.0)
    b = a.updated({"preset": "defaults", "floor": 0.2})          # the keys beside a preset go over it
    assert (b.elbow_mode, b.vel_ff, b.floor, b.k_base) == ("anvil", 1.0, 0.2, 3.0)
    with pytest.raises(ValueError):
        s.updated({"preset": "nope"})


def test_base_deadzone_and_feedforward_floor(wmodel):
    """Clutched (hint) with head sway: a feedforward under base_ff_min (5 cm/s) and a pose error inside base_deadzone_m
    (5 cm; the owner's settings) command nothing; a 7 cm error is driven (the hint's own 10 cm tol no longer applies)."""
    def run(pose):
        r = Rig(wmodel, base_mode="hint", hints_extra={"target": {"pose": pose}})
        for _ in range(50):
            out = r.step({})
        return out.base_twist
    sway = {"x": 0.015, "y": 0.0, "vx": 0.015, "vy": -0.01, "frame": "world", "tol": 0.10}
    assert np.allclose(run(sway), 0.0)
    walk = {"x": 0.07, "y": 0.0, "frame": "world", "tol": 0.10}
    assert run(walk)[0] > 0.005
    ff = {"x": 0.0, "y": 0.0, "vx": 0.1, "vy": 0.0, "frame": "world", "tol": 0.10}
    assert run(ff)[0] > 0.05                               # a real walking feedforward passes


def test_datagrams_slower_than_the_loop_give_a_smooth_command(wmodel):
    """A hand at 0.15 m/s sent at 50 Hz into the 100 Hz loop, the pose held between datagrams (age grows): the
    target is carried along its twist, so the command is as smooth as with a datagram every tick (held, its velocity
    jumped 0.5-1 rad/s a tick: a 50 Hz tremble through kd on the robot, 2026-12-04)."""
    import math as _m

    def rough(mode, hz):
        r = Rig(wmodel, IkSettings(elbow_mode=mode))
        T0 = r.tcp("arm_right")
        qd = []
        for k in range(200):
            t = k * 0.01
            tdg = _m.floor(t * hz + 1e-9) / hz
            p = T0.translation + np.array([0, 0.15 * tdg, 0])
            r.step({"arm_right": (p, T0.rotation, np.array([0, 0.15, 0, 0, 0, 0]), 1, t - tdg), "arm_left": None})
            qd.append(r.outs[-1].dq["arm_right"] / 0.01)
        return np.abs(np.diff(np.array(qd[50:]), axis=0)).max(axis=1)
    for mode in ("humanlike", "anvil"):
        r50, r100 = rough(mode, 50.0), rough(mode, 100.0)
        assert np.median(r50) < 0.05 and np.percentile(r50, 95) <= 1.2 * np.percentile(r100, 95) + 0.02, \
            (mode, np.median(r50), np.percentile(r50, 95), np.percentile(r100, 95))

def _step_run(wmodel, path, settings=None, ticks=200):
    """The right arm following a world target path p(t) (offset from the start TCP, with its twist): the commanded
    joints, the solutions and the steps per tick."""
    r = Rig(wmodel, settings)
    T0 = r.tcp("arm_right")
    q, sol, steps = [], [], []
    for k in range(ticks):
        off, v = path(k * 0.01)
        r.step({"arm_right": (T0.translation + off, T0.rotation, np.r_[v, 0, 0, 0], 1, 0.0), "arm_left": None})
        q.append(r.q["arm_right"].copy())
        sol.append(r.ctl.sol["arm_right"].copy())
        steps.append(r.outs[-1].dq["arm_right"].copy())
    return r, np.array(q), np.array(sol), np.array(steps)


def test_step_limiter_never_crosses_the_target(wmodel):
    """A hand moving out fast and reversing: each tick the command's TCP never ends past this tick's target along the
    gap it started with (lambda in [-1, 1]; it may move with the hand, never across the target)."""
    r = Rig(wmodel)
    T0 = r.tcp("arm_right")
    worst = 1.0
    for k in range(200):
        t = k * 0.01
        x = 0.25 * np.sin(2 * np.pi * 0.8 * t)
        v = 0.25 * 2 * np.pi * 0.8 * np.cos(2 * np.pi * 0.8 * t)
        goal = T0.translation + [x, 0, 0]
        before = r.tcp("arm_right").translation
        o = r.step({"arm_right": (goal, T0.rotation, np.array([v, 0, 0, 0, 0, 0]), 1, 0.0), "arm_left": None})
        after = r.tcp("arm_right").translation
        e0, e1 = goal - before, goal - after
        if np.linalg.norm(e0) > 1e-4:
            worst = min(worst, float(e0 @ e1) / float(e0 @ e0))
        assert -1.0 - 1e-9 <= o.diag["step"]["arm_right"]["lambda"] <= 1.0 + 1e-9
    assert worst > -0.05, worst                     # (first order: the step is J+ of a straight Cartesian step)


def test_capped_step_stays_straight(wmodel):
    """A 15 cm jump with the speed caps scaled down so they bind: one scale for every joint keeps the hand's step
    along the gap (per-joint clipping bent it: each capped joint cut alone)."""
    r = Rig(wmodel)
    r.ctl.caps["arm_right"] = (r.ctl.caps["arm_right"][0] * 0.1, r.ctl.caps["arm_right"][1])
    T0 = r.tcp("arm_right")
    goal = {"arm_right": (T0.translation + [0.08, -0.06, 0.10], T0.rotation), "arm_left": None}
    cosv = []
    for _ in range(100):
        before = r.tcp("arm_right").translation
        r.step(goal)
        d, e = r.tcp("arm_right").translation - before, goal["arm_right"][0] - before
        if np.linalg.norm(d) > 1e-5 and np.linalg.norm(e) > 5e-3:
            cosv.append(float(d @ e) / (np.linalg.norm(d) * np.linalg.norm(e)))
    assert len(cosv) > 20 and min(cosv) > 0.98, (len(cosv), min(cosv))


@pytest.mark.parametrize("mode", ["hold", "smooth"])
def test_a_joint_on_its_range_is_held_and_the_hand_closes_the_gap(wmodel, mode):
    """J1 on its range with the elbow bent, a target that would push it further: the stepped solve holds J1 (Anvil's
    rule inside it) and the other six close the gap, straight once the stepped pose is feasible for them (the first
    ticks, J1 just held, are the best achievable move: not straight); J1 never crosses its range. (Was: straight or
    stop, cos > 0.98 on every tick; the stepped solve trades that for never freezing.) Smooth: J1 eased off by the
    cost instead of held, and the elbow's pull handed to the other joints; that pull is in J's null space only to first
    order, so the gap may grow by its second-order drift (0.1 mm)."""
    m = wmodel
    lo, hi = m.arm_limits("arm_right")
    q0 = [float(lo[0]) + 0.0005, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0]
    r = Rig(wmodel, settings=IkSettings(limit_mode=mode), q0=q0)
    T0 = r.tcp("arm_right")
    J = m.jacobian(m.config((0, 0, 0), {"arm_right": np.array(q0)}), "arm_right")[:3, m.arm_v["arm_right"]]
    push = -J[:, 0] / np.linalg.norm(J[:, 0])                  # the direction J1 would move the hand past its limit
    goal = {"arm_right": (T0.translation + 0.04 * push + [0.0, 0.0, 0.02], T0.rotation), "arm_left": None}
    gap = [np.linalg.norm(goal["arm_right"][0] - T0.translation)]
    side = []
    for _ in range(150):
        before = r.tcp("arm_right").translation
        r.step(goal)
        d, e = r.tcp("arm_right").translation - before, goal["arm_right"][0] - before
        if np.linalg.norm(e) > 1e-3:
            side.append(float(np.linalg.norm(d - (d @ e) / (e @ e) * e)))   # off the straight line this tick
        gap.append(np.linalg.norm(goal["arm_right"][0] - r.tcp("arm_right").translation))
        assert r.q["arm_right"][0] >= lo[0] - 1e-9
    gap = np.array(gap)
    assert np.all(np.diff(gap) <= (1e-6 if mode == "hold" else 1e-4)), np.diff(gap).max()   # never away from it
    assert gap[-1] < 0.002, gap[-1]                                  # the other six reach it
    assert max(side) < 1.5e-3, max(side)                              # each tick within the tube (1 mm) sideways
    #                                         (1.49 mm with max_iterations 5; 1.51 with 2, 2026-12-07)
    print(f"\nheld J1: gap {gap[0]*1e3:.0f} -> {gap[-1]*1e3:.1f} mm, sideways per tick max {max(side)*1e3:.2f} mm")


def test_out_of_reach_the_hand_slides_along_the_boundary(wmodel):
    """A target 0.5 m beyond reach (shoulder to TCP) plus a sideways component that moves: the hand never freezes
    (straight-or-stop froze it: the 6D step was infeasible on every tick); it goes out to the boundary, slides
    sideways as the target does, the commanded steps stay within the speed caps and no joint crosses its range."""
    m = wmodel
    lo, hi = m.arm_limits("arm_right")
    r = Rig(wmodel)
    vm = r.ctl.caps["arm_right"][0]
    T0 = r.tcp("arm_right")
    q_full = m.config((0, 0, 0), r.q)
    m.update(q_full)
    sh = np.array(m.data.oMi[m.shoulder["arm_right"]].translation)
    u = (T0.translation - sh) / np.linalg.norm(T0.translation - sh)
    side = np.cross(u, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    far = sh + (m.reach["arm_right"] + 0.5) * u
    lat, dist, moved, sdq, sres = [], [], [], [], []
    for k in range(400):
        t = k * 0.01
        y = 0.15 * min(max(t - 2.0, 0.0), 1.0)                     # 2 s out, then 15 cm sideways over 1 s
        vy = 0.15 if 2.0 <= t < 3.0 else 0.0
        before = r.tcp("arm_right").translation
        o = r.step({"arm_right": (far + y * side, T0.rotation, np.r_[vy * side, 0, 0, 0], 1, 0.0), "arm_left": None})
        p = r.tcp("arm_right").translation
        moved.append(np.linalg.norm(p - before))
        sdq.append(o.diag["step"]["arm_right"]["dq"])
        sres.append(o.diag["step"]["arm_right"]["residual"] / max(o.diag["step"]["arm_right"]["lambda"]
                                                                   * o.diag["step"]["arm_right"]["gap"], 1e-12))
        lat.append(float((p - sh) @ side))
        dist.append(np.linalg.norm(p - sh))
        assert np.all(r.q["arm_right"] >= lo - 1e-9) and np.all(r.q["arm_right"] <= hi + 1e-9)
        assert np.all(np.abs(o.dq["arm_right"]) <= vm * 0.01 * (1 + 1e-9))
    assert dist[199] > 0.9 * m.reach["arm_right"], (dist[199], m.reach["arm_right"])   # out at the boundary
    assert sum(np.array(moved[:50]) > 1e-4) > 40                     # never frozen on the way out
    slid = lat[-1] - lat[199]
    # the closest reachable point turns with the shoulder-to-target direction: ~ dist sin(atan(0.15 / |far - sh|))
    best = dist[-1] * math.sin(math.atan2(0.15, np.linalg.norm(far - sh)))
    assert slid > 0.8 * best, (slid, best)                            # follows the sideways motion
    print(f"\nout of reach: shoulder->hand {dist[199]:.3f} m (reach {m.reach['arm_right']:.3f}), slid "
          f"{slid*1e3:.0f} mm (the boundary's {best*1e3:.0f} of the target's 150); stepped solve: max |dq| "
          f"{max(sdq):.3f} rad, residual > 10 % of the step on {sum(np.array(sres) > 0.1)} of 400 ticks")


def test_stepped_solve_stays_local(wmodel):
    """No restart in the stepped solve: a target out of reach (the full solve restarts from rest on its ticks with a
    joint on its range) and one swinging across the workspace: the command never jumps (every tick within the speed
    caps x dt) and the stepped solve's own joint step stays near the joint-speed scale (no branch flip)."""
    m = wmodel
    r = Rig(wmodel)
    vm = r.ctl.caps["arm_right"][0]
    T0 = r.tcp("arm_right")
    worst_dq, worst_cmd, restarts = 0.0, 0.0, 0
    for k in range(300):
        t = k * 0.01
        off = np.array([0.6 * math.sin(2 * math.pi * 0.5 * t), 0.4 * math.sin(2 * math.pi * 0.3 * t), 0.2])
        R = pin.exp3(np.array([0.0, 1.2 * math.sin(2 * math.pi * 0.4 * t), 0.0])) @ T0.rotation
        q_prev = r.q["arm_right"].copy()
        o = r.step({"arm_right": (T0.translation + off, R), "arm_left": None})
        restarts += o.diag["ik"]["arm_right"]["restarted"]
        worst_dq = max(worst_dq, o.diag["step"]["arm_right"]["dq"])
        worst_cmd = max(worst_cmd, float(np.max(np.abs(r.q["arm_right"] - q_prev) / (vm * 0.01))))
    assert worst_cmd <= 1 + 1e-9, worst_cmd
    assert worst_dq < MAX_STEP, worst_dq     # never a restart-sized jump (measured 0.56 rad near the boundary)
    print(f"\nlocal: full-solve restarts {restarts}, stepped solve max |dq| {worst_dq:.3f} rad, command "
          f"{worst_cmd:.2f} x the speed caps")


def test_rot_weight_metric():
    """The anvil preset is Anvil's metric (m:rad 1:1, residuals 1 mm and 0.01 rad apart); the default is the
    fingertip length |tcp| with one weighted residual."""
    a = IkSettings().updated({"preset": "anvil"})
    assert (a.rot_weight, a.residual_rad) == (1.0, 0.01)
    d = IkSettings()
    assert (d.rot_weight, d.residual_rad, d.step_ik_iters) == (None, None, 5)
    for bad in ({"rot_weight": 0}, {"rot_weight": -1}, {"rot_weight": float("nan")}, {"rot_weight": "x"},
                {"residual_rad": 0}, {"step_ik_iters": 0}):
        with pytest.raises(ValueError):
            d.updated(bad)
    assert d.updated({"rot_weight": ""}).rot_weight is None and d.updated({"rot_weight": "0.5"}).rot_weight == 0.5


def _anvil_reference_solve(m, base, arms, ee, p, R, rest, d=4e-4, g=0.0, n_it=50, res_m=0.001, res_rad=0.01):
    """Anvil's solve as reproduced before rot_weight (control.py at 4ae9ebc), frozen: m and rad 1:1."""
    from robot_utils.nodes.ik_teleop.control import FAR, LEAN_TOL, MAX_STEP, _damped_pinv, _fk, _pose_error
    lo, hi = m.arm_limits(ee)
    others = {k: v for k, v in arms.items() if k != ee}

    def step(qa):
        n = len(qa)
        q = m.config(base, {**others, ee: qa})
        _fk(m, q, ee)
        ep, er = _pose_error(m.data.oMf[m.tcp[ee]], p, R)
        e = np.concatenate([ep, er])
        big = float(np.max(np.abs(ep)))
        if big > FAR:
            e = e * (FAR / big)
        J = m.jacobian(q, ee)[:, m.arm_v[ee]]
        lam2 = d + float(e @ e)
        free, dq = np.ones(n, bool), np.zeros(n)
        for _ in range(n + 1):
            dq[free] = _damped_pinv(J[:, free], lam2) @ (e - J[:, ~free] @ dq[~free])
            x = qa + dq
            viol = np.where(free, np.maximum(x - hi, lo - x), -np.inf)
            if not (viol > 0).any():
                break
            k = int(np.argmax(viol))
            dq[k] = float(np.clip(x[k], lo[k], hi[k])) - qa[k]
            free[k] = False
            if not free.any():
                break
        if g > 0:
            r_ = g * (rest - qa - dq)
            x = qa + dq
            fixed = np.zeros(n, bool)
            ln = np.zeros(n)
            for _ in range(n + 1):
                fr = ~fixed
                ln = np.zeros(n)
                if fr.any():
                    Jf = J[:, fr]
                    ln[fr] = (np.eye(int(fr.sum())) - np.linalg.pinv(Jf) @ Jf) @ r_[fr]
                push = fr & (((x >= hi) & (ln > LEAN_TOL)) | ((x <= lo) & (ln < -LEAN_TOL)))
                if not push.any():
                    break
                fixed |= push
            beta = 1.0
            for i in range(n):
                if ln[i] > 0 and x[i] + ln[i] > hi[i] + LEAN_TOL:
                    beta = min(beta, (hi[i] - x[i]) / ln[i])
                if ln[i] < 0 and x[i] + ln[i] < lo[i] - LEAN_TOL:
                    beta = min(beta, (lo[i] - x[i]) / ln[i])
            dq = dq + max(beta, 0.0) * ln
        b = float(np.max(np.abs(dq)))
        if b > MAX_STEP:
            dq = dq * (MAX_STEP / b)
        return np.clip(qa + dq, lo, hi)

    def errors(qa):
        _fk(m, m.config(base, {**others, ee: qa}), ee)
        ep, er = _pose_error(m.data.oMf[m.tcp[ee]], p, R)
        return float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def run(seed):
        qa, it = np.clip(np.asarray(seed, float), lo, hi), 0
        em, ea = errors(qa)
        while it < n_it and not (em <= res_m and ea <= res_rad):
            qa = step(qa)
            it += 1
            em, ea = errors(qa)
        return qa, it, em <= res_m and ea <= res_rad

    qa, it, ok = run(arms[ee])
    if not ok and np.any((qa <= lo) | (qa >= hi)):
        q2, it2, ok2 = run(np.clip(rest, lo, hi))
        if ok2:
            return q2, it + it2, True
        it += it2
    return qa, it, ok


@pytest.mark.parametrize("lean", [False, True])
def test_anvil_preset_solve_is_anvils_exactly(wmodel, lean):
    """rot_weight 1 with Anvil's two residuals: solve_ik is the frozen replica bit for bit (random targets near and
    far, some out of reach, leaning or not)."""
    m = wmodel
    s = IkSettings().updated({"preset": "anvil"})
    rng = np.random.default_rng(3)
    lo, hi = m.arm_limits("arm_left")
    rest = np.radians([0, -10, 0, 90, 0, 0, 0])
    for _ in range(60):
        q = {e: lo + rng.random(7) * (hi - lo) for e in m.ees}
        T = m.fk(m.config((0, 0, 0), {**q, "arm_left": lo + rng.random(7) * (hi - lo)}), "arm_left")
        p = T.translation + rng.normal(0, 0.05, 3) * rng.choice([1, 10])
        R = pin.exp3(rng.normal(0, 0.3, 3)) @ T.rotation
        r = solve_ik(m, (0, 0, 0), q, "arm_left", p, R, s, rest, lean=lean)
        qr, itr, okr = _anvil_reference_solve(m, (0, 0, 0), q, "arm_left", p, R, rest,
                                              g=s.rest_gain if lean else 0.0)
        assert np.array_equal(r.q, qr) and r.iterations == itr and r.converged == okr


def test_default_rot_weight_is_the_fingertip_length(wmodel):
    m = wmodel
    w = rot_weight(IkSettings(), m, "arm_right")
    assert abs(w - float(np.linalg.norm(m.ees["arm_right"].tcp))) < 1e-12 and abs(w - 0.2026) < 1e-3
    q = {e: np.array(POSTURE) for e in m.ees}
    T = m.fk(m.config((0, 0, 0), q), "arm_right")
    p, R = T.translation + [0.05, -0.04, 0.06], pin.exp3(np.array([0.2, -0.1, 0.15])) @ T.rotation
    a = solve_ik(m, (0, 0, 0), q, "arm_right", p, R, IkSettings(max_iterations=10), np.zeros(7))
    b = solve_ik(m, (0, 0, 0), q, "arm_right", p, R, IkSettings(max_iterations=10, rot_weight=w), np.zeros(7))
    assert np.array_equal(a.q, b.q) and a.converged
    assert math.hypot(a.residual_m, w * a.residual_rad) <= IkSettings().residual_m       # the weighted residual


def test_step_limiter_gap_halves_per_half_life(wmodel):
    """A small still offset (no limit binds): the hand's gap (TCP to target) halves every gap_half_life."""
    hl = 0.1
    r = Rig(wmodel, IkSettings(gap_half_life=hl, floor=1e-6))      # the exponential alone (no floor-walk boost)
    T0 = r.tcp("arm_right")
    goal = {"arm_right": (T0.translation + [0.0, 0.004, 0.0], T0.rotation), "arm_left": None}
    gap = []
    for _ in range(40):
        r.step(goal)
        gap.append(np.linalg.norm(r.tcp("arm_right").translation - goal["arm_right"][0]))
    k = int(round(hl / 0.01))
    assert abs(gap[5 + k] / gap[5] - 0.5) < 0.06, gap[5 + k] / gap[5]


def test_step_limiter_speed_ups_within_the_arms_acceleration(wmodel):
    r, q, sol, steps = _step_run(wmodel, lambda t: (np.array([0.15, 0, 0]), np.zeros(3)), ticks=60)
    a = r.ctl.caps["arm_right"][1]
    mag = np.abs(steps)
    grow = np.diff(mag, axis=0)
    assert np.all(grow <= a * 1e-4 * (1 + 1e-6) + 1e-12), (grow.max(0), a * 1e-4)


def test_step_limiter_tracks_a_moving_hand_and_catches_up(wmodel):
    """Steady 0.2 m/s: the command keeps pace (the twist carries it, the gap stays small); a 12 cm jump then still:
    closed within 1 s, no floor crawl."""
    def path(t):
        return np.array([0.0, 0.2 * min(t, 0.4), 0.0]), np.array([0.0, 0.2 if t < 0.4 else 0.0, 0.0])   # 8 cm
    r = Rig(wmodel)
    T0 = r.tcp("arm_right")
    err = []
    for k in range(60):
        off, v = path(k * 0.01)
        r.step({"arm_right": (T0.translation + off, T0.rotation, np.r_[v, 0, 0, 0], 1, 0.0), "arm_left": None})
        err.append(np.linalg.norm(r.tcp("arm_right").translation - (T0.translation + off)))
    assert max(err[15:40]) < 0.004, max(err[15:40])                # the twist carries it: a few mm of lag
    jump = Rig(wmodel)
    T0 = jump.tcp("arm_right")
    goal = {"arm_right": (T0.translation + [0.0, -0.12, 0.0], T0.rotation), "arm_left": None}
    for k in range(100):
        jump.step(goal)
    assert np.linalg.norm(jump.tcp("arm_right").translation - goal["arm_right"][0]) < 0.003

def test_base_yaw_feedforward_floor(wmodel):
    r = Rig(wmodel, base_mode="hint", hints_extra={"target": {"heading": {"yaw": 0.0, "omega": 0.03, "frame": "world"}}})
    for _ in range(30):
        out = r.step({})
    assert abs(out.base_twist[2]) < 1e-9                      # head yaw jitter: nothing
    r = Rig(wmodel, base_mode="hint", hints_extra={"target": {"heading": {"yaw": 0.0, "omega": 0.3, "frame": "world"}}})
    for _ in range(30):
        out = r.step({})
    assert out.base_twist[2] > 0.1                            # a real turn passes


def test_velocity_feedforward_is_the_hand_twist_through_the_jacobian(wmodel):
    """The velocity reference is the operator's hand twist mapped to the joints, not the position steps' rate: zero
    for a still hand however the command moves; for a hand at 0.15 m/s, the TCP velocity it implies is that twist
    (2026-12-04: the step / dt version shook the arm)."""
    r = Rig(wmodel)
    T0 = r.tcp("arm_right")
    goal = {"arm_right": (T0.translation + [0.03, 0, 0], T0.rotation), "arm_left": None}    # a still, offset hand
    for _ in range(20):
        out = r.step(goal)
        assert np.allclose(out.qd["arm_right"], 0.0)          # the walk moves the command; no feedforward
    r = Rig(wmodel, IkSettings(ff_mid=0.0))                  # the full feedforward (no speed fade)
    tw = np.array([0.0, 0.15, 0.0, 0.0, 0.0, 0.0])
    for k in range(30):
        out = r.step({"arm_right": (T0.translation + np.array([0, 0.15 * k * 0.01, 0]), T0.rotation, tw, 1, 0.0),
                      "arm_left": None})
    m = wmodel
    J = m.jacobian(m.config(tuple(r.base), r.q), "arm_right")[:, m.arm_v["arm_right"]]
    v = J @ out.qd["arm_right"]
    assert np.linalg.norm(v[:3] - tw[:3]) < 0.01 and np.linalg.norm(v[3:]) < 0.02, v


def test_feedforward_fades_in_with_hand_speed():
    """The feedforward share: exactly 0 for a still hand, half at ff_mid, near full well above it, monotone; ff_mid 0
    is always full (the owner, 2026-12-04: fine manipulation wants none, fast moves all)."""
    assert ff_scale(0.0, 0.10, 0.03) == 0.0
    assert abs(ff_scale(0.10, 0.10, 0.03) - 0.5) < 0.02
    assert ff_scale(0.25, 0.10, 0.03) > 0.99 and ff_scale(0.03, 0.10, 0.03) < 0.1
    v = np.linspace(0, 0.5, 51)
    assert np.all(np.diff([ff_scale(x, 0.10, 0.03) for x in v]) >= 0)
    assert ff_scale(0.0, 0.0, 0.03) == 1.0


def test_slow_hand_gets_little_feedforward_fast_hand_full(wmodel):
    T0 = None
    out = {}
    for speed in (0.02, 0.4):
        r = Rig(wmodel)
        T0 = r.tcp("arm_right")
        tw = np.array([0.0, speed, 0.0, 0.0, 0.0, 0.0])
        for k in range(20):
            o = r.step({"arm_right": (T0.translation + np.array([0, speed * k * 0.01, 0]), T0.rotation, tw, 1, 0.0),
                        "arm_left": None})
        J = wmodel.jacobian(wmodel.config(tuple(r.base), r.q), "arm_right")[:, wmodel.arm_v["arm_right"]]
        out[speed] = float(np.linalg.norm((J @ o.qd["arm_right"])[:3])) / speed
    assert out[0.02] < 0.05 and out[0.4] > 0.95, out


def test_wrist_turn_counts_by_fingertip_speed(wmodel):
    """A pure wrist turn (the TCP is the wrist centre: v = 0) at 1 rad/s moves the fingertips 0.2026 m out at ~0.2 m/s:
    well above ff_mid, so the feedforward is (nearly) full; at 0.1 rad/s the tips move 2 cm/s: almost none."""
    out = {}
    for w in (0.1, 1.0):
        r = Rig(wmodel)
        T0 = r.tcp("arm_right")
        tw = np.array([0.0, 0.0, 0.0, 0.0, 0.0, w])
        o = r.step({"arm_right": (T0.translation, T0.rotation, tw, 1, 0.0), "arm_left": None})
        out[w] = o.diag["ff_scale"]["arm_right"]
    assert out[0.1] < 0.1 and out[1.0] > 0.9, out


def test_step_limiter_crosses_small_gaps_at_once(wmodel):
    """Anvil's floor walk added to the step: a gap within floor dt of joint-origin motion is crossed as fast as the
    speed-up limit allows from rest (the exponential alone takes several half-lives); a larger one closes at least at
    the floor speed."""
    def ticks_to_close(floor, off):
        r = Rig(wmodel, IkSettings(floor=floor, residual_m=1e-6, residual_rad=1e-6))   # a sub-mm move is solved
        T0 = r.tcp("arm_right")
        goal = {"arm_right": (T0.translation + off, T0.rotation), "arm_left": None}
        for k in range(200):
            r.step(goal)
            if np.linalg.norm(r.tcp("arm_right").translation - goal["arm_right"][0]) < 2e-5:
                return k + 1
        return 200
    small = np.array([0.0, 0.0005, 0.0])
    assert ticks_to_close(0.09, small) <= 6 and ticks_to_close(1e-6, small) > 20    # from rest: the speed-up limit
    big = np.array([0.0, 0.03, 0.0])
    assert ticks_to_close(0.09, big) < ticks_to_close(1e-6, big)


def test_wrist_exempt_from_the_speed_up_limit(wmodel):
    """walk_acc_free: those joints' steps are bounded by their speed caps only; the others still by the speed-up limit
    from their measured velocity (the wrist J5-J7 here; the default is every joint, the owner's 2026-12-05 setting)."""
    r = Rig(wmodel, settings=IkSettings(walk_acc_free=(5, 6, 7)))
    r.ctl.caps["arm_right"] = (r.ctl.caps["arm_right"][0], np.array([40.0, 40.0, 40.0, 40.0, 20.0, 20.0, 20.0]))   # finite caps (arm_type.yaml may run unlimited)
    from robot_utils.nodes.wbc.controller import EEState
    e = EEState(np.array(POSTURE), np.zeros(7), None, None, None, q_meas=np.array(POSTURE), qd_meas=np.zeros(7))
    dq = np.full(7, 0.02)                                     # 2 rad/s on every joint, from rest
    s_all = r.ctl._uniform_scale("arm_right", e, np.array(POSTURE), dq, 0.01)
    r.ctl.ik = r.ctl.ik.updated({"walk_acc_free": []})
    s_none = r.ctl._uniform_scale("arm_right", e, np.array(POSTURE), dq, 0.01)
    a = r.ctl.caps["arm_right"][1]
    assert abs(s_none - min(a) * 1e-4 / 0.02) < 1e-9          # bound by the slowest speed-up
    assert abs(s_all - min(a[:4]) * 1e-4 / 0.02) < 1e-9       # the wrist no longer binds; J1-J4 do


def test_pull_headroom_is_exact(wmodel):
    """The elbow's pull in the hand's headroom (``_headroom``): the largest k in [0, 1] with dq + k dqn within every
    joint's limits, computed directly: feasible, maximal, and at most 2^-12 of dqn past the old 12-step bisection,
    across signs, speed-up-limited and free joints, lead windows, hold and smooth."""
    from robot_utils.nodes.wbc.controller import EEState
    r = Rig(wmodel)
    ctl, name = r.ctl, "arm_right"
    ctl.caps[name] = (ctl.caps[name][0], np.array([40.0, 40.0, 40.0, 40.0, 20.0, 20.0, 20.0]))
    lo, hi = wmodel.arm_limits(name)
    rng = np.random.default_rng(7)
    dt, base = 0.01, ctl.ik
    bounded = 0
    for i in range(600):
        ctl.ik = base.updated({"limit_mode": ["hold", "smooth"][i % 2],
                               "walk_acc_scale": [0.0, 0.3, 1.0][i % 3],
                               "walk_acc_free": sorted(rng.choice(7, rng.integers(0, 8), replace=False) + 1)})
        q = lo + (hi - lo) * rng.uniform(0.0, 1.0, 7)
        q = np.where(rng.uniform(size=7) < 0.1, hi, np.where(rng.uniform(size=7) < 0.1, lo, q))   # some on a range
        qm = None if i % 7 == 0 else q + rng.normal(0, 0.15, 7)
        qd = None if i % 5 == 0 else rng.normal(0, 2.0, 7)
        e = EEState(q.copy(), np.zeros(7), None, None, None, q_meas=qm, qd_meas=qd)
        dqh = rng.normal(0, 0.02, 7) * (rng.uniform(size=7) < 0.8)
        dqn = rng.normal(0, 0.02, 7) * (rng.uniform(size=7) < 0.8)
        lims = ctl._step_limits(name, e, q, dt)
        dq = ctl._uniform_scale(name, e, q, dqh, dt, lims) * dqh
        assert ctl._uniform_scale(name, e, q, dqh, dt) == ctl._uniform_scale(name, e, q, dqh, dt, lims)
        k = ctl._headroom(dq, dqn, lims)
        us = lambda kk: ctl._uniform_scale(name, e, q, dq + kk * dqn, dt)
        assert 0.0 <= k <= 1.0
        assert us(k) >= 1.0 - 1e-12, (i, k, us(k))                                     # feasible
        assert k == 1.0 or us(k + 1e-6) < 1.0, (i, k)                                  # maximal
        kn, kl, kh = 1.0, 0.0, 1.0                                                     # the old bisection
        if us(1.0) < 1.0:
            for _ in range(12):
                kn = 0.5 * (kl + kh)
                if us(kn) >= 1.0:
                    kl = kn
                else:
                    kh = kn
            kn = kl
        assert kn - 1e-12 <= k, (i, k, kn)
        if us(0.0) >= 1.0:      # else dq sits a rounding past a limit dqn backs off from: the bisection returned 0
            assert k <= kn + 2.0 ** -12 + 1e-12, (i, k, kn)
        bounded += k < 1.0
    assert bounded > 100                                      # the headroom binds in a good share of the cases


def test_stepped_solve_stays_in_its_tube(wmodel):
    """The stepped solve's result lies within step_tube of the straight segment from the command to the stepped pose
    (the weighted metric: rotation through rot_weight, roll included), in large swings with rotation and partly out
    of reach, where the unconstrained local minimum landed up to 3 cm off it."""
    import pinocchio as _pin
    from robot_utils.nodes.ik_teleop.control import rot_weight, solve_step
    m = wmodel
    s = IkSettings()
    w = rot_weight(s, m, "arm_right")
    wv = np.array([1, 1, 1, w, w, w], float)
    rng = np.random.default_rng(3)
    q = np.array(POSTURE)
    worst = 0.0
    for k in range(120):
        arms = {"arm_left": np.array(POSTURE), "arm_right": q}
        T = m.fk(m.config((0, 0, 0), arms), "arm_right")
        p0, R0 = np.array(T.translation), np.array(T.rotation)
        step = np.r_[rng.normal(0, 0.03, 3), rng.normal(0, 0.15, 3)]       # cm-scale moves, ~9 deg turns
        p, R = p0 + step[:3], _pin.exp3(step[3:]) @ R0
        st = solve_step(m, (0, 0, 0), arms, "arm_right", p, R, s, float(np.linalg.norm(wv * step)), p0, R0)
        T1 = m.fk(m.config((0, 0, 0), {**arms, "arm_right": st.q}), "arm_right")
        dev = wv * np.r_[np.array(T1.translation) - p0, _pin.log3(np.array(T1.rotation) @ R0.T)]
        u = wv * step / np.linalg.norm(wv * step)
        worst = max(worst, float(np.linalg.norm(dev - (dev @ u) * u)))
        q = st.q
    assert worst <= 1.5 * s.step_tube, worst


@pytest.mark.parametrize("j,side", [(0, 1), (0, -1), (1, -1), (5, -1)])
def test_smooth_joint_ranges_no_chatter(wmodel, j, side):
    """limit_mode smooth: the hand driven at 5 cm/s in the direction joint j moves it toward its range, from 0.12 rad
    away, for 3 s (J1+ ends out of reach). The joints ease off continuously: no joint reverses direction tick to tick
    by more than 0.2 mrad, no tick-to-tick change above 2 mrad, no range crossed. (Hold, J1+: ~300 such reversals
    and 93 mrad per tick², the 2026-12-05 instability near a range.)"""
    m = wmodel
    lo, hi = m.arm_limits("arm_right")
    q0 = [0.0, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0]
    q0[j] = (lo[j] + 0.12) if side < 0 else (hi[j] - 0.12)
    r = Rig(wmodel, settings=IkSettings(limit_mode="smooth"), q0=q0)
    T0 = r.tcp("arm_right")
    J = m.jacobian(m.config((0, 0, 0), {"arm_right": np.array(q0)}), "arm_right")[:3, m.arm_v["arm_right"]]
    push = side * J[:, j] / np.linalg.norm(J[:, j])
    qs = []
    for k in range(int(3.0 / r.cfg.dt)):
        r.step({"arm_right": (T0.translation + push * 0.05 * k * r.cfg.dt, T0.rotation, np.r_[push * 0.05, 0, 0, 0]),
                "arm_left": None})
        qs.append(r.q["arm_right"].copy())
        assert np.all(r.q["arm_right"] >= lo - 1e-9) and np.all(r.q["arm_right"] <= hi + 1e-9)
    dq = np.diff(np.array(qs), axis=0)
    rev = (np.sign(dq[1:]) * np.sign(dq[:-1]) < 0) & (np.abs(dq[1:]) > 2e-4) & (np.abs(dq[:-1]) > 2e-4)
    # max_iterations 5 (2026-12-10): no reversal (10 gave <= 1; 2 gave up to 4, the elbow reference a few ticks late
    # near the range). The instability this guards against: the docstring's ~300 reversals
    assert rev.sum() <= 1, rev.sum(0)
    assert np.abs(np.diff(dq, axis=0)).max() < 2e-3             # 1.29 mrad with max_iterations 5 (2.28 with 2)


def test_command_never_outruns_a_lagging_arm_past_the_resync(wmodel):
    """A wrist that follows late (first order 60 ms, at most 3 rad/s) and a target needing a fast 90 deg wrist turn:
    the command stays within the lead bound (lead_torque / kp) of the latest reading (2026-12-05: the extrapolated
    lead window let it run 0.4 rad ahead, the node resynced every ~65 ms: a 15 Hz sawtooth), and the hand still gets
    there."""
    r = Rig(wmodel, lag=(0.06, 3.0))
    T0 = r.tcp("arm_right")
    R = pin.exp3(np.array([0.0, 0.0, math.pi / 2])) @ T0.rotation
    goal = {"arm_right": (T0.translation, R), "arm_left": None}
    lead = r.ctl.lead("arm_right")
    worst = 0.0
    for _ in range(300):
        r.step(goal)
        worst = max(worst, float(np.max(np.abs(r.q["arm_right"] - r.qm["arm_right"]) / lead)))
    assert worst <= 1.0 + 1e-6, worst
    T = r.tcp("arm_right")
    assert np.linalg.norm(pin.log3(R @ T.rotation.T)) < math.radians(2)


def test_feedforward_fade_counts_every_rotation_axis_alike(wmodel):
    """The fade's speed is |v| + |w| |tcp| (a sphere of fingertip radius around the wrist centre): a 1 rad/s roll
    about the gripper's own axis gets the same (full) feedforward as a 1 rad/s turn about a cross axis (the tip
    point's own speed counted the roll as still), and a hand moving while turning adds both."""
    T0 = Rig(wmodel).tcp("arm_right")
    tcp = np.asarray(wmodel.ees["arm_right"].tcp, float)
    axis = T0.rotation @ (-tcp / np.linalg.norm(tcp))
    cross = np.cross(axis, [0.0, 0.0, 1.0])
    cross /= np.linalg.norm(cross)
    out = {}
    for name, tw in (("roll", np.r_[0, 0, 0, axis]), ("cross", np.r_[0, 0, 0, cross]),
                     ("both", np.r_[0.06 * cross, 0.2 * axis])):
        r = Rig(wmodel)
        o = r.step({"arm_right": (T0.translation, T0.rotation, tw, 1, 0.0), "arm_left": None})
        out[name] = o.diag["ff_scale"]["arm_right"]
    assert out["roll"] > 0.9 and abs(out["roll"] - out["cross"]) < 1e-9, out
    assert 0.4 < out["both"] < 0.6, out              # 0.06 + 0.2 x 0.2026 = 0.10 m/s: about half (ff_mid)


def _replay(m, settings, far, ticks=400, lag=None, rig=None):
    """The controller in the Rig on a moving target (out of reach by ``far`` m along x): every tick's output. ``lag``:
    the Rig's lagging arm (the lead window binds); ``rig``: that Rig instead of a new one."""
    r = rig or Rig(m, settings, q0=[0.1, 0.2, 0.0, 1.2, 0.1, 0.2, 0.0], lag=lag)
    T0 = {e: r.tcp(e) for e in m.ees}
    outs = []
    for _ in range(ticks):
        t = r.t
        goal = {}
        for i, e in enumerate(m.ees):
            d = np.array([0.08 * math.sin(2 * t + i) + far, 0.06 * math.sin(1.3 * t), 0.05 * math.cos(1.7 * t)])
            v = np.array([0.16 * math.cos(2 * t + i), 0.078 * math.cos(1.3 * t), -0.085 * math.sin(1.7 * t), 0, 0, 0.1])
            goal[e] = (T0[e].translation + d, pin.exp3(np.array([0, 0, 0.1 * math.sin(t)])) @ T0[e].rotation, v)
        o = r.step(goal)
        outs.append(np.concatenate([np.concatenate([o.dq[e], o.qd[e]]) for e in m.ees] + [o.base_twist]))
    return np.array(outs)


@pytest.mark.parametrize("over", [{}, {"limit_mode": "hold", "walk": "anvil"}, {"elbow_mode": "humanlike"},
                                  {"preset": "anvil"}])
@pytest.mark.parametrize("far", [0.0, 0.5])
def test_numpy_stand_ins_are_bit_identical(wmodel, monkeypatch, over, far):
    """control.py's _clip / _norm / _allclose and WbcModel.config's neutral template (CPU, 2026-12-07) give the
    controller's outputs bit for bit as np.clip / np.linalg.norm / np.allclose / pin.neutral did, over a replay (in
    reach and out of it, each limit mode and walk, both elbow modes)."""
    from robot_utils.nodes.ik_teleop import control
    from robot_utils.nodes.wbc.model import WbcModel
    _pure_path(monkeypatch)                     # the stand-ins are the pure path's (the compiled core has its own)
    s = IkSettings().updated({"max_iterations": 10, **over})
    fast = _replay(wmodel, s, far)
    monkeypatch.setattr(control, "_clip", np.clip)
    monkeypatch.setattr(control, "_norm", lambda v: float(np.linalg.norm(v)))
    monkeypatch.setattr(control, "_allclose", lambda a, b, atol: np.allclose(a, b, atol=atol))
    orig_config = WbcModel.config

    def config(self, base, arms):
        q = orig_config(self, base, arms)
        q0 = pin.neutral(self.model)
        assert np.array_equal(q0, self._neutral)
        return q
    monkeypatch.setattr(WbcModel, "config", config)
    ref = _replay(wmodel, s, far)
    assert np.isfinite(ref).all() and np.array_equal(fast, ref, equal_nan=True)


def test_stand_ins_match_numpy_on_edge_values():
    from robot_utils.nodes.ik_teleop.control import _allclose, _clip, _norm
    rng = np.random.default_rng(1)
    for _ in range(200):
        x, lo, hi = rng.normal(size=7), rng.normal(size=7) - 1, rng.normal(size=7) + 1
        assert np.array_equal(_clip(x, lo, hi), np.clip(x, lo, hi))
        assert _norm(x) == float(np.linalg.norm(x)) and _norm(x[:3]) == float(np.linalg.norm(x[:3]))
        y = x + rng.normal(size=7) * 10.0 ** rng.integers(-16, -8)
        assert _allclose(x, y, 1e-12) == np.allclose(x, y, atol=1e-12)
    assert _norm((0.1, -0.2, 0.05)) == float(np.linalg.norm((0.1, -0.2, 0.05)))
    a = np.array([1.0, np.inf, np.nan])
    for b in (np.array([1.0, np.inf, np.nan]), np.array([1.0, np.inf, 0.0]), np.array([1.0, -np.inf, 2.0])):
        assert _allclose(a, b, 1e-12) == np.allclose(a, b, atol=1e-12)
    assert np.isnan(_clip(np.array([np.nan]), 0.0, 1.0)[0]) and np.isnan(np.clip(np.array([np.nan]), 0.0, 1.0)[0])
    assert float(_clip(1.7, -1.0, 1.0)) == float(np.clip(1.7, -1.0, 1.0))


# -- the compiled core (nbcore: numba, optional) ------------------------------------------------------------------


def _pure_path(monkeypatch):
    """Controllers built from here on run the pure path (as without numba)."""
    from robot_utils.nodes.ik_teleop import control
    monkeypatch.setattr(control, "load_core", lambda: control.Core(None, {"core": "numpy", "why": "the test"}))


@pytest.mark.parametrize("over", [{}, {"max_iterations": 10, "step_ik_iters": 8}, {"elbow_mode": "humanlike"},
                                  {"limit_mode": "hold", "walk": "anvil"}, {"preset": "anvil"},
                                  {"rot_weight": 1.0, "walk_acc_scale": 0, "limit_damping": 4, "step_tube": 0.003}])
@pytest.mark.parametrize("far, lag", [(0.0, None), (0.5, None), (0.15, (0.05, 2.0))])
def test_compiled_core_is_bit_identical(wmodel, monkeypatch, over, far, lag):
    """numba's core (nbcore) gives the controller's outputs bit for bit as the pure path, over replays on moving
    targets in reach, out of it, and at its edge with a lagging arm (the lead window binds), each limit mode, walk,
    elbow mode and some settings (ints where floats go: no new types); no kernel failed (the pure path's fallback)
    and none compiled in a tick (each was compiled or loaded at construction)."""
    pytest.importorskip("numba")
    from robot_utils.nodes.ik_teleop import control
    s = IkSettings().updated(over)
    r = Rig(wmodel, s, q0=[0.1, 0.2, 0.0, 1.2, 0.1, 0.2, 0.0], lag=lag)
    assert r.ctl.info["core"] == "numba", r.ctl.info
    ks = r.ctl.core.k.KERNELS
    sigs = [list(k.signatures) for k in ks]
    fast = _replay(wmodel, s, far, rig=r)
    assert r.ctl.info["fallbacks"] == 0, r.ctl.info
    assert [list(k.signatures) for k in ks] == sigs
    _pure_path(monkeypatch)
    ref = _replay(wmodel, s, far, lag=lag)
    assert control.load_core().k is None
    assert np.isfinite(ref).all() and np.array_equal(fast, ref)


def test_compiled_solves_are_the_pure_ones(wmodel):
    """solve_ik / solve_step with the core: the same IkResult as without, in and out of reach, near the joint ranges
    (random seeds over the whole range), with a lean (the pure path: not compiled) and without."""
    pytest.importorskip("numba")
    from robot_utils.nodes.ik_teleop.control import solve_step
    core = Rig(wmodel).ctl.core
    assert core.k is not None
    s = IkSettings()
    rng = np.random.default_rng(3)
    for _ in range(60):
        ee = str(rng.choice(list(wmodel.ees)))
        lo, hi = wmodel.arm_limits(ee)
        arms = {e: lo + rng.random(7) * (hi - lo) for e in wmodel.ees}
        base = tuple(rng.normal(size=3) * 0.3)
        T0 = wmodel.fk(wmodel.config(base, arms), ee)
        p0, R0 = np.array(T0.translation), np.array(T0.rotation)
        d = rng.normal(size=3)
        p = p0 + d * (rng.choice([0.01, 0.1, 0.8]) / np.linalg.norm(d))
        R = pin.exp3(rng.normal(size=3) * 0.5) @ R0
        for lean in (False, True):
            a = solve_ik(wmodel, base, arms, ee, p, R, s, np.zeros(7), lean=lean)
            b = solve_ik(wmodel, base, arms, ee, p, R, s, np.zeros(7), lean=lean, core=core)
            assert np.array_equal(a.q, b.q) and (a.iterations, a.converged, a.residual_m, a.residual_rad) == \
                (b.iterations, b.converged, b.residual_m, b.residual_rad)
        lam = rng.random()
        ps, Rs = p0 + lam * (p - p0), pin.exp3(lam * pin.log3(R @ R0.T)) @ R0
        a = solve_step(wmodel, base, arms, ee, ps, Rs, s, 0.05, p0, R0)
        b = solve_step(wmodel, base, arms, ee, ps, Rs, s, 0.05, p0, R0, core=core)
        assert np.array_equal(a.q, b.q) and (a.iterations, a.converged, a.residual_m, a.residual_rad, a.at_limit) == \
            (b.iterations, b.converged, b.residual_m, b.residual_rad, b.at_limit)
    assert core.info["fallbacks"] == 0


def test_without_numba_the_pure_path_runs(wmodel, monkeypatch):
    """numba missing: the controller runs the pure path and says so (/state controller_info)."""
    import sys
    monkeypatch.setitem(sys.modules, "numba", None)          # import numba: ImportError
    r = Rig(wmodel)
    assert r.ctl.info["core"] == "numpy" and "no numba" in r.ctl.info["why"]
    T0 = r.tcp("arm_right")
    for _ in range(5):
        r.step({"arm_right": (T0.translation + [0.05, 0, 0], T0.rotation), "arm_left": None})
    assert np.any(r.outs[-1].dq["arm_right"])


def test_a_core_that_differs_or_fails_is_turned_off(wmodel, monkeypatch):
    """The construction's check: a core whose results differ in the last bit, or a kernel that raises (numba's linalg
    without scipy), leaves the controller on the pure path with the reason."""
    pytest.importorskip("numba")
    from types import SimpleNamespace

    from robot_utils.nodes.ik_teleop import control, nbcore
    kern = {k: getattr(nbcore, k) for k in dir(nbcore) if not k.startswith("__")}

    def boom(*a):
        raise RuntimeError("scipy 0.16+ is required for linear algebra")
    for name, fake, why in (("stepped", lambda *a: nbcore.stepped(*a) * (1 + 1e-15), "not bit-identical"),
                            ("null_pull", boom, "a kernel failed: RuntimeError: scipy")):
        k = SimpleNamespace(**{**kern, name: fake})
        monkeypatch.setattr(control, "load_core", lambda k=k: control.Core(k, {"core": "numba", "fallbacks": 0}))
        info = Rig(wmodel).ctl.info
        assert info["core"] == "numpy" and why in info["why"], info


def test_a_kernel_failing_in_a_tick_falls_back_to_the_same_result(wmodel, monkeypatch):
    """A kernel raising in a tick (a type it was not compiled for): that step runs the pure path, the output is the
    same, ``fallbacks`` counts it."""
    pytest.importorskip("numba")
    from types import SimpleNamespace
    r = Rig(wmodel, q0=[0.1, 0.2, 0.0, 1.2, 0.1, 0.2, 0.0])
    k = r.ctl.core.k

    def boom(*a):
        raise TypeError("No matching definition for argument type(s)")
    r.ctl.core.k = SimpleNamespace(**{**{n: getattr(k, n) for n in dir(k) if not n.startswith("__")},
                                      "step_tail": boom, "stepped": boom})
    fast = _replay(wmodel, IkSettings(), 0.3, ticks=60, rig=r)
    assert r.ctl.info["fallbacks"] >= 60 and "No matching definition" in r.ctl.info["last_fallback"]
    _pure_path(monkeypatch)
    assert np.array_equal(fast, _replay(wmodel, IkSettings(), 0.3, ticks=60))
