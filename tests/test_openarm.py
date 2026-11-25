"""The OpenArm v2.0 bimanual robot (robots/openarm_bimanual.yaml, robots/openarm/): the vendored 7-DOF arms with the
reBot gripper, the profile's model, the sim's dynamic 7-joint arms, and the WBC's null-space posture (controller.py):
the human-like terms (wbc/humanlike.py: swivel model, effort, centering, the short-range arm-proximity term) and the
fixed nominal posture, all in the EE task's null space: the EE is unaffected, the elbow settles on the model's swivel
and returns after a push, the swivel is smooth as the hand moves, effort is lower than at the nominal posture, the
proximity term keeps the arms apart when they close in and is exactly dormant otherwise, joint limits hold."""
import functools
import math

import numpy as np
import pytest

from robot_utils import robots

pin = pytest.importorskip("pinocchio")
POSTURE = {"arm_left": [-0.108, -0.761, 0.606, 1.676, 0.843, -0.413, -0.831],
           "arm_right": [0.108, 0.761, -0.606, 1.676, -0.835, 0.422, 0.827]}


# -- the profile and the model ----------------------------------------------------------------------------------

def test_profile_arms_are_openarm_7dof_with_side_type_posture():
    p = robots.load("openarm_bimanual")
    left, right = p.arms
    assert (left.side, right.side) == ("left", "right") and left.type == right.type == "openarm_v2"
    assert left.dof == 7 and list(left.posture) == POSTURE["arm_left"] and not left.mirror
    assert left.urdf_path().endswith("openarm_v2_left_arm.urdf")          # OpenArm's own left model, not mirrored
    t = left.arm_type()
    assert t.dof == 7 and t.torque_max == (40.0, 40.0, 27.0, 27.0, 7.0, 7.0, 7.0) and len(t.kp) == 7


def test_vendored_urdfs_keep_openarm_limits_and_carry_the_rebot_gripper():
    from robot_utils.robots.arm_types import joint_limits
    for side in ("left", "right"):
        a = robots.load("openarm_bimanual").arm(f"arm_{side}")
        m = pin.buildModelFromUrdf(a.urdf_path())
        assert list(m.names)[1:] == [f"joint{i}" for i in range(1, 8)] + ["finger_left", "finger_right"]
        assert np.allclose(m.effortLimit[:7], [40, 40, 27, 27, 7, 7, 7])
        assert m.existFrame("end_link") and m.existFrame("finger_left_link")
        lim = joint_limits(a.urdf_path(), a.joints)
        assert lim["joint4"] == (0.0, 2.4435) and lim["joint6"] == (-0.7854, 0.7854)
    L = joint_limits(robots.load("openarm_bimanual").arm("arm_left").urdf_path(), ["joint1"])["joint1"]
    R = joint_limits(robots.load("openarm_bimanual").arm("arm_right").urdf_path(), ["joint1"])["joint1"]
    assert L == (-3.4907, 1.3963) and R == (-1.3963, 3.4907)               # upstream's left is its own reflection


@functools.lru_cache(maxsize=None)
def model_json():
    import tempfile

    from robot_utils.nodes.description.model import Options
    from robot_utils.nodes.description.node import DescriptionNode
    return DescriptionNode(tempfile.mkdtemp(prefix="oa-"), None, robot="openarm_bimanual").model(Options())


def test_model_mounting_and_arms():
    m = model_json()
    assert [(a["name"], a["type"], len(a["joints"]), a["side"]) for a in m["arms"]] == \
        [("arm_left", "openarm_v2", 7, "left"), ("arm_right", "openarm_v2", 7, "right")]
    fb = {k: np.array(v) for k, v in m["frames_in_base"].items()}
    assert np.allclose(fb["arm_left_base_link"][:3, 3], [0.12, 0.03, 0.70])
    assert np.allclose(fb["arm_right_base_link"][:3, 3], [0.12, -0.03, 0.70])
    assert "arm_left_joint7" in {j["name"] for j in m["joints"]} and "torso_link" in fb


def test_posture_is_a_comfortable_elbow_out_pose_within_limits():
    """The nominal posture: the tool pitched 60 deg down from forward, fingertips 0.30 m ahead and 0.38 m below the
    shoulder, the elbow out to the side and below the shoulder, every joint >= 20 % of its range inside its limits."""
    for name, q in POSTURE.items():
        a = robots.load("openarm_bimanual").arm(name)
        m = pin.buildModelFromUrdf(a.urdf_path())
        d = m.createData()
        qq = pin.neutral(m)
        qq[:7] = q
        pin.framesForwardKinematics(m, d, qq)
        T = d.oMf[m.getFrameId("end_link")]
        sy = 1 if a.side == "left" else -1
        assert np.allclose(T.translation, [0.30, sy * 0.17, -0.38], atol=0.01)
        assert np.allclose(T.rotation[:, 0], [0.5, 0.0, -0.866], atol=0.01)   # end_link x (the tool) 60 deg down
        e = d.oMi[m.getJointId("joint4")].translation
        assert sy * e[1] > 0.2 and e[2] < -0.1                                 # elbow out, below the shoulder
        lo, hi = m.lowerPositionLimit[:7], m.upperPositionLimit[:7]
        assert np.min(np.minimum(np.array(q) - lo, hi - np.array(q)) / (hi - lo)) > 0.2


# -- the sim: two dynamic 7-joint arms ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world():
    pytest.importorskip("mujoco")
    from robot_utils.nodes.sim.node import fetch_bundle
    from robot_utils.nodes.sim.world import World, load_config, unzip_bundle
    urdf, assets, info = unzip_bundle(fetch_bundle("local", "full", "openarm_bimanual")[0])
    prof = robots.load("openarm_bimanual")
    w = World(urdf, assets, load_config(overrides={"time": {"run": False}, "scene": {"tabletop": False},
                                                   "components": {"arm": {"fidelity": "dynamic"}}}, robot=prof.sim),
              {"source": "test", "arms": info["arms"]})
    yield w
    w.close()


def test_sim_arms_are_7dof_with_the_types_limits_and_their_own_gravity_fit(world):
    w = world
    assert {k: len(ix.joints) for k, ix in w.arm_ix.items()} == {"arm_left": 7, "arm_right": 7}
    for k, ix in w.arm_ix.items():
        assert np.allclose(w.m.actuator_forcerange[ix.a, 1], [40, 40, 27, 27, 7, 7, 7])     # the type's, not the reBot's
        assert np.allclose(w.arm_limits(k)["joint_speed_max"], [2, 2, 2, 2, 6, 6, 6])
        assert np.allclose(w.arm_op("read", {}, k)["q"], POSTURE[k], atol=1e-3)              # starts at its posture
        assert np.all(np.array(w.gravity_fits[k]["max"]) < 0.05), w.gravity_fits[k]
    assert w.arm_op("hello", {}, "arm_left")["joints"] == [f"arm_left_joint{i}" for i in range(1, 8)]


def test_sim_mit_hold_on_the_node_model_and_track_each_arm(world):
    from robot_utils.nodes.sim.world import _UrdfGravity
    w = world
    t = robots.load("openarm_bimanual").arm("arm_left").arm_type()
    for k in ("arm_left", "arm_right"):
        w.reset()
        g = _UrdfGravity(robots.load("openarm_bimanual").arm(k).urdf_path(), 7)
        w.arm_op("enable", {}, k)
        q0 = np.array(w.arm_op("read", {}, k)["q"])
        goal = q0 + np.array([0.2, 0.1, -0.2, -0.3, 0.2, 0.1, -0.2]) * (1 if k == "arm_left" else -1)
        for i in range(250):
            q = np.array(w.arm_op("read", {}, k)["q"])
            qt = q0 + (goal - q0) * min(1.0, i / 120)
            w.arm_op("send", {"q": list(qt), "qd": [0.0] * 7, "kp": list(t.kp), "kd": list(t.kd),
                              "tau": [float(v) for v in g.gravity(q)]}, k)
            w.step(10)
        r = w.arm_op("read", {}, k)
        assert np.allclose(r["q"], goal, atol=0.02), (k, np.array(r["q"]) - goal)
        assert r["status"] == [1] * 8
        w.arm_op("disable", {}, k)


# -- the WBC: 7 DOF, null-space posture ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def wmodel():
    pytest.importorskip("qpsolvers")
    from robot_utils.nodes.wbc.model import WbcModel, ee_specs, fetch_urdf
    urdf, _ = fetch_urdf("local", "openarm_bimanual")
    return WbcModel(urdf, ee_specs("openarm_bimanual"))




class Run:
    """A WBC QP run (perfect tracking, the base locked) with its histories."""

    def __init__(self, m, q_start, goals, steps=300, cfg_over=None, absolute=False, goal_fn=None):
        """``goals``: per EE an offset (m) from its start TCP, or (``absolute``) an SE3; ``goal_fn(t)``: per EE an
        offset at time t (a moving hand, a stream of reactive targets)."""
        from robot_utils.nodes.swerve.constants import MODULES
        from robot_utils.nodes.wbc.controller import EEState, QPController, Snapshot
        from robot_utils.nodes.wbc.node import posture_of
        from robot_utils.nodes.wbc.spec import make_config, parse_hints
        from robot_utils.nodes.wbc.targets import TargetBuffer
        cfg = make_config(cfg_over or {})
        self.m, self.cfg = m, cfg
        self.ctl = ctl = QPController(m, cfg, [(mo.x, mo.y) for mo in MODULES])
        self.q = q = {e: np.array(q_start[e], float) for e in m.ees}
        v = {e: np.zeros(7) for e in m.ees}
        T0 = {e: m.fk(m.config((0, 0, 0), q), e) for e in m.ees}
        bufs = {}

        def goal(e, t):
            if absolute:
                return goals[e].translation, goals[e].rotation
            off = goal_fn(t)[e] if goal_fn else goals[e]
            return T0[e].translation + np.asarray(off), T0[e].rotation
        for e in m.ees:
            bufs[e] = TargetBuffer(e, cfg.ff_timeout, cfg.blend_tau)
            bufs[e].set_reactive(0.0, *goal(e, 0.0))
        hints = parse_hints({"base": {"mode": "locked"}}, cfg, list(m.ees), {}, {e: 7 for e in m.ees})
        self.err = {e: [] for e in m.ees}
        self.psi = {e: [] for e in m.ees}
        self.psi_star = {e: [] for e in m.ees}
        self.clear, self.active = [], 0
        t = 0.0
        for _ in range(steps):
            if goal_fn:
                for e in m.ees:
                    bufs[e].set_reactive(t, *goal(e, t))
            snap = Snapshot(t, (0.0, 0.0, 0.0), np.zeros(3),
                            {e: EEState(q[e].copy(), v[e].copy(), bufs[e].sample(t), hints.ee(e, cfg),
                                        posture_of("ready", m.ees[e], 7)) for e in m.ees}, hints, hold=False,
                            velocity_age=math.inf, hint_age=0.0)
            out = ctl.step(snap)
            assert out.status == "ok", (out.status, out.reason)
            for e in m.ees:
                q[e] = q[e] + out.dq[e]
                v[e] = out.qd[e].copy()
            self.active += any(w > 0 for w in out.diag.get("proximity", {}).values())
            cq = m.config((0, 0, 0), q)
            ctl.human.prepare(cq)
            self.clear.append(ctl.human.arm_clearance())
            for e in m.ees:
                self.err[e].append(float(np.linalg.norm(m.fk(cq, e).translation - bufs[e].sample(t).p)))
                self.psi[e].append(ctl.human.swivel(e))
                self.psi_star[e].append(ctl.human.psi_star.get(e, math.nan))
            t += cfg.dt
        self.effort = {e: ctl.human.gravity_effort(e) for e in m.ees}


def swivel(m, e, q, angle):
    """q with the elbow pushed off its swivel (a perturbation of ``angle`` scale; the EE fixed): Newton in the null
    space of the EE (6 rows) from a perturbed start."""
    target = m.fk(m.config((0, 0, 0), {e: q}), e)
    qq = np.array(q, float) + angle * np.array([0.3, 0.6, -0.4, 0.0, 0.3, -0.2, 0.1])
    for _ in range(100):
        cfg = m.config((0, 0, 0), {e: qq})
        T = m.fk(cfg, e)
        err = np.concatenate([target.translation - T.translation, pin.log3(target.rotation @ T.rotation.T)])
        J = m.jacobian(cfg, e)[:, m.arm_v[e]]
        qq = qq + np.linalg.pinv(J) @ err
    return qq


OFF = {"w_swivel": 0.0, "w_effort": 0.0, "w_center": 0.0, "w_arm_proximity": 0.0}   # the null-space terms all off
REACHES = [{"arm_left": [0.05, 0.03, 0.04], "arm_right": [0.04, -0.05, -0.03]},
           {"arm_left": [-0.04, -0.06, 0.06], "arm_right": [0.06, 0.06, 0.0]},
           {"arm_left": [0.08, 0.05, -0.05], "arm_right": [-0.03, -0.04, 0.08]}]
# a configuration with the left forearm's end against the right upper arm near its elbow (sampled within the joint
# limits): its TCP poses draw the arms together
CLOSE = {"arm_left": [-0.265, 0.133, 1.256, 1.694, 1.2, 0.309, -0.003],
         "arm_right": [0.841, -0.091, -0.767, 0.983, -0.414, 0.293, 0.515]}


def test_wbc_model_is_7dof_with_the_profile_posture(wmodel):
    m = wmodel
    assert {e: len(m.arm_q[e]) for e in m.ees} == {"arm_left": 7, "arm_right": 7}
    assert list(m.ees["arm_left"].posture) == POSTURE["arm_left"] and m.ees["arm_left"].arm_type == "openarm_v2"
    from robot_utils.nodes.wbc.node import stream_fields
    f, _, _ = stream_fields(list(m.ees), {e: 7 for e in m.ees})
    assert "arm_left_q_cmd7" in f and "arm_right_lead_tau7" in f
    assert "arm_q_cmd7" not in stream_fields(["arm"])[0]                    # the 6-joint default unchanged


def test_humanlike_only_for_redundant_arms_and_proximity_needs_two():
    from robot_utils.nodes.wbc.humanlike import Humanlike
    from robot_utils.nodes.wbc.model import WbcModel, ee_specs, fetch_urdf
    from robot_utils.nodes.wbc.node import robot_wbc_defaults
    from robot_utils.nodes.wbc.spec import make_config
    assert robot_wbc_defaults("openarm_bimanual")["w_arm_proximity"] > 0
    assert "w_arm_proximity" not in robot_wbc_defaults("rebot")                  # off for the one-arm reBot
    urdf, _ = fetch_urdf("local", "rebot")
    m6 = WbcModel(urdf, ee_specs("rebot"))
    assert Humanlike(m6, make_config({"w_arm_proximity": 30})).arms == {}        # a 6-joint arm: no null space


def test_ee_task_unaffected_by_the_null_space_terms(wmodel):
    """Reaches with the human-like terms (proximity included), the fixed nominal posture, and no null-space term at
    all: the EE error histories agree (the terms move the elbow only)."""
    m = wmodel
    start = {e: swivel(m, e, POSTURE[e], 0.3) for e in m.ees}                # elbow away from where it settles
    for goals in REACHES:
        off = Run(m, start, goals, 200, OFF)
        for over in ({"w_arm_proximity": 30.0}, {"null_mode": "nominal"}):
            on = Run(m, start, goals, 200, over)
            for e in m.ees:
                diff = np.max(np.abs(np.array(on.err[e]) - np.array(off.err[e])))
                assert diff < 2e-3, (over, e, diff)                         # the EE path: the same within 2 mm
                assert on.err[e][-1] < 1e-3                                 # and it reaches
            assert max(abs(on.psi[e][-1] - off.psi[e][-1]) for e in m.ees) > math.radians(3)   # the elbow did move


def test_elbow_converges_to_the_model_swivel(wmodel):
    """For several hand poses the elbow settles on the swivel model's ψ* (swivel alone: on it; with effort and
    centering: near it, the swivel having priority), the EE still."""
    m = wmodel
    for goals in REACHES:
        r = Run(m, POSTURE, goals, 500, {"w_effort": 0.0, "w_center": 0.0})
        for e in m.ees:
            assert abs(r.psi[e][-1] - r.psi_star[e][-1]) < math.radians(2.0), (e, math.degrees(r.psi[e][-1]),
                                                                              math.degrees(r.psi_star[e][-1]))
            assert r.err[e][-1] < 1e-3
        d = Run(m, POSTURE, goals, 500)                                          # the defaults
        for e in m.ees:
            assert abs(d.psi[e][-1] - d.psi_star[e][-1]) < math.radians(6.0), (e, math.degrees(d.psi[e][-1]),
                                                                              math.degrees(d.psi_star[e][-1]))


def test_swivel_is_smooth_as_the_hand_moves(wmodel):
    """The hands sweep (across, down and back) in 6 s: ψ* and ψ change smoothly, no flips or jumps."""
    m = wmodel

    def sweep(t):
        a = min(t / 6.0, 1.0) * 2 * math.pi
        return {"arm_left": [0.06 * math.sin(a), -0.10 * (1 - math.cos(a)) / 2, -0.06 * math.sin(a)],
                "arm_right": [0.06 * math.sin(a), 0.10 * (1 - math.cos(a)) / 2, -0.06 * math.sin(a)]}
    r = Run(m, POSTURE, None, 700, {}, goal_fn=sweep)
    off = Run(m, POSTURE, None, 700, OFF, goal_fn=sweep)
    for e in m.ees:
        ps, p = np.array(r.psi_star[e]), np.array(r.psi[e])
        assert np.max(np.abs(np.diff(ps))) < math.radians(0.5), (e, math.degrees(np.max(np.abs(np.diff(ps)))))
        assert np.max(np.abs(np.diff(p))) < math.radians(0.5), (e, math.degrees(np.max(np.abs(np.diff(p)))))
        assert np.ptp(ps) > math.radians(2)                                    # and it does follow the hand
        # the EE error (the lag behind a moving reactive target, ~2 cm here): as without the terms
        assert np.max(np.abs(np.array(r.err[e]) - np.array(off.err[e]))) < 2e-3, e
    # the model itself along a dense line of hand poses (no low-pass): continuous
    from robot_utils.nodes.wbc.humanlike import swivel_target
    S, W0 = np.array([0.12, -0.153, 0.70]), np.array([0.35, -0.15, 0.55])
    prev = None
    for k in range(201):
        W = W0 + np.array([0.0, 0.3 * k / 200, -0.15 * k / 200])
        E = S + np.array([0.05, -0.15, -0.15])
        u = np.array([0.12, 0.0, 1.0]) - W
        ps = swivel_target(S, E, W, u / np.linalg.norm(u), -1.0, math.radians(-20), math.radians(100), 10.0)
        if prev is not None:
            assert abs(ps - prev) < math.radians(1.5), (k, math.degrees(ps), math.degrees(prev))
        prev = ps


def test_elbow_pushed_away_returns(wmodel):
    """A disturbance on the elbow (pushed along the self-motion, the hand still): it returns to the model's swivel."""
    m = wmodel
    settled = Run(m, POSTURE, {e: [0, 0, 0] for e in m.ees}, 500)
    for push in (0.4, -0.4):
        start = {e: swivel(m, e, settled.q[e], push) for e in m.ees}
        r = Run(m, start, {e: [0, 0, 0] for e in m.ees}, 500)
        for e in m.ees:
            assert abs(r.psi[e][0] - settled.psi[e][-1]) > math.radians(5)          # it was pushed
            assert abs(r.psi[e][-1] - settled.psi[e][-1]) < math.radians(1.5), (e, push)   # and came back
            assert max(r.err[e]) < 1e-3                                            # the hand stayed


def test_effort_minimisation_lowers_the_held_gravity_torque(wmodel):
    """Effort alone vs the fixed nominal posture at the same hand poses: Σ (τ_g / τ_max)² is lower."""
    m = wmodel
    ratios = []
    for goals in [{e: [0, 0, 0] for e in POSTURE}] + REACHES:
        eff = Run(m, POSTURE, goals, 500, {"w_swivel": 0.0, "w_center": 0.0})
        nom = Run(m, POSTURE, goals, 500, {"null_mode": "nominal"})
        for e in m.ees:
            assert eff.effort[e] < nom.effort[e], (goals, e, eff.effort[e], nom.effort[e])
            ratios.append(eff.effort[e] / nom.effort[e])
    assert np.mean(ratios) < 0.95, ratios


def test_proximity_keeps_upper_arm_and_forearm_apart(wmodel):
    """Hand targets drawing the arms together (the left forearm against the right elbow): the smallest upper-arm /
    forearm clearance is larger with the term than without, the hands still reach."""
    m = wmodel
    qc = m.config((0, 0, 0), {e: np.array(v) for e, v in CLOSE.items()})
    goals = {e: m.fk(qc, e) for e in m.ees}
    off = Run(m, POSTURE, goals, 800, {"w_arm_proximity": 0.0}, absolute=True)
    on = Run(m, POSTURE, goals, 800, {"w_arm_proximity": 30.0}, absolute=True)
    assert min(on.clear) > min(off.clear) + 0.005, (min(on.clear), min(off.clear))
    assert on.clear[-1] > off.clear[-1] + 0.02, (on.clear[-1], off.clear[-1])
    assert on.clear[-1] >= 0.03                                                    # settled 3+ cm apart
    for e in m.ees:
        assert on.err[e][-1] < 1e-3 and off.err[e][-1] < 1e-3


def test_proximity_dormant_in_the_natural_posture(wmodel):
    """No near-contact (every clearance beyond proximity_clearance): the posture is identical with the term on or
    off, tick for tick (the term is exactly zero there)."""
    m = wmodel
    for goals in REACHES:
        off = Run(m, POSTURE, goals, 300, {"w_arm_proximity": 0.0})
        on = Run(m, POSTURE, goals, 300, {"w_arm_proximity": 30.0})
        assert min(on.clear) > on.cfg.proximity_clearance and on.active == 0
        for e in m.ees:
            assert np.array_equal(on.q[e], off.q[e]), (e, on.q[e] - off.q[e])
            assert on.psi[e] == off.psi[e]


def test_proximity_ramp_is_zero_beyond_the_clearance_and_smooth(wmodel):
    """The term's weight: exactly zero beyond the clearance, rising as s² below it."""
    from robot_utils.nodes.wbc.humanlike import Humanlike
    from robot_utils.nodes.wbc.spec import make_config
    m = wmodel
    h = Humanlike(m, make_config({"w_arm_proximity": 30.0}))
    h.prepare(m.config((0, 0, 0), {e: np.array(v) for e, v in POSTURE.items()}))
    terms, clear = h.proximity({})
    assert clear > 0.05 and all(v == [] for v in terms.values())
    h.prepare(m.config((0, 0, 0), {e: np.array(v) for e, v in CLOSE.items()}))
    terms, clear = h.proximity({})
    assert clear < 0.05 and terms["arm_right"]
    s = (0.05 - clear) / 0.05
    assert max(w for w, _ in terms["arm_right"]) == pytest.approx(30.0 * s * s)


def test_nominal_posture_converges_in_the_null_space_with_the_ee_still(wmodel):
    """null_mode nominal (kept for comparison): the elbow returns to the fixed nominal posture, the EE still."""
    m = wmodel
    start = {e: swivel(m, e, POSTURE[e], 0.4) for e in m.ees}
    p0 = {e: float(np.linalg.norm(start[e] - np.asarray(POSTURE[e]))) for e in m.ees}
    r = Run(m, start, {e: [0, 0, 0] for e in m.ees}, 400, {"null_mode": "nominal"})
    for e in m.ees:
        assert max(r.err[e]) < 1e-3, (e, max(r.err[e]))
        assert np.linalg.norm(r.q[e] - np.asarray(POSTURE[e])) < 0.15 * p0[e]


def test_joint_limits_hold_with_a_posture_beyond_them(wmodel):
    """A nominal posture past a joint's limit: the joint stops short of its limit, never past; the EE unaffected."""
    m = wmodel
    from robot_utils.nodes.wbc import node as N
    lo, hi = m.arm_limits("arm_left")
    beyond = np.array(POSTURE["arm_left"])
    beyond[5] = 1.5                                                          # joint6's limit is 0.785
    spec = m.ees["arm_left"]
    import dataclasses
    m.ees["arm_left"] = dataclasses.replace(spec, posture=tuple(beyond))
    try:
        r = Run(m, POSTURE, {e: [0, 0, 0] for e in m.ees}, 400, {"null_mode": "nominal"})
    finally:
        m.ees["arm_left"] = spec
    q = r.q["arm_left"]
    assert np.all(q <= hi + 1e-6) and np.all(q >= lo - 1e-6)
    assert q[5] > POSTURE["arm_left"][5] + 0.05                                # pulled toward it, not past
    assert max(r.err["arm_left"]) < 1e-3                                       # the EE unaffected
    assert N.posture_of("home", spec, 7).shape == (7,)


def test_arm_type_loads_without_importing_the_arm_config():
    """The arm node puts its type in the environment before importing arm/config.py (N, the shared-memory layout of
    its control process): loading the profile's arm type must not import that module first (a 6-joint parent and a
    7-joint spawned control process otherwise: their shared memory disagrees)."""
    import subprocess
    import sys
    code = ("import sys; from robot_utils.robots import load; load('openarm_bimanual').arm('arm_left').arm_type(); "
            "print('robot_utils.nodes.arm.config' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
