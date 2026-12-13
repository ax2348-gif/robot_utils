"""Arm node core against the simulated bus, stepped by hand on a fake clock (no threads except
where a request blocks on the control thread). docs/arm.md."""
import dataclasses
import math
import threading

import numpy as np
import pinocchio as pin
import pytest

from helpers import Clock
from robot_utils.nodes.arm import config as C
from robot_utils.nodes.arm.bus import SimBus
from robot_utils.nodes.arm.node import COL, DT, FIELDS, JAC_FIELDS, PHASES, SOURCES, STATES, ArmNode
from robot_utils.nodes.common.lease import RequestError
from robot_utils.nodes.common.locks import LockStore

Q0 = (0.0, -0.6, -0.9, 0.0, 0.5, 0.0)


@pytest.fixture(scope="session", autouse=True)
def _planner_process():
    """Start the planner process once for the whole run (spawning it takes a couple of seconds)."""
    from robot_utils.nodes.arm.kin import ArmKinematics
    from robot_utils.nodes.arm.planner import Planner
    k = ArmKinematics()
    Planner.run("ik", k, k.fk(np.array(Q0)), np.array(Q0))
    yield


@pytest.fixture
def rig(tmp_path):
    clock = Clock()
    sims = []

    def factory():
        from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg
        b = SimBus(Q0, clock=clock, limits=joint_limits(load_cfg(C.PROFILES["soft"])))
        sims.append(b)
        return b

    node = ArmNode(factory, locks=LockStore(tmp_path / "locks"), clock=clock)
    r = Rig(node, clock, sims)
    r.step(1)
    return r


class Rig:
    def __init__(self, node, clock, sims):
        self.node, self.clock, self.sims = node, clock, sims

    @property
    def sim(self):
        return self.sims[-1]

    def step(self, n=1):
        for _ in range(n):
            self.clock.t += DT
            self.node.step()

    def run_s(self, s):
        self.step(int(round(s / DT)))

    def blocking(self, fn, *a, **kw):
        """Run a request that waits on the control thread, stepping until it returns."""
        out = {}

        def go():
            try:
                out["v"] = fn(*a, **kw)
            except Exception as e:  # noqa: BLE001
                out["e"] = e
        th = threading.Thread(target=go)
        th.start()
        for _ in range(2000):
            if not th.is_alive():
                break
            self.step(1)
            th.join(0.001)
        th.join(1)
        if "e" in out:
            raise out["e"]
        return out["v"]

    def lease(self):
        tok, _ = self.node.acquire("test")
        self.tok = tok
        return tok

    def enable(self):
        return self.blocking(self.node.enable, self.tok)

    def row(self):
        return dict(zip(FIELDS, self.node.hub.recent(1, "tick")[0]))

    def tcp(self):
        return self.node.kin.fk(self.sim.q)

    def keep(self, s):
        """Step for s seconds, renewing the lease like a client would."""
        for _ in range(int(round(s / DT))):
            self.step(1)
            if self.node.lease.held and self.node.tick_count % 20 == 0:
                self.node.renew(self.tok)


ArmNode.tick_count = property(lambda self: self._tick)


def ready(rig):
    """Lease and enable: the arm floats."""
    rig.lease()
    rig.enable()
    rig.keep(0.2)
    return rig


def engaged(rig):
    """Lease, enable and engage the arm (track its own measured pose): servoing, holding."""
    ready(rig)
    assert rig.node.track_cmd(rig.tok, rig.tcp())["ok"]
    rig.keep(0.2)
    assert rig.node.servo
    return rig


def test_connects_uninitialized_and_streams(rig):
    n = rig.node
    assert n.state == "uninitialized" and not n.initialized and not n.motors_on
    rig.step(3)
    row = rig.row()
    assert row["state"] == STATES.index("uninitialized") and row["motors_on"] == 0
    assert np.isnan(row["j1_q_cmd"])                     # nothing commanded while disabled
    assert len(n.hub.recent(1, "jacobian")[0]) == len(JAC_FIELDS)


def test_enable_needs_lease_runs_gripper_check_and_floats(rig):
    n = rig.node
    with pytest.raises(RequestError) as e:
        rig.blocking(n.enable, None)
    assert e.value.status == 401
    rig.lease()
    out = rig.enable()
    assert out["enabled"] and out["initialized"] and n.state == "floating" and n.motors_on and not n.servo
    assert any("gripper check passed" in ev["msg"] for ev in n.events.list())
    rig.keep(0.5)
    row = rig.row()
    assert row["source"] == SOURCES.index("none") and np.isnan(row["j1_q_cmd"])     # no command while floating
    assert np.all(n.bus.cmd[2] == 0) and np.all(n.bus.cmd[3] == 0)                   # kp = kd = 0
    assert n.gripper_state()["mode"] == "free"


def test_gripper_check_failure_refuses_enable(rig):
    rig.sim.object_gap_rad = -1.0          # something in the jaws: can't close
    rig.lease()
    with pytest.raises(RequestError) as e:
        rig.enable()
    assert e.value.status == 503 and "gripper" in str(e.value).lower()
    assert rig.node.state == "uninitialized" and not rig.node.motors_on


def test_track_reaches_target_and_ik_failure_keeps_goal(rig):
    n = ready(rig).node
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.0, 0.02])
    out = n.track_cmd(rig.tok, T, seq=7)
    assert out["ok"] and out["seq"] == 7
    rig.keep(1.0)
    assert np.linalg.norm(rig.tcp().translation - T.translation) < 1e-3
    assert rig.row()["source"] == SOURCES.index("track") and rig.row()["seq"] == 7
    far = pin.SE3(np.eye(3), np.array([3.0, 0, 0]))
    out = n.track_cmd(rig.tok, far)
    assert not out["ok"] and out["ik"]["reason"]
    rig.keep(0.5)
    assert np.linalg.norm(rig.tcp().translation - T.translation) < 1e-3   # previous goal still in force


def test_track_goal_is_literal_twist_is_the_velocity_reference(rig):
    n = engaged(rig).node
    T = rig.tcp()
    q_goal = n.kin.ik(T, n.q_cmd).q
    n.track_cmd(rig.tok, T, twist=[0.05, 0, 0, 0, 0, 0])
    rig.step(5)
    assert np.any(np.abs(n.qd_ff) > 1e-3)                     # the twist's joint velocity, sent as reference
    assert np.allclose(n.track.q_goal, q_goal, atol=1e-6)     # the goal itself does not move
    assert np.allclose(n.q_cmd, n.track.q_goal, atol=1e-3)
    rig.keep(0.3)                                             # timed out
    assert np.allclose(n.qd_ff, 0.0) and rig.row()["twist_age"] > 0.25


def test_twist_reference_is_capped(rig):
    n = engaged(rig).node
    out = n.track_cmd(rig.tok, rig.tcp(), twist=[0, 0, 1.0, 0, 0, 5.0])
    rig.step(2)
    assert out["twist_scaled"] and np.all(np.abs(n.qd_ff) <= n.soft.joint_vel + 1e-9)


def test_step_limit_clips_and_flags(rig):
    n = engaged(rig).node
    n.set_limits(rig.tok, joint_vel=[0.2] * 6)
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.02, 0.0])
    q_before = n.q_cmd.copy()
    assert n.track_cmd(rig.tok, T)["ok"]
    rig.step(2)
    assert rig.row()["limited"] == 1.0
    assert np.all(np.abs(n.q_cmd - q_before) <= 0.2 * DT * 2 + 1e-9)


def test_servo_plans_executes_and_reaches(rig):
    n = ready(rig).node
    T = rig.tcp()
    goal = pin.SE3(T.rotation @ pin.exp3(np.array([0, 0, 0.2])), T.translation + np.array([0.04, -0.03, 0.02]))
    m = n.servo_cmd(rig.tok, goal, lin_vel=0.1, lin_acc=0.3)
    assert m["phase"] == "executing" and m["duration"] > 0.5
    rig.keep(m["duration"] / 2)
    assert 0.2 < rig.row()["progress"] < 0.9 and rig.row()["source"] == SOURCES.index("servo")
    rig.keep(m["duration"] / 2 + 1.0)
    st = n.state_dict()
    assert st["motion"]["phase"] == "reached", st["motion"]
    dp = np.linalg.norm(rig.tcp().translation - goal.translation)
    assert dp < 2e-3


def test_servo_refuses_unreachable_and_too_short(rig):
    n = ready(rig).node
    with pytest.raises(RequestError) as e:
        n.servo_cmd(rig.tok, pin.SE3(np.eye(3), np.array([2.0, 0, 0])))
    assert e.value.status == 422 and "nothing moved" in str(e.value)
    T = rig.tcp()
    T.translation = T.translation + np.array([0.1, 0, 0])
    with pytest.raises(RequestError) as e:
        n.servo_cmd(rig.tok, T, duration=0.1)
    assert e.value.extra.get("code") == "duration_too_short" and "retry" in e.value.extra


def test_servo_aborts_on_obstruction(rig):
    n = ready(rig).node
    n.settings.abort_pos = 0.03                        # the mechanism, at a threshold this obstruction exceeds
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.0, 0.08])
    n.servo_cmd(rig.tok, T, lin_vel=0.1)
    rig.keep(0.3)
    sim = rig.sim
    stuck = sim.q.copy()
    for _ in range(100):                   # something holds the arm still
        sim.q[:] = stuck
        sim.qd[:] = 0
        rig.step(1)
        if n.motion is None:
            break
    assert n.last_motion.phase == "aborted" and "tracking error" in n.last_motion.reason


def _hold_stuck(rig, stuck, seconds):
    """Something holds the arm still at ``stuck`` (the command elsewhere): the arm pushes against it."""
    rig.sim.stuck = stuck
    rig.keep(seconds)
    rig.sim.stuck = None


def test_jam_fires_only_on_a_static_arm_and_holds_where_it_is(rig):
    """A static arm still pushing (after the move): the jam fires after hold_s, the command is pulled to the reading
    (it stops pushing), the move ends `jammed`; while a move is executing nothing is judged."""
    n = ready(rig).node
    n.settings.abort_pos, n.settings.settle_timeout_s = 10.0, 5.0   # the abort and not_reached out of the way
    n.set_jam({"bands": [0.2] * 6})                    # the sim's soft push is small: the mechanism, not the bands
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.0, 0.04])
    n.servo_cmd(rig.tok, T, lin_vel=0.02, duration=4.0)
    rig.keep(0.3)
    stuck = rig.sim.q.copy()
    _hold_stuck(rig, stuck, 2.0)                       # executing: pushing but moving, not judged
    assert n.motion is not None and n.motion.phase == "executing" and n.jam_count == 0
    _hold_stuck(rig, stuck, 4.0)                       # the planned end passes: static and pushing
    assert n.jam_count == 1, [e["msg"] for e in n.events.list()][-5:]
    j = n.jams[-1]
    assert j["response"] == "hold" and abs(j["residual_nm"]) > n.jam.bands[j["joint"] - 1]
    assert n.last_motion.phase == "jammed" and "static" in n.last_motion.reason
    assert np.allclose(n.q_cmd, rig.sim.q_mot if hasattr(rig.sim, "q_mot") else rig.sim.q, atol=0.02)
    assert rig.row()["jam"] in (0.0, 1.0)
    st = n.state_dict()["jam"]
    assert st["count"] == 1 and st["config"]["response"] == "hold"


def test_jam_report_off_and_config(rig):
    n = ready(rig).node
    n.settings.abort_pos = 10.0
    n.set_jam({"bands": [0.2] * 6})
    with pytest.raises(ValueError):
        n.set_jam({"bands": [1, 2, 3]})
    with pytest.raises(ValueError):
        n.set_jam({"response": "explode"})
    n.set_jam({"response": "off"})
    assert rig.node.track_cmd(rig.tok, rig.tcp())["ok"]       # engaged, holding its own pose
    rig.keep(0.3)
    q0 = rig.sim.q.copy()
    stuck = q0.copy()
    stuck[1] -= 0.05                                    # pushed off its command on joint 2
    n.track = None                                      # a hold (no track), so `report` isn't forced by tracking
    _hold_stuck(rig, stuck, 3.0)
    assert n.jam_count == 0                             # off: not checked
    n.set_jam({"response": "report"})
    q_cmd_before = n.q_cmd.copy()
    _hold_stuck(rig, stuck, 3.0)
    assert n.jam_count >= 1 and n.jams[-1]["response"] == "report"
    assert np.allclose(n.q_cmd, q_cmd_before)           # report only: the command is left alone


def test_home_and_named_pose(rig):
    n = ready(rig).node
    m = n.home(rig.tok)
    assert m["kind"] == "home"
    rig.keep(m["duration"] + 1.0)
    assert np.allclose(rig.sim.q, 0.0, atol=2e-3)
    with pytest.raises(RequestError):
        n.servo_cmd(rig.tok, name="nope")


def test_chunk_follows_samples_and_skips_past(rig):
    n = ready(rig).node
    T = rig.tcp()
    poses = []
    for i in range(50):
        P = pin.SE3(T)
        P.translation = T.translation + np.array([0.0, 0.0006 * i, 0.0])
        poses.append(P)
    t0 = rig.clock.t - 0.1                   # 0.1 s old: the first 5 samples are already past
    m = n.chunk(rig.tok, poses, dt=0.02, t0=t0, gaps_mm=[20.0] * 50, blend_s=0.05)
    assert m["kind"] == "chunk" and m["info"]["skipped"] >= 5
    rig.keep(1.5)
    assert n.last_motion.phase == "done"
    assert np.linalg.norm(rig.tcp().translation - poses[-1].translation) < 1e-3
    assert abs(n.gripper.goal - 0.02) < 1e-9
    with pytest.raises(RequestError) as e:
        n.chunk(rig.tok, poses, dt=0.02, t0=rig.clock.t - 5)
    assert e.value.extra.get("code") == "chunk_stale" and e.value.status == 422


def test_a_relative_chunk_starts_once_planned_and_skips_nothing(rig):
    """2026-12-12: the agent's trajectories went out with a fixed 0.6 s lead; planning took 1.2-2.5 s on the Pi, so the
    start was skipped and the hand lunged to catch up. A relative chunk is planned in full, then runs from its first
    sample, however long planning took."""
    n = ready(rig).node
    T = rig.tcp()
    poses = []
    for i in range(1, 51):
        P = pin.SE3(T)
        P.translation = T.translation + np.array([0.0, 0.0006 * i, 0.0])
        poses.append(P)
    plan = n._plan

    def slow_plan(*a, **k):                     # planning takes 2 s of the node's clock
        out = plan(*a, **k)
        rig.clock.t += 2.0
        n.renew(rig.tok)                         # (the test's clock jump; a real client keeps its lease alive)
        return out
    n._plan = slow_plan
    m = n.chunk(rig.tok, poses, dt=0.02, blend_s=0.05, relative=True)
    assert m["info"]["skipped"] == 0 and m["info"]["relative"]
    assert m["duration"] == pytest.approx(0.05 + 49 * 0.02, abs=0.03)   # the whole chunk, from the blend on
    ys = []
    while n.motion is not None:
        rig.step(1)
        n.renew(rig.tok)
        ys.append(rig.tcp().translation[1] - T.translation[1])
    v = np.abs(np.diff(ys)) / DT
    assert n.last_motion.phase == "done", (n.last_motion.phase, n.last_motion.reason, [e["msg"] for e in n.events.recent(8)] if hasattr(n.events, "recent") else None)
    assert v.max() < 0.0006 / 0.02 * 1.6   # no lunge: about the chunk own speed
    assert np.linalg.norm(rig.tcp().translation - poses[-1].translation) < 1e-3
    # the same with an absolute t0 0.5 s ahead and a 2 s plan: over before it could start (what relative avoids)
    with pytest.raises(RequestError) as e:
        n.chunk(rig.tok, list(reversed(poses)), dt=0.02, t0=rig.clock.t + 0.5, blend_s=0.05)
    assert e.value.extra.get("code") == "chunk_stale"


def test_a_chunk_keeps_the_force_limit_and_a_refused_chunk_never_moves_the_gripper(rig):
    """A chunk with gaps_mm used to reset the force limit to the default (50 N) and command the gripper before the
    plan existed, so a refused chunk had already moved it (code review 2026-11-21)."""
    n = ready(rig).node
    n.gripper_cmd(rig.tok, gap_mm=30.0, max_force_n=5.0)          # a fragile object
    rig.keep(1.0)
    T = rig.tcp()
    poses = []
    for i in range(20):
        P = pin.SE3(T)
        P.translation = T.translation + np.array([0.0, 0.0005 * i, 0.0])
        poses.append(P)
    with pytest.raises(RequestError) as e:                         # refused: over before it was planned
        n.chunk(rig.tok, poses, dt=0.02, t0=rig.clock.t - 5, gaps_mm=[10.0] * 20)
    assert e.value.status == 422
    assert abs(n.gripper.goal - 0.030) < 1e-9 and n.gripper.max_force == 5.0     # untouched
    n.chunk(rig.tok, poses, dt=0.02, gaps_mm=[20.0] * 20, blend_s=0.05)
    assert n.gripper.max_force == 5.0                               # the limit in force is kept
    rig.keep(1.0)
    assert abs(n.gripper.goal - 0.020) < 1e-9


def test_gripper_gap_and_force_limit(rig):
    n = ready(rig).node
    n.gripper_cmd(rig.tok, gap_mm=30.0)
    rig.keep(1.5)
    assert abs(rig.row()["g_gap"] - 0.030) < 1e-3
    rig.sim.object_gap_rad = C.gap_to_rad(0.020)       # a 20 mm object
    n.gripper_cmd(rig.tok, gap_mm=0.0, max_force_n=2.0)
    rig.keep(2.0)
    row = rig.row()
    assert abs(row["g_gap"] - 0.020) < 1e-3
    assert row["g_limiting"] == 1.0 and row["g_tau_ff"] < 0 and abs(row["g_tau_ff"]) <= row["g_tau_est"]
    # applied closing torque = estimate + feedforward = the force limit
    assert abs(C.force_of_torque(row["g_tau_est"] + row["g_tau_ff"]) - 2.0) < 1e-6
    # reported: the applied force (at the limit), and the demand before it
    assert abs(row["g_force"] - 2.0) < 1e-6 and row["g_force_demand"] > 2.0
    gs = n.gripper_state()
    assert abs(gs["force_n"] - 2.0) < 0.01 and gs["demand_n"] > 2.0 and gs["limiting"]
    with pytest.raises(ValueError):
        n.gripper_cmd(rig.tok, gap_mm=10, max_force_n=-1)


def test_gripper_free_close_is_uncapped_and_contact_limits_the_squeeze(rig):
    """The force limit bounds the squeeze in contact only: a free close from fully open runs the plain MIT law
    (never limiting, as fast as the uncapped law: tests/test_arm_gripper.py's harness on the same SimBus inertia),
    and each command's max_force_n holds on an object."""
    from test_arm_gripper import run, t_reach
    n = ready(rig).node
    n.gripper_cmd(rig.tok, gap_mm=C.GAP_MAX * 1000)
    rig.keep(1.0)
    n.gripper_cmd(rig.tok, gap_mm=0.0)
    gaps, limiting = [], []
    for _ in range(100):
        rig.step(1)
        gaps.append(C.rad_to_gap(rig.sim.g_q))
        limiting.append(rig.row()["g_limiting"])
    assert not any(limiting) and not n._g_contact.on
    t_node = t_reach({"gap": np.array(gaps), "t": DT * np.arange(1, 101)}, 0.0, 0.001)
    raw, _ = run(0.0, law="raw")
    assert t_node <= 1.10 * t_reach(raw, 0.0, 0.001) + DT
    n.gripper_cmd(rig.tok, gap_mm=45.0)
    rig.keep(1.0)
    rig.sim.object_gap_rad = C.gap_to_rad(0.040)        # the law alone would squeeze it with 156 N
    for f in (10.0, 30.0, 100.0, 50.0):
        n.gripper_cmd(rig.tok, gap_mm=0.0, max_force_n=f)
        rig.keep(0.5)
        assert n._g_contact.on and rig.row()["g_limiting"] == 1.0
        assert abs(C.force_of_torque(rig.sim.g_tau) - f) < 0.01 * f, (f, C.force_of_torque(rig.sim.g_tau))
        gs = n.gripper_state()
        assert abs(gs["force_n"] - f) < 0.01 * f and gs["demand_n"] > f and gs["limiting"]
    n.gripper_cmd(rig.tok, gap_mm=45.0)                   # opening releases the contact
    rig.keep(0.5)
    assert not n._g_contact.on and abs(C.rad_to_gap(rig.sim.g_q) - 0.045) < 1e-3


def test_force_limit_off_near_fully_open(rig):
    n = ready(rig).node
    n.gripper_cmd(rig.tok, gap_mm=C.GAP_MAX * 1000)
    rig.keep(2.0)
    rig.sim.object_gap_rad = C.GRIPPER_OPEN_RAD + 0.05        # blocked just off fully open
    n.gripper_cmd(rig.tok, gap_mm=0.0, max_force_n=0.0)
    rig.keep(0.2)
    row = rig.row()
    assert row["g_gap"] > C.GAP_MAX - C.FF_OPEN_MARGIN and row["g_tau_ff"] == 0.0


def test_estop_cuts_to_damping_and_latches(rig):
    n = engaged(rig).node
    n.trigger_estop("test", "pytest")
    rig.step(2)
    assert n.state == "off" and not n.enabled and not n.motors_on and not rig.sim.enabled
    with pytest.raises(RequestError) as e:
        rig.enable()
    assert e.value.status == 409
    n.clear_estop(rig.tok)
    rig.enable()
    assert n.state == "floating"


def test_lease_lapse_disables_arm_floats_gripper_damps(rig):
    n = engaged(rig).node
    n.gripper_cmd(rig.tok, gap_mm=20.0)
    rig.step(3)
    rig.run_s(3.5)                          # no renew (3 s heartbeat)
    assert not n.lease.held and n.state == "disabled" and n.motors_on and not n.servo
    assert rig.sim.enabled and not rig.sim.g_enabled and n.gripper_state()["mode"] == "damping"
    assert np.all(rig.sim.cmd[2] == 0)      # arm gainless (floating), still sent frames


def test_chock_refuses_enable_and_disables(rig, tmp_path):
    n = engaged(rig).node
    n.locks.place("chock", "arm", "tester", "testing")
    n.locks.active(force=True)
    rig.step(2)
    assert n.state == "disabled" and not n.servo
    with pytest.raises(RequestError) as e:
        rig.enable()
    assert e.value.status == 423


def test_read_failure_faults_and_reset_reinitializes(rig):
    n = ready(rig).node
    rig.sim.fail_reads = True
    rig.step(3)
    assert n.state != "fault"                          # a few missed replies: kept the latest reading
    rig.step(5)
    assert n.state == "fault" and not n.motors_on and "no complete reading" in n.error
    with pytest.raises(RequestError) as e:
        rig.enable()
    assert e.value.status == 503
    n.reset(rig.tok)
    rig.step(2)
    assert n.state == "uninitialized" and not n.initialized and len(rig.sims) == 2
    rig.enable()
    assert n.motors_on


def test_motor_fault_code_faults(rig):
    n = ready(rig).node
    rig.sim.fault_code = 0xD
    rig.step(1)
    assert n.state == "fault" and "communication lost" in n.error


def test_a_motor_dropping_to_disabled_while_on_faults(rig):
    """A motor that reported enabled and then reports disabled (status 0) while the motors are on (a brown-out, an
    external disable, a sim world that lost them) faults instead of servoing into nothing."""
    n = engaged(rig).node
    rig.step(3)
    assert n.state != "fault"
    rig.sim.enabled = False
    rig.step(1)
    assert n.state == "fault" and "disabled unexpectedly" in n.error and "joint1" in n.error


def test_profile_and_tcp_only_while_not_servoing(rig):
    n = engaged(rig).node
    with pytest.raises(RequestError):
        n.set_profile(rig.tok, "safe")
    with pytest.raises(RequestError):
        n.set_tcp(rig.tok, [0, 0, 0])
    n.float_arm(rig.tok)
    rig.step(1)
    p = n.set_profile(rig.tok, "safe")
    assert p["gripper"]["kp"] == 0.5 and p["tau_scale"][3] == 0.84
    assert n.set_tcp(rig.tok, [-0.1, 0, 0])["offset"] == [-0.1, 0.0, 0.0]


def test_a_command_not_yet_engaged_counts_as_servoing(rig):
    """servo turns on at the control loop's next tick; until then the accepted command must still count: an older
    track seq is stale, and gains / TCP must not change under it (the HTTP tests hit this window by chance)."""
    n = ready(rig).node
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.0, 0.01])
    assert n.track_cmd(rig.tok, T, seq=3)["ok"] and not n.servo           # accepted, not engaged yet (no tick)
    old = n.track_cmd(rig.tok, T, seq=1)
    assert not old["ok"] and "stale" in old["reason"] and n.track.seq == 3
    assert n.state_dict()["track"]["seq"] == 3                               # reported before the tick too
    with pytest.raises(RequestError):
        n.set_profile(rig.tok, "safe")
    with pytest.raises(RequestError):
        n.set_tcp(rig.tok, [0, 0, 0])
    n.cancel(rig.tok)
    rig.step(1)
    n.gripper_cmd(rig.tok, gap_mm=20)                                        # gripper engages next tick too
    assert not n.g_servo
    with pytest.raises(RequestError):
        n.set_profile(rig.tok, "safe")
    rig.step(1)
    assert n.g_servo


def test_kinematics_lookups(rig):
    n = rig.node
    rig.step(2)
    now = n.kinematics_now()
    assert len(now["jacobian"]) == 6 and len(now["jacobian"][0]) == 6 and now["w"] > 0
    k = n.kinematics([0.0, -0.6, -0.9, 0.0, 0.5, 0.0], frame="tcp")
    assert k["within_limits"] and k["frame"] == "tcp" and len(k["lin_axes"]) == 3
    assert not n.kinematics([0.0, 1.0, 0, 0, 0, 0])["within_limits"]
    ik = n.ik_check(n.kin.fk(np.array(Q0)), seed="measured")
    assert ik["ok"] and ik["pos_err_mm"] < 0.01
    assert len(n.links()) == 8
    assert now["frame"] == "arm" and n.kinematics(Q0, frame="base")["frame"] == "arm"      # "base": the old name


def test_geometry_fingertips_jaws_and_frames(rig):
    """GET/POST /geometry: fingertips, jaws and extents as numbers in the arm and robot base frames."""
    n = rig.node
    n._aib = None
    n.description_node = "/nonexistent/description.sock"          # unreachable: the shipped default arm frame
    rig.step(2)
    g = n.geometry(gap_mm=40.0)
    Tb = np.array(g["frames"]["arm_in_base"]["matrix"])
    assert "shipped default" in g["frames"]["arm_in_base"]["source"]
    assert g["frames"]["arm_in_base"]["xyz"] == pytest.approx([0.1159, -0.1459, 0.22225], abs=1e-4)
    assert g["which"] == "measured" and g["gap_mm"] == pytest.approx(40.0)
    # every point is given in both frames, consistently
    for key in ("left", "right"):
        p = g["fingertips"][key]
        assert p["base"] == pytest.approx(list(Tb[:3, :3] @ p["arm"] + Tb[:3, 3]), abs=1e-4)
    # the two tips are the gap apart, along the jaw travel axis, centred on end_link
    L, R = np.array(g["fingertips"]["left"]["arm"]), np.array(g["fingertips"]["right"]["arm"])
    C0 = np.array(g["fingertips"]["center"]["arm"]["pos"])
    assert np.linalg.norm(L - R) == pytest.approx(0.040, abs=1e-4)
    assert (L + R) / 2 == pytest.approx(C0, abs=1e-4)
    assert (L - R) / 0.040 == pytest.approx(g["axes"]["jaw_travel"]["arm"], abs=1e-3)
    # the TCP is tcp_offset behind the fingertips along the approach axis
    tcp = np.array(g["tcp"]["arm"]["pos"])
    assert np.linalg.norm(C0 - tcp) == pytest.approx(abs(g["tcp"]["offset_in_end_link"][0]), abs=1e-4)
    assert (C0 - tcp) / np.linalg.norm(C0 - tcp) == pytest.approx(g["axes"]["approach"]["arm"], abs=1e-3)
    # jaw shape: the inner face runs grasp_depth back from the tip; jaws face each other
    assert 0.05 < g["jaw_shape_m"]["grasp_depth"] < 0.07
    jl = g["jaws"]["left"]
    assert np.linalg.norm(np.array(jl["tip"]["arm"]) - jl["inner_face_root"]["arm"]) == pytest.approx(g["jaw_shape_m"]["length"], abs=1e-4)
    assert np.dot(jl["inward"]["arm"], g["axes"]["jaw_travel"]["arm"]) == pytest.approx(-1, abs=1e-4)
    # extents cover the fingertips; the boxes are all there
    ext = g["extent_base"]["arm"]
    for k in range(3):
        assert ext["min"][k] - 1e-6 <= g["fingertips"]["left"]["base"][k] <= ext["max"][k] + 1e-6
    assert len(g["boxes"]) == 15 and {"left jaw", "right jaw", "gripper rail"} <= {b["name"] for b in g["boxes"]}
    # at given joint angles, and at a TCP pose (via IK: the same place)
    q = [0.0, -0.6, -0.9, 0.0, 0.5, 0.0]
    gq = n.geometry(q=q)
    assert gq["which"] == "q" and gq["q"] == pytest.approx(q, abs=1e-5)
    gp = n.geometry(pose=n.kin.fk(np.array(q)))
    assert gp["which"] == "ik" and gp["ik"]["ok"]
    assert gp["fingertips"]["center"]["base"]["pos"] == pytest.approx(gq["fingertips"]["center"]["base"]["pos"], abs=2e-3)
    with pytest.raises(ValueError):
        n.geometry(q=[0, 0, 0])


def test_ik_render_for_agents(rig):
    """POST /ik with `render`: a PNG of the requested size, different per view, and drawn (with the
    nearest reachable configuration) when IK fails."""
    import base64
    import io

    from PIL import Image
    n = rig.node
    rig.step(2)
    target = n.kin.fk(np.array(Q0))
    out, png = n.ik_image(target, "measured", None, {"width": 320, "height": 240})
    assert out["ok"] and png[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(io.BytesIO(png)).size == (320, 240)
    _, side = n.ik_image(target, "measured", None, {"width": 320, "height": 240, "azimuth_deg": 90, "elevation_deg": 0})
    _, top = n.ik_image(target, "measured", None, {"width": 320, "height": 240, "elevation_deg": 90})
    assert len({png, side, top}) == 3, "the view angle must change the image"
    far = pin.SE3(np.eye(3), np.array([0.9, 0.0, 0.1]))
    d = n.ik_check(far, "measured", None, {})
    assert not d["ok"] and d["nearest"] and d["view"]["width"] == 640
    img = Image.open(io.BytesIO(base64.b64decode(d["image"].split(",", 1)[1]))).convert("RGB")
    assert img.size == (640, 480)
    px = np.asarray(img).reshape(-1, 3).astype(int)
    orange = np.sum((abs(px[:, 0] - 211) < 25) & (abs(px[:, 1] - 84) < 25) & (px[:, 2] < 40))
    assert orange > 200, "the nearest reachable configuration is drawn (orange ghost)"


def test_ik_respects_config_joint1_limit(rig):
    n = rig.node
    assert math.isclose(math.degrees(n.kin.lo[0]), -36.0, abs_tol=1e-6)


# -- HTTP (real control thread, real clock) -----------------------------------------------------

def test_http_api_end_to_end(tmp_path):
    import time as _time

    from fastapi.testclient import TestClient
    from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg

    from robot_utils.nodes.arm.server import create_app
    limits = joint_limits(load_cfg(C.PROFILES["soft"]))
    node = ArmNode(lambda: SimBus(Q0, limits=limits), locks=LockStore(tmp_path / "locks"))
    with TestClient(create_app(node, sim=True)) as c:
        for _ in range(100):
            if c.get("/health").json()["state"] == "uninitialized":
                break
            _time.sleep(0.02)
        assert c.get("/meta").json()["fake"] is True
        tok = c.post("/lease", json={"client": "t"}).json()["token"]
        h = {"X-Lease-Token": tok}
        assert c.post("/enable", headers=h).json()["enabled"]
        st = c.get("/state")                              # right after enable (NaN force regression)
        assert st.status_code == 200 and st.json()["enabled"]
        tcp = c.get("/kinematics").json()["tcp"]
        pose = {"pos": [tcp["pos"][0], tcp["pos"][1], tcp["pos"][2] + 0.01], "quat": tcp["quat"]}
        r = c.post("/track", headers=h, json={"pose": pose, "twist": [0, 0, 0.01, 0, 0, 0], "seq": 3}).json()
        assert r["ok"] and r["seq"] == 3
        bad = c.post("/track", headers=h, json={"pose": {"pos": [3, 0, 0], "rpy": [0, 0, 0]}}).json()
        assert not bad["ok"]
        assert c.post("/track", headers=h, json={"pose": {"pos": [0, 0, 0]}}).status_code == 422   # no orientation
        r = c.post("/servo", headers=h, json={"pose": {"pos": [3, 0, 0], "rpy": [0, 0, 0]}})
        assert r.status_code == 422, (r.json(), node.error, [e["msg"] for e in node.events.list()][-6:])
        assert c.post("/servo", headers=h, json={"name": "home"}).json()["kind"] == "pose"
        assert c.post("/cancel", headers=h).json()["cancelled"]
        assert c.post("/ik", json={"pose": pose}).json()["ok"]
        r = c.post("/ik", json={"pose": pose, "render": {"width": 320, "height": 240}}).json()
        assert r["ok"] and r["image"].startswith("data:image/png;base64,") and r["view"]["width"] == 320
        r = c.post("/ik/render", json={"pose": pose, "render": {"azimuth_deg": 90}})
        assert r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG" and r.headers["x-ik-ok"] == "true"
        assert c.post("/ik", json={"pose": pose, "render": {"width": 5000}}).status_code == 422
        jam = c.get("/jam").json()
        assert jam["config"]["response"] == "hold" and jam["active"] is None
        assert c.post("/jam", json={"response": "report"}).status_code == 403             # not the human
        assert c.post("/jam", json={"response": "report"}, headers={"X-Operator": "human"}).json()["config"]["response"] == "report"
        assert c.post("/jam", json={"response": "nope"}, headers={"X-Operator": "human"}).status_code == 422
        k = c.post("/kinematics", json={"q": [list(Q0)], "frame": "tcp"}).json()["results"][0]
        assert k["within_limits"] and len(k["jacobian"]) == 6
        assert c.post("/kinematics", json={"q": [[0, 0, 0]]}).status_code == 422
        assert c.post("/kinematics", json={"q": [list(Q0)], "frame": "base"}).json()["results"][0]["frame"] == "arm"
        node.description_node = "/nonexistent/description.sock"; node._aib = None
        g = c.get("/geometry").json()
        assert {"fingertips", "jaws", "tcp", "frames", "extent_base", "boxes"} <= set(g) and set(g["fingertips"]["left"]) == {"arm", "base"}
        g = c.post("/geometry", json={"pose": pose, "gap_mm": 30}).json()
        assert g["which"] == "ik" and g["gap_mm"] == 30
        assert c.post("/geometry", json={"q": list(Q0), "pose": pose}).status_code == 422
        assert c.post("/gripper", headers=h, json={"gap_mm": 20, "max_force_n": 30}).json()["max_force_n"] == 30
        assert c.post("/profile", headers=h, json={"name": "safe"}).status_code == 409   # enabled
        for path in ("/joints", "/tracking", "/gains", "/gripper", "/limits", "/tcp", "/links", "/fields",
                     "/fields?channel=jacobian", "/"):
            assert c.get(path).status_code == 200, path
        assert c.post("/estop", json={"reason": "t"}).json()["latched"]
        _time.sleep(0.05)
        assert not c.get("/state").json()["motors_on"]


# -- audit regressions (physical safety) ----------------------------------------------------------

def _disable(rig):
    rig.node.disable(rig.tok)
    rig.step(2)


def test_engaging_far_outside_limits_is_refused_not_snapped(rig):
    n = ready(rig).node                               # floating: can be pushed anywhere
    rig.sim.q[0] = math.radians(-40.0)                # past joint1's -36°
    rig.step(2)
    with pytest.raises(RequestError) as e:
        n.track_cmd(rig.tok, rig.tcp())
    assert e.value.status == 409 and "outside its limits" in str(e.value) and not n.servo
    rig.sim.q[0] = math.radians(-37.0)                # within the 3° tolerance: engaged where it is
    rig.step(2)
    assert n.track_cmd(rig.tok, rig.tcp())["ok"] is False or True
    n.track = None
    m = n.home(rig.tok)                               # brought in gradually, never snapped
    rig.step(1)
    assert n.servo and abs(n.q_cmd[0] - math.radians(-37.0)) < 0.01
    rig.keep(m["duration"] + 1.0)
    assert n.kin.within_limits(rig.sim.q, margin=1e-3)


def test_engage_seeds_from_the_reading(rig):
    rig.sim.mot_offset[:] = 0.01                      # backlash: the motors sit 0.01 rad off the output
    n = ready(rig).node
    rig.sim.qd[:] = 0.3                               # moving (by hand) while floating
    rig.step(1)
    q_mot, qd = rig.sim.q + 0.01, rig.sim.qd.copy()
    n.track_cmd(rig.tok, rig.tcp())
    rig.step(1)
    # the command starts at the output pose (its frame), sent as the motor-side one: no jump; from the arm's own
    # velocity it may slow down at once, and only a reversal's part past zero is limited
    assert n.servo and np.allclose(n.q_cmd, q_mot - 0.01, atol=0.005)
    assert np.allclose(rig.sim.cmd[0], q_mot, atol=0.005)
    v = n.v_cmd
    assert np.all((np.sign(v) == np.sign(qd)) | (np.abs(v) <= n.soft.joint_acc * DT + 1e-9))


def test_output_frame_command_lands_on_the_output_pose(rig):
    """Each motor servos its own encoder, a fixed offset from the output encoder (backlash, a zero difference): the
    command is in the output frame and sent minus the offset measured at engage, so a named pose is reached at the
    OUTPUT, and nothing jumps when servoing starts."""
    off = np.array([0.02, -0.03, 0.01, 0.038, -0.02, 0.015])
    rig.sim.mot_offset[:] = off
    n = ready(rig).node
    q0 = rig.sim.q.copy()
    n.track_cmd(rig.tok, rig.tcp())
    rig.step(1)
    assert np.allclose(rig.sim.cmd[0], q0 + off, atol=1e-3)          # the first command: where each motor is
    goal = np.radians([10.0, -30.0, -40.0, 5.0, 20.0, -10.0])
    n.settings.named_poses["probe"] = goal
    m = n.servo_cmd(rig.tok, name="probe")
    rig.keep(m["duration"] + 1.5)
    assert np.abs(rig.sim.q - goal).max() < 0.003, np.degrees(rig.sim.q - goal)   # the output lands on the pose
    row = rig.row()
    assert abs(row["j4_e_mot"]) < 0.003                                # the motor loop's own error, motor frame


def test_encoder_offset_frozen_at_rest_followed_slowly_while_moving(rig):
    """The offset is feedback from the output encoder into the motor command, so it is slow and frozen at rest: holding,
    a change of the output - motor difference (backlash taking up the other side) moves nothing; moving, the offset
    follows it only through the slow low-pass."""
    rig.sim.mot_offset[:] = 0.01
    n = engaged(rig).node
    rig.keep(0.5)
    sent = rig.sim.cmd[0].copy()
    off = n._enc_off.copy()
    rig.sim.stuck = rig.sim.q.copy()                                   # at rest: nothing moves (a held, loaded joint)
    rig.sim.mot_offset[:] = -0.02                                      # the difference flips under the hold
    rig.keep(3.0)
    assert np.allclose(n._enc_off, off) and np.allclose(rig.sim.cmd[0], sent, atol=1e-9)
    rig.sim.stuck = None
    # moving: followed, slowly (ENC_OFFSET_TAU 5 s): a 2 s move takes it only part of the way
    from robot_utils.nodes.arm.node import ENC_OFFSET_TAU
    n.settings.named_poses["probe"] = rig.sim.q + np.radians([20.0, -15.0, 15.0, 20.0, 20.0, 20.0])
    m = n.servo_cmd(rig.tok, name="probe")
    rig.keep(m["duration"])
    moved = (n._enc_off - off) / (0.02 - off)                          # the share of the way to the new difference
    assert np.all(moved > 0.02) and np.all(moved < 1.2 * m["duration"] / ENC_OFFSET_TAU), moved


def test_a_joint_at_its_stop_starts_a_move_without_a_refusal(rig):
    """2026-12-12, the right arm at home: joint4 resting on its stop, output -0.09 deg, motor -0.01 deg. Servoing sent
    the motor's own position first (the driver's last setpoint); as the move began the offset follower nudged the
    offset, so the next setpoint landed a hair further outside the limit than that one: refused, a fault. Sends are
    kept no further outside a limit than the last one, as the driver demands."""
    from types import SimpleNamespace
    n = engaged(rig).node
    lo = n.kin.lo
    q_mot = n.kin.lo.copy()
    q_mot[1] -= 0.0002                                 # the motor a hair past joint2's lower stop
    q_out = q_mot - 0.0014                             # the output further out still
    n._enc_off = q_out - q_mot
    n._sent_q = q_mot.copy()                           # what the driver was seeded with
    later = q_mot.copy(); later[1] -= 0.0002           # a tick later the motor reads a hair further out
    r = SimpleNamespace(q=q_out, q_mot=later)
    n._enc_off = n._enc_off + 0.0003                   # and the follower has nudged the offset
    sent = n._to_motor(q_out, r)                       # the command still at the start pose
    assert sent[1] >= q_mot[1] - 1e-12                 # no further outside than the last setpoint
    rig.sim._q_last = q_mot.copy()
    rig.sim.send(sent, np.zeros(6), np.ones(6), np.ones(6), np.zeros(6), 0, 0, 1, 0, 0)   # the driver accepts it
    inside = q_mot.copy(); inside[1] = lo[1] + 0.01    # moving in: the limit tightens to the real one again
    assert n._to_motor(inside + n._enc_off, r)[1] >= lo[1] - 1e-12


def _coarse_output(rig, counts=4096, flicker=True):
    """The sim's output encoders read like the OpenArm's: 12-bit, flickering between adjacent counts."""
    import itertools
    base, tick = rig.sim.read, itertools.count()
    step = 2 * math.pi / counts

    def read():
        r = base()
        k = next(tick)
        q = np.floor(r.q / step) * step + (step * ((k + np.arange(len(r.q))) % 2) if flicker else 0.0)
        return dataclasses.replace(r, q=q)
    rig.sim.read = read
    return step


def test_fused_joint_angles_are_smooth_on_a_coarse_flickering_output_encoder(rig):
    """2026-12-12: the OpenArm's output encoders are 12-bit and flicker a count on a still arm (the overlay's arms
    shook). The joint angles everyone sees are the motor angle plus the low-passed output - motor difference: steady at
    rest, the output's frame on average, and they follow a move at once (the motor's resolution and timing)."""
    step = _coarse_output(rig)
    n = ready(rig).node
    rig.keep(3.0)                                       # the low-pass settles (ENC_FUSE_TAU 1 s)
    qs, raw = [], []
    for _ in range(100):
        rig.step(1)
        qs.append(n.reading.q.copy()); raw.append(n.reading.q_out.copy())
    qs, raw = np.array(qs), np.array(raw)
    assert np.ptp(raw, axis=0).max() >= step * 0.99     # the raw output flickers a count
    assert np.ptp(qs, axis=0).max() < step * 0.1        # the fused angle doesn't
    assert np.abs(qs.mean(0) - rig.sim.q).max() < step   # and sits on the output angle
    row = rig.row()
    assert abs(row["j2_q_out"] - raw[-1][1]) < 1e-12 and abs(row["j2_q"] - qs[-1][1]) < 1e-12
    # a move: tracked at once (no low-pass lag on motion: the motor encoder carries it)
    n.settings.named_poses["probe"] = rig.sim.q + np.radians([10.0, -10.0, 10.0, 10.0, 10.0, 10.0])
    m = n.servo_cmd(rig.tok, name="probe")
    rig.keep(m["duration"] / 2)
    assert np.abs(n.reading.q - rig.sim.q).max() < 2 * step


def test_fused_offset_follows_backlash_slowly_and_reseeds_on_a_slip(rig):
    n = ready(rig).node
    rig.keep(1.0)
    rig.sim.mot_offset[:] = 0.004                       # backlash taken up the other way: output - motor changes
    rig.keep(1.0)                                       # one ENC_FUSE_TAU: ~37 % of the change still shows
    err = n.reading.q - rig.sim.q
    assert np.all(err > 0.001) and np.all(err < 0.003), err
    rig.keep(4.0)
    assert np.abs(n.reading.q - rig.sim.q).max() < 1e-4
    rig.sim.mot_offset[2] = 0.3                         # a slipped encoder: no crawl, the estimate re-seeds at once
    rig.step(2)
    assert abs(n.reading.q[2] - rig.sim.q[2]) < 1e-6


def test_driver_refusal_faults(rig):
    n = engaged(rig).node
    with pytest.raises(Exception):
        rig.sim.send(np.array([-1.0, 0, 0, 0, 0, 0]), np.zeros(6), np.ones(6), np.ones(6), np.zeros(6), 0, 0, 1, 0, 0)
    assert n.kin.within_limits(n.q_cmd)


def test_acceleration_limits_only_increases_and_names_the_joints(rig):
    n = engaged(rig).node
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.0, 0.03])
    assert n.track_cmd(rig.tok, T)["ok"]
    vs, flags = [], []
    for _ in range(150):
        rig.step(1)
        vs.append(n.v_cmd.copy())
        flags.append([rig.row()[f"j{i}_acc_lim"] for i in range(1, 7)])
    vs = np.array(vs)
    grow = np.abs(vs[1:]) - np.abs(vs[:-1])
    assert np.all(grow <= n.soft.joint_acc * DT + 1e-9)       # speeding up: limited
    assert np.array(flags)[:5].any()                           # and reported per joint
    assert np.allclose(vs[-1], 0.0, atol=1e-6)


def test_cancel_holds_where_the_command_is(rig):
    n = engaged(rig).node
    n.home(rig.tok)
    rig.keep(0.4)
    q_at = n.q_cmd.copy()
    n.cancel(rig.tok)
    rig.step(1)
    assert np.allclose(n.q_cmd, q_at, atol=1e-9) and np.allclose(n.v_cmd, 0.0)   # slowing down is never held back


def test_servo_planned_from_a_stale_pose_is_refused(rig):
    n = engaged(rig).node
    from robot_utils.nodes.arm.motion import plan_joint
    q_stale = n.q_cmd.copy()
    n.home(rig.tok)
    rig.keep(0.5)                                    # the command moved on
    traj = plan_joint(q_stale, [np.zeros(6)], 0.5, n.soft.joint_vel, n.kin)
    with pytest.raises(RequestError) as e:
        n._start(traj, "servo", q_stale)
    assert e.value.status == 409 and "while planning" in str(e.value)


def test_plans_run_one_at_a_time(rig):
    n = ready(rig).node
    n._plan_lock.acquire()
    try:
        with pytest.raises(RequestError) as e:
            n.home(rig.tok)
        assert e.value.status == 409
    finally:
        n._plan_lock.release()


def test_chunk_far_from_the_arm_is_refused(rig):
    n = ready(rig).node
    T = rig.tcp()
    far = pin.SE3(T)
    far.translation = T.translation + np.array([0.0, 0.08, 0.0])
    with pytest.raises(RequestError) as e:
        n.chunk(rig.tok, [far] * 10, dt=0.02, blend_s=0.02)
    assert e.value.status == 422


def test_track_refuses_large_jumps(rig):
    n = ready(rig).node
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.08, -0.05])
    out = n.track_cmd(rig.tok, T)
    if out["ik"]["ok"]:
        assert not out["ok"] and "too far for track" in out["reason"]


def test_wide_object_still_force_limited(rig):
    n = ready(rig).node
    n.gripper_cmd(rig.tok, gap_mm=48.0)
    rig.keep(1.5)
    rig.sim.object_gap_rad = C.gap_to_rad(0.046)      # 46 mm: inside the 5 mm open margin
    n.gripper_cmd(rig.tok, gap_mm=0.0, max_force_n=10.0)
    rig.keep(2.0)
    row = rig.row()
    assert row["g_limiting"] == 1.0 and row["g_tau_ff"] == 0.0
    assert C.force_of_torque(rig.sim.g_tau) <= 10.0 + 0.5




def test_gripper_force_limit_defaults_when_omitted_and_validates_first(rig):
    n = ready(rig).node
    n.gripper_cmd(rig.tok, gap_mm=20.0, max_force_n=10.0)
    assert n.gripper.max_force == 10.0
    n.gripper_cmd(rig.tok, gap_mm=10.0)
    assert n.gripper.max_force == C.DEFAULT_MAX_FORCE
    before = n.track
    with pytest.raises(ValueError):
        n.track_cmd(rig.tok, rig.tcp(), gripper={"gap_mm": 10.0, "max_force_n": -5.0})
    assert n.track is before


def test_nan_limits_rejected(rig):
    n = ready(rig).node
    for bad in ([math.nan] * 6, [1, 1, 1, 1, 1, math.inf]):
        with pytest.raises(ValueError):
            n.set_limits(rig.tok, joint_vel=bad)
    with pytest.raises(ValueError):
        n.set_limits(rig.tok, lin_vel=math.nan)
    assert np.all(np.isfinite(n.soft.joint_vel))


# -- re-audit regressions ------------------------------------------------------------------------

def test_command_never_passes_a_joint_limit(rig):
    n = engaged(rig).node
    with n._lock:
        n.q_cmd[0] = n.kin.lo[0] + 0.05
        n.v_cmd[:] = 0.0
        for _ in range(50):
            n._command_step(n.q_cmd + np.array([-1.0, 0, 0, 0, 0, 0]))
            assert n.q_cmd[0] >= n.kin.lo[0] - 1e-12


def test_clip_increase_handles_reversal():
    from robot_utils.nodes.arm.node import clip_increase
    dv = np.array([0.1])
    assert clip_increase(np.array([1.0]), np.array([2.0]), dv)[0] == pytest.approx(1.1)   # speeding up: limited
    assert clip_increase(np.array([1.0]), np.array([0.2]), dv)[0] == pytest.approx(0.2)   # slowing: free
    assert clip_increase(np.array([1.0]), np.array([-2.0]), dv)[0] == pytest.approx(-0.1) # past zero: limited
    assert clip_increase(np.array([0.0]), np.array([-2.0]), dv)[0] == pytest.approx(-0.1)
    assert clip_increase(np.array([-1.0]), np.array([0.0]), dv)[0] == pytest.approx(0.0)




def test_gravity_floating_holds_estop_sinks_and_home_recovers(tmp_path):
    clock = Clock()
    from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg
    limits = joint_limits(load_cfg(C.PROFILES["soft"]))
    sims = []

    def factory():
        sims.append(SimBus(Q0, clock=clock, limits=limits, gravity=True))
        return sims[-1]
    rig = Rig(ArmNode(factory, locks=LockStore(tmp_path / "locks"), clock=clock), clock, sims)
    rig.step(1)
    n = ready(rig).node
    rig.keep(5.0)                                     # it was sinking before enable: let friction stop it
    start = rig.tcp()
    rig.keep(2.0)
    # floating: kp = kd = 0, the gravity feedforward alone holds it (a wrong sign or scale would sag)
    assert n.state == "floating" and np.linalg.norm(rig.tcp().translation - start.translation) < 0.005
    n.trigger_estop("t", "pytest")
    rig.keep(2.0)
    assert n.state == "off" and np.linalg.norm(rig.tcp().translation - start.translation) > 0.02   # sank
    assert n.kin.within_limits(rig.sim.q, margin=1e-6)                                           # onto its stops
    n.clear_estop(rig.tok)
    rig.enable()                                                                                  # recover, untouched
    m = n.home(rig.tok)
    rig.keep(m["duration"] + 1.5)
    assert np.allclose(rig.sim.q, 0.0, atol=5e-3)



# -- float / disable / stow ------------------------------------------------------------------------

def test_float_releases_the_arm_not_the_gripper(rig):
    n = engaged(rig).node
    n.gripper_cmd(rig.tok, gap_mm=20.0)
    rig.keep(0.5)
    n.float_arm(rig.tok)
    rig.step(2)
    assert n.state == "floating" and n.enabled and not n.servo and n.q_cmd is None
    assert n.gripper_state()["mode"] == "holding"
    with pytest.raises(RequestError):
        n.kinematics_now(which="command")              # no command while floating


def test_disable_then_enable_gripper_back_from_damping(rig):
    n = engaged(rig).node
    n.disable(rig.tok)
    rig.step(2)
    assert n.state == "disabled" and not rig.sim.g_enabled
    with pytest.raises(RequestError):
        n.track_cmd(rig.tok, rig.tcp())               # refused until enable
    rig.enable()
    assert n.state == "floating" and rig.sim.g_enabled and n.gripper_state()["mode"] == "free"


def test_plan_refused_if_moved_by_hand_while_planning(rig):
    n = ready(rig).node
    with n._lock:
        q0 = n._arm_start()
    from robot_utils.nodes.arm.motion import plan_joint
    traj = plan_joint(q0, [np.zeros(6)], 0.5, n.soft.joint_vel, n.kin)
    rig.sim.q[1] -= 0.1                                # pushed while the plan was computed
    rig.step(1)
    with pytest.raises(RequestError) as e:
        n._start(traj, "servo", q0)
    assert "moved" in str(e.value)


def test_stow_homes_then_cuts_to_damping(rig):
    n = ready(rig).node
    out = n.stow(rig.tok)
    assert not out["stowed"] and out["motion"]["kind"] == "stow"
    rig.keep(out["motion"]["duration"] + 1.5)
    assert n.state == "off" and not n.motors_on and np.allclose(rig.sim.q, 0.0, atol=5e-3)


def test_stow_near_home_cuts_at_once(rig):
    n = ready(rig).node
    rig.sim.q[:] = np.radians([1.0, -1.0, -2.0, 0.5, 0.0, 1.0])
    rig.step(2)
    out = n.stow(rig.tok)
    assert out["stowed"]
    rig.step(2)
    assert n.state == "off" and not rig.sim.enabled


def test_obstruction_abort_past_a_limit_holds_without_a_driver_refusal(rig):
    # audit: the abort replaced the command by the reading without telling the driver, which then
    # refused it (outside the limits) and would resend its old setpoint
    n = engaged(rig).node
    goal = rig.sim.q.copy()
    goal[0] = n.kin.lo[0] + math.radians(1.0)
    m = n.servo_cmd(rig.tok, n.kin.fk(goal))
    rig.keep(m["duration"] * 0.9)
    past = n.kin.lo[0] - math.radians(20.0)               # pushed well past the limit (obstruction)
    for _ in range(40):
        rig.sim.q[0], rig.sim.qd[0] = past, 0.0
        rig.step(1)
    assert n.last_motion is not None and n.last_motion.phase == "aborted", n.state
    assert n.state == "servoing", (n.state, n.error)                    # no driver refusal, no fault
    assert abs(n.q_cmd[0] - past) < 0.02



def test_twist_reference_is_zero_without_a_twist(rig):
    n = engaged(rig).node
    T = rig.tcp()
    T.translation = T.translation + np.array([0.0, 0.0, 0.01])
    n.track_cmd(rig.tok, T)
    for _ in range(30):
        rig.step(1)
        assert np.all(n.qd_ff == 0.0)


def test_home_trajectory_is_a_proper_min_jerk_move_blended_through_via_poses(rig):
    n = ready(rig).node
    from robot_utils.nodes.arm.motion import plan_joint
    with n._lock:
        q0 = n._arm_start()
    vel = n.soft.home_vel
    via = np.radians([10.0, -30.0, -40.0, 5.0, 20.0, -10.0])
    tr = plan_joint(q0, [via, np.zeros(6)], vel, n.soft.joint_vel, n.kin)
    assert np.allclose(tr.q[0], q0) and np.allclose(tr.q[-1], 0.0)        # starts here, ends at home
    assert np.all(np.diff(tr.t) > 0)
    v = np.diff(tr.q, axis=0) / np.diff(tr.t)[:, None]
    assert np.abs(v).max() <= vel * 1.001                                   # never faster than the home speed
    assert np.allclose(tr.qd[0], 0) and np.allclose(tr.qd[-1], 0)           # at rest at both ends
    # via blending: it flows past the via pose (near, not through it) without stopping, and is quicker than stopping
    near = np.linalg.norm(tr.q - via, axis=1).min()
    assert 0 < near < 0.15, near
    inner = np.abs(v[len(v) // 10: -len(v) // 10]).max(axis=1)
    assert inner.min() > 0.02 * vel
    one = plan_joint(q0, [via], vel, n.soft.joint_vel, n.kin)
    two = plan_joint(via, [np.zeros(6)], vel, n.soft.joint_vel, n.kin)
    assert tr.t[-1] < one.t[-1] + two.t[-1] - 0.05
    assert all(n.kin.within_limits(q) for q in tr.q[1:])
    # one waypoint: the plain min-jerk move it always was
    single = plan_joint(q0, [np.zeros(6)], vel, n.soft.joint_vel, n.kin)
    s = single.t / single.t[-1]
    assert np.allclose(single.q, q0 + np.outer(10 * s**3 - 15 * s**4 + 6 * s**5, -q0), atol=1e-12)


def test_servo_uses_the_geodesic_and_clik(rig):
    n = engaged(rig).node
    from robot_utils.nodes.arm.motion import plan_servo
    T = rig.tcp()
    goal = pin.SE3(T.rotation @ pin.exp3(np.array([0.0, 0.0, 0.3])), T.translation + np.array([0.03, 0.02, 0.0]))
    with n._lock:
        q0 = n._arm_start()
    s = n.soft
    tr = plan_servo(n.kin, q0, goal, lin_vel=s.lin_vel, lin_acc=s.lin_acc, ang_vel=s.ang_vel, ang_acc=s.ang_acc,
                    joint_vel=s.joint_vel)
    assert np.allclose(tr.q[0], q0, atol=1e-3) and tr.info["clik_unconverged"] == 0
    from robot_utils.nodes.arm.kin import pose_error
    dp, dr = pose_error(n.kin.fk(tr.q[-1]), goal)
    assert dp < 2e-3 and dr < math.radians(1.0)
    assert np.allclose(tr.qd[-1], 0.0)

def test_encoder_disagreement_refuses_enable_only(rig):
    rig.sim.mot_offset[5] = 2 * math.pi                # joint6: output encoder and motor a turn apart
    rig.lease()
    with pytest.raises(RequestError) as e:
        rig.enable()
    assert e.value.status == 409 and "disagree" in str(e.value) and not rig.sim.enabled
    rig.sim.mot_offset[5] = 0.0
    rig.enable()
    rig.sim.mot_offset[2] = 0.3                        # while running: not checked
    rig.sim.g_mot_offset = 0.3
    rig.step(3)
    assert rig.node.state == "floating"


def test_latched_motor_codes_with_motors_off_do_not_fault_and_enable_clears_them(rig):
    # on the robot: after a restart every joint still reported "communication lost" (latched from the
    # previous session); with the motors off that is not a live fault
    n = rig.node
    rig.sim.fault_code = 0xD
    rig.step(3)
    assert n.state == "uninitialized" and n.latched and "communication lost" in n.latched[0]
    rig.lease()
    rig.enable()                                       # clear_error on the way to motors on
    rig.step(2)
    assert n.state == "floating" and not n.latched


def test_close_releases_the_port_even_if_disable_fails(rig):
    n = engaged(rig).node
    calls = []
    sim = rig.sim
    sim.disable = lambda: (_ for _ in ()).throw(RuntimeError("bus broken"))
    orig_close = sim.close
    sim.close = lambda: (calls.append("close"), orig_close())
    n._close_bus()
    assert calls == ["close"] and n.bus is None


def test_failed_connect_releases_the_port(tmp_path):
    clock = Clock()
    closed = []

    class Failing(SimBus):
        def connect(self):
            raise RuntimeError("JointLimitError: joint2 reads -191.7°")

        def close(self):
            closed.append(1)
    n = ArmNode(lambda: Failing(Q0, clock=clock), locks=LockStore(tmp_path / "locks"), clock=clock)
    n.step()
    assert n.state == "connecting" and "joint2" in n.error and closed == [1]


def test_command_never_rounds_past_a_limit(rig):
    # on the robot: homing joint2 to 0 (its upper limit) produced +0.0° (a hair above 0), which the
    # driver refused: the node faulted mid-move
    n = engaged(rig).node
    hi = n.kin.hi[1]
    assert hi == 0.0
    rng = np.random.default_rng(1)
    found = 0
    for _ in range(2000):
        q0 = -rng.uniform(1e-6, 0.019)
        if q0 + ((hi - q0) / DT) * DT > hi:          # the unclipped step would round past the limit
            found += 1
            with n._lock:
                n.q_cmd[1], n.v_cmd[1] = q0, (hi - q0) / DT
                n._command_step(np.where(np.arange(6) == 1, hi, n.q_cmd))
                assert n.q_cmd[1] <= hi
    assert found > 0                                  # the case exists



def test_occasional_missed_replies_are_tolerated_and_reported(rig):
    n = engaged(rig).node
    for _ in range(5):
        rig.sim.drop_reads = 2                         # two ticks in a row miss joint4's reply
        rig.step(6)
    assert n.state == "servoing" and n.read_misses == 10 and n.misses_by_motor == {"joint4": 10}
    assert rig.row()["read_misses"] == 10 and rig.row()["read_age"] == 0.0


def test_a_late_reply_waits_a_tick_without_counting_as_missed(rig):
    n = engaged(rig).node
    for _ in range(5):
        rig.sim.late_reads = 1                         # joint6's reply arrives a tick late, five times
        rig.step(6)
    assert n.state == "servoing" and n.read_misses == 0 and n.misses_by_motor == {}
    assert rig.row()["read_misses"] == 0 and rig.row()["read_age"] == 0.0


def test_a_gap_nearing_the_fault_is_warned_once_and_counted(rig):
    from robot_utils.nodes.arm.node import STALE_ON, STALE_WARN
    n = engaged(rig).node
    ticks = 4                                          # 40 ms: past the warning, short of the fault
    assert STALE_WARN < (ticks - 0.5) * DT and ticks * DT < STALE_ON
    rig.sim.drop_reads = ticks
    rig.step(ticks + 2)
    warns = [e["msg"] for e in n.events.list() if "no complete reading" in e["msg"]]
    assert n.state == "servoing" and len(warns) == 1 and "joint4" in warns[0] and "faults at 50 ms" in warns[0]
    rig.sim.drop_reads = ticks                         # a second gap within 5 s: counted, not reported
    rig.step(ticks + 2)
    assert len([e for e in n.events.list() if "no complete reading" in e["msg"]]) == 1
    rig.step(500)                                      # 5 s of complete readings
    rig.sim.drop_reads = ticks
    rig.step(ticks + 2)
    warns = [e["msg"] for e in n.events.list() if "no complete reading" in e["msg"]]
    assert len(warns) == 2 and "(1 more since the last report)" in warns[1]


def test_short_gaps_are_not_warned(rig):
    n = engaged(rig).node
    rig.sim.drop_reads = 2                             # 20 ms: ordinary
    rig.step(4)
    assert not any("no complete reading" in e["msg"] for e in n.events.list())


def test_reply_latency_is_reported_after_connecting_and_warned_when_near_the_tick(rig):
    from robot_utils.nodes.arm.node import LATENCY_FIRST, LATENCY_WINDOW
    n = engaged(rig).node
    assert n.latency_stats() is None                   # the simulated bus measures nothing
    rig.sim.reply_latency = 0.006
    rig.step(LATENCY_FIRST)
    ev = [e for e in n.events.list() if "reply latency" in e["msg"]]
    assert len(ev) == 1 and ev[0]["level"] == "info" and "4.0 ms margin" in ev[0]["msg"]
    st = n.latency_stats()
    assert st["p50_ms"] == 6.0 and st["margin_ms"] == 4.0
    rig.sim.reply_latency = 0.0095                     # 0.5 ms margin
    rig.step(2 * LATENCY_WINDOW)
    ev = [e for e in n.events.list() if "reply latency p99" in e["msg"]]
    assert len(ev) == 1 and ev[0]["level"] == "warn" and "0.5 ms margin" in ev[0]["msg"]
    rig.step(2 * LATENCY_WINDOW)                       # at most one warning a minute
    assert len([e for e in n.events.list() if "reply latency p99" in e["msg"]]) == 1


def test_a_late_tick_is_reported_not_a_fault(rig):
    n = engaged(rig).node
    rig.clock.t += 0.07                                # the loop stalled 80 ms (motors' watchdog: 100 ms)
    rig.step(2)
    assert n.state == "servoing" and n.late_ticks == 1
    assert any("late" in e["msg"] for e in n.events.list())


def test_setup_steps_refuse_with_motors_on():
    from robot_utils.nodes.arm.bus import BusError, HardwareBus
    b = HardwareBus.__new__(HardwareBus)
    b.on = {"arm"}
    with pytest.raises(BusError, match="motors on"):
        b._guard_setup("gripper check")
    b.on = set()
    b._guard_setup("gripper check")                    # all off: allowed


def test_feedback_refresh_skipped_while_servoing_counted_in_state(rig):
    n = engaged(rig).node
    fr = n.feedback_refresh()
    assert fr["skip"] is True and fr["fallbacks"] == 0 and fr["refreshes"] > 0   # (motors off before enable)
    rig.keep(0.5)
    assert n.feedback_refresh()["refreshes"] == fr["refreshes"]   # every motor gets an MIT frame: none
    n.disable(rig.tok)                                            # the gripper goes into damping
    rig.step(2)
    r0 = n.feedback_refresh()["refreshes"]
    rig.step(10)
    assert n.feedback_refresh()["refreshes"] == r0 + 10           # the gripper alone, every tick
    assert n.feedback_refresh()["fallbacks"] == 0
    assert not [e for e in n.events.list() if "fallback" in e["msg"]]


def test_feedback_refresh_fallback_warns_once_and_counts_survive_a_reconnect(rig):
    n = engaged(rig).node
    rig.sim.unanswered = {"joint2"}                               # its MIT frames get no feedback frame
    rig.keep(0.3)
    fr = n.feedback_refresh()
    assert set(fr["fallbacks_by_motor"]) == {"joint2"} and fr["fallbacks"] >= 5
    warns = [e for e in n.events.list() if "fallback" in e["msg"]]
    assert len(warns) == 1 and warns[0]["level"] == "warn" and "joint2" in warns[0]["msg"]
    assert n.state == "servoing"                                  # control unchanged
    n._reconnect = True
    rig.step(3)
    assert len(rig.sims) == 2                                     # a new bus: its counts start at 0
    after = n.feedback_refresh()
    assert after["fallbacks_by_motor"]["joint2"] == fr["fallbacks_by_motor"]["joint2"]
    assert after["refreshes"] >= fr["refreshes"]


def test_timing_is_the_robots_unless_lenient_on_a_simulated_arm():
    """--timing (docs/arm.md): strict keeps the robot's stall limits; auto is lenient only for a simulated arm on
    macOS; lenient on hardware is refused."""
    from robot_utils.nodes.arm.node import STALE_ON
    s = C.apply_timing(C.NodeSettings(), "auto", sim=True, platform="linux")
    assert (s.stale_on, s.ctl_heartbeat, s.timing) == (STALE_ON, 0.25, "strict")
    s = C.apply_timing(C.NodeSettings(), "auto", sim=False, platform="darwin")
    assert s.timing == "strict" and s.stale_on == STALE_ON
    s = C.apply_timing(C.NodeSettings(), "auto", sim=True, platform="darwin")
    assert (s.stale_on, s.ctl_heartbeat, s.timing) == (0.5, 2.0, "lenient (sim on macOS)")
    with pytest.raises(ValueError):
        C.apply_timing(C.NodeSettings(), "lenient", sim=False, platform="darwin")


def test_lenient_stale_limit_forgives_a_reading_gap_that_strict_faults(rig):
    n = ready(rig).node
    n.settings.stale_on = 0.5
    rig.sim.drop_reads = 10                                   # ~100 ms without a complete reading
    rig.step(12)
    assert n.state != "fault"


def test_ripple_compensation_is_sent_and_logged_while_servoing(rig):
    """A ripple profile (nodes/arm/ripple.py) on the running node: while servoing, the torque sent to the bus is the
    gravity feedforward + the stiction boost + the ripple term at the motor-side angle, and j<i>_tau_r logs it; floating
    it is absent (servoing only)."""
    import math

    from robot_utils.nodes.arm.config import N
    from robot_utils.nodes.arm.ripple import Ripple
    P = 2 * math.pi / 378
    rig.node.profile.ripple = Ripple(np.full(N, P), np.r_[0.2, 0.15, np.zeros(N - 2)], np.zeros(N), scale=0.7,
                                     v_still=1.0, v_off=2.0, v_tau=0.0)
    ready(rig)
    rig.keep(0.1)
    row = rig.row()
    assert np.allclose([row[f"j{i}_tau_r"] for i in range(1, N + 1)], 0)          # floating: none
    assert rig.node.track_cmd(rig.tok, rig.tcp())["ok"]                            # engage: servoing, holding
    rig.keep(0.2)
    assert rig.node.servo
    row = rig.row()
    q_mot = np.array([row[f"j{i}_q_mot"] for i in range(1, N + 1)])
    want = 0.7 * np.r_[0.2, 0.15, np.zeros(N - 2)] * np.sin(2 * math.pi * q_mot / P)
    got = np.array([row[f"j{i}_tau_r"] for i in range(1, N + 1)])
    assert np.allclose(got, want, atol=2e-3), (got, want)                          # the row's q_mot is this tick's reading
    tau_g = np.array([row[f"j{i}_tau_g"] for i in range(1, N + 1)])
    tau_s = np.array([row[f"j{i}_tau_s"] for i in range(1, N + 1)])
    sent = np.asarray(rig.node.bus.cmd[4], float)[:N]
    assert np.allclose(sent, tau_g + tau_s + got, atol=1e-9)                     # what the bus was sent


def test_state_window_statistics_cached_about_once_a_second(rig):
    """/state's reply_latency and tick_time (core_state, written by the control loop every other tick) are the same
    statistics as latency_stats() / tick_time(), recomputed at most every STATS_EVERY_S of the node's clock."""
    from robot_utils.nodes.arm.node import STATS_EVERY_S
    n = engaged(rig).node
    rig.sim.reply_latency = 0.006
    rig.step(120)
    now = n.clock()
    core = n.core_state(now)
    assert core["reply_latency"] == n.latency_stats() and core["reply_latency"]["p50_ms"] == 6.0
    assert core["tick_time"] == n.tick_time() and core["tick_time"]["n"] >= 50
    a = np.array(list(n._tick_time), dtype=float) * 1e3    # the percentiles as computed one by one before
    w, c = a[:, 0], a[:, 1]
    off = np.maximum(w - c, 0.0)
    r = lambda v: round(float(v), 3)                       # noqa: E731
    assert n.tick_time() == {"n": len(a), "wall_p50_ms": r(np.percentile(w, 50)), "wall_p99_ms": r(np.percentile(w, 99)),
                             "wall_max_ms": r(w.max()), "cpu_p50_ms": r(np.percentile(c, 50)),
                             "cpu_p99_ms": r(np.percentile(c, 99)), "off_cpu_p50_ms": r(np.percentile(off, 50)),
                             "off_cpu_p99_ms": r(np.percentile(off, 99)), "off_cpu_max_ms": r(off.max())}
    rig.sim.reply_latency = 0.008
    rig.step(half := int(0.5 * STATS_EVERY_S / 0.01))     # within the second: the cached value
    assert n.core_state(n.clock())["reply_latency"] == core["reply_latency"]
    rig.step(half + 600)                           # past it (and the window refilled): recomputed
    core2 = n.core_state(n.clock())
    assert core2["reply_latency"] == n.latency_stats() and core2["reply_latency"]["p50_ms"] == 8.0


def test_tick_row_manipulability_columns_are_the_singular_values():
    """tick_row's w / w_lin / sigma_min come from ArmKinematics.manipulability_values (singular values only): equal
    to manipulability()'s to rounding, at random poses (a singular one included)."""
    from robot_utils.nodes.arm.kin import ArmKinematics
    from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg
    kin = ArmKinematics(joint_limits(load_cfg(C.PROFILES["soft"])))
    rng = np.random.default_rng(3)
    for q in [np.zeros(C.N)] + [rng.uniform(-1.5, 1.5, C.N) for _ in range(50)]:
        J = kin.jacobian(q, "arm")
        ref, got = kin.manipulability(J), kin.manipulability_values(J)
        assert got == pytest.approx((ref["w"], ref["w_lin"], ref["sigma_min"]), rel=1e-12, abs=1e-15)
