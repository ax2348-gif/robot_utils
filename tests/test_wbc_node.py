"""The WBC node: leases, enable with rollback, the datagram session, tracking, staleness, drops, cross-bus faults,
e-stop fan-out, the stream. Lockstep tests run the node's ``step()`` on a hand-advanced clock against a fake arm
(HTTP + joint-channel peer, tests/wbc_fakes.py); the integration test runs the real swerve node on its virtual
SPARKs and the real estimator in real time. docs/wbc.md."""
import json
import math
import socket
import tempfile
import time

import httpx
import numpy as np
import pytest

from helpers import Clock, serve, stop, wait_for
from wbc_fakes import Q0, FakeArm
from robot_utils.nodes.common.lease import RequestError
from robot_utils.nodes.wbc.model import EESpec, WbcModel, arm_config_limits, fetch_urdf
from robot_utils.nodes.wbc.node import STATES, WbcNode
from robot_utils.nodes.wbc.targets import R_to_quat

DT = 0.01


@pytest.fixture(scope="module")
def model():
    urdf, _ = fetch_urdf("local")
    return WbcModel(urdf, (EESpec(arm_limits=arm_config_limits()),))


class Rig:
    def __init__(self, node, clock, arm):
        self.node, self.clock, self.arm = node, clock, arm
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self.session = None
        self.armed = True             # the client's latch (docs/wbc.md "The armed latch"): a press, armed
        self.aseq = 1

    def step(self, n=1):
        for _ in range(n):
            self.clock.t += DT
            self.node.step()
            time.sleep(0.0015)                 # the arm peer answers the command (its own thread)

    def row(self):
        return dict(zip(self.node.fields, self.node.hub.recent(1, "tick")[0]))

    def lease_enable(self):
        self.tok, _ = self.node.acquire("test")
        self.node.enable(self.tok)
        out = self.node.open_session(self.tok)
        self.session = out["session"]
        self.aseq = out["arm_seq"] + 1            # a press above the WBC's floor: the first target arms
        self.step(1)                              # a row with the commanded pose (an arming datagram must be valid)
        return out

    def send(self, msg, raw=None):
        self.seq += 1
        m = {"session": self.session, "seq": self.seq, "armed": self.armed, "arm_seq": self.aseq, **msg}
        self.udp.sendto(raw if raw is not None else json.dumps(m).encode(), ("127.0.0.1", self.node.receiver.udp_port))
        time.sleep(0.003)

    def cmd_pose(self):
        r = self.row()
        return np.array([r[f"arm_cmd_{k}"] for k in "xyz"]), np.array([r[f"arm_cmd_q{k}"] for k in "xyzw"])

    def target(self, pos, quat, **kw):
        self.send({"type": "target", "t": None, "ees": {"arm": {"frame": "world", "pos": list(map(float, pos)),
                                                                "quat": list(map(float, quat)), **kw}}})

    def tcp_of_arm(self):
        m = self.node.model
        return m.fk(m.config((0, 0, 0), {"arm": self.arm.q}), "arm")


@pytest.fixture
def rig(model):
    d = tempfile.mkdtemp(prefix="wbc")
    arm = FakeArm(d + "/arm.joint.sock")
    url, srv, th = serve(arm.app)
    clock = Clock(time.monotonic())
    node = WbcNode(model, arm=url, swerve=None, estimator=None, clock=clock, udp_host="127.0.0.1", udp_port=0,
                   unix_socket=d + "/wbc.target.sock", arm_socket=d + "/arm.joint.sock")
    node.receiver.start()
    r = Rig(node, clock, arm)
    r.step(2)
    yield r
    if node.enabled:
        node.disable("test end")
    node.receiver.close()
    arm.close()
    stop((srv, th))


def test_enable_session_track_and_stream(rig):
    node, arm = rig.node, rig.arm
    with pytest.raises(RequestError):
        node.enable(None)                                   # the WBC's own lease first
    out = rig.lease_enable()
    assert out["udp_port"] == node.receiver.udp_port and out["unix_socket"].endswith("wbc.target.sock")
    assert arm.token is not None and arm.enabled and arm.session is not None
    rig.step(5)
    assert node.state == "idle"
    p0, q0 = rig.cmd_pose()
    T0 = rig.tcp_of_arm()
    assert np.allclose(p0, T0.translation, atol=1e-9)        # seeded from the measured joints
    # a world target at the commanded pose: no jump
    qc = node.q_cmd["arm"].copy()
    rig.target(p0, q0)                                       # (armed: this target arms the latch)
    rig.step(3)
    assert node.armed and rig.row()["armed"] == 1.0
    assert node.state == "tracking" and np.max(np.abs(node.q_cmd["arm"] - qc)) < 1e-9
    # a move: the fake arm follows the commands; commanded and measured agree, the target is reached
    goal = p0 + [0.04, -0.03, 0.03]
    for _ in range(150):
        rig.target(goal, q0, gripper=0.5)
        rig.step(1)
    r = rig.row()
    assert np.linalg.norm(np.array([r[f"arm_cmd_{k}"] for k in "xyz"]) - goal) < 0.002
    assert np.linalg.norm(rig.tcp_of_arm().translation - goal) < 0.003
    assert np.linalg.norm(np.array([r[f"arm_meas_{k}"] for k in "xyz"]) - rig.tcp_of_arm().translation) < 0.003
    assert r["status"] == 1 and r["state"] == STATES.index("tracking") and r["solve_ms"] > 0
    assert r["arm_gripper"] == 0.5 and abs(arm.gap - 0.5 * 0.0496) < 1e-6
    assert all(math.isfinite(r[k]) for k in ("arm_twist_vx", "arm_err_pos", "input_age", "target_age"))
    assert node.fields[:13] == ["t_tick", "seq", "state", "base_mode", "solve_ms", "status", "base_x", "base_y",
                                "base_yaw", "est_reset", "base_vx", "base_vy", "base_w"]
    # the unix socket path delivers too
    u = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    rig.seq += 1
    u.sendto(json.dumps({"type": "alive", "session": rig.session, "seq": rig.seq, "armed": True,
                         "arm_seq": rig.aseq}).encode(), node.receiver.unix_path)
    time.sleep(0.01)
    rig.step(1)
    assert rig.row()["seq"] == rig.seq and node.armed
    node.disable("done")
    time.sleep(0.2)
    assert arm.token is None and not arm.enabled             # released


def test_staleness_two_stages_and_resume(rig):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    p0, q0 = rig.cmd_pose()
    rig.target(p0, q0)                                       # armed at the commanded pose
    rig.step(1)
    rig.target(p0 + [0.02, 0, 0], q0, twist=[0.05, 0, 0, 0, 0, 0])
    rig.step(5)
    assert rig.row()["arm_ff_scale"] == 1.0
    rig.step(10)                                             # 0.15 s: the feedforward fades
    assert 0.0 < rig.row()["arm_ff_scale"] < 1.0 and node.state == "tracking"
    node.renew(rig.tok)
    rig.step(15)                                             # past hold_timeout (0.25 s): held
    # the armed latch (deliberate change): stale input DISARMS (the target cleared), the state is idle, holding
    assert not node.armed and "input stale" in node.state_dict()["disarm_reason"]
    assert node.state == "idle" and rig.row()["hold"] == 1.0 and rig.row()["armed"] == 0.0
    assert "disarmed: input stale" in node.state_dict()["hold_reason"]
    assert all(b.kind is None for b in node.buffers.values())
    q_hold = node.q_cmd["arm"].copy()
    node.renew(rig.tok)
    rig.step(20)
    assert np.max(np.abs(node.q_cmd["arm"] - q_hold)) < 1e-12  # held at its commanded joints (disarmed: at once)
    rig.send({"type": "alive"})                              # the client is back with its old press: NOT resumed
    rig.target(p0 + [0.02, 0, 0], q0)
    rig.step(1)
    assert not node.armed and node.state == "idle" and np.max(np.abs(node.q_cmd["arm"] - q_hold)) < 1e-12
    rig.aseq += 1                                            # a new press (at the commanded pose): tracking again
    rig.target(*rig.cmd_pose())
    rig.step(1)
    assert node.armed and node.state == "tracking"


def test_a_datagram_base_hint_refreshes_the_hint_age(rig):
    """Regression: a target datagram carrying a base hint target (pose / heading) restarts the hint's age, so its
    velocity feedforward stays fresh while the client streams (the check once looked for a 'target' key that
    parse_base never returns: the head-velocity feedforward always faded to zero). A datagram without a hint target
    (mode only) leaves the age running; a commanded velocity restarts the velocity's age."""
    node = rig.node
    snaps = []
    step = node.ctl.step
    node.ctl.step = lambda snap: (snaps.append(snap), step(snap))[1]
    rig.lease_enable()
    p0, q0 = rig.cmd_pose()
    hint = {"mode": "hint", "target": {"pose": {"x": 0.0, "y": 0.0, "vx": 0.2}, "heading": {"yaw": 0.0}}}
    for _ in range(30):                                       # streaming at the loop rate: always fresh
        rig.send({"type": "target", "t": None, "ees": {"arm": {"frame": "world", "pos": list(p0), "quat": list(q0)}},
                  "base": hint})
        rig.step(1)
        assert snaps[-1].hint_age <= DT + 1e-9, snaps[-1].hint_age
    assert snaps[-1].hints.mode == "hint" and snaps[-1].hints.target_pose.vx == 0.2
    for _ in range(20):                                       # the same stream without a hint target: it ages
        rig.send({"type": "target", "t": None, "ees": {"arm": {"frame": "world", "pos": list(p0), "quat": list(q0)}},
                  "base": {"mode": "hint"}})
        rig.step(1)
    assert snaps[-1].hint_age == pytest.approx(20 * DT, abs=1e-6)
    assert snaps[-1].velocity_age > 1.0                      # never given
    rig.send({"type": "target", "t": None, "ees": {"arm": {"frame": "world", "pos": list(p0), "quat": list(q0)}},
              "base": {"mode": "commanded", "velocity": {"vx": 0.1}}})
    rig.step(1)
    assert snaps[-1].velocity_age <= DT + 1e-9


class FakeSwerveBase:
    """Stands in for the WBC's swerve link (links.SwerveBase) in the config tests: its hard limits, set_limits."""

    def __init__(self, hard):
        self.hard = hard
        self.limits = []
        self.client = self

    def set_limits(self, speed, omega):
        self.limits.append((speed, omega))


def test_runtime_config_bounds_and_structural_keys(rig):
    """POST /config: the keys that mean off accept 0; max_speed / max_omega beyond the swerve's hard limits are
    refused (422, the config in force kept) and a change within them is pushed to the swerve; structural keys only
    while disabled."""
    from fastapi.testclient import TestClient
    from robot_utils.nodes.wbc.server import create_app
    node = rig.node
    with TestClient(create_app(node, start=False)) as c:
        r = c.post("/config", json={"w_min": 0.0, "w_manip": 0.0, "base_start_charge": 0.0})
        assert r.status_code == 200, r.text
        assert {k: r.json()["config"][k] for k in ("w_min", "w_manip", "base_start_charge")} == \
            {"w_min": 0.0, "w_manip": 0.0, "base_start_charge": 0.0}
        assert node.ctl.cfg.base_start_charge == 0.0                  # the controller uses it
        for bad in ({"base_start_charge": -0.01}, {"w_min": -1}, {"w_min": 0.01},   # w_min < w_influence
                    {"deadband_lin_on": 0.05}, {"max_speed": 0}):
            assert c.post("/config", json=bad).status_code == 422, bad
        assert c.post("/config", json={"rate_hz": 100.0}).status_code == 200      # disabled: structural is fine
        rig.lease_enable()
        base = FakeSwerveBase({"max_speed": 1.0, "max_omega": 1.5})
        node.base = base
        try:
            assert c.get("/config").json()["hard"] == {"max_speed": 1.0, "max_omega": 1.5}
            r = c.post("/config", json={"max_speed": 1.2})
            assert r.status_code == 422 and "hard limits" in r.json()["detail"]
            r = c.post("/config", json={"max_omega": 2.0})
            assert r.status_code == 422 and "hard limits" in r.json()["detail"]
            assert node.cfg.max_speed == 0.8 and base.limits == []          # refused: nothing changed
            r = c.post("/config", json={"max_speed": 0.9})
            assert r.status_code == 200 and node.cfg.max_speed == 0.9 and base.limits == [(0.9, node.cfg.max_omega)]
            for k, v in (("rate_hz", 50.0), ("reach", 0.6), ("joint_vel", [1, 1, 1, 1, 1, 1]),
                         ("lease_heartbeat", 2.0)):
                r = c.post("/config", json={k: v})
                assert r.status_code == 422 and "only while disabled" in r.json()["detail"], k
            assert node.cfg.rate_hz == 100.0
        finally:
            node.base = None


def test_client_lease_lapse_holds(rig):
    node = rig.node
    rig.lease_enable()
    p0, q0 = rig.cmd_pose()
    rig.target(p0, q0)
    rig.step(1)
    assert node.armed
    rig.clock.t += 2.0                                       # the lease (1 s) lapses
    rig.step(1)
    rig.send({"type": "alive"})                              # its session is gone too: dropped
    rig.step(1)
    # the armed latch (deliberate change): disarmed (here the 2 s jump is also a late tick), so the state is idle;
    # the hold reason is still the missing client lease
    assert not node.armed and rig.row()["armed"] == 0.0
    assert node.state == "idle" and node.state_dict()["hold_reason"] == "no client lease"
    assert node.receiver.counts["dropped"].get("unknown_session", 0) >= 1
    assert node.enabled                                      # the downstream leases stay until POST /disable


def test_datagram_drops_are_counted(rig):
    node = rig.node
    rig.lease_enable()
    p0, q0 = rig.cmd_pose()
    rig.target(p0, q0)                                       # armed: the invalid datagrams below are checked
    rig.step(1)
    assert node.armed
    rig.send({}, raw=b"not json")
    rig.send({"type": "target", "session": rig.session + 1, "ees": {}})      # unknown session
    rig.seq += 1                                                              # (session overridden by **msg)
    rig.target(p0, q0)
    rig.seq -= 5
    rig.target(p0, q0)                                                        # old seq
    rig.seq += 10
    rig.send({"type": "target", "t": rig.clock.t - 5.0, "ees": {"arm": {"pos": list(p0), "quat": list(q0)}}})
    rig.send({"type": "target", "t": None, "ees": {"arm": {"frame": "base", "pos": list(p0), "quat": list(q0)}}})
    rig.send({"type": "target", "t": None, "ees": {"leg": {"pos": list(p0), "quat": list(q0)}}})
    rig.send({"type": "target", "t": None, "ees": {"arm": {"pos": [0, 0, float("nan")], "quat": list(q0)}}},
             raw=None)
    rig.step(2)
    d = node.state_dict()["session"]["dropped"]
    assert d["not_json"] == 1 and d["unknown_session"] == 1 and d["old_seq"] == 1
    assert d["bad_t"] == 1 and d["frame"] == 1 and d["invalid"] >= 2
    assert node.armed                                        # the drops changed nothing in the latch
    # the armed latch (deliberate change): disarmed, targets are ignored before any check (counted, not dropped)
    rig.armed = False
    rig.target(p0, q0)
    rig.step(1)
    ign = node.latch_counts["ignored_disarmed"]
    rig.send({"type": "target", "t": rig.clock.t - 5.0, "ees": {"arm": {"pos": list(p0), "quat": list(q0)}}})
    rig.step(1)
    d = node.state_dict()["session"]["dropped"]
    assert d["bad_t"] == 1 and node.latch_counts["ignored_disarmed"] == ign + 1


def test_est_reset_drops_and_aborts(model):
    d = tempfile.mkdtemp(prefix="wbc")
    clock = Clock(1000.0)
    node = WbcNode(model, arm=None, swerve=None, estimator="est", clock=clock, udp_host=None,
                   unix_socket=d + "/t.sock")
    tok, _ = node.acquire("t")
    node.enable(tok)
    sess = node.open_session(tok)["session"]

    def est(rid, x=0.0):
        node.feed_estimator({"t": clock.t, "x": x, "y": 0.0, "theta": 0.0, "reset_id": float(rid), "odom_ok": 1.0})

    def step(n=1):
        for _ in range(n):
            clock.t += DT
            est(node.est.reset_id if node.est.reset_id is not None else 3)
            node.step()
    est(3)
    step(2)
    T = node.model.fk(node.model.config((0, 0, 0), node.q_cmd), "arm")
    msg = {"type": "target", "session": sess, "t": None, "armed": True, "arm_seq": 1,     # armed (one press)
           "ees": {"arm": {"pos": list(T.translation + [0.02, 0, 0]), "quat": list(R_to_quat(T.rotation))}}}
    assert node.receiver.handle(json.dumps({**msg, "seq": 1, "est_reset": 2}).encode()) is None
    step(1)
    assert node.receiver.counts["dropped"]["est_reset"] == 1 and node.state == "idle"
    node.receiver.handle(json.dumps({**msg, "seq": 2, "est_reset": 3}).encode())
    step(1)
    assert node.state == "tracking"
    est(4)                                                    # an estimator reset: the world targets are aborted
    step(1)
    assert node.state == "idle" and all(b.kind is None for b in node.buffers.values())
    assert any("estimator reset" in e["msg"] for e in node.events.list())
    assert not node.armed and "estimator reset" in node.disarm_reason     # the latch: a reset also disarms
    node.disable("done")
    node.receiver.close()


def test_enable_rolls_back_when_the_arm_channel_refuses(rig):
    node, arm = rig.node, rig.arm
    arm.refuse = "busy"
    tok, _ = node.acquire("test")
    with pytest.raises(RequestError) as e:
        node.enable(tok)
    assert "refused: busy" in str(e.value) and e.value.status == 503
    wait_for(lambda: arm.token is None, 2)                   # the arm lease was given back
    assert not node.enabled and node.state == "disabled"
    arm.refuse = None
    node.enable(tok)
    assert node.enabled


def test_cross_bus_fault_and_estop_fan_out(rig):
    node, arm = rig.node, rig.arm
    rig.lease_enable()
    p0, q0 = rig.cmd_pose()
    rig.target(p0, q0)
    rig.step(60)
    arm.set_state("fault")                                   # the arm faults: the WBC faults (the base would stop)
    rig.step(3)
    assert node.state == "fault" and "arm is fault" in node.fault
    assert rig.row()["state"] == STATES.index("fault")
    node.disable("clear")
    assert node.state == "disabled"
    arm.set_state("disabled")
    time.sleep(0.2)
    node.enable(rig.tok)
    out = node.trigger_estop("test", "pytest")              # anyone: forwarded to the arm (and the swerve)
    assert out["forwarded"]["arm"] and arm.estopped is not None and not node.enabled
    with pytest.raises(RequestError):
        node.enable(rig.tok)                                  # latched until cleared
    node.clear_estop(rig.tok)


def test_arm_pause_holds_then_resumes_from_the_measured_joints_and_bye_faults(rig):
    """A planned motion on the arm pauses the session: the WBC holds and sends keep-alives; when it ends the
    commands restart from the measured joints. The arm's bye (lease end, e-stop, disable) is losing the arm."""
    node, arm = rig.node, rig.arm
    rig.lease_enable()
    p0, q0 = rig.cmd_pose()
    rig.target(p0, q0)
    rig.step(5)
    assert node.armed
    n_goals = len(arm.commands)
    with arm.lock:
        arm.paused = True
    rig.step(3)
    # the armed latch (deliberate change): the pause disarms, so the state is idle (holding, for the pause)
    assert not node.armed and node.disarm_reason == "arm paused by a planned motion"
    assert node.state == "idle" and node.state_dict()["hold_reason"] == "arm paused by a planned motion"
    with arm.lock:
        arm.q = arm.q + np.radians([5, -5, 0, 0, 0, 0])          # the planned motion moved the arm
    rig.send({"type": "alive"})
    rig.step(5)
    assert len(arm.commands) == n_goals                       # only keep-alives while paused
    with arm.lock:
        arm.paused = False
    rig.step(2)
    assert np.allclose(node.q_cmd["arm"], arm.q, atol=1e-6)   # resumed from the measured joints
    assert node.resyncs == 0 and len(arm.commands) > n_goals
    assert not node.armed                                     # still disarmed: tracking needs a new press
    with arm.lock:                                            # the arm closes the session
        arm.sock.sendto(json.dumps({"type": "bye", "reason": "lease ended"}).encode(), arm.client_addr)
    rig.step(2)
    assert node.state == "fault" and "closed by the arm: lease ended" in node.fault


def test_http_api_and_page(rig):
    from fastapi.testclient import TestClient
    from robot_utils.nodes.wbc.server import create_app
    node = rig.node
    with TestClient(create_app(node, start=False)) as c:
        assert c.get("/meta").json()["actuated"] is True
        assert "Whole-body control" in c.get("/").text
        f = c.get("/fields").json()
        assert f["fields"] == node.fields and "base_vx" in f["doc"]
        r = c.post("/lease", json={"client": "http"}).json()
        h = {"X-Lease-Token": r["token"]}
        assert r["heartbeat"] == 1.0
        assert c.post("/session", json={}).status_code == 401
        s = c.post("/session", json={}, headers=h).json()
        # the armed latch (deliberate change): POST /session also returns the arm_seq floor
        assert set(s) == {"session", "udp_port", "unix_socket", "arm_seq"} and s["arm_seq"] == 0
        assert c.post("/hints", json={"base": {"mode": "locked"}}, headers=h).json()["hints"]["base"]["mode"] == "locked"
        assert c.post("/hints", json={"base": {"mode": "flying"}}, headers=h).status_code == 422
        assert c.post("/hints", json={"base": {"limits": {"max_speed": 9}}}, headers=h).status_code == 422
        st = c.get("/state").json()
        assert st["state"] == "disabled" and st["lease"]["holder"] == "http" and st["limited_by"] == "none"
        assert c.post("/lease/renew", headers=h).status_code == 200
        assert c.delete("/lease", headers=h).json() == {"released": True}


# -- integration: the real swerve node (virtual SPARKs) and estimator, real time ------------------------------

@pytest.fixture
def stack(model):
    from robot_utils.nodes.estimator.node import EstimatorNode
    from robot_utils.nodes.estimator.server import create_app as estimator_app
    from robot_utils.nodes.swerve.node import SwerveNode
    from robot_utils.nodes.swerve.server import create_app as swerve_app
    from robot_utils.nodes.swerve.sim import start_sim, stop_sim
    from robot_utils.nodes.wbc.server import create_app as wbc_app
    sims, iface = start_sim()
    d = tempfile.mkdtemp(prefix="wbc")
    sw = SwerveNode(iface, twist_socket=d + "/sw.twist.sock")      # the WBC drives it over the twist channel
    sw_url, sw_srv, sw_t = serve(swerve_app(sw))
    wait_for(lambda: sw.status == "running", 10)
    est = EstimatorNode(sw_url, None)
    est_url, est_srv, est_t = serve(estimator_app(est))
    arm = FakeArm(d + "/arm.joint.sock")
    arm_url, arm_srv, arm_t = serve(arm.app)
    node = WbcNode(model, arm=arm_url, swerve=sw_url, estimator=est_url, udp_host="127.0.0.1", udp_port=0,
                   unix_socket=d + "/wbc.target.sock", arm_socket=d + "/arm.joint.sock")
    url, srv, t = serve(wbc_app(node))
    wait_for(lambda: node.estimator_health(time.monotonic()) is None and node.sw is not None, 15)
    yield {"node": node, "url": url, "arm": arm, "swerve": sw_url, "est": est_url, "sw": sw}
    stop((srv, t), (arm_srv, arm_t), (est_srv, est_t), (sw_srv, sw_t))
    arm.close()
    stop_sim(sims, iface)


def test_whole_body_reach_with_the_real_swerve_and_estimator(stack):
    node, url, arm = stack["node"], stack["url"], stack["arm"]
    tok = httpx.post(url + "/lease", json={"client": "it"}).json()["token"]
    h = {"X-Lease-Token": tok}
    from robot_utils.nodes.wbc.spec import make_config
    cfg = node.cfg
    node.cfg = make_config({"max_speed": 2.5})               # beyond the swerve's hard limit (its GET /limits)
    r = httpx.post(url + "/enable", headers=h, timeout=10)
    assert r.status_code == 422 and "hard limits" in r.json()["detail"], r.text
    wait_for(lambda: arm.token is None, 3)                    # rolled back: the arm lease was given back
    assert httpx.get(stack["swerve"] + "/state").json()["lease"]["held"] is False
    node.cfg = cfg
    r = httpx.post(url + "/enable", headers=h, timeout=10)
    assert r.status_code == 200, r.text
    sw = httpx.get(stack["swerve"] + "/state").json()
    assert sw["lease"]["holder"].startswith("wbc") and sw["enabled"] and arm.token is not None
    assert node.state_dict()["swerve"]["transport"] == "datagram" and sw["twist_channel"]["session"]["client"].startswith("wbc")
    s = httpx.post(url + "/session", json={}, headers=h).json()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    latest = lambda: httpx.get(url + "/state").json()["latest"]   # noqa: E731
    wait_for(lambda: latest() and latest()["state"] == STATES.index("idle"), 5)
    L = latest()
    p0 = np.array([L[f"arm_cmd_{k}"] for k in "xyz"])
    q0 = [L[f"arm_cmd_q{k}"] for k in "xyzw"]
    goal = p0 + [0.45, 0.10, 0.0]                             # beyond the arm alone: the base must drive
    seq = 0
    t_end = time.monotonic() + 12.0
    moved = False
    while time.monotonic() < t_end:
        seq += 1
        udp.sendto(json.dumps({"type": "target", "session": s["session"], "seq": seq, "t": None,
                               "armed": True, "arm_seq": s["arm_seq"] + 1,              # armed (one press) at the
                               "ees": {"arm": {"pos": list(p0 if seq <= 3 else goal),   # commanded pose, then
                                               "quat": q0}}}).encode(),                 # the goal
                   ("127.0.0.1", s["udp_port"]))
        if seq % 30 == 0:
            L = latest()
            moved = moved or abs(L["base_x"]) > 0.1
            meas = np.array([L[f"arm_meas_{k}"] for k in "xyz"])
            if moved and np.linalg.norm(meas - goal) < 0.01 and abs(L["base_vx"]) < 1e-9:
                break
        time.sleep(0.02)
    L = latest()
    st = node.state_dict()
    assert moved, ("the base never drove", {k: st[k] for k in ("state", "fault", "hold_reason", "limited_by", "session", "estimator", "swerve")}, st["events"][-8:], L)
    pose = httpx.get(stack["est"] + "/pose").json()
    assert pose["x"] > 0.1                                    # the estimator saw the base drive
    meas = np.array([L[f"arm_meas_{k}"] for k in "xyz"])
    assert np.linalg.norm(meas - goal) < 0.02, (meas, goal)  # the EE (measured arm at the estimated base) is there
    assert L["status"] == 1 and node.state_dict()["fault"] is None
    st = node.state_dict()
    assert st["loop_hz"] > 80, st["loop_hz"]
    assert st["swerve"]["sent"] > 50 and st["swerve"]["errors"] == 0
    assert httpx.get(stack["swerve"] + "/state").json()["command"]["source"] == "fast"
    # a swerve e-stop: the WBC faults and e-stops the arm too (cross-bus)
    httpx.post(stack["swerve"] + "/estop", json={"reason": "test"})
    wait_for(lambda: node.state == "fault", 3)
    wait_for(lambda: arm.estopped is not None, 3)
    assert "swerve e-stop" in node.fault
    assert httpx.post(url + "/disable", headers=h).status_code == 200
    wait_for(lambda: arm.token is None, 3)


def test_resync_sits_outside_the_lead_bound_and_inside_the_arms_gate(rig):
    """Per joint, the resync point is halfway between the controller's lead bound (lead_torque / kp) and the arm's
    max_lead gate: the command that keeps its lead bound never resyncs, and the arm never drops our goals. (Was
    0.244 rad for every joint, inside the wrist's 0.25 rad lead bound: 2026-12-05, a resync sawtooth.)"""
    node, arm = rig.node, rig.arm
    rig.lease_enable()
    rig.step(3)
    n = len(node.q_cmd["arm"])
    lead = np.asarray(node.ctl.lead("arm"), float)[:n]
    gate = float(node.ctl.max_lead["arm"])
    at = node._resync_at("arm", n)
    assert np.all(at > lead) and np.all(at <= gate + 1e-12)
    with arm.lock:
        arm.kinematic = False                                 # the arm stays put: only the command is moved
        qm = arm.q.copy()
    node.q_cmd["arm"] = qm - np.r_[0.5 * (lead[0] + at[0]), np.zeros(n - 1)]   # beyond the lead bound, short of it
    rig.step(1)
    assert node.resyncs == 0
    node.q_cmd["arm"] = qm - np.r_[at[0] + 0.01, np.zeros(n - 1)]               # past it
    rig.step(1)
    assert node.resyncs == 1
