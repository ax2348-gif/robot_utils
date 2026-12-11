"""The ik_wbc node (docs/ik_wbc.md): the WBC's client contract run against both nodes (the armed latch, the
arming far-check, staleness, the stop paths, the e-stop; lockstep against the fake arm, tests/wbc_fakes.py), the WBC's
generic controller hook, the IK settings API (persisted, 409 while enabled, 422 when invalid, the control process's
controller configured), and the quest_teleop controller selector (auto, the persisted choice, switching only while
disarmed and outside an episode, staying disarmed, the episode metadata)."""
import json
import os
import socket
import tempfile
import time

import httpx
import numpy as np
import pytest

from helpers import Clock, serve, stop, wait_for
from wbc_fakes import FakeArm
from robot_utils.nodes.common.lease import RequestError
from robot_utils.nodes.ik_wbc.control import IkController, IkSettings
from robot_utils.nodes.ik_wbc.node import SETTINGS_FILE, IkProcNode, IkThreadNode
from robot_utils.nodes.wbc.controller import QPController
from robot_utils.nodes.wbc.model import EESpec, WbcModel, arm_config_limits, fetch_urdf
from robot_utils.nodes.wbc.node import WbcNode, make_controller

DT = 0.01


@pytest.fixture(scope="module")
def model():
    urdf, _ = fetch_urdf("local")
    return WbcModel(urdf, (EESpec(arm_limits=arm_config_limits()),))


class Rig:
    """The node stepped by hand on an injected clock (the WBC tests' pattern), a client on its UDP socket."""

    def __init__(self, node, clock, arm):
        self.node, self.clock, self.arm = node, clock, arm
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self.session = None
        self.aseq = 0
        self.armed = False

    def step(self, n=1):
        for _ in range(n):
            self.clock.t += DT
            self.node.step()
            time.sleep(0.0015)

    def row(self):
        return dict(zip(self.node.fields, self.node.hub.recent(1, "tick")[0]))

    def lease_enable(self):
        self.tok, _ = self.node.acquire("test")
        self.node.enable(self.tok)
        out = self.node.open_session(self.tok)
        self.session = out["session"]
        return out

    def send(self, msg, latch=True):
        self.seq += 1
        m = {"session": self.session, "seq": self.seq, **msg}
        if latch:
            m.setdefault("armed", self.armed)
            m.setdefault("arm_seq", self.aseq)
        self.udp.sendto(json.dumps(m).encode(), ("127.0.0.1", self.node.receiver.udp_port))
        time.sleep(0.003)

    def cmd_pose(self):
        r = self.row()
        return np.array([r[f"arm_cmd_{k}"] for k in "xyz"]), np.array([r[f"arm_cmd_q{k}"] for k in "xyzw"])

    def target(self, pos, quat, **kw):
        self.send({"type": "target", "t": None, "ees": {"arm": {"frame": "world", "pos": list(map(float, pos)),
                                                                "quat": list(map(float, quat)), **kw}}})

    def arm_now(self, pos=None, quat=None):
        if pos is None:
            pos, quat = self.cmd_pose()
        self.aseq += 1
        self.armed = True
        self.target(pos, quat)
        self.step(1)
        assert self.node.armed, self.node.state_dict()["disarm_reason"]

    def disarm_events(self):
        return [e["msg"] for e in self.node.events.list() if e["msg"].startswith("DISARMED")]


def _make(kind, model, d, clock, url):
    kw = dict(arm=url, swerve=None, estimator=None, clock=clock, udp_host="127.0.0.1", udp_port=0,
              unix_socket=d + "/t.sock", arm_socket=d + "/arm.joint.sock")
    if kind == "ik_wbc":
        return IkThreadNode(model, data_dir=d + "/data", **kw)
    return WbcNode(model, **kw)


@pytest.fixture(params=["qp_wbc", "ik_wbc"])
def rig(request, model):
    """The same client contract against the WBC and ik_wbc (a drift between them fails here)."""
    d = tempfile.mkdtemp(prefix="ikn")
    arm = FakeArm(d + "/arm.joint.sock")
    arm.report_qd = True                    # the step limiter's speed-ups follow the arm's measured velocity
    url, srv, th = serve(arm.app)
    clock = Clock(time.monotonic())
    node = _make(request.param, model, d, clock, url)
    node.receiver.start()
    r = Rig(node, clock, arm)
    r.kind = request.param
    r.step(2)
    yield r
    if node.enabled:
        node.disable("test end")
    node.receiver.close()
    arm.close()
    stop((srv, th))


# -- the client contract, against both ---------------------------------------------------------------------------

def test_the_controller_in_the_loop(rig):
    assert isinstance(rig.node.ctl, IkController if rig.kind == "ik_wbc" else QPController)
    assert (type(rig.node.ctl) is QPController) == (rig.kind == "qp_wbc")


def test_enabled_is_disarmed_and_targets_are_ignored(rig):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    assert node.enabled and not node.armed and node.state == "idle"
    p0, q0 = rig.cmd_pose()
    q_before = node.q_cmd["arm"].copy()
    for _ in range(10):
        rig.target(p0 + [0.05, 0, 0], q0)
        rig.step(1)
    assert all(b.kind is None for b in node.buffers.values())
    assert np.max(np.abs(node.q_cmd["arm"] - q_before)) < 1e-9
    assert node.state_dict()["latch"]["ignored_disarmed"] >= 10


def test_arms_tracks_and_the_stream_carries_the_client_columns(rig):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    p0, q0 = rig.cmd_pose()
    rig.arm_now(p0, q0)
    goal = p0 + [0.0, 0.0, 0.04]
    for _ in range(80):
        rig.target(goal, q0)
        rig.step(1)
    r = rig.row()
    assert node.state == "tracking" and r["armed"] == 1.0
    assert np.linalg.norm(np.array([r[f"arm_cmd_{k}"] for k in "xyz"]) - goal) < 0.003
    for c in ("base_x", "base_y", "base_yaw", "base_vx", "base_vy", "base_w", "est_reset", "armed",
              "arm_meas_x", "arm_cmd_qw", "arm_err_pos", "arm_err_rot", "arm_limited_by", "arm_err_meas_pos"):
        assert c in node.fields, c


def test_alive_never_arms(rig):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    rig.aseq, rig.armed = 5, True
    for _ in range(5):
        rig.send({"type": "alive"})
        rig.step(1)
    assert not node.armed
    p0, q0 = rig.cmd_pose()
    rig.target(p0, q0)
    rig.step(1)
    assert node.armed


def test_arming_far_from_the_commanded_pose_is_refused(rig):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    p0, q0 = rig.cmd_pose()
    rig.aseq, rig.armed = 1, True
    for _ in range(3):
        rig.target(p0 + [0.03, 0, 0], q0)                     # 30 mm off: refused for good
        rig.step(1)
    assert not node.armed and node.latch_counts["arm_far"] == 1
    rig.target(p0, q0)                                        # the same press at the pose: still refused
    rig.step(1)
    assert not node.armed
    rig.aseq += 1
    rig.target(p0 + [0.015, 0, 0], q0)                        # a new press within 20 mm arms
    rig.step(1)
    assert node.armed


@pytest.mark.parametrize("trigger", ["armed_false", "post_disarm", "stale", "new_session"])
def test_disarm_triggers_hold_and_clear_the_targets(rig, trigger):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    p0, q0 = rig.cmd_pose()
    rig.arm_now(p0, q0)
    for _ in range(10):
        rig.target(p0 + [0, 0, 0.03], q0)
        rig.step(1)
    n_ev = len(rig.disarm_events())
    why = {"armed_false": "client: armed false", "post_disarm": "POST /disarm", "stale": "input stale",
           "new_session": "new session"}[trigger]
    if trigger == "armed_false":
        rig.armed = False
        rig.target(p0, q0)
        rig.step(1)
    elif trigger == "post_disarm":
        node.disarm("test", "pytest")
        rig.step(1)
    elif trigger == "stale":
        rig.step(int(node.cfg.hold_timeout / DT) + 3)
    else:
        rig.session = node.open_session(rig.tok)["session"]
        rig.step(1)
    assert not node.armed and why in node.state_dict()["disarm_reason"]
    assert all(b.kind is None for b in node.buffers.values())
    assert len(rig.disarm_events()) == n_ev + 1
    q = node.q_cmd["arm"].copy()
    rig.step(5)                                               # held at its commanded joints
    assert np.max(np.abs(node.q_cmd["arm"] - q)) < 1e-12
    rig.aseq += 0                                             # the old press never re-arms
    rig.armed = True
    rig.target(*rig.cmd_pose())
    rig.step(1)
    assert not node.armed


def test_the_feedforward_fades_when_targets_stop(rig):
    """Past ff_timeout the target's feedforward fades (the pose holds); hold_timeout disarms (above)."""
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    p0, q0 = rig.cmd_pose()
    rig.arm_now(p0, q0)
    for _ in range(5):
        rig.target(p0, q0, twist=[0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
        rig.step(1)
    rig.step(int(node.cfg.ff_timeout * 2 / DT) + 2)
    assert node.armed and rig.row()["arm_ff_scale"] == 0.0


def test_estop_disarms_holds_forwards_and_latches(rig):
    node = rig.node
    rig.lease_enable()
    rig.step(2)
    rig.arm_now()
    out = node.trigger_estop("test", "pytest")
    assert out["latched"] and out["forwarded"]["arm"] and rig.arm.estopped is not None
    assert not node.enabled and not node.armed
    with pytest.raises(RequestError) as e:
        node.enable(rig.tok)
    assert e.value.status == 409
    node.clear_estop(rig.tok)
    rig.arm.estopped = None
    wait_for(lambda: rig.arm.token is None)                   # the disable releases the arm lease in the background
    node.enable(rig.tok)
    assert node.enabled and not node.armed


# -- the WBC's controller hook ---------------------------------------------------------------------------------

def test_make_controller_default_class_and_dotted_path(model):
    from robot_utils.nodes.swerve.constants import MODULES
    from robot_utils.nodes.wbc.spec import make_config
    w, cfg = [(m.x, m.y) for m in MODULES], make_config({})
    assert type(make_controller(None, model, cfg, w)) is QPController
    assert isinstance(make_controller(IkController, model, cfg, w), IkController)
    assert isinstance(make_controller("robot_utils.nodes.ik_wbc.control:IkController", model, cfg, w), IkController)
    assert isinstance(make_controller("robot_utils.nodes.ik_wbc.control.IkController", model, cfg, w), IkController)


def test_the_qp_has_no_settings_of_its_own(model):
    node = WbcNode(model, arm=None, swerve=None, estimator=None, udp_host=None, unix_socket="")
    with pytest.raises(RequestError) as e:
        node.set_ctl_settings({"x": 1})
    assert e.value.status == 404


# -- the IK settings -------------------------------------------------------------------------------------------

@pytest.fixture
def iknode(model, tmp_path):
    d = tempfile.mkdtemp(prefix="iks")
    arm = FakeArm(d + "/arm.joint.sock")
    arm.report_qd = True                    # the step limiter's speed-ups follow the arm's measured velocity
    url, srv, th = serve(arm.app)
    clock = Clock(time.monotonic())
    node = IkThreadNode(model, data_dir=str(tmp_path / "data"), arm=url, swerve=None, estimator=None, clock=clock,
                        udp_host="127.0.0.1", udp_port=0, unix_socket=d + "/t.sock", arm_socket=d + "/arm.joint.sock")
    node.receiver.start()
    r = Rig(node, clock, arm)
    r.step(2)
    yield r
    if node.enabled:
        node.disable("test end")
    node.receiver.close()
    arm.close()
    stop((srv, th))


def test_settings_doc_defaults_and_notes(iknode):
    d = iknode.node.ik_settings_doc()
    assert d["settings"] == d["defaults"] and d["settings"]["elbow_mode"] == "anvil"
    assert d["editable"] and d["notes"]["ours"] and d["notes"]["source"] and "ignored" in d["elbow_hint"]
    assert d["arms"]["arm"]["dof"] == 6 and len(d["arms"]["arm"]["lo"]) == 6
    st = iknode.node.state_dict()
    assert st["controller"] == "ik_wbc" and st["ik"]["elbow_mode"] == "anvil"
    core = st["controller_info"]                     # which numeric path runs (control.Core.info): numba if it imports
    assert st["ik"]["core"] == core and core["core"] == ("numba" if _has_numba() else "numpy"), core
    assert core["core"] == "numba" and core["fallbacks"] == 0 or core["why"]


def _has_numba() -> bool:
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


def test_settings_apply_persist_and_load(iknode, model, tmp_path):
    node = iknode.node
    rest = [0.0, -0.5, -0.8, 0.0, 0.4, 0.0]
    d = node.set_ik_settings({"elbow_mode": "humanlike", "floor": 0.05, "rest_q": {"arm": rest}})
    assert d["settings"]["elbow_mode"] == "humanlike" and "ignored" not in d["elbow_hint"]
    assert node.ctl.ik.elbow_mode == "humanlike" and node.ctl.ik.floor == 0.05      # the controller has them
    saved = json.loads((tmp_path / "data" / SETTINGS_FILE).read_text())
    assert saved["elbow_mode"] == "humanlike" and saved["rest_q"] == {"arm": rest}
    node2 = IkThreadNode(model, data_dir=str(tmp_path / "data"), arm=None, swerve=None, estimator=None,
                         udp_host=None, unix_socket="")
    assert node2.ik.elbow_mode == "humanlike" and node2.ctl.ik.rest_q == {"arm": rest} and node2.ctl.ik.floor == 0.05


def test_settings_change_only_while_disabled(iknode):
    node = iknode.node
    iknode.lease_enable()
    assert not node.ik_settings_doc()["editable"]
    with pytest.raises(RequestError) as e:
        node.set_ik_settings({"elbow_mode": "humanlike"})
    assert e.value.status == 409 and node.ctl.ik.elbow_mode == "anvil"
    node.disable("test")
    node.set_ik_settings({"elbow_mode": "anvil"})
    assert node.ctl.ik.elbow_mode == "anvil"


@pytest.mark.parametrize("bad", [{"elbow_mode": "sideways"}, {"nope": 1}, {"max_iterations": 0},
                                 {"rest_q": {"arm": [0.0] * 5}}, {"rest_q": {"arm_left": [0.0] * 6}},
                                 {"rest_q": {"arm": [9.0, 0, 0, 0, 0, 0]}}, {"damping_lambda_sq": 0.0}])
def test_invalid_settings_are_refused_with_the_reason(iknode, bad):
    from fastapi.testclient import TestClient
    from robot_utils.nodes.ik_wbc.server import create_app
    with TestClient(create_app(iknode.node, start=False)) as c:
        r = c.post("/ik/settings", json=bad)
        assert r.status_code == 422, r.text
        assert c.get("/ik/settings").json()["settings"] == c.get("/ik/settings").json()["defaults"]


def test_http_routes_page_meta_and_409(iknode):
    from fastapi.testclient import TestClient
    from robot_utils.nodes.ik_wbc.server import create_app
    with TestClient(create_app(iknode.node, start=False)) as c:
        assert "IK whole-body control" in c.get("/").text and "ikapply" in c.get("/").text
        assert c.get("/meta").json()["kind"] == "ik_wbc"
        assert c.get("/health").json()["node"] == "ik_wbc"
        assert c.post("/ik/settings", json={"vel_ff": 0.5}).json()["settings"]["vel_ff"] == 0.5
        tok = c.post("/lease", json={"client": "t"}).json()["token"]
        assert c.post("/enable", headers={"X-Lease-Token": tok}).status_code == 200
        r = c.post("/ik/settings", json={"vel_ff": 0.2})
        assert r.status_code == 409 and "disabled" in r.json()["detail"]
        assert c.get("/fields").json()["fields"] == iknode.node.fields
        c.post("/disable", headers={"X-Lease-Token": tok})


def test_the_control_process_controller_is_configured(model, tmp_path):
    """IkProcNode: the settings reach the control process's controller (the generic ctl_settings command), at start
    from the file and on POST /ik/settings."""
    d = tempfile.mkdtemp(prefix="ikp")
    data = tmp_path / "data"
    data.mkdir()
    (data / SETTINGS_FILE).write_text(json.dumps({"floor": 0.07}))
    arm = FakeArm(d + "/arm.joint.sock")
    arm.report_qd = True                    # the step limiter's speed-ups follow the arm's measured velocity
    aurl, asrv, ath = serve(arm.app)
    from robot_utils.nodes.ik_wbc.server import create_app
    node = IkProcNode(model=model, data_dir=str(data), arm=aurl, swerve=None, estimator=None, udp_host="127.0.0.1",
                      udp_port=0, unix_socket=d + "/t.sock", arm_socket=d + "/arm.joint.sock")
    app = create_app(node)
    url, srv, th = serve(app)
    try:
        wait_for(lambda: node.ready, 60)
        assert node.set_ctl_settings({})["floor"] == 0.07                # the control process's IkController
        assert app.state.control_profile == node.profile_control        # /debug/profile?process=control
        rep = node.profile_control(1.0, 50)
        assert rep["process"] == "control" and rep["pid"] == node.ready["pid"]
        assert "wbc-control" in {t["name"] for t in rep["threads"]}
        r = httpx.post(url + "/ik/settings", json={"elbow_mode": "anvil"}, timeout=10)
        assert r.status_code == 200, r.text
        pub = node.set_ctl_settings({})
        assert pub["elbow_mode"] == "anvil" and pub["floor"] == 0.07
        assert httpx.post(url + "/ik/settings", json={"floor": -1}, timeout=10).status_code == 422
        assert node.set_ctl_settings({})["floor"] == 0.07
        st = httpx.get(url + "/state", timeout=10).json()
        assert st["ik"]["elbow_mode"] == "anvil"
        assert st["controller_info"]["core"] in ("numba", "numpy") and st["ik"]["core"] == st["controller_info"]
    finally:
        stop((srv, th), (asrv, ath))
        arm.close()


# -- the quest_teleop controller selector ------------------------------------------------------------------------

from quest_teleop_fakes import FakeWbc  # noqa: E402
from robot_utils.nodes.quest_teleop.node import CONTROLLER_FILE, QuestTeleopNode  # noqa: E402
from robot_utils.nodes.quest_teleop.server import create_app as quest_app  # noqa: E402
from quest_teleop.fake_headset import FakeHeadsetServer  # noqa: E402 (tools/, via the adapter)


@pytest.fixture
def two(tmp_path, tmp_sock_dir):
    """Two fake controllers (a WBC and an ik_wbc: the same contract), the fake headset, the node (thread mode)."""
    fakes = {k: FakeWbc(unix_path=os.path.join(tmp_sock_dir, f"{k}.t.sock")) for k in ("qp_wbc", "ik_wbc")}
    srvs = {k: serve(f.app) for k, f in fakes.items()}
    for f in fakes.values():
        f.row["state"] = 2.0
    headset = FakeHeadsetServer()
    data = tmp_path / "qdata"

    def make(**kw):
        n = QuestTeleopNode(srvs["qp_wbc"][0], ik_wbc=srvs["ik_wbc"][0], quest_host="127.0.0.1",
                            quest_port=headset.port, ssh_host="quest", ar="off", wait=1.0, data_dir=str(data),
                            route_select=None, **kw)
        return n
    node = make()
    url, srv, th = serve(quest_app(node))
    http = httpx.Client(base_url=url, timeout=20)
    yield {"fakes": fakes, "srvs": srvs, "node": node, "http": http, "make": make, "data": data}
    http.close()
    stop((srv, th), *[(s[1], s[2]) for s in srvs.values()])
    headset.close()
    for f in fakes.values():
        f.close()


def test_auto_picks_the_one_running_then_the_last_choice(two):
    node = two["node"]
    stop((two["srvs"]["ik_wbc"][1], two["srvs"]["ik_wbc"][2]))      # only the WBC answers
    assert node.resolve_controller(node.probe_controllers()) == ("qp_wbc", "auto: the only one running")
    two["srvs"]["ik_wbc"] = serve(two["fakes"]["ik_wbc"].app)
    node.controllers["ik_wbc"] = two["srvs"]["ik_wbc"][0]
    assert node.resolve_controller(node.probe_controllers())[0] == "qp_wbc"       # both, no choice yet
    two["http"].post("/controller", json={"use": "ik_wbc"}).raise_for_status()
    two["http"].post("/controller", json={"use": "auto"}).raise_for_status()
    s = two["http"].get("/state").json()["controller"]
    assert s["use"] == "auto" and s["last_choice"] == "ik_wbc" and s["next"] == "ik_wbc"
    assert json.loads((two["data"] / CONTROLLER_FILE).read_text()) == {"last": "ik_wbc"}
    assert two["make"]().controller_last == "ik_wbc"                          # persisted
    assert two["http"].post("/controller", json={"use": "qp"}).status_code == 400


def test_the_old_controller_names_map_to_the_new(two):
    """Before the rename the controllers were ``wbc`` and ``ik_teleop``: a client or a saved choice using them."""
    node, http = two["node"], two["http"]
    assert http.post("/controller", json={"use": "ik_teleop"}).json()["use"] == "ik_wbc"
    assert http.post("/controller", json={"use": "wbc"}).json()["use"] == "qp_wbc"
    (two["data"] / CONTROLLER_FILE).write_text(json.dumps({"last": "ik_teleop"}))
    assert two["make"]().controller_last == "ik_wbc"
    assert node.controllers.keys() == {"qp_wbc", "ik_wbc"}


def test_start_uses_the_choice_and_switches_only_while_disarmed(two):
    node, http, fakes = two["node"], two["http"], two["fakes"]
    http.post("/controller", json={"use": "ik_wbc"}).raise_for_status()
    r = http.post("/start")
    assert r.status_code == 200, r.text
    assert fakes["ik_wbc"].enabled and not fakes["qp_wbc"].enabled and fakes["qp_wbc"].lease_client is None
    s = http.get("/state").json()
    assert s["controller"]["in_force"] == "ik_wbc" and s["config"]["wbc"] == two["srvs"]["ik_wbc"][0]
    wait_for(lambda: node.stream.latest()[0] is not None)
    # armed (or holding): refused with the reason, nothing changes
    for tier in ("armed", "hold"):
        node.client.latch.tier = tier
        r = http.post("/controller", json={"use": "qp_wbc"})
        assert r.status_code == 409 and "disarm" in r.json()["detail"] and fakes["ik_wbc"].enabled
    node.client.latch.tier = "disarmed"
    # an episode open: refused
    node.episodes.current = {"id": "e1", "task": "", "t_start": 0, "start_seq": 1, "controller": "ik_wbc"}
    r = http.post("/controller", json={"use": "qp_wbc"})
    assert r.status_code == 409 and "episode" in r.json()["detail"]
    node.episodes.current = None
    # disarmed, no episode: the switch (the old one disabled and released, the new one opened), still disarmed
    r = http.post("/controller", json={"use": "qp_wbc"})
    assert r.status_code == 200, r.text
    assert r.json()["in_force"] == "qp_wbc"
    assert fakes["qp_wbc"].enabled and fakes["qp_wbc"].lease_client is not None
    assert not fakes["ik_wbc"].enabled and fakes["ik_wbc"].lease_client is None
    assert node.phase == "running" and not node.client.latch.armed
    wait_for(lambda: node.stream.latest()[0] is not None)
    assert node.stream.base_url == two["srvs"]["qp_wbc"][0]
    assert node.eventlog.last["kind"] == "controller" and node.eventlog.last["detail"]["to"] == "qp_wbc"
    assert http.get("/state").json()["controller"]["use"] == "qp_wbc"
    http.post("/stop").raise_for_status()
    assert not fakes["qp_wbc"].enabled and fakes["qp_wbc"].lease_client is None


def test_a_failed_switch_reopens_the_one_in_force(two):
    node, http, fakes = two["node"], two["http"], two["fakes"]
    http.post("/controller", json={"use": "qp_wbc"}).raise_for_status()
    http.post("/start").raise_for_status()
    fakes["ik_wbc"].estops.append({"reason": "test"})                    # its enable refuses: the open fails
    r = http.post("/controller", json={"use": "ik_wbc"})
    assert r.status_code == 409 and "still on qp_wbc" in r.json()["detail"]
    assert node.phase == "running" and node.controller == "qp_wbc" and fakes["qp_wbc"].enabled
    assert node.controller_use == "qp_wbc"                                     # the choice is not taken
    http.post("/stop").raise_for_status()


def test_episode_metadata_names_the_controller(two):
    node = two["node"]
    node.controller = "ik_wbc"
    node.episodes._start("ep-1")
    assert node.episodes.open_episode()["controller"] == "ik_wbc"
    assert node.eventlog.last["kind"] == "episode_start" and node.eventlog.last["detail"]["controller"] == "ik_wbc"



def test_the_collect_index_keeps_the_controller(tmp_path):
    from robot_utils.collect.episodes import EpisodeIndex
    idx = EpisodeIndex(tmp_path / "episodes.jsonl", tmp_path / "events.jsonl")
    idx.add({"seq": 1, "t": 1.0, "wall": 1.0, "kind": "episode_start", "episode": "e1",
             "detail": {"task": "t", "controller": "ik_wbc"}}, "stream")
    idx.add({"seq": 2, "t": 2.0, "wall": 2.0, "kind": "episode_stop", "episode": "e1", "detail": {}}, "stream")
    assert idx.finished[0]["controller"] == "ik_wbc" and idx.finished[0]["outcome"] == "kept"


def test_recordings_before_the_rename_read_the_new_names(tmp_path):
    """Episodes recorded as ``wbc`` / ``ik_teleop`` (the event's detail, episodes.jsonl) read as qp_wbc / ik_wbc."""
    from robot_utils.collect.episodes import EpisodeIndex, read_episodes
    idx = EpisodeIndex(tmp_path / "episodes.jsonl", tmp_path / "events.jsonl")
    idx.add({"seq": 1, "t": 1.0, "wall": 1.0, "kind": "episode_start", "episode": "e1",
             "detail": {"task": "t", "controller": "ik_teleop"}}, "stream")
    idx.add({"seq": 2, "t": 2.0, "wall": 2.0, "kind": "episode_stop", "episode": "e1", "detail": {}}, "stream")
    assert idx.finished[0]["controller"] == "ik_wbc"
    old = tmp_path / "old.jsonl"
    old.write_text("".join(json.dumps({"id": i, "controller": c}) + "\n"
                           for i, c in (("a", "wbc"), ("b", "ik_teleop"), ("c", None))) + json.dumps({"id": "d"}) + "\n")
    assert [e.get("controller") for e in read_episodes(old)] == ["qp_wbc", "ik_wbc", None, None]


def test_the_old_settings_dir_moves_once(tmp_path):
    """The node was ``ik_teleop``: its data dir (the persisted IK settings) becomes ik_wbc's, once."""
    from robot_utils.nodes.ik_wbc.node import adopt_old_dir
    old, new = tmp_path / "ik_teleop", tmp_path / "ik_wbc"
    old.mkdir()
    (old / SETTINGS_FILE).write_text(json.dumps({"floor": 0.07}))
    adopt_old_dir(str(new), str(old))
    assert json.loads((new / SETTINGS_FILE).read_text()) == {"floor": 0.07} and not old.exists()
    old.mkdir()
    adopt_old_dir(str(new), str(old))                                 # the new one exists: nothing moves
    assert old.exists()


def test_switch_in_process_mode_and_y_arms_the_new_controller(tmp_path, tmp_sock_dir):
    """``--control process``: the switch runs in the teleop's control process (its WBC client, stream and loop);
    after it, Y arms the new controller (its datagrams), and a switch while armed is refused."""
    import threading
    from dataclasses import replace
    from quest_teleop.fake_headset import Headset, HeadsetState
    from robot_utils.nodes.quest_teleop.proc_node import ProcQuestTeleopNode
    fakes = {k: FakeWbc(unix_path=os.path.join(tmp_sock_dir, f"{k}.p.sock")) for k in ("qp_wbc", "ik_wbc")}
    srvs = {k: serve(f.app) for k, f in fakes.items()}
    for f in fakes.values():
        f.row["state"] = 2.0
    headset = FakeHeadsetServer()
    node = ProcQuestTeleopNode(srvs["qp_wbc"][0], ik_wbc=srvs["ik_wbc"][0], arm=None, swerve=None,
                               quest_host="127.0.0.1", quest_port=headset.port, ar="off", data_dir=str(tmp_path / "q"))
    url, srv, th = serve(quest_app(node))
    idle = HeadsetState()
    y = replace(idle, left=replace(idle.left, secondary=True))
    state, halt, hs = {"s": idle}, threading.Event(), Headset()

    def play():
        while not halt.is_set():
            headset.send(hs.frame(state["s"], time.monotonic()))
            time.sleep(1 / 72)
    pt = threading.Thread(target=play, daemon=True)
    pt.start()
    http = httpx.Client(base_url=url, timeout=30)
    try:
        wait_for(lambda: (http.get("/state").json()["headset"] or {}).get("frames", 0) > 5, 10)
        assert http.post("/controller", json={"use": "auto"}).json()["next"] == "qp_wbc"
        http.post("/start").raise_for_status()
        assert fakes["qp_wbc"].enabled
        r = http.post("/controller", json={"use": "ik_wbc"})
        assert r.status_code == 200, r.text
        assert fakes["ik_wbc"].enabled and not fakes["qp_wbc"].enabled and fakes["qp_wbc"].lease_client is None
        assert node.wbc_target == srvs["ik_wbc"][0] and node._ctl_kw["wbc"] == srvs["ik_wbc"][0]
        wait_for(lambda: (http.get("/state").json()["wbc"] or {}).get("stream_age") is not None, 5)
        n_before = len(fakes["ik_wbc"].datagrams)
        time.sleep(0.8)
        state["s"] = y
        wait_for(lambda: http.get("/state").json()["teleop"]["armed"], 5)
        state["s"] = idle
        wait_for(lambda: any(d.get("armed") for _, d in fakes["ik_wbc"].datagrams[n_before:]), 3)
        r = http.post("/controller", json={"use": "qp_wbc"})
        assert r.status_code == 409 and "disarm" in r.json()["detail"] and fakes["ik_wbc"].enabled
        http.post("/stop").raise_for_status()
        assert not fakes["ik_wbc"].enabled and fakes["ik_wbc"].lease_client is None
    finally:
        halt.set()
        pt.join(1)
        http.close()
        stop((srv, th), *[(s[1], s[2]) for s in srvs.values()])
        headset.close()
        for f in fakes.values():
            f.close()
