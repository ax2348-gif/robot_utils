"""The WBC's component slots (docs/wbc.md "Slots"; wbc/slots.py): the model built from the active EEs only (an empty
arm's joints locked at q = 0, out of nv), an empty base fixed at zero twist, slot changes refused while enabled and
applied while disabled (the thread and the process modes), the stream's columns stable across changes (NaN for an
empty slot), datagrams naming an empty slot's EE ignored, the HTTP API."""
import json
import socket
import tempfile
import time

import httpx
import numpy as np
import pytest

from helpers import Clock, serve, stop, wait_for
from wbc_fakes import FakeArm

from robot_utils.nodes.common.lease import RequestError
from robot_utils.nodes.wbc.model import WbcModel, ee_specs, fetch_urdf
from robot_utils.nodes.wbc.slots import Slots

pin = pytest.importorskip("pinocchio")
ARMS = ("arm_left", "arm_right")


@pytest.fixture(scope="module")
def bimanual():
    urdf, _ = fetch_urdf("local", "rebot_bimanual")
    return urdf, ee_specs("rebot_bimanual")


def test_model_from_the_active_ees_only_locks_the_absent_arm_at_zero():
    urdf, _ = fetch_urdf("local", "openarm_bimanual")
    specs = ee_specs("openarm_bimanual")
    full = WbcModel(urdf, specs)
    left = WbcModel(urdf, specs[:1])
    assert full.nv == 3 + 14 and left.nv == 3 + 7 and list(left.ees) == ["arm_left"]
    assert not any(n.startswith("arm_right_joint") for n in left.model.names)
    assert set(left.arm_v) == {"arm_left"} and len(left.arm_v["arm_left"]) == 7
    # the absent arm hangs where the full model puts it at q = 0 (neutral), the present one moves as before
    ql = np.array([0.2, -0.1, 0.3, 1.2, 0.1, -0.2, 0.3])
    qf = full.config((0.1, -0.2, 0.3), {"arm_left": ql, "arm_right": np.zeros(7)})
    qs = left.config((0.1, -0.2, 0.3), {"arm_left": ql})
    for m, q in ((full, qf), (left, qs)):
        m.update(q)
    fid = lambda m, n: m.model.getFrameId(n)                        # noqa: E731
    for link in ("arm_right_end_link", "arm_left_end_link"):
        a = full.data.oMf[fid(full, link)]
        b = left.data.oMf[fid(left, link)]
        assert np.allclose(a.translation, b.translation, atol=1e-9) and np.allclose(a.rotation, b.rotation), link


def test_slots_build_change_and_refuse(bimanual):
    _, specs = bimanual
    s = Slots.build(specs, empty=["arm_right"])
    assert s.active == ["arm_left"] and s.arm_targets() == {"arm_left": "arm_left"}
    assert s.swerve_target == "swerve" and s.estimator_target == "estimator"
    b = s.changed({"base": None})
    assert b.base_empty and b.swerve_target is None and b.estimator_target is None and b.swerve == "swerve"
    f = b.changed({"arm_right": "arm_right", "base": {"swerve": "swerve", "estimator": "estimator"}})
    assert f.active == list(ARMS) and not f.base_empty
    assert f.describe() == "arm_left=arm_left, arm_right=arm_right, base=swerve+estimator"
    with pytest.raises(ValueError, match="at least one arm"):
        s.changed({"arm_left": None})
    with pytest.raises(ValueError, match="no slot"):
        s.changed({"arm_middle": None})
    with pytest.raises(ValueError):
        s.changed({"arm_left": "not a/name"})
    with pytest.raises(ValueError, match="no slot"):
        Slots.build(specs, empty=["wheel"])
    d = s.doc(present=lambda n: n == "arm_left")
    assert d["active"] == ["arm_left"] and d["slots"]["arm_right"]["empty"] and d["slots"]["arm_right"]["node"] is None
    assert d["slots"]["arm_right"]["candidates"] == [{"name": "arm_right", "present": False}]
    assert d["slots"]["base"]["default"] == {"swerve": "swerve", "estimator": "estimator"}
    assert d["slots"]["arm_left"]["side"] == "left" and d["slots"]["arm_right"]["side"] == "right"   # the profile's
    one = Slots.build(ee_specs("rebot"), arm="arm")              # the one-arm robot: one arm slot + the base
    assert one.ees == ("arm",) and one.arm_targets() == {"arm": "arm"}
    assert one.doc(present=lambda n: None)["slots"]["arm"]["side"] is None      # a lone arm: no side


@pytest.fixture
def two_arms():
    d = tempfile.mkdtemp(prefix="wbcs")
    arms, urls, srvs = {}, {}, []
    for e in ARMS:
        arms[e] = FakeArm(f"{d}/{e}.joint.sock")
        url, srv, th = serve(arms[e].app)
        urls[e] = url
        srvs.append((srv, th))
    yield d, arms, urls
    for a in arms.values():
        a.close()
    for s in srvs:
        stop(s)


def test_thread_mode_empty_arm_and_base_then_refill(bimanual, two_arms):
    from robot_utils.nodes.wbc.node import WbcNode
    urdf, specs = bimanual
    d, arms, urls = two_arms
    clock = Clock(time.monotonic())
    node = WbcNode(WbcModel(urdf, specs), arms=urls, arm_sockets={e: f"{d}/{e}.joint.sock" for e in ARMS},
                   swerve="swerve", estimator="estimator", clock=clock, udp_host="127.0.0.1", udp_port=0,
                   unix_socket=d + "/wbc.target.sock", empty=("arm_right", "base"))
    node.receiver.start()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        assert node.model.nv == 3 + 6 and node.ees == ["arm_left"] and set(node.arm_targets) == {"arm_left"}
        assert node.swerve_target is None and node.estimator_target is None
        assert {"arm_right_cmd_x", "arm_right_q_cmd6", "arm_right_limited_by"} <= set(node.fields)   # stable schema
        n_fields = len(node.fields)
        tok, _ = node.acquire("test")
        node.enable(tok)
        assert arms["arm_left"].enabled and not arms["arm_right"].enabled and arms["arm_right"].token is None
        assert node.base is None
        s = node.open_session(tok)

        def step(n=1):
            for _ in range(n):
                clock.t += 0.01
                node.step()
                time.sleep(0.0015)
        step(3)
        row = dict(zip(node.fields, node.hub.recent(1, "tick")[0]))
        assert np.isfinite(row["arm_left_cmd_x"]) and np.isnan(row["arm_right_cmd_x"])
        assert np.isnan(row["arm_right_q_cmd1"]) and np.isnan(row["arm_right_limited_by"])
        assert row["arm_left_limited_by"] == 0.0
        # arm at the commanded pose with a far target and a base velocity: the base stays at zero ("no base");
        # the empty slot's EE in the datagram is ignored (counted), the rest applies
        m = node.model
        T = m.fk(m.config((0, 0, 0), node.q_cmd), "arm_left")
        from robot_utils.nodes.wbc.targets import R_to_quat
        q = [float(v) for v in R_to_quat(T.rotation)]
        seq = 0
        for i in range(60):
            seq += 1
            goal = T.translation + [min(0.01 * i, 0.4), 0.0, 0.0]
            msg = {"type": "target", "session": s["session"], "seq": seq, "t": None, "armed": True,
                   "arm_seq": s["arm_seq"] + 1, "base": {"mode": "free"},
                   "ees": {"arm_left": {"pos": [float(v) for v in goal], "quat": q},
                           "arm_right": {"pos": [0.3, -0.2, 0.9], "quat": [0, 0, 0, 1]}}}
            udp.sendto(json.dumps(msg).encode(), ("127.0.0.1", node.receiver.udp_port))
            time.sleep(0.003)
            step()
        assert node.armed, node.disarm_reason
        assert node.latch_counts["empty_slot_ees"] > 0 and node.receiver.counts["dropped"].get("invalid", 0) == 0
        row = dict(zip(node.fields, node.hub.recent(1, "tick")[0]))
        assert row["base_vx"] == 0.0 and row["base_vy"] == 0.0 and row["base_w"] == 0.0
        assert np.isfinite(row["arm_left_tgt_x"]) and np.isnan(row["arm_right_tgt_x"])
        # a slot change while enabled: 409, nothing changed
        with pytest.raises(RequestError) as ei:
            node.set_slots({"arm_right": urls["arm_right"]})
        assert ei.value.status == 409 and node.ees == ["arm_left"]
        assert node.slots_doc()["changeable"] is False
        node.disable("test")
        # disabled: both arms back; the model has both arms' joints, the columns are the same
        doc = node.set_slots({"arm_right": urls["arm_right"]})
        assert doc["active"] == list(ARMS) and node.model.nv == 3 + 12 and len(node.fields) == n_fields
        assert set(node.arm_targets) == set(ARMS) and node.arm_sockets["arm_right"] == f"{d}/arm_right.joint.sock"
        tok2 = tok
        node.enable(tok2)
        assert arms["arm_left"].enabled and arms["arm_right"].enabled
        step(3)
        row = dict(zip(node.fields, node.hub.recent(1, "tick")[0]))
        assert np.isfinite(row["arm_right_cmd_x"]) and np.isfinite(row["arm_left_cmd_x"])
        assert "slots: arm_left=" in " ".join(e["msg"] for e in node.events.list())
        st = node.state_dict()
        assert st["ees"] == list(ARMS) and st["slots"]["slots"]["base"]["empty"] is True
    finally:
        if node.enabled:
            node.disable("test end")
        node.receiver.close()
        udp.close()


def test_process_mode_reconfigure_over_http(bimanual, two_arms):
    from robot_utils.nodes.wbc.proc_node import ProcNode
    from robot_utils.nodes.wbc.server import create_app
    urdf, specs = bimanual
    d, arms, urls = two_arms
    node = ProcNode(WbcModel(urdf, specs), arms=urls, arm_sockets={e: f"{d}/{e}.joint.sock" for e in ARMS},
                    swerve=None, estimator=None, udp_host="127.0.0.1", udp_port=0, unix_socket=d + "/t.sock")
    url, srv, th = serve(create_app(node))
    http = httpx.Client(base_url=url, timeout=30)
    try:
        g = http.get("/slots").json()
        assert g["active"] == list(ARMS) and g["changeable"] and g["slots"]["base"]["empty"] is True
        r = http.post("/slots", json={"arm_right": None})
        assert r.status_code == 200, r.text
        assert r.json()["active"] == ["arm_left"] and node.ees == ["arm_left"] and node.model.nv == 3 + 6
        st = http.get("/state").json()
        assert st["ees"] == ["arm_left"] and set(st["model"]["ees"]) == {"arm_left"}
        from robot_utils.nodes.wbc.node import robot_name
        assert st["robot"] == robot_name(None) == g["robot"]      # the profile's name (here the default)
        assert st["slots"]["slots"]["arm_right"]["side"] == "right" and st["slots"]["slots"]["arm_right"]["empty"]
        assert http.post("/slots", json={"arm_left": None}).status_code == 422          # no arm left
        assert http.post("/slots", json={"wheel": None}).status_code == 422
        assert st["process"]["alive"] and st["state"] == "disabled"
        tok = http.post("/lease", json={"client": "t"}).json()["token"]
        h = {"X-Lease-Token": tok}
        r = http.post("/enable", headers=h)
        assert r.status_code == 200, r.text
        assert arms["arm_left"].enabled and not arms["arm_right"].enabled
        wait_for(lambda: len(arms["arm_left"].commands) > 10, 5)
        assert not arms["arm_right"].commands
        rows = node.hub.recent(1, "tick")
        row = dict(zip(node.fields, rows[0]))
        assert np.isfinite(row["arm_left_cmd_x"]) and np.isnan(row["arm_right_cmd_x"])
        r = http.post("/slots", json={"arm_right": urls["arm_right"]})
        assert r.status_code == 409 and "disable" in r.json()["detail"]
        assert http.post("/disable", headers=h).status_code == 200
        wait_for(lambda: not node.enabled, 3)
        r = http.post("/slots", json={"arm_right": urls["arm_right"]})
        assert r.status_code == 200, r.text
        assert r.json()["active"] == list(ARMS)
        r = http.post("/enable", headers=h)
        assert r.status_code == 200, r.text
        wait_for(lambda: len(arms["arm_right"].commands) > 10, 5)
        st = http.get("/state").json()
        assert st["ees"] == list(ARMS) and set(st["arms"]) == set(ARMS) and not st["process"]["fault"]
        assert http.post("/disable", headers=h).status_code == 200
    finally:
        http.close()
        stop((srv, th))
        node.close()
