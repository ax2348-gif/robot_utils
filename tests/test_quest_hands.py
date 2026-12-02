"""The Quest teleop's hand mapping from the WBC (tools/quest_teleop/hands.py; docs/quest_teleop_node.md "Hands and
arms"): the WBC's active arm slots and their sides decide which hand drives which arm (one right arm, one left arm, one
arm of a two-arm profile, two arms), mirror pairing forced off with one arm, overrides and their refusal at Start, the
e-stop's direct targets from the WBC's slots, re-derived at every Start. Real sockets for the node (fake WBC, fake
arm / swerve e-stop endpoints, fake headset)."""
import os
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from helpers import serve, stop, wait_for
from quest_teleop_fakes import FakeWbc, slots_doc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quest_teleop.body_frozen import Config, TeleopCore  # noqa: E402
from quest_teleop.fake_headset import FakeHeadsetServer  # noqa: E402
from quest_teleop.hands import Layout, MappingError, derive, fallback, parse_override  # noqa: E402
from quest_teleop.teleop import apply_mapping  # noqa: E402

HANDS = {"left": "arm_left", "right": "arm_right"}


def wbc_layout(robot, empty=()):
    """The Layout a real WBC's slots give (slots.Slots from the profile's arms, as the WBC builds them)."""
    from robot_utils import robots
    from robot_utils.nodes.wbc.model import EESpec
    from robot_utils.nodes.wbc.slots import Slots
    specs = tuple(EESpec.from_arm(a) for a in robots.load(robot).arms)
    doc = Slots.build(specs, empty=empty).doc(present=lambda n: None)
    return Layout.from_state({"slots": {**doc, "robot": robot}, "robot": robot})


def test_derived_mapping_per_robot():
    one = wbc_layout("rebot")                                           # the reBot: one arm, no side -> right hand
    assert one.arms == [("arm", None, "arm")] and one.base and one.swerve == "swerve" and one.robot == "rebot"
    m = derive(one, None, "auto")
    assert (m.hand, m.ee, m.hands, m.mirror, m.source) == ("right", "arm", None, "off", "wbc")
    left = wbc_layout("openarm_bimanual", ("arm_right", "base"))         # the OpenArm bench: the left arm alone
    assert left.active == ["arm_left"] and left.empty == ["arm_right"] and not left.base and left.swerve is None
    m = derive(left, None, "off")
    assert (m.hand, m.ee, m.hands, m.mirror_forced_off, m.notes) == ("left", "arm_left", None, None, [])
    right = wbc_layout("openarm_bimanual", ("arm_left",))                # one right arm of a two-arm profile
    m = derive(right, None, "off")
    assert (m.hand, m.ee, m.hands) == ("right", "arm_right", None)
    both = wbc_layout("rebot_bimanual")                                  # two arms: two-hand teleop
    m = derive(both, None, "auto")
    assert (m.hand, m.ee, m.hands, m.mirror, m.mirror_forced_off) == ("right", "arm_right", HANDS, "auto", None)
    # the side, not the name or the order, decides
    swapped = Layout(arms=[("arm_left", "right", "a"), ("arm_right", "left", "b")])
    assert derive(swapped).hands == {"left": "arm_right", "right": "arm_left"}
    assert derive(Layout(arms=[("x", None, None), ("y", None, None)])).hands == {"left": "x", "right": "y"}
    assert derive(Layout(arms=[("x", None, None), ("y", "left", None)])).hands == {"left": "y", "right": "x"}
    assert derive(Layout(arms=[("x", "left", None)])).hand == "left"
    with pytest.raises(MappingError, match="no active arm"):
        derive(Layout(arms=[]))
    assert Layout.from_state({"state": "disabled"}) is None and Layout.from_state({"slots": None}) is None


def test_mirror_forced_off_with_one_arm():
    for robot, empty in (("rebot", ()), ("openarm_bimanual", ("arm_right",))):
        m = derive(wbc_layout(robot, empty), None, "auto")
        assert m.mirror == "off" and m.mirror_forced_off == "one arm" and len(m.notes) == 1
        assert "forced off" in m.notes[0]
        cfg = Config(mirror="auto")
        apply_mapping(cfg, m, wbc_layout(robot, empty))
        assert cfg.mirror == "off" and cfg.hands is None
    m = derive(wbc_layout("rebot_bimanual"), None, "mirror")             # two arms: as configured
    assert m.mirror == "mirror" and m.mirror_forced_off is None and not m.notes
    m = derive(wbc_layout("rebot_bimanual"), {"hand": "left", "ee": None, "hands": None}, "auto")   # one hand chosen
    assert m.mirror == "off" and m.mirror_forced_off == "one arm"


def test_overrides_and_their_refusal():
    left = wbc_layout("openarm_bimanual", ("arm_right", "base"))
    m = derive(left, parse_override("right"))                            # the lone left arm by the right hand
    assert (m.hand, m.ee, m.hands, m.source) == ("right", "arm_left", None, "override")
    m = derive(left, parse_override(ee="arm_left"))
    assert (m.hand, m.ee) == ("left", "arm_left")
    with pytest.raises(MappingError, match="arm_right: not an active arm") as e:
        derive(left, parse_override(ee="arm_right"))
    assert "empty slots: arm_right" in str(e.value)
    with pytest.raises(MappingError, match="--hands names arm_right"):
        derive(left, parse_override(hands="left=arm_left,right=arm_right"))
    m = derive(left, parse_override(hands="right=arm_left"))             # one hand through --hands
    assert (m.hand, m.ee, m.hands) == ("right", "arm_left", None)
    both = wbc_layout("rebot_bimanual")
    m = derive(both, parse_override("left"))                             # one-hand teleop on the left arm
    assert (m.hand, m.ee, m.hands) == ("left", "arm_left", None)
    m = derive(both, parse_override(hands="left=arm_right,right=arm_left"), "auto")
    assert m.hands == {"left": "arm_right", "right": "arm_left"} and m.mirror == "auto" and m.ee == "arm_left"
    assert parse_override() is None
    for bad in ("left", "middle=arm", "left=", "left=a,up=b"):
        with pytest.raises(ValueError):
            parse_override(hands=bad)
    assert fallback(None) == ("right", "arm", None)                      # a WBC without slots
    assert fallback(parse_override(hands="left=a")) == ("left", "a", {"left": "a"})
    assert fallback(parse_override("left", "arm_left")) == ("left", "arm_left", None)


def test_no_base_turns_the_sticks_and_head_walking_off():
    lay = wbc_layout("openarm_bimanual", ("arm_right", "base"))
    cfg = Config()
    notes = apply_mapping(cfg, derive(lay), lay)
    assert cfg.base is False and cfg.head_walk is False and cfg.active == ("arm_left",)
    assert any("no base" in n for n in notes)
    core = TeleopCore(cfg)
    core.sticks_live = True
    assert core.stick_v({"base_velocity": [0.45, 0.0, 0.8]}) == [0.0, 0.0, 0.0]
    cfg.base = True
    assert core.stick_v({"base_velocity": [0.45, 0.0, 0.8]})[0] > 0.1


# -- the node --------------------------------------------------------------------------------------------------

def estop_app(seen, name):
    app = FastAPI()

    @app.post("/estop")
    def estop(body: dict | None = None):
        seen.append(name)
        return {"latched": True}
    return app


@pytest.fixture
def env(tmp_path, tmp_sock_dir, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    ends = {n: serve(estop_app(seen, n)) for n in ("arm_left", "arm_right", "swerve")}
    urls = {n: e[0] for n, e in ends.items()}
    fake = FakeWbc(unix_path=os.path.join(tmp_sock_dir, "wbc.h.sock"), ees=("arm_left", "arm_right"))
    fake.row["state"] = 2.0
    wurl, wsrv, wth = serve(fake.app)
    headset = FakeHeadsetServer()
    made = []

    def node(**kw):
        from robot_utils.nodes.quest_teleop.node import QuestTeleopNode
        from robot_utils.nodes.quest_teleop.server import create_app
        n = QuestTeleopNode(wurl, quest_host="127.0.0.1", quest_port=headset.port, ar="off",
                            cfg=Config(mirror="auto"), **kw)
        url, srv, th = serve(create_app(n))
        made.append((srv, th))
        wait_for(lambda: headset.n_clients >= 1 and n.stream.latest()[0] is not None, 5)
        return n, httpx.Client(base_url=url, timeout=10)
    yield {"fake": fake, "urls": urls, "seen": seen, "node": node}
    for m in made:
        stop(m)
    stop((wsrv, wth), *[(e[1], e[2]) for e in ends.values()])
    headset.close()
    fake.close()


def test_node_maps_from_the_wbc_each_start_and_estops_its_slots(env):
    fake, urls, seen = env["fake"], env["urls"], env["seen"]
    # the OpenArm bench: arm_left alone, no base; mirror auto configured
    fake.slots = slots_doc([("arm_left", "left", urls["arm_left"]), ("arm_right", "right", None)],
                           robot="openarm_bimanual")
    node, http = env["node"]()
    try:
        wait_for(lambda: node.layout is not None, 3)                     # the 1 Hz poll read the slots
        s = http.get("/state").json()["config"]
        assert s["mapping"]["running"] is False and s["mapping"]["hands"] == {"left": "arm_left"}   # the preview
        assert s["robot"] == "openarm_bimanual" and s["arm"] == urls["arm_left"] and s["swerve"] is None
        assert http.post("/start").status_code == 200
        s = http.get("/state").json()
        c = s["config"]
        assert (c["hand"], c["ee"], c["hands"], c["mirror"]) == ("left", "arm_left", None, "off")
        assert c["mapping"]["mirror_forced_off"] == "one arm" and c["mapping"]["mirror_configured"] == "auto"
        assert c["mapping"]["source"] == "wbc" and c["mapping"]["base"] is False and c["base"] is False
        forced = [e for e in s["events"] if "forced off" in e["msg"]]
        assert len(forced) == 1                                          # once per Start
        hints = [b for n, b in fake.calls if n == "hints"][-1]
        assert set(hints["ees"]) == {"arm_left"}
        out = node.estop("test", "pytest")                               # the e-stop: the WBC's arm node, no swerve
        assert set(out["targets"]) == {"arm", "wbc"} and seen == ["arm_left"]
        wait_for(lambda: node.phase == "stopped", 5)
        # the slots change while stopped: both arms and the base; the next Start re-derives
        fake.estops.clear()
        fake.slots = slots_doc([("arm_left", "left", urls["arm_left"]), ("arm_right", "right", urls["arm_right"])],
                               base=urls["swerve"], robot="openarm_bimanual")
        assert http.post("/start").status_code == 200
        c = http.get("/state").json()["config"]
        assert c["hands"] == HANDS and c["mirror"] == "auto" and c["mapping"]["mirror_forced_off"] is None
        assert c["base"] is True
        seen.clear()
        node.estop("test", "pytest")
        assert sorted(seen) == ["arm_left", "arm_right", "swerve"]
        wait_for(lambda: node.phase == "stopped", 5)
        c = http.get("/state").json()["config"]
        assert c["hands"] is None and c["hand"] == "right" and c["mirror"] == "auto"   # the configured, restored
    finally:
        http.close()


def test_node_override_refused_at_start(env):
    fake, urls = env["fake"], env["urls"]
    fake.slots = slots_doc([("arm_left", "left", urls["arm_left"]), ("arm_right", "right", None)])
    node, http = env["node"](hands_override=parse_override(ee="arm_right"))
    try:
        r = http.post("/start")
        assert r.status_code == 409 and "hand mapping" in r.json()["detail"] and "arm_right" in r.json()["detail"]
        assert fake.lease_client is None and "hints" not in fake.names() and "enable" not in fake.names()
        assert "not an active arm" in http.get("/state").json()["error"]
        node.hands_override = parse_override("right")                  # the lone left arm by the right hand
        assert http.post("/start").status_code == 200
        c = http.get("/state").json()["config"]
        assert (c["hand"], c["ee"], c["mapping"]["source"]) == ("right", "arm_left", "override")
        assert http.post("/stop").status_code == 200
    finally:
        http.close()


def test_estop_targets_without_slots_read(tmp_sock_dir):
    """Never read the WBC's slots: no direct targets (the WBC fans out to its own), or with ``estop_scan`` (the
    node's command line) the arm nodes and the swerve whose sockets are on this machine."""
    from robot_utils.nodes.common.serve import socket_dir
    from robot_utils.nodes.quest_teleop.node import QuestTeleopNode
    d = socket_dir()
    d.mkdir(parents=True, exist_ok=True)
    for f in ("arm_left.joint.sock", "swerve.sock"):
        (d / f).touch()
    n = QuestTeleopNode("http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9)
    assert n.arm_targets == [] and n.swerve_target is None
    n = QuestTeleopNode("http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9, estop_scan=True)
    assert n.arm_targets == ["arm_left"] and n.swerve_target == "swerve" and "sockets" in n.estop_source()
    n.layout = Layout(arms=[("arm_right", "right", "arm_right")], base=False)
    assert n.arm_targets == ["arm_right"] and n.swerve_target is None              # the slots, once read
    n = QuestTeleopNode("http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9, arm="", swerve="",
                        estop_scan=True)
    assert n.arm_targets == [] and n.swerve_target is None                         # 'none': off


def test_cli_maps_from_the_wbc_and_refuses_an_inactive_override(capsys):
    """tools/quest_teleop/teleop.py follows the same rule: an override naming an inactive EE exits 2, lease
    released, nothing enabled."""
    from quest_teleop import teleop as T
    fake = FakeWbc(ees=("arm_left", "arm_right"))
    fake.slots = slots_doc([("arm_left", "left", "arm_left"), ("arm_right", "right", None)])
    url, srv, th = serve(fake.app)
    headset = FakeHeadsetServer()
    try:
        rc = T.main(["--quest", "127.0.0.1", "--quest-port", str(headset.port), "--wbc", url, "--ee", "arm_right"])
        assert rc == 2 and "not an active arm" in capsys.readouterr().err
        assert fake.lease_client is None and "enable" not in fake.names()
    finally:
        stop((srv, th))
        headset.close()
        fake.close()
