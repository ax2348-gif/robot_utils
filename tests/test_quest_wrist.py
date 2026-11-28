"""The wrist point (tools/quest_teleop/wrist.py; body_frozen.py "The wrist point"): the clutch mapping reads each
controller at a fixed offset in its grip frame, per physical hand. The mapping (a turn about the wrist point gives no
translation, clutch invariance, mirror pairing uses the physical hand's offset, zero = the targets before), the
operator profiles (validation, the admin file, selection at Start), both calibration solvers on synthetic data with
their refusals, the live calibration, the offline CLI, and the node's API and page."""
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quest_teleop import body as B  # noqa: E402
from quest_teleop import frames as F  # noqa: E402
from quest_teleop import wrist as WR  # noqa: E402
from quest_teleop.body_frozen import Config, MultiCore, RobotState, TeleopCore, hand_pose  # noqa: E402
from quest_teleop.fake_headset import Headset, HeadsetState, _rpy  # noqa: E402
from quest_teleop.quest_stream import Frame, QuestGate  # noqa: E402

HANDS = {"left": "arm_left", "right": "arm_right"}
IDLE = HeadsetState()
LEFT_R, RIGHT_R = (-0.05, 0.04, 0.03), (0.035, 0.05, 0.015)      # distinct offsets: which one a hand uses shows


def grip(s, hand, g=1.0):
    return replace(s, **{hand: replace(getattr(s, hand), grip=g)})


def wrist_op(h, r):
    """The wrist point of a fake-headset hand (operator FLU): p + R r (wrist.py, in operator axes)."""
    return np.asarray(h.pos, float) + _rpy(*h.rpy) @ np.asarray(r, float)


def turned_about(s, hand, rpy, r):
    """The hand turned to ``rpy`` about its wrist point for offset ``r`` (the wrist point stays put)."""
    h = getattr(s, hand)
    w = wrist_op(h, r)
    pos = w - _rpy(*rpy) @ np.asarray(r, float)
    return replace(s, **{hand: replace(h, rpy=tuple(rpy), pos=tuple(float(x) for x in pos))})


class Rig:
    """The fake headset's frames through the gate into a core (one hand: TeleopCore, ``hands``: MultiCore); a fake
    WBC row per arm that tracks the targets exactly."""

    def __init__(self, hands=None, **kw):
        self.hs, self.gate = Headset(), QuestGate(rate_window=0.0, recover_s=0.0)
        if hands:
            self.core = MultiCore(Config(hand="right", ee="arm_right", hands=dict(hands), **kw))
            ees = list(hands.values())
        else:
            self.core = TeleopCore(Config(**kw))
            ees = ["arm"]
        self.rob = {e: RobotState(0.0, np.array([1.5, 2.1 + 0.3 * i, 0.8]), F.rot_axis((1, 1, 0), 0.4 + i), 1.0,
                                  2.0, 0.3, 0.0) for i, e in enumerate(ees)}
        self.single = not hands
        self.t = 100.0
        self.cmd = None
        self.cmds: list = []

    def robot(self):
        return self.rob["arm"] if self.single else dict(self.rob)

    def frame(self, s):
        self.t += 0.01
        d = self.hs.frame(s, self.t)
        for r in self.rob.values():
            r.t_recv = self.t
        self.core.on_frame(d, self.gate.check(Frame(d, self.t, 1)), self.robot(), self.t)
        self.cmd = self.core.command(self.t, self.gate.fresh(self.t), self.robot())
        if isinstance(self.cmd, dict):
            for e, ee in self.cmd["ees"].items():
                self.rob[e].ee_p = np.array(ee["pos"])
                self.rob[e].ee_r = F.matrix_from_quat(ee["quat"])
        self.cmds.append(self.cmd)
        self.last = d
        return self.cmd

    def frames(self, s, n=5):
        for _ in range(n):
            self.frame(s)
        return self.cmd

    def arm(self, s=IDLE):
        self.frames(s, 3)
        self.core.on_arm(self.last)
        return self.frames(s, 3)

    def pose(self, ee="arm"):
        e = self.cmd["ees"][ee]
        return np.array(e["pos"]), F.matrix_from_quat(e["quat"])


def _turn(rig, s0, hand, r_used, rpy, ee="arm", steps=20):
    """Engage ``hand``, then turn it about the wrist point for ``r_used`` in steps; the targets before and after."""
    s = grip(s0, hand)
    rig.frames(s, 3)
    p0, R0 = rig.pose(ee)
    for k in range(1, steps + 1):
        rig.frame(turned_about(s, hand, tuple(np.multiply(rpy, k / steps)), r_used))
    p1, R1 = rig.pose(ee)
    return (p0, R0), (p1, R1)


# -- the mapping --------------------------------------------------------------------------------------------


def test_a_turn_about_the_wrist_point_is_a_pure_rotation_of_the_target():
    rpy = (0.5, -0.6, 0.4)                                   # roll, pitch and yaw of the wrist: ~50 deg
    rig = Rig(wrist={"left": LEFT_R, "right": RIGHT_R})
    rig.arm()
    (p0, R0), (p1, R1) = _turn(rig, IDLE, "right", RIGHT_R, rpy)
    assert np.linalg.norm(p1 - p0) < 1e-6                     # no translation
    ang = F.rotation_angle(R1 @ R0.T)
    assert abs(ang - F.rotation_angle(_rpy(*rpy))) < 1e-6    # the full rotation
    # the grip origin (no offset): the same motion translates the target by the wrist's swing
    rig = Rig()
    rig.arm()
    (q0, _), (q1, _) = _turn(rig, IDLE, "right", RIGHT_R, rpy)
    expect = np.linalg.norm((_rpy(*rpy) - np.eye(3)) @ np.asarray(RIGHT_R))
    assert abs(np.linalg.norm(q1 - q0) - expect) < 1e-6 and expect > 0.03


def test_translation_still_maps_one_to_one():
    rig = Rig(wrist={"left": LEFT_R, "right": RIGHT_R})
    rig.arm()
    s = grip(IDLE, "right")
    rig.frames(s, 3)
    p0, R0 = rig.pose()
    moved = replace(s, right=replace(s.right, pos=tuple(np.add(s.right.pos, (0.1, -0.05, 0.08)))))
    rig.frames(moved, 3)
    p1, R1 = rig.pose()
    yaw = 0.3                                                # the robot's base yaw: operator forward = its forward
    np.testing.assert_allclose(p1 - p0, F.rot_z(yaw) @ np.array([0.1, -0.05, 0.08]), atol=1e-9)
    np.testing.assert_allclose(R1, R0, atol=1e-9)


def test_clutch_invariance_with_an_offset():
    rig = Rig(wrist={"left": LEFT_R, "right": RIGHT_R})
    rig.arm()
    s = grip(IDLE, "right")
    _turn(rig, IDLE, "right", (0.0, 0.0, 0.0), (0.3, 0.4, -0.2))           # an arbitrary motion, engaged
    held = rig.pose()
    # released, the hand turned and moved elsewhere; re-engaged there: nothing moves at the engagement
    away = turned_about(replace(IDLE, right=replace(IDLE.right, pos=(0.2, -0.3, -0.1))), "right", (-0.7, 0.2, 0.9),
                        RIGHT_R)
    rig.frames(away, 4)
    np.testing.assert_allclose(rig.pose()[0], held[0], atol=1e-9)
    rig.frame(grip(away, "right"))
    assert rig.core.eng is not None and rig.core.captured_now
    np.testing.assert_allclose(rig.pose()[0], held[0], atol=1e-9)
    np.testing.assert_allclose(rig.pose()[1], held[1], atol=1e-9)
    np.testing.assert_allclose(rig.core.eng.wrist, RIGHT_R)


def test_zero_offset_reproduces_the_grip_origin_targets_exactly():
    script = [IDLE] * 3
    s = grip(IDLE, "right")
    script += [s] * 3 + [turned_about(s, "right", (0.02 * k, -0.03 * k, 0.01 * k), RIGHT_R) for k in range(1, 25)]
    script += [replace(script[-1], right=replace(script[-1].right, grip=0.0))] * 3
    runs = []
    for wrist in (None, WR.NONE, {"left": (0, 0, 0)}):       # None, zeros, the right hand missing: all the grip origin
        rig = Rig(wrist=wrist)
        rig.arm()
        for st in script:
            rig.frame(st)
        runs.append(json.dumps(rig.cmds))
    assert runs[0] == runs[1] == runs[2]


def test_hand_pose_applies_the_offset_in_the_grip_frame():
    hs = Headset()
    d = hs.frame(replace(IDLE, right=replace(IDLE.right, rpy=(0.3, 0.2, -0.4))), 1.0)
    p, R = hand_pose(d, "right")
    pw, Rw = hand_pose(d, "right", np.array(RIGHT_R))
    np.testing.assert_allclose(pw, p + R @ np.array(RIGHT_R), atol=1e-12)
    np.testing.assert_allclose(Rw, R)
    assert hand_pose(d, "right", None)[0] is not None and np.array_equal(hand_pose(d, "right", None)[0], p)


def test_a_config_change_mid_engagement_moves_nothing():
    rig = Rig(wrist={"left": LEFT_R, "right": RIGHT_R})
    rig.arm()
    s = grip(IDLE, "right")
    rig.frames(s, 3)
    before = rig.pose()
    rig.core.cfg.wrist = {"left": (0, 0, 0), "right": (0.1, 0.0, 0.0)}   # e.g. a profile edited: next engagement only
    rig.frames(s, 3)
    np.testing.assert_allclose(rig.pose()[0], before[0], atol=1e-12)
    np.testing.assert_allclose(rig.core.eng.wrist, RIGHT_R)


@pytest.mark.parametrize("mirror", ["mirror", "straight"])
def test_the_physical_hand_keeps_its_own_offset_in_either_pairing(mirror):
    rig = Rig(hands=HANDS, mirror=mirror, wrist={"left": LEFT_R, "right": RIGHT_R})
    rig.arm()
    ee = "arm_right" if mirror == "mirror" else "arm_left"
    (p0, R0), (p1, R1) = _turn(rig, IDLE, "left", LEFT_R, (0.4, 0.5, -0.3), ee=ee)
    assert rig.core.mirrored is (mirror == "mirror") and rig.core.pairing["left"] == ee
    np.testing.assert_allclose(rig.core.cores["left"].eng.wrist, LEFT_R)
    assert np.linalg.norm(p1 - p0) < 1e-6                     # about the LEFT wrist point: no translation
    assert F.rotation_angle(R1 @ R0.T) > 0.5
    # about the right hand's point instead: it would translate (the offsets differ)
    rig = Rig(hands=HANDS, mirror=mirror, wrist={"left": LEFT_R, "right": RIGHT_R})
    rig.arm()
    (q0, _), (q1, _) = _turn(rig, IDLE, "left", RIGHT_R, (0.4, 0.5, -0.3), ee=ee)
    assert np.linalg.norm(q1 - q0) > 0.02


# -- the offsets and the profiles -------------------------------------------------------------------------------


def test_default_offsets_are_the_recorded_mean_mirrored_in_x():
    assert WR.DEFAULT == {"left": (-0.043, 0.044, 0.021), "right": (0.043, 0.044, 0.021)}
    s1 = {"left": (-47, 48, 26), "right": (47, 48, 26)}
    s2 = {"left": (-41, 37, 16), "right": (38, 43, 15)}
    for i in range(3):                                         # the mean over both sessions and both hands
        vals = [abs(s[h][i]) if i == 0 else s[h][i] for s in (s1, s2) for h in ("left", "right")]
        assert abs(np.mean(vals) - abs(WR.DEFAULT["right"][i]) * 1e3) < 1.0


@pytest.mark.parametrize("bad", [[0.1, 0.2], [0.0, float("nan"), 0.0], [0.2, 0.0, 0.0], "x", [0, 0, float("inf")]])
def test_offset_validation(bad):
    with pytest.raises(ValueError):
        WR.offset_vector(bad)


def _ops(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    from robot_utils.nodes.quest_teleop import operators as OP
    return OP


def test_profiles_builtins_file_validation_and_save(tmp_path, monkeypatch):
    OP = _ops(tmp_path, monkeypatch)
    f = OP.path()
    assert f == tmp_path / "cfg" / "robot_utils" / "quest_operators.yaml"
    prof, errs = OP.load()
    assert set(prof) == {"default", "none"} and errs == [] and not f.exists()    # reading never creates it
    assert OP.offsets_of(prof["default"]) == WR.DEFAULT and OP.offsets_of(prof["none"]) == WR.NONE
    f.parent.mkdir(parents=True)
    f.write_text("operators:\n"
                 "  alice: {left: [-0.04, 0.05, 0.02], right: [0.04, 0.05, 0.02], source: pivot, date: 2026-11-28}\n"
                 "  far: {left: [0.2, 0, 0], right: [0, 0, 0]}\n"
                 "  short: {left: [0, 0], right: [0, 0, 0]}\n"
                 "  nanny: {left: [.nan, 0, 0], right: [0, 0, 0]}\n"
                 "  onehand: {left: [0, 0, 0]}\n"
                 "  default: {left: [0, 0, 0], right: [0, 0, 0]}\n"
                 "  'bad name': {left: [0, 0, 0], right: [0, 0, 0]}\n")
    prof, errs = OP.load()
    assert set(prof) == {"default", "none", "alice"}
    assert len(errs) == 6 and any("far" in e and "0.15" in e for e in errs) and any("built in" in e for e in errs)
    assert prof["default"]["left"] == list(WR.DEFAULT["left"])                     # never overridden by the file
    assert OP.get("alice")["right"] == [0.04, 0.05, 0.02]
    with pytest.raises(KeyError, match="0.15"):
        OP.get("far")                                                              # the reason, not just "unknown"
    with pytest.raises(KeyError):
        OP.get("bob")
    saved = OP.save("bob", [-0.03, 0.04, 0.01], [0.03, 0.04, 0.01], "test")
    assert saved["name"] == "bob" and saved["date"]
    prof, errs = OP.load()
    assert set(prof) >= {"alice", "bob"} and len(errs) == 6                        # the other entries kept as they were
    for bad in ("default", "none", "a b", ""):
        with pytest.raises(ValueError):
            OP.save(bad, [0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError):
        OP.save("ok", [0.3, 0, 0], [0, 0, 0])


# -- calibration ---------------------------------------------------------------------------------------------


def _rand_rot(rng, scale):
    return F.rot_axis(rng.normal(size=3), abs(rng.normal()) * scale)


def _pivot_samples(r, n=300, noise=0.001, axes=None, drift=0.0, seed=1):
    rng = np.random.default_rng(seed)
    c = np.array([0.3, -0.4, -0.5])
    base = F.rot_axis((0.2, 1, 0.1), 0.8)
    out = []
    for i in range(n):
        u = i / n * 2 * math.pi
        if axes is None:   # pitch, yaw and roll of the wrist (about 35, 20, 45 deg)
            d = F.rot_axis((1, 0, 0), 0.6 * math.sin(u)) @ F.rot_axis((0, 1, 0), 0.35 * math.sin(2 * u + 1)) @ \
                F.rot_axis((0, 0, 1), 0.8 * math.sin(3 * u + 2))
        else:
            d = F.rot_axis(axes, 0.8 * math.sin(u))
        R = base @ d
        p = c + drift * np.array([i / n, 0, 0]) - R @ np.asarray(r) + rng.normal(scale=noise, size=3)
        out.append(WR.Sample(p, R))
    return out


def test_pivot_recovers_the_wrist():
    r = np.array([0.04, 0.05, 0.02])
    res = WR.solve_pivot(_pivot_samples(r))
    assert np.linalg.norm(np.array(res["r"]) - r) < 0.002
    assert res["residual_rms_m"] < 0.003 and res["spread_rad"][1] > WR.PIVOT_MIN_SPREAD and res["n"] == 300


def test_pivot_refusals():
    r = (0.04, 0.05, 0.02)
    with pytest.raises(WR.CalibError, match="frames"):
        WR.solve_pivot(_pivot_samples(r, n=50))
    with pytest.raises(WR.CalibError, match="turned too little"):
        WR.solve_pivot(_pivot_samples(r, axes=(1, 0, 0)))                 # one axis: r along it unobservable
    with pytest.raises(WR.CalibError, match="residual"):
        WR.solve_pivot(_pivot_samples(r, drift=0.15))                     # the forearm moved 15 cm
    with pytest.raises(WR.CalibError, match="0.15"):
        WR.solve_pivot(_pivot_samples((0.15, 0.1, 0.0)))                  # not a wrist


def _body_frame(r_in_grip, hand="right", tracked=True, rot=None, controller=True, jitter=0.0, rng=None):
    rot = rot if rot is not None else F.rot_axis((0.3, 1, 0.2), 0.7)
    p = np.array([0.2, -0.3, -0.4])
    w = p + rot @ np.asarray(r_in_grip) + (rng.normal(scale=jitter, size=3) if rng is not None else 0.0)
    jid = B.JOINT_IDS[f"{hand}_hand_wrist"]
    flags = B.VALID | (B.TRACKED if tracked else 0)
    return {"hands": {hand: {"active": controller, "position_tracked": controller, "orientation_tracked": controller,
                             "pose": F.matrix16_from_pose(p, rot) if controller else None}},
            "body": B.encode({jid: (w, np.eye(3), flags)})}


def test_body_solver_and_samples_from_frames():
    r = (0.045, 0.047, 0.025)
    rng = np.random.default_rng(3)
    ss = [WR.sample(_body_frame(r, rot=_rand_rot(rng, 1.0), jitter=0.001, rng=rng), "right") for _ in range(60)]
    res = WR.solve_body(ss)
    assert np.linalg.norm(np.array(res["r"]) - r) < 0.002 and res["n"] == 60     # the encoding rounds to 0.1 mm
    # untracked joint: a sample with no wrist; too few tracked frames: refused with the hint to use the pivot
    s = WR.sample(_body_frame(r, tracked=False), "right")
    assert s is not None and s.wrist is None
    assert WR.sample(_body_frame(r, controller=False), "right") is None
    with pytest.raises(WR.CalibError, match="pivot"):
        WR.solve_body(ss[:10] + [s] * 100)
    noisy = [WR.sample(_body_frame(r, rot=_rand_rot(rng, 1.0), jitter=0.03, rng=rng), "right") for _ in range(60)]
    with pytest.raises(WR.CalibError, match="spread"):
        WR.solve_body(noisy)


def test_live_calibration_solve_and_save(tmp_path, monkeypatch):
    OP = _ops(tmp_path, monkeypatch)
    from robot_utils.nodes.quest_teleop.wrist_calib import Calibration
    now = [10.0]
    cal = Calibration(clock=lambda: now[0])
    with pytest.raises(ValueError):
        cal.start("magic")
    with pytest.raises(ValueError):
        cal.save("x")                                                     # nothing to save yet
    cal.start("pivot", "right", seconds=5)
    r = np.array([0.04, 0.05, 0.02])
    for i, s in enumerate(_pivot_samples(r, n=400)):
        now[0] = 10.0 + i * 0.01
        cal.on_frame(now[0], {"hands": {"right": {"active": True, "pose": F.matrix16_from_pose(s.p, s.r)}}})
    info = cal.info()
    assert info["state"] == "collecting" and info["samples"] == {"right": 400}
    now[0] = 15.1
    info = cal.info()                                                     # the window ended: solved
    assert info["state"] == "done" and info["results"]["right"]["ok"] and info["saveable"]
    assert np.linalg.norm(np.array(info["results"]["right"]["r"]) - r) < 0.002
    with pytest.raises(ValueError, match="built in"):
        cal.save("default")
    prof = cal.save("carol")
    assert prof["right"] == pytest.approx(list(r), abs=0.002)
    assert prof["left"] == list(WR.DEFAULT["left"]) and "kept from 'default'" in prof["source"]
    assert OP.get("carol")["right"] == prof["right"] and cal.info()["saved"] == "carol"
    # a second calibration of the left hand only keeps carol's right hand
    now[0] = 20.0
    cal.start("pivot", "left", seconds=2)
    for i, s in enumerate(_pivot_samples(-r * [1, -1, -1], n=150)):
        now[0] = 20.0 + i * 0.01
        cal.on_frame(now[0], {"hands": {"left": {"active": True, "pose": F.matrix16_from_pose(s.p, s.r)}}})
    now[0] = 30.0
    assert cal.info()["state"] == "done"
    p2 = cal.save("carol")
    assert p2["right"] == prof["right"] and "kept from 'carol'" in p2["source"]
    # refused results: reported per hand, not saveable
    now[0] = 38.0
    cal.start("body", "both", seconds=2)
    now[0] = 40.0
    info = cal.info()
    assert not info["saveable"] and not info["results"]["left"]["ok"] and "need" in info["results"]["left"]["error"]
    with pytest.raises(ValueError, match="no hand"):
        cal.save("dave")


def test_offline_cli_from_a_recorded_session(tmp_path, monkeypatch, capsys):
    OP = _ops(tmp_path, monkeypatch)
    monkeypatch.setenv("ROBOT_UTILS_BROWSE_CACHE", str(tmp_path / "cache"))
    from robot_utils.nodes.common.protocol import pack_record
    from robot_utils.nodes.quest_teleop import wrist_calib as WC
    sess = tmp_path / "20261128-000000"
    sess.mkdir()
    r = np.array([-0.04, 0.045, 0.02])
    rng = np.random.default_rng(5)
    with open(sess / "quest_teleop.oplog.000.bin", "wb") as f:
        f.write(pack_record({"type": "event", "t_rx": 999.0, "kind": "teleop_start"}))
        for i, s in enumerate(_pivot_samples(r, n=300)):
            fr = _body_frame((-0.045, 0.047, 0.025), hand="left", rot=_rand_rot(rng, 1.0))
            fr["hands"]["left"]["pose"] = F.matrix16_from_pose(s.p, s.r)
            fr["body"] = B.encode({})                                     # pivot: the body is ignored
            f.write(pack_record({"type": "headset", "t_rx": 1000.0 + i * 0.02, "frame": fr}))
    assert WC.main([str(sess), "--method", "pivot", "--hand", "left", "--t0", "1", "--save", "erin"]) == 0
    out = capsys.readouterr().out
    assert "left: r" in out and "saved 'erin'" in out
    assert OP.get("erin")["left"] == pytest.approx(list(r), abs=0.002) and "offline 20261128-000000" in \
        OP.get("erin")["source"]
    assert WC.main([str(sess), "--method", "body", "--hand", "left"]) == 1        # no tracked wrist: refused
    assert "refused" in capsys.readouterr().out
    assert WC.main([str(tmp_path)]) == 2                                          # not a recording


# -- the node ------------------------------------------------------------------------------------------------


def test_node_api_profiles_selection_and_calibration(tmp_path, monkeypatch):
    OP = _ops(tmp_path, monkeypatch)
    from fastapi.testclient import TestClient

    from robot_utils.nodes.quest_teleop.node import QuestTeleopNode
    from robot_utils.nodes.quest_teleop.server import create_app
    OP.save("alice", [-0.04, 0.05, 0.02], [0.04, 0.05, 0.02], "test")
    node = QuestTeleopNode("http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9)
    c = TestClient(create_app(node, start=False))
    g = c.get("/operators").json()
    assert g["selected"] == "default" and g["active"] is None and set(g["profiles"]) == {"default", "none", "alice"}
    assert g["profiles"]["default"]["right"] == list(WR.DEFAULT["right"])
    assert c.post("/operator/bob").status_code == 404
    assert c.post("/operator/alice").json()["selected"] == "alice"
    st = c.get("/state").json()
    assert st["config"]["operator"] == "alice" and st["teleop"]["operator"] is None
    assert node.cfg.wrist is None                                      # applied at Start only
    assert "calibration" in st and st["calibration"]["state"] == "idle"
    # live calibration through the API, frames as the headset monitor hands them over
    assert c.post("/calibrate", json={"method": "magic"}).status_code == 422
    assert c.post("/calibrate/save", json={"name": "x"}).status_code == 400
    now = [100.0]
    node.calib.clock = lambda: now[0]
    assert c.post("/calibrate", json={"method": "pivot", "hand": "right", "seconds": 3}).json()["state"] == "collecting"
    for i, s in enumerate(_pivot_samples(np.array([0.03, 0.05, 0.02]), n=250)):
        now[0] = 100.0 + i * 0.01
        node._on_headset_frame(now[0], {"hands": {"right": {"active": True, "pose": F.matrix16_from_pose(s.p, s.r)}}})
    now[0] = 104.0
    k = c.get("/calibrate").json()
    assert k["state"] == "done" and k["saveable"] and k["lines"][0].startswith("right: r")
    assert c.post("/calibrate/save", json={"name": "none"}).status_code == 400
    out = c.post("/calibrate/save", json={"name": "frank"}).json()
    assert out["saved"]["name"] == "frank" and "frank" in out["operators"]["profiles"]
    assert c.post("/calibrate/cancel").status_code == 200
    page = c.get("/").text
    for needle in ('id="op"', 'id="cstart"', '"operators"', '"calibrate"', 'calibrate/save', 'id="csaverow"'):
        assert needle in page


def test_node_applies_the_selection_at_start_only(tmp_path, monkeypatch, tmp_sock_dir):
    """Over the fake WBC: Start applies the selected profile (cfg.wrist, /state, the teleop_start event: so the
    recording says which offsets were active); a selection while running waits for the next Start; an invalid
    profile refuses the Start."""
    OP = _ops(tmp_path, monkeypatch)
    import httpx
    from helpers import serve, stop, wait_for
    from quest_teleop_fakes import FakeWbc
    from robot_utils.nodes.quest_teleop.node import QuestTeleopNode
    from robot_utils.nodes.quest_teleop.server import create_app
    from quest_teleop.fake_headset import FakeHeadsetServer
    OP.save("alice", [-0.04, 0.05, 0.02], [0.04, 0.05, 0.02], "test")
    fake = FakeWbc(unix_path=os.path.join(tmp_sock_dir, "wbc.w.sock"))
    wurl, wsrv, wth = serve(fake.app)
    headset = FakeHeadsetServer()
    node = QuestTeleopNode(wurl, quest_host="127.0.0.1", quest_port=headset.port, operator="alice")
    url, srv, th = serve(create_app(node))
    http = httpx.Client(base_url=url, timeout=10)
    try:
        wait_for(lambda: node.stream.latest()[0] is not None)
        assert http.post("/start").status_code == 200
        assert node.cfg.wrist == {"left": (-0.04, 0.05, 0.02), "right": (0.04, 0.05, 0.02)}
        st = http.get("/state").json()
        assert st["teleop"]["operator"]["name"] == "alice" and st["teleop"]["operator"]["right"] == [0.04, 0.05, 0.02]
        ev = [e for e in node.eventlog.since(0, 1000)]
        start = [json.loads(e) for e in ev if json.loads(e)["kind"] == "teleop_start"][-1]
        assert start["detail"]["operator"]["name"] == "alice" and start["detail"]["operator"]["left"][0] == -0.04
        assert http.post("/operator/none").json()["pending"] is True     # waits for the next Start
        assert node.cfg.wrist["right"] == (0.04, 0.05, 0.02)
        assert http.post("/stop").status_code == 200
        assert http.post("/start").status_code == 200
        assert node.cfg.wrist == WR.NONE and http.get("/operators").json()["active"]["name"] == "none"
        assert http.post("/stop").status_code == 200
        # a profile made invalid in the file: the Start is refused with the reason
        http.post("/operator/alice")
        OP.path().write_text("operators:\n  alice: {left: [0.5, 0, 0], right: [0, 0, 0]}\n")
        r = http.post("/start")
        assert r.status_code == 409 and "alice" in r.json()["detail"] and "0.15" in r.json()["detail"]
        assert http.get("/state").json()["state"] == "stopped"
    finally:
        http.close()
        stop((srv, th), (wsrv, wth))
        headset.close()
        fake.close()


def test_cli_operator_offsets(tmp_path, monkeypatch):
    _ops(tmp_path, monkeypatch)
    from quest_teleop.teleop import operator_offsets
    assert operator_offsets("default") == WR.DEFAULT and operator_offsets("none") == WR.NONE
    with pytest.raises(KeyError):
        operator_offsets("nobody")
