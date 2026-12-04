"""The controllers' native velocity (quest_env README "Controller velocity"; quest_stream.hand_velocity) and the EE
twist taken from it (body_frozen.py "The twist's source"): parsing and its refusals, the fake headset's scripted
velocity, the native twist against the analytic mapping (the wrist offset's ``w x R r`` term, multi-axis), native
and slope twists agreeing on scripted motion (hand, walking, head turn), the per-frame fallback, the setting read at
the engagement, and the node's API, state and page."""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quest_teleop import frames as F  # noqa: E402
from quest_teleop.body_frozen import Config, MultiCore, RobotState, TeleopCore  # noqa: E402
from quest_teleop.fake_headset import (FakeHeadsetServer, Headset, HeadsetState, hand_local, play,  # noqa: E402
                                       sample, scripted_velocity, state_velocity)
from quest_teleop.quest_stream import Frame, QuestGate, QuestReader, has_velocity, hand_velocity  # noqa: E402

R_HAND = (0.03, 0.05, 0.02)          # a wrist offset (grip frame): its w x R r term shows
IDLE = HeadsetState()


def grip(s, g=1.0):
    return replace(s, right=replace(s.right, grip=g))


# -- parsing ----------------------------------------------------------------------------------------------------


def _hand(**kw):
    h = {"active": True, "linear_velocity_valid": True, "angular_velocity_valid": True,
         "linear_velocity": [0.1, -0.2, 0.3], "angular_velocity": [1.0, 0.0, -0.5]}
    h.update(kw)
    return {"hands": {"right": h}}


def test_hand_velocity_parses_and_refuses():
    v, why = hand_velocity(_hand(), "right")
    assert why == ""
    assert np.allclose(v.linear, [0.1, -0.2, 0.3]) and np.allclose(v.angular, [1.0, 0.0, -0.5])
    assert hand_velocity({"hands": {"right": {"active": True, "pose": None}}}, "right") == (None, "absent")
    assert hand_velocity({}, "right") == (None, "absent")
    assert hand_velocity(_hand(active=False), "right")[1] == "inactive"
    assert hand_velocity(_hand(angular_velocity_valid=False), "right")[1] == "invalid"
    assert hand_velocity(_hand(linear_velocity_valid=False, linear_velocity=None), "right")[1] == "invalid"
    assert hand_velocity(_hand(linear_velocity=[0.1, 0.2]), "right")[1] == "malformed"
    assert hand_velocity(_hand(linear_velocity=[0.1, "x", 0.0]), "right")[1] == "malformed"
    assert hand_velocity(_hand(linear_velocity=[float("nan"), 0, 0]), "right")[1] == "malformed"
    assert hand_velocity(_hand(linear_velocity=[30.0, 0, 0]), "right")[1] == "glitch"
    assert hand_velocity(_hand(angular_velocity=[0, 90.0, 0]), "right")[1] == "glitch"
    assert has_velocity(_hand(active=False)) and not has_velocity({"hands": {"right": {"active": True}}})


# -- the fake headset -------------------------------------------------------------------------------------------


def _keys():
    """Engage the right hand; A: it reaches while turning about the vertical (0.6 rad); B: walk 0.4 m with it;
    C: a head turn with the hand still (LOCAL); D: hold."""
    s0 = IDLE
    g = grip(s0)
    a = replace(g, right=replace(g.right, pos=(0.55, -0.10, -0.25), rpy=(0.0, 0.0, 0.6)))
    b = replace(a, head_pos=(0.4, 0.1, 0.0), right=replace(a.right, pos=(0.95, 0.0, -0.25)))
    c = replace(b, head_yaw=0.5)
    return [(0.0, s0), (0.5, s0), (0.51, g), (1.0, g), (2.0, a), (3.0, b), (4.0, c), (5.0, c)]


def test_fake_headset_sends_the_scripted_velocity():
    keys = _keys()
    hs = Headset()
    t = 1.5
    d = hs.frame(sample(keys, t), t, scripted_velocity(keys, t))
    h = d["hands"]["right"]
    assert h["linear_velocity_valid"] and h["angular_velocity_valid"]
    # the derivative of the poses the frames carry (LOCAL), spatial angular
    dt = 1e-3
    (p0, r0), (p1, r1) = hand_local(sample(keys, t - dt).right), hand_local(sample(keys, t + dt).right)
    assert np.allclose(h["linear_velocity"], (p1 - p0) / (2 * dt), atol=1e-5)
    w = np.asarray(h["angular_velocity"])
    assert np.allclose(F.rot_axis(w, np.linalg.norm(w) * 2 * dt) @ r0, r1, atol=1e-6)
    assert np.allclose(w, F.C.T @ [0, 0, 0.6], atol=1e-5)          # 0.6 rad/s about up (LOCAL +Y)
    # untracked: flags false, null; no vel: no fields (an older build)
    lost = replace(IDLE, right=replace(IDLE.right, tracked=False))
    h = hs.frame(lost, 2.0, state_velocity(lost, lost, 0.01))["hands"]["right"]
    assert h["linear_velocity"] is None and h["linear_velocity_valid"] is False
    assert "linear_velocity" not in hs.frame(IDLE, 2.1)["hands"]["right"]


def test_the_reader_counts_frames_with_velocity():
    server = FakeHeadsetServer()
    reader = QuestReader("127.0.0.1", server.port).start()
    try:
        for _ in range(100):
            if server.n_clients:
                break
            time.sleep(0.02)
        play(server, [(0.0, IDLE), (0.1, IDLE)], rate=100)
        play(server, [(0.0, IDLE), (0.1, IDLE)], rate=100, velocity=False)
        time.sleep(0.2)
        frames = reader.drain()
        with_v = [f for f in frames if has_velocity(f.data)]
        assert reader.counts["velocity"] == len(with_v) > 5 and len(frames) > len(with_v)
    finally:
        reader.close()
        server.close()


# -- the twist --------------------------------------------------------------------------------------------------


class Rig:
    """Fake headset frames on the scenario's own clock (sample time = arrival) through the gate into a core; a fake
    WBC row that tracks the targets."""

    def __init__(self, **kw):
        self.hs, self.gate = Headset(), QuestGate(rate_window=0.0, recover_s=0.0)
        kw.setdefault("wrist", {"right": R_HAND})
        self.core = TeleopCore(Config(**kw))
        self.rob = RobotState(0.0, np.array([1.5, 2.1, 0.8]), F.rot_axis((1, 1, 0), 0.4), 1.0, 2.0, 0.3, 0.0)

    def frame(self, s, t, vel=None):
        d = self.hs.frame(s, t, vel)
        self.rob.t_recv = t
        self.core.on_frame(d, self.gate.check(Frame(d, t, 1)), self.rob, t)
        cmd = self.core.command(t, self.gate.fresh(t), self.rob)
        if isinstance(cmd, dict):
            ee = cmd["ees"]["arm"]
            self.rob.ee_p, self.rob.ee_r = np.array(ee["pos"]), F.matrix_from_quat(ee["quat"])
        return cmd

    def twist(self):
        return np.asarray(self.core.feedforward()[0])


def _run(keys, rate=72.0, velocity=True, **kw):
    rig = Rig(**kw)
    out = []
    k = 0
    end = keys[-1][0]
    while k / rate <= end:
        t = k / rate
        rig.frame(sample(keys, t), 100.0 + t, scripted_velocity(keys, t) if velocity else None)
        out.append((t, rig.twist(), rig.core.eng is not None))
        k += 1
    return rig, out


def test_native_twist_is_the_velocity_mapped_like_the_pose():
    """A still hand at a multi-axis orientation reporting (v, w): the twist is (M (v + w x R r), M w), M the
    LOCAL -> world mapping of the engagement (third person, first clutch: the base's yaw; the head faces LOCAL -Z)."""
    s = replace(IDLE, right=replace(IDLE.right, rpy=(0.4, -0.3, 0.7)))
    v, w = np.array([0.12, -0.05, 0.2]), np.array([0.8, -1.1, 0.5])
    rig = Rig(twist_source="native", head_walk=True)
    for k in range(10):
        rig.frame(s, 100.0 + 0.01 * k)
    for k in range(10, 30):
        rig.frame(grip(s), 100.0 + 0.01 * k, {"right": (v, w), "left": (np.zeros(3), np.zeros(3))})
    assert rig.core.eng is not None and rig.core.eng.twist_source == "native"
    _, r_grip = hand_local(s.right)
    m = F.rot_z(0.3) @ F.C
    want = np.concatenate([m @ (v + np.cross(w, r_grip @ np.asarray(R_HAND))), m @ w])
    assert np.allclose(rig.twist(), want, atol=1e-6), (rig.twist(), want)
    st = rig.core.status.twist
    assert st["native"] >= 19 and st["slope"] == 0 and st["fallback"] == {}
    # the slope sees a still hand: zero
    assert np.allclose(Rig(head_walk=True).core.feedforward()[0], 0)


def test_native_and_slope_twists_agree_on_scripted_motion():
    keys = _keys()
    _, slope = _run(keys)
    rig, native = _run(keys, twist_source="native")
    segments = [(1.1, 1.95), (2.1, 2.95), (3.1, 3.95), (4.1, 4.95)]
    n = 0
    for (t, a, ea), (_, b, eb) in zip(slope, native):
        if not any(lo <= t <= hi for lo, hi in segments):
            continue
        assert ea and eb
        assert np.linalg.norm(a[:3] - b[:3]) < 3e-3, (t, a, b)       # m/s (the slope's arc lag: < 1 mm/s)
        assert np.linalg.norm(a[3:] - b[3:]) < 3e-3, (t, a, b)       # rad/s
        n += 1
    assert n > 200
    # every segment really moves (not a trivially zero agreement), and native ramps in at the capture like the fit
    speeds = {lo: max(np.linalg.norm(b[:3]) for t, b, _ in native if lo <= t <= hi) for lo, hi in segments}
    assert speeds[1.1] > 0.15 and speeds[2.1] > 0.3 and speeds[3.1] > 0.05 and speeds[4.1] < 1e-3
    assert rig.core.status.twist["fallback"] == {} and rig.core.status.twist["native"] > 300
    first = next(b for t, b, e in native if e)
    assert np.allclose(first, 0)


@pytest.mark.parametrize("mode", ["third", "first"])
def test_native_and_slope_agree_with_the_sticks(mode):
    """The stick terms (third person: the yaw inside link 2 and the translation; first person: the correction) enter
    ``Q`` and the rest: walking, reaching and turning with the right stick (untethered: the fake base stands still),
    native and the slope agree once the stick's ramp and the window have settled. (In steady motion the rest absorbs
    an error of ``Q``: ``test_hand_map_is_the_chain_s_rotation`` checks ``Q`` itself.)"""
    g = grip(IDLE)
    a = replace(g, head_pos=(0.3, 0.0, 0.0), right=replace(g.right, pos=(0.55, -0.15, -0.2), rpy=(0.3, 0.2, 0.4),
                                                          stick=(0.6, 0.0)))
    b = replace(a, head_pos=(0.6, 0.1, 0.0), right=replace(a.right, pos=(0.45, 0.05, -0.1), rpy=(0.0, 0.4, -0.2)))
    keys = [(0.0, IDLE), (0.5, IDLE), (0.51, g), (1.0, g), (1.01, replace(g, right=replace(g.right, stick=(0.6, 0.0)))),
            (3.0, a), (5.0, b)]
    _, slope = _run(keys, mode=mode, tether=False)
    rig, native = _run(keys, mode=mode, tether=False, twist_source="native")
    n = 0
    for (t, a_, _), (_, b_, _) in zip(slope, native):
        if 1.8 <= t <= 2.9 or 3.2 <= t <= 4.9:
            assert np.linalg.norm(a_[:3] - b_[:3]) < 5e-3, (t, a_, b_)
            assert np.linalg.norm(a_[3:] - b_[3:]) < 5e-3, (t, a_, b_)
            n += 1
    assert n > 100 and abs(b_[5]) > 0.2 and rig.core.status.twist["fallback"] == {}


@pytest.mark.parametrize("mode,head_walk", [("third", True), ("first", True), ("third", False)])
def test_hand_map_is_the_chain_s_rotation(mode, head_walk):
    """``Q`` (``_hand_map``) against the chain itself (``_link2`` + ``_compose``) on an engaged state with every term
    set: a walked and turned head, the stick offset and yaw, the correction, the tethered yaw share."""
    import copy
    rig = Rig(mode=mode, head_walk=head_walk)
    for k in range(6):
        rig.frame(grip(IDLE) if k > 2 else IDLE, 100.0 + 0.01 * k)
    core, eng = rig.core, rig.core.eng
    eng.head_last, eng.head_d, eng.head_dyaw = (np.array([0.2, 1.5, -0.3]), 0.9), np.array([0.3, -0.1, 0.0]), 0.6
    core.offset, eng.correction, eng.arm_yaw = np.array([0.2, -0.4, 0.5]), np.array([0.1, 0.3, -0.7]), 0.25

    def target(p, r):
        c = copy.deepcopy(core)
        c.eng.ee_rel = c._link2(p, r)
        return c._compose()

    p, r = np.array([0.1, 1.2, -0.4]), F.rot_axis((0.3, -1, 0.2), 0.8)
    dp, dr = np.array([0.03, -0.02, 0.05]), F.rot_axis((1, 0.5, -0.2), 0.3)
    q = core._hand_map()
    (p0, r0), (p1, r1) = target(p, r), target(p + dp, dr @ r)
    assert np.allclose(p1 - p0, q @ dp) and np.allclose(r1 @ r0.T, q @ dr @ q.T)


def test_slope_angular_is_the_spatial_rate():
    """The slope's angular part is the spatial w at any orientation: tilted 1.2 rad about one axis, then turning
    2 rad/s about another, through more than a half turn (the rate of ``rotvec(R R0^T)``, before, was off by about
    ``|phi| / 2`` and jumped by 2 pi there). Native is the reference: the scripted motion's own velocity."""
    g = grip(IDLE)
    a = replace(g, right=replace(g.right, rpy=(1.2, 0.0, 0.0)))
    b = replace(a, right=replace(a.right, rpy=(1.2, 0.0, 4.0)))
    keys = [(0.0, IDLE), (0.5, IDLE), (0.51, g), (1.0, g), (1.5, a), (2.0, a), (4.0, b), (4.5, b)]
    _, slope = _run(keys)
    _, native = _run(keys, twist_source="native")
    n = 0
    for (t, a_, _), (_, b_, _) in zip(slope, native):
        if 2.1 <= t <= 3.9:
            assert abs(np.linalg.norm(b_[3:]) - 2.0) < 1e-3, (t, b_)
            assert np.linalg.norm(a_[3:] - b_[3:]) < 3e-3, (t, a_, b_)
            n += 1
    assert n > 100


def test_falls_back_to_the_slope_per_frame():
    keys = _keys()
    _, slope = _run(keys)
    rig, old = _run(keys, velocity=False, twist_source="native")          # an older headset build: no fields
    for (t, a, _), (_, b, _) in zip(slope, old):
        assert np.allclose(a, b), t
    st = rig.core.status.twist
    assert st["native"] == 0 and st["slope"] > 300 and st["fallback"] == {"absent": st["slope"]}

    # invalid flags on some frames: those frames take the slope, the others native
    rig = Rig(twist_source="native")
    rate, k = 72.0, 0
    while k / rate <= 1.5:
        t = k / rate
        vel = scripted_velocity(keys, t)
        d = rig.hs.frame(sample(keys, t), 100.0 + t, vel)
        if k % 5 == 0:
            d["hands"]["right"]["angular_velocity_valid"] = False
        rig.rob.t_recv = 100.0 + t
        rig.core.on_frame(d, rig.gate.check(Frame(d, 100.0 + t, 1)), rig.rob, 100.0 + t)
        if rig.core.eng is not None and k % 5 == 0 and not rig.core.eng.captured_now:
            assert rig.core.eng.native_twist is None
            assert np.allclose(rig.twist(), rig.core.eng.hand_fit.velocity(6))
        k += 1
    st = rig.core.status.twist
    assert st["fallback"].get("invalid", 0) > 0 and st["native"] > 3 * st["fallback"]["invalid"]


def test_read_at_the_engagement():
    rig = Rig(twist_source="native")
    t = [100.0]

    def frames(seq):
        for s in seq:
            t[0] += 0.01
            rig.frame(s, t[0])
    frames([IDLE] * 3 + [grip(IDLE)] * 3)
    assert rig.core.eng.twist_source == "native"
    rig.core.cfg.twist_source = "slope"
    frames([grip(IDLE)])
    assert rig.core.eng.twist_source == "native"             # until the next grip
    frames([IDLE] * 2 + [grip(IDLE)] * 2)
    assert rig.core.eng.twist_source == "slope"
    assert Config().twist_source == "slope"                  # the default
    two = MultiCore(Config(hands={"left": "arm_left", "right": "arm_right"}))
    assert two.status.twist == {"native": 0, "slope": 0, "fallback": {}}


def test_node_api_state_and_page():
    from fastapi.testclient import TestClient

    from robot_utils.nodes.quest_teleop.node import QuestTeleopNode
    from robot_utils.nodes.quest_teleop.server import create_app
    node = QuestTeleopNode("http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9)
    st = node.state()
    assert st["config"]["twist_source"] == "slope"
    assert st["headset"]["velocity"] == {"sent": False, "frames": 0}
    assert st["teleop"]["twist"]["selected"] == "slope"
    c = TestClient(create_app(node, start=False))
    assert c.post("/twist_source/fast").status_code == 400
    assert c.post("/twist_source/native").json() == {"twist_source": "native"}
    assert node.cfg.twist_source == "native" and "EE twist source: native" in str(node.events.list()[-1])
    assert c.get("/state").json()["config"]["twist_source"] == "native"
    assert c.post("/twist_source/slope").json() == {"twist_source": "slope"}
    page = c.get("/").text
    for needle in ('id="tw-slope"', 'id="tw-native"', '"twist_source/"', 'id="twnote"'):
        assert needle in page
