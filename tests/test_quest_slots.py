"""The Quest teleop against a WBC with an empty arm slot (docs/wbc.md "Slots"; tools/quest_teleop/teleop.py
``fit_hands``): the hand mapping fitted to the WBC's active EEs (/state ``ees``), an empty slot's EE never in the hints
or a datagram, the other hand does nothing, a slot change between X and Y refuses the enable; the node restores the
configured mapping at stop. Real sockets, real time (about 2 s)."""
import math
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from helpers import serve, stop, wait_for
from quest_teleop_fakes import FakeWbc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quest_teleop.body_frozen import Config, TeleopCore  # noqa: E402
from quest_teleop.fake_headset import FakeHeadsetServer, HeadsetState, play  # noqa: E402
from quest_teleop.quest_stream import QuestReader  # noqa: E402
from quest_teleop.teleop import TeleopClient, close_wbc, default_hints, fit_hands, open_wbc  # noqa: E402
from quest_teleop.wbc_client import WbcClient, WbcStream  # noqa: E402

HANDS = {"left": "arm_left", "right": "arm_right"}
EE0 = np.array([1.52, 2.1, 0.8])

IDLE = HeadsetState()
Y = replace(IDLE, left=replace(IDLE.left, secondary=True))
L = replace(IDLE, left=replace(IDLE.left, grip=1.0))
L_MOVE = replace(L, left=replace(L.left, pos=(0.35, 0.2, -0.25)))                      # the left hand lifts 10 cm
LR = replace(L_MOVE, right=replace(L_MOVE.right, grip=1.0))                             # the right grips too
LR_MOVE = replace(LR, right=replace(LR.right, pos=(0.45, -0.2, -0.35)))                 # and reaches
LEAD = 0.5
SCENARIO = [(0.0, IDLE), (LEAD + 0.2, IDLE), (LEAD + 0.21, Y), (LEAD + 0.3, Y), (LEAD + 0.31, IDLE),
            (LEAD + 0.6, IDLE), (LEAD + 0.61, L), (LEAD + 1.0, L), (LEAD + 1.4, L_MOVE), (LEAD + 1.5, L_MOVE),
            (LEAD + 1.51, LR), (LEAD + 1.7, LR), (LEAD + 2.0, LR_MOVE), (LEAD + 2.2, LR_MOVE)]


def test_fit_hands():
    c = Config(hand="right", ee="arm_right", hands=dict(HANDS), mirror="auto", active=("arm_left", "arm_right"))
    assert fit_hands(c) is None and c.hands == HANDS and c.mirror == "auto"
    c = Config(hand="right", ee="arm_right", hands=dict(HANDS), mirror="auto", active=("arm_left",))
    note = fit_hands(c)
    assert (c.hand, c.ee, c.hands, c.mirror) == ("left", "arm_left", None, "off") and "arm_right" in note
    assert set(default_hints(c)["ees"]) == {"arm_left"}
    c = Config(hand="right", ee="arm_right", active=("arm_left",))                    # one hand on an empty slot
    assert "does nothing" in fit_hands(c) and c.ee == "arm_right" and default_hints(c)["ees"] == {}
    c = Config(hand="right", ee="arm_right", hands=dict(HANDS), active=None)            # an older WBC: unchanged
    assert fit_hands(c) is None and c.hands == HANDS


@pytest.fixture
def wbc_peer():
    fake = FakeWbc(ees=("arm_left", "arm_right"))
    fake.active = ["arm_left"]                           # the right arm's slot is empty: its columns NaN
    for k in list(fake.row):
        if k.startswith("arm_right_"):
            fake.row[k] = math.nan
    url, srv, th = serve(fake.app)
    yield fake, url
    stop((srv, th))
    fake.close()


def test_one_active_arm_two_hand_config(wbc_peer):
    fake, url = wbc_peer
    fake.row["state"] = 2.0
    headset = FakeHeadsetServer()
    reader = QuestReader("127.0.0.1", headset.port, reconnect_s=0.05).start()
    stream = WbcStream(url).start()
    wbc = WbcClient(url, udp_host="127.0.0.1")
    cfg = Config(hand="right", ee="arm_right", hands=dict(HANDS), mirror="auto")
    halt = threading.Event()
    try:
        info = open_wbc(wbc, cfg)
        assert cfg.active == ("arm_left",) and cfg.hands is None and (cfg.hand, cfg.ee) == ("left", "arm_left")
        assert "one-hand" in info["hands_note"]
        hints = [b for n, b in fake.calls if n == "hints"][-1]
        assert set(hints["ees"]) == {"arm_left"}                     # never the empty slot's EE
        client = TeleopClient(cfg, reader, stream, wbc, sync_http=True)
        assert isinstance(client.core, TeleopCore)
        client.session_opened(info)
        wait_for(lambda: stream.latest()[0] is not None and headset.n_clients == 1)
        loop = threading.Thread(target=client.run, args=(halt,), daemon=True)
        loop.start()
        play(headset, SCENARIO, rate=100)
        wait_for(lambda: len(fake.datagrams) > 0)
        halt.set()
        loop.join(2)
        msgs = [m for _, m in fake.datagrams if m["type"] == "target"]
        assert msgs and all(set(m["ees"]) == {"arm_left"} for m in msgs)
        # the left hand drives arm_left 10 cm up; the right hand's grip and reach change nothing
        last = np.array(msgs[-1]["ees"]["arm_left"]["pos"])
        np.testing.assert_allclose(last, EE0 + [0, 0, 0.10], atol=0.01)
        # the slots changed while disabled (between X and Y): the enable is refused with the reason
        fake.active = ["arm_left", "arm_right"]
        with pytest.raises(RuntimeError, match="slots changed"):
            client._check_slots()
        client.actions.request("enable")
        (what, ok, detail), = client.actions.drain()
        assert what == "enable" and not ok and "stop and start teleop" in detail
    finally:
        halt.set()
        close_wbc(wbc, log=lambda s: None)
        reader.close()
        stream.close()
        wbc.close()
        headset.close()


def test_node_fits_and_restores_the_hand_mapping(wbc_peer, tmp_path, monkeypatch):
    """The teleop node: Start fits its two-hand mapping to the WBC's one active arm (an event says so; haptics and
    the ghost see only that arm), Stop restores the configured mapping for the next Start."""
    import httpx
    from robot_utils.nodes.quest_teleop.haptics import NodeSources
    from robot_utils.nodes.quest_teleop.node import QuestTeleopNode
    from robot_utils.nodes.quest_teleop.server import create_app
    fake, url = wbc_peer
    fake.row["state"] = 2.0
    monkeypatch.setenv("HOME", str(tmp_path))
    headset = FakeHeadsetServer()
    node = QuestTeleopNode(url, quest_host="127.0.0.1", quest_port=headset.port, ssh_host="quest", ar=":8080",
                           cfg=Config(hand="right", ee="arm_right", hands=dict(HANDS), mirror="auto"),
                           arm="arm_left,arm_right", wait=3.0)
    nurl, srv, th = serve(create_app(node))
    http = httpx.Client(base_url=nurl, timeout=10)
    try:
        wait_for(lambda: headset.n_clients == 1 and node.stream.latest()[0] is not None)
        r = http.post("/start")
        assert r.status_code == 200, r.text
        s = http.get("/state").json()
        assert s["config"]["active_ees"] == ["arm_left"] and s["config"]["hands"] is None
        assert (s["config"]["hand"], s["config"]["ee"]) == ("left", "arm_left")
        assert any("one-hand teleop" in e["msg"] for e in s["events"])
        assert NodeSources(node).pairing() == {"left": "arm_left"}
        assert http.post("/stop").status_code == 200
        s = http.get("/state").json()
        assert s["config"]["hands"] == HANDS and s["config"]["mirror"] == "auto"
    finally:
        http.close()
        stop((srv, th))
        headset.close()
