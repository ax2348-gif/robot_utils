"""The quest_teleop node with its teleop in its own process (``--control process``; proc_node.py, control_proc.py):
the same fakes as test_quest_teleop_node.py (the fake WBC with its unix datagram socket, the fake headset), the
control process spawned for real. Its contract: the HTTP API and /state as in-process, the events and the operator
stream in order, the e-stop with the control process gone, a lost control process stopping teleop (the WBC let go)
and restarted. Real sockets, real time (seconds)."""
import json
import os
import threading
import time
from dataclasses import replace

import httpx
import pytest

from helpers import serve, stop, wait_for
from quest_teleop_fakes import FakeWbc
from robot_utils.nodes.common.client import NodeClient
from robot_utils.nodes.common.protocol import RecordReader
from robot_utils.nodes.quest_teleop.node import CLIENT_NAME, FIELDS, QuestTeleopNode
from robot_utils.nodes.quest_teleop.proc_node import ProcQuestTeleopNode, make_node
from robot_utils.nodes.quest_teleop.server import create_app

from quest_teleop.fake_headset import FakeHeadsetServer, Headset, HeadsetState  # noqa: E402 (tools/, via the adapter)

IDLE = HeadsetState()
Y = replace(IDLE, left=replace(IDLE.left, secondary=True))
GRIP = replace(IDLE, right=replace(IDLE.right, grip=1.0))
REACH = replace(GRIP, right=replace(GRIP.right, pos=(0.45, -0.2, -0.30), trigger=0.8))


@pytest.fixture
def env(tmp_path, tmp_sock_dir):
    fake = FakeWbc(unix_path=os.path.join(tmp_sock_dir, "wbc.p.sock"))
    fake.row["state"] = 2.0                                    # enabled (idle): Y arms
    wurl, wsrv, wth = serve(fake.app)
    headset = FakeHeadsetServer()
    node = ProcQuestTeleopNode(wurl, arm=None, swerve=None, quest_host="127.0.0.1", quest_port=headset.port, ar="off",
                               data_dir=str(tmp_path / "ev"))
    url, srv, th = serve(create_app(node))
    halt = threading.Event()
    state = {"s": IDLE}
    hs = Headset()

    def play():
        while not halt.is_set():
            headset.send(hs.frame(state["s"], time.monotonic()))
            time.sleep(1 / 72)
    pt = threading.Thread(target=play, daemon=True)
    pt.start()
    http = httpx.Client(base_url=url, timeout=10)
    wait_for(lambda: (http.get("/state").json()["headset"] or {}).get("frames", 0) > 5, 10)
    yield {"fake": fake, "node": node, "url": url, "http": http, "state": state}
    halt.set()
    pt.join(1)
    http.close()
    stop((srv, th), (wsrv, wth))
    headset.close()
    fake.close()


def arm(env):
    http, state = env["http"], env["state"]
    time.sleep(0.8)              # past the gate's first full rate window: input fresh, Y can arm
    state["s"] = Y
    wait_for(lambda: http.get("/state").json()["teleop"]["armed"], 5)
    state["s"] = IDLE
    time.sleep(0.2)


def read_records(url, out, halt):
    with httpx.Client(base_url=url, timeout=10) as c:
        with c.stream("GET", "/oplog/stream") as r:
            rd = RecordReader()
            for chunk in r.iter_raw():
                for h, _ in rd.feed(chunk):
                    out.append(h)
                if halt.is_set():
                    return


def test_make_node_picks_the_mode():
    n = make_node("thread", wbc="http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9, log_level=10)
    assert type(n) is QuestTeleopNode
    p = make_node("process", wbc="http://127.0.0.1:9", quest_host="127.0.0.1", quest_port=9)
    assert type(p) is ProcQuestTeleopNode
    with pytest.raises(ValueError):
        make_node("fiber", wbc="x")


def test_state_and_rows_from_the_control_process(env):
    http, node = env["http"], env["node"]
    s = http.get("/state").json()
    assert s["state"] == "stopped" and s["error"] is None
    pr = s["process"]
    assert pr["mode"] == "process" and pr["control"]["alive"] and pr["control"]["pid"] not in (None, os.getpid())
    assert pr["server"]["pid"] == os.getpid() and pr["control"]["heartbeat_age"] < 0.5
    wait_for(lambda: http.get("/state").json()["headset"]["rate_hz"] > 30, 5)
    s = http.get("/state").json()
    assert s["headset"]["connected"]
    assert set(s["config"]) >= {"mode", "mirror", "hint_source", "max_speed", "resume"}
    assert {t["name"] for t in s["diag"]["threads"]} >= {"quest-reader", "wbc-stream", "quest-teleop"}
    assert "quest-reader" not in {t.name for t in threading.enumerate()}       # not in this process
    assert http.get("/fields").json()["fields"] == FIELDS
    rows = []
    with NodeClient(env["url"]) as c:
        for _, r in c.rows("/stream"):
            rows.append(r)
            if len(rows) >= 3:
                break
    assert rows[-1].dtype.names == tuple(FIELDS) and rows[-1]["quest_connected"][-1] == 1.0
    wait_for(lambda: node.latest is not None and node.latest["quest_rate"])


def test_start_arm_engage_stop_with_events_and_timing(env):
    fake, http, node, state = env["fake"], env["http"], env["node"], env["state"]
    r = http.post("/start")
    assert r.status_code == 200, r.text
    assert r.json()["phase"] == "running" and fake.lease_client == CLIENT_NAME
    arm(env)
    state["s"] = GRIP
    wait_for(lambda: http.get("/state").json()["teleop"]["engagements"] >= 1, 5)
    state["s"] = REACH
    time.sleep(0.4)
    state["s"] = IDLE
    time.sleep(0.2)
    s = http.get("/state").json()
    assert s["lease"]["ours"] and s["teleop"]["transport"].startswith("unix ")
    tm = s["timing"]
    assert tm["steps"] > 50 and tm["recent"]["frames"] > 50 and tm["recent"]["age_max_ms"] < 1000
    assert s["process"]["control"]["ipc"]["iterations"] > 50
    r = http.post("/stop")
    assert r.status_code == 200 and r.json()["stopped"] and r.json()["engagements"] >= 1
    s = http.get("/state").json()
    assert s["state"] == "stopped" and s["teleop"]["stop_reason"] == "requested"
    assert fake.names() == ["lease", "config", "hints", "enable", "session", "disable", "config", "release"]
    targets = [m for _, m in fake.datagrams if m["type"] == "target"]
    assert targets and all(m["armed"] for m in targets) and fake.via["udp"] == 0
    kinds = [json.loads(ln)["kind"] for ln in node.eventlog.since(0)]
    for k in ("teleop_start", "enabled", "button", "armed", "teleop_stop", "disabled"):
        assert k in kinds, kinds
    assert kinds.index("teleop_start") < kinds.index("armed") < kinds.index("teleop_stop")
    lines = [json.loads(ln) for ln in node.eventlog.since(0)]
    t = [ln["t"] for ln in lines if ln["kind"] == "button"]
    assert t == sorted(t)                                   # the control process's own times


def test_settings_are_commands(env):
    http = env["http"]
    assert http.post("/mode/first").json() == {"mode": "first"}
    assert http.post("/mode/sideways").status_code == 400
    assert http.post("/hint_source/chest").json() == {"hint_source": "chest"}
    assert http.post("/elbow_hint/off").json()["elbow_hint"] is False
    assert http.post("/tether/on").json() == {"tether": True}
    assert http.post("/twist_source/native").json() == {"twist_source": "native"}
    assert http.post("/twist_source/fast").status_code == 400
    assert http.post("/headless/off").json() == {"headless": False}
    assert http.post("/mirror/straight").json()["configured"] == "straight"
    assert http.post("/mirror/sideways").status_code == 400
    assert http.post("/resume", json={"grace_s": 1.5}).json()["grace_s"] == 1.5
    assert http.post("/resume", json={"grace_s": 99}).status_code == 400
    assert http.post("/top_speed", json={"max_speed": 0.5}).json()["max_speed"] == 0.5
    assert http.post("/top_speed", json={"max_speed": 99}).status_code == 400
    c = http.get("/state").json()["config"]
    assert (c["mode"], c["hint_source"], c["elbow_hint"], c["tether"], c["headless"], c["max_speed"]) == \
        ("first", "chest", False, True, False, 0.5)
    assert c["resume"]["grace_s"] == 1.5 and c["mapping"]["mirror_configured"] == "straight"


def test_operator_stream_in_order_from_the_control_process(env):
    fake, http, node, url = env["fake"], env["http"], env["node"], env["url"]
    got, halt = [], threading.Event()
    th = threading.Thread(target=read_records, args=(url, got, halt), daemon=True)
    th.start()
    wait_for(lambda: node.oplog.subscribers == 1)
    wait_for(lambda: node._want_frames)
    assert http.post("/start").status_code == 200
    arm(env)
    time.sleep(0.3)
    assert http.post("/stop").status_code == 200
    time.sleep(0.3)
    halt.set()
    node.oplog.headset(0.0, {})
    th.join(5)
    recs = [h for h in got if h["type"] != "ping"]
    assert not any("dropped" in h for h in recs)
    kinds = [h["kind"] for h in recs if h["type"] == "event"]
    assert kinds.index("teleop_start") < kinds.index("armed") < kinds.index("teleop_stop")
    sent = [h["datagram"] for h in recs if h["type"] == "sent"]
    assert sent == [d for _, d in fake.datagrams] and sent                  # exactly what the WBC got
    fs = [h["frame"]["frame_seq"] for h in recs if h["type"] == "headset" and h["frame"]]
    assert len(fs) > 50 and fs == list(range(fs[0], fs[0] + len(fs)))        # every frame, in order
    i_armed = next(i for i, h in enumerate(recs) if h["type"] == "event" and h["kind"] == "armed")
    i_first_armed = next(i for i, h in enumerate(recs) if h["type"] == "sent" and h["datagram"]["armed"])
    assert i_armed < i_first_armed and any(h["type"] == "headset" for h in recs[:i_armed])
    wait_for(lambda: not node._want_frames)                 # nobody listens: nothing forwarded


def test_estop_and_a_lost_control_process(env):
    fake, http, node = env["fake"], env["http"], env["node"]
    assert http.post("/start").status_code == 200
    arm(env)
    pid = node.ready["pid"]
    os.kill(pid, 9)                                         # the control process dies while teleop runs
    wait_for(lambda: http.get("/state").json()["state"] == "stopped", 5)
    s = http.get("/state").json()
    assert "control process lost" in s["teleop"]["stop_reason"]
    wait_for(lambda: fake.names()[-2:] == ["disable", "release"], 5)    # the failsafe: its lease let go
    # the e-stop needs no control process
    r = http.post("/estop", json={"reason": "t", "source": "pytest"})
    assert r.status_code == 200 and r.json()["latched"] and fake.estops
    fake.estops.clear()
    s = http.get("/state").json()                           # restarting or not: /state keeps its shape
    assert {"phase", "state", "armed", "tier", "input"} <= set(s["teleop"]) and "connected" in s["headset"]
    wait_for(lambda: node.ready.get("pid") not in (None, pid), 15)       # restarted
    s = http.get("/state").json()
    assert s["process"]["control"]["restarts"] == 1 and s["process"]["control"]["alive"]
    kinds = [json.loads(ln)["kind"] for ln in node.eventlog.since(0)]
    assert "teleop_stop" in kinds
    wait_for(lambda: (http.get("/state").json()["headset"] or {}).get("connected"), 10)
    assert http.post("/start").status_code == 200, "Start works again"
    assert http.post("/stop").status_code == 200


def test_haptics_and_calibration_from_the_control_process(env):
    http, node = env["http"], env["node"]
    assert http.post("/start").status_code == 200
    arm(env)
    wait_for(lambda: (node.haptics.info()["last_cue"] or {}).get("cue") == "armed", 3)   # the armed event's pulse
    assert node.teleop_armed() and node.teleop_running()
    assert not node._want_frames                           # nobody listens: no frames forwarded
    r = http.post("/calibrate", json={"method": "pivot", "hand": "right", "seconds": 2})
    assert r.status_code == 200
    wait_for(lambda: node._want_frames, 2)                 # forwarded while it collects
    wait_for(lambda: (http.get("/calibrate").json().get("samples") or {}).get("right", 0) > 20, 3)
    http.post("/calibrate/cancel")
    wait_for(lambda: not node._want_frames, 2)
    assert http.post("/stop").status_code == 200


# -- a sim reset (A in a sim stack): the server's episodes drive the control process's latch and WBC client ------

def test_sim_reset_through_the_control_process(tmp_path, tmp_sock_dir):
    from fastapi import FastAPI
    fake = FakeWbc(unix_path=os.path.join(tmp_sock_dir, "wbc.s.sock"))
    fake.row["state"] = 2.0
    app = FastAPI()
    resets = []

    @app.get("/state")
    def sim_state():
        return {"state": "running", "reset_seq": len(resets)}

    @app.post("/scene/reset")
    def sim_reset(body: dict | None = None):
        resets.append(fake.row["state"])

        def later():
            time.sleep(0.1)
            fake.row["est_reset"] += 1.0             # the estimator's reset shows in the WBC stream
        threading.Thread(target=later, daemon=True).start()
        return {"reset_seq": len(resets)}

    @app.post("/ghosts")
    def ghosts(body: dict):
        return {}

    (wurl, wsrv, wth), (surl, ssrv, sth) = serve(fake.app), serve(app)
    headset = FakeHeadsetServer()
    node = ProcQuestTeleopNode(wurl, arm=None, swerve=None, quest_host="127.0.0.1", quest_port=headset.port, ar="off",
                               data_dir=str(tmp_path / "ev"), sim=surl, estimator=None, reset_timeout=3.0)
    url, srv, th = serve(create_app(node))
    halt, state, hs = threading.Event(), {"s": IDLE}, Headset()

    def play():
        while not halt.is_set():
            headset.send(hs.frame(state["s"], time.monotonic()))
            time.sleep(1 / 72)
    pt = threading.Thread(target=play, daemon=True)
    pt.start()
    http = httpx.Client(base_url=url, timeout=10)
    try:
        wait_for(lambda: (http.get("/state").json()["headset"] or {}).get("frames", 0) > 5, 10)
        assert http.post("/start").status_code == 200 and resets == [2.0]          # the start's own reset
        arm({"http": http, "state": state})
        state["s"] = replace(IDLE, right=replace(IDLE.right, primary=True))         # A
        time.sleep(0.15)
        state["s"] = IDLE
        wait_for(lambda: http.get("/state").json()["episodes"]["state"] == "recording", 6)
        assert resets == [2.0, 0.0]                         # the WBC disabled across the jump
        # enabled, disarmed: Y arms (the latch's flag is a command sent without waiting: within a snapshot)
        wait_for(lambda: http.get("/state").json()["teleop"]["disabled_by_x"] is False, 1)
        assert not http.get("/state").json()["teleop"]["armed"]
        kinds = [json.loads(ln)["kind"] for ln in node.eventlog.since(0)]
        k = kinds[kinds.index("button"):]
        seq = [k.index(x) for x in ("disarmed", "sim_reset", "episode_start")]
        assert seq == sorted(seq), k
        calls = fake.names()
        assert calls[calls.index("session"):].count("disable") == 1 and calls[-1] == "enable"
        assert http.post("/stop").status_code == 200
    finally:
        halt.set()
        pt.join(1)
        http.close()
        stop((srv, th), (wsrv, wth), (ssrv, sth))
        headset.close()
        fake.close()


def test_ipc_round_trip_and_event_lag(env):
    """The IPC's cost on this machine (printed; loose bounds): a command's round trip, an event's delay."""
    http, node = env["http"], env["node"]
    n, t0 = 200, time.perf_counter()
    for _ in range(n):
        node._call("snapshot")
    rt = (time.perf_counter() - t0) / n
    assert http.post("/start").status_code == 200
    arm(env)
    lag = http.get("/state").json()["process"]["server"]["event_lag_ms"]
    print(f"\ncommand round trip {rt * 1e3:.3f} ms (snapshot included); event lag last {lag['last']} ms, "
          f"max {lag['max']} ms")
    assert rt < 0.05 and lag["max"] < 200
    assert http.post("/stop").status_code == 200


def test_another_headset_path_reaches_the_control_process(env):
    """The server's path selection (quest up, the stream watch) moves the control process's reader; a restart keeps
    the new address."""
    http, node = env["http"], env["node"]
    before = http.get("/state").json()["headset"]["connects"]
    node.set_stream_host("localhost")
    assert wait_for(lambda: (lambda h: h["connected"] and h["connects"] > before)(http.get("/state").json()["headset"]), 10)
    s = http.get("/state").json()
    assert s["config"]["quest_host"] == "localhost" and node._ctl_kw["quest_host"] == "localhost"
    f0 = s["headset"]["frames"]
    assert wait_for(lambda: http.get("/state").json()["headset"]["frames"] > f0 + 5, 5)
