#!/usr/bin/env python3
"""A still operator for load tests (fake_headset's server and frames): armed, both grips engaged, head and hands
never move. It watches the teleop node's /state and, whenever the teleop is not armed-and-engaged for 0.3 s (a hold
after a stream gap, a disarm), does what an operator would: release both grips, tap Y, wait 0.8 s, grip again
(re-gripping re-anchors at the current pose: nothing moves).

    python tools/profiling/still_operator.py http://ROBOT/nodes/quest_teleop/state [--host 0.0.0.0] [--port 9396]

On the robot, a quest_teleop pointed at this machine (``--quest <address> --quest-port 9396``). Checked in the sim
(the OpenArm stack, 2026-12-10): armed, both hands engaged, 0 rad joint change, the base still. Over Wi-Fi a stream
gap holds the teleop; this recovers in about a second (88 % armed on the robot LAN, the Mac on Wi-Fi).
"""
import argparse, json, sys, threading, time, urllib.request
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # tools/
from quest_teleop import fake_headset as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("--host", default="0.0.0.0"); ap.add_argument("--port", type=int, default=9396)
ap.add_argument("--seconds", type=float, default=1800); ap.add_argument("--rate", type=float, default=72.0)
a = ap.parse_args()

idle = F.HeadsetState()
Y = replace(idle, left=replace(idle.left, secondary=True))
BOTH = replace(idle, left=replace(idle.left, grip=1.0), right=replace(idle.right, grip=1.0))
SEQ = [(0.3, idle), (0.2, Y), (0.8, idle)]          # (duration, state): release, Y, wait; then BOTH

status = {"ok": False, "t_bad": None, "err": None}


def watch():
    while True:
        try:
            with urllib.request.urlopen(a.url, timeout=1.0) as r:
                t = json.loads(r.read())["teleop"]
            ok = bool(t.get("armed")) and t.get("state") == "engaged"
            status["err"] = None
        except Exception as e:  # noqa: BLE001
            ok, status["err"] = status["ok"], str(e)[:80]   # unknown: keep the last verdict
        now = time.monotonic()
        if ok:
            status["t_bad"] = None
        elif status["t_bad"] is None:
            status["t_bad"] = now
        status["ok"] = ok
        time.sleep(0.2)


threading.Thread(target=watch, daemon=True).start()
server = F.FakeHeadsetServer(a.host, a.port)
hs = F.Headset(True, body="core")
print(f"still operator on {a.host}:{server.port}, watching {a.url}", flush=True)
t0 = time.monotonic(); k = 0; plan = list(SEQ); plan_t = t0; cycles = 0; last_cycle = -1e9
try:
    while time.monotonic() - t0 < a.seconds:
        now = time.monotonic()
        if plan:                                      # in a release / Y / wait sequence
            dur, st = plan[0]
            if now - plan_t >= dur:
                plan.pop(0); plan_t = now
                st = plan[0][1] if plan else BOTH
        else:
            st = BOTH
            tb = status["t_bad"]
            if tb is not None and now - tb > 0.3 and now - last_cycle > 2.5:   # not engaged: recover
                plan, plan_t, last_cycle = list(SEQ), now, now
                cycles += 1
                print(f"{time.strftime('%T')} recover #{cycles}", flush=True)
                st = idle
        server.send(hs.frame(st, now, {"left": ([0.0] * 3, [0.0] * 3), "right": ([0.0] * 3, [0.0] * 3)}))
        k += 1
        d = t0 + k / a.rate - time.monotonic()
        if d > 0:
            time.sleep(d)
except KeyboardInterrupt:
    pass
finally:
    server.close()
