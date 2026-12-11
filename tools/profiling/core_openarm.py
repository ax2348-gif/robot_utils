#!/usr/bin/env python3
"""The core test on the OpenArm stack (run on the Mac): run_core.sh's method for arm_left / arm_right / ik_teleop, with
the operator's live teleop as the load (no pi_arm_factor.py: this sends no command). Nothing is recorded or written
on the Pi:

  python3 tools/profiling/core_openarm.py OUT [LABEL] [SECONDS]

1. Every node's state from the Mac (over the robot LAN): health, the teleop's armed state, and the loops' own tick
   counters (arm_left, arm_right, swerve: latest.tick / latest.t_tick; ik_teleop: its tick period and compute
   time; overruns).
2. full_rate_consumer.py here: one full-rate consumer of every stream (the head camera's colour + depth + IMU, the
   wrist camera if it runs, arm_left, arm_right, swerve, estimator) for SECONDS + 15 s: rates, MB/s, frames and rows
   the servers dropped for this client, camera delivery latency.
3. Meanwhile on the Pi, over ssh, tools/profiling/pi_proc_snapshot.py fed on stdin (never stored there): /proc only,
   SECONDS long: per core busy, per node CPU, PSI, temperature; its JSON comes back on stdout.
4. The tick counters again: each loop's real rate over the window (ticks / its own clock), new overruns.

Everything lands in OUT/LABEL.json (and the consumer's log). ROBOT (default http://192.168.8.209, the robot LAN)
picks the address; DEPTH (zlib, rvl or raw; default zlib) how the consumer takes raw depth. Read-only.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT = os.environ.get("ROBOT", "http://192.168.8.209")
LOOPS = ("arm_left", "arm_right", "swerve", "ik_teleop")
ROWS = ("arm_left", "arm_right", "swerve", "estimator")
NODES = ("camera", "wrist_camera", "arm_left", "arm_right", "swerve", "estimator", "description", "ik_teleop",
         "quest_teleop", "power")


def get(path, timeout=5.0):
    try:
        with urllib.request.urlopen(f"{ROBOT}/{path}", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"_error": f"{type(e).__name__}: {e}"[:160]}


def ticks():
    out = {}
    for n in LOOPS:
        s = get(f"nodes/{n}/state")
        lat = s.get("latest") or {}
        ov = (s.get("tick") or {}).get("overruns", s.get("overruns", lat.get("overruns")))
        tk = s.get("tick") or {}
        out[n] = {"tick": lat.get("tick"), "t_tick": lat.get("t_tick"), "overruns": ov, "loop_hz": s.get("loop_hz"),
                  "period_ms": tk.get("period_ms"), "compute_ms": tk.get("compute_ms")}   # ik_teleop: no tick counter
    return out


def teleop():
    s = get("nodes/ik_teleop/state")
    return {"state": s.get("state"), "armed": s.get("armed")}


def main():
    out_dir = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else "core"
    sec = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    os.makedirs(out_dir, exist_ok=True)
    health = {n: ("ok" if get(f"nodes/{n}/health", 3).get("ok") else "down") for n in NODES}
    cams = [c for c in ("camera", "wrist_camera") if health.get(c) == "ok"]
    print(f"{time.strftime('%T')} nodes: {health}; teleop {teleop()}", flush=True)
    env = dict(os.environ, ROBOT_NODES=f"{ROBOT}/nodes", CAMERAS=",".join(cams), ROW_STREAMS=",".join(ROWS))
    cons_json = os.path.join(out_dir, f"{label}_consumer.json")
    log = open(os.path.join(out_dir, f"{label}_consumer.log"), "w")
    cons = subprocess.Popen([sys.executable, os.path.join(HERE, "full_rate_consumer.py"), str(sec + 15), os.environ.get("DEPTH", "zlib"),
                             cons_json], env=env, stdout=log, stderr=subprocess.STDOUT)
    time.sleep(8)
    t0, tel0 = ticks(), teleop()
    with open(os.path.join(HERE, "pi_proc_snapshot.py"), "rb") as f:
        pi = subprocess.run(["ssh", "botcore", f"python3 - {sec:g} {label}"], stdin=f, capture_output=True,
                            timeout=sec + 60)
    t1, tel1 = ticks(), teleop()
    cons.wait(timeout=sec + 90)
    log.close()
    try:
        pi_json = json.loads(pi.stdout.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        pi_json = {"_error": (pi.stderr or pi.stdout).decode()[-400:]}
    loops = {}
    for n in LOOPS:
        a, b = t0[n], t1[n]
        try:
            hz = (b["tick"] - a["tick"]) / (b["t_tick"] - a["t_tick"])
        except (TypeError, ZeroDivisionError):
            hz = None
        new_ov = None if a["overruns"] is None or b["overruns"] is None else b["overruns"] - a["overruns"]
        loops[n] = {"rate_hz": None if hz is None else round(hz, 2), "new_overruns": new_ov}
        if b.get("period_ms"):                       # the node's own recent tick period / compute (ik_teleop)
            loops[n].update(period_ms=b["period_ms"], compute_ms=b["compute_ms"])
    try:
        consumer = json.load(open(cons_json))
    except (OSError, ValueError):
        consumer = {"_error": "no consumer report (see the log)"}
    rep = {"label": label, "seconds": sec, "wall": time.strftime("%F %T"), "robot": ROBOT, "nodes": health,
           "teleop": {"start": tel0, "end": tel1}, "loops": loops, "pi": pi_json, "consumer": consumer}
    json.dump(rep, open(os.path.join(out_dir, f"{label}.json"), "w"), indent=1)
    print(json.dumps({"loops": loops, "teleop": rep["teleop"], "pi_core_busy": pi_json.get("core_busy_pct"),
                      "pi_psi": pi_json.get("psi_cpu_some_pct"), "pi_nodes": pi_json.get("node_cpu_pct")}, indent=1))
    for n, s in (consumer.get("streams") or {}).items():
        print(f"  {n}: {json.dumps(s)[:260]}")


if __name__ == "__main__":
    main()
