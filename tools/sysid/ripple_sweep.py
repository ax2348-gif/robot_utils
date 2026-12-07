#!/usr/bin/env python3
"""Slow constant-speed sweeps of single arm joints, through the arm node (its joint channel, as the WBC and ik_teleop
command it), to measure the angle-locked torque ripple (nodes/arm/ripple.py) and calibrate its compensation.

RUN ON THE PI (the joint channel is the arm node's local unix socket), one arm per run, the arm floating (enabled, no
lease holder: teleop stopped). Per joint in ``--joints`` (the others held where they are): start -> +amp -> -amp ->
start at ``--vel`` (constant speed, ``--ramp`` s speed ramps at the ends), then back to the start pose; every goal goes
through the arm node's own checks (speed / acceleration limits, joint limits, its max_lead gate, the lease).
The phases are logged (jsonl, the Pi's monotonic clock: the arm stream's t_tick clock) to label a recording of the
arm stream. Ctrl-C or any error: the session is closed and the lease released where the arm is (it floats,
disabled, as before; nothing more is commanded).

  python3 tools/sysid/ripple_sweep.py --arm arm_right --check          # plan and limits only, takes nothing
  python3 tools/sysid/ripple_sweep.py --arm arm_right --log sweep.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))


def api(arm: str):
    import httpx

    from robot_utils.nodes.common.serve import socket_path
    return httpx.Client(transport=httpx.HTTPTransport(uds=str(socket_path(arm))), base_url="http://arm", timeout=10.0)


def leg_profile(a: float, b: float, vel: float, ramp: float, dt: float):
    """Positions and velocities from a to b at |vel|, with a linear speed ramp of ``ramp`` s at both ends."""
    d = b - a
    if abs(d) < 1e-12:
        return np.array([a]), np.array([0.0])
    s = math.copysign(1.0, d)
    t_r = min(ramp, abs(d) / vel)                          # short legs: a triangle
    d_r = 0.5 * vel * t_r
    t_c = max(0.0, (abs(d) - 2 * d_r) / vel)
    T = 2 * t_r + t_c
    t = np.arange(0.0, T + 1e-9, dt)
    v = np.where(t < t_r, vel * t / t_r, np.where(t > t_r + t_c, vel * np.clip((T - t) / t_r, 0, 1), vel))
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    x *= abs(d) / max(x[-1], 1e-12)                        # land exactly on b
    return a + s * x, s * v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="arm node instance, e.g. arm_right")
    ap.add_argument("--joints", default="1,2", help="1-based joints to sweep, one after another")
    ap.add_argument("--amp", type=float, default=0.05, help="rad each way from the start")
    ap.add_argument("--vel", type=float, default=0.01, help="rad/s")
    ap.add_argument("--ramp", type=float, default=0.3, help="s of speed ramp at each end of a leg")
    ap.add_argument("--hold", type=float, default=1.0, help="s still at the start before and after each joint")
    ap.add_argument("--log", default=None, help="jsonl of the phases (Pi monotonic clock)")
    ap.add_argument("--check", action="store_true", help="print the plan and the limits; take nothing")
    a = ap.parse_args()
    if not (0 < a.amp <= 0.15 and 0 < a.vel <= 0.05):
        ap.error("--amp in (0, 0.15] rad and --vel in (0, 0.05] rad/s")
    joints = [int(x) - 1 for x in a.joints.split(",") if x.strip()]
    c = api(a.arm)
    st = c.get("/state").json()
    holder = (st.get("lease") or {}).get("holder")
    jo = c.get("/joints").json()
    q0 = np.array(jo["q"], float) if isinstance(jo, dict) and "q" in jo else None
    print(f"{a.arm}: state {st.get('state')}, lease holder {holder}, q {np.round(q0, 3) if q0 is not None else '?'}")
    plan_t = sum(a.hold * 2 + 4 * a.amp / a.vel + 4 * a.ramp for _ in joints)
    print(f"plan: joints {[j + 1 for j in joints]}, +-{a.amp * 1e3:.0f} mrad at {a.vel * 1e3:.0f} mrad/s, ~{plan_t:.0f} s")
    if a.check:
        return 0
    if holder:
        print(f"the lease is held by {holder!r}: stop teleop first")
        return 2
    from robot_utils.nodes.wbc.arm_channel import ArmChannel, joint_socket_path
    tok = c.post("/lease", json={"client": "ripple_sweep"}).json()["token"]
    h = {"X-Lease-Token": tok}
    log = open(a.log, "a") if a.log else None
    ch = None

    def mark(phase, **kw):
        if log:
            log.write(json.dumps({"t": time.monotonic(), "phase": phase, **kw}) + "\n")
            log.flush()

    try:
        if not c.get("/state").json().get("enabled"):
            r = c.post("/enable", headers=h)
            if r.status_code != 200:
                print(f"enable refused: {r.text}")
                return 3
        ch = ArmChannel(joint_socket_path(a.arm), client="ripple_sweep")
        w = ch.open(tok, timeout=2.0)
        lo, hi = np.array(w["limits"]["lo"], float), np.array(w["limits"]["hi"], float)
        dt = 1.0 / float(w.get("rate_hz") or 100.0)
        s = None
        t_end = time.monotonic() + 1.0
        while s is None and time.monotonic() < t_end:
            s = ch.poll(time.monotonic())
            time.sleep(0.005)
        if s is None:
            print("no state from the joint channel")
            return 4
        start = s.q.copy()
        n = len(start)
        for j in joints:
            if start[j] + a.amp > hi[j] - 0.02 or start[j] - a.amp < lo[j] + 0.02:
                print(f"J{j + 1}: start {start[j]:.3f} +- {a.amp} leaves its range [{lo[j]:.3f}, {hi[j]:.3f}]: move the arm")
                return 5
        last_renew = time.monotonic()

        def run(qs, vs, phase, j):
            nonlocal last_renew
            mark(phase + "_start", joint=j + 1)
            nxt = time.monotonic()
            for qj, vj in zip(qs, vs):
                q = start.copy(); q[j] = qj
                qd = np.zeros(n); qd[j] = vj
                ch.send(q, qd)
                ch.poll(time.monotonic())
                if ch.closed_reason:
                    raise RuntimeError(f"the arm closed the session: {ch.closed_reason}")
                if time.monotonic() - last_renew > 1.0:
                    c.post("/lease/renew", headers=h); last_renew = time.monotonic()
                nxt += dt
                time.sleep(max(0.0, nxt - time.monotonic()))
            mark(phase + "_end", joint=j + 1)

        def hold(sec, j):
            k = max(1, int(sec / dt))
            run(np.full(k, start[j]), np.zeros(k), "hold", j)

        for j in joints:
            print(f"  J{j + 1} ...", flush=True)
            hold(a.hold, j)
            for (x0, x1), ph in (((0, a.amp), "up1"), ((a.amp, -a.amp), "down"), ((-a.amp, 0), "up2")):
                qs, vs = leg_profile(start[j] + x0, start[j] + x1, a.vel, a.ramp, dt)
                run(qs, vs, ph, j)
            hold(a.hold, j)
        print("done")
        return 0
    except KeyboardInterrupt:
        print("interrupted")
        return 130
    finally:
        try:
            if ch is not None and ch.is_open():
                ch.close()
        except Exception:
            pass
        c.delete("/lease", headers=h)                       # releasing disables: the arm floats
        if log:
            log.close()


if __name__ == "__main__":
    sys.exit(main())
