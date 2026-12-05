#!/usr/bin/env python3
"""Small-step Cartesian scan of the arms for friction / fine-motion system identification.

Both arms in lockstep (``--arms``), each from wherever its TCP is now (preposition the arms for the experiment; the
wrist centre on the OpenArm, its own arm frame), per axis x, y, z, rx, ry, rz: center -> +span ->
center -> -span -> center in ``--step-mm`` increments, each a step of the held TCP goal (``POST /track``, arm frame)
followed by ``--dwell`` s of rest. Rotations are about the TCP, in the arm frame's axes, by step / ``--radius`` rad
(the fingertip radius: 0.5 mm at 0.2026 m = 2.47 mrad). Every step's ``seq`` (1, 2, ...) is echoed in the arm's
stream (``seq`` column), and the steps are logged to ``--log`` (jsonl), so a recording of the arm stream is labelled.

Moves the arm: take the lease only with teleop stopped. ``--check`` IK-checks every pose (``POST /ik``, read only,
no lease) and moves nothing. Ctrl-C: back to the center, then the lease is released (the arm floats, disabled).

  python3 tools/sysid/arm_step_scan.py --robot http://<frontend> --check
  python3 tools/sysid/arm_step_scan.py --robot http://<frontend> --log scan.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import httpx
import numpy as np
from scipy.spatial.transform import Rotation as Rot

AXES = ("x", "y", "z", "rx", "ry", "rz")


def offsets(n: int) -> list[int]:
    """Step indices of one axis: 0 -> +n -> 0 -> -n -> 0 (each listed once per visit, the start excluded)."""
    up = list(range(1, n + 1))
    return up + list(range(n - 1, -1, -1)) + [-k for k in up] + list(range(-(n - 1), 1))


def pose_at(p0: np.ndarray, R0: Rot, axis: str, k: int, step_m: float, radius: float) -> dict:
    p, R = p0.copy(), R0
    i = AXES.index(axis)
    if i < 3:
        p[i] += k * step_m
    else:
        w = np.zeros(3)
        w[i - 3] = k * step_m / radius
        R = Rot.from_rotvec(w) * R0                          # about the TCP, arm-frame axes
    return {"pos": [float(v) for v in p], "quat": [float(v) for v in R.as_quat()]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="the frontend, e.g. http://botcore")
    ap.add_argument("--arms", default="arm_left,arm_right", help="arm node instances, scanned in lockstep")
    ap.add_argument("--axes", default=",".join(AXES), help="comma list of x,y,z,rx,ry,rz")
    ap.add_argument("--step-mm", type=float, default=0.5)
    ap.add_argument("--span-mm", type=float, default=20.0, help="each direction from the center")
    ap.add_argument("--radius", type=float, default=0.2026, help="m: rotation step = step / radius (fingertip radius)")
    ap.add_argument("--dwell", type=float, default=0.3, help="s of rest after each step")
    ap.add_argument("--settle", type=float, default=1.0, help="s at the center before and after each axis")
    ap.add_argument("--log", default=None, help="jsonl of the steps (seq, axis, k, offset, t, per arm ok / limited)")
    ap.add_argument("--check", action="store_true", help="IK-check every pose; move nothing")
    a = ap.parse_args()
    axes = [s.strip() for s in a.axes.split(",") if s.strip()]
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    for s in axes:
        if s not in AXES:
            ap.error(f"unknown axis {s!r}")
    n = int(round(a.span_mm / a.step_mm))
    step_m = a.step_mm / 1000.0
    base = {arm: f"{a.robot.rstrip('/')}/nodes/{arm}" for arm in arms}
    c = httpx.Client(timeout=5.0)
    ctr = {}
    for arm in arms:                                      # each arm's own center: wherever its TCP is now
        kin = c.get(f"{base[arm]}/kinematics", params={"which": "measured"}).json()
        ctr[arm] = (np.array(kin["tcp"]["pos"], float), Rot.from_quat(kin["tcp"]["quat"]))
        print(f"{arm}: center {np.round(ctr[arm][0], 4).tolist()} (its arm frame)")
    plan = [(ax, k) for ax in axes for k in offsets(n)]
    print(f"{len(axes)} axes x {len(offsets(n))} steps of {a.step_mm} mm / {a.step_mm / 1000 / a.radius * 1e3:.2f} mrad, "
          f"span +-{a.span_mm} mm / +-{math.degrees(a.span_mm / 1000 / a.radius):.1f} deg; "
          f"~{len(plan) * a.dwell / 60 + len(axes) * 2 * a.settle / 60:.1f} min")
    pose = lambda arm, ax, k: pose_at(*ctr[arm], ax, k, step_m, a.radius)

    if a.check:
        bad = 0
        for arm in arms:
            for ax in axes:
                for k in (n, -n, n // 2, -(n // 2)):
                    r = c.post(f"{base[arm]}/ik", json={"pose": pose(arm, ax, k)}).json()
                    if not r.get("ok"):
                        bad += 1
                        print(f"  {arm} {ax} {k:+d}: IK fails ({r.get('reason') or r})")
        print("check: every probed pose solves" if not bad else f"check: {bad} poses fail")
        return 1 if bad else 0

    h = {}
    try:
        for arm in arms:
            tok = c.post(f"{base[arm]}/lease", json={"client": "arm_step_scan"})
            if tok.status_code != 200:
                print(f"{arm}: no lease: {tok.text} (stop teleop first)")
                return 2
            h[arm] = {"X-Lease-Token": tok.json()["token"]}
        log = open(a.log, "a") if a.log else None
        seq = 0
        last_renew = time.monotonic()

        def track(ax, k):
            nonlocal seq, last_renew
            seq += 1
            per = {}
            for arm in arms:
                r = c.post(f"{base[arm]}/track", headers=h[arm], json={"pose": pose(arm, ax, k), "seq": seq}).json()
                per[arm] = {"ok": bool(r.get("ok")), "limited": r.get("limited"), "reason": r.get("reason")}
            rot = AXES.index(ax) >= 3
            rec = {"seq": seq, "axis": ax, "k": k, "offset": k * (step_m / a.radius if rot else step_m),
                   "unit": "rad" if rot else "m", "t_wall": time.time(), "t_mono": time.monotonic(), "arms": per}
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if time.monotonic() - last_renew > 1.0:
                for arm in arms:
                    c.post(f"{base[arm]}/lease/renew", headers=h[arm])
                last_renew = time.monotonic()
            return rec

        try:
            for arm in arms:
                if not c.get(f"{base[arm]}/state").json().get("enabled"):
                    r = c.post(f"{base[arm]}/enable", headers=h[arm])
                    if r.status_code != 200:
                        print(f"{arm}: enable refused: {r.text}")
                        return 3
            for arm in arms:                              # re-read: the arms floated while enabling
                kin = c.get(f"{base[arm]}/kinematics", params={"which": "measured"}).json()
                ctr[arm] = (np.array(kin["tcp"]["pos"], float), Rot.from_quat(kin["tcp"]["quat"]))
            track("x", 0)                                 # engage at the center (the measured pose: no jump)
            time.sleep(a.settle)
            for ax in axes:
                print(f"  axis {ax} ...", flush=True)
                for k in offsets(n):
                    rec = track(ax, k)
                    bad = [arm for arm, v in rec["arms"].items() if not v["ok"]]
                    if bad:
                        print(f"  {ax} {k:+d}: refused on {bad} ({[rec['arms'][b]['reason'] for b in bad]}); "
                              f"back to the center, next axis")
                        track(ax, 0)
                        break
                    time.sleep(a.dwell)
                time.sleep(a.settle)
            print(f"done: {seq} steps")
        except KeyboardInterrupt:
            print("interrupted: back to the center")
            try:
                track("x", 0)
                time.sleep(a.settle)
            except Exception:
                pass
        finally:
            if log:
                log.close()
    finally:
        for arm, hh in h.items():
            c.delete(f"{base[arm]}/lease", headers=hh)   # releasing disables: the arm floats
    return 0


if __name__ == "__main__":
    sys.exit(main())
