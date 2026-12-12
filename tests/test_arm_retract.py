"""The OpenArm's home goes through a retract (robot profile, per arm: joint 1 is mirrored), so the forearm never
sweeps down through what is in front (a table at work height): per-arm named poses and home_via from the profile,
under the admin file; and the path's clearance, by forward kinematics of the whole robot."""
import math
import os
import subprocess
import sys

import numpy as np

from robot_utils import robots

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))


def test_profile_gives_each_arm_its_mirrored_retract_as_named_trajectories():
    arms = {a.name: a for a in robots.load("openarm_bimanual").arms}
    for name, sign in (("arm_left", 1), ("arm_right", -1)):
        a = arms[name]
        assert a.home_via is None                                   # home is a plain named pose again
        assert a.named_poses["retract_fold"] == [sign * 70, 0, 0, 125, 0, 0, 0]
        assert a.named_trajectories["tuck"] == {"from": "ready", "via": ["retract_fold", "retract_drop"], "to": "home",
                                                "start_tol_deg": 7}
        assert a.named_trajectories["untuck"]["from"] == "home" and a.named_trajectories["untuck"]["to"] == "ready"
    assert all(a.named_poses is None and a.named_trajectories is None for a in robots.load("rebot").arms)


SETTINGS = r"""
import json, os, sys, tempfile
from pathlib import Path
from robot_utils import robots
from robot_utils.robots import arm_types
a = robots.load("openarm_bimanual").arm("arm_right")
t = a.arm_type()
os.environ[arm_types.ENV] = json.dumps(t.public())
from robot_utils.nodes.arm import config as C
import numpy as np
s = C.load_settings(Path("/nonexistent"), C.arm_poses(C.NodeSettings(), a.named_poses, a.home_via, "test",
                                                      a.named_trajectories))
out = {"via": s.home_via, "fold_deg": [round(float(v) * 57.29578, 3) for v in s.named_poses["retract_fold"]],
       "trajs": sorted(s.named_trajectories),
       "tuck_at_ready": len(C.trajectory_way(s, "tuck", np.radians([5, -4, 3, 96, 0, 0, 0]))),
       "untuck_at_home": len(C.trajectory_way(s, "untuck", np.radians([0, 5, 0, -6, 0, 0, 0]))),
       "reach": [s.reach_pos, round(float(np.degrees(s.reach_rot)), 6)]}
for name, q in (("tuck", [0, 0, 0, 70, 0, 0, 0]), ("untuck", [0, -20, 0, 60, 0, 0, 0])):
    try:
        C.trajectory_way(s, name, np.radians(q)); out[name + "_elsewhere"] = "ran"
    except ValueError as e:
        out[name + "_elsewhere"] = str(e)
f = Path(tempfile.mkdtemp()) / "arm_openarm_v2.yaml"
f.write_text("named_trajectories: {}\n")             # the admin file still overrides
s2 = C.load_settings(f, C.arm_poses(C.NodeSettings(), a.named_poses, a.home_via, "test", a.named_trajectories))
out["admin_trajs"] = sorted(s2.named_trajectories)
for bad in ({"x": {"from": "nowhere", "via": [], "to": "home"}}, {"x": {"from": "ready", "to": "home", "start_tol_deg": 45}},
            {"ready": {"from": "home", "to": "ready"}}):
    try:
        C.arm_poses(C.NodeSettings(), a.named_poses, None, "test", bad); out.setdefault("bad", []).append("accepted")
    except ValueError as e:
        out.setdefault("bad", []).append("refused")
print(json.dumps(out))
"""


def test_named_trajectories_start_only_at_their_from_pose():
    import json
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-c", SETTINGS], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["via"] == [] and d["fold_deg"][:4] == [-70, 0, 0, 125] and d["trajs"] == ["tuck", "untuck"]
    assert d["tuck_at_ready"] == 3 and d["untuck_at_home"] == 3              # via, via, to
    assert "joint4 is 20.0° away" in d["tuck_elsewhere"] and "Go to 'ready' first" in d["tuck_elsewhere"]
    assert "starts only at 'home'" in d["untuck_elsewhere"]
    assert d["admin_trajs"] == [] and d["bad"] == ["refused"] * 3
    assert d["reach"] == [0.006, 3.0]          # the OpenArm's reached band (output encoders vs the motors' own loops)


CLEARANCE = r"""
import itertools, json, math, os, tempfile
import numpy as np, pinocchio as pin
from robot_utils import robots
from robot_utils.robots import arm_types
R = robots.load("openarm_bimanual")
os.environ[arm_types.ENV] = json.dumps(R.arm("arm_left").arm_type().public())
from robot_utils.nodes.arm import config as C
from robot_utils.nodes.arm import motion as M
from robot_utils.nodes.arm.kin import ArmKinematics
from robot_utils.nodes.sim.node import fetch_bundle
from robot_utils.nodes.sim.world import unzip_bundle
urdf, assets, _ = unzip_bundle(fetch_bundle("local", "full", "openarm_bimanual")[0])
d = tempfile.mkdtemp()
for k, v in assets.items():
    p = os.path.join(d, k); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(v)
open(os.path.join(d, "r.urdf"), "w").write(urdf)
m = pin.buildModelFromUrdf(os.path.join(d, "r.urdf")); data = m.createData()
gm = pin.buildGeomFromUrdf(m, os.path.join(d, "r.urdf"), pin.GeometryType.COLLISION, d)
BODY = ("torso_link", "shoulders_link", "base_link", "camera_depth_optical")
MOVING = ("link3", "link4", "link5", "link6", "link7", "end_link", "finger")
idx = lambda pre: [i for i, o in enumerate(gm.geometryObjects) if o.name.startswith(pre)]
for arm, other in (("arm_left", "arm_right"), ("arm_right", "arm_left")):
    for i in idx(arm):
        if any(gm.geometryObjects[i].name.startswith(f"{arm}_{s}") for s in MOVING):
            for j in [k for b in BODY for k in idx(b)] + idx(other):
                gm.addCollisionPair(pin.CollisionPair(i, j))
gd = pin.GeometryData(gm)
RAD, CEN = [], []                                     # each geometry's bounding sphere (its own box's centre, radius)
for o in gm.geometryObjects:
    g = o.geometry
    g.computeLocalAABB()
    RAD.append(float(g.aabb_radius))
    CEN.append(np.asarray(g.aabb_center, float))
CEN = np.array(CEN)
PARTS = ("link2", "link3", "link4", "link5", "link6", "link7", "end", "finger")
NEAR = 0.06                                           # m: only pairs whose bounding spheres come this close are measured
RADS = np.array(RAD)
PA = np.array([cp.first for cp in gm.collisionPairs])
PB = np.array([cp.second for cp in gm.collisionPairs])
FRAMES = [i for i, f in enumerate(m.frames) if f.name.startswith("arm_") and f.name.split("_", 2)[2].split("_")[0] in PARTS]
QIDX = {arm: [m.joints[m.getJointId(f"{arm}_joint{i + 1}")].idx_q for i in range(7)] for arm in ("arm_left", "arm_right")}
Q0 = pin.neutral(m)
def check(qs):
    q = Q0.copy()
    for arm, qa in qs.items():
        q[QIDX[arm]] = qa
    pin.framesForwardKinematics(m, data, q)
    pin.updateGeometryPlacements(m, data, gm, gd, q)
    C = np.array([g.rotation @ c + g.translation for g, c in zip(gd.oMg, CEN)])   # sphere centres, world
    gap = np.linalg.norm(C[PA] - C[PB], axis=1) - RADS[PA] - RADS[PB]
    best, k_best = 9.0, None
    for k in np.flatnonzero(gap <= NEAR):            # only pairs whose bounding spheres come close: measured exactly
        dist = pin.computeDistance(gm, gd, int(k)).min_distance
        if dist < best:
            best, k_best = dist, int(k)
    cp = gm.collisionPairs[k_best] if k_best is not None else None
    pair = None if cp is None else (gm.geometryObjects[cp.first].name, gm.geometryObjects[cp.second].name)
    dmin = min(best, NEAR)
    P = np.array([data.oMf[i].translation for i in FRAMES])
    front = P[:, 0] > 0.25
    return float(dmin), pair, float(P[front, 2].min()) if front.any() else 9.0
out = {}
for traj in ("tuck", "untuck"):
    plans = {}
    for a in R.arms:
        kin = ArmKinematics({}, urdf=a.urdf_path())
        st = C.arm_poses(C.NodeSettings(), a.named_poses, a.home_via, "t", a.named_trajectories)
        sp = st.named_trajectories[traj]
        q_from = st.named_poses[sp["from"]]
        tol = math.radians(sp["start_tol_deg"]) * 0.999
        starts = [q_from] + [np.clip(q_from + np.array([c1, 0, 0, c4, 0, 0, 0]), kin.lo, kin.hi)
                             for c1, c4 in itertools.product((-tol, tol), (-tol, tol))]
        plans[a.name] = [M.plan_joint(q0, C.trajectory_way(st, traj, q0), 0.5, np.array(C.NodeSettings().hard.joint_vel),
                                      kin, kind="trajectory") for q0 in starts]
    dmin, pair, zmin, dur = 9.0, None, 9.0, 0.0
    for L, Rr in zip(plans["arm_left"], plans["arm_right"]):   # both arms at once, the same start offsets
        dur = max(dur, L.t[-1], Rr.t[-1])
        n = max(len(L.q), len(Rr.q))
        for i in list(range(0, n, 5)) + [n - 1]:
            dd, pp, z = check({"arm_left": L.q[min(i, len(L.q) - 1)], "arm_right": Rr.q[min(i, len(Rr.q) - 1)]})
            if dd < dmin:
                dmin, pair = dd, pp
            zmin = min(zmin, z)
    out[traj] = {"min_dist_m": dmin, "pair": pair, "lowest_front_m": zmin, "duration_s": dur}
print(json.dumps(out))
"""


def test_tuck_and_untuck_keep_clear_on_their_planned_paths():
    """The planned (blended) trajectories, both arms at once, from the start pose and its tolerance corners (joints 1
    and 4): arm points ahead of the base stay above the sim's 0.70 m table, and every moving arm link keeps clear of
    the torso, the shoulders, the base, the head camera and the other arm."""
    import json
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-c", CLEARANCE], capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    print(d)
    for name, x in d.items():
        assert x["lowest_front_m"] > 0.72, (name, x)
        assert x["min_dist_m"] > 0.02, (name, x)
        assert x["duration_s"] < 12.0, (name, x)
