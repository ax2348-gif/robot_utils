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


def test_profile_gives_each_arm_its_mirrored_retract():
    arms = {a.name: a for a in robots.load("openarm_bimanual").arms}
    for name, sign in (("arm_left", 1), ("arm_right", -1)):
        a = arms[name]
        assert a.home_via == ("retract_fold", "retract_drop")
        assert a.named_poses["retract_fold"] == [sign * 70, 0, 0, 125, 0, 0, 0]
    assert all(a.named_poses is None and a.home_via is None for a in robots.load("rebot").arms)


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
s = C.load_settings(Path("/nonexistent"), C.arm_poses(C.NodeSettings(), a.named_poses, a.home_via, "test", a.pose_via))
out = {"via": s.home_via, "fold_deg": [round(float(v) * 57.29578, 3) for v in s.named_poses["retract_fold"]],
       "ready": "ready" in s.named_poses,
       "from_home": len(C.pose_way(s, "ready", np.radians([10, 0, 5, 20, 0, 0, 0]))),      # near home: the retract
       "from_elsewhere": len(C.pose_way(s, "ready", np.radians([0, -20, 0, 60, 0, 0, 0]))),
       "other_pose": len(C.pose_way(s, "retract_drop", np.zeros(7))),
       "reach": [s.reach_pos, round(float(np.degrees(s.reach_rot)), 6)]}
f = Path(tempfile.mkdtemp()) / "arm_openarm_v2.yaml"
f.write_text("home_via: []\n")                      # the admin file still overrides
s2 = C.load_settings(f, C.arm_poses(C.NodeSettings(), a.named_poses, a.home_via, "test"))
out["admin_via"] = s2.home_via
print(json.dumps(out))
"""


def test_arm_node_settings_take_the_profile_poses_under_the_admin_file():
    import json
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-c", SETTINGS], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["via"] == ["retract_fold", "retract_drop"] and d["fold_deg"][:4] == [-70, 0, 0, 125] and d["ready"]
    assert d["admin_via"] == []
    assert (d["from_home"], d["from_elsewhere"], d["other_pose"]) == (3, 1, 1)
    assert d["reach"] == [0.006, 3.0]          # the OpenArm's reached band (output encoders vs the motors' own loops)


CLEARANCE = r"""
import json, math, os, tempfile
import numpy as np, pinocchio as pin
from robot_utils import robots
from robot_utils.nodes.sim.node import fetch_bundle
from robot_utils.nodes.sim.world import unzip_bundle
urdf, assets, _ = unzip_bundle(fetch_bundle("local", "full", "openarm_bimanual")[0])
d = tempfile.mkdtemp()
for k, v in assets.items():
    p = os.path.join(d, k); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(v)
open(os.path.join(d, "r.urdf"), "w").write(urdf)
m = pin.buildModelFromUrdf(os.path.join(d, "r.urdf")); data = m.createData()
PARTS = ("link2", "link3", "link4", "link5", "link6", "link7", "end", "finger")
def lowest_front(arm, deg):
    q = pin.neutral(m)
    for i, v in enumerate(deg):
        q[m.joints[m.getJointId(f"{arm}_joint{i + 1}")].idx_q] = math.radians(v)
    pin.framesForwardKinematics(m, data, q)
    P = np.array([data.oMf[i].translation for i, f in enumerate(m.frames)
                  if f.name.startswith(arm) and f.name[len(arm) + 1:].split("_")[0] in PARTS])
    front = P[:, 0] > 0.25
    return float(P[front, 2].min()) if front.any() else 9.0
out = {}
for a in robots.load("openarm_bimanual").arms:
    ready = [0, 0, 0, 90, 0, 0, 0]
    way = [ready] + [a.named_poses[n] for n in a.home_via] + [[0] * 7]
    direct = min(lowest_front(a.name, (1 - s) * np.array(ready)) for s in np.linspace(0, 1, 30))
    via = min(lowest_front(a.name, (1 - s) * np.array(p) + s * np.array(n)) for p, n in zip(way[:-1], way[1:])
              for s in np.linspace(0, 1, 30))
    out[a.name] = [direct, via]
print(json.dumps(out))
"""


def test_home_from_ready_keeps_the_front_clear():
    import json
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-c", CLEARANCE], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    for name, (direct, via) in d.items():
        assert direct < 0.5 and via > 0.75, (name, direct, via)   # straight: the forearm sweeps to 0.46 m in front
