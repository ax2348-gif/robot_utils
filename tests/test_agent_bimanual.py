"""agent_interface on a robot with several arms: defensive wheel alignment along the grippers' mean velocity (this
move's and every other arm's move still executing, in the base frame), the arms named in replies, and the arm
node's Cartesian planner on a redundant (7-DoF) arm (it plans, and bends the elbow as the IK teleop)."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from robot_utils.nodes.agent_interface.node import AgentNav

LIMITS = {"soft": {"lin_vel": 0.1, "lin_acc": 0.5, "ang_vel": 1.0, "ang_acc": 3.0}}


class Fake:
    """Two arms (frames given by their rotation about z in the base) and an idle pose_servo that aligns at once."""

    def __init__(self, yaw=None):
        self.tcp = {"arm_left": [0.2, 0.12, -0.2], "arm_right": [0.2, -0.12, -0.2]}
        self.motion = {"arm_left": None, "arm_right": None}
        self.yaw = dict(yaw or {})
        self.twist = None
        self.calls = []

    def call(self, key, method, path, body=None, timeout=5.0, **params):
        assert key == "pose_servo", key
        if path == "/align":
            self.twist = body["twist"]
            return {}
        return {"status": "idle", "align": {"twist": self.twist, "aligned": self.twist is not None}}

    def arm_call(self, method, path, body=None, timeout=5.0, lease=False, client=None, arm=None):
        self.calls.append((arm, path))
        if path == "/kinematics":
            return {"tcp": {"pos": self.tcp[arm], "quat": [0, 0, 0, 1]}}
        if path == "/limits":
            return LIMITS
        if path == "/state":
            return {"motion": self.motion[arm]}
        if path == "/geometry":
            c, s = math.cos(self.yaw.get(arm, 0.0)), math.sin(self.yaw.get(arm, 0.0))
            return {"frames": {"arm_in_base": {"matrix": [[c, -s, 0, 0.1], [s, c, 0, 0], [0, 0, 1, 1.0], [0, 0, 0, 1]]}}}
        raise AssertionError(path)


@pytest.fixture
def nav(tmp_path):
    def make(**kw):
        n = AgentNav("http://127.0.0.1:9", "http://127.0.0.1:9", None, str(tmp_path / "nav"), require_imu=False,
                     description=None, swerve=None, arms=["arm_left", "arm_right"])
        f = Fake(**kw)
        n._call, n._arm_call = f.call, f.arm_call
        n.enabled_by = "agent"
        return n, f
    return make


def pose(p):
    return {"pos": p, "rpy": [0, 0, 0]}


def test_one_arm_moving_aligns_along_its_motion_in_the_base_frame(nav):
    n, f = nav()
    a = n._defend(pose([0.3, 0.12, -0.2]), True, "arm_left", {})      # 10 cm forward
    assert a["done"] and a["axis_deg"] == 0.0 and f.twist == pytest.approx([1, 0, 0])
    assert a["arms"]["arm_left"]["duration_s"] == pytest.approx(1.875 * 0.1 / 0.1, abs=0.01)   # min-jerk, as the planner
    assert list(a["arms"]) == ["arm_left"]                              # the other arm is idle
    # an arm frame turned 90 deg in the base: its +x is the base's +y
    n, f = nav(yaw={"arm_right": math.pi / 2})
    a = n._defend(pose([0.3, -0.12, -0.2]), True, "arm_right", {})
    assert a["axis_deg"] == pytest.approx(90.0, abs=0.1)


def test_mean_velocity_of_both_grippers(nav):
    n, f = nav()
    # the left arm is executing a move 10 cm along -y with 1 s left; the right one now moves 10 cm forward in 1.875 s
    f.motion["arm_left"] = {"phase": "executing", "progress": 0.5, "duration": 2.0,
                            "goal": {"pos": [0.2, 0.02, -0.2]}}
    a = n._defend(pose([0.3, -0.12, -0.2]), True, "arm_right", {})
    v = {k: m["v_xy"] for k, m in a["arms"].items()}
    assert v["arm_left"] == pytest.approx([0.0, -0.1]) and v["arm_right"] == pytest.approx([0.0533, 0.0], abs=1e-3)
    assert a["mean_v_xy"] == pytest.approx([0.0267, -0.05], abs=1e-3)
    assert a["axis_deg"] == pytest.approx(math.degrees(math.atan2(-0.05, 0.0267)) % 180, abs=0.2)
    # the requested duration slows this move: the other arm's direction weighs more
    a2 = n._defend(pose([0.3, -0.12, -0.2]), True, "arm_right", {"duration": 10.0})
    assert a2["arms"]["arm_right"]["v_xy"] == pytest.approx([0.01, 0.0])


def test_opposite_moves_cancel_and_keep_the_wheels(nav):
    n, f = nav()
    n._defend(pose([0.2, 0.12, -0.2 + 0.0]), True, "arm_left", {})    # no travel: nothing yet
    assert f.twist is None
    f.twist = [0.0, 1.0, 0.0]                                          # aligned along y before
    f.motion["arm_left"] = {"phase": "executing", "progress": 0.0, "duration": 1.875,
                            "goal": {"pos": [0.1, 0.12, -0.2]}}       # 10 cm back
    a = n._defend(pose([0.3, -0.12, -0.2]), True, "arm_right", {})    # 10 cm forward, as fast
    assert not a["done"] and "cancel" in a["why"] and f.twist == [0.0, 1.0, 0.0]


def test_deadzone_and_idle_or_finished_arms(nav):
    n, f = nav()
    a = n._defend(pose([0.205, 0.12, -0.1]), True, "arm_left", {})    # mostly vertical
    assert not a["done"] and "deadzone" in a["why"]
    # the other arm's vertical move doesn't pull the axis; a nearly finished one isn't counted
    f.motion["arm_right"] = {"phase": "executing", "progress": 0.99, "duration": 1.0, "goal": {"pos": [0.2, 0.3, -0.2]}}
    a = n._defend(pose([0.2, 0.22, -0.2]), True, "arm_left", {})
    assert list(a["arms"]) == ["arm_left"] and a["axis_deg"] == pytest.approx(90.0)
    f.motion["arm_right"] = {"phase": "reached", "progress": 1.0, "duration": 1.0, "goal": {"pos": [0.2, 0.3, -0.2]}}
    assert list(n._defend(pose([0.3, 0.12, -0.2]), True, "arm_left", {})["arms"]) == ["arm_left"]


def test_replies_name_each_arm(nav):
    n, _ = nav()
    assert n._arm_label(None) == "arm_left" and n._arm_label("arm_right") == "arm_right"
    one = AgentNav("http://127.0.0.1:9", "http://127.0.0.1:9", None, n.data_dir, require_imu=False, description=None,
                   swerve=None, arms=["arm"])
    assert one._arm_label(None) == "arm"


PLAN_7DOF = r"""
import json, math, os
import numpy as np, pinocchio as pin
from robot_utils import robots
from robot_utils.robots import arm_types
spec = robots.load("openarm_bimanual").arm("arm_left")
t = spec.arm_type()
os.environ[arm_types.ENV] = json.dumps(t.public() if hasattr(t, "public") else t)
from robot_utils.nodes.arm.kin import ArmKinematics
from robot_utils.nodes.arm import motion as M
from robot_utils.robots.rest import rest_for
kin = ArmKinematics({}, urdf=spec.urdf_path()); kin.set_tcp_offset(list(spec.tcp))
q0 = np.radians([0, 0, 0, 90, 0, 0, 0])               # the OpenArm's ready pose
T0 = kin.fk(q0)
rest = rest_for("left", 7)
out, toward = [], []
for d in ([0.1, 0, 0], [0, 0.08, 0], [0, 0, 0.05], [0.05, -0.05, 0.05]):
    goal = pin.SE3(T0.rotation, T0.translation + np.array(d))
    ends = []
    for r in (None, rest):
        tr = M.plan_servo(kin, q0, goal, lin_vel=0.15, lin_acc=0.5, ang_vel=1.0, ang_acc=3.0,
                          joint_vel=np.array([5.0, 5.0, 3.5, 3.5, 8.0, 8.0, 8.0]), rest=r)
        out.append(float(M.pose_error(kin.fk(tr.q[-1]), goal)[0]))
        ends.append(float(np.linalg.norm(tr.q[-1] - rest)))
    toward.append(ends[1] - ends[0])
print(json.dumps({"n": M.N, "null_gain": M.NULL_GAIN, "end_err_m": out, "toward_rest": toward,
                  "elbow": tr.info.get("elbow")}))
"""


def test_cartesian_moves_plan_on_the_7dof_arm_from_ready():
    """The path tracker's null-space joint-limit term (a no-op on the 6-DoF reBot) is off on a redundant arm: with it
    every Cartesian move from the OpenArm's ready pose was refused (joint3 13x its speed limit)."""
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    env = {**os.environ, "PYTHONPATH": os.path.abspath(src) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-c", PLAN_7DOF], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["n"] == 7 and d["null_gain"] == 0.0
    assert max(d["end_err_m"]) < 1e-3
    # with the rest posture (the teleop's elbow rule) the joints end nearer the rest pose than without it
    assert d["elbow"] and all(x < 0 for x in d["toward_rest"]), d["toward_rest"]


def test_the_arms_own_points_are_not_obstacles():
    """A point cloud with an "arm" box ahead: inside the (grown) box it is the robot, left out of the path check."""
    from robot_utils.nodes.agent_interface import geometry as G
    from robot_utils.nodes.agent_interface.sim import CALIBRATION
    cam = G.Camera.from_calibration(CALIBRATION)
    T_bc = np.array(CALIBRATION["base_to_color"])
    depth = np.zeros((cam.height, cam.width), np.uint16)
    cl = G.Cloud(depth, cam, T_bc, (0.0, 0.0, 0.0))
    # a fake obstacle cloud: points straight ahead at 0.5 m, 0.8 m up (where a forearm would be)
    P = np.full((cam.height, cam.width, 3), np.nan)
    P[:20, :20] = [0.45, 0.0, 0.8]
    cl._p_b, cl.z = P, np.where(np.isfinite(P[..., 0]), 1.0, np.nan)
    chk = G.path_check(cl, (0, 0, 0), (0.6, 0, 0))
    assert chk["obstacle_points_in_path"] == 400 and chk["own_points_excluded"] == 0
    box = {"center": np.array([0.47, 0.0, 0.8]), "axes": np.eye(3), "size": np.array([0.02, 0.05, 0.05])}
    cl.own = G.own_mask(P, [box])                     # 2 cm off the box: inside its 4 cm growth
    chk = G.path_check(cl, (0, 0, 0), (0.6, 0, 0))
    assert chk["obstacle_points_in_path"] == 0 and chk["own_points_excluded"] == 400
    assert G.own_mask(P, []) is None


def test_disable_reports_each_arm(nav):
    n, f = nav()
    released = []
    n._call = lambda *a, **k: {}
    n._arm_release = lambda arm=None: released.append(arm) or ("lease gone" if arm == "arm_right" else None)
    out = n.disable("agent")
    assert released == ["arm_left", "arm_right"]
    assert out["arms"] == {"arm_left": {"enabled": False}, "arm_right": {"enabled": False, "error": "lease gone"}}
    assert out["arm_error"] == "arm_right: lease gone"


# -- relative and fingertip targets; waiting for a move ---------------------------------------------------------------

OFF = [-0.2026, 0.0, 0.0]          # the OpenArm's TCP in end_link (the wrist centre behind the fingertips)


def _geometry_now(R, tips):
    """A /geometry reply: end_link (the fingertips' centre) at ``tips`` with rotation R; the TCP at OFF from it."""
    from robot_utils.nodes.agent_interface.node import _R_quat
    q = _R_quat(R).tolist()
    tcp = (np.asarray(tips) + R @ OFF).tolist()
    return {"tcp": {"arm": {"pos": tcp, "quat": q}, "offset_in_end_link": OFF},
            "fingertips": {"center": {"arm": {"pos": list(tips), "quat": q}}}}


def test_delta_and_fingertip_targets_resolve_to_the_tcp(nav):
    from robot_utils.nodes.agent_interface.node import _quat_R, _rpy
    n, f = nav()
    R = _rpy(0.0, 0.6, 0.3)                           # the gripper pitched down 0.6 rad, turned 0.3
    tips = [0.45, 0.10, -0.20]
    f.arm_call = lambda m, path, body=None, timeout=5.0, lease=False, client=None, arm=None: _geometry_now(R, tips)
    n._arm_call = f.arm_call
    # arm-frame delta: the TCP moves by it, orientation kept
    tcp, t = n._resolve_target({"pos": [0, 0, 0.05]}, None, "tcp", "arm_left")
    tcp_now = np.asarray(tips) + R @ OFF
    assert np.allclose(tcp["pos"], tcp_now + [0, 0, 0.05], atol=1e-5) and np.allclose(_quat_R(tcp["quat"]), R, atol=1e-5)
    assert np.allclose(t["from_measured"]["pos"], tcp_now, atol=1e-5)
    # tool-frame delta: 3 cm along the approach axis
    tcp, _ = n._resolve_target({"pos": [0.03, 0, 0], "frame": "tool"}, None, "tcp", "arm_left")
    assert np.allclose(tcp["pos"], tcp_now + R @ [0.03, 0, 0], atol=1e-5)
    # a turn about the fingertips keeps the fingertips where they are; the TCP swings around them
    tcp, t = n._resolve_target({"pos": [0, 0, 0], "rpy": [0, 0, 0.4]}, None, "fingertips", "arm_left")
    R2 = _rpy(0, 0, 0.4) @ R
    assert np.allclose(t["fingertips"]["pos"], tips, atol=1e-5)
    assert np.allclose(tcp["pos"], np.asarray(tips) + R2 @ OFF, atol=1e-5)
    # an absolute fingertip pose: the TCP 0.2026 m behind it along the approach axis
    tcp, _ = n._resolve_target(None, {"pos": [0.5, 0.0, -0.1], "rpy": [0, 0, 0]}, "fingertips", "arm_left")
    assert np.allclose(tcp["pos"], [0.5 - 0.2026, 0.0, -0.1], atol=1e-5)


def test_servo_takes_exactly_one_target():
    from pydantic import ValidationError
    from robot_utils.nodes.agent_interface.server import ArmServoIn
    ArmServoIn(delta={"pos": [0, 0, 0.05]})
    ArmServoIn(pose={"pos": [0.3, 0, 0], "rpy": [0, 0, 0]}, point="fingertips")
    for bad in ({}, {"delta": {"pos": [0, 0, 0.05]}, "name": "ready"}, {"name": "ready", "point": "fingertips"},
                {"delta": {"pos": [0, 0, 0.05], "frame": "world"}}):
        with pytest.raises(ValidationError):
            ArmServoIn(**bad)


def test_wait_returns_when_the_move_ends(nav):
    n, f = nav()
    phases = iter(["executing", "executing", "settling", "reached"])
    n._arm_call = lambda m, path, body=None, timeout=5.0, lease=False, client=None, arm=None: \
        {"state": "holding", "motion": {"phase": next(phases), "reason": None}, "gripper": {"gap_mm": 0}}
    out = n.arm_wait("agent", 5.0, "arm_right")
    assert out["done"] and out["motion"]["phase"] == "reached" and out["state"] == "holding"
    n._arm_call = lambda *a, **k: {"state": "holding", "motion": {"phase": "executing"}}
    out = n.arm_wait("agent", 0.3)
    assert not out["done"] and out["waited_s"] >= 0.3
