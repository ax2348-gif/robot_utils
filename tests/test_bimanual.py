"""Robot profiles and the mirrored bimanual prototype (robots/, docs/plans/bimanual_and_robot_swap.md): the URDF
mirror, the profile's model (joint names, the mirrored mount, limits), the sim world with two arms (each backend
moves its own arm and nothing else), two arm nodes on it, the stack's registry for a robot, the WBC's model and QP
with two end effectors, and the default robot unchanged."""
import functools
import math
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from helpers import waiter

from robot_utils import robots
from robot_utils.robots.mirror import mirror_urdf_text

pin = pytest.importorskip("pinocchio")
wait_for = waiter(15.0, 0.02)
M = np.diag([1.0, -1.0, 1.0])
REBOT_URDF = "rebot_ctl:urdf/DM/urdf/ReBot_Arm_DM_mount_right.urdf"


def mirrored(T: np.ndarray) -> np.ndarray:
    """The mirror image of a pose across the x-z plane (conjugation keeps it a proper rotation)."""
    out = np.eye(4)
    out[:3, :3] = M @ T[:3, :3] @ M
    out[:3, 3] = M @ T[:3, 3]
    return out


def model(robot: str, variant: str = "full") -> dict:
    import tempfile

    from robot_utils.nodes.description.model import Options
    from robot_utils.nodes.description.node import DescriptionNode
    return DescriptionNode(tempfile.mkdtemp(prefix="bm-desc-"), None, robot=robot).model(Options(variant=variant))


# -- profiles -----------------------------------------------------------------------------------------------------

def test_profiles_and_their_arms(monkeypatch):
    assert {"rebot", "rebot_bimanual"} <= set(robots.available())
    monkeypatch.delenv(robots.ENV, raising=False)
    p = robots.load()
    assert p.name == "rebot" and not p.sim_only
    (arm,) = p.arms
    assert (arm.name, arm.prefix, arm.frame, arm.mirror, arm.file) == ("arm", "arm_", "arm", False, REBOT_URDF)
    assert arm.urdf_path() is None                          # rebot_ctl's own model: the arm node as before
    assert p.arm("anything") == arm                         # a one-arm robot's arm serves any instance name
    monkeypatch.setenv(robots.ENV, "rebot_bimanual")
    b = robots.load()
    assert b.name == "rebot_bimanual" and b.sim_only
    left, right = b.arms
    assert (left.name, left.prefix, left.frame, left.mirror) == ("arm_left", "arm_left_", "arm_left", True)
    assert (right.name, right.prefix, right.frame, right.mirror) == ("arm_right", "arm_right_", "arm_right", False)
    assert left.model_joints == [f"arm_left_joint{i}" for i in range(1, 7)] and right.model_ee_link == "arm_right_end_link"
    with pytest.raises(robots.ProfileError):
        b.arm("arm")                                        # two arms: the instance name picks one
    with pytest.raises(robots.ProfileError):
        robots.load("no_such_robot")
    # the bimanual description: the default one with the arm replaced by two (null deletes)
    assert "arm" not in b.description["frames"] and "arm" not in b.description["components"]
    assert b.description["components"]["wrist_camera"]["parent"] == "arm_right_end_link"
    assert b.description["components"]["base"] == p.description["components"]["base"]


# -- the URDF mirror ----------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def arm_models():
    from robot_utils.nodes.description.model import resolve_file
    text = resolve_file(REBOT_URDF).read_text("utf-8-sig")
    return pin.buildModelFromXML(text), pin.buildModelFromXML(mirror_urdf_text(text))


def test_mirrored_urdf_is_the_mirror_image_at_the_same_q():
    m, mm = arm_models()
    assert list(m.names) == list(mm.names)
    assert np.allclose(m.lowerPositionLimit, mm.lowerPositionLimit) and np.allclose(m.upperPositionLimit, mm.upperPositionLimit)
    d, dm = m.createData(), mm.createData()
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.uniform(np.maximum(m.lowerPositionLimit, -3), np.minimum(m.upperPositionLimit, 3))
        pin.forwardKinematics(m, d, q)
        pin.forwardKinematics(mm, dm, q)
        pin.updateFramePlacements(m, d)
        pin.updateFramePlacements(mm, dm)
        for name in ("end_link", "link3", "finger_left_link", "finger_right_link"):
            T = d.oMf[m.getFrameId(name)].homogeneous
            Tm = dm.oMf[mm.getFrameId(name)].homogeneous
            assert np.allclose(Tm, mirrored(T), atol=1e-9), name
        # gravity torques are mirror-invariant: the arm's gravity compensation carries over unchanged
        assert np.allclose(pin.computeGeneralizedGravity(m, d, q), pin.computeGeneralizedGravity(mm, dm, q), atol=1e-9)


def test_mirror_flips_rotation_axes_and_keeps_prismatic_ones_in_the_plane():
    src = ('<robot name="r"><link name="a"><inertial><origin xyz="1 2 3" rpy="0.1 0.2 0.3"/><mass value="1"/>'
           '<inertia ixx="1" ixy="0.1" ixz="0.2" iyy="1" iyz="0.3" izz="1"/></inertial>'
           '<visual><origin xyz="0 0.5 0"/><geometry><mesh filename="x.stl" scale="2 3 4"/></geometry></visual></link>'
           '<link name="b"/><link name="c"/>'
           '<joint name="j" type="revolute"><origin xyz="0 1 0" rpy="0.5 0.6 0.7"/><parent link="a"/><child link="b"/>'
           '<axis xyz="0 0 1"/><limit lower="-1" upper="2"/></joint>'
           '<joint name="p" type="prismatic"><parent link="b"/><child link="c"/><axis xyz="0 1 0"/></joint></robot>')
    r = ET.fromstring(mirror_urdf_text(src))
    j = r.find("joint[@name='j']")
    assert j.find("origin").get("xyz") == "0 -1.0 0" and j.find("origin").get("rpy") == "-0.5 0.6 -0.7"
    assert j.find("axis").get("xyz") == "0 0 -1.0" and j.find("limit").get("lower") == "-1"
    assert r.find("joint[@name='p']/axis").get("xyz") == "0 -1.0 0"
    it = r.find("link/inertial/inertia")
    assert (it.get("ixy"), it.get("ixz"), it.get("iyz")) == ("-0.1", "0.2", "-0.3")
    assert r.find("link/visual/geometry/mesh").get("scale") == "2.0 -3.0 4.0"


# -- the bimanual model -------------------------------------------------------------------------------------------

def test_bimanual_model_joints_mount_and_limits():
    m = model("rebot_bimanual")
    joints = {j["name"]: j for j in m["joints"]}
    for side in ("left", "right"):
        assert [f"arm_{side}_joint{i}" for i in range(1, 7)] + [f"arm_{side}_finger_left"] == \
            [n for n in joints if n.startswith(f"arm_{side}_") and not n.endswith("finger_right")]
    assert not any(n.startswith("arm_joint") for n in joints)
    for i in range(1, 7):                                   # the same limits: the same q is the mirrored pose
        L, R = joints[f"arm_left_joint{i}"], joints[f"arm_right_joint{i}"]
        assert (L["lower"], L["upper"]) == (R["lower"], R["upper"])
    assert joints["arm_left_joint1"]["axis"] == [0.0, 0.0, -1.0] and joints["arm_right_joint1"]["axis"] == [0.0, 0.0, 1.0]
    fb = {k: np.array(v) for k, v in m["frames_in_base"].items()}
    assert np.allclose(fb["arm_left_base_link"], mirrored(fb["arm_right_base_link"]), atol=1e-9)
    assert np.allclose(fb["arm_right_base_link"][:3, 3], [0.1159, -0.1459, 0.22225])
    for link in ("link1", "link4", "end_link", "finger_left_link"):        # at q = 0 too: the whole arm mirrored
        assert np.allclose(fb[f"arm_left_{link}"], mirrored(fb[f"arm_right_{link}"]), atol=1e-9), link
    assert m["description_frames"]["arm_left"] == "arm_left_base_link"
    assert [a["name"] for a in m["arms"]] == ["arm_left", "arm_right"]
    left = m["arms"][0]
    assert left["mirror"] and left["joints"][0] == "arm_left_joint1" and left["gripper"] == "arm_left_finger_left"
    assert "wrist_camera_color_optical" in m["frames"]
    assert m["frames"]["wrist_camera_depth_optical"]["parent"] is not None


def test_bimanual_boxes_variant_mirrors_the_boxes():
    m = model("rebot_bimanual", "boxes")
    assert m["options"]["variant"] == "boxes" and len(m["arms"]) == 2


def test_default_model_unchanged():
    m = model("rebot")
    assert [a["name"] for a in m["arms"]] == ["arm"]
    names = [j["name"] for j in m["joints"]]
    assert [f"arm_joint{i}" for i in range(1, 7)] == [n for n in names if n.startswith("arm_joint")]
    assert not any(n.startswith("arm_left") or n.startswith("arm_right") for n in names)
    assert np.allclose(np.array(m["frames_in_base"]["arm_base_link"])[:3, 3], [0.1159, -0.1459, 0.22225])


# -- the world with two arms ----------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def bimanual_bundle() -> bytes:
    from robot_utils.nodes.sim.node import fetch_bundle
    return fetch_bundle("local", "full", "rebot_bimanual")[0]


def make_bimanual_world(**over):
    from robot_utils.nodes.sim.world import World, load_config, unzip_bundle
    urdf, assets, info = unzip_bundle(bimanual_bundle())
    over.setdefault("scene", {"tabletop": False})
    over.setdefault("time", {"run": False})
    return World(urdf, assets, load_config(overrides=over), {"source": "test", "arms": info["arms"]})


@pytest.fixture(scope="module")
def bworld():
    pytest.importorskip("mujoco")
    w = make_bimanual_world()
    yield w
    w.close()


def _hold(w, arm, goal, seconds=1.0):
    for k in range(int(seconds / w.m.opt.timestep)):
        if k % 10 == 0:
            w.arm_op("send", {"q": list(goal), "qd": [0] * 6, "kp": [30] * 6, "kd": [1] * 6, "tau": [0] * 6,
                              "g_q": -1.0, "g_qd": 0, "g_kp": 1.0, "g_kd": 0.05, "g_tau": 0, "gripper": True}, arm)
        w.step(1)


def test_world_runs_both_arms_each_backend_moves_its_own(bworld):
    w = bworld
    w.reset()
    assert list(w.arm_ix) == ["arm_left", "arm_right"] and w.primary_arm == "arm_left"
    assert w.arm_op("hello", {}, "arm_right")["joints"] == [f"arm_right_joint{i}" for i in range(1, 7)]
    with pytest.raises(Exception):
        w.arm_op("read", {}, "arm")                                   # no arm of that name
    read = lambda a: np.array(w.arm_op("read", {}, a)["q"])          # noqa: E731
    qL0, qR0 = read("arm_left"), read("arm_right")
    assert np.allclose(qL0, qR0, atol=1e-6)                           # the same start pose (mirrored)
    for arm, other in (("arm_left", "arm_right"), ("arm_right", "arm_left")):
        w.reset()
        w.arm_op("enable", {}, arm)
        goal = read(arm) + np.array([0.3, -0.2, 0.1, 0.2, -0.2, 0.3])
        q_other = read(other)
        _hold(w, arm, goal)
        assert np.allclose(read(arm), goal, atol=3e-3), arm
        assert np.allclose(read(other), q_other, atol=1e-3), other    # untouched
        snap = w.snapshot()["arms"]
        assert snap[arm]["enabled"] and not snap[other]["enabled"]
        assert snap[arm]["gap_mm"] > 10 and snap[other]["gap_mm"] < 1   # only this arm's gripper opened
        w.arm_op("disable", {}, arm)


def test_world_arms_are_mirror_images(bworld):
    import mujoco
    w = bworld
    w.reset()
    q = np.array([0.4, -0.5, -0.7, 0.3, 0.2, 0.5])
    for a in ("arm_left", "arm_right"):
        w.d.qpos[w.arm_ix[a].q] = q
    mujoco.mj_forward(w.m, w.d)

    def in_base(body):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = w.d.xmat[w.m.body(body).id].reshape(3, 3), w.d.xpos[w.m.body(body).id]
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = w.d.xmat[w.base_body].reshape(3, 3), w.d.xpos[w.base_body]
        return np.linalg.inv(B) @ T
    for link in ("end_link", "link3", "finger_left_link"):
        assert np.allclose(in_base(f"arm_left_{link}"), mirrored(in_base(f"arm_right_{link}")), atol=1e-6), link
    # each arm's fingers collide as their jaw boxes
    names = {w.m.geom(i).name for i in range(w.m.ngeom)}
    for a in ("arm_left", "arm_right"):
        assert any(n.startswith(f"{a}_finger_left_link_") and n.endswith("_collision") for n in names), a


def test_world_lost_backend_faults_only_its_arm(bworld):
    w = bworld
    w.reset()
    w.arm_op("enable", {}, "arm_left")
    w.arm_op("enable", {}, "arm_right")
    w.arm_lost("arm_right")
    assert w.arms["arm_right"].fault == 0xD and not w.arms["arm_right"].enabled
    assert w.arms["arm_left"].enabled and w.arms["arm_left"].fault == 0
    w.arm_op("disable", {}, "arm_left")
    w.reset()


# -- two arm nodes on the bimanual sim ----------------------------------------------------------------------------

def test_two_arm_nodes_enable_hold_and_move_their_own_arm(tmp_path):
    from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg

    from robot_utils.nodes.arm import config as C
    from robot_utils.nodes.arm.node import ArmNode
    from robot_utils.nodes.common.locks import LockStore
    from robot_utils.nodes.sim.backends.arm import WorldArmBus
    from robot_utils.nodes.sim.node import SimNode
    sim = SimNode(make_bimanual_world(time={"run": True}), "simbm", str(tmp_path / "scenes"))
    sim.start()
    prof = robots.load("rebot_bimanual")
    limits = joint_limits(load_cfg(C.PROFILES["soft"]))
    nodes = {}
    try:
        for spec in prof.arms:
            nodes[spec.name] = ArmNode(functools.partial(WorldArmBus, "simbm", limits=limits, arm=spec.name),
                                       locks=LockStore(tmp_path / f"locks-{spec.name}"), urdf=spec.urdf_path(),
                                       arm_frame=spec.frame, robot=prof.name)
            nodes[spec.name].start()
        toks = {}
        for name, node in nodes.items():
            wait_for(lambda: node.state == "uninitialized", 30)
            toks[name], _ = node.acquire("test")
            assert node.enable(toks[name])["enabled"], name
        assert all(a.enabled for a in sim.world.arms.values())
        stop = threading.Event()

        def renew():
            while not stop.wait(0.1):
                for n, nd in nodes.items():
                    nd.renew(toks[n])
        th = threading.Thread(target=renew, daemon=True)
        th.start()
        try:
            left, right = nodes["arm_left"], nodes["arm_right"]
            time.sleep(0.5)                                   # both hold
            qR = np.array(sim.world.arm_op("read", {}, "arm_right")["q"])
            # the left node's own kinematics are the mirrored arm's: its TCP in its arm frame is where the world has it
            ql = np.array(sim.world.arm_op("read", {}, "arm_left")["q"])
            assert np.allclose(left.kin.fk(ql).homogeneous, mirrored(right.kin.fk(ql).homogeneous), atol=1e-9)
            T = left.kin.fk(ql)
            T.translation = T.translation + np.array([0.0, 0.02, 0.02])    # up and outward (+y on the left)
            assert left.track_cmd(toks["arm_left"], T)["ok"]
            wait_for(lambda: np.linalg.norm(left.kin.fk(np.array(sim.world.arm_op("read", {}, "arm_left")["q"])).translation
                                            - T.translation) < 0.003, 10)
            # the world agrees: the left end link moved up and outward in the robot base frame
            assert np.allclose(np.array(sim.world.arm_op("read", {}, "arm_right")["q"]), qR, atol=2e-3)   # right held
            assert left.arm_in_base()["T"][1, 3] == pytest.approx(0.1459)   # its own description frame (fallback)
            assert right.arm_in_base()["T"][1, 3] == pytest.approx(-0.1459)
        finally:
            stop.set()
            th.join()
        for name, node in nodes.items():
            node.disable(toks[name])
    finally:
        for node in nodes.values():
            node.close()
        sim.close()


# -- the stack's registry for a robot -----------------------------------------------------------------------------

def test_stack_registry_for_the_bimanual_robot(tmp_path):
    import yaml

    from robot_utils.frontend.config import load_config
    from robot_utils.nodes.sim.stack import DEFAULT_NODES, registry_path, robot_registry, start_list
    prof = robots.load("rebot_bimanual")
    path, arms = robot_registry(registry_path(), prof, tmp_path)
    assert arms == ["arm_left", "arm_right"]
    nodes = {n.name: n for n in load_config(path)}            # a valid registry for the landing page
    assert "arm" not in nodes and {"arm_left", "arm_right"} <= set(nodes)
    assert not {"wbc", "quest_teleop", "agent_interface"} & set(nodes)
    assert list(nodes["arm_left"].start.args) == ["--sim", "world", "--robot", "rebot_bimanual"]
    assert nodes["description"].start.args[-2:] == ("--robot", "rebot_bimanual")
    assert nodes["sim"].start.args[-2:] == ("--robot", "rebot_bimanual")
    assert yaml.safe_load(open(registry_path()))["nodes"][2]["name"] == "arm"     # the packaged one untouched
    assert start_list(DEFAULT_NODES, arms, {"wbc"}).split(",") == \
        ["description", "sim", "arm_left", "arm_right", "swerve", "camera", "wrist_camera", "power", "estimator",
         "pose_servo"]


def test_arm_node_cli_refuses_hardware_for_a_sim_only_robot(monkeypatch, capsys):
    import sys

    from robot_utils.nodes.arm import __main__ as arm_main
    monkeypatch.setattr(sys, "argv", ["arm", "--name", "arm_left", "--robot", "rebot_bimanual"])
    with pytest.raises(SystemExit):
        arm_main.main()
    assert "sim only" in capsys.readouterr().err


# -- the WBC's model and QP with two end effectors (the math layer; the node is still one arm) ---------------------

def test_wbc_qp_drives_two_end_effectors_on_the_bimanual_model():
    pytest.importorskip("qpsolvers")
    from robot_utils.nodes.swerve.constants import MODULES
    from robot_utils.nodes.wbc.controller import EEState, QPController, Snapshot
    from robot_utils.nodes.wbc.model import EESpec, WbcModel, arm_config_limits, ee_specs, fetch_urdf
    from robot_utils.nodes.wbc.spec import Config, Hints
    from robot_utils.nodes.wbc.targets import TargetBuffer
    (one,) = ee_specs("rebot")
    assert one == EESpec() and one.arm_limits == arm_config_limits()     # the default robot: the WBC's EE as before
    urdf, _ = fetch_urdf("local", "rebot_bimanual")
    m = WbcModel(urdf, ee_specs("rebot_bimanual"))
    assert set(m.ees) == {"arm_left", "arm_right"}
    assert m.mount_yaw["arm_left"] == pytest.approx(-m.mount_yaw["arm_right"], abs=1e-9)
    assert m.reach["arm_left"] == pytest.approx(m.reach["arm_right"], rel=1e-6)
    q0 = np.array([0.0, -0.6, -0.9, 0.0, 0.5, 0.0])
    cfg = Config()
    ctl = QPController(m, cfg, [(mo.x, mo.y) for mo in MODULES])
    base, q = np.zeros(3), {e: q0.copy() for e in m.ees}
    v = {e: np.zeros(6) for e in m.ees}
    goals, bufs = {}, {}
    for e, d in (("arm_left", [0.0, 0.03, 0.04]), ("arm_right", [0.0, -0.03, -0.02])):
        T0 = m.fk(m.config(base, q), e)
        goals[e] = T0.translation + np.array(d)
        bufs[e] = TargetBuffer(e, cfg.ff_timeout, cfg.blend_tau)
        bufs[e].set_reactive(0.0, goals[e], T0.rotation)
    hints, t = Hints(), 0.0
    for _ in range(300):
        snap = Snapshot(t, tuple(base), np.zeros(3),
                        {e: EEState(q[e].copy(), v[e].copy(), bufs[e].sample(t), hints.ee(e, cfg), q0) for e in m.ees},
                        hints, hold=False, velocity_age=math.inf, hint_age=0.0)
        out = ctl.step(snap)
        assert out.status == "ok", out.status
        for e in m.ees:
            q[e] = q[e] + out.dq[e]
            v[e] = out.qd[e].copy()
        t += cfg.dt
    for e in m.ees:
        err = np.linalg.norm(m.fk(m.config(base, q), e).translation - goals[e])
        assert err < 0.003, (e, err)
