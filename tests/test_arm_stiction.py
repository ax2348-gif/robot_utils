"""The arm node's stiction boost (nodes/arm/stiction.py): joint space only; its config in the OpenArm hardware files;
and in the dynamic sim with Anvil's identified friction and the soft gains, slow commands that stalled at friction / kp
now track (2026-12-02: the hand stalled ~6 mm short of fine moves on the robot)."""
import numpy as np
import pytest

from robot_utils.nodes.arm.stiction import Stiction

S = Stiction(np.array([0.8, 0.4]), np.array([0.001, 0.001]), np.array([0.003, 0.003]), 0.02, 0.06)


def test_boost_only_when_still_and_past_the_error_band():
    z = np.zeros(2)
    assert np.allclose(S(np.array([0.0009, -0.0009]), z, z), 0)            # below e_on: nothing (no flip at rest)
    assert np.allclose(S(np.array([0.003, -0.01]), z, z), [0.8, -0.4])      # full past e_full, toward the command
    mid = S(np.array([0.002, 0.002]), z, z)
    assert 0 < mid[0] < 0.8 and 0 < mid[1] < 0.4                           # fading in between
    assert np.allclose(S(np.array([0.01, 0.01]), z, np.array([0.06, -0.1])), 0)   # moving: none
    part = S(np.array([0.01, 0.01]), z, np.array([0.04, 0.04]))
    assert 0 < part[0] < 0.8                                               # fading out with speed
    assert np.allclose(S(np.array([np.nan, 0.01]), z, z), [0, 0.4])        # never a NaN torque


def test_disabled_and_config_checks():
    s = Stiction.from_config({"torque": [0.5, 0.5], "enabled": False}, 2)
    assert np.allclose(s(np.array([0.1, 0.1]), np.zeros(2), np.zeros(2)), 0)
    assert Stiction.from_config(None, 2) is None
    assert np.allclose(Stiction.from_config({"torque": [1, 2]}, 2).e_on, 0.001)          # defaults, broadcast
    for bad in ({"torque": [1]}, {"torque": [1, -1]}, {"torque": [1, 1], "e_on": 0.003, "e_full": 0.001},
                {"torque": [1, 1], "v_still": 0.1, "v_off": 0.05}):
        with pytest.raises(ValueError):
            Stiction.from_config(bad, 2)


@pytest.mark.parametrize("side", ["left", "right"])
def test_openarm_hw_files_carry_the_boost_below_anvils_friction(side):
    """Every profile of the hardware file gets the block (hw_config keeps it); torque = 0.8 x Anvil's friction."""
    import re

    import yaml

    from robot_utils import robots
    from robot_utils.nodes.description.model import resolve_file
    from robot_utils.robots.arm_types import hw_config, hw_profile_names
    arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
    urdf = resolve_file("robot_utils:robots/openarm/anvil/openarm_v2_bimanual.urdf").read_text()
    fric = []
    for j in range(1, 8):
        m = re.search(rf'<joint name="{side}_joint_{j}" type="revolute">.*?friction="([^"]+)"', urdf, re.S)
        fric.append(float(m.group(1)))
    for prof in hw_profile_names(arm.hw):
        raw = yaml.safe_load(open(hw_config(arm.hw, prof)).read())
        s = Stiction.from_config(raw["stiction"], 7)
        assert s.enabled and np.allclose(s.torque, 0.8 * np.array(fric), atol=6e-4), (prof, s.torque, fric)
        assert np.all(s.torque < np.array(fric))                            # never drives a joint alone


# -- the dynamic sim -----------------------------------------------------------------------------------------------

ANVIL_LEFT = np.array([0.541, 0.541, 0.411, 1.09, 0.125, 0.126, 0.0968])
KP = np.array([40.0] * 4 + [18.0] * 3)                                      # the soft hardware profile
KD = np.array([3.0] * 4 + [0.7, 0.6, 0.5])
QD_STEP = np.array([0.011, 0.011, 0.0024, 0.0024, 0.0073, 0.0073, 0.0073])  # the robot's velocity readings' steps


@pytest.fixture(scope="module")
def world():
    pytest.importorskip("mujoco")
    from robot_utils import robots
    from robot_utils.nodes.sim.node import fetch_bundle
    from robot_utils.nodes.sim.world import World, load_config, unzip_bundle
    urdf, assets, info = unzip_bundle(fetch_bundle("local", "full", "openarm_bimanual")[0])
    dyn = {a: {"dynamic": {"coulomb": ANVIL_LEFT.tolist()}} for a in ("arm_left", "arm_right")}
    w = World(urdf, assets, load_config(overrides={"time": {"run": False}, "scene": {"tabletop": False},
                                                   "components": {"arm": {"fidelity": "dynamic"}, "arms": dyn}},
                                        robot=robots.load("openarm_bimanual").sim),
              {"source": "test", "arms": info["arms"]})
    yield w
    w.close()


def slow_ramp(w, boost):
    """The node's frames at 100 Hz (exact gravity: the sim's physics is the model's), a slow steady joint ramp
    (0.01 rad/s on the fastest joint, every joint) for 3 s, then 2 s still: (error p90 in the ramp, final error,
    boost torque's std at rest) per joint."""
    w.load_scene([])
    w.reset()
    for a in ("arm_left", "arm_right"):
        w.arm_op("enable", {}, a)
    ix, ixo = w.arm_ix["arm_left"], w.arm_ix["arm_right"]
    qo = w.d.qpos[ixo.q].copy()
    dirn = np.array([0.6, -0.5, 0.4, -0.8, 0.5, -0.4, 0.6]) / 0.8
    q0, log = w.d.qpos[ix.q].copy(), []
    for k in range(600):
        t = k * 0.01 - 1.0
        q, qd = w.d.qpos[ix.q].copy(), w.d.qvel[ix.v].copy()
        qc = q0 + dirn * 0.01 * min(max(t, 0.0), 3.0)
        tb = boost(qc, q, np.round(qd / QD_STEP) * QD_STEP) if boost else np.zeros(7)
        w.arm_op("send", {"q": qc.tolist(), "qd": (dirn * 0.01 if 0 < t < 3 else np.zeros(7)).tolist(),
                          "kp": KP.tolist(), "kd": KD.tolist(), "tau": (w.d.qfrc_bias[ix.v] + tb).tolist()}, "arm_left")
        w.arm_op("send", {"q": qo.tolist(), "qd": [0.0] * 7, "kp": KP.tolist(), "kd": KD.tolist(),
                          "tau": w.d.qfrc_bias[ixo.v].tolist()}, "arm_right")
        w.step(10)
        log.append((t, np.abs(qc - w.d.qpos[ix.q]), tb))
    t = np.array([r[0] for r in log])
    e = np.array([r[1] for r in log])
    tb = np.array([r[2] for r in log])
    return np.percentile(e[(t > 0.5) & (t < 3)], 90, axis=0), e[-1], tb[t > 4].std(axis=0)


def test_slow_commands_track_with_the_boost(world):
    from robot_utils.nodes.arm.stiction import Stiction
    import yaml

    from robot_utils import robots
    from robot_utils.nodes.description.model import resolve_file
    raw = yaml.safe_load(resolve_file(robots.load("openarm_bimanual").arm("arm_left").hw).read_text())["stiction"]
    ramp0, end0, _ = slow_ramp(world, None)
    ramp1, end1, chatter = slow_ramp(world, Stiction.from_config(raw, 7))
    print(f"\nslow ramp p90 without {np.round(ramp0, 4)}, with {np.round(ramp1, 4)}; final without {np.round(end0, 4)}, "
          f"with {np.round(end1, 4)}; boost std at rest {np.round(chatter, 3)}")
    assert ramp0[:4].max() > 0.009                         # without: the joints stall at friction / kp
    assert ramp1[:4].max() < 0.5 * ramp0[:4].max()         # with: well under half
    assert np.all(ramp1 < 0.0065) and np.all(end1 < 0.005)
    assert chatter.max() < 0.1                             # still at rest: no chatter
