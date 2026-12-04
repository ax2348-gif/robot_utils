"""The gravity feedforward scale per joint (nodes/arm/config.py gravity_scale; docs/arm.md "Gravity"): a hardware file's
``gravity_compensation.tau_scale`` as one number or one per joint, validated; the OpenArm files' measured vectors
(2026-12-03, robots/openarm/README.md) in every profile of each arm; the arm node sending g(q) x scale per joint."""
import dataclasses
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml

from helpers import Clock
from robot_utils.nodes.arm import config as C
from robot_utils.nodes.arm.bus import SimBus
from robot_utils.nodes.arm.node import DT, FIELDS, ArmNode
from robot_utils.nodes.common.locks import LockStore

ROOT = Path(__file__).resolve().parents[1]
OPENARM = {"left": [0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8],      # Anvil's legacy teleop scales (the owner, 2026-12-04)
           "right": [0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8]}
Q0 = (0.0, -0.6, -0.9, 0.0, 0.5, 0.0)


# -- parsing -------------------------------------------------------------------------------------------------------

def test_scalar_vector_and_absent():
    assert C.gravity_scale(None, 7).tolist() == [1.0] * 7
    assert C.gravity_scale(0.85, 7).tolist() == [0.85] * 7
    assert C.gravity_scale(1, 6).tolist() == [1.0] * 6
    assert C.gravity_scale(OPENARM["left"], 7).tolist() == OPENARM["left"]
    assert C.gravity_scale((1.0, 0.9), 2).tolist() == [1.0, 0.9]


@pytest.mark.parametrize("bad", [[0.9] * 6, [0.9] * 8, [], "0.9", True, [0.9, True], [0.9, None], [0.9, float("nan")],
                                 [0.9, -0.1], 1.6, [0.9, float("inf")], {"j1": 0.9}])
def test_bad_scales_refused(bad):
    with pytest.raises(ValueError, match="tau_scale"):
        C.gravity_scale(bad, 7 if isinstance(bad, list) and len(bad) != 2 else 2)


def test_rebot_profiles_and_a_scalar_file_load(tmp_path, monkeypatch):
    """The reBot's files (per-joint lists) load unchanged; a file with one number gives it on every joint; a wrong
    length is refused with the file named."""
    from reBotArm_control_py.actuator.rebotarm import _resolve_hw_cfg_path
    assert C.ARM_TYPE is None
    for name in ("soft", "safe"):
        assert C.load_profile(name).tau_scale.tolist() == [1.0, 1.0, 1.0, 0.84, 0.84, 1.0]
    raw = yaml.safe_load(_resolve_hw_cfg_path(C.PROFILES["soft"]).read_text())
    for value, want in ((0.9, [0.9] * 6), (None, [1.0] * 6)):
        raw["gravity_compensation"]["tau_scale"] = value
        f = tmp_path / f"scalar_{value}.yaml"
        f.write_text(yaml.safe_dump(raw))
        monkeypatch.setitem(C.PROFILES, "x", str(f))
        assert C.load_profile("x").tau_scale.tolist() == want
    raw["gravity_compensation"]["tau_scale"] = [0.9] * 7
    f.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f.name):
        C.load_profile("x")


# -- the OpenArm files ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
def test_openarm_files_carry_anvils_vector_in_every_profile(side):
    from robot_utils import robots
    from robot_utils.robots.arm_types import hw_config, hw_profile_names
    arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
    profiles = hw_profile_names(arm.hw)
    assert profiles == ["safe", "soft"]
    for prof in profiles:
        raw = yaml.safe_load(open(hw_config(arm.hw, prof)).read())
        s = raw["gravity_compensation"]["tau_scale"]
        assert s == OPENARM[side], (prof, s)
        assert C.gravity_scale(s, 7).tolist() == OPENARM[side]
        assert max(s) <= 1.0 and min(s) >= 0.8                      # never over-compensating


def _env() -> dict:
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "rebot_ctl"),
                                                         os.environ.get("PYTHONPATH", "")])}


@pytest.mark.parametrize("side", ["left", "right"])
def test_openarm_process_profiles_use_the_vector(side):
    """In an OpenArm hardware process (N = 7, its file's profiles) both profiles carry the arm's vector."""
    code = f"""
import json, os
from robot_utils import robots
from robot_utils.robots.arm_types import ENV
from robot_utils.nodes.arm.__main__ import hardware_type
prof = robots.load('openarm_bimanual')
arm = prof.arm('arm_{side}')
os.environ[ENV] = json.dumps(hardware_type(prof, arm, arm.arm_type(), sim=False).public())
from robot_utils.nodes.arm import config as C
print(json.dumps({{"N": C.N, "p": {{n: C.load_profile(n).public()["tau_scale"] for n in C.PROFILES}}}}))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_env())
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["N"] == 7 and out["p"] == {"safe": OPENARM[side], "soft": OPENARM[side]}


# -- the node ------------------------------------------------------------------------------------------------------

def test_node_sends_gravity_times_the_scale_per_joint(tmp_path):
    """Floating and servoing, the feedforward the node sends is g(q) x tau_scale joint by joint (a distinct scale on
    every joint, so a mixed-up or averaged scale shows)."""
    from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg
    clock = Clock()
    sims = []

    def factory():
        b = SimBus(Q0, clock=clock, limits=joint_limits(load_cfg(C.PROFILES["soft"])))
        sims.append(b)
        return b

    n = ArmNode(factory, locks=LockStore(tmp_path / "locks"), clock=clock)

    def step(k=1):
        for _ in range(k):
            clock.t += DT
            n.step()
    step()
    scale = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.1])
    n.profile = dataclasses.replace(n.profile, tau_scale=scale)
    tok, _ = n.acquire("test")
    th = threading.Thread(target=n.enable, args=(tok,))
    th.start()
    for _ in range(2000):
        if not th.is_alive():
            break
        step()
        th.join(0.001)
    th.join(1)
    step(20)
    sim = sims[-1]

    def check():
        step()
        row = dict(zip(FIELDS, n.hub.recent(1, "tick")[0]))
        q = np.array([row[f"j{i}_q"] for i in range(1, 7)])
        tau_g = np.array([row[f"j{i}_tau_g"] for i in range(1, 7)])
        g = n.kin.gravity(q)
        assert np.all(np.abs(g[1:3]) > 0.1)                       # a pose where gravity loads the shoulder / elbow
        np.testing.assert_allclose(tau_g, g * scale, atol=1e-9)
        np.testing.assert_allclose(sim.cmd[4], g * scale, atol=1e-9)
    check()                                                      # floating
    assert n.track_cmd(tok, n.kin.fk(sim.q))["ok"]
    step(20)
    assert n.servo
    check()                                                      # servoing (the reBot's files: no stiction boost)
