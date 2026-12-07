"""The OpenArm on hardware (robots/openarm/hw/, robots/openarm/README.md "Running the real arm"), with fakes only:
nothing here opens a bus. The hardware files (IDs, motor models, the safe gains, SocketCAN channels, the per-arm
URDF's limits), the arm node's gates (hardware_type: the OpenArm with its file, mirrored arms and sim-only robots
refused), its config in an OpenArm process (N = 7, the one safe profile, torque limits from the motor models), the
HardwareBus on can_arm_l through a fake motorbridge (SocketCAN, synchronous reads, the feedback position source, the
mapping check), the CLI building that bus, the read-only joint watcher, and the reBot's profiles unchanged."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_utils import robots
from robot_utils.robots.arm_types import hw_config, joint_limits

ROOT = Path(__file__).resolve().parents[1]
SAFE_KP = [12.0, 12.0, 12.0, 12.0, 18.0, 18.0, 18.0]
SAFE_KD = [2.75, 2.5, 0.7, 0.4, 0.7, 0.6, 0.5]   # Anvil's homing kd (the reBot's 8 / 2 chattered)
GRAVITY = {"left": [0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8],   # Anvil's (the owner, 2026-12-04; robots/openarm/README.md)
           "right": [0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8]}
MODELS = ["8009", "8009", "4340", "4340", "4310", "4310", "4310", "4310"]


def _env() -> dict:
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "rebot_ctl"),
                                                         os.environ.get("PYTHONPATH", "")])}


def run_py(code: str) -> dict:
    """Run ``code`` in a fresh interpreter (its arm type fixes N at import) and return the JSON it prints last."""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_env())
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# -- the hardware files --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("side,channel", [("left", "can_arm_l"), ("right", "can_arm_r")])
def test_hw_files_ids_models_gains_channel_urdf(side, channel):
    from reBotArm_control_py.actuator.rebotarm import load_cfg
    arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
    assert arm.hw == f"robot_utils:robots/openarm/hw/openarm_v2_{side}.yaml"
    path = hw_config(arm.hw)
    cfg = load_cfg(path)
    raw = yaml.safe_load(open(path).read())
    assert cfg["channel"] == channel and not cfg["serial_by_id"] and not channel.startswith("/dev/")
    assert cfg["groups"] == {"arm": {"joints": [f"joint{i}" for i in range(1, 8)]}, "gripper": {"joints": ["gripper"]}}
    js = cfg["joints"]
    assert [j.name for j in js] == [f"joint{i}" for i in range(1, 8)] + ["gripper"]
    assert [j.motor_id for j in js] == list(range(0x01, 0x09))
    assert [j.feedback_id for j in js] == list(range(0x11, 0x19))
    assert [j.model for j in js] == MODELS and {j.vendor for j in js} == {"damiao"}
    assert [j.kp for j in js[:7]] == SAFE_KP and [j.kd for j in js[:7]] == SAFE_KD
    # the gripper: kp the reBot safe profile's x (17.50 / 8)^2, as robots/grippers.py scales the soft one; kd Anvil's
    # homing 0.1 (the scaled 4.78 buzzed on the real gripper)
    scale = (0.100 / 2.858 / 2 / 0.008) ** 2
    assert js[7].kp == pytest.approx(0.5 * scale, abs=0.005) and js[7].kd == 0.1
    assert raw["gravity_compensation"]["tau_scale"] == GRAVITY[side]
    assert raw["position_source"] == "feedback" and raw["verify_mapping"] is True
    # the URDF is the arm's own (the profile's component file), made absolute for RebotArm
    assert Path(cfg["urdf_path"]).is_absolute() and Path(cfg["urdf_path"]) == Path(arm.urdf_path())


def test_hw_files_model_strings_are_motorbridges():
    """Every model string is in our mapping table, and that table is motorbridge's (its Damiao source, when the
    submodule is checked out)."""
    from robot_utils.nodes.arm.config import MOTOR_MAPPING, MOTOR_TORQUE
    assert set(MODELS) <= set(MOTOR_MAPPING) and set(MODELS) <= set(MOTOR_TORQUE)
    src = ROOT / "motorbridge_2ec" / "motor_vendors" / "damiao" / "src" / "motor.rs"
    if not src.is_file():
        pytest.skip("motorbridge_2ec not checked out")
    import re
    text = src.read_text()
    table = {m: (float(p), float(v), float(t)) for m, p, v, t in re.findall(
        r'model: "([^"]+)",\s*pmax: ([\d.]+),\s*vmax: ([\d.]+),\s*tmax: ([\d.]+)', text)}
    for m, want in MOTOR_MAPPING.items():
        assert table[m] == want, m


def test_hw_setpoint_limits_are_the_per_arm_urdfs():
    """RebotArm (built, not connected: no bus) takes its setpoint limits from the per-arm URDF: J1 Enactic's window,
    J6 Anvil's per side."""
    from reBotArm_control_py.actuator import RebotArm
    for side, j1 in (("left", (-3.4907, 1.3963)), ("right", (-1.3963, 3.4907))):
        arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
        ra = RebotArm(hw_config(arm.hw))
        want = joint_limits(arm.urdf_path(), arm.joints)
        assert {k: ra.setpoint_limits[k] for k in want} == want
        assert ra.setpoint_limits["joint1"] == j1
        assert [j.name for j in ra._all_joints][-1] == "gripper" and ra.arm.num_joints == 7
        assert ra._ctrl_map == {} and not ra._connected        # nothing opened


# -- the gates -----------------------------------------------------------------------------------------------------

def test_hardware_type_gates():
    import dataclasses

    from robot_utils.nodes.arm.__main__ import hardware_type
    oa = robots.load("openarm_bimanual")
    assert not oa.sim_only
    left = oa.arm("arm_left")
    t = hardware_type(oa, left, left.arm_type(), sim=False)
    assert t.hw_yaml == hw_config(left.hw, "soft") and t.dof == 7                # soft, production, the default
    assert t.hw_profiles == {"safe": hw_config(left.hw), "soft": hw_config(left.hw, "soft")}
    assert hardware_type(oa, left, left.arm_type(), sim=True).hw_yaml is None     # the sim: the type's own gains
    with pytest.raises(ValueError, match="no hardware file"):
        nohw = dataclasses.replace(left, hw=None)
        hardware_type(oa, nohw, nohw.arm_type(), sim=False)
    with pytest.raises(ValueError, match="sim only"):
        mir = dataclasses.replace(left, mirror=True)
        hardware_type(oa, mir, left.arm_type(), sim=False)
    rb = robots.load("rebot_bimanual")                                           # sim only, mirrored right arm
    with pytest.raises(ValueError, match="sim only"):
        hardware_type(rb, rb.arm("arm_left"), None, sim=False)
    r = robots.load("rebot")
    assert hardware_type(r, r.arm("arm"), None, sim=False) is None              # the reBot: rebot_ctl's files


def test_rebot_profiles_unchanged():
    """In a reBot process (no arm type): rebot_ctl's two files, soft by default, gains and limits from them, and the
    bus reads the output encoders without the mapping check (its files have neither key)."""
    from reBotArm_control_py.actuator.rebotarm import load_cfg

    from robot_utils.nodes.arm import config as C
    from robot_utils.nodes.arm.bus import HardwareBus
    assert C.ARM_TYPE is None and C.N == 6 and C.HW_YAML is None
    assert C.PROFILES == {"soft": "rebotarm_dm_soft.yaml", "safe": "rebotarm_dm_safe.yaml"}
    assert C.DEFAULT_PROFILE == "soft"
    safe = C.load_profile("safe")
    assert safe.kp.tolist() == [12.0, 12.0, 12.0, 18.0, 18.0, 18.0] and (safe.g_kp, safe.g_kd) == (0.5, 1.0)
    assert safe.tau_scale.tolist() == [1.0, 1.0, 1.0, 0.84, 0.84, 1.0]
    tau, g = C.motor_torque_limits()
    assert tau.tolist() == [27.0, 27.0, 27.0, 7.0, 7.0, 7.0] and g == 7.0
    assert [j.model for j in load_cfg(C.PROFILES["soft"])["joints"]] == ["4340P"] * 3 + ["4310"] * 4
    fake = SimpleNamespace(setpoint_limits={}, _all_joints=[SimpleNamespace(name=n) for n in
                                                            [f"joint{i}" for i in range(1, 7)] + ["gripper"]])
    b = HardwareBus(C.PROFILES["soft"], arm=fake)
    assert b.position_source == "output" and not b.verify_mapping and b.pipelined


# -- an OpenArm arm node process: config, the bus on can_arm_l through a fake motorbridge ----------------------------

FAKE_MB = r"""
import json, os, sys, types
import numpy as np
from types import SimpleNamespace
from robot_utils import robots
from robot_utils.robots.arm_types import ENV, hw_config
from robot_utils.nodes.arm.__main__ import hardware_type
prof = robots.load('openarm_bimanual')
arm = prof.arm('arm_left')
t = hardware_type(prof, arm, arm.arm_type(), sim=False)
os.environ[ENV] = json.dumps(t.public())

MAPPING = {'8009': (12.5, 45.0, 54.0), '4340': (12.5, 10.0, 28.0), '4310': (12.5, 30.0, 10.0)}
LOG = []

class FakeMotor:
    def __init__(self, ctrl, mid, fid, model):
        self.ctrl, self.mid, self.model = ctrl, mid, model
        self.state, self.t_state, self.seq = None, None, 0
        self.reg = {}
        self.regs = {9: 2000, 21: MAPPING[model][0], 22: MAPPING[model][1], 23: MAPPING[model][2]}
        if mid == BAD_MID:
            self.regs[22] = 99.0
    def _answer(self):
        import time
        self.state = SimpleNamespace(pos=0.01 * self.mid, vel=0.0, torq=0.0, status_code=0, t_mos=30.0, t_rotor=31.0)
        self.t_state, self.seq = time.monotonic(), self.seq + 1
    def request_feedback(self): LOG.append(('refresh', self.mid)); self.ctrl.pending.append(self._answer)
    def get_state(self): return self.state
    def get_state_with_age(self):
        import time
        return None if self.state is None else (self.state, time.monotonic() - self.t_state, self.seq)
    def get_register_u32(self, rid, timeout_ms=1000): LOG.append(('read', self.mid, rid)); return int(self.regs[rid])
    def get_register_f32(self, rid, timeout_ms=1000): LOG.append(('read', self.mid, rid)); return float(self.regs[rid])
    def request_register(self, rid): raise AssertionError('no register reads with the feedback source')
    def get_cached_register_f32(self, rid, fresh_only=True): raise AssertionError('no xout')
    def send_mit(self, *a): LOG.append(('mit', self.mid)); self.ctrl.pending.append(self._answer)
    def enable(self): LOG.append(('enable', self.mid))
    def disable(self): LOG.append(('disable', self.mid))
    def close(self): pass

class FakeController:
    made = []
    def __init__(self, channel='can0'):
        FakeController.made.append(('socketcan', channel)); self.pending = []; self.motors = []
    @classmethod
    def from_dm_serial(cls, port, baud=921600):
        raise AssertionError('the OpenArm is on SocketCAN, not the serial bridge')
    def add_damiao_motor(self, mid, fid, model):
        assert model in MAPPING, model
        LOG.append(('add', mid, fid, model)); m = FakeMotor(self, mid, fid, model); self.motors.append(m); return m
    def poll_feedback_once(self):
        p, self.pending = self.pending, []
        for f in p: f()
    def disable_all(self): LOG.append(('disable_all',))
    def shutdown(self): pass
    def close(self): pass

from reBotArm_control_py.actuator import rebotarm as rb
rb.Controller = FakeController
from robot_utils.nodes.arm import config as C
from robot_utils.nodes.arm.__main__ import hardware_factory
"""


def test_openarm_process_config_and_bus_on_can_arm_l():
    out = run_py(FAKE_MB.replace("BAD_MID", "None") + r"""
from robot_utils.nodes.arm.bus import HardwareBus, ReadLate
factory = hardware_factory(C.PROFILES[C.DEFAULT_PROFILE], None)
bus = factory()
p = C.load_profile('safe')
ps = C.load_profile('soft')
soft = {"kp": ps.kp.tolist(), "kd": ps.kd.tolist(), "g": [ps.g_kp, ps.g_kd], "tau_scale": ps.tau_scale.tolist()}
tau, g_tau = C.motor_torque_limits()
before = list(LOG)
bus.connect()
LOG.append(('connected',))
r = None
for _ in range(3):
    try:
        r = bus.read()
    except ReadLate:
        pass
z = np.zeros(7)
bus.send(z, z, z, z, z, 0.0, 0.0, 0.0, 0.0, 0.0)
r2 = bus.read()
print(json.dumps({"N": C.N, "profiles": list(C.PROFILES), "default": C.DEFAULT_PROFILE, "file_is_hw": C.PROFILES['soft'] == t.hw_yaml,
    "kp": p.kp.tolist(), "kd": p.kd.tolist(), "g": [p.g_kp, p.g_kd], "tau_scale": p.tau_scale.tolist(), "soft": soft,
    "tau": tau.tolist(), "g_tau": g_tau, "func": factory.func.__name__, "made": FakeController.made,
    "before": before, "log": LOG, "pipelined": bus.pipelined, "source": bus.position_source,
    "names": bus.names, "q": r.q.tolist(), "q_mot": r.q_mot.tolist(), "g_q": r.g_q, "q2": r2.q.tolist(),
    "gap_max": C.GAP_MAX, "limits_j1": list(bus.setpoint_limits['joint1'])}))
""")
    assert out["N"] == 7 and out["profiles"] == ["safe", "soft"] and out["default"] == "soft" and out["file_is_hw"]
    assert out["kp"] == SAFE_KP and out["kd"] == SAFE_KD and out["g"] == [2.39, 0.1] and out["tau_scale"] == GRAVITY["left"]
    # soft (production, 2026-12-01): J1-J4 kp 40 kd 3.0 (Anvil's teleop kd), J5-J7 as safe, the gripper 4.78 / 0.04
    assert out["soft"] == {"kp": [40.0] * 4 + SAFE_KP[4:], "kd": [3.0] * 4 + SAFE_KD[4:], "g": [4.78, 0.04],
                           "tau_scale": GRAVITY["left"]}
    assert out["tau"] == [40.0, 40.0, 27.0, 27.0, 7.0, 7.0, 7.0] and out["g_tau"] == 7.0
    assert out["func"] == "HardwareBus" and out["before"] == []               # building it touches nothing
    assert out["made"] == [["socketcan", "can_arm_l"]]                             # SocketCAN can_arm_l, one controller
    log = [tuple(x) for x in out["log"]]
    adds = [x for x in log if x[0] == "add"]
    assert adds == [("add", i, i + 0x10, m) for i, m in zip(range(1, 9), MODELS)]
    connect = log[:log.index(("connected",))]
    assert {x[2] for x in connect if x[0] == "read"} == {9, 21, 22, 23}       # watchdog, mapping: reads only
    assert not [x for x in connect if x[0] in ("enable", "mit")]              # connect never enables
    assert out["pipelined"] is False and out["source"] == "feedback"
    assert out["names"] == [f"joint{i}" for i in range(1, 8)] + ["gripper"]
    assert out["q"] == pytest.approx([0.01 * i for i in range(1, 8)]) and out["q"] == out["q_mot"]
    assert out["g_q"] == pytest.approx(0.08) and out["q2"] == pytest.approx(out["q"])
    assert out["gap_max"] == pytest.approx(0.095)
    assert out["limits_j1"] == [-3.4907, 1.3963]


def test_openarm_bus_refuses_a_wrong_motor_mapping():
    out = run_py(FAKE_MB.replace("BAD_MID", "3") + r"""
from robot_utils.nodes.arm.bus import BusError
bus = hardware_factory(C.PROFILES['safe'], None)()
try:
    bus.connect(); err = None
except BusError as e:
    err = str(e)
print(json.dumps({"err": err, "closed": bus.arm._ctrl_map == {}}))
""")
    assert "joint3: PMAX/VMAX/TMAX 12.5/99/28, model '4340' maps 12.5/10/28" in out["err"] and out["closed"]


def test_arm_node_cli_builds_the_openarm_hardware_bus_on_can_arm_l():
    """``python -m robot_utils.nodes.arm --name arm_left --robot openarm_bimanual`` builds the HardwareBus factory for
    the left arm's file on can_arm_l with the soft profile, the default (the node itself is stubbed: nothing runs);
    ``--profile safe`` its safe file; an unknown profile and a mirrored or sim-only arm are refused."""
    code = r"""
import json, sys, types
from robot_utils.nodes.arm import __main__ as M
class Stop(Exception): pass
class Stub:
    def __init__(self, factory, **kw):
        raise Stop(json.dumps({"func": factory.func.__name__, "args": [str(a) for a in factory.args],
                               "kw": factory.keywords, "profile": kw["profile"], "urdf": kw["urdf"]}))
# the control-process node stubbed without importing it (its import would fix N before main() sets the arm type)
fake = types.ModuleType("robot_utils.nodes.arm.proc_node")
fake.ProcNode = Stub
sys.modules["robot_utils.nodes.arm.proc_node"] = fake
sys.argv = ["arm"] + sys.argv[1:]
try:
    M.main()
except Stop as e:
    print(str(e))
"""
    r = subprocess.run([sys.executable, "-c", code, "--name", "arm_left", "--robot", "openarm_bimanual"],
                       capture_output=True, text=True, env=_env())
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    left = robots.load("openarm_bimanual").arm("arm_left")
    assert out["func"] == "HardwareBus" and out["args"] == [hw_config(left.hw, "soft")] and out["kw"] == {"channel": None}
    assert out["profile"] == "soft" and out["urdf"] == left.urdf_path()
    r = subprocess.run([sys.executable, "-c", code, "--name", "arm_left", "--robot", "openarm_bimanual",
                        "--profile", "safe"], capture_output=True, text=True, env=_env())
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["args"] == [hw_config(left.hw)] and out["profile"] == "safe"
    r = subprocess.run([sys.executable, "-c", code, "--name", "arm_right", "--robot", "rebot_bimanual"],
                       capture_output=True, text=True, env=_env())
    assert r.returncode == 2 and "sim only" in r.stderr


# -- the bus's feedback source and synchronous reads (N-agnostic: the reBot's 6 joints and fakes here) ------------

from test_arm_feedback_refresh import ALL, NAMES, NONE, Clock, FakeArm, Wire  # noqa: E402

from robot_utils.nodes.arm import bus as busmod  # noqa: E402
from robot_utils.nodes.arm.bus import HardwareBus, ReadLate, ReadMiss  # noqa: E402


class SleepClock(Clock):
    def sleep(self, dt):
        self.t += dt


class FbWire(Wire):
    """The feedback frames carry 0.2 rad (the output encoder 0.1): which one a reading used shows."""

    def poll(self):
        super().poll()
        for m in self.motors.values():
            if m.state is not None:
                m.state = (SimpleNamespace(**{**vars(m.state[0]), "pos": 0.2}), m.state[1])


@pytest.fixture
def sclock(monkeypatch):
    c = SleepClock()
    monkeypatch.setattr(busmod, "time", c)
    return c


def make(clock, source, pipelined):
    wire = FbWire(clock)
    b = HardwareBus("unused.yaml", arm=FakeArm(wire), position_source=source, verify_mapping=False,
                    pipelined=pipelined)
    b.connect()
    return b, wire


def tick(b, wire, send=True):
    wire.clock.t += 0.01
    wire.sent.clear()
    r = b.read()
    frames = SimpleNamespace(xout=wire.per_motor("xout"), refresh=wire.per_motor("refresh"),
                             in_flight=list(wire.pending))
    if send:
        z = np.zeros(6)
        b.send(z, z, z, z, z, 0.0, 0.0, 0.0, 0.0, 0.0)
    return r, frames


def test_feedback_source_synchronous_reads_need_no_requests_with_mit_frames(sclock):
    b, wire = make(sclock, "feedback", pipelined=False)
    r, f = tick(b, wire)                       # first read: refresh everyone, wait for the answers (same read)
    assert f.refresh == ALL and f.xout == NONE and not f.in_flight
    assert r.q.tolist() == [0.2] * 6 and r.g_q == 0.2 and r.q.tolist() == r.q_mot.tolist()
    assert r.t_meas == r.t_meas_mot
    for _ in range(20):
        r, f = tick(b, wire)
        assert f.refresh == NONE and f.xout == NONE   # the MIT frames' answers are the reading
        assert not f.in_flight                       # nothing left in flight
    assert b.refresh.fallbacks == {}
    tick(b, wire, send=False)                         # motors off (from this tick's send on)
    for _ in range(3):                                # refreshed and answered within the read
        r, f = tick(b, wire, send=False)
        assert f.refresh == ALL and not f.in_flight
    assert b.reply_latency is not None and b.reply_latency < busmod.SYNC_WAIT_S


def test_feedback_source_stale_frame_is_late_then_missed(sclock):
    b, wire = make(sclock, "feedback", pipelined=False)
    for _ in range(3):
        tick(b, wire)
    wire.unanswered = {"joint4"}                       # the last MIT frame to joint4 goes unanswered
    sclock.t += 0.01
    with pytest.raises(ReadLate) as e:
        b.read()
    assert e.value.missing == ["joint4"]
    sclock.t += 0.01
    with pytest.raises(ReadMiss) as e:
        b.read()
    assert e.value.missing == ["joint4"]


def test_output_source_synchronous_reads_collect_within_the_read(sclock):
    b, wire = make(sclock, "output", pipelined=False)
    for _ in range(10):
        r, f = tick(b, wire)
        assert f.xout == ALL and not f.in_flight and r.q.tolist() == [0.1] * 6 and r.q_mot.tolist() == [0.2] * 6
    assert b.reply_latency < busmod.SYNC_WAIT_S        # answered within the read, not a tick later
    assert b.refresh.fallbacks == {}


def test_pipelined_is_found_from_the_channel(sclock):
    for chan, want in (("can0", False), ("/dev/ttyACM0", True)):
        wire = FbWire(sclock)
        arm = FakeArm(wire)
        arm._channel = chan
        b = HardwareBus("unused.yaml", arm=arm)
        b.connect()
        assert b.pipelined is want and b.position_source == "output"


# -- the read-only joint watcher -----------------------------------------------------------------------------------

def test_watch_joints_sends_refreshes_only():
    from robot_utils.robots.openarm import watch_joints as W
    sent = []

    class M:
        def __init__(self, mid):
            self.mid = mid

        def request_feedback(self):
            sent.append(("refresh", self.mid))

        def get_state(self):
            return SimpleNamespace(pos=0.01 * self.mid, status_code=0)

        def enable(self):
            sent.append(("enable", self.mid))

        def write_register_f32(self, *a):
            sent.append(("write", self.mid))

        def close(self):
            pass

    class C:
        def add_damiao_motor(self, mid, fid, model):
            return M(mid)

        def poll_feedback_once(self):
            pass

        def shutdown(self):
            sent.append(("shutdown",))

        def disable_all(self):
            sent.append(("disable_all",))

    ctrl = W.ReadOnlyController(C())
    cfg, limits = W.load("left")
    motors = {j["name"]: ctrl.add_damiao_motor(j["motor_id"], j["feedback_id"], j["model"]) for j in cfg["joints"]}
    states = W.sample(ctrl, motors, wait_s=0.0)
    text = W.line("left", states, {}, limits, 0.035)
    assert set(sent) == {("refresh", i) for i in range(1, 9)} and "joint7" in text and "gap" in text
    for bad in (lambda: motors["joint1"].enable(), lambda: motors["joint1"].write_register_f32(21, 1.0),
                lambda: ctrl.shutdown(), lambda: ctrl.disable_all(), lambda: motors["joint2"].send_mit(0, 0, 0, 0, 0)):
        with pytest.raises(PermissionError):
            bad()
    assert set(sent) == {("refresh", i) for i in range(1, 9)}
    assert math.isclose(states["joint3"].pos, 0.03)


def test_admin_config_file_is_per_arm_type(tmp_path):
    """The reBot reads ~/.config/robot_utils/arm.yaml (6-joint poses); another arm type its own arm_<type>.yaml, so a
    reBot file never reaches (or fails) an OpenArm node."""
    import json
    import os
    import subprocess
    import sys
    code = "from robot_utils.nodes.arm import config as C; print(C.config_path().name)"
    env = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path))
    env.pop("ROBOT_UTILS_ARM_TYPE", None)
    from robot_utils.robots.arm_types import ENV, load
    env.pop(ENV, None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "arm.yaml"
    env[ENV] = json.dumps(load("openarm_v2").public())
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "arm_openarm_v2.yaml"


def test_openarm_named_poses_ready_and_home():
    """arm_type.yaml's named poses reach the arm node's settings (a fresh process: config.py fixes N on import): home
    (zero) and ready (the elbow at exactly pi/2), both inside the URDF's limits; the admin file still adds to them."""
    code = """
import json, os
from robot_utils.robots import arm_types as A
os.environ[A.ENV] = json.dumps(A.load("openarm_v2").public())
from pathlib import Path
from robot_utils.nodes.arm import config as C
s = C.load_settings(Path("/nonexistent/arm.yaml"))
print(json.dumps({k: v.tolist() for k, v in s.named_poses.items()}))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    poses = json.loads(out.stdout.strip().splitlines()[-1])
    assert poses["home"] == [0.0] * 7
    assert np.allclose(poses["ready"], [0, 0, 0, math.pi / 2, 0, 0, 0], atol=1e-15)
    for side in ("left", "right"):
        arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
        lim = joint_limits(arm.urdf_path(), arm.joints)
        for q, j in zip(poses["ready"], arm.joints):
            assert lim[j][0] < q < lim[j][1], (side, j, q, lim[j])
