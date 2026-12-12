"""Arm node settings: gain profiles (rebot_ctl's hardware yaml files), gripper geometry, speed
limits and named poses.

Gain profiles are rebot_ctl hardware files: ``soft`` (production) = rebotarm_dm_soft.yaml,
``safe`` (debug, low stiffness) = rebotarm_dm_safe.yaml. A profile supplies the MIT gains and the
gravity ``tau_scale``; the bus, joints and limits are the same in both.

Named poses and limits: packaged defaults below, overridden by ``~/.config/robot_utils/arm.yaml``
(``$XDG_CONFIG_HOME``; another arm type: ``arm_<type>.yaml``, e.g. ``arm_openarm_v2.yaml``) if present, an admin
file::

    named_poses:          # joint degrees, joint1..joint6
      home: [0, 0, 0, 0, 0, 0]
      ready: [0, -40, -60, 0, 30, 0]
    home_via: [ready]     # optional: poses `home` passes through, in order
    named_trajectories:   # optional: fixed paths that start only near their `from` pose (POST /servo {trajectory})
      tuck: {from: ready, via: [retract_fold, retract_drop], to: home, start_tol_deg: 7}
    joint_vel_max: [2, 2, 2, 6, 6, 6]   # rad/s, hard caps of the step limit
    gripper:              # the contact detector of the squeeze limit (GripperContact; defaults shown)
      stall_vel: 0.5      # rad/s motor
      stall_ms: 30
      contact_err_mm: 0.5
      release_mm: 1.0
      approach_mm: 3.0
      forget_mm: 10.0
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

# The arm type of this process (robots/arm_types.py: the arm node's __main__ sets it in the environment before
# importing the rest; None = the reBot, rebot_ctl's config): another type gives N, the gains and the limits below.
from ...robots.arm_types import current as _current_type
from .ripple import Ripple
from .stiction import Stiction
ARM_TYPE = _current_type()

N = 6 if ARM_TYPE is None else int(ARM_TYPE["dof"])   # arm joints (the gripper is separate); defined here only:
                                                        # bus, kin, the node, ... import it
PROFILES = {"soft": "rebotarm_dm_soft.yaml", "safe": "rebotarm_dm_safe.yaml"}
DEFAULT_PROFILE = "soft"
# Another arm type on hardware (the OpenArm): its arm's hardware file (robots/arm_types.py hw_config; the arm node's
# __main__ puts it in the type) names its motor models; its gain profiles are ``safe`` (the file's own gains) and its
# ``profiles:`` block's (``soft``, production: the default when present), each a resolved file. A simulated arm of
# another type has no file: its type's gains under any profile name (load_profile).
HW_YAML = None if ARM_TYPE is None else ARM_TYPE.get("hw_yaml")
if HW_YAML:
    PROFILES = dict(ARM_TYPE.get("hw_profiles") or {"safe": HW_YAML})
    DEFAULT_PROFILE = "soft" if "soft" in PROFILES else "safe"

# Gripper: module 1, 16 teeth pinion (pitch radius 8 mm) driving both racks.
PITCH_RADIUS = 0.008                 # m
GRIPPER_OPEN_RAD = -3.1              # fully open (calibrated on the robot; 0 = closed)
DEFAULT_MAX_FORCE = 50.0             # N squeeze
HARD_MAX_FORCE = 120.0               # N
if ARM_TYPE is not None and ARM_TYPE.get("gripper_spec"):     # another arm type's gripper (robots/grippers.py)
    _g = ARM_TYPE["gripper_spec"]
    PITCH_RADIUS, GRIPPER_OPEN_RAD = float(_g["pitch_radius"]), float(_g["open_rad"])
    DEFAULT_MAX_FORCE, HARD_MAX_FORCE = float(_g["default_max_force"]), float(_g["hard_max_force"])
GAP_PER_RAD = 2 * PITCH_RADIUS       # m of jaw gap per rad
GAP_MAX = -GRIPPER_OPEN_RAD * GAP_PER_RAD   # 49.6 mm (the reBot's)
FF_OPEN_MARGIN = 0.005               # m: the force-limit feedforward is off this close to fully open
                                     # (the position command is pulled back instead)

# Damiao motor torque at the output shaft (N m): the peak (datasheet) and TMAX, the MIT frame's torque mapping range
# (motorbridge's model table, motor_vendors/damiao/src/motor.rs: what a frame's tau_ff and the feedback can encode).
# A motor delivers at most min(peak, TMAX). Which model each joint is comes from the gain profile's hardware file.
# DM8009 (the OpenArm's J1-J2): 40 N m peak (the OpenArm URDFs' effort), TMAX 54.
MOTOR_TORQUE = {"4340P": {"peak": 27.0, "tmax": 28.0}, "4340": {"peak": 27.0, "tmax": 28.0},
                "4310": {"peak": 7.0, "tmax": 10.0}, "4310P": {"peak": 7.0, "tmax": 10.0},
                "8009": {"peak": 40.0, "tmax": 54.0}}
# The MIT frame's mapping ranges (PMAX rad, VMAX rad/s, TMAX N m) per model: motorbridge's table (motorbridge_2ec
# motor_vendors/damiao/src/motor.rs DAMIAO_MODELS). A motor's own registers (21-23) must hold the same, or every frame
# is scaled wrongly: HardwareBus checks them on connect when the hardware file says verify_mapping.
MOTOR_MAPPING = {"4310": (12.5, 30.0, 10.0), "4310P": (12.5, 50.0, 10.0), "4340": (12.5, 10.0, 28.0),
                 "4340P": (12.5, 10.0, 28.0), "8009": (12.5, 45.0, 54.0)}


def _model_torque_limits(file: str) -> tuple:
    """min(datasheet peak, TMAX) of each joint's motor model as the hardware file names it."""
    from reBotArm_control_py.actuator.rebotarm import load_cfg
    joints = {j.name: j for j in load_cfg(file)["joints"]}

    def lim(name):
        mt = MOTOR_TORQUE[str(joints[name].model)]
        return min(mt["peak"], mt["tmax"])
    return np.array([lim(f"joint{i}") for i in range(1, N + 1)]), lim("gripper")


def motor_torque_limits(profile: str = DEFAULT_PROFILE) -> tuple:
    """(arm joints' torque limits (N,), the gripper motor's) in N m at the output: min(datasheet peak, TMAX) of each
    joint's motor model as the profile's hardware file names it (rebotarm_dm_*.yaml ``model``); another arm type:
    its own (robots/arm_types.py), and on hardware no more than its hardware file's motor models allow."""
    if ARM_TYPE is not None:
        tau, g_tau = np.array(ARM_TYPE["torque_max"], float), float(ARM_TYPE["gripper_torque_max"])
        if HW_YAML:
            m_tau, m_g = _model_torque_limits(HW_YAML)
            tau, g_tau = np.minimum(tau, m_tau), min(g_tau, m_g)
        return tau, g_tau
    return _model_torque_limits(PROFILES[profile])


def gap_to_rad(gap_m: float) -> float:
    return -float(gap_m) / GAP_PER_RAD


def rad_to_gap(q: float) -> float:
    return -float(q) * GAP_PER_RAD


def force_of_torque(tau: float) -> float:
    """Squeeze force (N) for a closing torque (Nm): one pinion drives both jaws."""
    return float(tau) / (2 * PITCH_RADIUS)


def torque_of_force(f: float) -> float:
    return float(f) * 2 * PITCH_RADIUS


@dataclass
class Profile:
    name: str
    file: str
    kp: np.ndarray
    kd: np.ndarray
    g_kp: float
    g_kd: float
    tau_scale: np.ndarray
    stiction: Optional["Stiction"] = None      # the stiction boost (stiction.py; the file's ``stiction:``), or none
    ripple: Optional["Ripple"] = None          # the angle-locked ripple compensation (ripple.py; ``ripple:``), or none

    def public(self) -> dict:
        return {"name": self.name, "file": self.file, "kp": self.kp.tolist(), "kd": self.kd.tolist(),
                "gripper": {"kp": self.g_kp, "kd": self.g_kd}, "tau_scale": self.tau_scale.tolist(),
                "stiction": None if self.stiction is None else self.stiction.public(),
                "ripple": None if self.ripple is None else self.ripple.public()}


def load_profile(name: str) -> Profile:
    if ARM_TYPE is not None and not HW_YAML:      # another arm type, simulated: its gains (one profile for every name)
        t = ARM_TYPE
        return Profile(name, f"arm type {t['name']}", np.array(t["kp"], float), np.array(t["kd"], float),
                       float(t["g_kp"]), float(t["g_kd"]), np.array(t["tau_scale"], float),
                       Stiction.from_config(t.get("stiction"), N), Ripple.from_config(t.get("ripple"), N))
    if name not in PROFILES:
        raise ValueError(f"unknown gain profile {name!r} (one of {', '.join(PROFILES)})")
    from reBotArm_control_py.actuator.rebotarm import _resolve_hw_cfg_path, load_cfg
    file = PROFILES[name]
    cfg = load_cfg(file)
    joints = {j.name: j for j in cfg["joints"]}
    arm = [joints[f"joint{i}"] for i in range(1, N + 1)]
    raw = yaml.safe_load(_resolve_hw_cfg_path(file).read_text()) or {}
    scale = gravity_scale((raw.get("gravity_compensation") or {}).get("tau_scale"), N, file)
    return Profile(name, file, np.array([j.kp for j in arm], float), np.array([j.kd for j in arm], float),
                   float(joints["gripper"].kp), float(joints["gripper"].kd), scale,
                   Stiction.from_config(raw.get("stiction"), N), Ripple.from_config(raw.get("ripple"), N))


TAU_SCALE_MAX = 1.5      # a gravity scale above this is a typo, not a calibration


def gravity_scale(value, n: int = N, where: str = "gravity_compensation") -> np.ndarray:
    """A hardware file's ``gravity_compensation.tau_scale`` as one scale per joint (n,): absent = 1.0 (the model's
    torque); one number = every joint; a list = per joint, exactly n. Each finite, 0 to TAU_SCALE_MAX."""
    if value is None:
        return np.ones(n)
    if isinstance(value, bool) or (not isinstance(value, (int, float, list, tuple))):
        raise ValueError(f"{where}: tau_scale must be a number or {n} numbers, not {value!r}")
    if isinstance(value, (int, float)):
        value = [value] * n
    if len(value) != n or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise ValueError(f"{where}: tau_scale must be a number or {n} numbers, not {value!r}")
    s = np.array(value, float)
    if not np.all(np.isfinite(s)) or np.any(s < 0) or np.any(s > TAU_SCALE_MAX):
        raise ValueError(f"{where}: tau_scale must be finite, 0 to {TAU_SCALE_MAX}: {value!r}")
    return s


# the hard joint caps: the reBot's, or the arm type's
_HARD_VEL = np.array([2.0, 2.0, 2.0, 6.0, 6.0, 6.0] if ARM_TYPE is None else ARM_TYPE["joint_vel"], float)
_HARD_ACC = np.array([20.0, 20.0, 20.0, 60.0, 60.0, 60.0] if ARM_TYPE is None else ARM_TYPE["joint_acc"], float)
# the default soft acceleration caps: half the hard ones (the reBot), or the arm type's own (the OpenArm: the hard ones,
# so the arm node's acceleration limit does not hold back a profile the WBC already planned within the caps)
_SOFT_ACC = (np.array(ARM_TYPE["joint_acc_soft"], float) if ARM_TYPE is not None and ARM_TYPE.get("joint_acc_soft")
             else _HARD_ACC / 2)


@dataclass
class Limits:
    """Speed limits. ``hard`` are fixed (config); the lease holder may lower ``soft`` within them."""
    joint_vel: np.ndarray = field(default_factory=lambda: _HARD_VEL.copy())          # rad/s
    joint_acc: np.ndarray = field(default_factory=lambda: _SOFT_ACC.copy())          # rad/s²
    lin_vel: float = 0.15        # m/s   servo default
    lin_acc: float = 0.5         # m/s²
    ang_vel: float = 1.0         # rad/s
    ang_acc: float = 3.0         # rad/s²
    home_vel: float = 0.5        # rad/s, joint-space moves (home, named poses)

    def public(self) -> dict:
        return {"joint_vel": [round(float(v), 4) for v in self.joint_vel],
                "joint_acc": [round(float(v), 4) for v in self.joint_acc], "lin_vel": self.lin_vel,
                "lin_acc": self.lin_acc, "ang_vel": self.ang_vel, "ang_acc": self.ang_acc,
                "home_vel": self.home_vel}

    def copy(self) -> "Limits":
        return Limits(self.joint_vel.copy(), self.joint_acc.copy(), self.lin_vel, self.lin_acc, self.ang_vel,
                      self.ang_acc, self.home_vel)


HARD = Limits(joint_vel=_HARD_VEL.copy(), joint_acc=_HARD_ACC.copy(),
              lin_vel=0.5, lin_acc=2.0, ang_vel=3.0, ang_acc=10.0, home_vel=1.0)
DEFAULT_SOFT = Limits(joint_vel=HARD.joint_vel.copy())


@dataclass
class GripperContact:
    """The gripper's contact detector (gripper.py): the squeeze limit applies in contact only. Gap distances in m
    (16 mm of gap per rad of the motor). Defaults from the soft profile's gripper gains (kp 1.0 Nm/rad,
    kd 0.05 Nm s/rad; F = tau / 16 mm, so 1 mm of gap error is 0.0625 Nm = 3.9 N of squeeze):

    - ``stall_vel`` 0.5 rad/s (8 mm/s of gap): "the jaws are not moving". A free jaw with the goal past the limit's
      own error is driven by more than ``max_force`` worth of torque and reaches this in a few ms; its damping term
      kd x stall_vel is 0.025 Nm (1.6 N), negligible against the limit. A blocked jaw reads ~0.
    - ``stall_s`` 30 ms (3 ticks): the stall must last this long, so a command starting from rest (the reading can
      lag the command by up to 2 ticks) is not taken for a contact. It bounds the impact transient's duration.
    - ``contact_err`` 0.5 mm: the goal must be past the jaws by more than this as well (2 N at kp 1.0): a free
      jaw resting at its goal against friction is not a contact.
    - ``release`` 1 mm: hysteresis. Contact ends when the goal comes back within (limit error - 1 mm) of the jaws,
      i.e. the law alone would squeeze 3.9 N less than the limit; also how far the jaws may close past a remembered
      contact before it is forgotten (the object is gone).
    - ``approach`` 3 mm: closing back to within this of a remembered contact position is capped too (a re-grasp).
    - ``forget`` 10 mm: opening this far past the remembered contact forgets it.
    """
    stall_vel: float = 0.5        # rad/s, motor side
    stall_s: float = 0.03
    contact_err: float = 0.0005   # m of gap
    release: float = 0.001
    approach: float = 0.003
    forget: float = 0.010


def _packaged_poses() -> dict:
    """``home`` (all zero) and the arm type's own named poses (arm_type.yaml ``named_poses``, joint degrees); the
    admin file adds to or replaces them."""
    out = {"home": np.zeros(N)}
    for name, deg in ((ARM_TYPE or {}).get("named_poses") or {}).items():
        v = np.radians(np.asarray(deg, dtype=float))
        if v.shape != (N,) or not np.all(np.isfinite(v)):
            raise ValueError(f"arm type {ARM_TYPE['name']}: named pose {name!r} must be {N} joint angles in degrees")
        out[str(name)] = v
    return out


@dataclass
class NodeSettings:
    named_poses: dict = field(default_factory=_packaged_poses)   # rad
    home_via: list = field(default_factory=list)
    named_trajectories: dict = field(default_factory=dict)   # name -> {from, via, to, start_tol_deg} (trajectory_way)
    hard: Limits = field(default_factory=HARD.copy)
    # servo / home abort: output-side TCP error from the command beyond these for ABORT_HOLD_S
    abort_pos: float = 0.10            # m (soft gains track loosely; 30 mm tripped named-pose moves)
    abort_rot: float = math.radians(15)
    abort_hold_s: float = 0.1
    # m / rad, servo "reached": the arm type's `reach` (arm_type.yaml), else 2 mm / 1 deg
    reach_pos: float = field(default_factory=lambda: float(((ARM_TYPE or {}).get("reach") or {}).get("pos_mm", 2.0)) / 1000)
    reach_rot: float = field(default_factory=lambda: math.radians(float(((ARM_TYPE or {}).get("reach") or {}).get("rot_deg", 1.0))))
    reach_dwell_s: float = 0.2
    settle_timeout_s: float = 2.0
    # the internal joint channel (stream.py): ramp to a hold after this long without a fresh goal; a goal may lead
    # the measured pose by at most stream_max_lead (any joint)
    stream_stale_ms: float = 30.0
    stream_max_lead: float = math.radians(20.0)
    gripper: GripperContact = field(default_factory=GripperContact)
    # stall limits (docs/arm.md "Timing"): with the motors on, a reading this old faults (node.STALE_ON); the control
    # process silent this long faults the node (proc_node). The robot's values; --timing lenient (the sim world on
    # macOS, where scheduling stalls of 0.1-0.5 s happen under load) raises them, never on hardware.
    stale_on: float = 0.05
    ctl_heartbeat: float = 0.25
    timing: str = "strict"


LENIENT_TIMING = {"stale_on": 0.5, "ctl_heartbeat": 2.0}


def apply_timing(settings: "NodeSettings", mode: str, sim: bool, platform: str) -> "NodeSettings":
    """``--timing``: strict keeps the robot's stall limits; lenient raises them (a simulated arm only: ValueError on
    hardware); auto = lenient for a simulated arm on macOS. Changes ``settings`` in place and returns it."""
    if mode not in ("auto", "strict", "lenient"):
        raise ValueError(f"timing is auto, strict or lenient, not {mode!r}")
    lenient = mode == "lenient" or (mode == "auto" and sim and platform == "darwin")
    if lenient and not sim:
        raise ValueError("lenient timing is for a simulated arm only: the robot keeps its stall limits")
    if lenient:
        settings.stale_on, settings.ctl_heartbeat = LENIENT_TIMING["stale_on"], LENIENT_TIMING["ctl_heartbeat"]
    settings.timing = ("lenient (sim on macOS)" if mode == "auto" else "lenient") if lenient else "strict"
    return settings


def config_path() -> Path:
    """The admin file of this arm type: ``arm.yaml`` for the reBot, ``arm_<type>.yaml`` for another type (e.g.
    ``arm_openarm_v2.yaml``): its named poses and limits are per type (a reBot file has 6-joint poses)."""
    base = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    name = "arm.yaml" if ARM_TYPE is None else f"arm_{ARM_TYPE['name']}.yaml"
    return Path(base) / "robot_utils" / name


START_TOL_DEG = 7.0      # a named trajectory starts only with every joint within this of its `from` pose (default)


def _named_trajectories(s: NodeSettings, raw: dict, who: str) -> None:
    for name, spec in (raw or {}).items():
        spec = spec or {}
        frm, to = str(spec.get("from", "")), str(spec.get("to", ""))
        via = [str(n) for n in spec.get("via") or []]
        for n in [frm, *via, to]:
            if n not in s.named_poses:
                raise ValueError(f"{who}: named trajectory {name!r} names an unknown pose {n!r}")
        tol = float(spec.get("start_tol_deg", START_TOL_DEG))
        if not (0 < tol <= 30):
            raise ValueError(f"{who}: named trajectory {name!r}: start_tol_deg must be in (0, 30]")
        if str(name) in s.named_poses:
            raise ValueError(f"{who}: named trajectory {name!r} has the name of a named pose")
        s.named_trajectories[str(name)] = {"from": frm, "via": via, "to": to, "start_tol_deg": tol}


def trajectory_way(s: NodeSettings, name: str, q0) -> list:
    """The waypoints of the named trajectory ``name`` (its via poses, then its `to` pose), if the arm starts within
    its start tolerance of its `from` pose on every joint; ValueError (which joint, how far) otherwise."""
    spec = s.named_trajectories[name]
    off = np.degrees(np.abs(np.asarray(q0, float)[:N] - s.named_poses[spec["from"]]))
    j = int(np.argmax(off))
    if off[j] > spec["start_tol_deg"]:
        raise ValueError(f"{name} starts only at {spec['from']!r} (every joint within {spec['start_tol_deg']:g}°): "
                         f"joint{j + 1} is {off[j]:.1f}° away. Go to {spec['from']!r} first")
    return [s.named_poses[n] for n in spec["via"]] + [s.named_poses[spec["to"]]]


def arm_poses(s: NodeSettings, named_poses: Optional[dict], home_via, who: str,
              named_trajectories: Optional[dict] = None) -> NodeSettings:
    """The robot profile's poses of this arm (joint degrees) over the packaged ones, its home_via and its named
    trajectories (the admin file, read after, overrides them). Changes ``s`` in place and returns it."""
    for name, deg in (named_poses or {}).items():
        v = np.radians(np.asarray(deg, dtype=float))
        if v.shape != (N,) or not np.all(np.isfinite(v)):
            raise ValueError(f"{who}: named pose {name!r} must be {N} joint angles in degrees")
        s.named_poses[str(name)] = v
    if home_via is not None:
        s.home_via = [str(n) for n in home_via]
        for n in s.home_via:
            if n not in s.named_poses:
                raise ValueError(f"{who}: home_via names an unknown pose {n!r}")
    _named_trajectories(s, named_trajectories, who)
    return s


def load_settings(path: Optional[Path] = None, base: Optional[NodeSettings] = None) -> NodeSettings:
    """``base`` (default: the packaged settings) with the admin file over it."""
    s = base or NodeSettings()
    p = path or config_path()
    if not p.is_file():
        return s
    raw = yaml.safe_load(p.read_text()) or {}
    poses = raw.get("named_poses") or {}
    for name, deg in poses.items():
        v = np.radians(np.asarray(deg, dtype=float))
        if v.shape != (N,) or not np.all(np.isfinite(v)):
            raise ValueError(f"{p}: named pose {name!r} must be {N} joint angles in degrees")
        s.named_poses[str(name)] = v
    if "home_via" in raw:
        s.home_via = [str(n) for n in raw.get("home_via") or []]
    if "named_trajectories" in raw:
        s.named_trajectories = {}
        _named_trajectories(s, raw.get("named_trajectories"), str(p))
    for n in s.home_via:
        if n not in s.named_poses:
            raise ValueError(f"{p}: home_via names an unknown pose {n!r}")
    if "joint_vel_max" in raw:
        v = np.asarray(raw["joint_vel_max"], dtype=float)
        if v.shape != (N,) or np.any(v <= 0) or np.any(v > 20):
            raise ValueError(f"{p}: joint_vel_max must be {N} speeds in 0..20 rad/s")
        s.hard.joint_vel = v
    jc = raw.get("joint_channel") or {}
    if "stale_ms" in jc:
        v = float(jc["stale_ms"])
        if not 10.0 <= v <= 500.0:
            raise ValueError(f"{p}: joint_channel.stale_ms must be within 10..500")
        s.stream_stale_ms = v
    if "max_lead_deg" in jc:
        v = float(jc["max_lead_deg"])
        if not 0.5 <= v <= 45.0:
            raise ValueError(f"{p}: joint_channel.max_lead_deg must be within 0.5..45")
        s.stream_max_lead = math.radians(v)
    gr = raw.get("gripper") or {}
    for key, attr, lo, hi, scale in (("stall_vel", "stall_vel", 0.05, 5.0, 1.0),
                                     ("stall_ms", "stall_s", 10.0, 200.0, 1e-3),
                                     ("contact_err_mm", "contact_err", 0.0, 5.0, 1e-3),
                                     ("release_mm", "release", 0.0, 10.0, 1e-3),
                                     ("approach_mm", "approach", 0.0, 20.0, 1e-3),
                                     ("forget_mm", "forget", 0.0, GAP_MAX * 1000, 1e-3)):
        if key in gr:
            v = float(gr[key])
            if not lo <= v <= hi:
                raise ValueError(f"{p}: gripper.{key} must be within {lo:g}..{hi:g}")
            setattr(s.gripper, attr, v * scale)
    return s
