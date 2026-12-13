"""The MuJoCo sim world: the robot model from the description node plus what URDF lacks (docs/sim.md).

``World`` owns one ``MjModel`` / ``MjData`` under a lock. It adds to the URDF: a free joint on
``base_link``, the floor, actuators (module servos, the arm's kinematic servo, the fingers), cameras,
lights and scene objects. Every physics step it first runs the per-component controllers:

- **base** (the decided hybrid): per module, the steer angle and wheel speed references follow the
  commanded SPARK setpoints within the robot's own limits (limits.py: the SPARKs' output range, ramp and
  current limits from swerve/constants.py); a stiff position servo (steer) and a velocity servo (wheel),
  each torque-capped at what the duty / current limits allow, make the wheels turn; wheel-floor friction moves the free chassis. A
  disabled drive coasts (no torque); a disabled steer holds its angle. Soft wheel contact is the
  modules' compliance.
- **arms** (one ``Arm`` per arm of the model: ``model_info["arms"]`` from the description's model.json, else the
  one arm ``arm``; each with its own backend socket, node.py, its own config ``components.arms.<name>`` over
  ``components.arm``, its own jaws, and with dynamic fidelity its own motors and gravity fit):
- **arm** (kinematic fidelity): the joint reference follows the MIT position setpoint within
  arm node's hard joint speed caps (a joint sent kp = 0 holds); a stiff servo plus a gravity / bias feedforward
  (``qfrc_bias`` as a joint torque, so the chassis carries the arm's weight) keeps the joints on it.
  The gripper's reference follows its goal at ``gripper_speed``; the fingers are force-capped.
- **arm** (dynamic fidelity, opt-in): each motor applies its MIT frame as joint torque (kp, kd, tau_ff as the node
  sends them, clamped at the robot config's torque limits; no gravity feedforward of the sim's own), the gripper
  motor likewise on the finger; off / disabled / watchdog: zero torque (``_arm_dynamic``).

Time: ``step(n)`` advances by hand (paused); ``run(rtf)`` locks the sim clock to the wall clock in a
thread. The world never touches a node: backends reach it through ``protocol`` sockets (node.py).
"""
from __future__ import annotations

import collections
import io
import logging
import math
import re
import threading
import time
import sys
import zipfile
from importlib import resources
from typing import Optional

import mujoco
import numpy as np
import yaml

log = logging.getLogger("sim.world")

GAP_PER_RAD = 0.016                  # m of jaw gap per rad of the gripper motor (arm/config.py: 2 x pitch radius)
GRIPPER_OPEN_RAD = -3.1              # fully open (arm/config.py); 0 = closed
FINGER_TRAVEL = 0.0285               # m, each finger (the arm URDF's finger_left limit)
# (the reBot gripper's; an arm of another gripper type has its own: World.gripper(name), robots/grippers.py)
ARM_JOINTS = [f"arm_joint{i}" for i in range(1, 7)]
# the arms when the model info names none (a bundle without `arms`, a World built directly): the one reBot arm `arm`
DEFAULT_ARMS = [{"name": "arm", "prefix": "arm_", "joints": ARM_JOINTS, "gripper": "arm_finger_left", "mirror": False}]
# dynamic arm: the bodies whose mass / centre of mass are fitted to the calibrated gravity (World._fit_arm_gravity), in
# the arm's URDF (each arm's prefixed: GRAVITY_FIT_BODIES is the one arm `arm`'s)
GRAVITY_FIT_LINKS = ["link2", "link3", "link4", "link5", "link6", "end_link"]
GRAVITY_FIT_BODIES = [f"arm_{n}" for n in GRAVITY_FIT_LINKS]
MODULE_JOINT = re.compile(r"^base_(\w+)_steer$")
ROBOT_CONTYPE, ROBOT_CONAFFINITY = 2, 1      # the robot never collides with itself
WORLD_CONTYPE, WORLD_CONAFFINITY = 1, 3      # floor and objects collide with the robot and each other
INTEGRATORS = {"euler": mujoco.mjtIntegrator.mjINT_EULER, "rk4": mujoco.mjtIntegrator.mjINT_RK4,
               "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}
SHAPES = ("box", "cylinder", "articulated")
JOINT_TYPES = {"slide": mujoco.mjtJoint.mjJNT_SLIDE, "hinge": mujoco.mjtJoint.mjJNT_HINGE}
SWERVE_HEARTBEAT = 0.1                         # s without setpoints: the SPARKs disable (their CAN heartbeat)
DRIVE_GAIN = 1000.0                  # N m s/rad (N s/m): an object joint drive's default velocity gain
RATCHET_GAIN = 1e5                   # N m s/rad (N s/m): a ratchet's default: 100 N m against it creeps 1 mrad/s
IMU_BUFFER = 2000                    # samples kept per IMU (2 s at 1 kHz)


class SimError(ValueError):
    """A bad request to the world (HTTP 400 / an ``ok: false`` reply)."""


def resolve_timing(cfg: dict, platform: Optional[str] = None, arms: Optional[list] = None) -> dict:
    """The watchdogs the world enforces: the robot's own (the Damiao motors' CAN timeout, the SPARKs' heartbeat), or
    with ``timing.lenient`` longer ones. ``auto`` is lenient on macOS: no real-time scheduling there, and under load
    the arm node's control ticks arrive 90-140 ms apart (measured 2026-11-24), past the motors' 0.1 s, so every joint
    faulted "communication lost". Lenient only forgives stalls; nothing else about the motors changes.

    Ordering rule (lenient): the sim's arm watchdog must outlast the arm node's own lenient stall limit (its control
    process silent for ``ctl_heartbeat``, 2 s: arm/config.py LENIENT_TIMING), so a stall the node forgives is
    forgiven here too; otherwise the motors drop off at the watchdog and the node then faults on a motor reporting
    disabled while on. So the lenient arm watchdog is at least that + 0.5 s (2.5 s), whatever the config says.
    ``arms``: the arms' names: ``arm_watchdogs`` per arm (``components.arms.<name>.watchdog`` over
    ``components.arm``'s)."""
    t = cfg.get("timing") or {}
    mode = t.get("lenient", "auto")
    plat = sys.platform if platform is None else platform
    if mode == "auto":
        lenient, why = plat == "darwin", "auto: macOS" if plat == "darwin" else "auto: not macOS"
    else:
        lenient, why = bool(mode), "config"
    from ..arm.config import LENIENT_TIMING
    floor = LENIENT_TIMING["ctl_heartbeat"] + 0.5             # the ordering rule above

    def watchdog(base: float) -> float:
        return max(base, float(t.get("arm_watchdog", floor)), floor) if lenient else base
    c = cfg["components"]
    out = {"lenient": lenient, "why": why, "arm_watchdog": watchdog(float(c["arm"]["watchdog"])),
           "swerve_heartbeat": SWERVE_HEARTBEAT}
    if lenient:
        out["swerve_heartbeat"] = max(SWERVE_HEARTBEAT, float(t.get("swerve_heartbeat", 0.5)))
    if arms:
        out["arm_watchdogs"] = {n: watchdog(float(((c.get("arms") or {}).get(n) or {}).get("watchdog",
                                                                                        c["arm"]["watchdog"])))
                                for n in arms}
    return out


def _merge(a: dict, b: dict) -> dict:
    """common/merge.py's deep merge (one rule for every YAML layer: a null deletes the key)."""
    from ..common.merge import deep_merge
    return deep_merge(a, b)


def default_config() -> dict:
    return yaml.safe_load(resources.files(__package__).joinpath("default_sim.yaml").read_text())


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None, robot: Optional[dict] = None) -> dict:
    """default_sim.yaml, then ``robot`` (a robot profile's ``sim:``), the file ``path``, ``overrides``."""
    cfg = _merge(default_config(), robot or {})
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return _merge(cfg, overrides or {})


def unzip_bundle(data: bytes) -> tuple[str, dict, dict]:
    """(URDF text, assets {path: bytes}, model.json) from GET /model/bundle.zip."""
    import json
    z = zipfile.ZipFile(io.BytesIO(data))
    assets = {n: z.read(n) for n in z.namelist() if n.startswith("meshes/")}
    info = json.loads(z.read("model.json")) if "model.json" in z.namelist() else {}
    return z.read("robot.urdf").decode(), assets, info


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def rpy_quat(rpy) -> np.ndarray:
    from ..description.frames import rpy_to_matrix
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, rpy_to_matrix(*rpy).reshape(-1))
    return q


def quat_rpy(q) -> list:
    from ..description.frames import matrix_to_rpy
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return [float(v) for v in matrix_to_rpy(R.reshape(3, 3))]


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Module:
    """One swerve module's command and servo references (world side)."""

    def __init__(self, name: str):
        self.name = name
        self.steer_on, self.steer_goal = False, 0.0       # commanded module angle (rad, 0 = forward)
        self.drive_on, self.drive_goal = False, 0.0       # commanded wheel speed (m/s)
        self.steer_ref = 0.0                              # unwrapped steer reference (rad)
        self.speed_ref = 0.0                              # wheel speed reference (m/s)


class Arm:
    """The arm's motors as the world models them: enable state, the last MIT frames, references."""

    def __init__(self, q0):
        self.enabled = False
        self.g_enabled = False
        self.fault = 0                    # Damiao status code of the arm motors (0xD: CAN watchdog)
        self.cmd = None                   # (q, qd, kp, kd, tau) arrays of 6
        self.gcmd = None                  # (g_q, g_qd, g_kp, g_kd, g_tau)
        self.q_ref = np.array(q0, float)
        self.g_ref = 0.0
        self.last_frame = -math.inf       # sim time of the last MIT frame
        self.frames = 0
        self.pending = collections.deque()    # dynamic: (due sim time, cmd, gcmd) frames in transport


class _UrdfGravity:
    """The gravity torque of an arm's joints from its URDF (pinocchio; an arm type's node model): ``gravity(q)``."""

    def __init__(self, urdf: str, n: int):
        import pinocchio as pin
        self.pin, self.n = pin, n
        self.model = pin.buildModelFromUrdf(urdf)
        self.data = self.model.createData()

    def gravity(self, q) -> np.ndarray:
        qq = self.pin.neutral(self.model)
        qq[:self.n] = q
        return np.asarray(self.pin.computeGeneralizedGravity(self.model, self.data, qq))[:self.n].copy()


class ArmIndex:
    """Where one arm lives in the compiled model (``World._index``): its joints' qpos / qvel addresses and actuators,
    its gripper finger's."""

    def __init__(self, m, spec: dict):
        self.name, self.prefix, self.mirror = spec["name"], spec["prefix"], bool(spec.get("mirror"))
        self.joints = list(spec["joints"])
        self.gripper = spec["gripper"]
        self.q = np.array([m.joint(n).qposadr[0] for n in self.joints])
        self.v = np.array([m.joint(n).dofadr[0] for n in self.joints])
        self.a = np.array([m.actuator(n).id for n in self.joints])
        fj = m.joint(spec["gripper"])
        self.finger_q, self.finger_v = int(fj.qposadr[0]), int(fj.dofadr[0])
        self.finger_a = m.actuator(f"{self.name}_finger").id


def arm_specs(model_info: Optional[dict]) -> list:
    """The arms to simulate: the model info's ``arms`` (GET /model's, robots.ArmSpec.public()), else DEFAULT_ARMS."""
    arms = (model_info or {}).get("arms")
    if not arms:
        return [dict(a) for a in DEFAULT_ARMS]
    out = []
    for a in arms:
        if not a.get("gripper"):
            raise SimError(f"arm {a.get('name')!r}: the sim's arm model needs a gripper joint")
        out.append({"name": a["name"], "prefix": a["prefix"], "joints": list(a["joints"]), "gripper": a["gripper"],
                    "mirror": bool(a.get("mirror")), "type": a.get("type") or "rebot", "file": a.get("file"),
                    "component": a.get("component"), "frame": a.get("frame"), "ee_link": a.get("ee_link")})
    return out


class World:
    def __init__(self, urdf: str, assets: dict, config: Optional[dict] = None, model_info: Optional[dict] = None):
        self.cfg = config or default_config()
        self.timing = resolve_timing(self.cfg)
        from .limits import refuse_overrides, robot_limits
        bad = refuse_overrides(self.cfg)
        if bad:
            raise SimError(f"the sim config sets {', '.join(bad)}: limits come from the robot config "
                           "(swerve/constants.py, arm/config.py; docs/sim.md)")
        self.limits = robot_limits()
        self.fidelity = str(self.cfg["components"]["arm"].get("fidelity", "kinematic"))
        if self.fidelity not in ("kinematic", "dynamic"):
            raise SimError(f"arm fidelity {self.fidelity!r}: kinematic or dynamic")
        self.dynamic = self.fidelity == "dynamic"
        self._settling = False            # reset's settle: a dynamic arm is held at the start pose (a teleport)
        self.model_info = model_info or {}
        self.arm_specs = arm_specs(self.model_info)
        self.lock = threading.RLock()
        self.objects: dict = {}           # name -> spec dict (shape, size, mass, pose at add / reset)
        self.wrenches: list = []          # [body id, until (sim s), wrench 6]
        self.generation = 0               # bumps on every recompile (renderers rebuild)
        self.steps = 0
        self.imu: dict = {}               # camera -> deque of samples (seq, t_host, t_sim, ax, ay, az, gx, gy, gz)
        self.imu_seq = 0
        self.imu_cond = threading.Condition(threading.Lock())
        self.spec = self._build_spec(urdf, assets)
        for o in self.start_objects():
            self._spec_object(self._check_object(o))
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        self._index()
        self.timing = resolve_timing(self.cfg, arms=list(self.arm_ix))     # each arm's watchdog
        self.gravity_fits: dict = {}      # arm -> its gravity fit (dynamic fidelity)
        for name in self.arm_ix:
            if self.dynamic and self.arm_cfg(name)["dynamic"].get("gravity_fit", True):
                self._fit_arm_gravity(name)
        self.modules = [Module(n) for n in self.module_names]
        self.arms = {n: Arm(self.arm_cfg(n)["start_q"]) for n in self.arm_ix}
        self.swerve_last = -math.inf
        tc = self.cfg.get("time") or {}
        self.rtf = float(tc.get("rtf", 1.0))
        self.running = False
        self.reset_seq = 0                 # resets since start (POST /scene/reset; not the initial one)
        self.reset(count=False)
        self._anchor = (0.0, 0.0)          # (wall, sim) when running started / re-anchored
        self.behind = 0                    # re-anchors because the physics could not keep up
        self._rate = (time.monotonic(), 0, 0.0, 0.0)     # (wall, steps, sim t) at the last rate sample, rate
        self.step_rate = 0.0
        self.rtf_measured = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- arms ------------------------------------------------------------------------------------

    @property
    def primary_arm(self) -> Optional[str]:
        """``arm`` when the model has it, else the first arm: what the one-arm names (``arm``, ``arm_q``, ``arm_op``
        without ``arm=``, /state ``arm``) refer to."""
        if not self.arm_ix:
            return None
        return "arm" if "arm" in self.arm_ix else next(iter(self.arm_ix))

    @property
    def arm(self) -> "Arm":
        return self.arms[self.primary_arm]

    @arm.setter
    def arm(self, value: "Arm") -> None:
        self.arms[self.primary_arm] = value

    @property
    def gravity_fit(self) -> Optional[dict]:
        """The primary arm's gravity fit (dynamic fidelity)."""
        return self.gravity_fits.get(self.primary_arm)

    def arm_limits(self, name: str) -> dict:
        """One arm's limits: the reBot's from its robot config (self.limits), another arm type's from its own
        (robots/arm_types.py; limits.type_limits). Never from the sim config."""
        cache = self.__dict__.setdefault("_arm_lims", {})
        if name not in cache:
            spec = next(a for a in self.arm_specs if a["name"] == name)
            if spec.get("type", "rebot") == "rebot":
                cache[name] = self.limits
            else:
                from ...robots.arm_types import load
                from .limits import type_limits
                cache[name] = {**self.limits, **type_limits(load(spec["type"]))}
        return cache[name]

    def gripper(self, name: str):
        """One arm's gripper type (robots/grippers.py): the reBot's, or its arm type's."""
        cache = self.__dict__.setdefault("_grippers", {})
        if name not in cache:
            from ...robots.grippers import get
            spec = next(a for a in self.arm_specs if a["name"] == name)
            if spec.get("type", "rebot") == "rebot":
                cache[name] = get("rebot")
            else:
                from ...robots.arm_types import load
                cache[name] = load(spec["type"]).gripper_type()
        return cache[name]

    def arm_cfg(self, name: str) -> dict:
        """One arm's sim config: ``components.arm`` with ``components.arms.<name>`` merged over it (cached: the
        physics step reads it)."""
        cache = self.__dict__.setdefault("_arm_cfgs", {})
        if name not in cache:
            c = self.cfg["components"]
            cache[name] = _merge(c["arm"], (c.get("arms") or {}).get(name) or {})
        return cache[name]

    def _arm(self, name: Optional[str]) -> tuple:
        """(name, Arm, ArmIndex) of an arm by name (None: the primary arm)."""
        name = name or self.primary_arm
        if name not in self.arm_ix:
            raise SimError("the model has no arm" if not self.arm_ix else
                           f"no arm {name!r} (arms: {', '.join(self.arm_ix)})")
        return name, self.arms[name], self.arm_ix[name]

    # -- model -----------------------------------------------------------------------------------

    def _build_spec(self, urdf: str, assets: dict) -> mujoco.MjSpec:
        ext = ('<mujoco><compiler fusestatic="false" discardvisual="false" strippath="false" '
               'balanceinertia="true"/></mujoco>')
        urdf = re.sub(r"(<robot\b[^>]*>)", lambda mm: mm.group(1) + ext, urdf, count=1)
        spec = mujoco.MjSpec.from_string(urdf, assets=assets)
        ph = self.cfg["physics"]
        spec.option.timestep = float(ph["timestep"])
        spec.option.integrator = INTEGRATORS[ph.get("integrator", "implicitfast")]
        spec.option.gravity = [float(v) for v in ph["gravity"]]
        base = spec.body("base_link")
        if base is None:
            raise SimError("the model has no base_link")
        fj = base.add_freejoint()
        fj.name = "base_free"
        # collisions: the robot's geoms against the world only; visuals (contype 0) stay out
        bc = self.cfg["base"]
        wheel_bodies = set()
        for j in spec.joints:
            mm = MODULE_JOINT.match(j.name or "")
            if mm:
                j.armature = float(bc["steer"]["armature"])
                wheel_bodies.add(f"base_{mm.group(1)}_wheel")
            elif (j.name or "").startswith("base_") and j.name.endswith("_wheel_joint"):
                j.armature = float(bc["wheel"]["armature"])
        for g in spec.geoms:
            if g.contype or g.conaffinity:
                g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFFINITY
                if g.parent is not None and g.parent.name in wheel_bodies:
                    wc = bc["wheel_contact"]
                    g.friction = [float(v) for v in wc["friction"]]
                    g.solref = [float(v) for v in wc["solref"]]
                    g.solimp = [float(v) for v in wc["solimp"]][:3] + [0.5, 2.0]
                    g.priority = 1
        self._jaws(spec)
        cc = self.cfg.get("contact") or {}
        spec.option.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                            "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[cc.get("cone", "elliptic")]
        spec.option.noslip_iterations = int(cc.get("noslip_iterations", 0))
        # floor, light
        fl = self.cfg["floor"]
        tex = spec.add_texture(name="floor_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                               builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.34, 0.35, 0.37],
                               rgb2=[0.29, 0.30, 0.32], width=256, height=256)
        mat = spec.add_material(name="floor_grid")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        mat.texrepeat = [float(fl["size"]) * 2, float(fl["size"]) * 2]
        floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                        size=[float(fl["size"]), float(fl["size"]), 0.1], material="floor_grid")
        floor.contype, floor.conaffinity = WORLD_CONTYPE, WORLD_CONAFFINITY
        floor.friction = [float(v) for v in fl["friction"]]
        spec.worldbody.add_light(name="sun", pos=[0, 0, 4], dir=[0.2, 0.3, -1], type=int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL),
                                 diffuse=[0.7, 0.7, 0.7], specular=[0.1, 0.1, 0.1])
        # actuators
        for j in list(spec.joints):
            mm = MODULE_JOINT.match(j.name or "")
            if mm:
                s, w = bc["steer"], bc["wheel"]
                L = self.limits
                self._servo(spec, f"steer_{mm.group(1)}", j.name, float(s["kp"]), float(s["kv"]), L["steer_torque_max"])
                self._servo(spec, f"wheel_{mm.group(1)}", f"base_{mm.group(1)}_wheel_joint", 0.0, float(w["kv"]),
                            L["wheel_torque_max"], velocity=True)
        names = {j.name for j in spec.joints}
        declared = bool(self.model_info.get("arms"))
        for arm in list(self.arm_specs):                   # each arm: its motors (dynamic) or its servos (kinematic)
            if not set(arm["joints"]) <= names or arm["gripper"] not in names:
                if declared:
                    raise SimError(f"arm {arm['name']!r}: the model lacks its joints")
                self.arm_specs.remove(arm)               # the default arm on a model without one
                continue
            ac = self.arm_cfg(arm["name"])
            if ac.get("fidelity", self.fidelity) != self.fidelity:
                raise SimError(f"arm {arm['name']!r}: fidelity {ac.get('fidelity')!r} differs from components.arm's "
                               f"{self.fidelity!r} (one fidelity for every arm)")
            if self.dynamic:
                self._dynamic_arm_spec(spec, arm)
                continue
            for jn in arm["joints"]:
                self._servo(spec, jn, jn, float(ac["servo"]["kp"]), float(ac["servo"]["kv"]), None)
            self._servo(spec, f"{arm['name']}_finger", arm["gripper"], 2000.0, 40.0,
                        self.arm_limits(arm["name"])["finger_force_max"])
            # the URDF's finger effort (8 N, MuJoCo's actuatorfrcrange) is no gripper limit: it capped the servo
            # far below finger_force_max (4 N per jaw: held objects dropped)
            next(j for j in spec.joints if j.name == arm["gripper"]).actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
        # cameras: MuJoCo looks along -z with y up; the optical frame looks along +z with y down
        w_max, h_max = 640, 480
        for cam, cc in (self.cfg.get("cameras") or {}).items():
            for stream in ("color", "depth"):
                sc = cc[stream]
                body = spec.body(sc["link"])
                if body is None:
                    raise SimError(f"camera {cam}: the model has no link {sc['link']!r}")
                body.add_camera(name=f"{cam}_{stream}", pos=[0, 0, 0], quat=[0, 1, 0, 0], fovy=float(sc["fovy_deg"]))
                w_max, h_max = max(w_max, int(sc["width"])), max(h_max, int(sc["height"]))
        # IMUs (the head camera's accelerometer + gyro): sensors at a site on the configured link, IMU frame = the link's
        for cam, cc in (self.cfg.get("cameras") or {}).items():
            ic = cc.get("imu")
            if not ic:
                continue
            body = spec.body(ic["link"])
            if body is None:
                raise SimError(f"camera {cam}: the model has no IMU link {ic['link']!r}")
            body.add_site(name=f"{cam}_imu", pos=[0, 0, 0])
            for kind, typ in (("accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER), ("gyro", mujoco.mjtSensor.mjSENS_GYRO)):
                spec.add_sensor(name=f"{cam}_{kind}", type=typ, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{cam}_imu")
        spec.visual.global_.offwidth, spec.visual.global_.offheight = w_max, h_max
        spec.visual.map.znear = 0.01          # x the model extent: near clip ~ cm (depth precision)
        return spec

    def _jaws(self, spec: mujoco.MjSpec) -> None:
        """The fingers collide as the real jaws, in every model variant: the jaw boxes (arm/geometry.py ARM_BOXES:
        the carriage and the prong, bounded from the visual meshes) replace whatever collision geometry the finger
        links have (the full variant's convex hull fills the space between the pads). Visual geoms stay. The
        mimic coupling of the right finger is stiffened (``contact.fingers.mimic_solref``): one pinion drives both."""
        from ..description.model import arm_box_geometry
        fc = (self.cfg.get("contact") or {}).get("fingers") or {}
        for arm, link in ((a, lk) for a in self.arm_specs for lk in ("finger_left_link", "finger_right_link")):
            g = self.gripper(arm["name"])                           # its gripper type's jaw boxes
            boxes = arm_box_geometry(arm.get("mirror", False), [list(b) for b in g.boxes], list(g.box_names))
            px = arm["prefix"]
            body = spec.body(f"{px}{link}")
            if body is None:
                continue
            for g in list(body.geoms):
                if g.contype or g.conaffinity:
                    spec.delete(g)
            for name, c, size in boxes.get(link, []):
                g = body.add_geom(name=f"{px}{link}_{name}_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
                                  pos=c, size=[v / 2 for v in size], group=3)
                g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFFINITY
                # priority: the jaws' contact parameters govern their contacts. Without it MuJoCo mixes solref /
                # solimp with the object's (solmix: the average, ~0.012 s here), and a held object sank ~1.3 mm into
                # each jaw and crept out of the grip as the wrist moved (docs/sim.md "Grasping")
                g.priority = int(fc.get("priority", 1))
                g.condim = int(fc.get("condim", 3))
                g.friction = [float(v) for v in fc.get("friction", [1.0, 0.005, 0.0001])]
                if fc.get("solref"):
                    g.solref = [float(v) for v in fc["solref"]]
                if fc.get("solimp"):
                    g.solimp = [float(v) for v in fc["solimp"]][:3] + [0.5, 2.0]
        if fc.get("mimic_solref"):
            for e in spec.equalities:
                e.solref = [float(v) for v in fc["mimic_solref"]]

    def _dynamic_arm_spec(self, spec: mujoco.MjSpec, arm: dict) -> None:
        """fidelity dynamic: one torque motor per arm joint and the gripper's (on the left finger, the right one
        follows through the mimic), each an affine actuator whose gains the MIT frame sets every step
        (``_arm_dynamic``), force-limited at the motor's torque limit (robot config); the joints get the motors'
        armature and friction (``components.arm.dynamic``: estimates). The gripper motor's angle q and the finger's
        travel x relate as x = -q r (r = 8 mm, the pinion), so its armature / friction / limit are divided by r^2 / r.
        The URDF's joint effort limits (MuJoCo's actuatorfrcrange) are lifted: the motor's limit is the actuator's (the
        arm's equal the URDF's 27 / 7 N m; the finger's URDF 8 N is no motor limit: the 4310 pushes ~875 N there).
        ``arm``: one arm's spec (``arm_specs``); its config ``arm_cfg``."""
        dc = self.arm_cfg(arm["name"])["dynamic"]
        L = self.arm_limits(arm["name"])
        joints = {j.name: j for j in spec.joints}
        for i, jn in enumerate(arm["joints"]):
            j = joints[jn]
            j.armature, j.damping = float(dc["armature"][i]), [float(dc["viscous"][i]), 0.0, 0.0]
            j.frictionloss = float(dc["coulomb"][i])
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
            self._motor(spec, jn, jn, float(L["joint_torque_max"][i]))
        r, gc = self.gripper(arm["name"]).pitch_radius, dc["gripper"]
        j = joints[arm["gripper"]]
        j.armature, j.damping = float(gc["armature"]) / r ** 2, [float(gc["viscous"]) / r ** 2, 0.0, 0.0]
        j.frictionloss = float(gc["coulomb"]) / r
        j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
        self._motor(spec, f"{arm['name']}_finger", arm["gripper"], float(L["gripper_torque_max"]) / r)

    def _gravity_rows(self, d, q, ids, ix: Optional["ArmIndex"] = None) -> tuple:
        """At arm joints ``q`` (base level, fingers closed; ``ix``: which arm, default the primary): the arm joints'
        gravity torque of the model now (6,) and its linear map from each body in ``ids``'s [mass, mass x COM (body
        frame)] (6, 4 len(ids))."""
        m = self.m
        ix = ix or self.arm_ix[self.primary_arm]
        d.qpos[:] = m.qpos0
        d.qpos[self.base_q:self.base_q + 3] = 0.0
        d.qpos[ix.q] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        g = m.opt.gravity
        A = np.zeros((len(ix.v), 4 * len(ids)))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for k, b in enumerate(ids):
            mujoco.mj_jacBody(m, d, jp, jr, b)
            R = d.xmat[b].reshape(3, 3)
            A[:, 4 * k] = -jp[:, ix.v].T @ g                       # holding torque of a unit mass at the origin
            for j in range(3):                                    # ... and of a unit first moment along body axis j
                A[:, 4 * k + 1 + j] = -jr[:, ix.v].T @ np.cross(R[:, j], g)
        return d.qfrc_bias[ix.v].copy(), A

    def _fit_arm_gravity(self, name: Optional[str] = None) -> None:
        """fidelity dynamic: make the arm's gravity the calibrated real arm's, so the node's feedforward
        g_pinocchio(q) x tau_scale (its gain profile) holds it as on the robot. The masses and centres of mass of
        ``GRAVITY_FIT_BODIES`` are fitted (least squares over random poses in the joint ranges, held near the URDF's
        by a small ridge) to that torque. tau_scale scales joints 4 and 5 but not 3 and 6, which no mass
        distribution reproduces exactly, so the residual is shared out by each joint's dry friction (rows weighted
        1 / coulomb): what stiction must hold. Validated on a second set of poses; ``gravity_fit`` has the residuals.
        Inertia tensors stay (gravity does not see them). Per arm (``name``; default the primary): its own bodies, its
        own node model (a mirrored arm's the mirrored URDF, robots/mirror.py, as its arm node loads it)."""
        from ..arm import config as C
        from ..arm.kin import ArmKinematics
        name = name or self.primary_arm
        ix = self.arm_ix[name]
        dc = self.arm_cfg(name)["dynamic"]
        m = self.m
        d = mujoco.MjData(m)
        spec = next(a for a in self.arm_specs if a["name"] == name)
        if spec.get("type", "rebot") == "rebot":
            bodies = [ix.prefix + n for n in GRAVITY_FIT_LINKS]
        else:                                 # every moving link after the first joint (a massless flange left out)
            bodies = [m.body(int(m.jnt_bodyid[m.joint(j).id])).name for j in ix.joints[1:]]
            ee = spec.get("ee_link") or ix.prefix + "end_link"      # the model's (prefixed) end link
            bodies = [b for b in bodies if m.body_mass[m.body(b).id] > 0.01 and b != ee] + [ee]
        ids = [m.body(n).id for n in bodies]
        urdf = None
        if ix.mirror:                                         # the node's model of a mirrored arm: its mirrored URDF
            from ...robots import ArmSpec
            sp = next(a for a in (self.model_info.get("arms") or []) if a["name"] == name)
            urdf = ArmSpec(name=name, component=sp.get("component", name), prefix=ix.prefix, file=sp["file"],
                           mirror=True, frame=sp.get("frame", name)).urdf_path()
        if spec.get("type", "rebot") == "rebot":
            kin = ArmKinematics({}, urdf=urdf)
            scale = C.load_profile(C.DEFAULT_PROFILE).tau_scale
        else:                                 # another arm type: its URDF's gravity (its node's model) x its tau_scale
            from ...robots.arm_types import load
            from ..description.model import resolve_file
            kin = _UrdfGravity(str(resolve_file(spec["file"])), len(ix.joints))
            scale = np.asarray(load(spec["type"]).tau_scale, float)
        jid = [m.joint(n).id for n in ix.joints]
        lo, hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
        phi0 = np.concatenate([[m.body_mass[b], *(m.body_mass[b] * m.body_ipos[b])] for b in ids])
        rw = 1.0 / np.maximum(np.asarray(dc["coulomb"], float), 1e-3)

        def grid(seed, n):
            rng = np.random.default_rng(seed)
            A, b = [], []
            for _ in range(n):
                q = rng.uniform(lo, hi)
                tau, Ak = self._gravity_rows(d, q, ids, ix)
                A.append(Ak)
                b.append(kin.gravity(q) * scale - (tau - Ak @ phi0))      # what the fitted bodies must supply
            return np.vstack(A), np.concatenate(b)
        n = int(dc.get("gravity_fit_poses", 400))
        A, b = grid(0, n)
        W = np.tile(rw, n)
        reg = np.concatenate([[1.0 / m.body_mass[bb]] + [1.0 / (m.body_mass[bb] * 0.05)] * 3 for bb in ids])
        lam = float(dc.get("gravity_fit_ridge", 1e-4)) * n
        Aw = A * W[:, None]
        with np.errstate(all="ignore"):                       # macOS Accelerate's matmul raises spurious FP flags
            phi = np.linalg.solve(Aw.T @ Aw + lam * np.diag(reg ** 2), Aw.T @ (b * W) + lam * reg ** 2 * phi0)
        masses = phi[0::4]
        if not np.all(np.isfinite(phi)) or np.any(masses <= 0.2 * phi0[0::4]):
            raise SimError(f"{name} gravity fit: implausible masses {np.round(masses, 3).tolist()}")
        Av, bv = grid(1, n)                                   # validation poses
        with np.errstate(all="ignore"):
            r0 = (Av @ phi0 - bv).reshape(n, len(ix.v))
            r1 = (Av @ phi - bv).reshape(n, len(ix.v))
        for k, bname in enumerate(bodies):
            sb = self.spec.body(bname)
            sb.mass = float(masses[k])
            sb.ipos = (phi[4 * k + 1:4 * k + 4] / masses[k]).tolist()
        self.m, self.d = self.spec.recompile(self.m, self.d)
        self._index()
        rnd = lambda v: np.round(v, 4).tolist()               # noqa: E731
        self.gravity_fits[name] = {"target": "g_pinocchio(q) x tau_scale", "tau_scale": rnd(scale), "poses": n,
                            "rms_before": rnd(np.sqrt((r0 ** 2).mean(0))), "max_before": rnd(np.abs(r0).max(0)),
                            "rms": rnd(np.sqrt((r1 ** 2).mean(0))), "max": rnd(np.abs(r1).max(0)),
                            "bodies": {nm: {"mass": [round(float(phi0[4 * k]), 4), round(float(masses[k]), 4)],
                                            "com": [rnd(phi0[4 * k + 1:4 * k + 4] / phi0[4 * k]),
                                                    rnd(phi[4 * k + 1:4 * k + 4] / masses[k])]}
                                       for k, nm in enumerate(bodies)}}
        if ix.mirror:
            self.gravity_fits[name]["model"] = "mirrored URDF (robots/mirror.py)"
        log.info("%s gravity fit to the node's model x tau_scale: residual max %s N m (was %s)", name,
                 self.gravity_fits[name]["max"], self.gravity_fits[name]["max_before"])

    @staticmethod
    def _motor(spec, name: str, joint: str, force: float):
        """force = ctrl + biasprm[1] q + biasprm[2] qd, clamped at +-force (the MIT law, gains set per step)."""
        a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = 1.0
        a.biasprm[:3] = [0.0, 0.0, 0.0]
        a.forcerange = [-force, force]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        return a

    @staticmethod
    def _servo(spec, name: str, joint: str, kp: float, kv: float, force: Optional[float], velocity: bool = False):
        a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        if velocity:                       # force = kv (ctrl - qvel)
            a.gainprm[0] = kv
            a.biasprm[:3] = [0.0, 0.0, -kv]
        else:                              # force = kp (ctrl - q) - kv qvel
            a.gainprm[0] = kp
            a.biasprm[:3] = [0.0, -kp, -kv]
        if force is not None:
            a.forcerange = [-force, force]
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        return a

    def _index(self) -> None:
        """Addresses into qpos / qvel / ctrl after every (re)compile."""
        m = self.m
        self.base_body = m.body("base_link").id
        j = m.joint("base_free")
        self.base_q, self.base_v = int(j.qposadr[0]), int(j.dofadr[0])
        names = [m.joint(i).name for i in range(m.njnt)]
        self.module_names = [MODULE_JOINT.match(n).group(1) for n in names if MODULE_JOINT.match(n)]
        self.mod = []
        for n in self.module_names:
            s, w = m.joint(f"base_{n}_steer"), m.joint(f"base_{n}_wheel_joint")
            geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"base_{n}_wheel").id
                        and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER)
            self.mod.append({"sq": int(s.qposadr[0]), "sv": int(s.dofadr[0]), "wq": int(w.qposadr[0]),
                             "wv": int(w.dofadr[0]), "sa": m.actuator(f"steer_{n}").id,
                             "wa": m.actuator(f"wheel_{n}").id, "r": float(m.geom_size[geom][0])})
        # rolling resistance: dry friction on each wheel's axle, the coefficient x the wheel's share of the robot's weight
        # x the wheel radius (tyre hysteresis, gearbox and motor drag). Without it a coasting base (drive disabled: the
        # SPARKs idle in coast) keeps any momentum forever: the arm's start-up jolt rolled it away at ~2 cm/s.
        rr = float(self.cfg["base"]["wheel"].get("rolling_resistance", 0.0))
        load = float(m.body_subtreemass[self.base_body]) * 9.81 / max(1, len(self.mod))
        for ix in self.mod:
            m.dof_frictionloss[ix["wv"]] = rr * load * ix["r"]
        self.arm_ix = {a["name"]: ArmIndex(m, a) for a in self.arm_specs}
        self.has_arm = bool(self.arm_ix)
        if self.has_arm:                    # the primary arm's addresses under the one-arm names
            ix = self.arm_ix[self.primary_arm]
            self.arm_q, self.arm_v, self.arm_a = ix.q, ix.v, ix.a
            self.finger_q, self.finger_v, self.finger_a = ix.finger_q, ix.finger_v, ix.finger_a
        self.imu_adr = {}                   # camera -> (accel adr, gyro adr) in sensordata
        for cam in (self.cfg.get("cameras") or {}):
            try:
                self.imu_adr[cam] = (int(m.sensor(f"{cam}_accel").adr[0]), int(m.sensor(f"{cam}_gyro").adr[0]))
            except KeyError:
                pass
        self.obj_idx = {}
        self.obj_joints = {}                # articulated object -> {link: (qpos adr, dof adr)}
        self.obj_drives = []                # (actuator id, velocity) of every driven object joint
        self.obj_qvel0 = {}                 # object -> [(dof adr, start speed)] of its joints with a qvel0
        for name, o in self.objects.items():
            if o["shape"] == "articulated":
                self.obj_joints[name] = {ln["name"]: (int(m.joint(f"obj_{name}/{ln['name']}").qposadr[0]),
                                                      int(m.joint(f"obj_{name}/{ln['name']}").dofadr[0]))
                                         for ln in o["links"] if ln.get("joint")}
                self.obj_drives += [(m.actuator(f"obj_{name}/{ln['name']}").id, ln["joint"]["drive"]["velocity"])
                                    for ln in o["links"] if (ln.get("joint") or {}).get("drive")]
                spins = [(self.obj_joints[name][ln["name"]][1], ln["joint"]["qvel0"])
                         for ln in o["links"] if (ln.get("joint") or {}).get("qvel0") is not None]
                if spins:
                    self.obj_qvel0[name] = spins
            if o.get("fixed"):
                self.obj_idx[name] = (m.body(f"obj_{name}").id, None, None)
            else:
                jj = m.joint(f"obj_{name}_free")
                self.obj_idx[name] = (m.body(f"obj_{name}").id, int(jj.qposadr[0]), int(jj.dofadr[0]))

    def ring_mount_y(self) -> Optional[float]:
        """The y (base_link) the rings centre on: the robot profile's right arm's mount (one arm: its own), from the
        model's ``frames_in_base``; None (the reBot's, scene.arm_mount_y) without a model description."""
        arms = self.model_info.get("arms") or []
        pick = next((a for a in arms if a.get("side") == "right"), arms[0] if arms else None)
        T = (self.model_info.get("frames_in_base") or {}).get(pick.get("base_link")) if pick else None
        return None if T is None else float(T[1][3])

    def start_objects(self) -> list:
        """The scene at start: the default tabletop (scene.py) when ``scene.tabletop``, then ``scene.objects``."""
        sc = self.cfg.get("scene") or {}
        out = []
        if sc.get("tabletop"):
            from .scene import tabletop
            out += tabletop(sc.get("work_top"))
        if sc.get("cabinet"):
            from .scene import cabinet_scene
            out += cabinet_scene()
        if sc.get("rings"):
            from .scene import rings_scene
            out += rings_scene(**{"mount_y": self.ring_mount_y(), "top": sc.get("work_top"),
                                  **(sc.get("rings_setup") or {})})
        if sc.get("revolving_door"):
            from .scene import revolving_door_scene
            out += revolving_door_scene()
        if sc.get("cart_door"):
            from .scenes.cart_door import cart_door_scene
            out += cart_door_scene(**(sc.get("cart_door_setup") or {}))
        return out + list(sc.get("objects") or [])

    # -- objects -------------------------------------------------------------------------------------

    def _check_object(self, o: dict) -> dict:
        o = dict(o)
        name = str(o.get("name") or "")
        if not re.match(r"^[A-Za-z0-9_-]{1,40}$", name):
            raise SimError("an object needs a name of letters, digits, _ or - (up to 40)")
        shape = o.get("shape", "box")
        if shape not in SHAPES:
            raise SimError(f"shape must be one of {', '.join(SHAPES)}")
        if shape == "articulated":
            o["links"] = self._check_links(name, o.get("links"))
        else:
            o.pop("links", None)
            o.update(self._check_shape(o, shape))
        o["fixed"] = bool(o.get("fixed", False))
        o["mass"] = float(o.get("mass", 0.5))
        if not o["mass"] > 0:
            raise SimError("mass must be > 0 (kg)")
        if not o["fixed"]:
            o.pop("fixed")
        o["xyz"] = [float(v) for v in o.get("xyz", [0.5, 0.0, 0.2])]
        o["rpy"] = [float(v) for v in o.get("rpy", [0.0, 0.0, float(o.get("yaw", 0.0))])]
        o.pop("yaw", None)
        o["rgba"] = [float(v) for v in o.get("rgba", [0.85, 0.55, 0.2, 1.0])]
        oc = (self.cfg.get("contact") or {}).get("objects") or {}
        o["friction"] = [float(v) for v in o.get("friction", oc.get("friction", [0.8, 0.005, 0.0001]))]
        if o.get("condim") is not None:              # its contacts' dimensions (default: contact.objects.condim)
            if isinstance(o["condim"], bool) or o["condim"] not in (1, 3, 4, 6):
                raise SimError("condim is 1, 3, 4 or 6")
            o["condim"] = int(o["condim"])
        else:
            o.pop("condim", None)
        o["name"], o["shape"] = name, shape
        return o

    @staticmethod
    def _check_shape(g: dict, shape: str) -> dict:
        """A primitive's dimensions: box ``size`` (full extents), cylinder ``radius`` + ``length`` (along z)."""
        if shape == "box":
            size = [float(v) for v in g.get("size", [0.1, 0.1, 0.1])]
            if len(size) != 3 or min(size) <= 0:
                raise SimError("a box needs size [x, y, z] > 0 (full extents, m)")
            return {"size": size}
        if shape == "cylinder":
            r, n = float(g.get("radius", 0.05)), float(g.get("length", 0.1))
            if r <= 0 or n <= 0:
                raise SimError("a cylinder needs radius and length > 0 (m)")
            return {"radius": r, "length": n}
        raise SimError(f"a part's shape is box or cylinder, not {shape!r}")

    def _check_links(self, obj: str, links) -> list:
        """An articulated object's links: a tree of rigid parts, each a list of primitives, joined to its parent by
        a slide or hinge joint (or welded). The first link is the root (no parent, no joint): it is the object's
        frame, placed by the object's xyz / rpy (and fixed or free as the object)."""
        if not isinstance(links, list) or not links:
            raise SimError(f"articulated object {obj!r} needs links")
        out, names = [], set()
        for i, ln in enumerate(links):
            ln = dict(ln)
            nm = str(ln.get("name") or "")
            if not re.match(r"^[A-Za-z0-9_-]{1,40}$", nm) or nm in names:
                raise SimError(f"{obj}: link names are unique letters, digits, _ or - (got {nm!r})")
            parent = ln.get("parent")
            if i == 0:
                if parent is not None or ln.get("joint"):
                    raise SimError(f"{obj}: the first link is the root: no parent, no joint")
            elif parent not in names:
                raise SimError(f"{obj}/{nm}: parent must be an earlier link (got {parent!r})")
            j = ln.get("joint")
            if j is not None:
                j = j_in = dict(j)
                if j.get("type") not in JOINT_TYPES:
                    raise SimError(f"{obj}/{nm}: joint type is slide or hinge")
                axis = [float(v) for v in j.get("axis", [1, 0, 0])]
                if len(axis) != 3 or not np.linalg.norm(axis) > 0:
                    raise SimError(f"{obj}/{nm}: joint axis is a non-zero [x, y, z]")
                rng = j.get("range")
                if rng is not None:
                    rng = [float(v) for v in rng]
                    if len(rng) != 2 or not rng[0] < rng[1]:
                        raise SimError(f"{obj}/{nm}: joint range is [lo, hi], lo < hi (m or rad)")
                j = {"type": j["type"], "axis": axis, **({"range": rng} if rng else {}),
                     "pos": [float(v) for v in j.get("pos", [0, 0, 0])],
                     "damping": float(j.get("damping", 2.0)), "frictionloss": float(j.get("frictionloss", 0.0))}
                if j["damping"] < 0 or j["frictionloss"] < 0:
                    raise SimError(f"{obj}/{nm}: damping and frictionloss are >= 0")
                if j_in.get("drive") is not None:
                    j["drive"] = self._check_drive(f"{obj}/{nm}", j_in["drive"])
                if j_in.get("ratchet") is not None:
                    if "drive" in j:
                        raise SimError(f"{obj}/{nm}: a joint has a drive or a ratchet, not both")
                    j["ratchet"] = self._check_ratchet(f"{obj}/{nm}", j_in["ratchet"])
                if j_in.get("qvel0") is not None:          # its speed at load and after every reset
                    v = j_in["qvel0"]
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                        raise SimError(f"{obj}/{nm}: qvel0 is a finite number (rad/s or m/s)")
                    j["qvel0"] = float(v)
                for k in ("stiffness", "springref"):         # a spring toward springref (e.g. a door closer)
                    v = j_in.get(k)
                    if v is None:
                        continue
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                            or (k == "stiffness" and v < 0):
                        raise SimError(f"{obj}/{nm}: {k} is a finite number{' >= 0' if k == 'stiffness' else ''}")
                    j[k] = float(v)
                if "springref" in j and not j.get("stiffness"):
                    raise SimError(f"{obj}/{nm}: springref needs a stiffness > 0")
                if j_in.get("mimic") is not None:         # held at the position of an earlier link's joint
                    lead = next((x for x in out if x["name"] == j_in["mimic"]), None)
                    if lead is None or (lead.get("joint") or {}).get("type") != j["type"]:
                        raise SimError(f"{obj}/{nm}: mimic names an earlier link with a {j['type']} joint")
                    j["mimic"] = lead["name"]
            geoms = []
            for g in ln.get("geoms") or []:
                g = dict(g)
                gs = g.get("shape", "box")
                geoms.append({"shape": gs, **self._check_shape(g, gs),
                              "pos": [float(v) for v in g.get("pos", [0, 0, 0])],
                              "rpy": [float(v) for v in g.get("rpy", [0, 0, 0])],
                              "mass": float(g.get("mass", 0.2)),
                              **({"rgba": [float(v) for v in g["rgba"]]} if g.get("rgba") else {})})
                if not geoms[-1]["mass"] > 0:
                    raise SimError(f"{obj}/{nm}: a part's mass is > 0 (kg)")
            if not geoms:
                raise SimError(f"{obj}/{nm}: a link needs geoms")
            out.append({"name": nm, **({"parent": parent} if parent is not None else {}),
                        "pos": [float(v) for v in ln.get("pos", [0, 0, 0])],
                        "rpy": [float(v) for v in ln.get("rpy", [0, 0, 0])],
                        **({"joint": j} if j else {}), "geoms": geoms})
            names.add(nm)
        return out

    @staticmethod
    def _check_drive(where: str, dr) -> dict:
        """A joint's drive: a velocity servo (MuJoCo velocity actuator) holding ``velocity`` (rad/s or m/s) with up to
        ``max_torque`` (N m or N) at ``gain`` (N m s/rad or N s/m of torque per unit of speed error)."""
        if not isinstance(dr, dict):
            raise SimError(f"{where}: drive is {{velocity, max_torque, gain}}")
        try:
            out = {"velocity": float(dr["velocity"]), "max_torque": float(dr["max_torque"]),
                   "gain": float(dr.get("gain", DRIVE_GAIN))}
        except (KeyError, TypeError, ValueError):
            raise SimError(f"{where}: drive needs a numeric velocity and max_torque") from None
        if not math.isfinite(out["velocity"]) or not out["max_torque"] > 0 or not out["gain"] > 0 \
                or not math.isfinite(out["max_torque"] + out["gain"]):
            raise SimError(f"{where}: drive velocity is finite, max_torque and gain are > 0")
        return out

    @staticmethod
    def _check_ratchet(where: str, rt) -> dict:
        """A joint's ratchet (a one-way clutch): the joint moves freely in ``direction`` (1 or -1 along its axis) and
        is held against the other way with up to ``max_torque`` (N m or N): a velocity servo at 0 whose force acts
        one way only, ``gain`` N m s/rad (N s/m) per unit of reverse speed."""
        if not isinstance(rt, dict):
            raise SimError(f"{where}: ratchet is {{direction, max_torque, gain}}")
        try:
            out = {"direction": rt["direction"], "max_torque": float(rt["max_torque"]),
                   "gain": float(rt.get("gain", RATCHET_GAIN))}
        except (KeyError, TypeError, ValueError):
            raise SimError(f"{where}: ratchet needs a direction (1 or -1) and a numeric max_torque") from None
        if out["direction"] not in (1, -1) or isinstance(out["direction"], bool) or not out["max_torque"] > 0 \
                or not out["gain"] > 0 or not math.isfinite(out["max_torque"] + out["gain"]):
            raise SimError(f"{where}: ratchet direction is 1 or -1, max_torque and gain are finite and > 0")
        out["direction"] = int(out["direction"])
        return out

    def _add_part(self, body, g: dict, rgba) -> None:
        """One primitive of an object on ``body``, colliding with the robot and other objects."""
        if g["shape"] == "box":
            mg = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[v / 2 for v in g["size"]], mass=g["mass"],
                               rgba=g.get("rgba", rgba))
        else:
            mg = body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[g["radius"], g["length"] / 2, 0],
                               mass=g["mass"], rgba=g.get("rgba", rgba))
        if "pos" in g:
            mg.pos, mg.quat = g["pos"], rpy_quat(g["rpy"])
        mg.contype, mg.conaffinity, mg.friction = WORLD_CONTYPE, WORLD_CONAFFINITY, g["friction"]
        mg.condim = int(g.get("condim") or ((self.cfg.get("contact") or {}).get("objects") or {}).get("condim", 3))

    def _spec_object(self, o: dict) -> None:
        if o["name"] in self.objects:
            raise SimError(f"object {o['name']!r} exists")
        b = self.spec.worldbody.add_body(name=f"obj_{o['name']}", pos=o["xyz"], quat=rpy_quat(o["rpy"]))
        if not o.get("fixed"):                       # fixed: welded to the world (furniture)
            fj = b.add_freejoint()
            fj.name = f"obj_{o['name']}_free"
        if o["shape"] != "articulated":
            self._add_part(b, {k: o[k] for k in ("shape", "size", "radius", "length", "mass", "friction", "condim")
                                if k in o},
                           o["rgba"])
            self.objects[o["name"]] = o
            return
        bodies = {}
        for ln in o["links"]:
            if "parent" not in ln:                  # the root: the object's own body
                body = b
            else:
                body = bodies[ln["parent"]].add_body(name=f"obj_{o['name']}/{ln['name']}", pos=ln["pos"],
                                                     quat=rpy_quat(ln["rpy"]))
            if ln.get("joint"):
                j = ln["joint"]
                mj = body.add_joint(name=f"obj_{o['name']}/{ln['name']}", type=JOINT_TYPES[j["type"]],
                                    axis=j["axis"], pos=j["pos"], damping=j["damping"],
                                    frictionloss=j["frictionloss"])
                if "range" in j:
                    mj.limited, mj.range = mujoco.mjtLimited.mjLIMITED_TRUE, j["range"]
                if j.get("stiffness"):              # a spring: -stiffness (q - springref)
                    mj.stiffness, mj.springref = [j["stiffness"], 0.0, 0.0], j.get("springref", 0.0)
                if "drive" in j:                    # a velocity servo; its ctrl (the velocity) is set by _drive
                    self._servo(self.spec, mj.name, mj.name, 0.0, j["drive"]["gain"], j["drive"]["max_torque"],
                                velocity=True)
                if "ratchet" in j:                  # a velocity servo at 0 that only pushes in its direction
                    rt = j["ratchet"]
                    a = self._servo(self.spec, f"{mj.name}/ratchet", mj.name, 0.0, rt["gain"], rt["max_torque"],
                                    velocity=True)
                    a.forcerange = [0.0, rt["max_torque"]] if rt["direction"] > 0 else [-rt["max_torque"], 0.0]
                if "mimic" in j:                    # q = q of the leader (a joint equality)
                    e = self.spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name=mj.name, name1=mj.name,
                                               name2=f"obj_{o['name']}/{j['mimic']}")
                    e.data[:5] = [0.0, 1.0, 0.0, 0.0, 0.0]
            for g in ln["geoms"]:
                self._add_part(body, {**g, "friction": o["friction"], "condim": o.get("condim")}, o["rgba"])
            bodies[ln["name"]] = body
        self.objects[o["name"]] = o

    def _unspec(self, name: str) -> None:
        """Delete an object from the spec: its body tree, its joints' drives and mimics."""
        for a in list(self.spec.actuators) + list(self.spec.equalities):
            if (a.name or "").startswith(f"obj_{name}/"):
                self.spec.delete(a)
        self.spec.delete(self.spec.body(f"obj_{name}"))

    def _drive(self) -> None:
        """The driven object joints' velocity references (after a compile or a reset zeroes ctrl)."""
        for a, v in self.obj_drives:
            self.d.ctrl[a] = v

    def _spin(self, names=None) -> None:
        """Start the object joints that have a ``qvel0`` at that speed (every object's, or those of ``names``): at
        load and after every reset (mj_resetData zeroes every velocity)."""
        for name, spins in self.obj_qvel0.items():
            if names is None or name in names:
                for adr, v in spins:
                    self.d.qvel[adr] = v

    def _recompile(self) -> None:
        self.m, self.d = self.spec.recompile(self.m, self.d)
        self._index()
        self._drive()
        mujoco.mj_forward(self.m, self.d)
        self.generation += 1

    def add_object(self, o: dict) -> dict:
        o = self._check_object(o)
        with self.lock:
            self._spec_object(o)
            try:
                self._recompile()
            except Exception:
                self._unspec(o["name"])
                del self.objects[o["name"]]
                raise
            self._place(o["name"], o["xyz"], rpy_quat(o["rpy"]))
            self._spin([o["name"]])
            return self.object_state(o["name"])

    def remove_object(self, name: str) -> None:
        with self.lock:
            if name not in self.objects:
                raise KeyError(f"no object {name!r}")
            self._unspec(name)
            del self.objects[name]
            self.wrenches = []
            self._recompile()

    def _place(self, name: str, xyz, quat) -> None:
        b, qa, va = self.obj_idx[name]
        if qa is None:                                # fixed: move the body itself (model and spec, for recompiles)
            self.m.body_pos[b], self.m.body_quat[b] = xyz, quat
            sb = self.spec.body(f"obj_{name}")
            sb.pos, sb.quat = list(xyz), list(quat)
            mujoco.mj_forward(self.m, self.d)
            return
        self.d.qpos[qa:qa + 3] = xyz
        self.d.qpos[qa + 3:qa + 7] = quat
        self.d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def move_object(self, name: str, xyz, rpy=None, yaw=None) -> dict:
        """Teleport an object (privileged): its pose set, its velocity zeroed."""
        with self.lock:
            if name not in self.objects:
                raise KeyError(f"no object {name!r}")
            rpy = rpy if rpy is not None else [0.0, 0.0, float(yaw or 0.0)]
            self._place(name, [float(v) for v in xyz], rpy_quat(rpy))
            return self.object_state(name)

    def object_state(self, name: str) -> dict:
        o = self.objects[name]
        b, qa, va = self.obj_idx[name]
        out = {k: o[k] for k in ("name", "shape", "size", "radius", "length", "mass", "fixed", "rgba", "condim",
                                   "links")
               if k in o}
        if name in self.obj_joints:
            out["joints"] = {ln: round(float(self.d.qpos[qa_]), 6) for ln, (qa_, _) in self.obj_joints[name].items()}
        if qa is None:
            out["xyz"] = [round(float(v), 6) for v in self.d.xpos[b]]
            out["rpy"] = [round(v, 6) for v in quat_rpy(self.d.xquat[b])]
            out["speed"] = 0.0
            return out
        out["xyz"] = [round(float(v), 6) for v in self.d.qpos[qa:qa + 3]]
        out["rpy"] = [round(v, 6) for v in quat_rpy(self.d.qpos[qa + 3:qa + 7])]
        out["speed"] = round(float(np.linalg.norm(self.d.qvel[va:va + 3])), 6)
        return out

    def scene(self) -> dict:
        with self.lock:
            return {"objects": [self.object_state(n) for n in self.objects]}

    def load_scene(self, objects: list) -> dict:
        """Replace every object (one recompile)."""
        new = [self._check_object(o) for o in objects]
        if len({o["name"] for o in new}) != len(new):
            raise SimError("object names must be unique")
        with self.lock:
            for n in list(self.objects):
                self._unspec(n)
            self.objects = {}
            for o in new:
                self._spec_object(o)
            self.wrenches = []
            self._recompile()
            for o in new:
                self._place(o["name"], o["xyz"], rpy_quat(o["rpy"]))
            self._spin()
            return self.scene()

    # -- state reset -----------------------------------------------------------------------------------

    def reset(self, start_scene: bool = False, count: bool = True) -> int:
        """Time 0, the robot at its start pose, objects where they were added, every command dropped;
        the arm's motors keep their enable state (and fault), as real motors would.
        ``start_scene``: the scene the world started with (the default tabletop + config objects) instead.
        Every reset increments ``reset_seq`` (in /state and every robot_state.v1 record: the headset re-anchors its
        AR scene on a change; ``count=False`` only for the world's own initial reset); returns it."""
        if start_scene:
            self.load_scene(self.start_objects())
        with self.lock:
            m, d = self.m, self.d
            mujoco.mj_resetData(m, d)
            self._drive()
            st = self.cfg["base"]["start"]
            d.qpos[self.base_q:self.base_q + 3] = [float(v) for v in st["xyz"]]
            d.qpos[self.base_q + 3:self.base_q + 7] = yaw_quat(float(st.get("yaw", 0.0)))
            for i, mod in enumerate(self.modules):
                mod.__init__(mod.name)
            prev = dict(self.arms)
            for name, ix in self.arm_ix.items():
                # the arm's motors don't power off on a reset (real ones wouldn't): a fresh Arm settles the
                # pose (motors off, so no watchdog), then the enable state and fault carry over below
                self.arms[name] = Arm(self.arm_cfg(name)["start_q"])
                d.qpos[ix.q] = self.arms[name].q_ref
                if "start_gap_m" in self.arm_cfg(name):
                    gap = float(self.arm_cfg(name)["start_gap_m"])
                    gt = self.gripper(name)
                    if not 0 <= gap <= 2 * gt.travel:
                        raise SimError(f"{name}: start_gap_m outside jaw travel")
                    d.qpos[ix.finger_q] = gap / 2
                    self.arms[name].g_ref = -gap / gt.gap_per_rad
            for name, o in self.objects.items():
                b, qa, _ = self.obj_idx[name]
                if qa is None:
                    m.body_pos[b], m.body_quat[b] = o["xyz"], rpy_quat(o["rpy"])
                    sb = self.spec.body(f"obj_{name}")
                    sb.pos, sb.quat = list(o["xyz"]), list(rpy_quat(o["rpy"]))
                    continue
                d.qpos[qa:qa + 3] = o["xyz"]
                d.qpos[qa + 3:qa + 7] = rpy_quat(o["rpy"])
            self.wrenches = []
            mujoco.mj_forward(m, d)
            self._settling = True
            try:
                self._settle()
            finally:
                self._settling = False
            self._spin()                     # after the settle: at time 0 those joints are at 0 and at their qvel0
            for name, old in prev.items():
                a = self.arms[name]
                a.enabled, a.g_enabled, a.fault, a.frames = old.enabled, old.g_enabled, old.fault, old.frames
                a.last_frame = 0.0       # the clock restarted at 0: the watchdog counts from the reset
            if count:
                self.reset_seq += 1
            return self.reset_seq

    def _settle(self) -> None:
        """Let the base sink onto its soft contacts (0.3 s of physics) and restart the clock at 0."""
        for _ in range(int(0.3 / self.m.opt.timestep)):
            self._control()
            mujoco.mj_step(self.m, self.d)
        self.d.time = 0.0
        if self.running:
            self._anchor = (time.monotonic(), 0.0)

    # -- control (every physics step, lock held) -----------------------------------------------------

    def _control(self) -> None:
        m, d = self.m, self.d
        dt = m.opt.timestep
        bc = self.cfg["base"]
        if d.time - self.swerve_last > self.timing["swerve_heartbeat"]:   # no setpoints: the SPARKs' heartbeat is gone
            for mod in self.modules:
                mod.steer_on = mod.drive_on = False
        L = self.limits
        rate, vmax, amax = L["steer_rate_max"], L["wheel_speed_max"], L["wheel_accel_max"]
        for mod, ix in zip(self.modules, self.mod):
            if mod.steer_on:
                err = wrap(mod.steer_goal - wrap(mod.steer_ref))
                mod.steer_ref += max(-rate * dt, min(rate * dt, err))
            d.ctrl[ix["sa"]] = mod.steer_ref
            r = ix["r"]
            if mod.drive_on:
                goal = max(-vmax, min(vmax, mod.drive_goal))
                mod.speed_ref += max(-amax * dt, min(amax * dt, goal - mod.speed_ref))
                m.actuator_gainprm[ix["wa"], 0] = bc["wheel"]["kv"]
                m.actuator_biasprm[ix["wa"], 2] = -bc["wheel"]["kv"]
                d.ctrl[ix["wa"]] = mod.speed_ref / r
            else:                                     # coasting: no torque, the reference follows the wheel
                mod.speed_ref = float(d.qvel[ix["wv"]]) * r
                m.actuator_gainprm[ix["wa"], 0] = 0.0
                m.actuator_biasprm[ix["wa"], 2] = 0.0
        for w in self.wrenches:
            if d.time >= w[1]:
                d.xfrc_applied[w[0]] = 0.0
        self.wrenches = [w for w in self.wrenches if d.time < w[1]]
        for w in self.wrenches:
            d.xfrc_applied[w[0]] = w[2]
        for name in self.arm_ix:
            self._arm_control(dt, name)

    def _arm_control(self, dt: float, name: Optional[str] = None) -> None:
        name, a, ix = self._arm(name)
        d, ac = self.d, self.arm_cfg(name)
        if a.enabled and d.time - a.last_frame > self.timing.get("arm_watchdogs", {}).get(name, self.timing["arm_watchdog"]):
            a.enabled, a.g_enabled, a.fault = False, False, 0xD
        if self.dynamic:
            self._arm_dynamic(name)
            return
        if a.enabled and a.cmd is not None:
            q, _, kp, _, _ = a.cmd
            target = np.where(kp > 0, q, a.q_ref)     # kp = 0 (floating): hold where it is
            vmax = self.arm_limits(name)["joint_speed_max"] * dt
            a.q_ref = a.q_ref + np.clip(target - a.q_ref, -vmax, vmax)
        d.ctrl[ix.a] = a.q_ref
        d.qfrc_applied[ix.v] = d.qfrc_bias[ix.v]      # gravity / bias feedforward
        gt = self.gripper(name)
        if a.enabled and a.g_enabled and a.gcmd is not None:
            g_q, _, g_kp, _, g_tau = a.gcmd
            goal = g_q if g_kp > 0 else (0.0 if g_tau > 0 else gt.open_rad if g_tau < 0 else a.g_ref)
            gs = float(ac["gripper_speed"]) * dt
            a.g_ref = min(0.0, max(gt.open_rad, a.g_ref + max(-gs, min(gs, goal - a.g_ref))))
        d.ctrl[ix.finger_a] = min(gt.travel, max(0.0, -a.g_ref * gt.pitch_radius))

    def _arm_dynamic(self, name: Optional[str] = None) -> None:
        """fidelity dynamic: each motor applies its latest MIT frame (after ``command_delay``) as joint torque,
        tau = kp (q - q_m) + kd (qd - qd_m) + tau_ff, clamped at its torque limit (the actuator's forcerange). The
        law is the affine actuator force ctrl + biasprm[1] q + biasprm[2] qd, so the integrator treats kd implicitly
        (the wrist's kd 2 on its ~1e-3 kg m^2 would be unstable explicitly at 1 kHz). Off, disabled, watchdog: zero
        torque. A joint sent kp = 0 floats (kd and tau_ff only). Per arm (``name``; default the primary)."""
        name, a, ix = self._arm(name)
        m, d = self.m, self.d
        while a.pending and a.pending[0][0] <= d.time + 1e-9:
            _, cmd, gcmd = a.pending.popleft()
            a.cmd = cmd
            if gcmd is not None:
                a.gcmd = gcmd
        q_m = d.qpos[ix.q]
        if self._settling:                # a reset puts the arm at its start pose: held there, as a teleport
            sc = self.arm_cfg(name)["servo"]
            nj = len(ix.joints)
            q, qd, tau = a.q_ref, np.zeros(nj), d.qfrc_bias[ix.v].copy()
            kp, kd = np.full(nj, float(sc["kp"])), np.full(nj, float(sc["kv"]))
        elif a.enabled and a.cmd is not None:
            q, qd, kp, kd, tau = a.cmd
            a.q_ref = np.where(kp != 0, q, q_m)
        else:
            q = qd = kp = kd = tau = np.zeros(len(ix.joints))
            a.q_ref = q_m.copy()
        m.actuator_biasprm[ix.a, 1] = -kp
        m.actuator_biasprm[ix.a, 2] = -kd
        d.ctrl[ix.a] = np.where(kp != 0, kp * q, 0.0) + kd * qd + tau
        # the gripper motor on the left finger: q = -x / r, so tau = C - kp q - kd qd is the finger force -tau / r
        r = self.gripper(name).pitch_radius
        if a.enabled and a.g_enabled and a.gcmd is not None and not self._settling:
            g_q, g_qd, g_kp, g_kd, g_tau = a.gcmd
            a.g_ref = g_q if g_kp != 0 else -float(d.qpos[ix.finger_q]) / r
        else:
            g_q = g_qd = g_kp = g_kd = g_tau = 0.0
        c = (g_kp * g_q if g_kp != 0 else 0.0) + g_kd * g_qd + g_tau
        m.actuator_biasprm[ix.finger_a, 1] = -g_kp / r ** 2
        m.actuator_biasprm[ix.finger_a, 2] = -g_kd / r ** 2
        d.ctrl[ix.finger_a] = -c / r

    # -- time ------------------------------------------------------------------------------------------

    def step(self, n: int = 1) -> float:
        """Advance ``n`` physics steps (any time; meant for paused / stepped mode). Returns the sim time."""
        with self.lock:
            for _ in range(int(n)):
                self._control()
                mujoco.mj_step(self.m, self.d)
                self._sample_imu(time.monotonic())
            self.steps += int(n)
            return float(self.d.time)

    def step_for(self, seconds: float) -> float:
        return self.step(max(1, int(round(seconds / self.m.opt.timestep))))

    @property
    def t(self) -> float:
        return float(self.d.time)

    def run(self, rtf: Optional[float] = None) -> None:
        if rtf is not None:
            if not 0 < float(rtf) <= 100:
                raise SimError("rtf must be within (0, 100]")
            self.rtf = float(rtf)
        with self.lock:
            self._anchor = (time.monotonic(), float(self.d.time))
            self.running = True
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="sim-physics", daemon=True)
            self._thread.start()

    def pause(self) -> None:
        with self.lock:                                # the physics thread finishes its batch first
            self.running = False

    def close(self) -> None:
        self.running = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        from ..common import realtime
        self.realtime = realtime.make_realtime(realtime.PRIO_ESTIMATE, "sim physics loop")   # macOS: no App Nap
        dt = self.m.opt.timestep
        while not self._stop.is_set():
            if not self.running:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            with self.lock:
                if not self.running:                   # paused while this thread waited for the lock
                    continue
                w0, s0 = self._anchor
                behind = s0 + (now - w0) * self.rtf - float(self.d.time)
                n = int(behind / dt)
                if behind > 0.1 * self.rtf:            # the physics cannot keep up: drop the backlog
                    self.behind += 1
                    self._anchor = (now, float(self.d.time))
                    n = int(0.01 / dt)
                w0, s0 = self._anchor
                for _ in range(min(n, 20)):
                    self._control()
                    mujoco.mj_step(self.m, self.d)
                    self._sample_imu(w0 + (float(self.d.time) - s0) / self.rtf)    # the host time it stands for
                self.steps += min(n, 20)
            self._measure(now)
            if n < 20:
                time.sleep(0.0005)

    def _measure(self, now: float) -> None:
        w, s, t, _ = self._rate
        if now - w >= 1.0:
            self.step_rate = (self.steps - s) / (now - w)
            self.rtf_measured = (float(self.d.time) - t) / (now - w)
            self._rate = (now, self.steps, float(self.d.time), self.step_rate)

    # -- IMU ---------------------------------------------------------------------------------------------

    def _sample_imu(self, t_host: float) -> None:
        """After a physics step (lock held): one sample per IMU (MuJoCo's accelerometer: specific force, so
        +9.81 m/s^2 up at rest; gyro: angular velocity; both in the IMU link's frame)."""
        if not self.imu_adr:
            return
        sd = self.d.sensordata
        t = float(self.d.time)
        self.imu_seq += 1
        for cam, (a, g) in self.imu_adr.items():
            buf = self.imu.get(cam)
            if buf is None:
                buf = self.imu[cam] = collections.deque(maxlen=IMU_BUFFER)
            buf.append((self.imu_seq, t_host, t, float(sd[a]), float(sd[a + 1]), float(sd[a + 2]),
                        float(sd[g]), float(sd[g + 1]), float(sd[g + 2])))
        if self.imu_seq % 5 == 0:
            with self.imu_cond:
                self.imu_cond.notify_all()

    def imu_samples(self, cam: str, after: int = 0, wait: float = 0.0) -> list:
        """Samples of ``cam``'s IMU with seq > ``after`` (oldest first), waiting up to ``wait`` s for one."""
        if cam not in self.imu_adr:
            raise SimError(f"camera {cam!r} has no IMU in the sim config")
        end = time.monotonic() + wait
        while True:
            with self.lock:
                buf = self.imu.get(cam) or ()
                out = [s for s in buf if s[0] > after] if buf and buf[-1][0] > after else []
            if out or time.monotonic() >= end:
                return out
            with self.imu_cond:
                self.imu_cond.wait(max(0.0, min(0.05, end - time.monotonic())))

    # -- arm backend -------------------------------------------------------------------------------------

    def arm_op(self, op: str, a: dict, arm: Optional[str] = None) -> dict:
        """One request of an arm backend (``arm``: which arm; None = the primary one)."""
        name, arm, ix = self._arm(arm)
        with self.lock:
            if op == "hello":
                return {"arm": name, "joints": ix.joints, "fidelity": self.fidelity,
                        "reply_latency": float(self.arm_cfg(name)["reply_latency"])}
            if op == "enable":
                arm.enabled = arm.g_enabled = True
                arm.fault = 0
                arm.q_ref = self.d.qpos[ix.q].copy()
                arm.last_frame = float(self.d.time)
                arm.cmd = arm.gcmd = None
                arm.pending.clear()
            elif op == "disable":
                arm.enabled = arm.g_enabled = False
                arm.cmd = arm.gcmd = None
                arm.pending.clear()
            elif op == "gripper_motor":
                arm.g_enabled = bool(a["on"]) and arm.enabled
                if not arm.g_enabled:
                    arm.gcmd = None
            elif op == "check_gripper":
                arm.g_ref = 0.0
                self.d.qpos[ix.finger_q] = 0.0
                self.d.ctrl[ix.finger_a] = 0.0
                if self.dynamic:
                    self.d.qvel[ix.finger_v] = 0.0
            elif op == "send":
                if arm.enabled:
                    cmd = tuple(np.asarray(a[k], float) for k in ("q", "qd", "kp", "kd", "tau"))
                    gcmd = tuple(float(a[k]) for k in ("g_q", "g_qd", "g_kp", "g_kd", "g_tau")) \
                        if a.get("gripper") else None
                    if self.dynamic:                   # the motors apply it after the transport delay
                        delay = float(self.arm_cfg(name)["dynamic"].get("command_delay", 0.0))
                        arm.pending.append((float(self.d.time) + delay, cmd, gcmd))
                    else:
                        arm.cmd = cmd
                        if gcmd is not None:
                            arm.gcmd = gcmd
                    arm.last_frame = float(self.d.time)
                    arm.frames += 1
                return {"t": float(self.d.time)}
            elif op != "read":
                raise SimError(f"unknown arm op {op!r}")
            return self._arm_reading(name)

    def _arm_reading(self, name: Optional[str] = None) -> dict:
        name, arm, ix = self._arm(name)
        d = self.d
        tau = d.actuator_force[ix.a] + d.qfrc_applied[ix.v]
        f = float(d.qpos[ix.finger_q])
        gpr = self.gripper(name).gap_per_rad
        status = [arm.fault or (1 if arm.enabled else 0)] * len(ix.joints) + [1 if arm.g_enabled else 0]
        if self.dynamic:     # the gripper motor's torque, MIT sign (closing > 0): the finger force is -tau / r
            g_tau = -float(d.actuator_force[ix.finger_a]) * gpr / 2
        else:
            g_tau = float(d.actuator_force[ix.finger_a]) * gpr / 2
        return {"t": float(d.time), "q": d.qpos[ix.q].tolist(), "qd": d.qvel[ix.v].tolist(),
                "tau": tau.tolist(), "status": status, "g_q": -2 * f / gpr,
                "g_qd": -2 * float(d.qvel[ix.finger_v]) / gpr,
                "g_tau": g_tau, "q_ref": arm.q_ref.tolist(),
                "g_ref": arm.g_ref}

    def arm_lost(self, arm: Optional[str] = None) -> None:
        """An arm backend's connection closed: like a lost bus, that arm's motors stop being commanded."""
        with self.lock:
            if not self.has_arm:
                return
            a = self._arm(arm)[1]
            if a.enabled:
                a.enabled = a.g_enabled = False
                a.fault = 0xD

    # -- swerve backend --------------------------------------------------------------------------------

    def swerve_op(self, op: str, a: dict) -> dict:
        with self.lock:
            if op == "hello":
                return {"modules": self.module_names, "wheel_radius": [ix["r"] for ix in self.mod]}
            if op != "modules":
                raise SimError(f"unknown swerve op {op!r}")
            byname = {m.name: m for m in self.modules}
            for name, (on, angle) in (a.get("steer") or {}).items():
                mod = byname[name]
                mod.steer_on, mod.steer_goal = bool(on), float(angle)
            for name, (on, speed) in (a.get("drive") or {}).items():
                mod = byname[name]
                mod.drive_on, mod.drive_goal = bool(on), float(speed)
            self.swerve_last = float(self.d.time)
            return {"t": float(self.d.time), **self.module_states()}

    def module_states(self) -> dict:
        d = self.d
        out = {}
        for mod, ix in zip(self.modules, self.mod):
            out[mod.name] = {"steer": wrap(float(d.qpos[ix["sq"]])), "steer_rate": float(d.qvel[ix["sv"]]),
                             "wheel": float(d.qpos[ix["wq"]]), "speed": float(d.qvel[ix["wv"]]) * ix["r"]}
        return {"modules": out}

    # -- privileged physics ------------------------------------------------------------------------------

    def apply_wrench(self, body: str, force, torque, duration: float) -> dict:
        """Add a wrench (world frame, at the body's centre of mass) for ``duration`` s of sim time."""
        with self.lock:
            name = f"obj_{body}" if body in self.objects else ("base_link" if body == "base" else body)
            try:
                bid = self.m.body(name).id
            except KeyError:
                raise KeyError(f"no body {body!r}") from None
            w = np.concatenate([np.asarray(force, float), np.asarray(torque, float)])
            self.wrenches.append([bid, float(self.d.time) + float(duration), w])
            return {"body": name, "until": float(self.d.time) + float(duration)}

    def teleport_base(self, xyz=None, yaw: Optional[float] = None, rpy=None) -> dict:
        with self.lock:
            q = self.d.qpos
            if xyz is not None:
                q[self.base_q:self.base_q + 3] = [float(v) for v in xyz]
            if rpy is not None:
                q[self.base_q + 3:self.base_q + 7] = rpy_quat(rpy)
            elif yaw is not None:
                q[self.base_q + 3:self.base_q + 7] = yaw_quat(float(yaw))
            self.d.qvel[self.base_v:self.base_v + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
            return self.base_state()

    # -- state ---------------------------------------------------------------------------------------

    def base_state(self) -> dict:
        d = self.d
        q = d.qpos[self.base_q:self.base_q + 7]
        v = d.qvel[self.base_v:self.base_v + 6]      # world-frame linear velocity, body-frame angular
        rpy = quat_rpy(q[3:])
        c, s = math.cos(rpy[2]), math.sin(rpy[2])
        return {"xyz": [round(float(x), 6) for x in q[:3]], "rpy": [round(x, 6) for x in rpy],
                "twist": [round(float(c * v[0] + s * v[1]), 6), round(float(-s * v[0] + c * v[1]), 6), round(float(v[5]), 6)]}

    def snapshot(self) -> dict:
        with self.lock:
            out = {"t": round(float(self.d.time), 6), "running": self.running, "rtf": self.rtf,
                   "reset_seq": self.reset_seq,
                   "rtf_measured": round(self.rtf_measured, 3), "step_rate": round(self.step_rate, 1),
                   "steps": self.steps, "behind": self.behind, "base": self.base_state(),
                   "modules": [{"name": mod.name, "steer_on": mod.steer_on, "drive_on": mod.drive_on,
                                "steer_goal": round(mod.steer_goal, 6), "speed_goal": round(mod.drive_goal, 6),
                                **{k: round(v, 6) for k, v in self.module_states()["modules"][mod.name].items()}}
                               for mod in self.modules],
                   "objects": [self.object_state(n) for n in self.objects], "timing": dict(self.timing)}
            arms = {}
            for name, ix in self.arm_ix.items():
                a = self.arms[name]
                arms[name] = {"enabled": a.enabled, "gripper_enabled": a.g_enabled, "fault": a.fault,
                              "q": [round(float(x), 6) for x in self.d.qpos[ix.q]],
                              "q_ref": [round(float(x), 6) for x in a.q_ref],
                              "gap_mm": round(2 * float(self.d.qpos[ix.finger_q]) * 1000, 3), "frames": a.frames}
                if self.gravity_fits.get(name) is not None:
                    arms[name]["gravity_fit"] = self.gravity_fits[name]
            if arms:
                out["arm"] = arms[self.primary_arm]          # the primary arm (one-arm clients)
                out["arms"] = arms
            return out
