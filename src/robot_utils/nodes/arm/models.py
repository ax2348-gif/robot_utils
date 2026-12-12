"""Response models of the arm HTTP API (server.py declares them as ``response_model``).

The handlers return plain dicts (node.py, kin.py, config.py); these models describe them and pass them
through unchanged: fields are declared in the order the dicts are built, keys that are sometimes absent
are optional and the routes use ``response_model_exclude_unset``. Frames: the arm frame is the arm's
URDF ``base_link`` (the underside of its mount plate on joint 1's axis, axes parallel to the robot base;
GET /geometry `frames.arm_in_base` gives its pose in the robot base frame); the robot base frame is the
description node's ``base``. Positions in m, angles in rad unless a name says otherwise (`_deg`, `_mm`).
Time stamps are server time.monotonic() s (the clock of GET /time `mono`).
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, create_model

from ..common.realtime import RealtimeOut
from ..common.server import EStopState, Event, LockOut
from .config import N
from .node import FIELD_DOC, FIELDS, PHASES, SOURCES, STATES, UNITS

ArmState = Literal[tuple(STATES)]
Source = Literal[tuple(SOURCES)]
Phase = Literal[tuple(PHASES)]
STATE_DOC = ("connecting (no bus yet) | uninitialized (connected, never enabled) | initializing (the first enable's "
             "gripper check) | off (motors off: damping) | disabled (motors on, commands refused) | floating (enabled, "
             "gravity compensated, not servoing) | servoing (holding or following a command) | fault (see `error`; "
             "POST /reset).")

# -- poses and IK --------------------------------------------------------------------------------


class PoseOut(BaseModel):
    """A pose: position and orientation, both as a quaternion and as roll / pitch / yaw. The frame is
    given where the pose appears."""
    pos: list[float] = Field(description="[x, y, z] m.")
    quat: list[float] = Field(description="Orientation as a unit quaternion [x, y, z, w].")
    rpy: list[float] = Field(description="The same orientation as [roll, pitch, yaw] rad, fixed X-Y-Z.")


class IKResult(BaseModel):
    """An IK check (nothing moves)."""
    ok: bool = Field(description="A solution within the tolerances (2 mm; the orientation within `max_rot_deg`, "
                                 "default 10°) and the joint limits was found.")
    exact: bool = Field(description="ok, and the orientation also within 1°.")
    q: list[float] = Field(description="Joint angles of the solution (6, rad); when not ok, the closest found.")
    pos_err_mm: float = Field(description="Distance from the requested TCP position to where `q` puts the TCP (mm).")
    rot_err_deg: float = Field(description="Angle between the requested TCP orientation and `q`'s (degrees).")
    within_limits: bool = Field(description="`q` is within every joint's limits.")
    joints_at_limit: list[str] = Field(description="Joints of `q` at (within 0.5° of) or past a limit, e.g. "
                                                   "`joint2`; empty if none.")
    iterations: int = Field(description="Solver iterations used.")
    reason: Optional[str] = Field(description="Why it is not ok, and how to adjust the request; null when ok.")
    nearest: Optional[PoseOut] = Field(description="The TCP pose `q` reaches (arm frame): reachable as is, so a "
                                                   "request can be retried with it.")


class RenderView(BaseModel):
    """The view a picture was drawn with: the request's `render` over the defaults."""
    azimuth_deg: float = Field(description="Direction the view looks from, about +z: 0 = from +x, 90 = from +y.")
    elevation_deg: float = Field(description="0 = level, 90 = from straight above, negative = from below.")
    zoom: float = Field(description="1 = the drawing fits the image; > 1 magnifies about its centre.")
    width: int = Field(description="Image width, px.")
    height: int = Field(description="Image height, px.")


class IKOut(IKResult):
    """POST /ik. `image` and `view` only when the request had `render`."""
    image: Optional[str] = Field(None, description="The query drawn as a PNG, as a data URL "
                                                   "(`data:image/png;base64,...`). Only with `render`.")
    view: Optional[RenderView] = Field(None, description="The view `image` was drawn with. Only with `render`.")


# -- kinematics ----------------------------------------------------------------------------------


class KinematicsOut(BaseModel):
    """Kinematics at one joint configuration (computation only)."""
    q: list[float] = Field(description="The joint angles (6, rad).")
    within_limits: bool = Field(description="`q` is within every joint's limits.")
    tcp: PoseOut = Field(description="TCP pose at `q`, arm frame.")
    frame: Literal["arm", "tcp"] = Field(description="Axes of the Jacobian's rows: the arm frame's (`arm`) or the "
                                                     "TCP's own (`tcp`). A request for `base` answers `arm`.")
    jacobian: list[list[float]] = Field(description="6x6 TCP Jacobian: row r is [vx, vy, vz, wx, wy, wz][r] (m/s, "
                                                    "rad/s of the TCP, in `frame`'s axes), column c is joint c+1 "
                                                    "(per rad/s).")
    w: float = Field(description="Manipulability sqrt(det(J Jᵀ)) of the whole Jacobian: 0 at a singularity.")
    w_lin: float = Field(description="The same for its translational rows only.")
    sigma_min: float = Field(description="Smallest singular value of J: how near a singularity (0 = at one).")
    sigma: list[float] = Field(description="All 6 singular values of J, largest first.")
    lin_sigma: list[float] = Field(description="The 3 singular values of the translational rows, largest first: "
                                               "the semi-axes of the TCP velocity ellipsoid (m/s per rad/s).")
    lin_axes: list[list[float]] = Field(description="The ellipsoid's 3 axis directions (unit vectors in `frame`'s "
                                                    "axes), in the order of `lin_sigma`.")


class KinematicsNow(KinematicsOut):
    """GET /kinematics."""
    which: Literal["measured", "command"] = Field(description="`measured`: at the joint readings; `command`: at the "
                                                              "joint command (only while servoing).")


class KinematicsBatch(BaseModel):
    """POST /kinematics."""
    results: list[KinematicsOut] = Field(description="One per requested configuration, in order.")


class LinksOut(BaseModel):
    """GET /links."""
    frames: list[PoseOut] = Field(description="Pose of each frame named in `names`, arm frame, at the measured "
                                              "joint angles.")
    names: list[str] = Field(description="joint1..jointN (each joint's frame; N = 6 for a reBot, 7 for an OpenArm), "
                                         "end_link (the gripper frame: at the fingertips, midway between the jaws) and "
                                         "tcp.")
    mirror: Optional[bool] = Field(None, description="Present (true) for a mirrored arm (robots/mirror.py): its link "
                                                     "frames are the mirror image's, so drawings mirror ARM_BOXES in y.")
    boxes: Optional[list[list]] = Field(None, description="Present for an arm type other than the reBot (robots/"
                                        "arm_types.py): its boxes to draw, [frame, cx, cy, cz, sx, sy, sz] (mm, "
                                        "axis-aligned in the frame: base, link1..linkN = jointN's frame, end = end_link, "
                                        "finger = a jaw); without it the reBot's ARM_BOXES.")


# -- geometry ------------------------------------------------------------------------------------


class PointBoth(BaseModel):
    """A point in both frames (m)."""
    arm: list[float] = Field(description="[x, y, z] m, arm frame.")
    base: list[float] = Field(description="[x, y, z] m, robot base frame.")


class VectorBoth(BaseModel):
    """A unit direction in both frames."""
    arm: list[float] = Field(description="[x, y, z], arm frame axes.")
    base: list[float] = Field(description="[x, y, z], robot base frame axes.")


class PoseBoth(BaseModel):
    """A pose in both frames."""
    arm: PoseOut = Field(description="In the arm frame.")
    base: PoseOut = Field(description="In the robot base frame.")


class ArmInBase(BaseModel):
    matrix: list[list[float]] = Field(description="4x4 homogeneous transform T: p_base = T p_arm.")
    xyz: list[float] = Field(description="The arm frame's origin in the robot base frame (m).")
    source: str = Field(description="Where the transform came from: the description node's `arm` frame, or the "
                                    "shipped default when that node is unreachable (the text says which).")


class GeomFrames(BaseModel):
    arm_in_base: ArmInBase = Field(description="Pose of the arm frame in the robot base frame.")
    note: str = Field(description="How the two frames relate (fixed text).")


class GeomTcp(PoseBoth):
    """The TCP: the point motion commands target."""
    offset_in_end_link: list[float] = Field(description="Where the TCP sits in end_link (m; default [-0.15, 0, 0]: "
                                                        "0.15 m behind the fingertips).")
    note: str = Field(description="Fixed text.")


class Fingertips(BaseModel):
    left: PointBoth = Field(description="The left jaw's tip on its inner (gripping) face, mid height.")
    right: PointBoth = Field(description="The right jaw's tip, likewise.")
    center: PoseBoth = Field(description="end_link: midway between the tips; x = approach direction, y = jaw "
                                         "travel (left jaw at +y), z = the jaws' height.")
    note: str = Field(description="Fixed text.")


class GeomAxes(BaseModel):
    approach: VectorBoth = Field(description="Out of the gripper, between the jaws (end_link x).")
    jaw_travel: VectorBoth = Field(description="Along the jaws' travel, toward the left jaw (end_link y).")
    up: VectorBoth = Field(description="Across the jaws' height (end_link z).")


class Jaw(BaseModel):
    tip: PointBoth = Field(description="Tip of the jaw on its inner face, mid height.")
    inner_face_center: PointBoth = Field(description="Centre of the inner (gripping) face.")
    inner_face_root: PointBoth = Field(description="Back end of the inner face, where the jaw carriage begins.")
    outer_face_tip: PointBoth = Field(description="Tip of the jaw on its outer face.")
    inward: VectorBoth = Field(description="From this jaw's inner face toward the other jaw.")


class Jaws(BaseModel):
    left: Jaw = Field(description="The jaw at +y of end_link.")
    right: Jaw = Field(description="The jaw at -y of end_link.")


class JawShape(BaseModel):
    """Approximate, from the meshes."""
    grasp_depth: float = Field(description="m: how far an object can sit between the jaws, from the tips back.")
    length: float = Field(description="m: length of a jaw's inner face, tip to root.")
    thickness: float = Field(description="m: thickness of a jaw outward from its inner face.")
    height_root: float = Field(description="m: the jaw's height at its root.")
    height_tip: float = Field(description="m: the jaw's height at its tip.")
    note: str = Field(description="Fixed text.")


class Bounds(BaseModel):
    min: list[float] = Field(description="[x, y, z] m, robot base frame.")
    max: list[float] = Field(description="[x, y, z] m, robot base frame.")


class PastFootprint(BaseModel):
    """m the arm reaches past each side of the robot's square frame (negative: it stays inside by that much)."""
    front: float = Field(description="Past the +x side (m).")
    rear: float = Field(description="Past the -x side (m).")
    left: float = Field(description="Past the +y side (m).")
    right: float = Field(description="Past the -y side (m).")


class Extent(BaseModel):
    arm: Bounds = Field(description="Axis-aligned bounds of every box of the arm, gripper included.")
    gripper: Bounds = Field(description="Axis-aligned bounds of the gripper's boxes (rail, motor block, jaws).")
    past_footprint_m: PastFootprint
    note: str = Field(description="Fixed text (names the frame's side length).")


class Box(BaseModel):
    """One part of the arm as an oriented box (approximate, from the meshes)."""
    name: str = Field(description="The part, e.g. `upper arm`, `left jaw`.")
    link: str = Field(description="What it moves with: `base` (fixed), `link1`..`link5`, `end` (the gripper "
                                  "body) or `finger` (a jaw).")
    center: PointBoth = Field(description="Centre of the box.")
    size_m: list[float] = Field(description="Edge lengths along its three axes (m).")
    axes_base: list[list[float]] = Field(description="The box's three axes (unit vectors, robot base frame), in "
                                                     "the order of `size_m`.")


class GeometryOut(BaseModel):
    """GET / POST /geometry. Every point in both the arm frame and the robot base frame."""
    which: Literal["measured", "q", "ik"] = Field(description="The configuration used: the joint readings, the "
                                                              "request's `q`, or the IK solution of its `pose`.")
    q: list[float] = Field(description="Joint angles used (6, rad).")
    within_limits: bool = Field(description="`q` is within every joint's limits.")
    ik: Optional[IKResult] = Field(description="The IK check of the request's `pose`; null otherwise.")
    gap_mm: float = Field(description="Jaw gap the jaws are placed at (mm).")
    gap_source: str = Field(description="`given` (the request's gap_mm), `measured`, or `unknown (no reading): 0`.")
    frames: GeomFrames
    tcp: GeomTcp
    fingertips: Fingertips
    axes: GeomAxes = Field(description="The gripper's axes.")
    jaws: Jaws
    jaw_shape_m: JawShape
    extent_base: Extent = Field(description="How far the arm reaches, robot base frame.")
    boxes: list[Box] = Field(description="Every part of the arm as an oriented box.")


# -- state ---------------------------------------------------------------------------------------


def _tick_docs() -> dict:
    """GET /fields `doc` spread over the columns it names (j<i> = every joint; `a / b` several columns;
    `a..b` a range of columns)."""
    out = {}

    def resolve(tok, first):
        for cand in (tok, "j<i>_" + tok if first.startswith("j<i>_") else None, first.rsplit("_", 1)[0] + "_" + tok):
            if cand and any(f == cand.replace("<i>", "1") for f in FIELDS):
                return cand
        return None

    for key, doc in FIELD_DOC.items():
        parts = [p.strip() for p in key.split(" / ")]
        names = []
        for p in parts:
            if ".." in p:
                a, b = p.split("..")
                a, b = resolve(a, parts[0]), (resolve(a.rsplit("_", 1)[0] + "_" + b, a) if "_" in a else None) or resolve(b, a)
                if a and b:
                    names += FIELDS[FIELDS.index(a):FIELDS.index(b) + 1]
            elif (n := resolve(p, parts[0])) is not None:
                names.append(n)
        for n in names:
            for i in range(1, N + 1):
                out.setdefault(n.replace("<i>", str(i)), doc)
    return out


_TICK_EXTRA = {
    "t_tick": "server monotonic time of the tick's start, before its read (the data is older: see t_meas, t_meas_mot)", "tick": "ticks since the node started",
    "enabled": "1 while enabled", "motors_on": "1 while the motors are on (off = damping)",
    "estop": "1 while the e-stop is latched", "lease_id": "id of the lease in force (0: none)",
    "seq": "`seq` of the track command in force (0: none)", "overruns": "ticks more than 15 ms after the previous one, since the node started",
    "tick_dt": "time since the previous tick", "motion_id": "id of the current or last planned motion",
    "progress": "of that motion: 0..1 over its planned duration", "g_qd": "gripper motor velocity",
    "g_tau": "gripper motor torque reading", "g_tau_est": "gripper torque the MIT law applies",
    "g_force_max": "squeeze force limit in force", "g_limiting": "1 while the force limit holds the squeeze back",
    "g_status": "gripper motor's Damiao status code", **{f"j{i}_t_mos": "motor driver (MOS) temperature" for i in range(1, N + 1)},
}
_UNIT_WORDS = {"enum": "index (see doc)", "bool": "1 or 0", "count": "count", "id": "id", "": "unitless", "C": "°C"}


def _tick_model():
    docs = _tick_docs()
    fields = {}
    for n, u in zip(FIELDS, UNITS):
        doc = docs.get(n) or _TICK_EXTRA.get(n, "")
        desc = f"{_UNIT_WORDS.get(u, u)}" + (f": {doc}" if doc else "")
        fields[n] = (Optional[float], Field(description=desc + ". null when not available (NaN)."))
    return create_model("TickRow", __doc__="The latest control tick: one stream row, keyed by the column names "
                                           "of GET /fields (same units). Flags are 1 / 0.", **fields)


TickRow = _tick_model()


class FieldsOut(BaseModel):
    """GET /fields: the columns of the binary stream rows."""
    fields: list[str] = Field(description="Column names, in row order.")
    units: list[str] = Field(description="Unit of each column, same order: s, m, rad, rad/s, Nm, N, C (°C), or "
                                         "`bool` (1 / 0), `enum` (an index: see `doc`), `count`, `id`, `` (unitless).")
    doc: dict[str, str] = Field(description="Meanings of the columns, keyed by a column name or a pattern "
                                            "(`j<i>` = joint i, `a / b` = several columns, `a..b` = a range of "
                                            "columns). The same for both channels.")


class GripperOut(BaseModel):
    """The gripper."""
    mode: Literal["holding", "free", "damping"] = Field(description="`holding`: servoing to `goal_mm`; `free`: motor "
                                                                    "on, no gains (after enable, until a gripper "
                                                                    "command); `damping`: motor off (disabled, off).")
    engaged: bool = Field(description="Holding (closed loop on).")
    gap_mm: Optional[float] = Field(description="Measured jaw gap (mm; 0 = closed); null before the first reading.")
    sent_mm: Optional[float] = Field(description="Gap sent to the motor this tick (mm; the force limit may hold it "
                                                 "back from the goal); null unless holding.")
    goal_mm: Optional[float] = Field(description="Gap goal of the last gripper command (mm); null if none yet.")
    max_force_n: float = Field(description="Squeeze force limit in force (N).")
    force_n: Optional[float] = Field(description="Squeeze force applied, estimated (N); null unless holding.")
    demand_n: Optional[float] = Field(description="Squeeze force the position loop asks for before the limit (N); "
                                                  "above max_force_n while limiting; null unless holding.")
    limiting: bool = Field(description="The force limit is holding the squeeze back.")
    gap_max_mm: float = Field(description="Fully open gap (mm).")
    default_max_force_n: float = Field(description="Force limit a command without `max_force_n` gets (N).")


class JointLimits(BaseModel):
    lo: Optional[list[float]] = Field(description="Lower limit per joint (6, rad); null before the model is loaded.")
    hi: Optional[list[float]] = Field(description="Upper limit per joint (6, rad); null before the model is loaded.")


class JointsOut(BaseModel):
    """GET /joints: the latest reading."""
    names: list[str] = Field(description="joint1..joint6, the order of the 6-entry lists.")
    q: list[float] = Field(description="Output encoder angles (rad): the arm's measured pose.")
    q_mot: list[float] = Field(description="Motor-side feedback angles (rad): what each motor's own loop sees.")
    qd: list[float] = Field(description="Motor feedback velocities (rad/s).")
    tau: list[float] = Field(description="Motor feedback torques (Nm).")
    q_cmd: Optional[list[float]] = Field(description="Joint position command (rad); null unless servoing.")
    status: list[float] = Field(description="Damiao status code per motor, 7 entries: joint1..6 then the gripper "
                                            "(1 enabled, 0 disabled, 8 and above a fault).")
    t_mos: list[float] = Field(description="Motor driver (MOS) temperature per motor (°C), 7 entries as `status`.")
    t_rotor: list[float] = Field(description="Motor rotor temperature per motor (°C), 7 entries as `status`.")
    limits: JointLimits = Field(description="Joint limits (rad).")
    t: float = Field(description="When the reading was taken (server monotonic s).")


class TrackingOut(BaseModel):
    """GET /tracking: from the latest control tick. Null where not available (not servoing)."""
    servo: bool = Field(description="The arm is servoing.")
    e_mot: list[Optional[float]] = Field(description="Per joint: command minus motor-side angle (rad), the error "
                                                     "each motor's loop sees; null unless servoing.")
    tau_est: list[Optional[float]] = Field(description="Per joint: torque the motor's control law applies, "
                                                       "estimated (Nm).")
    tau_g: list[Optional[float]] = Field(description="Per joint: gravity feedforward torque (Nm); null while the "
                                                     "motors are off.")
    err_pos_m: Optional[float] = Field(description="Measured TCP vs commanded TCP, position (m).")
    err_rot_rad: Optional[float] = Field(description="Measured TCP vs commanded TCP, orientation (rad).")
    goal_err_pos_m: Optional[float] = Field(description="Commanded TCP vs the goal of the motion in force, "
                                                        "position (m).")
    goal_err_rot_rad: Optional[float] = Field(description="The same, orientation (rad).")
    limited: bool = Field(description="The joint speed limit held the command back this tick.")
    t: float = Field(description="Time of the tick (server monotonic s).")


class GripperGains(BaseModel):
    kp: float = Field(description="Gripper position gain (Nm/rad).")
    kd: float = Field(description="Gripper damping gain (Nm·s/rad).")


class StictionOut(BaseModel):
    """The stiction boost (nodes/arm/stiction.py): a torque toward the command, linear in the MIT error, faded out when
    the joint moves fast."""
    enabled: bool = Field(description="On (the file's `enabled`).")
    torque: list[float] = Field(description="Per joint: the boost at full strength (Nm).")
    e_on: list[float] = Field(description="Per joint: |q_cmd - q_mot| where it starts, linear from here (rad).")
    e_full: list[float] = Field(description="Per joint: where it is full, capped beyond (rad).")
    v_still: float = Field(description="The low-passed |qd| below this: full (rad/s).")
    v_off: float = Field(description="Above this: none (rad/s).")
    v_tau: float = Field(description="The |qd| low-pass time constant (s).")
    i_max: Optional[list[float]] = Field(None, description="Per joint: the integral term's bound (Nm); null: none.")
    i_time: Optional[float] = Field(None, description="The integral term: s from 0 to i_max at full rate.")
    i_shrink: Optional[bool] = Field(None, description="The integral term scaled by min(1, |e_t| / |e_t-1|) each tick.")
    e_tau: Optional[float] = Field(None, description="s: the boost and the integral read the error low-passed over this (0: raw).")
    i_floor: Optional[list[float]] = Field(None, description="Per joint: the integral's resting magnitude (its moving friction, N m); null: 0.")


class RippleOut(BaseModel):
    """The angle-locked ripple compensation (nodes/arm/ripple.py): a feedforward torque per joint at the motor-side
    angle, faded out at speed, capped at amp_max."""
    enabled: bool = Field(description="On (the file's `enabled`).")
    scale: float = Field(description="0..1: the share of the fit applied.")
    period: list[float] = Field(description="Per joint: the ripple's period at the output (rad).")
    amp: list[float] = Field(description="Per joint: the fitted amplitude before scale (N m; 0: none).")
    phase: list[float] = Field(description="Per joint: phase (rad).")
    v_still: float = Field(description="The low-passed |qd| below this: full (rad/s).")
    v_off: float = Field(description="Above this: none (rad/s).")
    v_tau: float = Field(description="The |qd| low-pass time constant (s).")
    amp_max: float = Field(description="The hard cap per joint (N m; a constant in the code).")


class GainsOut(BaseModel):
    """A gain profile (GET /gains, POST /profile)."""
    name: Literal["soft", "safe"] = Field(description="`soft` (production) or `safe` (debug).")
    file: str = Field(description="The rebot_ctl config file it comes from.")
    kp: list[float] = Field(description="Position gain per joint (6, Nm/rad).")
    kd: list[float] = Field(description="Damping gain per joint (6, Nm·s/rad).")
    gripper: GripperGains
    tau_scale: list[float] = Field(description="Gravity feedforward scale per joint (1 = the model's torque).")
    stiction: Optional[StictionOut] = Field(None, description="The stiction boost of the arm's hardware file; null: none.")
    ripple: Optional[RippleOut] = Field(None, description="The ripple compensation of the arm's hardware file; null: none.")


class SpeedLimits(BaseModel):
    joint_vel: list[float] = Field(description="Joint speed cap per joint (6, rad/s).")
    joint_acc: list[float] = Field(description="Joint acceleration cap per joint (6, rad/s²; limits only increases "
                                               "of commanded speed).")
    lin_vel: float = Field(description="TCP speed for servo moves (m/s).")
    lin_acc: float = Field(description="TCP acceleration for servo moves (m/s²).")
    ang_vel: float = Field(description="TCP angular speed for servo moves (rad/s).")
    ang_acc: float = Field(description="TCP angular acceleration for servo moves (rad/s²).")
    home_vel: float = Field(description="Joint speed of joint-space moves: home, named poses, stow (rad/s).")


class LimitsOut(BaseModel):
    """GET / POST /limits."""
    hard: SpeedLimits = Field(description="Fixed caps (config).")
    soft: SpeedLimits = Field(description="Caps in force: the lease holder may lower them within `hard`; reset "
                                          "when the lease ends.")


class TcpOut(BaseModel):
    """GET / POST /tcp."""
    offset: Optional[list[float]] = Field(description="TCP offset in end_link (m, [x, y, z]); null before the arm "
                                                      "has connected.")


class RequestedGoal(BaseModel):
    """A servo goal that was not exactly reachable: what was asked for (the move goes to `goal`)."""
    pose: PoseOut = Field(description="The requested TCP pose, arm frame.")
    pos_err_mm: float = Field(description="Its distance from the goal used (mm).")
    rot_err_deg: float = Field(description="Its angle from the goal used (degrees).")


class MotionInfo(BaseModel):
    """Details of a planned motion, by kind. Servo: distance_m, angle_rad, clik_unconverged, requested;
    chunk: skipped, n, t0, dt, blend_s; joint-space moves (pose, home, stow): none."""
    distance_m: Optional[float] = Field(None, description="Servo: TCP travel (m).")
    stop_on_contact_mm: Optional[float] = Field(None, description="Servo: the guard asked for (mm; null after a turn in "
                                                                  "place, which has no direction to guard).")
    contact: Optional[dict] = Field(None, description="Servo ended `contact`: `tcp` (m, arm frame, measured at the "
                                                      "stop), `lag_mm`, `t` (server monotonic s).")
    elbow: Optional[str] = Field(None, description="Servo on a redundant arm: the elbow rule the path used.")
    angle_rad: Optional[float] = Field(None, description="Servo: TCP rotation (rad).")
    clik_unconverged: Optional[int] = Field(None, description="Servo: path samples where the path tracker's IK did "
                                                              "not converge (absent for a move of zero length).")
    requested: Optional[RequestedGoal] = Field(None, description="Servo: present when the goal was accepted within "
                                                                 "the IK tolerance rather than exactly.")
    skipped: Optional[int] = Field(None, description="Chunk: poses skipped because they were already due.")
    n: Optional[int] = Field(None, description="Chunk: poses sent.")
    t0: Optional[float] = Field(None, description="Chunk: when poses[0] was due (server monotonic s).")
    dt: Optional[float] = Field(None, description="Chunk: s between poses.")
    blend_s: Optional[float] = Field(None, description="Chunk: blend into it (s).")


class MotionOut(BaseModel):
    """A planned motion (servo, named pose, home, stow, chunk)."""
    id: int = Field(description="Motion id (increasing).")
    kind: Literal["servo", "pose", "home", "stow", "chunk", "trajectory"] = Field(description="`pose`: a named pose (POST /servo "
                                                                                "with `name`).")
    name: Optional[str] = Field(description="Named pose (pose, home, stow); null otherwise.")
    phase: Phase = Field(description="executing → settling → reached | not_reached (chunk: done); or aborted "
                                     "(obstruction, cancel, disable, e-stop, lease end) | preempted (by a newer "
                                     "command) | jammed (static but still pushing: the arm holds where it is; GET /jam) | "
                                     "contact (a servo with stop_on_contact_mm touched something: it holds where "
                                     "it is; info.contact).")
    reason: Optional[str] = Field(description="Why it ended as it did (aborted, preempted, not_reached, jammed); null "
                                              "otherwise.")
    progress: float = Field(description="0..1 over the planned duration.")
    duration: float = Field(description="Planned duration (s).")
    t_start: float = Field(description="Planned start (server monotonic s).")
    t_end_planned: float = Field(description="Planned end (server monotonic s).")
    goal: Optional[PoseOut] = Field(description="Final TCP pose, arm frame.")
    info: MotionInfo


# -- lease / control / motion replies ------------------------------------------------------------


class LeaseHolder(BaseModel):
    """GET /lease (null when nobody holds it)."""
    client: str = Field(description="Name the holder gave.")
    lease_id: int = Field(description="Lease id (increasing).")
    expires_in: float = Field(description="s until it lapses without a renew or command.")


class LeaseAcquired(BaseModel):
    token: str = Field(description="Send as `X-Lease-Token` with every controlling request.")
    client: str = Field(description="Name the holder gave (`anonymous` if none).")
    lease_id: int = Field(description="Lease id (increasing).")
    heartbeat: float = Field(description="s the lease lasts without a renew or command; lapsing disables.")


class LeaseRenewed(BaseModel):
    lease_id: int = Field(description="Lease id.")
    expires_in: float = Field(description="s until it lapses without a renew or command.")


class LeaseReleased(BaseModel):
    released: bool = Field(description="Always true.")


class EnableOut(BaseModel):
    enabled: bool = Field(description="Always true.")
    state: ArmState = Field(description=STATE_DOC)
    initialized: bool = Field(description="The gripper check has run since connecting.")


class DisableOut(BaseModel):
    enabled: bool = Field(description="Always false.")
    state: ArmState = Field(description=STATE_DOC)


class StateWord(BaseModel):
    state: ArmState = Field(description=STATE_DOC)


class StowOut(BaseModel):
    stowed: bool = Field(description="True: already within 3° of home on every joint, the motors are off now. "
                                     "False: homing first (`motion`); the motors go off when it is reached.")
    motion: Optional[MotionOut] = Field(description="The homing motion; null when stowed at once.")


class TrackOut(BaseModel):
    """POST /track."""
    ok: bool = Field(description="The pose was taken as the goal. False: the previous goal stays (`reason`).")
    seq: int = Field(description="The request's `seq`, echoed.")
    ik: Optional[IKResult] = Field(description="The IK solve of the pose; null when the request was refused as "
                                               "stale (older seq).")
    limited: bool = Field(description="The joint speed limit is clipping the command this tick (it lags the goal).")
    twist_scaled: Optional[bool] = Field(None, description="The twist was scaled down to the soft TCP speed limits. "
                                                           "Absent when the request was stale.")
    reason: Optional[str] = Field(description="Why not ok (IK failure, a jump over 20°, stale seq); null when ok.")


class CancelOut(BaseModel):
    cancelled: bool = Field(description="A planned motion was in force and ended (aborted); false if there was "
                                        "none (a track, if any, still ended).")


class ResetOut(StateWord):
    pass


# -- GET /state ----------------------------------------------------------------------------------


class LeaseState(BaseModel):
    held: bool = Field(description="Someone holds the lease.")
    holder: Optional[str] = Field(description="Name the holder gave; null if none.")
    lease_id: Optional[int] = Field(description="Lease id; null if none.")
    expires_in: Optional[float] = Field(description="s until it lapses; null if none.")


class TrackState(BaseModel):
    """The track command in force."""
    seq: int = Field(description="Its `seq`.")
    age: float = Field(description="s since it was sent.")
    goal: PoseOut = Field(description="Its TCP pose, arm frame.")
    twist: Optional[list[float]] = Field(description="Its twist [vx, vy, vz, wx, wy, wz] (m/s, rad/s) after "
                                                     "scaling; null if none.")
    twist_frame: Literal["arm", "tcp"] = Field(description="Axes of the twist.")


class JamConfigOut(BaseModel):
    """Jam detection: a STATIC arm still pushing (the aftermath of a contact, not the instant of it)."""
    bands: list[float] = Field(description="Nm per joint: the residual |measured torque - gravity model| above which a "
                                           "joint counts as pushing.")
    hold_s: float = Field(description="s a residual must stay above its band before it fires.")
    release: float = Field(description="It clears once every residual is below release x its band (hysteresis).")
    static_qd: float = Field(description="rad/s: the arm counts as static while every joint is slower than this (and "
                                         "no motion is executing).")
    settle_s: float = Field(description="s static before judging (after a move ends or stops).")
    response: Literal["hold", "report", "off"] = Field(
        description="hold: the command is pulled to where the arm is (it stops pushing; a planned move ends `jammed`); "
                    "report: an event only; off: not checked. While tracking it only reports.")
    refire: bool = Field(description="Fire again after clearing (e.g. the base keeps pushing the arm in); false = once "
                                     "per command.")


class JamEvent(BaseModel):
    t: float = Field(description="Server time.monotonic() (s) when it fired.")
    wall: float = Field(description="Unix epoch s.")
    joint: int = Field(description="The joint (1-6) furthest over its band.")
    residual_nm: float = Field(description="Its residual, Nm (sign = direction of the push).")
    band_nm: float = Field(description="Its band, Nm.")
    held_s: float = Field(description="s it had been over its band.")
    response: Literal["hold", "report"] = Field(description="What was done.")
    source: str = Field(description="Arm source then (hold, servo, pose, track, ...).")
    residuals_nm: list[float] = Field(description="Every joint's residual, Nm.")
    count: int = Field(description="Jams since the node started.")


class JamState(BaseModel):
    config: JamConfigOut
    active: Optional[JamEvent] = Field(description="The jam in force (until every residual is well under its band); "
                                                   "null if none.")
    count: int = Field(description="Jams since the node started.")
    recent: list[JamEvent] = Field(description="The last 20 jams, oldest first.")


class FeedbackRefresh(BaseModel):
    """Feedback refreshes (a request for a motor's feedback frame, sent with each tick's read requests). A
    Damiao motor answers every MIT frame with a feedback frame too, so a motor sent one needs no refresh: only
    motors sent none since the last read are refreshed (motors off, the gripper in damping, the first read after
    connecting or enabling), and a motor whose last two MIT frames went unanswered (a fallback). Counts since the
    node started."""
    skip: Optional[bool] = Field(description="Refreshes are skipped for motors sent an MIT frame; false: every "
                                             "motor every tick (a motorbridge that does not report the feedback's "
                                             "age); null before connecting.")
    fallbacks: int = Field(description="Refreshes standing in for unanswered MIT frames (or replies to them more "
                                       "than about two ticks late): 0 on firmware that answers them (the first on "
                                       "each connection is also a warning event).")
    fallbacks_by_motor: dict[str, int] = Field(description="`fallbacks` per motor name (`joint1`..`gripper`).")
    refreshes: int = Field(description="Refresh frames sent, every reason.")


class ReplyLatency(BaseModel):
    """From a tick's read requests to the last motor's reply. The next tick collects them about one tick
    (10 ms) later: a reply slower than that is waited for one more tick and counts as missed only if it
    has not arrived by then, so missed reads are not in these numbers (they are in `read_misses`). With the motors on, 50 ms without a complete reading faults the arm."""
    n: int = Field(description="Complete reads the numbers are over.")
    p50_ms: float = Field(description="Median, ms.")
    p99_ms: float = Field(description="99th percentile, ms.")
    max_ms: float = Field(description="Slowest, ms.")
    margin_ms: float = Field(description="Tick period minus p99, ms: under 1 ms is reported as a warning event.")


class JointChannelConfig(BaseModel):
    stale_ms: float = Field(description="ms without a fresh goal before the command ramps to a hold.")
    max_lead_deg: float = Field(description="Degrees a goal may lead the measured pose (any joint); further: dropped.")
    limit_tol_deg: float = Field(description="Degrees a goal may lie outside the joint limits; further: dropped.")


class JointChannelCounts(BaseModel):
    goals: int = Field(description="Goals accepted.")
    keepalives: int = Field(description="Keep-alives accepted.")
    stale: int = Field(description="Times the stream went stale (a ramp to a hold began).")
    sent: int = Field(description="State packets sent.")
    send_errors: int = Field(description="State packets not sent (the client's queue full or its socket gone).")


class JointChannelSession(BaseModel):
    id: int = Field(description="Session id (in every packet).")
    client: str = Field(description="The client's name from its hello.")
    lease_id: int = Field(description="The arm lease the session belongs to (it renews it; it ends with it).")
    address: str = Field(description="The client's bound socket path (state packets go there).")
    age: float = Field(description="s since the session opened.")
    seq: int = Field(description="Newest accepted seq.")
    last_age: Optional[float] = Field(description="s since the newest accepted datagram; null if none yet.")
    paused: bool = Field(description="A planned motion paused the stream: goals are dropped while it is in force; "
                                     "the first goal after it ends resumes.")
    stale: bool = Field(description="No fresh goal within stale_ms: ramping to / holding a hold.")
    counts: JointChannelCounts
    dropped: dict[str, int] = Field(description="Datagrams dropped, by reason (old, addr, not_enabled, paused, "
                                                "nonfinite, limits, gap, no_reading, engage, lead, mode, server: the "
                                                "server process was lost).")


class JointChannelGoal(BaseModel):
    seq: int = Field(description="seq of the stream goal in force.")
    age: Optional[float] = Field(description="s since it arrived; null once its session closed.")
    ramping: bool = Field(description="Stale: the command is ramping to (or holding) a hold.")


class JointChannelOut(BaseModel):
    """The arm's INTERNAL joint channel (docs/arm.md "Internal joint channel"): a robot-local Unix datagram socket
    for on-robot controllers (the whole-body controller). Not part of the public API."""
    socket: Optional[str] = Field(description="Its socket path; null: no joint channel in this node.")
    listening: bool = Field(description="The socket is bound and its receiver runs.")
    config: JointChannelConfig
    session: Optional[JointChannelSession] = Field(description="The open session; null if none.")
    goal: Optional[JointChannelGoal] = Field(description="The stream goal in force (source `stream`); null if none.")
    bad_datagrams: dict[str, int] = Field(description="Datagrams without a session or malformed, by reason (session, "
                                                      "size, magic, version, json, unbound, control).")
    nonfinite_goals: int = Field(description="Non-finite goals the command step held instead (a backstop; any source).")


class TickTime(BaseModel):
    """The last 500 control ticks (the bus read to the row): wall time, the control thread's CPU time (Python running,
    i.e. holding the GIL, or native code) and the rest (off the CPU: waiting for the GIL, for the bus, or
    preempted). In one process with other Python threads, off-CPU time beyond the bus's is GIL waiting."""
    n: int = Field(description="Ticks these numbers cover.")
    wall_p50_ms: float = Field(description="Wall time per tick, median (ms).")
    wall_p99_ms: float = Field(description="Wall time per tick, 99th percentile (ms).")
    wall_max_ms: float = Field(description="Wall time per tick, longest (ms).")
    cpu_p50_ms: float = Field(description="The control thread's CPU time per tick, median (ms).")
    cpu_p99_ms: float = Field(description="The control thread's CPU time per tick, 99th percentile (ms).")
    off_cpu_p50_ms: float = Field(description="Wall minus CPU time per tick, median (ms).")
    off_cpu_p99_ms: float = Field(description="Wall minus CPU time per tick, 99th percentile (ms).")
    off_cpu_max_ms: float = Field(description="Wall minus CPU time per tick, longest (ms).")


class ProcessOut(BaseModel):
    """Where the control loop runs (docs/arm.md "Processes")."""
    mode: Literal["process", "thread"] = Field(description="`process`: the control loop and the bus in their own "
                                                          "process (the default); `thread`: a thread of the server "
                                                          "process (`--control thread`, the old structure).")
    pid: Optional[int] = Field(None, description="The control process's pid (process mode).")
    alive: Optional[bool] = Field(None, description="The control process is running (process mode).")
    fault: Optional[str] = Field(None, description="Why the control process was lost (latched: restart the node); "
                                                   "null if it was not.")
    heartbeat_age: Optional[float] = Field(None, description="s since the control process's last heartbeat.")
    snapshot_age: Optional[float] = Field(None, description="s since the control process published the state this "
                                                            "document is built from (at most ~20 ms while it runs).")
    busy: Optional[str] = Field(None, description="A blocking step the control process announced (connecting, "
                                                  "enabling: the gripper check), its heartbeat excused meanwhile.")
    rows_dropped: Optional[int] = Field(None, description="Stream rows the server process missed (ring overflow).")
    commands_dropped: Optional[int] = Field(None, description="Messages to the control process that could not be sent.")
    service_max_ms: Optional[float] = Field(None, description="The server's longest per-tick service (ms).")
    tick_time: Optional[TickTime] = Field(None, description="How long the control ticks take; null until 50 ticks.")


class ArmStateOut(BaseModel):
    """GET /state (and every /events message). Non-finite numbers are null."""
    state: ArmState = Field(description=STATE_DOC)
    error: Optional[str] = Field(description="The fault or connection error; null if none.")
    sim: bool = Field(description="A simulated arm.")
    initialized: bool = Field(description="The gripper check has run since connecting.")
    enabled: bool = Field(description="Enabled (commands accepted while the motors are on).")
    motors_on: bool = Field(description="Off = damping.")
    servo: bool = Field(description="The arm is servoing (closed loop).")
    gripper_engaged: bool = Field(description="The gripper is holding (closed loop).")
    latched_motor_faults: list[str] = Field(description="Motor faults seen while the motors were off, e.g. "
                                                        "`joint3: over-current`; the next enable clears them.")
    chocked: bool = Field(description="A chock lock refuses enable.")
    locks: list[LockOut] = Field(description="The chocks in force.")
    estop: EStopState
    lease: LeaseState
    source: Source = Field(description="Arm motion source in force (`none` = not servoing; `hold` = holding the "
                                       "last command).")
    track: Optional[TrackState] = Field(description="The track command in force; null unless tracking.")
    motion: Optional[MotionOut] = Field(description="The planned motion in force, or else the last one; null if "
                                                    "none yet.")
    jam: JamState = Field(description="Jam detection (GET /jam).")
    gripper: GripperOut
    profile: str = Field(description="Gain profile in force.")
    profiles: list[str] = Field(description="Gain profiles available.")
    tcp_offset: Optional[list[float]] = Field(description="TCP offset in end_link (m); null before connecting.")
    named_poses: dict[str, list[float]] = Field(description="Named poses (POST /servo `name`): name → 6 joint angles "
                                                            "in DEGREES.")
    named_trajectories: Optional[dict[str, dict[str, Any]]] = Field(None, description="Named trajectories (POST /servo "
                                                              "`trajectory`): name -> {from, via, to, start_tol_deg}: "
                                                              "a fixed path through the via poses, started only within "
                                                              "start_tol_deg of `from` on every joint.")
    stow_near_deg: float = Field(description="Stow turns the motors off at once if every joint is this close to "
                                             "home (degrees).")
    limits: LimitsOut
    twist_timeout: float = Field(description="s a track twist stays in force.")
    lease_heartbeat: float = Field(description="s the lease lasts without a renew or command.")
    loop_hz: Optional[float] = Field(description="Control loop rate over the last ~100 ticks (Hz); null until "
                                                 "there are enough.")
    overruns: int = Field(description="Ticks more than 15 ms after the previous one (the loop runs at 100 Hz), since "
                                      "the node started.")
    late_ticks: int = Field(description="Ticks more than 80 ms after the previous one (each also logged as an event; the "
                                        "motors' own watchdog is 100 ms).")
    read_misses: int = Field(description="Ticks with missed motor replies since the node started.")
    read_misses_by_motor: dict[str, int] = Field(description="Missed replies per motor name (`joint1`..`gripper`).")
    reply_latency: Optional[ReplyLatency] = Field(description="How long the motors take to answer a tick's requests, "
                                                              "over the last 500 complete reads; null on a simulated "
                                                              "arm or with fewer than 50.")
    feedback_refresh: FeedbackRefresh = Field(description="Which motors' feedback frames are requested each tick "
                                                         "(motors sent an MIT frame get theirs as its reply), and "
                                                         "how often a request had to stand in for unanswered MIT "
                                                         "frames.")
    realtime: RealtimeOut = Field(description="How the control loop's thread is scheduled. Without real time, other "
                                              "work on the computer can hold the loop past the motors' 100 ms watchdog.")
    clients: int = Field(description="Open stream / event subscriptions.")
    events: list[Event] = Field(description="The last 20 events, oldest first.")
    joint_channel: JointChannelOut
    latest: Optional[TickRow] = Field(description="The latest control tick; null before the first.")
    server_mono: float = Field(description="Server monotonic s when this was built.")
    process: Optional[ProcessOut] = Field(None, description="Where the control loop runs (docs/arm.md "
                                                            "\"Processes\").")

