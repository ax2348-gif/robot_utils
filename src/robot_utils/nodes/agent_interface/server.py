"""HTTP API of agent (FastAPI). Guide for agents: GET /guide.md (docs/agent_interface.md)."""
from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from importlib import resources
from typing import Any, Literal, Optional

from fastapi import FastAPI, Header, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..common.base_path import Curve
from ..common.hub import RowHub
from ..common.lease import RequestError
from ..common.server import add_base_routes, add_page_routes, node_meta, setup_app, sse
from . import __version__
from . import chat as chatmod
from . import models as M
from .node import AgentNav

Operator = Header(None, alias="X-Operator", description="'human' for the page / a person; omit as an agent.")

TAGS = [
    {"name": "guide", "description": "Read GET /guide.md first."},
    {"name": "session", "description": "Who is driving; enable / disable (= pose_servo + the swerve lease)."},
    {"name": "perception", "description": "READ-ONLY: snapshots, selections, region / plane queries, overlays, BEV."},
    {"name": "planning", "description": "READ-ONLY: path checks and proposals. Nothing moves."},
    {"name": "motion", "description": "The only calls that move the base: explicit goals, plus stop / e-stop."},
    {"name": "arm", "description": "The arm, through this node (it holds the arm lease for the session): planned moves, "
                                   "gripper, IK and geometry checks. Replies are the arm node's, unchanged."},
    {"name": "memory", "description": "Session notes and places, plus operator-selected field memory."},
    {"name": "log", "description": "The dialogue transcript (API boundary), live and per session."},
]

class Shape(BaseModel):
    """A selection of colour-image pixels (u right, v down, origin top left): exactly one of the four."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={"examples": [
        {"point": [320, 240]}, {"disk": [320, 240, 8]}, {"box": [200, 10, 350, 80]},
        {"polygon": [[190, 10], [350, 10], [345, 75], [195, 75]]}]})
    point: Optional[list[float]] = Field(None, min_length=2, max_length=2, description="[u, v]: one pixel.")
    disk: Optional[list[float]] = Field(None, min_length=3, max_length=3, description="[u, v, r]: pixels within r of (u, v).")
    box: Optional[list[float]] = Field(None, min_length=4, max_length=4, description="[u0, v0, u1, v1]: a screen-aligned "
                                                                                     "rectangle (corners).")
    polygon: Optional[list[list[float]]] = Field(None, min_length=3, description="[[u, v], ...]: the pixels inside the "
                                                                                 "outline (3 or more corners, in order).")

    @model_validator(mode="after")
    def _exactly_one(self):
        if sum(v is not None for v in (self.point, self.disk, self.box, self.polygon)) != 1:
            raise ValueError("a selection has exactly one of point, disk, box, polygon")
        return self


def shape_dict(s: Optional[Shape]) -> Optional[dict]:
    return None if s is None else s.model_dump(exclude_none=True)


class Commented(BaseModel):
    comment: str = Field("", description="Optional note for the transcript (why you are doing this).")
    model_config = ConfigDict(extra="forbid")


class SessionIn(Commented):
    agent: str = Field(..., description="Your name, shown in the dialogue.")
    avatar: str = Field("", description="An emoji / short text (<= 16 chars) or a data:image/... URI (<= 64 KiB). Omit for the persona avatar.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"agent": "Claude", "avatar": "🦉"}]})


class CapsIn(BaseModel):
    """Caps below the profile's for this session (each <= the profile's value; `GET /state` shows the profile)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    max_speed: Optional[float] = Field(None, gt=0, description="m/s.")
    max_omega: Optional[float] = Field(None, gt=0, description="rad/s, turn rate.")
    max_accel: Optional[float] = Field(None, gt=0, description="m/s².")
    max_alpha: Optional[float] = Field(None, gt=0, description="rad/s², angular acceleration.")
    max_jerk: Optional[float] = Field(None, gt=0, description="m/s³.")
    max_ang_jerk: Optional[float] = Field(None, gt=0, description="rad/s³.")
    max_distance: Optional[float] = Field(None, gt=0, description="m: the farthest a single goal may be.")
    max_rotation: Optional[float] = Field(None, gt=0, description="rad: the largest turn a single goal may make.")


class EnableIn(Commented):
    caps: Optional[CapsIn] = Field(None, description="Lower any cap of the profile for this session (never raise).")
    base: bool = Field(True, description="Enable the base (pose_servo + the swerve lease). false: leave it as it is.")
    arm: bool = Field(True, description="Enable the arm (this node takes its lease; the arm floats until a move engages "
                                        "it; its first enable after power-up closes the gripper once to check it). "
                                        "false: leave it as it is.")


class GridIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step: Optional[int] = Field(None, ge=2, le=400, description="Grid spacing in colour pixels (look: 100; zoom: chosen "
                                                                "to fit the box).")
    values: Optional[Literal["x", "y", "z", "range", "xz", "xyz"]] = Field(
        None, description="Write the base-frame value of the depth at each grid intersection (m): z = height, x = ahead, "
                          "y = left, range = horizontal distance, xz = ahead and height (with the pixel, a full 3D point), "
                          "xyz = all three. Also returned as numbers (`grid.samples`).")


class ViewIn(Commented):
    camera: str = Field("camera", description="Which camera: `camera` (head) or `wrist_camera` (on the arm's wrist).")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"camera": "wrist_camera"}]})


class LookIn(Commented):
    observe: bool = Field(False, description="Include same-frame fiducial observations in full colour pixels.")
    scale: Optional[float] = Field(None, description="Depth grid = colour x scale; default the node's (0.5); 1.0 = full "
                                   "resolution (slower, briefly applies to every viewer).")
    grid: bool | GridIn = Field(False, description="Draw a labelled pixel grid on the returned image: true (100 px), or "
                                                   "{step, values} to set the spacing and write the depth's base-frame value "
                                                   "(e.g. `z`: a height grid) at each intersection, also returned as `grid.samples`.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"grid": True}, {"grid": {"step": 50, "values": "xz"}, "comment": "distance and height at each grid point"}, {"scale": 1.0, "settle": True}]})
    settle: bool = Field(False, description="Wait (<= 8 s) until the base is not moving before capturing.")


class PlacementIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    xyz: list[float] = Field([0.0, 0.0, 0.0], min_length=3, max_length=3,
                             description="m: move the frame's origin by this, in base axes (|each| <= 0.05).")
    rpy_deg: list[float] = Field([0.0, 0.0, 0.0], min_length=3, max_length=3,
                                 description="degrees: turn the frame about its origin, fixed base axes X, Y, Z (|each| <= 3).")


class SessionGeometryIn(Commented):
    camera: Optional[PlacementIn] = Field(None, description="Correction of the colour camera's pose (omitted: unchanged; "
                                                            "{}: none).")
    arm: Optional[PlacementIn] = Field(None, description="Correction of the arm mount (the arm frame) (omitted: unchanged).")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"camera": {"xyz": [0.01, 0.0, 0.0]}, "comment": "the drawn fingertips sit 1 cm behind the real ones"},
        {"camera": {}, "arm": {}, "comment": "back to the description"}]})


class ZoomIn(Commented):
    snapshot: Optional[str] = Field(None, description="Snapshot id (default: the latest). Nothing is captured.")
    box: Optional[list[float]] = Field(None, min_length=4, max_length=4,
                                       description="[u0, v0, u1, v1] colour pixels to enlarge (default: the whole image).")
    step: Optional[int] = Field(None, ge=2, le=400, description="Grid spacing, colour pixels (default: about 8 lines).")
    values: Optional[Literal["x", "y", "z", "range", "xz", "xyz"]] = Field(None, description="As for look's grid.values.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"box": [380, 260, 500, 350], "values": "xz"}, {"snapshot": "s4", "box": [300, 200, 460, 320], "step": 10}]})


class QueryIn(Commented):
    snapshot: Optional[str] = Field(None, description="Snapshot id (default: the latest).")
    select: Shape = Field(..., description='{"point":[u,v]} | {"disk":[u,v,r]} | {"box":[u0,v0,u1,v1]} | '
                          '{"polygon":[[u,v],...]} in colour-image pixels.')
    exclude: list[Shape] = Field(default_factory=list, description="Shapes removed from the selection.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"select": {"box": [200, 10, 350, 80]}},
        {"select": {"polygon": [[190, 10], [350, 10], [345, 75], [195, 75]]}, "exclude": [{"disk": [260, 30, 12]}]}]})


class PoseIn(Commented):
    frame: str = Field("local", description="local (default: x forward, y left; theta literal) | global (theta: "
                       "shortest turn) | snapshot:<id> (the base at that capture) | place:<name>")
    x: float = Field(0.0, description="m, forward in `frame`.")
    y: float = Field(0.0, description="m, left in `frame`.")
    theta: float = Field(0.0, description="rad, heading in `frame`, counter-clockwise positive.")


class ArmPose(BaseModel):
    """A TCP pose in the arm frame, as the arm node's POST /ik takes it."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    pos: list[float] = Field(min_length=3, max_length=3, description="m, arm frame (the arm's base_link; axes as the base).")
    rpy: Optional[list[float]] = Field(None, min_length=3, max_length=3, description="[roll, pitch, yaw] rad, fixed X-Y-Z.")
    quat: Optional[list[float]] = Field(None, min_length=4, max_length=4, description="[x, y, z, w] (instead of rpy).")


class ArmAt(BaseModel):
    """An arm configuration to imagine (nothing moves): a TCP pose in the arm frame (IK, as the arm node's POST
    /ik), or joint angles; and the gripper gap."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"pose": {"pos": [0.3, 0.0, 0.45], "rpy": [0, 0, 0]}, "gap_mm": 40}]})
    pose: Optional[ArmPose] = Field(None, description="TCP pose in the arm frame (the arm node's GET /geometry says where "
                                                      "its TCP and fingertips are).")
    q: Optional[list[float]] = Field(None, min_length=6, max_length=7, description="Joint angles, rad (one per joint of that arm: 6 on the reBot, 7 on the OpenArm; the arm node checks the count).")
    gap_mm: Optional[float] = Field(None, ge=0, le=60, description="Gripper gap (default: as measured).")
    max_rot_deg: Optional[float] = Field(None, ge=0, le=30, description="As for the arm node's POST /ik.")


class CheckIn(PoseIn):
    curve: Optional[Curve] = Field(None, description="Sampled world-frame spline for one global pose goal.")
    snapshot: Optional[str] = Field(None, description="Check against this snapshot (default: the latest).")
    also_use: Optional[list[str]] = Field(
        None, description="Other snapshots of this session to combine with `snapshot` (coverage and obstacles), in the "
                          "same world frame, e.g. to cover the blind zone from an earlier position. Default: none, only "
                          "`snapshot`. An older view may show the arm or things where they no longer are.")


class PlanCheckIn(CheckIn):
    arm: Optional[ArmAt] = Field(None, description="Imagine the arm at this configuration (default: as it is now).")
    arms: Optional[dict[str, ArmAt]] = Field(None, description="Several arms (GET /arms): imagine each named arm at its "
                                                               "configuration (default: every arm as it is now; `arm` "
                                                               "is the first arm's).")
    view: bool = Field(True, description="Draw the whole robot (base and arm) at the goal into the snapshot (`robot`).")


class GoalIn(CheckIn):
    mode: Optional[Literal["synchronized", "independent"]] = Field(
        None, description="synchronized (default): translation and rotation start and finish together; independent: "
                          "each runs at its own pace.")
    pos_tol: Optional[float] = Field(None, gt=0, description="m: the goal is reached within this distance (default 0.02).")
    heading_tol: Optional[float] = Field(None, gt=0, description="rad: and within this heading (default 0.035).")
    on_reach: Optional[Literal["terminate", "hold"]] = Field(
        None, description="terminate (default): the goal ends when reached; hold: it keeps correcting until replaced or "
                          "stopped.")
    hold_band: Optional[float] = Field(None, gt=0, description="While holding: an axis inside its tolerance moves again "
                                                               "beyond hold_band x tolerance (default 2).")
    speed: Optional[float] = Field(None, gt=0, description="m/s, at most this goal (<= the cap).")
    omega: Optional[float] = Field(None, gt=0, description="rad/s, turn rate (<= the cap).")
    accel: Optional[float] = Field(None, gt=0, description="m/s² (<= the cap).")
    alpha: Optional[float] = Field(None, gt=0, description="rad/s², angular acceleration (<= the cap).")
    jerk: Optional[float] = Field(None, gt=0, description="m/s³ (<= the cap).")
    ang_jerk: Optional[float] = Field(None, gt=0, description="rad/s³ (<= the cap).")
    min_wheel_speed: Optional[float] = Field(None, ge=0, description="m/s: while the base doesn't move, the command is "
                                                                     "raised up to this wheel speed to overcome static "
                                                                     "friction (default 0.08; 0 = off).")
    stall_s: Optional[float] = Field(None, ge=0, description="s without progress before the goal ends as `stalled` "
                                                             "(default 3; 0 = never).")
    reflex: Optional[bool] = Field(
        None, description="true: the stop reflex watches this goal. The operator usually forces it on for every goal "
                          "(`GET /state` reflex.force); then false is overridden and the reply says so.")
    reflex_margin_m: Optional[float] = Field(
        None, gt=0, le=1.0, allow_inf_nan=False,
        description="The gap (m) the stop reflex leaves in front of what it sees, for this goal (default 0.12). "
                    "Braking and latency are added as always; a small margin lets the robot end close to a surface "
                    "(e.g. flush against a wall) and still stop before touching it.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"x": 0.5, "comment": "half a metre forward, toward the gap"},
        {"frame": "snapshot:s3", "x": 1.4, "y": 0.2, "theta": -0.5}]})


class LineIn(Commented):
    snapshot: Optional[str] = Field(None, description="Snapshot id (default: the latest).")
    select: Optional[Shape] = Field(None, description="A selection along the line (a thin polygon on an edge), or ...")
    points: Optional[list[list[float]]] = Field(None, description="... >= 2 colour pixels [[u, v], ...] on the line "
                                                "(each read as the median depth of a 4 px disk). Preferred for edges.")
    exclude: list[Shape] = Field(default_factory=list, description="Shapes removed from the selection.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"points": [[425, 240], [475, 272], [540, 312], [600, 348]], "comment": "table edge beside the robot"}]})


class ApproachIn(Commented):
    query: str = Field(..., description="A plane (or region) query id.")
    standoff: float = Field(1.0, gt=0, le=5, description="m from the surface (plane) / point (region).")
    face: bool = Field(True, description="Turn the proposed goal to face the surface (plane) / point (region).")


class StopIn(Commented):
    reason: str = Field("", description="Why (shown to the human with the latched e-stop).")


class NoteIn(Commented):
    text: str = Field(..., description="The note, kept with this session's memory (`GET /memory`).")


class PlaceIn(PoseIn):
    name: str = Field(..., description="The place's name (use it later as frame `place:<name>`).")
    theta: Optional[float] = Field(None, description="rad, heading to remember (null: the place has no heading).")


# -- the arm (forwarded; the arm node validates fully and answers 422 with `code`, `retry`, `nearest`) ----------

class ArmPose(BaseModel):
    """A TCP pose in the arm frame (axes parallel to the robot base; `GET /arm/geometry` frames.arm_in_base)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False,
                              json_schema_extra={"examples": [{"pos": [0.25, 0.0, 0.2], "rpy": [0.0, 1.57, 0.0]}]})
    pos: list[float] = Field(min_length=3, max_length=3, description="m, arm frame.")
    quat: Optional[list[float]] = Field(None, min_length=4, max_length=4, description="[x, y, z, w] (or `rpy`).")
    rpy: Optional[list[float]] = Field(None, min_length=3, max_length=3, description="[roll, pitch, yaw] rad, fixed X-Y-Z "
                                                                                  "(or `quat`).")


class ArmDelta(BaseModel):
    """A move relative to where the arm is now (measured)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    pos: list[float] = Field([0.0, 0.0, 0.0], min_length=3, max_length=3, description="m: the offset.")
    rpy: Optional[list[float]] = Field(None, min_length=3, max_length=3,
                                       description="[roll, pitch, yaw] rad, fixed X-Y-Z: also turn by this, about `point`.")
    frame: Literal["arm", "tool"] = Field("arm", description="Axes of the offset and the turn: `arm` (the arm frame's: "
                                                             "axes as the base, +x forward, +z up) or `tool` (the "
                                                             "gripper's own: +x the approach direction, out between the "
                                                             "jaws; +y toward the left jaw).")


class Waypoint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    t: float = Field(gt=0, le=10, description="s from the start (increasing).")
    pos: list[float] = Field([0.0, 0.0, 0.0], min_length=3, max_length=3, description="m: offset from the start.")
    rpy: Optional[list[float]] = Field(None, min_length=3, max_length=3, description="rad, fixed X-Y-Z: turn from the "
                                                                                     "start, about `point`.")


class TrajectoryIn(Commented):
    waypoints: list[Waypoint] = Field(min_length=1, max_length=200, description="Offsets from where the arm is now "
                                      "(the start, at t 0), passed through by a smooth curve that starts and ends at rest.")
    frame: Literal["world", "tool"] = Field("world", description="`world`: the arm frame's axes (as the base: +x "
                                            "forward, +y left, +z up) at the start point, as the teleop clutch; "
                                            "`tool`: the gripper's own axes at the start (+x the approach direction).")
    point: Literal["tcp", "fingertips"] = Field("tcp", description="The point the offsets move (and turns are about): "
                                                                   "the TCP or the fingertips' centre.")
    preview: bool = Field(False, description="Only draw it: the TCP and fingertip paths over the robot in the latest "
                                             "(or `snapshot`) view; nothing moves; no enable needed.")
    snapshot: Optional[str] = Field(None, description="Preview: the snapshot to draw into (default the latest).")
    align_wheels: bool = Field(True, description="Defensive wheel alignment first, along the path's main horizontal "
                                                 "direction (as /arm/servo).")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"waypoints": [{"t": 1.5, "pos": [0.05, 0, 0]}, {"t": 3.0, "pos": [0.05, 0, -0.04]}], "comment": "out and down"},
        {"waypoints": [{"t": 2.0, "pos": [0.03, 0, 0]}], "frame": "tool", "point": "fingertips", "preview": True}]})


class TrajectoryLimitsIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    radius_m: Optional[float] = Field(None, description="m: the path stays inside this sphere around its start.")
    max_speed: Optional[float] = Field(None, description="m/s.")
    max_ang_speed: Optional[float] = Field(None, description="rad/s.")
    max_duration_s: Optional[float] = Field(None, description="s.")
    max_rotation_deg: Optional[float] = Field(None, description="deg from the start orientation.")
    min_tcp_past_front_m: Optional[float] = Field(None, description="m: the TCP stays this far ahead of the base's "
                                                                    "front edge along the whole path (0: beyond the "
                                                                    "footprint; negative allows that much inside).")


class ArmServoIn(Commented):
    pose: Optional[ArmPose] = Field(None, description="Goal pose (a Cartesian move) of `point`; or give `delta` or `name`.")
    delta: Optional[ArmDelta] = Field(None, description="A Cartesian move relative to the pose now (measured), instead "
                                                        "of `pose`: e.g. {\"pos\": [0, 0, 0.05]} raises the hand 5 cm.")
    point: Literal["tcp", "fingertips"] = Field("tcp", description="Which point `pose` places and `delta` turns about: "
                                                                   "`tcp` (the arm's TCP: `geometry.tcp`; on the OpenArm "
                                                                   "the wrist centre, 0.20 m behind the fingertips) or "
                                                                   "`fingertips` (midway between the jaw tips: "
                                                                   "`geometry.fingertips.center`).")
    name: Optional[str] = Field(None, description="A named pose (one joint-space move from anywhere) instead of `pose`.")
    trajectory: Optional[str] = Field(None, description="A named trajectory (the arm's `GET /arms/{name}/state` "
                                                        "`named_trajectories`, e.g. tuck: ready -> home through the "
                                                        "retract): a fixed path, refused unless the arm starts at its "
                                                        "`from` pose (within its tolerance).")
    lin_vel: Optional[float] = Field(None, gt=0, allow_inf_nan=False, description="m/s (default: the soft limit).")
    lin_acc: Optional[float] = Field(None, gt=0, allow_inf_nan=False, description="m/s².")
    ang_vel: Optional[float] = Field(None, gt=0, allow_inf_nan=False, description="rad/s.")
    ang_acc: Optional[float] = Field(None, gt=0, allow_inf_nan=False, description="rad/s².")
    duration: Optional[float] = Field(None, gt=0, le=60, allow_inf_nan=False, description="Exact duration (s).")
    max_rot_deg: Optional[float] = Field(None, ge=0, le=30, allow_inf_nan=False,
                                         description="Accept an IK orientation within this many degrees (default 10).")
    align_wheels: bool = Field(True, description="Defensive wheel alignment first: the wheels are set along the move's "
                                                 "horizontal direction with the drives coasting, so a push rolls the base "
                                                 "instead of dragging the tyres (the operator may force it on). Skipped for "
                                                 "mostly vertical moves and named poses; the reply's `align` says what was done.")
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"pose": {"pos": [0.3, 0.0, 0.15], "rpy": [0, 1.57, 0]}, "lin_vel": 0.05, "comment": "above the cup"},
        {"delta": {"pos": [0, 0, 0.05]}, "comment": "lift 5 cm"},
        {"pose": {"pos": [0.45, 0.1, -0.2], "rpy": [0, 0, 0]}, "point": "fingertips", "comment": "tips at the handle"},
        {"name": "home"}]})

    @model_validator(mode="after")
    def _one_target(self):
        if sum(x is not None for x in (self.pose, self.delta, self.name, self.trajectory)) != 1:
            raise ValueError("give exactly one of pose, delta, name or trajectory")
        if (self.name is not None or self.trajectory is not None) and self.point != "tcp":
            raise ValueError("point applies to pose and delta, not to a named pose or trajectory")
        return self


class ArmGripperIn(Commented):
    gap_mm: Optional[float] = Field(None, ge=0, allow_inf_nan=False, description="Jaw gap goal (0 = closed).")
    max_force_n: Optional[float] = Field(None, ge=0, allow_inf_nan=False, description="Squeeze force limit (N).")


class ArmIKIn(Commented):
    pose: ArmPose
    seed: Literal["command", "measured"] = Field("command", description="Where IK starts (only a starting point).")
    max_rot_deg: Optional[float] = Field(None, ge=0, le=30, allow_inf_nan=False, description="As for servo.")
    render: Optional[dict[str, Any]] = Field(None, description="Also return a PNG of the query: {azimuth_deg, "
                                                               "elevation_deg, zoom, width, height} (`{}`: defaults).")


class ArmGeometryIn(Commented):
    q: Optional[list[float]] = Field(None, min_length=6, max_length=7, description="Joint angles (rad), one per joint of the arm: the geometry there.")
    pose: Optional[ArmPose] = Field(None, description="A TCP pose: the geometry at its IK solution. Nothing moves.")
    seed: Literal["command", "measured"] = Field("measured", description="IK start for `pose`.")
    max_rot_deg: Optional[float] = Field(None, ge=0, le=30, description="As for servo.")
    gap_mm: Optional[float] = Field(None, ge=0, description="Gripper gap to place the jaws at (default: the measured gap).")


def arm_body(m: BaseModel, drop=("comment",)) -> dict:
    return m.model_dump(exclude_none=True, exclude=set(drop))


class ChatIn(BaseModel):
    text: str = Field(..., description="One command line, as typed on the page (`help` lists them).")


def create_app(node: AgentNav, start: bool = True) -> FastAPI:
    hub = RowHub({"turns": 1})
    node.on_change = hub.state_changed

    @asynccontextmanager
    async def lifespan(app):
        hub.attach(asyncio.get_running_loop())
        if start:
            node.start()
        yield
        node.close()

    app = FastAPI(
        title="agent_interface",
        description=(
            "Navigation for agents. **Read `GET /guide.md` first.**\n\n"
            "Perception and planning calls are read-only and return data, proposals and overlay images. "
            "Only `POST /goal` (and stop / e-stop) moves the base, and only when you call it. Start goals and "
            "wait for them asynchronously (`GET /goals/{id}/wait`). Every call is logged as a dialogue turn; "
            "add a `comment` to explain yourself."),
        version=__version__, lifespan=lifespan, openapi_tags=TAGS)
    setup_app(app)

    @app.exception_handler(ValueError)
    async def _value_error(request: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    add_base_routes(app, lambda: {"node": "agent_interface", "session": (node.session or {}).get("agent")})
    add_page_routes(app, node_meta("agent_interface", "Agent MoMa", __version__, "agent_interface", actuated=True,
                                   guide="guide.md"))

    def actor(op: Optional[str]) -> str:
        return "human" if (op or "").lower() == "human" else "agent"

    def for_agent(who: str, out):
        """An agent's reply starts with the robot's events since its previous reply (`since_last_call`)."""
        if who == "agent" and isinstance(out, dict):
            return {"since_last_call": node.since_last_call(), **out}
        return out

    async def run(fn, *a, **k):
        """Run a node call in a worker thread; a refused call is logged as a dialogue turn too. Calls made as an
        actor (`agent` / `human` first) answer an agent with `since_last_call` first."""
        try:
            out = await asyncio.to_thread(fn, *a, **k)
            return for_agent(a[0], out) if a and a[0] in ("agent", "human") else out
        except (RequestError, ValueError) as e:
            if getattr(e, "logged", False):          # the node logged it already, with more detail
                raise
            who = a[0] if a and a[0] in ("agent", "human") else "agent"
            req = {"args": [x for x in a[1:] if isinstance(x, (str, int, float, bool, dict, list, type(None)))]}
            node.turn(who, fn.__name__, req, {"error": str(e), "status": getattr(e, "status", 422)},
                      k.get("comment", ""), level="warn")
            raise

    # -- guide / page -------------------------------------------------------------------------------

    @app.get("/guide.md", tags=["guide"], response_class=Response,
             summary="How to drive with agent (read first)",
             responses={200: {"content": {"text/markdown": {}}, "description": "The guide (Markdown)."}})
    async def guide():
        return PlainTextResponse(GUIDE, media_type="text/markdown; charset=utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        from .page import PAGE
        return PAGE

    # -- state / log --------------------------------------------------------------------------------

    @app.get("/state", response_model=M.NavState, tags=["session"], summary="Session, ownership, profile, pose, pose_servo, reflex, memory")
    async def get_state():
        return node.state()

    @app.get("/events", tags=["log"], response_class=StreamingResponse,
             summary="SSE: a small state on every new turn",
             responses={200: {"content": {"text/event-stream": {}}, "description": M.EVENTS_DOC}})
    async def events():
        def small():
            return {"turns": node.n_turn, "session": node.session, "persona": node.persona_info(), "enabled_by": node.enabled_by, "latch": node.latch,
                    "pose_world": (node.pose_now() or [None] * 3)[:3],
                    "servo": (node._ps_status or {}).get("status"), "reflex": node.reflex.get("blind"),
                    "latest": (node._ps_status or {}).get("latest"), **node.safety()}
        return StreamingResponse(sse(hub, small), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @app.get("/log", response_model=M.LogOut, response_model_exclude_unset=True, tags=["log"], summary="Dialogue turns after `since` (live session, in memory)")
    async def get_log(since: int = 0, limit: int = Query(200, le=1000)):
        turns = [t for t in list(node.turns) if t["n"] > since][-limit:]
        return {"turns": turns, "last": node.n_turn, "session": node.session}

    @app.get("/sessions", response_model=list[M.StoredSession], response_model_exclude_unset=True, tags=["log"], summary="Stored session transcripts (newest first)")
    async def sessions():
        return await run(node.list_sessions)

    @app.get("/sessions/{sid}", response_model=M.StoredSessionOut, response_model_exclude_unset=True, tags=["log"], summary="A stored session: metadata + all its turns")
    async def session_read(sid: str):
        return await run(node.read_session, sid)

    @app.get("/sessions/{sid}/export.zip", tags=["log"], response_class=Response,
             summary="Download a session (log.jsonl, thumbnails, metadata)",
             responses={200: {"content": {"application/zip": {}},
                              "description": "agent_<id>/: session.json, log.jsonl, thumbs/*.jpg."}})
    async def session_export(sid: str):
        data = await run(node.export_session, sid)
        return Response(data, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="agent_{sid}.zip"'})

    @app.delete("/sessions/{sid}", response_model=M.Deleted, tags=["log"], summary="(human) Delete a stored session (not the live one)")
    async def session_delete(sid: str, x_operator: Optional[str] = Operator):
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator deletes sessions")
        return await run(node.delete_session, sid)

    @app.get("/sessions/{sid}/log.jsonl", tags=["log"], response_class=FileResponse,
             summary="A session's transcript (JSON lines)",
             responses={200: {"content": {"application/x-ndjson": {}},
                              "description": "One turn per line (the Turn of GET /log)."}})
    async def session_log(sid: str):
        p = _safe_path(node.data_dir, sid, "log.jsonl")
        return FileResponse(p, media_type="application/x-ndjson")

    @app.get("/sessions/{sid}/thumbs/{fn}", tags=["log"], response_class=FileResponse,
             summary="A stored thumbnail",
             responses={200: {"content": {"image/jpeg": {}}, "description": "JPEG, 320 px wide."}})
    async def session_thumb(sid: str, fn: str):
        return FileResponse(_safe_path(node.data_dir, sid, "thumbs", fn), media_type="image/jpeg")

    @app.get("/images/{name}", tags=["perception"], response_class=Response,
             summary="A rendered image (snapshot, overlay, BEV)",
             responses={200: {"content": {"image/jpeg": {}, "image/png": {}},
                              "description": "JPEG (snapshots, overlays) or PNG (BEV, diagrams), by the name's extension."}})
    async def image(name: str):
        img = node.images.get(name)
        if img is None:
            raise RequestError(404, f"image {name!r} unknown or expired (the last few hundred are kept)")
        return Response(img[0], media_type=img[1], headers={"Cache-Control": "no-store"})

    @app.get("/images/{sid}/grid.jpg", tags=["perception"], response_class=Response,
             summary="A snapshot with a labelled pixel grid",
             responses={200: {"content": {"image/jpeg": {}}}})
    async def grid(sid: str):
        return Response(await run(node.grid_image, sid), media_type="image/jpeg")

    # -- session --------------------------------------------------------------------------------------

    @app.post("/session", response_model=M.OpenSessionOut, response_model_exclude_unset=True, tags=["session"], summary="Open a session: your name and avatar")
    async def open_session(body: SessionIn, x_operator: Optional[str] = Operator):
        return for_agent(actor(x_operator), await run(node.open_session, body.agent, body.avatar, body.comment, actor(x_operator)))

    @app.delete("/session", response_model=M.Closed, response_model_exclude_unset=True, tags=["session"], summary="Close the session (disables)")
    async def close_session(x_operator: Optional[str] = Operator):
        return for_agent(actor(x_operator), await run(node.close_session, "closed", actor(x_operator)))

    @app.post("/enable", response_model=M.EnableOut, response_model_exclude_unset=True, tags=["session"], summary="Enable the base (pose_servo + swerve lease, the profile's caps) and the arm")
    async def enable(body: EnableIn = EnableIn(), x_operator: Optional[str] = Operator):
        """423 while the human operator holds it (disabled or e-stopped on the page)."""
        return await run(node.enable, actor(x_operator), None if body.caps is None else body.caps.model_dump(exclude_none=True),
                         body.comment, body.base, body.arm)

    @app.post("/disable", response_model=M.DisableOut, response_model_exclude_unset=True, tags=["session"], summary="Disable at once (no braking): the base (releases the swerve) and the arm (releases its lease)")
    async def disable(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.disable, actor(x_operator), body.comment)

    @app.post("/release", response_model=M.Released, tags=["session"], summary="(human) Release the hold so the agent may enable again")
    async def release(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator releases the hold")
        return await run(node.release, body.comment)

    @app.post("/profile/{name}", response_model=M.ProfileOut, tags=["session"], summary="(human) Choose the safety profile (applies at the next enable)")
    async def profile(name: str, x_operator: Optional[str] = Operator):
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator chooses the profile")
        return await run(node.set_profile, name)

    @app.post("/reflex", response_model=M.ReflexOut, tags=["session"], summary="(human) Force the stop reflex on for every goal, or let goals choose")
    async def reflex(force: bool, x_operator: Optional[str] = Operator):
        """force=false: a goal has the reflex only with `reflex: true` (a utility for the agent)."""
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator changes the reflex")
        node.reflex["force"] = force
        node.turn("human", "reflex", {"force": force}, {"force": force})
        return {"force": force}

    @app.post("/alignment", response_model=M.AlignmentOut, tags=["session"], summary="(human) Force defensive wheel alignment on every arm servo, or let the call choose")
    async def alignment(force: bool, x_operator: Optional[str] = Operator):
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator changes defensive alignment")
        node.alignment["force"] = force
        node.turn("human", "alignment", {"force": force}, {"force": force})
        return {"force": force}

    # -- robot ------------------------------------------------------------------------------------------

    @app.get("/robot", response_model=M.RobotOut, response_model_exclude_unset=True, tags=["perception"], summary="The robot: body, camera pose / view / blind zone, frames, limits, diagram")
    async def robot(comment: str = "", x_operator: Optional[str] = Operator):
        """Read-only. `diagram` is a side + top view of the base and what the camera sees."""
        return await run(node.describe_robot, actor(x_operator), comment)

    # -- perception -------------------------------------------------------------------------------------

    @app.post("/look", response_model=M.LookOut, response_model_exclude_unset=True, tags=["perception"], summary="Capture a snapshot (colour + registered depth + pose)")
    async def look(body: LookIn = LookIn(), x_operator: Optional[str] = Operator):
        grid = body.grid.model_dump() if isinstance(body.grid, GridIn) else body.grid
        return await run(node.look, actor(x_operator), body.scale, grid, body.settle, body.comment, body.observe)

    @app.post("/view", response_model=M.ViewOut, response_model_exclude_unset=True, tags=["perception"],
              summary="A camera's latest colour frame, at once (base64 JPEG; no snapshot)")
    async def view(body: ViewIn = ViewIn(), x_operator: Optional[str] = Operator):
        """The selected camera node's latest colour frame as it serves it: no capture, depth, registration or overlay,
        so it works for any camera (the wrist camera has no robot-frame pose yet). Read-only; no session needed."""
        return await run(node.view, actor(x_operator), body.camera, body.comment)

    GEO_DOC = ("Placements of the camera and the arm mount on the robot, as described and as this session corrects them. "
               "Corrections are for display and perception only (look, zoom values, queries, the robot drawn by "
               "plan/check), last for the session, and are logged; the stop reflex, goals and arm commands never use "
               "them. Use them when what you see disagrees with where the robot is drawn (e.g. plan/check with no "
               "move draws the arm where it is now: its drawn fingertips should sit on the real ones).")

    @app.get("/session/geometry", response_model=M.SessionGeometryOut, response_model_exclude_unset=True,
             tags=["perception"], summary="Camera and arm-mount placements: described, corrected, effective", description=GEO_DOC)
    async def session_geometry():
        return await run(node.session_geometry)

    @app.post("/session/geometry", response_model=M.SessionGeometryOut, response_model_exclude_unset=True,
              tags=["perception"], summary="Correct the camera or arm-mount placement for this session (display and "
                                           "perception only)", description=GEO_DOC)
    async def set_session_geometry(body: SessionGeometryIn, x_operator: Optional[str] = Operator):
        return await run(node.set_session_geometry, actor(x_operator),
                         None if body.camera is None else body.camera.model_dump(),
                         None if body.arm is None else body.arm.model_dump(), body.comment)

    @app.post("/zoom", response_model=M.ZoomOut, response_model_exclude_unset=True, tags=["perception"],
              summary="Enlarge part of a snapshot, with a grid in full-image pixels and optional depth values (no capture)")
    async def zoom(body: ZoomIn, x_operator: Optional[str] = Operator):
        return await run(node.zoom, actor(x_operator), body.snapshot, body.box, body.step, body.values, body.comment)

    @app.post("/query/region", response_model=M.RegionOut, response_model_exclude_unset=True, tags=["perception"], summary="3D extent of a selection (base / world frames)")
    async def q_region(body: QueryIn, x_operator: Optional[str] = Operator):
        return await run(node.query, actor(x_operator), "region", body.snapshot, shape_dict(body.select), [shape_dict(e) for e in body.exclude], body.comment)

    @app.post("/query/plane", response_model=M.PlaneOut, response_model_exclude_unset=True, tags=["perception"], summary="Fit a plane to a selection (centre, extent, normal)")
    async def q_plane(body: QueryIn, x_operator: Optional[str] = Operator):
        return await run(node.query, actor(x_operator), "plane", body.snapshot, shape_dict(body.select), [shape_dict(e) for e in body.exclude], body.comment)

    @app.post("/query/line", response_model=M.LineOut, response_model_exclude_unset=True, tags=["perception"], summary="Fit a 3D line (edge, row of legs): direction, heading, length")
    async def q_line(body: LineIn, x_operator: Optional[str] = Operator):
        """Use `points` on the edge itself (preferred) or a thin `select`ion. Gives the heading to align with."""
        return await run(node.query, actor(x_operator), "line", body.snapshot, shape_dict(body.select), [shape_dict(e) for e in body.exclude], body.comment,
                         points=body.points)

    # -- planning -----------------------------------------------------------------------------------------

    @app.post("/plan/check", response_model=M.PlanCheckOut, response_model_exclude_unset=True, tags=["planning"], summary="Check a move against a snapshot (loud, advisory)")
    async def plan_check(body: PlanCheckIn, x_operator: Optional[str] = Operator):
        return await run(node.plan_check, actor(x_operator), body.frame, body.x, body.y, body.theta, body.snapshot, body.comment,
                         None if body.arm is None else body.arm.model_dump(exclude_none=True), body.view, body.also_use,
                         None if body.arms is None else {k: v.model_dump(exclude_none=True) for k, v in body.arms.items()}, body.curve)

    @app.post("/plan/approach", response_model=M.ApproachOut, response_model_exclude_unset=True, tags=["planning"], summary="Propose a goal in front of a queried surface (moves nothing)")
    async def plan_approach(body: ApproachIn, x_operator: Optional[str] = Operator):
        return await run(node.plan_approach, actor(x_operator), body.query, body.standoff, body.face, body.comment)

    # -- motion -----------------------------------------------------------------------------------------------

    @app.post("/goal", response_model=M.GoalOut, response_model_exclude_unset=True, tags=["motion"], summary="Move: start (or replace) a goal; returns at once")
    async def goal(body: GoalIn, x_operator: Optional[str] = Operator):
        """The path is checked against the latest (or given) snapshot and the result reported loudly in
        `warnings`; the goal is executed as issued. Wait with `GET /goals/{id}/wait` in the background."""
        opts = body.model_dump(exclude={"frame", "x", "y", "theta", "snapshot", "comment", "also_use"})
        if opts.get("curve") is None:
            opts.pop("curve", None)
        return await run(node.goal, actor(x_operator), body.frame, body.x, body.y, body.theta, opts, body.snapshot, body.comment,
                         body.also_use)

    @app.get("/goals/{gid}", response_model=M.GoalState, response_model_exclude_unset=True, tags=["motion"], summary="A goal's state")
    async def goal_state(gid: int, x_operator: Optional[str] = Operator):
        return for_agent(actor(x_operator), node.goal_state(gid))

    @app.get("/goals/{gid}/wait", response_model=M.GoalState, response_model_exclude_unset=True, tags=["motion"], summary="Long-poll until the goal ends (or timeout)")
    async def goal_wait(gid: int, timeout: float = Query(60.0, gt=0, le=600), x_operator: Optional[str] = Operator):
        node.goal_state(gid)
        rec = node.goals[gid]
        end = time.monotonic() + timeout
        while not rec.done.is_set() and time.monotonic() < end:
            await asyncio.sleep(0.1)
        return for_agent(actor(x_operator), node.goal_state(gid))

    @app.post("/stop", response_model=M.ServoStop, response_model_exclude_unset=True, tags=["motion"], summary="Brake to a stop (stays enabled)")
    async def stop(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.stop, actor(x_operator), body.comment)

    @app.post("/estop", response_model=M.ServoEStop, response_model_exclude_unset=True, tags=["motion"], summary="E-stop (anyone): forwarded to the swerve; latches")
    async def estop(body: StopIn = StopIn(), x_operator: Optional[str] = Operator):
        return await run(node.estop, actor(x_operator), body.reason, body.comment)

    # -- arm (forwarded to the arm node) ------------------------------------------------------------------

    ARM_DOC = (" Forwarded to the arm node (this node holds the arm lease for the session and keeps it); the reply is "
               "the arm node's, unchanged, after `since_last_call`. Its refusals keep their status and fields "
               "(e.g. 422 with `code`, `retry`, `nearest` for a move that can't be planned: nothing moved).")

    @app.post("/arm/enable", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Enable the arm only (POST /enable does the base and the arm)", description="The arm floats "
              "(gravity compensated) until a move engages it; its first enable after power-up closes the gripper once to "
              "check it." + ARM_DOC)
    async def arm_enable(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_enable, actor(x_operator), body.comment)

    @app.post("/arm/disable", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Disable the arm and release its lease (the base stays as it is)")
    async def arm_disable(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_disable, actor(x_operator), body.comment)

    @app.post("/arm/servo", response_model=M.ArmServoOut, response_model_exclude_unset=True, tags=["arm"],
              summary="Planned move to a TCP pose or a named pose (defensive wheel alignment first)",
              description="Returns at once with the motion (`id`, `duration`); watch `GET /arm/state` motion.phase "
                          "(executing, settling, reached, not_reached, aborted, jammed). A jam (the arm static but still "
                          "pushing) ends the move `jammed` and holds where the arm is; it also arrives in "
                          "`since_last_call`." + ARM_DOC)
    async def arm_servo(body: ArmServoIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_servo, actor(x_operator), arm_body(body, ("comment", "align_wheels")),
                         body.align_wheels, body.comment)

    @app.post("/arm/home", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Slow joint-space move to the home pose", description=ARM_DOC)
    async def arm_home(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_home", "POST", "/home", None, body.comment)

    @app.post("/arm/gripper", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Gripper gap (mm) with a force limit: makes it hold", description=ARM_DOC)
    async def arm_gripper(body: ArmGripperIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_gripper", "POST", "/gripper", arm_body(body),
                         body.comment)

    @app.post("/arm/float", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Float the arm: servoing off, gravity compensated, the lease kept (move it by hand); the gripper "
                      "keeps holding", description=ARM_DOC)
    async def arm_float(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_float", "POST", "/float", None, body.comment)

    @app.post("/arms/{name}/float", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Float one arm (as /arm/float)", description=ARM_DOC)
    async def arms_float(name: str, body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_float", "POST", "/float", None, body.comment, arm=name)

    @app.post("/arm/cancel", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="End the arm's planned move: hold the current command", description=ARM_DOC)
    async def arm_cancel(body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_cancel", "POST", "/cancel", None, body.comment)

    @app.post("/arm/ik", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="IK check only (nothing moves): ok, q, errors, `nearest` reachable pose; `render` adds a PNG",
              description=ARM_DOC)
    async def arm_ik(body: ArmIKIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_ik", "POST", "/ik", arm_body(body), body.comment,
                         lease=False)

    @app.get("/arm/geometry", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
             summary="Fingertips, jaws and the arm's extent now (arm and base frames)", description=ARM_DOC)
    async def arm_geometry_now(comment: str = "", x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_geometry", "GET", "/geometry", None, comment,
                         lease=False)

    @app.post("/arm/geometry", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="The same at joint angles or at a TCP pose's IK solution (nothing moves)", description=ARM_DOC)
    async def arm_geometry(body: ArmGeometryIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_geometry", "POST", "/geometry", arm_body(body),
                         body.comment, lease=False)

    TRAJ_DOC = (" Offsets from where the arm is now, at most the human's limits (`GET /trajectory/limits`): inside a "
                "sphere around the start, under the speeds, the duration and the rotation, and the TCP ahead of the "
                "base's front line all along; refused (422, `code`, where, and `scale_times` when too fast) otherwise, "
                "nothing moving. `preview: true` draws it instead. Returns as it starts: `GET /arm/wait`.")

    @app.post("/arm/trajectory", response_model=M.TrajectoryOut, response_model_exclude_unset=True, tags=["arm"],
              summary="A short bounded trajectory relative to the arm's pose now (or its preview)", description=TRAJ_DOC)
    async def arm_trajectory(body: TrajectoryIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_trajectory, actor(x_operator), [w.model_dump(exclude_none=True) for w in body.waypoints],
                         body.frame, body.point, body.align_wheels, body.comment, preview=body.preview,
                         snapshot=body.snapshot)

    @app.post("/arms/{name}/trajectory", response_model=M.TrajectoryOut, response_model_exclude_unset=True,
              tags=["arm"], summary="One arm's bounded trajectory (as /arm/trajectory)", description=TRAJ_DOC)
    async def arms_trajectory(name: str, body: TrajectoryIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_trajectory, actor(x_operator), [w.model_dump(exclude_none=True) for w in body.waypoints],
                         body.frame, body.point, body.align_wheels, body.comment, arm=name, preview=body.preview,
                         snapshot=body.snapshot)

    @app.get("/trajectory/limits", response_model=M.TrajectoryLimitsOut, tags=["arm"],
             summary="The human's limits on arm trajectories")
    async def traj_limits():
        from .node import TRAJ_CAPS, TRAJ_FLOORS
        return {"limits": dict(node.traj_limits), "caps": dict(TRAJ_CAPS), "floors": dict(TRAJ_FLOORS)}

    @app.post("/trajectory/limits", response_model=M.TrajectoryLimitsOut, tags=["arm"],
              summary="(human) Set the limits on arm trajectories")
    async def set_traj_limits(body: TrajectoryLimitsIn, x_operator: Optional[str] = Operator):
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator sets trajectory limits")
        try:
            return node.set_traj_limits(body.model_dump(exclude_none=True))
        except ValueError as e:
            raise RequestError(422, str(e))

    @app.get("/arm/wait", response_model=M.ArmWaitOut, response_model_exclude_unset=True, tags=["arm"],
             summary="Long-poll until the arm's move ends (or timeout)")
    async def arm_wait(timeout: float = Query(30.0, gt=0, le=60), x_operator: Optional[str] = Operator):
        return await run(node.arm_wait, actor(x_operator), timeout)

    @app.get("/arms/{name}/wait", response_model=M.ArmWaitOut, response_model_exclude_unset=True, tags=["arm"],
             summary="Long-poll until one arm's move ends (as /arm/wait)")
    async def arms_wait(name: str, timeout: float = Query(30.0, gt=0, le=60), x_operator: Optional[str] = Operator):
        return await run(node.arm_wait, actor(x_operator), timeout, arm=name)

    @app.get("/arm/state", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
             summary="The arm node's state: status, motion (phase), gripper, jam, latest telemetry", description=ARM_DOC)
    async def arm_state(comment: str = "", x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_state", "GET", "/state", None, comment, lease=False)

    # -- several arms (a bimanual robot): /arms/{name}/... = the same as /arm/... for that arm --------------------
    # (/arm/... is the first arm; each arm's lease is held here separately)

    @app.get("/arms", response_model=M.ArmsOut, tags=["arm"], summary="The arms this node drives (the first is /arm/...)")
    async def arms_list():
        return {"arms": list(node.arm_names), "primary": node.arm_names[0] if node.arm_names else None}

    @app.post("/arms/{name}/enable", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Enable one arm (as /arm/enable)", description=ARM_DOC)
    async def arms_enable(name: str, body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_enable, actor(x_operator), body.comment, arm=name)

    @app.post("/arms/{name}/disable", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="Disable one arm and release its lease (as /arm/disable)")
    async def arms_disable(name: str, body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_disable, actor(x_operator), body.comment, arm=name)

    @app.post("/arms/{name}/servo", response_model=M.ArmServoOut, response_model_exclude_unset=True, tags=["arm"],
              summary="Planned move of one arm (as /arm/servo)", description=ARM_DOC)
    async def arms_servo(name: str, body: ArmServoIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_servo, actor(x_operator), arm_body(body, ("comment", "align_wheels")),
                         body.align_wheels, body.comment, arm=name)

    @app.post("/arms/{name}/home", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="One arm home (as /arm/home)", description=ARM_DOC)
    async def arms_home(name: str, body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_home", "POST", "/home", None, body.comment, arm=name)

    @app.post("/arms/{name}/gripper", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="One arm's gripper (as /arm/gripper)", description=ARM_DOC)
    async def arms_gripper(name: str, body: ArmGripperIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_gripper", "POST", "/gripper", arm_body(body),
                         body.comment, arm=name)

    @app.post("/arms/{name}/cancel", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="End one arm's planned move (as /arm/cancel)", description=ARM_DOC)
    async def arms_cancel(name: str, body: Commented = Commented(), x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_cancel", "POST", "/cancel", None, body.comment,
                         arm=name)

    @app.post("/arms/{name}/ik", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="One arm's IK check (as /arm/ik)", description=ARM_DOC)
    async def arms_ik(name: str, body: ArmIKIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_ik", "POST", "/ik", arm_body(body), body.comment,
                         lease=False, arm=name)

    @app.get("/arms/{name}/geometry", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
             summary="One arm's geometry now (as GET /arm/geometry)", description=ARM_DOC)
    async def arms_geometry_now(name: str, comment: str = "", x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_geometry", "GET", "/geometry", None, comment,
                         lease=False, arm=name)

    @app.post("/arms/{name}/geometry", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
              summary="One arm's geometry at joint angles or a pose (as POST /arm/geometry)", description=ARM_DOC)
    async def arms_geometry(name: str, body: ArmGeometryIn, x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_geometry", "POST", "/geometry", arm_body(body),
                         body.comment, lease=False, arm=name)

    @app.get("/arms/{name}/state", response_model=M.ArmReply, response_model_exclude_unset=True, tags=["arm"],
             summary="One arm node's state (as /arm/state)", description=ARM_DOC)
    async def arms_state(name: str, comment: str = "", x_operator: Optional[str] = Operator):
        return await run(node.arm_forward, actor(x_operator), "arm_state", "GET", "/state", None, comment,
                         lease=False, arm=name)

    # -- memory -----------------------------------------------------------------------------------------------

    @app.get("/persona", response_model=M.Persona, tags=["memory"], summary="Selected persona and available choices")
    def persona(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return node.persona_info()

    @app.post("/persona/{name}", response_model=M.Persona, tags=["memory"],
              summary="(human) Choose the field memory for this node across sessions")
    def select_persona(name: str, x_operator: Optional[str] = Operator):
        if actor(x_operator) != "human":
            raise RequestError(403, "only the human operator chooses the persona")
        return node.set_persona(name)

    @app.get("/memory/persona.md", tags=["memory"], response_class=Response,
             summary="Selected field memory across sessions (read only)",
             responses={200: {"content": {"text/markdown": {}}, "description": "Embodied experience and skills."},
                        204: {"description": "Blank persona, no field memory."}})
    def field_memory():
        headers = {"Cache-Control": "no-store"}
        text = node.field_memory()
        if text is None:
            return Response(status_code=204, headers=headers)
        return PlainTextResponse(text, media_type="text/markdown", headers=headers)

    @app.get("/memory", response_model=M.Memory, tags=["memory"], summary="This session's notes and places")
    async def memory():
        return node.memory

    @app.post("/memory/note", response_model=M.NoteOut, response_model_exclude_unset=True, tags=["memory"], summary="Add a note")
    async def note(body: NoteIn, x_operator: Optional[str] = Operator):
        return await run(node.note, actor(x_operator), body.text, body.comment)

    @app.post("/memory/place", response_model=M.PlaceOut, response_model_exclude_unset=True, tags=["memory"], summary="Name a pose (default: here)")
    async def place(body: PlaceIn, x_operator: Optional[str] = Operator):
        return await run(node.place, actor(x_operator), body.name, body.frame, body.x, body.y, body.theta, body.comment)

    # -- chat (humans) -------------------------------------------------------------------------------------------

    @app.post("/chat", response_model=M.ChatOut, response_model_exclude_unset=True, tags=["log"], summary="(human) One command line, e.g. 'look grid' or 'goal 0.5 0 90d'")
    async def chat(body: ChatIn):
        """Replies as the endpoint the command maps to (look: POST /look, plane: POST /query/plane, goal:
        POST /goal, ...; arm ...: as /arm/... or /arms/{name}/...), or `{help}` for `help`."""
        from pydantic import ValidationError

        def checked(method: str, kw: dict) -> dict:
            """An arm command's body through its endpoint's own model: the same defaults, bounds and refusals."""
            try:
                if method == "arm_servo":
                    m = ArmServoIn(**kw["body"])
                    return {**kw, "body": arm_body(m, ("comment", "align_wheels")), "align_wheels": m.align_wheels}
                if method == "arm_trajectory":
                    m = TrajectoryIn(**{k: v for k, v in kw.items() if k != "arm"})
                    return {"waypoints": [w.model_dump(exclude_none=True) for w in m.waypoints], "frame": m.frame,
                            "point": m.point, "align_wheels": m.align_wheels, "arm": kw["arm"], "preview": m.preview,
                            "snapshot": m.snapshot}
                if method == "arm_forward" and kw.get("body") is not None:
                    model = {"arm_gripper": ArmGripperIn, "arm_ik": ArmIKIn, "arm_geometry": ArmGeometryIn}[kw["kind"]]
                    return {**kw, "body": arm_body(model(**kw["body"]))}
            except ValidationError as e:
                err = e.errors()[0]
                where = ".".join(str(x) for x in err["loc"])
                raise ValueError(f"{where}: {err['msg']}" if where else err["msg"]) from None
            return kw

        text = body.text.strip()
        try:
            method, kw = chatmod.parse(text, list(node.arm_names))
            kw = checked(method, kw)
        except (ValueError, IndexError) as e:
            node.turn("human", "chat", {"text": text}, {"error": str(e) or "bad arguments", "help": chatmod.HELP}, level="warn")
            raise RequestError(422, str(e) or "bad arguments")
        if method == "help":
            node.turn("human", "chat", {"text": text}, {"help": chatmod.HELP})
            return {"help": chatmod.HELP}
        if method == "arms":                     # GET /arms
            reply = {"arms": list(node.arm_names), "primary": node.arm_names[0] if node.arm_names else None}
            node.turn("human", "chat", {"text": text}, reply)
            return reply
        if method == "arm_wait":                 # GET /arm/wait (no comment there)
            return await run(node.arm_wait, "human", kw["timeout"], arm=kw["arm"])
        fn = getattr(node, method)
        args = dict(kw)
        if method == "release":
            return await run(fn, comment=f"chat: {text}")
        return await run(fn, "human", comment=f"chat: {text}", **args)

    return app


def _safe_path(root: str, *parts: str) -> str:
    p = os.path.realpath(os.path.join(root, *parts))
    if not p.startswith(os.path.realpath(root) + os.sep) or not os.path.exists(p):
        raise RequestError(404, "not found")
    return p


try:
    GUIDE = resources.files("robot_utils.nodes.agent_interface").joinpath("guide.md").read_text()
except Exception:   # source checkout without package data
    GUIDE = "# agent\n\nguide.md missing from the package"
