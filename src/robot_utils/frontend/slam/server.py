"""One pending preview per workstation node, consumed before the first execution await."""

from __future__ import annotations

import asyncio
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ...nodes.common.server import add_page_routes, node_meta
from .consistency import MotionCheck, floor_check
from .mapping import Mapper, Refused, require
from .registration import rel, rot, wrap
from .render import render
from .robot import Robot
from .trajectory import NOISE, arc

TTL = 20.0
COOKIE = "slam_preview"


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Observe(Input):
    survey: bool = Field(False, description="Accumulate moving observations. Cannot be used for preview.")
    seed: tuple[float, float, float] | None = Field(None, description="Approximate map pose x,y,yaw (m,m,rad)")


Detection = Literal["full", "reduced", "off"]


class Click(Input):
    clearance_m: float = Field(.10, ge=0, description="Preferred extra gap beyond the base, relaxed if necessary")
    proximity_weight: float = Field(0., ge=0, description="Additional path cost near obstacles")
    detection: Detection = "full"
    odom_limit_m: float = Field(3.0, ge=0)
    view: Literal["bev", "rgb"]
    pixel: tuple[float, float]
    heading_rad: float | None = Field(None, description="Final yaw from map +X, CCW. Default holds current heading.")
    mode: Literal["synchronized", "independent"] = "synchronized"
    stamp: float = Field(description="Observation stamp from observe, binds click to its image")


class Confirm(Input):
    odom_limit_m: float | None = Field(None, ge=0)
    confirm: bool = Field(strict=True)


@dataclass
class Preview:
    receipt: str
    deadline: float
    session: tuple
    points: np.ndarray
    odom: np.ndarray
    start: np.ndarray
    radius: float
    stamp: float
    calibration: dict
    heading: float
    mode: str
    curved: bool
    caps: dict


def guard(state, epoch):
    servo = state.get("pose_servo") or {}
    session = state.get("session") or {}
    require(session.get("id") and state["reset_id"] == epoch, "Need an open session in this estimator frame")
    require(
        servo.get("enabled") and servo["status"] == "idle" and (servo["holder"] or "").startswith("agent_interface: "),
        "Enable an idle base through Agent MoMa",
    )
    require(
        not (
            state["chocked"]
            or state["covered"]
            or state["estop"]["latched"]
            or state["latch"]
            or state["anomaly"]["pushing"]
        ),
        "Robot locked or moving",
    )
    require(not any(not g["done"] for g in state["goals"].values()), "Another goal is active")
    return (session["id"], epoch, servo["holder"], (servo["goal"] or {}).get("goal_id"))


def near(a, b, distance=0.035, angle=0.05):
    e = rel(np.asarray(a), np.asarray(b))
    return np.linalg.norm(e[:2]) <= distance and abs(e[2]) <= angle


class Controller:
    def __init__(self, mapper, robot):
        self.mapper, self.robot = mapper, robot
        self.pending = self.task = None
        self.generation = 0
        self.lock = asyncio.Lock()
        self.progress = {"status": "idle"}
        self.expiry = None
        self.survey = False
        self.motion_check = MotionCheck()
        self.floor = {"status": "unknown"}

    def health(self):
        return dict(floor=self.floor, motion=self.motion_check.last, blocked=self.motion_check.failure)

    async def monitor_motion(self, frame):
        sample = await self.robot.observe(survey=True)
        require(
            sample.epoch == frame.epoch and sample.camera.cal == frame.camera.cal,
            "Estimator or camera changed during execution",
        )
        await asyncio.to_thread(self.motion_check.add, sample)
        require(not self.motion_check.failure, self.motion_check.failure)

    def checked(self):
        require(not self.motion_check.failure, self.motion_check.failure)
        require(self.floor["status"] != "mismatch", "Measured floor disagrees with camera calibration")

    def discard(self):
        self.pending = None
        if self.expiry:
            self.expiry.cancel()
            self.expiry = None

    @property
    def busy(self):
        return self.task is not None and not self.task.done()

    def current(self, generation):
        require(self.generation == generation, "Operation cancelled")

    async def refresh(self, seed=None, survey=False):
        self.survey = survey
        self.mapper.trusted = False
        frame = await self.robot.observe(survey)
        self.floor = await asyncio.to_thread(floor_check, frame)
        await asyncio.to_thread(self.motion_check.add, frame)
        await asyncio.to_thread(self.mapper.add, frame, seed)
        if self.floor["status"] == "mismatch":
            self.mapper.trusted = False
        return frame

    async def observe(self, body):
        async with self.lock:
            require(not self.busy, "Route in progress")
            self.discard()
            require(body.seed is None or self.mapper.reference is not None, "No atlas configured")
            await self.refresh(body.seed, body.survey)
            image = await asyncio.to_thread(render, self.mapper)
            return dict(image, health=self.health())

    async def preview(self, click):
        async with self.lock:
            require(not self.busy, "Route in progress")
            self.discard()
            generation = self.generation
            m = self.mapper
            f = m.last
            require(f and f.stamp == click.stamp and time.monotonic() - f.received < 25, "Refresh the view")
            require(not self.survey, "End survey and get a stationary view")
            self.checked()
            require(m.trusted, "No reliable pose yet")
            if click.view == "rgb":
                xy = f.camera.floor_click(click.pixel, f.z)
                target = xy @ rot(m.pose[2]) + m.pose[:2]
            else:
                target = m.grid.target(click.pixel)
            state = await self.robot.state()
            reason = None
            try:
                session = guard(state, f.epoch)
            except Refused as exc:
                reason = str(exc)
            require(
                state["reset_id"] == f.epoch and state["pose_world"] and near(state["pose_world"], f.odom),
                "Moved since view",
            )
            radius = await self.robot.radius()
            heading = float(wrap(m.pose[2] if click.heading_rad is None else click.heading_rad))
            turn = float(wrap(heading - m.pose[2]))
            points = await asyncio.to_thread(m.grid.plan, m.pose[:2], target, radius, turn)
            d = arc(points)
            spread = NOISE.spread(d, turn)
            curved = bool(d[-1] > np.linalg.norm(points[-1] - points[0]) + 1e-9)
            caps = state["caps"] or {}
            if not reason and not caps:
                reason = "No active motion limits"
            if not reason and (d[-1] > caps["max_distance"] or abs(turn) > caps["max_rotation"]):
                reason = "Outside the active distance or rotation cap"
            out = await asyncio.to_thread(render, m, points, radius, heading, spread)
            self.current(generation)
            out.update(
                path_m=points.tolist(),
                radius_m=radius,
                runnable=reason is None,
                reason=reason,
                distance_m=float(d[-1]),
                heading_rad=heading,
                turn_rad=turn,
                rotation_mode=click.mode,
                curved=curved,
                spread_m=spread.tolist(),
                noise=dict(calibrated=False, extrapolated=bool(d[-1] > 3.0), **asdict(NOISE)),
            )
            if reason:
                return out, None
            receipt = secrets.token_urlsafe(24)
            self.pending = Preview(
                receipt,
                time.monotonic() + TTL,
                session,
                points,
                f.odom,
                m.pose,
                radius,
                f.stamp,
                f.camera.cal,
                heading,
                click.mode,
                curved,
                caps,
            )
            self.expiry = asyncio.get_running_loop().call_later(TTL, self.discard)
            out["expires_in_s"] = TTL
            return out, receipt

    def run(self, receipt, odom_limit_m=None):
        require(not self.busy and not self.lock.locked(), "Busy")
        p = self.pending
        require(
            p is not None and receipt and receipt.isascii() and secrets.compare_digest(p.receipt, receipt),
            "No matching preview. Review the route again",
        )
        self.discard()
        require(time.monotonic() < p.deadline, "Preview expired")
        if odom_limit_m is not None:
            p.odom_limit_m = odom_limit_m
        self.progress = {"status": "running", "distance_m": float(arc(p.points)[-1])}
        self.task = asyncio.create_task(self.execute(p, self.generation))
        return dict(self.progress)

    async def execute(self, p, generation):
        active = False
        try:
            expected = p.session
            speed = min(0.08, p.caps["max_speed"])
            async with asyncio.timeout(40 + 1.3 * float(arc(p.points)[-1]) / speed):
                self.current(generation)
                frame = await self.refresh()
                self.checked()
                m = self.mapper
                require(
                    frame.epoch == expected[1]
                    and frame.stamp > p.stamp
                    and m.trusted
                    and near(m.pose, p.start, 0.015, 0.02),
                    "Lost position or changed map frame",
                )
                require(frame.camera.cal == p.calibration, "Camera calibration changed")
                require(near(frame.odom, p.odom, 0.015, 0.02), "Start pose changed")
                require(
                    abs(wrap(p.heading - m.pose[2]) - wrap(p.heading - p.start[2])) < 0.03,
                    "Shortest rotation direction changed. Preview again",
                )
                require(await self.robot.radius() <= p.radius + 0.001, "Arm envelope grew")
                turn = float(wrap(p.heading - m.pose[2]))
                route = p.points if p.curved else np.linspace(m.pose[:2], p.points[-1], len(p.points))
                require(
                    m.grid.clear_path(route, p.radius, turn)
                    and m.grid.check(m.pose[:2], route[0], p.radius + NOISE.spread(0)),
                    "Route changed. Preview again",
                )
                # Apply one rigid transform to the reviewed reference. No intermediate goals.
                world = frame.odom[:2] + (route - m.pose[:2]) @ rot(frame.odom[2] - m.pose[2])
                goal = dict(
                    frame="global", x=float(world[-1, 0]), y=float(world[-1, 1]), theta=float(frame.odom[2] + turn)
                )
                if p.curved or arc(route)[-1] > 2.0:
                    goal["curve"] = dict(reset_id=frame.epoch, xy=world.tolist())
                self.current(generation)
                snapshot = await self.robot.check(goal)
                state = await self.robot.state()
                require(
                    guard(state, frame.epoch) == expected and near(state["pose_world"], frame.odom, 0.015, 0.02),
                    "Session, goal or pose changed",
                )
                require(
                    time.monotonic() - frame.received < 3 and time.monotonic() < p.deadline,
                    "Preview or check expired",
                )
                caps = state["caps"]
                require(caps == p.caps, "Motion caps changed")
                require(
                    arc(route)[-1] + np.linalg.norm(route[0] - m.pose[:2]) <= caps["max_distance"]
                    and abs(turn) <= caps["max_rotation"],
                    "Motion limits changed",
                )
                self.current(generation)
                active = True
                gid = await self.robot.drive(goal, snapshot, speed, p.mode)
                self.current(generation)
                result = await self.robot.wait(gid, lambda: self.monitor_motion(frame))
                active = False
                self.progress.update(duration_s=result.get("duration_s"), odom_error_m=result.get("err_pos"))
                self.current(generation)
            self.progress["status"] = "reached"
        except (Exception, asyncio.CancelledError) as exc:
            self.progress.update(status="interrupted", detail=str(exc) or type(exc).__name__)
            if active:
                await self.brake()

    async def brake(self):
        try:
            await self.robot.stop()
        except Exception as exc:
            self.progress.update(status="stop unconfirmed", detail=str(exc))
            return False
        return True

    async def stop(self):
        self.generation += 1
        self.discard()
        if self.busy:
            self.progress["status"] = "stopping"
            if not await self.brake():
                raise HTTPException(503, "Stop unconfirmed. Check the robot immediately")
        return dict(self.progress, busy=self.busy)


def create_app(url, directory, transport=None, ports=None):
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=url, transport=transport, trust_env=False, timeout=4.0) as client:
            app.state.client = client
            if ports:
                from .lidar import DirectServo, Navigator

                ctrl = Navigator(DirectServo(client), ports)
            else:
                ctrl = Controller(Mapper(directory), Robot(client))
            app.state.controller = ctrl
            try:
                yield
            finally:
                ctrl.discard()
                if ctrl.busy:
                    await ctrl.stop()
                    await ctrl.task

    app = FastAPI(title="SLAM navigation" if ports else "Map navigation", lifespan=lifespan)

    @app.exception_handler(Refused)
    async def refused(request, exc):
        return JSONResponse({"detail": str(exc)}, 409)

    @app.exception_handler(httpx.HTTPError)
    async def offline(request, exc):
        return JSONResponse({"detail": str(exc)}, 502)

    @app.get("/", response_class=HTMLResponse)
    async def page():
        return HTMLResponse(
            Path(__file__).with_name("lidar.html" if ports else "page.html").read_text(),
            headers={"Cache-Control": "no-store"},
        )

    from ...nodes.common.server import add_base_routes

    add_base_routes(app, lambda: dict(node="slam", state=app.state.controller.progress["status"]))
    meta = node_meta("slam", app.title, "2" if ports else "1", "slam", actuated=bool(ports))
    meta["endpoints"]["stop"] = "stop"
    add_page_routes(app, meta)

    @app.get("/state")
    async def state():
        c = app.state.controller
        if ports:
            return dict(
                state=c.progress["status"],
                **c.progress,
                busy=c.busy,
                preview=c.pending is not None,
                source="lidar_slam",
            )
        return dict(
            **c.progress,
            health=c.health(),
            busy=c.busy,
            preview=c.pending is not None,
            atlas=c.mapper.reference is not None,
            tracking=c.mapper.status,
        )

    if ports:

        @app.post("/enable")
        async def enable(body: Input):
            ctrl = app.state.controller
            require(not ctrl.busy, "Busy")
            await ctrl.scene()
            return await ctrl.robot.enable()

        @app.post("/disable")
        async def disable():
            ctrl = app.state.controller
            require(not ctrl.busy, "Cancel and wait for braking first")
            return await ctrl.robot.disable()

        @app.post("/estop")
        async def estop():
            ctrl = app.state.controller
            ctrl.generation += 1
            ctrl.discard()
            return await ctrl.robot.post("estop", reason="SLAM navigation emergency stop")

        @app.get("/live")
        async def live(detection: Detection = "full"):
            return await app.state.controller.live(detection)

    @app.post("/observe")
    async def observe(body: Observe, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return await app.state.controller.observe(body)

    @app.post("/preview")
    async def preview(click: Click, request: Request, response: Response):
        out, receipt = await app.state.controller.preview(click)
        response.headers["Cache-Control"] = "no-store"
        if receipt is None:
            return out
        response.headers["ETag"] = f'"{receipt}"'
        response.set_cookie(
            COOKIE,
            receipt,
            max_age=int(TTL),
            httponly=True,
            samesite="strict",
            path=request.scope.get("root_path", "") + "/run",
        )
        return out

    @app.post("/run", status_code=202)
    async def run(body: Confirm, request: Request):
        """Consume the current preview. Use the same cookie jar or echo the preview ETag in If-Match."""
        require(body.confirm, "Confirmation required")
        header = request.headers.get("if-match")
        if request.headers.get("origin") or request.headers.get("sec-fetch-mode"):
            require(header, "Browser must match the displayed preview")
        receipt = (
            header[1:-1]
            if header and header.startswith('"') and header.endswith('"')
            else (request.cookies.get(COOKIE) if header is None else None)
        )
        return app.state.controller.run(receipt, body.odom_limit_m) if ports else app.state.controller.run(receipt)

    @app.post("/stop")
    async def stop():
        return await app.state.controller.stop()

    return app
