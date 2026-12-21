"""Human-reviewed map navigation. One fixed map route, short overlapping servo windows."""

import asyncio
import base64
import json
import math
import secrets
import time
from dataclasses import dataclass, replace
from io import BytesIO

import cv2
import httpx
import numpy as np
from scipy.spatial import cKDTree

from ...nodes.lidar_obstacles.grid import DTYPE
from ...nodes.swerve.constants import FRAME
from ...nodes.pose_servo.planner import stop_distance
from .mapping import Grid, Refused, require
from .registration import rot, wrap
from .server import TTL, Controller, near
from .trajectory import NOISE, arc

HORIZON = 0.26
ALIGN = math.radians(25)
REFRESH = 0.16


HOLDER = "slam_navigation"
RADIUS = 0.40  # static map, including the upper body
CORNER = FRAME / math.sqrt(2)
MARGIN = 0.02
STRAIGHT = math.radians(5)


def check_sweep(hazards, local, pivot=False):
    """Low obstacles only. Cover the chords between samples and independent yaw."""
    if not len(hazards):
        return
    q = np.vstack(([0.0, 0.0], local))
    delta = np.diff(q, axis=0)
    # The connector from the observed centre to the first waypoint is a
    # tracking offset. Only the planned chords determine commanded heading.
    headings = np.arctan2(delta[1:, 1], delta[1:, 0])
    straight = not pivot and len(headings) and np.all(abs(headings) <= STRAIGHT)
    mid = (q[:-1] + q[1:]) / 2
    half = FRAME / 2 * (math.cos(STRAIGHT) + math.sin(STRAIGHT))
    reach = (half + MARGIN) * math.sqrt(2) if straight else CORNER + MARGIN
    radius = reach + np.linalg.norm(delta, axis=1) / 2
    candidates = cKDTree(hazards).query_ball_point(mid, radius)
    for i, ids in enumerate(candidates):
        if not ids:
            continue
        points = hazards[ids]
        if straight:
            # A square enclosing the frame over +/-5 degrees, swept along this chord.
            hit = (abs(points - mid[i]) <= half + MARGIN + abs(delta[i]) / 2).all(axis=1)
        else:
            # Independent yaw can sweep every corner. Use point-to-segment
            # distance so sampling density never changes the clearance.
            v = delta[i]
            t = np.clip((points - q[i]) @ v / max(v @ v, 1e-12), 0, 1)
            hit = np.linalg.norm(points - q[i] - t[:, None] * v, axis=1) <= CORNER + MARGIN
        if not hit.any():
            continue
        x, y = points[hit][0]
        raise Refused(f"Low obstacle in swept footprint (base x {x:+.2f} m, y {y:+.2f} m)")


class DirectServo:
    def __init__(self, client):
        self.client = client

    async def get(self, url):
        return (await self.client.get(url)).raise_for_status().json()

    async def post(self, route, **body):
        response = await self.client.post("pose_servo/" + route, json=body)
        if response.status_code == 422:
            raise Refused(f"Pose servo rejected {route} · {response.json().get('detail', response.text)}")
        return response.raise_for_status().json()

    async def enable(self):
        await self.get("pose_servo/curve_stream")
        return await self.post("enable", client=HOLDER)

    async def disable(self):
        s = await self.state()
        require(s["holder"] == HOLDER and s["status"] == "idle", "Need idle navigation servo")
        return await self.post("disable")

    async def state(self):
        return await self.get("pose_servo/state")

    async def stop(self):
        return await self.post("stop")

    async def drive(self, goal, speed, lease):
        goal["curve"]["lease_id"] = lease
        return (await self.post("goal", **goal, speed=speed, mode="independent", pos_tol=0.015, on_reach="terminate"))[
            "goal_id"
        ]


class WindowGrid(Grid):
    max_length = math.inf

    @property
    def noise(self):
        return self

    def spread(self, d, turn=0):
        return NOISE.spread(np.minimum(d, HORIZON), math.pi)


def decode(data, detection="full"):
    start = 4 + int.from_bytes(data[:4], "little")
    m = json.loads(data[4:start])
    cells = np.frombuffer(data, DTYPE, offset=start)
    require(
        len(cells) == m["cells"]
        and m["state"] == "live"
        and m["span_ms"] >= 500
        and m["age_ms"] <= 220
        and not m["slip_risk"],
        "Unreliable obstacle grid",
    )
    xy = np.column_stack((cells["x_cm"], cells["y_cm"])) / 100
    held = np.asarray(m.get("remembered_xy_m", [])).reshape(-1, 2)
    mask = cells["hazard"] != 0
    if detection == "reduced":
        mask &= cells["height_mm"] >= 20
        held = held[np.asarray(m["remembered_height_mm"]) >= 20]
    hazards = np.empty((0, 2)) if detection == "off" else np.vstack((xy[mask], held))
    return m, hazards, xy[(cells["age_ms"] < 300) & (abs(cells["height_mm"]) < 12)]


@dataclass
class Scene:
    stamp: float
    key: tuple
    pose: np.ndarray
    odom: np.ndarray
    hazards: np.ndarray
    floor: np.ndarray
    revision: int
    uncorrected: float = 0.0
    predicted: bool = False

    def local(self, path):
        return (path - self.pose[:2]) @ rot(-self.pose[2])

    def check(self, path, turn=False, speed=.30, caps=None):
        q = self.local(path)
        check_sweep(self.hazards, q, turn)
        if turn:
            return
        tangent = np.diff(q, axis=0)
        # The full command is collision checked above. Only slow for a
        # future visibility limit when we need the distance to decelerate.
        d = arc(q)
        outside = np.flatnonzero(abs(np.arctan2(tangent[:, 1], tangent[:, 0])) >= ALIGN)
        n = int(outside[0]) if len(outside) else len(tangent)
        crawl = min(speed, .05)
        if n == 0:
            return crawl
        visible = d[n] if len(outside) else math.inf
        # Test floor support across the tracks up to the first bend outside
        # the field of view. Keep sparse cells beyond that out of this test.
        forward = q[:n + 1]
        x, y = np.meshgrid(np.arange(.29, .37 + forward[-1, 0], .05), np.arange(-.25, .26, .05))
        strip = np.c_[x.ravel(), y.ravel()]
        strip[:, 1] += np.interp(strip[:, 0] - .29, forward[:, 0], forward[:, 1])
        supported = cKDTree(self.floor).query(strip)[0].reshape(x.shape) < .055
        bad = np.flatnonzero(supported.mean(axis=0) < .7)
        if len(bad):
            visible = min(visible, bad[0] * .05)
        if math.isinf(visible):
            return speed
        caps = caps or {}
        accel, jerk = caps.get("max_accel", .5), caps.get("max_jerk", 2.)
        def need(v):
            return .35 * v + stop_distance(v, accel, jerk)
        if visible >= need(speed):
            return speed
        lo, hi = crawl, speed
        for _ in range(10):
            v = (lo + hi) / 2
            if need(v) <= visible:
                lo = v
            else:
                hi = v
        return lo


def plan_route(grid, scene, target):
    start = scene.pose[:2]
    path = grid.plan(start, target, RADIUS)
    try:
        check_sweep(scene.hazards, scene.local(path))
        return path, None
    except Refused as conflict:
        # Try a detour. Close points cannot be inflated into the start cell.
        # All points still participate in the final continuous sweep check.
        far = scene.hazards[np.linalg.norm(scene.hazards, axis=1) > RADIUS + 3 * grid.res + grid.spread(0)]
        if len(far):
            idx = grid.index(far @ rot(scene.pose[2]) + start)
            idx = idx[((idx >= 0) & (idx < [grid.w, grid.h])).all(axis=1)]
            grid.update([(np.array([], int), idx[:, 1] * grid.w + idx[:, 0])])
            try:
                other = grid.plan(start, target, RADIUS)
                check_sweep(scene.hazards, scene.local(other))
                return other, None
            except Refused:
                pass
        return path, str(conflict)


def headings(path, initial):
    # Heading at each route sample is the chord over the next local window.
    # Tight bends shorten the aiming chord, never the checked reference.
    yaw = np.array([local_window(path, np.r_[xy, 0.0], i)[2] for i, xy in enumerate(path[:-1])])
    yaw = np.r_[yaw, yaw[-1]]
    turns = np.flatnonzero(abs(wrap(np.diff(np.r_[initial, yaw]))) > ALIGN)
    return yaw, turns.tolist()


def local_window(path, pose, index, horizon=HORIZON):
    # Project locally to prevent jumps across nearby branches.
    i = index + int(np.argmin(np.linalg.norm(path[index : index + 9] - pose[:2], axis=1)))
    i = min(i, len(path) - 2)
    a = path[i : i + math.ceil(horizon / .015) + 2]
    d = arc(a)
    j = max(2, int(np.searchsorted(d, horizon, side="right")))
    a = a[:j]
    # Aim along the reviewed arc. Steering back onto it should not swing
    # the head towards each lateral correction or change yaw at a knot.
    chord = min(HORIZON, d[:j][-1])
    target = np.array([np.interp(chord, d[:j], axis) for axis in a.T])
    yaw = math.atan2(*(target - a[0])[::-1])
    offset = pose[:2] - a[0]
    if np.any(offset):
        # Start the servo curve at the measured centre. Blend onto the
        # approved route with zero correction slope at the far end.
        u = d[:j] / d[:j][-1]
        joined = a + (1 - u[:, None]) ** 2 * offset
        joined[0] = pose[:2]
        distance = arc(joined)
        if distance[-1] < 1e-5:
            return i, pose[None, :2], pose[2]
        length = min(horizon, distance[-1])
        samples = np.linspace(0, length, max(3, math.ceil(length / .02) + 1))
        a = np.column_stack([np.interp(samples, distance, axis) for axis in joined.T])
    return i, a, yaw


def reference(scene, path, yaw, previous):
    local = scene.local(path)
    xy = local @ rot(scene.odom[2]) + scene.odom[:2]
    if len(xy) == 2:
        xy = np.linspace(xy[0], xy[-1], 3)
    return dict(
        frame="global",
        x=float(xy[-1, 0]),
        y=float(xy[-1, 1]),
        theta=float(scene.odom[2] + wrap(yaw - scene.pose[2])),
        curve=dict(reset_id=scene.key[1], xy=xy.tolist(), stream_t=scene.stamp, previous_goal=previous),
    )


@dataclass
class Plan:
    receipt: str
    deadline: float
    points: np.ndarray
    start: Scene
    radius: float
    session: tuple
    caps: dict
    grid: Grid
    headings: np.ndarray
    detection: str = 'full'
    odom_limit_m: float = 3.0


def estimate(state, m, hazards, floor, previous=None, limit=0.0):
    """Use the last accepted map transform across temporary scan-match losses."""
    key = (state.get("run_id"), m["epoch"])
    require(key[0] and state.get("session") == "live", "No live SLAM session")
    require(state["state"] in ("running", "degraded", "confirming", "searching"),
            f"SLAM {state['state']} · {state.get('error', '')}")
    require(state.get("epoch") == m["epoch"], f"Epoch mismatch · SLAM {state.get('epoch')} / grid {m['epoch']}")
    require(state.get("tilt_rad") is not None, "SLAM head tilt unavailable")
    if previous is not None:
        require(previous.key[0] == key[0], "SLAM run changed")
        require(previous.key[1] == key[1], "Odometry reset")
    o = np.asarray(m["odom"])
    if (state["state"] == "running" and state.get("localized") and state["overlap"] >= .55
            and abs(state["t"] - m["t"]) < .23 and state.get("map_from_odom") is not None):
        t = np.asarray(state["map_from_odom"])
        pose = np.r_[t[:2, :2] @ o[:2] + t[:2, 3], wrap(o[2] + math.atan2(t[1, 0], t[0, 0]))]
        return Scene(m["t"], key, pose, o, hazards, floor, state["revision"])
    # ICP disagreement raises odometry uncertainty. An accepted fused map
    # fix remains usable. Only prediction needs trustworthy uncorrected wheels.
    require(not state.get("slip_risk", True), "No accepted LiDAR fix during suspected wheel slip")
    require(previous is not None, "Need a current map fix to plan")
    delta = o[:2] - previous.odom[:2]
    travelled = previous.uncorrected + float(np.linalg.norm(delta))
    # Minimum reserve. The monitor also checks the configured servo braking distance.
    require(travelled + .06 < limit, f"No map fix · braking before {limit:g} m odometry limit")
    angle = previous.pose[2] - previous.odom[2]
    pose = np.r_[previous.pose[:2] + delta @ rot(angle), wrap(o[2] + angle)]
    return Scene(m["t"], key, pose, o, hazards, floor, previous.revision, travelled, True)


def continuity(last, current, caps=None):
    """Validate physical motion in odometry. Map corrections are not motion."""
    dt = current.stamp - last.stamp
    require(current.key == last.key, "SLAM run or estimator epoch changed")
    require(dt >= 0, f"Obstacle timestamp moved backwards by {-dt:.3f} s")
    require(dt < .35, f"Obstacle monitor missed {dt:.3f} s of updates")
    delta = current.odom[:2] - last.odom[:2]
    distance = float(np.linalg.norm(delta))
    turn = float(wrap(current.odom[2] - last.odom[2]))
    caps = caps or {}
    require(distance <= .03 + caps.get("max_speed", .3) * dt, f"Odometry moved {distance:.3f} m in {dt:.3f} s")
    require(abs(turn) <= .06 + caps.get("max_omega", .8) * dt, f"Odometry rotated {math.degrees(turn):.1f}° in {dt:.3f} s")
    predicted = last.pose[:2] + delta @ rot(last.pose[2] - last.odom[2])
    return dict(
        sample_interval_s=dt,
        map_correction_m=float(np.linalg.norm(current.pose[:2] - predicted)),
        map_correction_rad=float(wrap(current.pose[2] - last.pose[2] - turn)),
    )


def motion_window(caps):
    v = caps["max_speed"]
    reserve = stop_distance(v, caps["max_accel"], caps["max_jerk"]) + .35 * v
    # Cover one refresh cycle and the braking tail, including sensor delay.
    horizon = max(HORIZON, .85 * v + reserve + .04)
    require(horizon + .04 < caps["max_distance"] and horizon < 10,
            f"Servo curve needs {horizon + .04:.2f} m · adjust speed, braking or max distance")
    return horizon, reserve


def at_servo(scene, state):
    """Reproject the same observation to the newer estimator sample at dispatch."""
    row = state.get("latest") or {}
    if not row or row["t"] <= scene.stamp:
        return scene
    require(state["estimator"]["reset_id"] == scene.key[1], "Estimator reset before dispatch")
    o = np.array([row["x"], row["y"], row["theta"]])
    angle = scene.pose[2] - scene.odom[2]
    xy = scene.pose[:2] + (o[:2] - scene.odom[:2]) @ rot(angle)
    def move(points):
        return (points @ rot(scene.odom[2]) + scene.odom[:2] - o[:2]) @ rot(-o[2])
    return replace(scene, pose=np.r_[xy, wrap(o[2] + angle)], odom=o,
                   hazards=move(scene.hazards), floor=move(scene.floor))


class Navigator(Controller):
    def __init__(self, robot, ports):
        super().__init__(None, robot)
        self.slam, self.obs = [f"http://127.0.0.1:{p}/" for p in ports]
        self.view = None
        self.cache = None

    async def scene(self, detection="full", previous=None, limit=0.0):
        async with asyncio.timeout(0.30):
            state, raw = await asyncio.gather(
                self.robot.get(self.slam + "state"), self.robot.client.get(self.obs + "grid")
            )
        m, h, f = decode(raw.raise_for_status().content, detection)
        return estimate(state, m, h, f, previous, limit)

    async def raster(self, s):
        if self.cache is None or self.cache[0] != (s.key, s.revision):
            r = await self.robot.client.get(self.slam + "navigation", timeout=10)
            with np.load(BytesIO(r.raise_for_status().content)) as z:
                require(str(z["run"]) == s.key[0], "Map changed")
                self.cache = ((s.key, int(z["revision"])), z["grid"], z["origin"], float(z["res"]))
        _, base, origin, res = self.cache
        return WindowGrid(base, origin, res)

    async def live(self, detection="full"):
        if self.busy and hasattr(self, "last"):
            s = self.last
        else:
            s = await self.scene(detection)
        h = s.hazards @ rot(s.pose[2]) + s.pose[:2]
        return dict(
            predicted=s.predicted, odom_since_fix_m=s.uncorrected, frame_m=FRAME, pose=s.pose.tolist(), stamp=s.stamp, run=s.key[0], hazards=np.unique(np.round(h, 2), axis=0).tolist()
        )

    async def observe(self, body):
        async with self.lock:
            require(not self.busy and not body.survey and body.seed is None, "Need idle live map")
            self.discard()
            s = await self.scene()
            g = await self.raster(s)
            self.view = (s, g)
            img = np.full((*g.base.shape, 3), (30, 24, 18), np.uint8)
            img[g.base == 0] = (87, 69, 48)
            img[g.base == 100] = (211, 220, 206)
            return dict(
                run=s.key[0],
                stamp=s.stamp,
                pose=s.pose.tolist(),
                origin=g.origin.tolist(),
                res=g.res,
                image=base64.b64encode(cv2.imencode(".png", img[::-1])[1]).decode(),
            )

    async def ready(self, s):
        state, cap = await asyncio.gather(self.robot.state(), self.robot.get("pose_servo/curve_stream"))
        require(cap["version"] == 1, "Need streaming pose servo")
        require(state["holder"] == HOLDER and state["enabled"] and state["status"] == "idle", "Enable navigation first")
        require(
            not state["chocked"]
            and not state["covered"]
            and state["estimator"]["reset_id"] == s.key[1]
            and state["estimator"]["health"] == "ok"
            and state["config"]["require_imu"]
            and state["swerve_lease_id"] is not None,
            "Base locked or estimator unhealthy",
        )
        return (state["swerve_lease_id"], (state["goal"] or {}).get("goal_id")), state["config"]

    async def preview(self, click):
        async with self.lock:
            require(
                not self.busy and self.view and click.view == "bev" and click.heading_rad is None,
                "Use the map and automatic heading",
            )
            self.discard()
            generation = self.generation
            view, _ = self.view
            s = await self.scene(click.detection)
            require(view.stamp == click.stamp and view.key == s.key, "Refresh the map")
            g = await self.raster(s)
            reason = None
            radius = RADIUS
            try:
                session, caps = await self.ready(s)
                motion_window(caps)
                require(caps and caps["max_distance"] >= 0.32 and caps["max_speed"] > 0, "Check motion limits")
            except httpx.HTTPError:
                reason = "Preview only · Check pose servo availability"
            except Refused as e:
                reason = "Preview only · " + str(e)
            target = self.view[1].target(click.pixel)
            path, blocked = await asyncio.to_thread(plan_route, g, s, target)
            reason = blocked or reason
            yaw, turns = headings(path, s.pose[2])
            self.current(generation)
            receipt = None
            if not reason:
                receipt = secrets.token_urlsafe(24)
                self.pending = Plan(receipt, time.monotonic() + TTL, path, s, radius, session, caps, g, yaw, click.detection, click.odom_limit_m)
                self.expiry = asyncio.get_running_loop().call_later(TTL, self.discard)
            return dict(
                detection=click.detection, odom_limit_m=click.odom_limit_m,
                path_m=path.tolist(),
                heading_rad=yaw.tolist(),
                turn_indices=turns,
                radius_m=radius,
                distance_m=float(arc(path)[-1]),
                runnable=bool(receipt),
                reason=reason,
                expires_in_s=TTL if receipt else 0,
            ), receipt

    async def execute(self, p, generation):
        self.progress.update(detection=p.detection, odom_limit_m=p.odom_limit_m)
        self.index = 0
        self.turning = True
        self.issued = False
        self.reduce = asyncio.Event()
        self.last = p.start
        self.sent = None
        jobs = []
        try:
            session, caps = await self.ready(p.start)
            require(
                session == p.session and caps == p.caps,
                "Robot or envelope changed",
            )
            s = await self.scene(p.detection)
            require(
                s.key == p.start.key
                and s.stamp > p.start.stamp
                and near(s.pose, p.start.pose, 0.015, 0.025)
                and near(s.odom, p.start.odom, 0.015, 0.025)
                and time.monotonic() < p.deadline,
                "Preview stale",
            )
            grid = await self.raster(s)
            require(grid.clear_path(p.points, p.radius, 0), "Map changed along path")
            self.current(generation)
            p.grid = grid
            self.last = await self.scene(p.detection)
            require(self.last.key == s.key and near(self.last.pose, s.pose, 0.015, 0.02), "Moved before dispatch")
            self.current(generation)
            self.turning = abs(wrap(p.headings[0] - self.last.pose[2])) > math.radians(95)
            jobs = [asyncio.create_task(fn(p, generation)) for fn in (self.monitor, self.stream)]
            done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            for job in done:
                job.result()
            self.current(generation)
            self.progress.update(status="reached")
        except (Exception, asyncio.CancelledError) as exc:
            self.generation += 1
            self.progress.update(status="interrupted", detail=str(exc) or type(exc).__name__)
            if self.issued:
                await self.brake()
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    async def monitor(self, p, generation):
        while True:
            self.current(generation)
            last = self.last
            s = await self.scene(p.detection, last, p.odom_limit_m)
            self.progress.update(predicted=s.predicted, odom_since_fix_m=s.uncorrected)
            self.progress.update(continuity(last, s, p.caps))
            horizon, reserve = motion_window(p.caps)
            if s.predicted:
                require(s.uncorrected + reserve < p.odom_limit_m, "Braking before odometry limit")
            if self.sent is not None:
                # Check the actual outstanding reference, even between replans.
                odom_path = self.sent
                local = (odom_path - s.odom[:2]) @ rot(-s.odom[2])
                nearest = int(np.argmin(np.linalg.norm(local, axis=1)))
                remaining = np.vstack(([0., 0.], local[nearest:]))
                check_sweep(s.hazards, remaining, abs(wrap(self.sent_yaw - s.odom[2])) > STRAIGHT)
                mapped = remaining @ rot(s.pose[2]) + s.pose[:2]
                require(p.grid.clear_path(mapped, p.radius, 0), "Active window lacks mapped clearance")
            if self.turning:
                require(p.grid.check(s.pose[:2], s.pose[:2], p.radius), "Turn lacks mapped clearance")
                s.check(s.pose[None, :2], True)
            else:
                i, window, _ = local_window(p.points, s.pose, self.index, horizon)
                if s.check(window, speed=p.caps["max_speed"], caps=p.caps) < self.progress.get("speed_m_s", 0.05):
                    self.reduce.set()
                self.index = i
            self.last = s
            await asyncio.sleep(0.065)

    async def stream(self, p, generation):
        gid = None
        due = 0.0
        sent_stamp = -math.inf
        speed = p.caps["max_speed"]
        horizon, _ = motion_window(p.caps)
        best = 0
        moved = time.monotonic()
        turning = False
        while True:
            self.current(generation)
            if gid is not None:
                state = await self.robot.state()
                require(
                    state["holder"] == HOLDER
                    and state["swerve_lease_id"] == p.session[0]
                    and state["config"] == p.caps,
                    "Servo ownership or limits changed",
                )
                r = state["goal"] or {}
                require(r["goal_id"] == gid, "Goal replaced")
                if r["result"] is not None:
                    require(r["result"] == "reached", "Servo interrupted")
                    self.sent = None
                    gid = None
                    due = 0
                    if not turning and np.linalg.norm(self.last.pose[:2] - p.points[-1]) < 0.045:
                        return
                    require(turning, "Window ended before destination")
                    turning = False
                    moved = time.monotonic()
            if gid is not None and not turning and np.linalg.norm(self.last.pose[:2] - p.points[-1]) < 0.035:
                await asyncio.sleep(0.06)
                continue
            if self.last.stamp <= sent_stamp or (time.monotonic() < due and not self.reduce.is_set()):
                await asyncio.sleep(0.025)
                continue
            start = time.monotonic()
            if self.index > best:
                moved = start
                best = self.index
            require(turning or start - moved < max(3.0, 0.07 / speed), "No progress on reviewed path")
            if gid is None:
                state = await self.robot.state()
                require(
                    state["holder"] == HOLDER
                    and state["swerve_lease_id"] == p.session[0]
                    and state["status"] == "idle",
                    "Base no longer available",
                )
            s = at_servo(self.last, state)
            i, path, yaw = local_window(p.points, s.pose, self.index, horizon)
            if len(path) == 1:
                if gid is None:
                    return
                await asyncio.sleep(.06)
                continue
            turn = float(wrap(yaw - s.pose[2]))
            self.reduce.clear()
            limit = min(speed, 0.05)
            # Only rearward departures pivot first. Begin translating
            # towards side goals while yaw is still converging.
            if turning and abs(turn) <= math.radians(95):
                moved = start
            turning = abs(turn) > math.radians(95)
            self.turning = turning
            if turning:
                require(p.grid.check(s.pose[:2], s.pose[:2], p.radius), "Turn lacks mapped clearance")
                s.check(s.pose[None, :2], True)
                require(abs(turn) <= p.caps["max_rotation"], "Turn exceeds rotation limit")
                self.sent = None
                goal = reference(s, s.pose[None, :2], yaw, gid)
            else:
                require(p.grid.clear_path(path, p.radius, 0), "Rejoining route lacks mapped clearance")
                limit = min(speed, s.check(path, speed=speed, caps=p.caps))
                goal = reference(s, path, yaw, gid)
                self.sent_yaw = goal["theta"]
                self.sent = np.asarray(goal["curve"]["xy"])
            self.current(generation)
            self.issued = True
            new = await self.robot.drive(goal, limit, p.session[0])
            self.current(generation)
            require(gid is None or new == gid, "Servo stream changed")
            gid = new
            self.progress.update(
                goal_id=gid,
                speed_m_s=limit,
                speed_reason="pivot" if turning else "alignment or floor coverage" if limit < speed else "servo cap",
                turning=turning,
                index=i,
                window_m=path.tolist() if not turning else [],
                stamp=s.stamp,
            )
            sent_stamp = s.stamp
            due = start + REFRESH
