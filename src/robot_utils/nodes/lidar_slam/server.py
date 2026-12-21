"""Local analysis node. Only the acquisition nodes own hardware."""

import asyncio
import json
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..common.server import add_base_routes, add_page_routes, node_meta, setup_app
from . import __version__
from .engine import Mapper, warp
from .inputs import live, planar, replay
from .library import Library
from .motion import Motion


class Run(BaseModel):
    session: str = Field(default="live", pattern=r"^[A-Za-z0-9_-]+$")
    mode: Literal["auto", "new", "localize", "extend"] = "auto"
    atlas: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")
    seed: tuple[float, float, float] | None = None
    near: float = Field(1.0, ge=0.1, le=10)
    far: float = Field(15.0, gt=0.1, le=100)


class Core(BaseModel):
    source: str
    title: str = Field(min_length=1, max_length=60)


class Runner:
    def __init__(self, root, proxy):
        self.recordings = root / "recordings"
        self.maps = root / "lidar-maps"
        self.proxy = proxy.rstrip("/") + "/nodes"
        self.lock = threading.RLock()
        self.library = Library(self.maps)
        self.draft = None
        self.selected = self.library.default()
        self.core_count = 0
        self.stop = threading.Event()
        self.motion = Motion()
        self.anchor = None
        self.thread = None
        self.status = {"state": "idle"}
        self.points = b""
        self.track = []
        self.revision = 0
        self.nav_source = None
        self.run_id = None

    def catalog(self):
        sessions = []
        for p in sorted(self.recordings.glob("*"), reverse=True):
            if not next(p.glob("lidar.packets.*.bin"), None) or not next(p.glob("estimator.*.bin"), None):
                continue
            try:
                if json.loads((p / "session.json").read_text()).get("stopped_wall"):
                    sessions.append(p.name)
            except (ValueError, OSError):
                continue
        entries = self.library.entries()
        return dict(
            sessions=sessions,
            maps=[e["id"] for e in entries],
            entries=entries,
            preload=self.library.default(),
            selected=self.selected,
        )

    def idle(self):
        if self.thread and self.thread.is_alive():
            raise HTTPException(409, "Stop tracking first")
        if self.draft:
            raise HTTPException(409, "Save or discard the current extension first")

    def snapshot(self, m, r):
        self.maps.mkdir(parents=True, exist_ok=True)
        name = f"{r.session}-{time.time_ns()}"
        m.save(self.maps / (name + ".npz"))
        with (self.maps / (name + ".json")).open("x") as f:
            json.dump(dict(options=r.model_dump(), status=self.status, track=self.track), f)
        return name

    def finish(self, keep):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise HTTPException(409, "Stop tracking first")
            if not self.draft:
                raise HTTPException(409, "No extension")
            m, r = self.draft
            name = self.snapshot(m, r) if keep else r.atlas
            self.draft = None
            return self.open_map(name)

    def open_map(self, name):
        with self.lock:
            self.idle()
            path = self.library.path(name)
            m = Mapper(path, fixed=True)
            info = json.loads(path.with_suffix(".json").read_text())
            if path.parent == self.library.cores:
                self.selected = name
            self.core_count = len(m.poses) if path.parent == self.library.cores else 0
            self.refresh(m)
            self.track = info["track"]
            self.status = dict(info["status"], state="loaded", saved=name, localized=False, working=0)
            return self.status

    def start(self, r):
        with self.lock:
            self.idle()
            if r.mode == "auto":
                r = r.model_copy(update={"atlas": r.atlas or self.selected})
                if not r.atlas or self.library.path(r.atlas).parent != self.library.cores:
                    raise HTTPException(422, "Select a protected core first")
                self.selected = r.atlas
            if r.near >= r.far or (r.seed and not np.isfinite(r.seed).all()):
                raise HTTPException(422, "Invalid seed or range")
            if r.session != "live" and r.session not in self.catalog()["sessions"]:
                raise HTTPException(422, "Select a completed recording")
            if r.mode != "new" and r.atlas not in self.catalog()["maps"]:
                raise HTTPException(422, "Select a saved map")
            self.run_id = uuid.uuid4().hex
            self.nav_source = None
            self.stop.clear()
            self.motion = Motion()
            self.anchor = None
            self.status = dict(state="starting", session=r.session, mode=r.mode)
            self.points = b""
            self.track = []
            self.revision += 1
            self.thread = threading.Thread(target=self.process, args=(r,), daemon=True)
            self.thread.start()
            return self.status

    def refresh(self, m):
        stride = max(1, int(np.ceil(sum(map(len, m.scans)) / 120000)))
        chunks = [warp(t, p[::stride]) for t, p in zip(m.poses, m.scans)]
        self.core_count = sum(map(len, chunks[: m.loaded])) if m.auto else 0
        self.points = np.vstack(chunks).astype("<f4").tobytes()
        self.nav_source = (self.run_id, self.revision + 1, tuple(m.poses), tuple(m.scans))
        self.revision += 1

    def process(self, r):
        stats = Counter()
        started = time.monotonic()
        updated = -1
        last_update = 0
        latest = None
        anchors = []
        try:
            m = Mapper(
                self.library.path(r.atlas) if r.mode != "new" else None,
                r.mode == "localize",
                planar(*r.seed) if r.seed else None,
                auto=r.mode == "auto",
            )
            if m.auto:
                self.refresh(m)
                updated = len(m.scans)
                self.status = dict(self.status, state="searching", atlas=r.atlas, localized=False, keyframes=m.loaded)
            options = dict(near=r.near, far=r.far)
            stream = (
                live(self.proxy, self.stop, stats, motion=self.motion, **options)
                if r.session == "live"
                else replay(self.recordings / r.session, stats, **options)
            )
            for s in stream:
                if self.stop.is_set():
                    break
                if not m.step(s):
                    if m.last_odom is None:
                        self.anchor = None
                    stats["rejected"] += 1
                    self.status = {
                        **self.status,
                        **stats,
                        "state": "searching" if m.auto and m.last_odom is None else "degraded",
                        "localized": False,
                        "pose": None,
                        "map_from_odom": None,
                        "tilt_rad": s.tilt_rad,
                        "tilt_error_rad": m.tilt_error,
                        "slip_risk": m.slip_risk,
                        "scan_pose": None,
                        "reason": m.reason,
                    }
                    continue
                stats["accepted"] += 1
                stats["repaired_blocks"] += s.repairs
                now = time.monotonic()
                if latest is not None:
                    stats["max_gap_ms"] = max(stats["max_gap_ms"], round((s.t - latest) * 1000, 2))
                if latest is not None and s.t - latest > 0.25:
                    stats["gaps"] += 1
                latest = s.t
                if not m.fixed:
                    idx = m.anchor if m.auto and not m.link_previous else len(m.poses) - 1
                    anchors.append((idx, np.linalg.inv(m.poses[idx]) @ m.pose))
                self.track.append([s.t, *m.pose[:3, 3].tolist(), float(np.arctan2(m.pose[1, 0], m.pose[0, 0]))])
                if len(m.scans) != updated and now - last_update > 0.8:
                    self.refresh(m)
                    updated = len(m.scans)
                    last_update = now
                self.status = dict(
                    state="confirming" if m.auto and m.confirmations < 3 else "running",
                    localized=not m.auto or m.confirmations >= 3,
                    working=len(m.poses) - m.loaded if m.auto else 0,
                    atlas=r.atlas,
                    session=r.session,
                    mode=r.mode,
                    t=s.t,
                    seq=s.seq,
                    epoch=s.epoch,
                    pose=m.pose.tolist(),
                    scan_pose=m.raw_match.tolist(),
                    tilt_rad=s.tilt_rad,
                    tilt_error_rad=m.tilt_error,
                    slip_risk=m.slip_risk,
                    innovation_m=m.innovation_m,
                    map_from_odom=None if m.auto and m.confirmations < 3 else (m.pose @ np.linalg.inv(s.odom)).tolist(),
                    keyframes=len(m.poses),
                    loops=m.loops,
                    overlap=round(m.overlap, 3),
                    sync_ms=round(s.sync_ms, 2),
                    delay_ms=round(s.delay_ms, 2),
                    hz=round(stats["accepted"] / (now - started), 1),
                    **stats,
                )
                if self.status["localized"]:
                    self.anchor = self.status
            if latest is None:
                raise ValueError("No usable synchronized sweeps")
            if anchors:
                # Carry each intervening estimate with its optimized keyframe.
                def corrected(row, anchor):
                    i, d = anchor
                    t = m.poses[i] @ d
                    return [row[0], *t[:3, 3].tolist(), float(np.arctan2(t[1, 0], t[0, 0]))]

                self.track = [corrected(r, a) for r, a in zip(self.track, anchors)]
            self.refresh(m)
            name = None
            if m.auto:
                if len(m.poses) > m.loaded:
                    self.draft = (m, r)
            elif not m.fixed and (r.session == "live" or not self.stop.is_set()):
                name = self.snapshot(m, r)
            self.status = dict(
                self.status, state="stopped" if self.stop.is_set() else "complete", saved=name, localized=False
            )
        except Exception as e:
            if r.mode == "auto" and anchors and len(m.poses) > m.loaded:
                self.draft = (m, r)
            self.status = dict(self.status, state="error", error=str(e), localized=False, map_from_odom=None)


def create_app(root=Path(".client"), proxy="http://127.0.0.1:8189", autostart=False):
    node = Runner(root, proxy)
    if node.selected:
        try:
            node.open_map(node.selected)
        except Exception as exc:
            node.status = dict(state="error", error=str(exc))

    @asynccontextmanager
    async def lifespan(app):
        if autostart and node.selected and node.status["state"] == "loaded":
            node.start(Run())
        yield
        node.stop.set()
        if node.thread:
            node.thread.join(2)

    app = FastAPI(title="LiDAR SLAM", version=__version__, lifespan=lifespan)
    setup_app(app)
    add_base_routes(app, lambda: dict(node="lidar_slam", state=node.status["state"]))
    add_page_routes(app, node_meta("lidar_slam", "LiDAR SLAM", __version__, "lidar_slam", actuated=False))

    @app.get("/", response_class=HTMLResponse)
    def home():
        return Path(__file__).with_name("page.html").read_text()

    @app.get("/catalog")
    def catalog():
        return node.catalog()

    @app.get("/state")
    def state():
        return dict(
            node.status,
            revision=node.revision,
            run_id=node.run_id,
            draft=bool(node.draft),
            core_points=node.core_count,
            selected=node.selected,
        )

    @app.post("/cores")
    def promote(body: Core):
        with node.lock:
            node.idle()
            name = node.library.promote(body.source, body.title)
            return node.open_map(name)

    @app.post("/preload")
    def preload(name: str | None = None):
        with node.lock:
            node.library.preload(name)
            return dict(preload=name)

    @app.post("/working/save")
    def save():
        return node.finish(True)

    @app.post("/working/discard")
    def discard():
        return node.finish(False)

    @app.get("/motion")
    async def motion():
        """Latest confirmed solve, synchronized estimator pose and bounded prediction."""
        status = node.status
        anchor = (
            node.anchor
            if status.get("session") == "live" and status["state"] in ("degraded", "confirming", "running")
            else None
        )
        estimate = node.motion.project(anchor) if anchor else None
        solved = anchor or status
        return dict(
            state=status["state"],
            t=solved.get("t"),
            pose=solved.get("pose"),
            live=estimate,
            slip_risk=status.get("slip_risk"),
            sent=time.monotonic(),
            revision=node.revision,
            count=len(node.track),
        )

    @app.get("/motion/stream")
    async def motion_stream():
        async def updates():
            last = None
            heartbeat = 0.0
            while True:
                data = await motion()
                key = (data["state"], data["t"], (data["live"] or {}).get("t"))
                if key != last or data["sent"] - heartbeat > 0.1:
                    last = key
                    heartbeat = data["sent"]
                    yield "data: " + json.dumps(data, separators=(",", ":")) + "\n\n"
                await asyncio.sleep(0.005)

        return StreamingResponse(
            updates(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        )

    @app.get("/navigation")
    def nav():
        """NPZ floor grid, XY origin, resolution, run and revision from unsampled keyframes."""
        from .navigation import navigation

        source = node.nav_source
        if source is None:
            raise HTTPException(409, "No map")
        run, revision, poses, scans = source
        grid, origin, res = navigation(poses, scans)
        buf = BytesIO()
        np.savez(buf, grid=grid, origin=origin, res=res, run=run, revision=revision)
        return Response(buf.getvalue(), media_type="application/octet-stream")

    @app.get("/points")
    def points():
        """Display sample of XYZ float32 triples, little endian, metres."""
        return Response(node.points, media_type="application/octet-stream")

    @app.get("/trajectory")
    def trajectory(start: int = 0):
        """Online estimates during mapping, keyframe-corrected after completion. Robot monotonic seconds, xyz metres and yaw radians."""
        return node.track[max(0, start) :]

    @app.post("/open/{name}")
    def open_map(name: str):
        return node.open_map(name)

    @app.post("/start")
    def start(body: Run):
        return node.start(body)

    @app.post("/stop")
    def stop():
        node.stop.set()
        return node.status

    return app
