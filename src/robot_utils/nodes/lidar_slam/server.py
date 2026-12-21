"""Local analysis node. Only the acquisition nodes own hardware."""

import json
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from ..common.server import add_base_routes, add_page_routes, node_meta, setup_app
from . import __version__
from .engine import Mapper, warp
from .inputs import live, planar, replay


class Run(BaseModel):
    session: str = Field(default="live", pattern=r"^[A-Za-z0-9_-]+$")
    mode: Literal["new", "localize", "extend"] = "new"
    atlas: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")
    seed: tuple[float, float, float] | None = None
    near: float = Field(1.0, ge=0.1, le=10)
    far: float = Field(15.0, gt=0.1, le=100)


class Runner:
    def __init__(self, root, proxy):
        self.recordings = root / "recordings"
        self.maps = root / "lidar-maps"
        self.proxy = proxy.rstrip("/") + "/nodes"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.status = {"state": "idle"}
        self.points = b""
        self.track = []
        self.revision = 0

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
        return dict(sessions=sessions, maps=sorted((p.stem for p in self.maps.glob("*.npz")), reverse=True))

    def open_map(self, name):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise HTTPException(409, "Already processing")
            if name not in self.catalog()["maps"]:
                raise HTTPException(404, "Unknown map")
            m = Mapper(self.maps / (name + ".npz"), fixed=True)
            info = json.loads((self.maps / (name + ".json")).read_text())
            self.refresh(m)
            self.track = info["track"]
            self.status = dict(info["status"], state="loaded", saved=name)
            return self.status

    def start(self, r):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise HTTPException(409, "Already processing")
            if r.near >= r.far or (r.seed and not np.isfinite(r.seed).all()):
                raise HTTPException(422, "Invalid seed or range")
            if r.session != "live" and r.session not in self.catalog()["sessions"]:
                raise HTTPException(422, "Select a completed recording")
            if r.mode != "new" and r.atlas not in self.catalog()["maps"]:
                raise HTTPException(422, "Select a saved map")
            self.stop.clear()
            self.status = dict(state="starting", session=r.session, mode=r.mode)
            self.points = b""
            self.track = []
            self.revision += 1
            self.thread = threading.Thread(target=self.process, args=(r,), daemon=True)
            self.thread.start()
            return self.status

    def refresh(self, m):
        stride = max(1, int(np.ceil(sum(map(len, m.scans)) / 120000)))
        self.points = np.vstack([warp(t, p[::stride]) for t, p in zip(m.poses, m.scans)]).astype("<f4").tobytes()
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
                self.maps / (r.atlas + ".npz") if r.mode != "new" else None,
                r.mode == "localize",
                planar(*r.seed) if r.seed else None,
            )
            options = dict(near=r.near, far=r.far)
            stream = (
                live(self.proxy, self.stop, stats, **options)
                if r.session == "live"
                else replay(self.recordings / r.session, stats, **options)
            )
            for s in stream:
                if self.stop.is_set():
                    break
                if not m.step(s):
                    stats["rejected"] += 1
                    self.status = {**self.status, **stats, "state": "degraded"}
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
                    anchors.append((len(m.poses) - 1, np.linalg.inv(m.poses[-1]) @ m.pose))
                self.track.append([s.t, *m.pose[:3, 3].tolist(), float(np.arctan2(m.pose[1, 0], m.pose[0, 0]))])
                if len(m.scans) != updated and now - last_update > 0.8:
                    self.refresh(m)
                    updated = len(m.scans)
                    last_update = now
                self.status = dict(
                    state="running",
                    session=r.session,
                    mode=r.mode,
                    t=s.t,
                    seq=s.seq,
                    pose=m.pose.tolist(),
                    map_from_odom=(m.pose @ np.linalg.inv(s.odom)).tolist(),
                    keyframes=len(m.poses),
                    loops=m.loops,
                    overlap=round(m.overlap, 3),
                    sync_ms=round(s.sync_ms, 2),
                    delay_ms=round(s.delay_ms, 2),
                    hz=round(stats["accepted"] / (now - started), 1),
                    **stats,
                )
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
            if not m.fixed and (r.session == "live" or not self.stop.is_set()):
                self.maps.mkdir(parents=True, exist_ok=True)
                name = f"{r.session}-{time.time_ns()}"
                m.save(self.maps / (name + ".npz"))
                (self.maps / (name + ".json")).write_text(
                    json.dumps(dict(options=r.model_dump(), status=self.status, track=self.track))
                )
            self.status = dict(self.status, state="stopped" if self.stop.is_set() else "complete", saved=name)
        except Exception as e:
            self.status = dict(self.status, state="error", error=str(e))


def create_app(root=Path(".client"), proxy="http://127.0.0.1:8189"):
    node = Runner(root, proxy)

    @asynccontextmanager
    async def lifespan(app):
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
        return dict(node.status, revision=node.revision)

    @app.get("/points")
    def points():
        """Display sample of XYZ float32 triples, little endian, metres."""
        return Response(node.points, media_type="application/octet-stream")

    @app.get("/trajectory")
    def trajectory():
        """Online estimates during mapping, keyframe-corrected after completion. Robot monotonic seconds, xyz metres and yaw radians."""
        return node.track.copy()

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
