"""Read-only local elevation service."""

import json
import struct
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response

from ..common.server import add_base_routes, add_page_routes, node_meta, setup_app
from ..lidar_slam.inputs import live
from ..lidar_slam.motion import Motion
from .grid import CEILING, CELL, DTYPE, HISTORY, RADIUS, Grid


class Runner:
    def __init__(self, proxy):
        self.proxy = proxy.rstrip("/") + "/nodes"
        self.stop = threading.Event()
        self.frame = None
        self.message = "Waiting for lidar, head IMU and estimator"
        self.stats = Counter()

    def run(self):
        while not self.stop.is_set():
            try:
                clock = Motion()
                grid = Grid()
                for sweep in live(
                    self.proxy, self.stop, self.stats, motion=clock, require_tilt=True, near=0.1, far=4.6
                ):
                    begin = time.monotonic()
                    try:
                        meta, points = grid.update(sweep)
                    except ValueError as e:
                        self.message = str(e)
                        self.frame = None
                        continue
                    meta.update(sync_ms=sweep.sync_ms, compute_ms=round((time.monotonic() - begin) * 1000, 2))
                    self.frame = (meta, points, sweep.t - clock.offset)
            except Exception as e:
                self.message = str(e)
                self.frame = None
                self.stats["reconnects"] += 1
            self.stop.wait(1)

    def snapshot(self):
        frame = self.frame
        if frame is None:
            return dict(state="waiting", reason=self.message, stats=self.stats.copy()), None
        m, p, stamp = frame
        age = (time.monotonic() - stamp) * 1000
        ok = -20 <= age <= 300
        return dict(
            m,
            state=("degraded" if m["slip_risk"] else "live") if ok else "stale",
            age_ms=round(age, 1),
            stats=self.stats.copy(),
        ), p if ok else None


def create_app(proxy, runner=None):
    node = runner or Runner(proxy)

    @asynccontextmanager
    async def lifespan(app):
        if runner is None:
            thread = threading.Thread(target=node.run, daemon=True)
            thread.start()
        yield
        node.stop.set()
        if runner is None:
            thread.join(2)

    app = FastAPI(title="Local obstacles", version="0.1.0", lifespan=lifespan)
    setup_app(app)
    add_base_routes(app, lambda: dict(node="lidar_obstacles", state=node.snapshot()[0]["state"]))
    add_page_routes(app, node_meta("lidar_obstacles", "Local obstacles", "0.1.0", "lidar_obstacles", actuated=False))

    @app.get("/", response_class=HTMLResponse)
    def page():
        return Path(__file__).with_name("page.html").read_text()

    @app.get("/state")
    def state():
        return node.snapshot()[0]

    @app.get("/config")
    def config():
        return dict(
            radius_m=RADIUS, cell_m=CELL, ceiling_m=CEILING, history_s=HISTORY, frame="base", record=DTYPE.descr
        )

    def fresh():
        m, p = node.snapshot()
        if p is None:
            raise HTTPException(503, m)
        return m, p

    @app.get("/grid", response_class=Response)
    def grid():
        """Uint32 LE header length, JSON state, then packed /config records. Missing cells unknown."""
        m, p = fresh()
        b = json.dumps(m).encode()
        return Response(
            struct.pack("<I", len(b)) + b + p.tobytes(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/cell")
    def cell(x: float, y: float):
        """Nearest centimetre at base x forward, y left, in metres."""
        if not x * x + y * y <= RADIUS**2:
            raise HTTPException(422, "Outside local grid")
        m, p = fresh()
        found = p[(p["x_cm"] == round(x * 100)) & (p["y_cm"] == round(y * 100))]
        return dict(
            seq=m["seq"],
            t=m["t"],
            age_ms=m["age_ms"],
            cell=dict(zip(DTYPE.names, found[0].tolist())) if len(found) else None,
        )

    return app
