"""HTTP facade. The owner thread alone talks to the ME450."""

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..common.protocol import pack_record
from ..common.server import Event, add_base_routes, add_page_routes, node_meta, setup_app, sse
from . import __version__, codec
from .imu_server import add_imu_routes
from .me450_udp import DeviceRejected
from .node import Lidar
from .properties import InvalidSetting, ReadbackMismatch

BINARY = "application/octet-stream"
CACHE = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}


class Filters(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    min_range_m: float = Field(0, ge=0, le=131.07)
    max_range_m: float | None = Field(None, gt=0, le=131.07)
    min_strength: int = Field(0, ge=0, le=255)


class PropertySet(BaseModel, extra="forbid", strict=True):
    id: str
    value: int


class State(BaseModel):
    imu: dict
    timing: dict
    settings: Filters
    device_settings: dict
    clients: int
    state: str
    mode: str
    address: str | None
    t: float
    sweeps: int
    partial: int
    packets: int
    discontinuities: int
    invalid: int
    retries: int
    hz: float
    age_s: float | None
    error: str | None
    events: list[Event]


def record(frame, mode, dropped):
    if frame is None:
        return pack_record({"type": "ping", "t_send": time.monotonic()})
    h = dict(
        frame.header(),
        mode=mode,
        encoding="raw",
        compression="none",
        dropped=dropped,
        t_encoded=frame.t_publish,
        t_send=time.monotonic(),
    )
    if frame.stream == "packets":
        h.update(packet_t=frame.packet_t, packet_size=codec.SIZE, dtype="|u1")
    else:
        h.update(n=frame.h, dtype="<f4", frame="base", fields=["x", "y", "z", "strength"])
    return pack_record(h, frame.data)


def create_app(node: Lidar):
    @asynccontextmanager
    async def lifespan(app):
        node.hub.attach(asyncio.get_running_loop())
        node.thread.start()
        try:
            yield
        finally:
            node.stop.set()
            await asyncio.to_thread(node.thread.join, 8)

    app = FastAPI(title="Pulsar ME450", version=__version__, lifespan=lifespan)
    setup_app(app)
    add_base_routes(app, lambda: dict(node="lidar", state=node.state()["state"]))
    add_page_routes(app, node_meta("lidar", "LiDAR", __version__, "lidar", actuated=False))
    page = Path(__file__).with_name("page.html").read_text()

    @app.get("/", include_in_schema=False)
    async def home(request: Request):
        link = '<a href="../../tools/point_cloud.html">Point cloud ↗</a>' if request.scope.get("root_path") else ""
        return HTMLResponse(page.replace("<!-- tool -->", link), headers=CACHE)

    @app.get("/state", tags=["state"])
    async def state() -> State:
        return node.state()

    @app.get("/events", tags=["state"], response_class=StreamingResponse)
    async def events():
        """SSE status and recent events, at least once per second."""
        return StreamingResponse(sse(node.hub, node.state), media_type="text/event-stream", headers=CACHE)

    @app.get("/catalog", tags=["state"])
    async def catalog():
        return dict(
            model="ME450",
            scan_hz=20,
            blocks=codec.BLOCKS,
            streams=["packets", "cloud"],
            imu=node.imu_state(),
            filters=Filters.model_json_schema(),
            hardware=node.mode == "hardware",
        )

    @app.get("/settings", tags=["control"])
    async def settings() -> Filters:
        return node.settings

    @app.post("/settings", tags=["control"])
    async def configure(patch: Filters) -> Filters:
        """Partial update for derived clouds. Set max_range_m to null for no upper cutoff."""
        try:
            return node.configure(patch.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    async def command(change=None):
        try:
            return await node.control(change)
        except InvalidSetting as exc:
            raise HTTPException(400, str(exc)) from exc
        except (DeviceRejected, ReadbackMismatch) as exc:
            raise HTTPException(409, str(exc)) from exc
        except (RuntimeError, OSError, ValueError, EOFError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/properties", tags=["control"])
    async def properties():
        """Read the device on demand, including per-property write capability."""
        return await command()

    @app.post("/properties", tags=["control"])
    async def write(body: PropertySet):
        """Change one property and return its confirmed readback."""
        return await command((body.id, body.value))

    add_imu_routes(app, node)

    @app.get("/description", tags=["state"])
    async def description():
        """Sensor frame tree and nominal mount. IMU pose requires verified factory data."""
        return node.description()

    @app.get("/extrinsics", tags=["state"])
    async def extrinsics():
        """Nominal base_from_sensor. Apply R @ p + translation_m to column vectors."""
        return codec.POSE

    @app.get("/frame/{name}", tags=["stream"], response_class=Response)
    async def frame(name: Literal["cloud", "packets"], max_age: float = Query(0.25, gt=0, le=5)):
        """One latest raw frame in common record framing. Returns 503 if stale."""
        latest = node.hub.latest([name]).get(name)
        if node.error or latest is None or time.monotonic() - latest.t_capture > max_age:
            raise HTTPException(503, "No fresh frame")
        return Response(record(latest, node.mode, 0), media_type=BINARY, headers=CACHE)

    @app.get("/stream", tags=["stream"], response_class=StreamingResponse)
    async def stream(
        streams: str = "cloud",
        every: bool = False,
        max_backlog: int = Query(60, ge=1, le=1000),
        duration_s: float | None = Query(None, gt=0, le=3600),
    ):
        """Comma-separated cloud,packets. Latest by default, every=true for ordered recording."""
        names = tuple(dict.fromkeys(streams.split(",")))
        if not set(names) <= {"cloud", "packets"}:
            raise HTTPException(400, "Expected cloud or packets")

        async def generate():
            from contextlib import aclosing

            async with aclosing(node.subscribe(names, every, max_backlog, duration_s)) as it:
                async for f, dropped in it:
                    yield record(f, node.mode, dropped)

        headers = dict(CACHE)
        if duration_s and names == ("packets",):
            headers["Content-Disposition"] = f'attachment; filename="lidar-{int(time.time())}.ru"'
        return StreamingResponse(generate(), media_type=BINARY, headers=headers)

    return app
