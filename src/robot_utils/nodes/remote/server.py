"""HTTP API of the remote node (docs/remote_node.md): state, events, the LED grid."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..common.lease import RequestError
from ..common.server import add_base_routes, add_page_routes, node_meta, setup_app, sse
from .node import PIXELS, RemoteNode

__version__ = "0.1.0"


class DriveIn(BaseModel):
    auto_drive: Optional[bool] = Field(None, description="the clutch leases and enables the controller (base only)")
    controller: Optional[str] = Field(None, description="the controller node: an instance name or URL")
    max_speed: Optional[float] = Field(None, description="m/s at full tilt (body frame)")
    max_omega: Optional[float] = Field(None, description="rad/s: a full turn (rate mode); the heading's top rate (angle)")
    yaw_mode: Optional[str] = Field(None, description="angle (default: the remote's turn 1:1 onto the robot's) or rate")


class GridIn(BaseModel):
    mask: Optional[int] = Field(None, description=f"the whole grid: a {PIXELS}-bit mask (bit i = pixel i, row-major "
                                                  "from the top-left)")
    toggle: Optional[int] = Field(None, description=f"toggle one pixel, 0..{PIXELS - 1}")
    clear: bool = Field(False, description="all pixels off (before mask / toggle)")
    echo: Optional[bool] = Field(None, description="every press moves a single dot one pixel on (row-major)")
    display: Optional[str] = Field(None, description="status (the remote's UI, default) or pixels (debug); "
                                                     "mask / toggle / clear / echo switch to pixels")


def create_app(node: RemoteNode, start: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        node.hub.attach(asyncio.get_running_loop())
        if start:
            node.start()
        yield
        node.close()

    app = FastAPI(title="Remote", version=__version__, lifespan=lifespan,
                  description="A BLE HID remote (prototype: the AtomRemote, an M5Stack Atom Matrix): the node holds "
                              "its input device exclusively, shows the link and the key events, and lights its 5x5 "
                              "grid (docs/remote_node.md).")
    setup_app(app)
    add_base_routes(app, lambda: {"node": "remote", "state": node.state()["state"]})
    add_page_routes(app, node_meta("remote", "Remote", __version__, "remote", actuated=False))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        from .page import PAGE
        return PAGE

    @app.get("/state", tags=["state"], summary="Link, device, button, grid, recent key events, events")
    async def get_state():
        return node.state()

    @app.get("/events", tags=["state"], summary="Server-Sent Events: /state on every change and every 1 s",
             response_class=StreamingResponse)
    async def events():
        return StreamingResponse(sse(node.hub, node.state), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.post("/grid", tags=["control"], summary="Set, toggle or clear pixels; switch the press echo")
    async def post_grid(body: GridIn):
        try:
            return node.set_grid(mask=body.mask, toggle=body.toggle, clear=body.clear, echo=body.echo,
                                 display=body.display)
        except ValueError as e:
            raise RequestError(422, str(e)) from None

    @app.get("/drive", tags=["drive"], summary="Auto-drive: the config (durable), status, the controller's state")
    async def get_drive():
        if node.drive is None:
            raise RequestError(404, "this node runs without auto-drive")
        return node.drive.doc()

    @app.post("/drive", tags=["drive"], summary="Change the auto-drive config (written to its file)")
    async def post_drive(body: DriveIn):
        if node.drive is None:
            raise RequestError(404, "this node runs without auto-drive")
        try:
            return node.drive.set_config(body.model_dump(exclude_none=True))
        except ValueError as e:
            raise RequestError(422, str(e)) from None

    return app
