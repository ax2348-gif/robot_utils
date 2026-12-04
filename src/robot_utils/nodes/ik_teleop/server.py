"""HTTP API of the ik_teleop node: the WBC's (``wbc.server.create_app``: the same routes, the client contract) with
its own page, ``/meta`` and ``/health``, and ``GET`` / ``POST /ik/settings``. Guide: docs/ik_teleop.md."""
from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from ..wbc.server import create_app as wbc_app

TITLE = "IK teleop"
REPLACED = {"/", "/health"}            # the WBC's GET routes this node serves its own way


def create_app(node, start: bool = True) -> FastAPI:
    app = wbc_app(node, start)
    app.router.routes = [r for r in app.router.routes
                         if not (getattr(r, "path", None) in REPLACED and "GET" in (getattr(r, "methods", None) or ()))]
    app.title = TITLE
    app.description = ("The split IK teleop (docs/ik_teleop.md): the base follows the client's base reference alone; "
                       "each arm tracks its world target by IK on top of the base. The WBC's client contract "
                       "(docs/wbc.md \"Using it\"): lease, enable, session, datagrams, the armed latch, the stream; "
                       "plus `GET` / `POST /ik/settings` (only while disabled).\n\n" + app.description)
    app.openapi_schema = None
    app.state.node_meta.update(title=TITLE, kind="ik_teleop")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        from .page import PAGE
        return PAGE

    @app.get("/health", tags=["state"], summary="Liveness")
    async def health():
        return {"ok": True, "node": "ik_teleop", "state": node.state}

    @app.get("/ik/settings", tags=["control"], summary="The IK settings in force, their defaults, the notes where "
             "Anvil's reference is silent (our reading), whether they can change now")
    async def get_ik_settings():
        return node.ik_settings_doc()

    @app.post("/ik/settings", tags=["control"], summary="Change IK settings (any subset; no lease): only while "
              "disabled (409), 422 with the reason when invalid; persisted")
    async def set_ik_settings(body: dict):
        return await asyncio.to_thread(node.set_ik_settings, body)

    return app
