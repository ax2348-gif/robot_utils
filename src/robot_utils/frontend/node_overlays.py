"""Proxy-only additions to the Agent MoMa and 3D perception APIs."""
from __future__ import annotations

import asyncio

import httpx
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.routing import APIRoute

# Only selected recorder and observation handlers. Never mount the whole child at the agent root.
TOOLS = {
    "recording": {
        "/state": "Local recorder status, active streams, space and counters",
        "/start": "Start local recording. Set color=true explicitly to save head camera images.",
        "/stop": "Finish and flush the local recording with this ID",
        "/connection": "Check the robot registry and report the connected peer",
    },
    "observations": {
        "/frame.jpg": "Latest JPEG from the active full-rate color feed",
        "/window/{name}": "Recent binary records from an active raw stream",
        "/fiducials": "Local marker detection and calibrated gripper comparison",
        "/frame": "Fused binary snapshot, optionally with local marker observations",
        "/stream": "Shared observation stream. Use observe=true for local detection.",
        "/shared": "Active shared overlay feeds and viewer counts",
    },
}

GUIDE = """
## Workstation tools

These calls run on the local proxy and share state with [Recorder & playback](/nodes/recorder/).
They do not take a control lease, write to the robot transcript or change the robot's task.
Use the same node base URL as the other calls.

- `GET /recording/connection` checks the upstream HTTP peer. `GET /recording/state` lists feeds and counters.
- `POST /recording/start` with `{"task":"Reach check","duration_s":60,"color":false}` returns 202 and an
  `id`. Check for `state=recording` and advancing counters. Only enable color when it is appropriate to
  save images in the shared space. One recording per proxy. Closing a page or ending a MoMa session
  leaves it running. Use a duration or `POST /recording/stop` with `{"id":"<returned id>"}`.
- `GET /observations/frame.jpg` and `GET /observations/window/arm_left?seconds=1` read existing inputs.
  A missing or stale input returns 404. Use stream names from `recording/state`, including `camera.color`.
  Windows contain whole robot binary records with schema, up to five seconds or 16 MiB per live input.
  Bounds use proxy receipt time. Check sensor timestamps and gaps before using results.
- `GET /observations/fiducials` returns visual and FK gripper estimates. `GET /observations/frame?observe=true`
  and `GET /observations/stream?observe=true` include matched observations in the binary frame headers.
  These calls can start the perception feed. `GET /observations/shared` lists its readers.
  These frames do not create a MoMa snapshot ID. Use the standard look and query calls for those.
"""
CACHE = {"Cache-Control": "no-store"}


def create_agent_tools(recorder, perception):
    """Reuse the handlers and their validators, status codes and local closures."""
    app = FastAPI(title="Workstation tools")
    for group, paths in TOOLS.items():
        for path, summary in paths.items():
            child = recorder if group == "recording" or path in ("/window/{name}", "/frame.jpg") else perception
            route = next(r for r in child.routes if isinstance(r, APIRoute) and r.path == path)
            operation = path.split("/")[1].replace(".", "_")
            app.add_api_route("/" + group + path, route.endpoint, methods=sorted(route.methods),
                              status_code=route.status_code, response_class=route.response_class,
                              tags=["Workstation · " + group], summary=summary,
                              operation_id="workstation_" + group + "_" + operation)
    return app


def marker_schema(child, prefix):
    """Expose only the marker observations under the source's API."""
    # Avoid priming the mounted app's own server URL before its first request.
    schema = get_openapi(title=child.title, version=child.version, routes=child.routes)
    paths = {}
    for path in ("/shared", "/fiducials", "/frame", "/stream"):
        op = schema["paths"][path]["get"]
        paths[prefix + path] = {"get": dict(op, tags=["Local markers"], summary=TOOLS["observations"][path],
                                            operationId=prefix.strip("/").replace("/", "_") + "_" + op["operationId"])}
    return {"paths": paths, "components": schema.get("components", {})}


def _overlap(a, b):
    """Reserve the whole path, including parameters with different names."""
    left, right = a.rstrip("/").split("/"), b.rstrip("/").split("/")
    return len(left) == len(right) and all(
        x == y or "{" in x or "{" in y for x, y in zip(left, right))


async def check_api(client, url, headers, schema):
    """Fail closed for an extension when its upstream API cannot be verified."""
    try:
        async with asyncio.timeout(1.5):
            req = httpx.Request("GET", url, headers=headers)
            response = await client.send(req)
            response.raise_for_status()
            paths = response.json()["paths"]
            if not isinstance(paths, dict):
                raise ValueError("invalid OpenAPI paths")
            for path in schema["paths"]:
                for existing in paths:
                    if _overlap(path, existing):
                        return f"upstream owns {existing}"
    except (TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError):
        return "upstream API unavailable"
    return None


def extend_document(path, response, schema, *, agent):
    """Keep the upstream help and API authoritative for all robot operations."""
    if path == "guide.md":
        text = response.text
        if GUIDE not in text:
            text = text.rstrip() + "\n" + GUIDE
        return Response(text, media_type="text/markdown", headers=CACHE)
    if not path:
        text = response.text
        if 'href="/nodes/recorder/"' not in text:
            text = text.replace('<a class="ru-muted" href="guide.md">',
                                '<a href="/nodes/recorder/">Recorder &amp; playback</a>'
                                '<a class="ru-muted" href="guide.md">', 1)
        return HTMLResponse(text, headers=CACHE)
    data = response.json()
    if path == "meta":
        workstation = data.setdefault("workstation", {})
        if agent:
            workstation["recorder"] = "/nodes/recorder/"
        workstation["paths"] = sorted(set(workstation.get("paths", [])) | schema["paths"].keys())
    else:
        for key, operations in schema["paths"].items():
            data.setdefault("paths", {}).setdefault(key, operations)
        components = data.setdefault("components", {}).setdefault("schemas", {})
        for name, model in schema.get("components", {}).get("schemas", {}).items():
            components.setdefault(name, model)
    return JSONResponse(data, headers=CACHE)
