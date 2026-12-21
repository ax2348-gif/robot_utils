"""Loopback client frontend. The upstream owns the robot registry and service lifecycle."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from socket import gethostname
from typing import Annotated, Literal
from uuid import uuid4

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..nodes.description.frames import FrameTree, describe_T
from .app import list_tools, load_page
from .config import ConfigError, NodeEntry, load_config, validate_topology
from .feeds import Streams
from .lidar_description import with_lidar
from .node_overlays import check_api, create_agent_tools, extend_document, marker_schema
from .recording import Recorder, Settings, create_recorder

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$")]
METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
HOP = {b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization", b"te",
       b"trailer", b"transfer-encoding", b"upgrade", b"proxy-connection"}
FORWARDING = {b"host", b"forwarded", b"x-real-ip", b"x-robot-user", b"x-robot-name", b"x-robot-device"}


class Overlay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    kind: Literal["marker_overlay"]
    source: Name = "3d_perception"
    max_fps: float = Field(6, gt=0, le=120)
    color_only: bool = True
    tag_axes: bool = True
    fits: list[Path] = Field(default_factory=list)

    @property
    def needs(self):
        return (self.source,)


class Slam(BaseModel):
    """One workstation planner with optional local LiDAR services."""
    model_config = ConfigDict(extra="forbid")
    name: Literal["slam"] = "slam"
    kind: Literal["slam"]
    atlas: Path | None = None
    lidar: bool = False

    @property
    def needs(self):
        if self.lidar:
            return ("pose_servo", "estimator", "lidar_slam", "lidar_obstacles")
        return ("3d_perception", "estimator", "agent_interface")


class Service(BaseModel):
    """Local service with optional proxy ownership for the built-in LiDAR nodes."""
    model_config = ConfigDict(extra="forbid")
    name: Name
    kind: Literal["loopback"]
    port: int = Field(strict=True, ge=1, le=65535)
    managed: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def managed_name(self):
        if self.managed and self.name not in ("lidar", "lidar_slam", "lidar_obstacles"):
            raise ValueError("Only lidar, lidar_slam and lidar_obstacles have workstation launchers")
        return self
    needs: tuple[Name, ...] = ()


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording: Settings | None = None
    agent_overlay: Name | None = None
    label: Name | None = None
    host_id: Name = Field(default_factory=gethostname)
    client_nodes: list[Annotated[Overlay | Service | Slam, Field(discriminator="kind")]] = Field(default_factory=list)
    pages: dict[Name, Name] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_names(self):
        packaged = load_config()
        reserved = {n.name for n in packaged} | {n.node_kind for n in packaged} | {"arm_left", "arm_right", "sim", "remote"}
        if self.recording:
            reserved.add("recorder")
        names = set()
        for node in self.client_nodes:
            if node.name in reserved or node.name in names:
                raise ValueError(f"reserved or duplicate client node {node.name!r}")
            names.add(node.name)
        if self.agent_overlay and (not self.recording or not any(
                isinstance(n, Overlay) and n.name == self.agent_overlay for n in self.client_nodes)):
            raise ValueError("agent_overlay needs recording and a configured marker overlay")
        if self.host_id == "robot":
            raise ValueError("host_id 'robot' is reserved for the upstream robot")
        for node in self.client_nodes:
            if isinstance(node,Slam) and node.lidar and not {"lidar_slam","lidar_obstacles"} <= {n.name for n in self.client_nodes if isinstance(n,Service)}:
                raise ValueError("LiDAR navigation requires local SLAM and obstacles")
            if isinstance(node, Slam) and (set(node.needs) - {"lidar_slam", "lidar_obstacles"}) & names:
                raise ValueError("SLAM needs upstream inputs")
            if isinstance(node, Overlay) and node.source in names:
                raise ValueError("marker_overlay needs a source on the upstream frontend")
        validate_topology({n.name: set(n.needs) & names for n in self.client_nodes},
                          dict.fromkeys(names, self.host_id))
        for source, target in self.pages.items():
            if any(isinstance(n, Slam) and target == n.name for n in self.client_nodes):
                raise ValueError("SLAM is a separate node, not a page replacement")
            if source in names or target not in names:
                raise ValueError("page replacements must map a robot instance to a client instance")
        return self


def load_registry(path: str | None) -> Registry:
    if path is None:
        return Registry()
    file = Path(path).resolve()
    config = Registry.model_validate(yaml.safe_load(file.read_text()))
    if config.recording:
        config.recording.directory = (file.parent / config.recording.directory.expanduser()).resolve()
    for node in config.client_nodes:
        if isinstance(node, Overlay):
            node.fits = [file.parent / p for p in node.fits]
        if isinstance(node, Slam) and node.atlas:
            node.atlas = (file.parent / node.atlas.expanduser()).resolve()
    return config


def _overlay(node: Overlay, robot: httpx.URL, transport):
    from ..nodes.perception3d.fusion import Fit
    from ..nodes.perception3d.proxy import create_app, tag_axes

    fits = {}
    for path in node.fits:
        fit = Fit.model_validate_json(path.read_text())
        if fit.marker in fits:
            raise ValueError(f"duplicate fit for {fit.marker}")
        fits[fit.marker] = fit
    layers = {"Tag axes": tag_axes} if node.tag_axes else {}
    child = create_app(str(robot.copy_with(path=f"/nodes/{node.source}")), fits=fits, overlays=layers,
                       color_only=node.color_only, max_fps=node.max_fps, transport=transport)
    child.state.node_meta.update(name=node.name, kind=node.kind, title=f"Local overlays · {node.source}")
    return child


def _headers(headers, *, request=False):
    """Keep repeated end-to-end headers, including leases, range requests and Last-Event-ID."""
    drop = HOP | {v.strip().lower().encode() for v in headers.get("connection", "").split(",")}
    if request:
        drop |= FORWARDING
    return [(k, v) for k, v in headers.raw if k.lower() not in drop
            and not (request and k.lower().startswith(b"x-forwarded-"))]


def _forward_headers(req, origin):
    headers = _headers(req.headers, request=True)
    # LocalBoundary has already checked the browser origin. The next client may
    # be listening on a different loopback port, e.g. at the far end of a tunnel.
    if req.headers.get("origin") == f"{req.url.scheme}://{req.headers['host']}":
        headers = [(k, v) for k, v in headers if k.lower() != b"origin"]
        headers.append((b"origin", f"{origin.scheme}://".encode() + origin.netloc))
    return headers + [(b"via", req.app.state.via.encode())]


def _url(origin, raw_path, query):
    # Never resolve a client-supplied absolute or scheme-relative URL.
    return origin.copy_with(raw_path=raw_path + (b"?" + query if query else b""))


async def _send(client, req, url, *, prefix=None):
    headers = _forward_headers(req, url)
    if prefix:
        # Loopback services have their own trust boundary. Never leak robot credentials to them.
        headers = [(k, v) for k, v in headers if k.lower() not in
                   {b"cookie", b"authorization", b"x-lease-token", b"x-operator"}]
        headers.append((b"x-forwarded-prefix", prefix.encode()))
    content = req.stream() if req.headers.get("content-length") or "transfer-encoding" in req.headers else None
    # An explicit Request avoids injecting a different browser's cookies from the pool.
    upstream = httpx.Request(req.method, url, content=content, headers=headers)
    return await client.send(upstream, stream=True, follow_redirects=False)


def _response(r, prefix=None):
    async def body():
        try:
            if r.is_stream_consumed:  # an in-memory test transport
                yield r.content
            else:
                async for data in r.aiter_raw():
                    yield data
        finally:
            await r.aclose()

    response = StreamingResponse(body(), status_code=r.status_code)
    headers = []
    for key, value in _headers(r.headers):
        key = key.lower()
        if prefix and key == b"set-cookie":
            continue
        if key == b"location":
            location = httpx.URL(value.decode("latin-1"))
            if location.is_absolute_url and (location.scheme, location.netloc) == (r.url.scheme, r.url.netloc):
                value = location.raw_path
            if prefix and value.startswith(b"/") and not value.startswith((prefix.encode()+b"/", b"//")):
                value = prefix.encode() + value
        headers.append((key, value))
    response.raw_headers = headers
    return response


class LocalBoundary:
    """Browser requests must originate here. A script may call the loopback API without Origin."""
    def __init__(self, app, via):
        self.app, self.via = app, via

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            request = Request(scope)
            hops = [h.strip() for line in request.headers.getlist("via") for h in line.split(",")]
            if self.via in hops or len(hops) >= 16:
                return await JSONResponse({"detail": "frontend routing loop or hop limit"}, 508)(scope, receive, send)
            origin = request.headers.get("origin")
            navigation = request.method == "GET" and request.headers.get("sec-fetch-mode") == "navigate"
            if not navigation and ((origin and origin != f"{request.url.scheme}://{request.headers['host']}")
                                   or request.headers.get("sec-fetch-site") in ("cross-site", "same-site")):
                return await JSONResponse({"detail": "cross-origin client request"}, 403)(scope, receive, send)
        await self.app(scope, receive, send)


def _validate_registry(entries, lineage):
    owners = {hop["id"]: hop["host_id"] for hop in lineage}
    if len(owners) != len(lineage):
        raise ConfigError("duplicate frontend in lineage")
    chain = [*owners.values(), "robot"]
    links = list(zip(chain, chain[1:]))
    needs, hosts = {}, {}
    for entry in entries:
        name = entry["name"]
        deps = entry.get("needs", [])
        if name in needs or not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            raise ValueError("invalid registry entry")
        needs[name] = deps
        if entry["placement"] == "client":
            hosts[name] = owners[entry["owner"]]
        else:
            hosts[name] = entry.get("host") or "robot"
            links.append(("robot", hosts[name]))
    # A composed view consumes the original and its local providers. The original
    # never depends on the view. Views are sinks of data, never node providers.
    for hop in lineage:
        for index, view in enumerate(hop.get("overlays", [])):
            key = (hop["id"], index)
            hosts[key] = hop["host_id"]
            needs[key] = [view["target"], *view["needs"]]
    validate_topology(needs, hosts, links)


def create_client(upstream: str, config: Registry, *, transport=None, port=None) -> FastAPI:
    robot = httpx.URL(upstream)
    if (robot.scheme not in ("http", "https") or not robot.host or robot.userinfo or robot.query
            or robot.fragment or robot.path != "/"):
        raise ValueError("--upstream must be an HTTP(S) robot origin without credentials or path")
    local_port = None
    if robot.host in ("localhost", "127.0.0.1"):
        local_port = robot.port or (443 if robot.scheme == "https" else 80)
    if port and port == local_port:
        raise ValueError("client cannot be its own upstream")
    nodes = {n.name: n for n in config.client_nodes}
    children = {n.name: _overlay(n, robot, transport) for n in nodes.values() if isinstance(n, Overlay)}
    for n in nodes.values():
        if isinstance(n, Slam):
            from .slam.server import create_app as create_slam
            ports = (nodes["lidar_slam"].port, nodes["lidar_obstacles"].port) if n.lidar else None
            children[n.name] = create_slam(robot.copy_with(path="/nodes/"), n.atlas, transport, ports)
        if isinstance(n, Service) and n.port in (port, local_port):
            raise ValueError("a loopback service cannot point to the client or upstream")
    page = load_page()
    lidar_port = nodes["lidar"].port if isinstance(nodes.get("lidar"), Service) else None
    recorder = Recorder(config.recording, str(robot).rstrip("/"), lidar_port=lidar_port) if config.recording else None
    recorder_app = create_recorder(recorder) if recorder else None
    agent = create_agent_tools(recorder_app, children[config.agent_overlay]) if config.agent_overlay else None
    agent_schema = agent.openapi() if agent else None
    markers = {source: target for source, target in config.pages.items()
               if target in children and nodes[target].source == source}
    marker_docs = {source: marker_schema(children[target], f"/overlays/{target}")
                   for source, target in markers.items()}
    schemas = dict(marker_docs)
    if agent:
        schemas["agent_interface"] = agent_schema
    agent_routes = [r for r in agent.routes if r.path in agent_schema["paths"]] if agent else []
    local_names = set(nodes)
    if recorder:
        local_names.add("recorder")
        page = page.replace('<!-- workstation recorder -->',
                            '<a id="capture" href="/nodes/recorder/">Recorder &amp; playback</a> · ')

    instance = uuid4().hex
    label = config.label or f"client-{port or instance[:6]}"

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            from .workstation import managed_service
            for name in ("lidar", "lidar_slam", "lidar_obstacles"):
                service = nodes.get(name)
                if isinstance(service, Service) and service.managed:
                    root = config.recording.directory if config.recording else Path(".client").resolve()
                    await stack.enter_async_context(managed_service(name, service.port, port or 8188, root))
            app.state.http = await stack.enter_async_context(httpx.AsyncClient(
                timeout=httpx.Timeout(5., read=None), trust_env=False, transport=transport))
            if recorder:
                source = await stack.enter_async_context(httpx.AsyncClient(
                    base_url=robot, transport=transport, trust_env=False, timeout=10.))
                recorder.streams = Streams(source, recorder.specs(), app.state.via)
                stack.push_async_callback(recorder.streams.close)
                stack.push_async_callback(recorder.stop, "proxy shutdown")
            for child in children.values():
                await stack.enter_async_context(child.router.lifespan_context(child))
                child.state.client.headers["Via"] = app.state.via
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.router.redirect_slashes = False
    app.state.via = f"1.1 ru-{instance}"
    app.add_middleware(LocalBoundary, via=app.state.via)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    remote_names = None
    active_views = set()
    if recorder:
        # Old links and scripts remain usable, including offline playback.
        app.mount("/local", recorder_app)

        @app.get("/local")
        async def local_redirect():
            return RedirectResponse("/local/")

    @app.exception_handler(httpx.HTTPError)
    async def unavailable(req, exc):
        return JSONResponse({"detail": f"upstream unavailable ({type(exc).__name__})"}, 502)

    @app.get("/", response_class=HTMLResponse)
    async def home():
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    async def discover(req):
        nonlocal remote_names, active_views
        url = _url(robot, b"/api/nodes", req.scope["query_string"] if req.url.path == "/api/nodes" else b"")
        # Fetch an unconditional JSON snapshot, never a partial or compressed cached variant.
        headers = [(k, v) for k, v in _forward_headers(req, robot)
                   if k.lower() in {b"cookie", b"authorization", b"x-operator", b"user-agent", b"via"}]
        query = httpx.Request("GET", url, headers=headers, extensions={"timeout": httpx.Timeout(4).as_dict()})
        r = await app.state.http.send(query, stream=True)
        if r.status_code != 200:
            return _response(r)
        try:
            await r.aread()
            registry = r.json()
            entries = registry["nodes"]
            lineage = registry.get("client", {}).get("lineage", [])
            if not isinstance(entries, list) or not isinstance(lineage, list):
                raise ValueError("invalid registry")
            if len(lineage) >= 16 or any(hop["id"] == instance for hop in lineage):
                remote_names = None
                return JSONResponse({"detail": "cyclic frontend lineage"}, 508)
            upstream_names = {item["name"] for item in entries}
            for item in entries:
                item.setdefault("placement", "robot")
            # An upstream dependency must never be satisfied by a downstream addition.
            _validate_registry(entries, lineage)
            enabled = {e["name"] for e in entries if e.get("enabled", True)}
            conflicts = upstream_names & local_names
            views = []
            if recorder and "recorder" not in conflicts:
                # Playback works even if some or all live inputs are absent.
                inputs = {"description", "camera", *(s.split("/")[0] for s in config.recording.telemetry)}
                entry = NodeEntry(name="recorder", kind="recorder", needs=tuple(sorted(inputs & upstream_names)))
                entries.append(dict(entry.as_dict(), placement="client", owner=instance, owner_label=label))
            for name, n in nodes.items():
                if name not in conflicts:
                    entries.append(dict(NodeEntry(name=name, kind=n.kind, needs=n.needs).as_dict(),
                                        placement="client", owner=instance, owner_label=label))
            for source, target in config.pages.items():
                if source in enabled and target not in conflicts:
                    views.append(dict(target=source, provider=target, needs=[target],
                                      label="Local markers" if source in markers else target))
            if lidar_port and "description" in enabled and "lidar" not in conflicts:
                views.append(dict(target="description", needs=["lidar"], label="LiDAR geometry"))
            if agent and "agent_interface" in enabled and not conflicts.intersection({"recorder", config.agent_overlay}):
                views.append(dict(target="agent_interface", needs=["recorder", config.agent_overlay],
                                  label="Recording & observations"))
            here = {"id": instance, "label": label, "host_id": config.host_id, "overlays": views,
                    "upstream": str(robot).rstrip("/"), "conflicts": sorted(conflicts)}
            lineage = [here, *lineage]
            _validate_registry(entries, lineage)
            # Verify additions only after both dependency graphs pass. Never make
            # controls wait for this check. A failed check disables just that layer.
            checks = {v["target"]: check_api(app.state.http,
                      robot.copy_with(path=f"/nodes/{v['target']}/openapi.json"), headers, schemas[v["target"]])
                      for v in views if v["target"] in schemas}
            results = await asyncio.gather(*checks.values())
            errors = {key: reason for key, reason in zip(checks, results) if reason}
            here["overlay_errors"] = errors
            views[:] = [v for v in views if v["target"] not in errors]
        except ConfigError as exc:
            remote_names = None
            return JSONResponse({"detail": str(exc)}, 409)
        except (ValueError, TypeError, KeyError, AttributeError):
            remote_names = None
            return JSONResponse({"detail": "invalid upstream node registry"}, 502)
        finally:
            await r.aclose()
        remote_names = upstream_names
        active_views = {v["target"] for v in views}
        registry["client"] = dict(here, lineage=lineage)
        if recorder:
            registry["client"]["recording"] = "/local/" if "recorder" in upstream_names else "/nodes/recorder/"
        return JSONResponse(registry, headers={"Cache-Control": "no-store"})

    @app.get("/api/nodes")
    async def registry(request: Request):
        return await discover(request)

    # The workstation ships the browser tool even when the robot runs older code.
    if isinstance(nodes.get("lidar"), Service):
        tool = next(t for t in list_tools() if t["name"] == "point_cloud")

        @app.get("/tools/point_cloud.html")
        async def point_cloud():
            return HTMLResponse(Path(__file__).with_name("tools").joinpath("point_cloud.html").read_text(),
                                headers={"Cache-Control": "no-store"})

        @app.get("/api/tools")
        async def tools(request: Request):
            url = _url(robot, b"/api/tools", request.scope["query_string"])
            result = await _send(app.state.http, request, url)
            if result.status_code != 200:
                return _response(result)
            try:
                await result.aread()
                data = result.json()
                data["tools"] = [t for t in data["tools"] if t["name"] != tool["name"]] + [tool]
                return JSONResponse(data, headers={"Cache-Control": "no-store"})
            finally:
                await result.aclose()

    # Only local names and overlay requests need an inventory. Remote control paths
    # never depend on discovery, a local service, a health probe or an overlay calculation.
    @app.api_route("/{path:path}", methods=METHODS)
    async def route(path: str, request: Request):
        parts = path.split("/", 2)
        name = parts[1] if len(parts) > 1 and parts[0] == "nodes" else None
        subpath = parts[2] if len(parts) == 3 else None
        html = request.method == "GET" and subpath == "" and "text/html" in request.headers.get("accept", "")
        target = config.pages.get(name) if html else None
        transform = subpath == "transform" and any(
            request.query_params.get(k, "").startswith("lidar/") for k in ("from", "to"))
        description_page = html and not target and request.query_params.get("view") != "robot"
        geometry = lidar_port and name == "description" and request.method == "GET" and (
            subpath == "description" or transform or description_page)
        is_agent = agent is not None and name == "agent_interface"
        marker = markers.get(name)
        document = request.method == "GET" and (
            ((marker or is_agent) and subpath in ("openapi.json", "meta"))
            or (is_agent and subpath in ("", "guide.md")))
        agent_tool = is_agent and subpath and any(
            request.method in r.methods and r.path_regex.fullmatch("/" + subpath) for r in agent_routes)
        marker_tool = (marker and request.method == "GET" and subpath
                       and "/" + subpath in marker_docs[name]["paths"])
        if geometry and remote_names is None:
            await discover(request)
        if (name in local_names or target or agent_tool or marker_tool or document) and remote_names is None:
            failed = await discover(request)
            if failed.status_code != 200:
                return failed
        raw = request.scope.get("raw_path", request.url.path.encode())
        query = request.scope["query_string"]
        suffix = "?" + query.decode("ascii") if query else ""
        if name in active_views and remote_names is not None:
            if geometry and "lidar" not in remote_names:
                if description_page:
                    from ..nodes.description.page import PAGE
                    return HTMLResponse(PAGE, headers={"Cache-Control": "no-store"})
                url = robot.copy_with(path="/nodes/description/description") if transform else _url(robot, raw, query)
                r = await _send(app.state.http, request, url)
                if r.status_code != 200:
                    return _response(r)
                try:
                    await r.aread()
                    doc = await with_lidar(app.state.http, lidar_port, r.json())
                    if transform:
                        frm = request.query_params.get("from", "base")
                        to = request.query_params.get("to", "camera/depth_optical")
                        doc = describe_T(FrameTree(doc["frames"]).T(frm, to))
                    return JSONResponse(doc, headers={"Cache-Control": "no-store"})
                except (KeyError, ValueError) as exc:
                    return JSONResponse({"detail": str(exc)}, 400 if transform else 502)
                finally:
                    await r.aclose()
            if agent_tool:
                return MountedResponse(agent, "/nodes/agent_interface")
            if marker_tool:
                return MountedResponse(children[marker], f"/nodes/{name}/overlays/{marker}")
            if document:
                # Never transform a controller reply or an upstream error.
                url = _url(robot, raw, query)
                headers = [(k, v) for k, v in _forward_headers(request, robot)
                           if k.lower() in {b"cookie", b"authorization", b"x-operator", b"user-agent", b"via", b"accept"}]
                req = httpx.Request("GET", url, headers=headers, extensions={"timeout": httpx.Timeout(8).as_dict()})
                r = await app.state.http.send(req, stream=True)
                if r.status_code != 200:
                    return _response(r)
                try:
                    await r.aread()
                    return extend_document(subpath, r, schemas[name], agent=is_agent)
                finally:
                    await r.aclose()
            if target and marker and request.query_params.get("view") != "robot":
                return HTMLResponse(children[target].state.page(marker, name),
                                    headers={"Cache-Control": "no-store"})
            if target and not marker:
                return RedirectResponse(f"/nodes/{target}/" + suffix, status_code=307)
        if name in local_names and name not in remote_names:
            prefix = f"/nodes/{name}"
            if len(parts) == 2:
                return RedirectResponse(prefix+"/" + suffix, status_code=307)
            if name == "recorder":
                return MountedResponse(recorder_app, prefix)
            if name in children:
                source = getattr(nodes[name], "source", None)
                if subpath == "" and request.method == "GET" and markers.get(source) == name and source in active_views:
                    return RedirectResponse(f"/nodes/{source}/" + suffix)
                return MountedResponse(children[name], prefix)
            local = httpx.URL(f"http://127.0.0.1:{nodes[name].port}")
            suffix = b"/" + raw.split(b"/", 3)[-1]
            url = _url(local, suffix, query)
            return _response(await _send(app.state.http, request, url, prefix=prefix), prefix)
        url = _url(robot, raw, query)
        if recorder and request.method == "GET" and request.url.path.endswith("/stream"):
            # Only standard anonymous, unconditional GETs may share the recorder's source.
            safe = {"accept", "accept-encoding", "accept-language", "connection", "host", "origin",
                    "referer", "user-agent", "cache-control", "pragma", "sec-fetch-site", "sec-fetch-mode",
                    "sec-fetch-dest", "sec-ch-ua", "sec-ch-ua-mobile", "sec-ch-ua-platform", "priority"}
            shared = recorder.streams
            if set(request.headers) <= safe and shared.key(url) in shared.allowed:
                return _response(await shared.open(url))
        return _response(await _send(app.state.http, request, url))

    return app


class MountedResponse(Response):
    """Dispatch directly to a local ASGI node after checking registry ownership."""
    def __init__(self, child, prefix):
        super().__init__()
        self.child, self.prefix = child, prefix

    async def __call__(self, scope, receive, send):
        child_scope = dict(scope, root_path=scope.get("root_path", "") + self.prefix)
        for key in ("endpoint", "route", "router"):
            child_scope.pop(key, None)
        await self.child(child_scope, receive, send)
