"""Loopback client frontend. The upstream owns the robot registry and service lifecycle."""
from __future__ import annotations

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

from .app import load_page
from .feeds import Streams
from .recording import Recorder, Settings, create_recorder
from .config import ConfigError, NodeEntry, load_config, validate_topology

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


class Service(BaseModel):
    """An independently running, trusted client service. No command or arbitrary destination."""
    model_config = ConfigDict(extra="forbid")
    name: Name
    kind: Literal["loopback"]
    port: int = Field(strict=True, ge=1, le=65535)
    needs: tuple[Name, ...] = ()


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recording: Settings | None = None
    label: Name | None = None
    host_id: Name = Field(default_factory=gethostname)
    client_nodes: list[Annotated[Overlay | Service, Field(discriminator="kind")]] = Field(default_factory=list)
    pages: dict[Name, Name] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_names(self):
        packaged = load_config()
        reserved = {n.name for n in packaged} | {n.node_kind for n in packaged} | {"arm_left", "arm_right", "sim", "remote"}
        names = set()
        for node in self.client_nodes:
            if node.name in reserved or node.name in names:
                raise ValueError(f"reserved or duplicate client node {node.name!r}")
            names.add(node.name)
        if self.host_id == "robot":
            raise ValueError("host_id 'robot' is reserved for the upstream robot")
        for node in self.client_nodes:
            if isinstance(node, Overlay) and node.source in names:
                raise ValueError("marker_overlay needs a source on the upstream frontend")
        validate_topology({n.name: set(n.needs) & names for n in self.client_nodes},
                          dict.fromkeys(names, self.host_id))
        for source, target in self.pages.items():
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
        if isinstance(n, Service) and n.port in (port, local_port):
            raise ValueError("a loopback service cannot point to the client or upstream")
    page = load_page()
    recorder = Recorder(config.recording, str(robot).rstrip("/")) if config.recording else None
    if recorder:
        page = page.replace('<span id="where">', '<a id="capture" href="/local/">Recorder &amp; playback</a> · <span id="where">')
        page = page.replace('</body>', """<script>
        (function pollRecorder(){
          fetch('/local/state',{cache:'no-store'}).then(r=>r.json()).then(s=>{
            const a=document.getElementById('capture');
            a.textContent=s.active ? '● '+s.state+' · '+(s.options.color?'camera + telemetry':'telemetry')+' · '+Math.floor(s.elapsed_s)+'s' : 'Recorder & playback';
            a.style.color=s.active?'var(--stop)':'';
          }).catch(()=>{}).finally(()=>setTimeout(pollRecorder,2000));
        })();
        </script></body>""")
    instance = uuid4().hex
    label = config.label or f"client-{port or instance[:6]}"

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            app.state.http = await stack.enter_async_context(httpx.AsyncClient(
                timeout=httpx.Timeout(5., read=None), trust_env=False, transport=transport))
            if recorder:
                source = await stack.enter_async_context(httpx.AsyncClient(
                    base_url=robot, transport=transport, trust_env=False, timeout=10.))
                recorder.streams = Streams(source, recorder.settings.specs(), app.state.via)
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
    if recorder:
        app.mount("/local", create_recorder(recorder))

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
        nonlocal remote_names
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
                return JSONResponse({"detail": "cyclic frontend lineage"}, 508)
            upstream_names = {item["name"] for item in entries}
            for item in entries:
                item.setdefault("placement", "robot")
            # An upstream dependency must never be satisfied by a downstream addition.
            _validate_registry(entries, lineage)
            for name, n in nodes.items():
                if name not in upstream_names:
                    entries.append(dict(NodeEntry(name=name, kind=n.kind, needs=n.needs).as_dict(),
                                        placement="client", owner=instance, owner_label=label))
            here = {"id": instance, "label": label, "host_id": config.host_id,
                    "upstream": str(robot).rstrip("/"), "conflicts": sorted(upstream_names & nodes.keys())}
            lineage = [here, *lineage]
            _validate_registry(entries, lineage)
        except ConfigError as exc:
            remote_names = None
            return JSONResponse({"detail": str(exc)}, 409)
        except (ValueError, TypeError, KeyError, AttributeError):
            remote_names = None
            return JSONResponse({"detail": "invalid upstream node registry"}, 502)
        finally:
            await r.aclose()
        remote_names = upstream_names
        registry["client"] = dict(here, lineage=lineage)
        if recorder:
            registry["client"]["recording"] = "/local/"
        return JSONResponse(registry, headers={"Cache-Control": "no-store"})

    @app.get("/api/nodes")
    async def registry(request: Request):
        return await discover(request)

    # Only local names and optional page redirects need an inventory. Remote control paths
    # never depend on discovery, a local service, a health probe or an overlay calculation.
    @app.api_route("/{path:path}", methods=METHODS)
    async def route(path: str, request: Request):
        parts = path.split("/", 2)
        name = parts[1] if len(parts) > 1 and parts[0] == "nodes" else None
        target = config.pages.get(name) if (request.method == "GET" and path == f"nodes/{name}/"
                                            and "text/html" in request.headers.get("accept", "")) else None
        if (name in nodes or target) and remote_names is None:
            failed = await discover(request)
            if failed.status_code != 200:
                return failed
        raw = request.scope.get("raw_path", request.url.path.encode())
        query = request.scope["query_string"]
        suffix = "?" + query.decode("ascii") if query else ""
        if target and name in remote_names and target not in remote_names:
            return RedirectResponse(f"/nodes/{target}/" + suffix, status_code=307)
        if name in nodes and name not in remote_names:
            prefix = f"/nodes/{name}"
            if len(parts) == 2:
                return RedirectResponse(prefix+"/" + suffix, status_code=307)
            if name in children:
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
