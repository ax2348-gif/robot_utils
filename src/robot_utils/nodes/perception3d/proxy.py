"""Read-only laptop overlay proxy for one explicit 3d_perception URL.

python -m robot_utils.nodes.perception3d.proxy --upstream http://localhost:8186/nodes/3d_perception \
    --color-only --max-fps 8
"""
import argparse
import asyncio
import logging
import math
import time
from contextlib import aclosing, asynccontextmanager, suppress
from pathlib import Path
from typing import Callable

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..common.protocol import RecordReader, pack_record
from ..common.server import add_page_routes, node_meta
from . import __version__
from .page import PAGE

log = logging.getLogger(__name__)
BINARY = "application/octet-stream"
CACHE = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
Overlay = Callable[[dict, bytes], dict]


def annotate(header, payload, fits, overlays):
    """Run trusted local functions in insertion order. Each sees prior results on this exact frame."""
    from .fiducials import observe_record

    if "marker_input" not in header:
        raise ValueError("upstream lacks marker_input support")
    h = dict(header)
    h["observations"] = observe_record(h, payload, fits=fits)
    h.pop("marker_input")
    if overlays:
        h["overlays"] = {}
        for name, fn in overlays.items():
            h["overlays"][name] = fn(h, payload)
    return h


def tag_axes(header, payload):
    """Example dependent layer. Axes originate at the measured printed centre, without a second decode."""
    import numpy as np
    from .register import Intrinsics

    report = header["observations"]
    k = Intrinsics.from_json(report["intrinsics"])
    paths = []
    for marker in report["markers"].values():
        T = np.asarray(marker["pose"]["camera"])
        centre = T[:3, 3]
        ends = centre + T[:3, :3].T * marker["size_m"] * .8
        for tip, colour, label in zip(ends, ("#ff655e", "#6aff99", "#69a6ff"), "xyz"):
            if tip[2] > .01:
                paths.append(dict(points=np.column_stack(k.project([centre, tip])).tolist(),
                                  colour=colour, label=label))
    return {"paths": paths}


def latest(queue, item):
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(item)


async def frames(response, period):
    """Keep draining the input while a slow client or detector works. Never build a backlog."""
    pending = asyncio.Queue(maxsize=1)

    async def receive():
        reader = RecordReader()
        try:
            async for chunk in response.aiter_bytes():
                for h, p in reader.feed(chunk):
                    if h["type"] == "fused" or pending.empty():
                        latest(pending, (h, p))
        finally:
            if pending.empty():
                pending.put_nowait(None)

    task = asyncio.create_task(receive())
    try:
        loop = asyncio.get_running_loop()
        due = 0.
        while True:
            if task.done() and pending.empty():
                break
            await asyncio.sleep(max(0., due - loop.time()))
            item = await pending.get()
            if item is None:
                break
            if item[0]["type"] == "fused":
                due = loop.time() + period
            yield item
        await task
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


class Feed:
    """One upstream stream and one overlay pass shared by all viewers of a given format."""

    def __init__(self, client, params, process, period):
        self.viewers = set()
        self.last = None
        self.changed = asyncio.Event()
        self.task = asyncio.create_task(self.pump(client, params, process, period))

    async def pump(self, client, params, process, period):
        try:
            async with client.stream("GET", "stream", params=params) as r:
                r.raise_for_status()
                async with aclosing(frames(r, period)) as source:
                    async for h, p in source:
                        received = time.monotonic()
                        if h["type"] == "fused" and process:
                            h = await asyncio.to_thread(process, h, p)
                        if h["type"] == "fused":
                            # Publication age plus local processing. Transport latency is unknown.
                            age = max(0., h.get("t_send", 0) - h.get("t_published", h.get("t_send", 0)))
                            self.last = (received-age, h, p)
                            self.changed.set()
                        for queue in self.viewers:
                            if h["type"] == "fused" or queue.empty():
                                latest(queue, (h, p))
        except Exception:
            log.exception("Overlay stream ended")
        finally:
            self.last = None
            self.changed.set()
            for queue in self.viewers:
                if queue.empty():
                    queue.put_nowait(None)

    async def snapshot(self, max_age, timeout):
        async with asyncio.timeout(timeout):
            while not self.task.done() and not self.task.cancelling():
                if self.last and time.monotonic() - self.last[0] <= max_age:
                    return self.last[1:]
                self.changed.clear()
                await self.changed.wait()
        raise HTTPException(503, "Shared stream ended")

    async def subscribe(self, *, strip=False):
        queue = asyncio.Queue(maxsize=1)
        self.viewers.add(queue)
        previous = None
        try:
            while not self.task.done() or not queue.empty():
                item = await queue.get()
                if item is None:
                    break
                h, p = item
                if h["type"] == "fused":
                    if previous is not None:
                        h = dict(h, dropped=max(0, h["seq"] - previous - 1))
                    previous = h["seq"]
                if strip:
                    h = plain(h)
                yield pack_record(h, p)
        finally:
            self.viewers.remove(queue)
            if not self.viewers:
                self.task.cancel()


def plain(h):
    return {k: v for k, v in h.items() if k not in ("observations", "overlays", "marker_input")}


def create_app(upstream: str, *, fits=None, overlays: dict[str, Overlay] | None = None,
               max_fps=8., color_only=False, transport=None):
    url = httpx.URL(upstream)
    if (url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment
            or not math.isfinite(max_fps) or not 0 < max_fps <= 120):
        raise ValueError("supply an HTTP(S) node URL and a frame rate in (0, 120]")
    feeds = {}
    shots = {}
    listeners = set()
    event_task = None
    calibration = None
    cal_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=upstream.rstrip("/")+"/", timeout=35., transport=transport,
                                     trust_env=False, follow_redirects=False) as client:
            app.state.client = client
            yield
            tasks = [f.task for f in feeds.values()] + list(shots.values())
            if event_task:
                tasks.append(event_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(title="Local perception overlays", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    add_page_routes(app, node_meta("overlay", "Local overlays", __version__, "3d_perception", actuated=False))

    def process(h, p):
        return annotate(h, p, fits or {}, overlays or {})

    def page_html(marker=None, source_name=None):
        html = PAGE.replace('<script src="../../themes/theme.js"></script>', '')
        if marker:
            source = f"/nodes/{source_name}/"
            html = html.replace("<head>", f'<head><base href="/nodes/{marker}/">', 1)
            # RU.url always resolves against the document base, even for a leading slash.
            html = html.replace('RU.stream("stream?', f'RU.stream("../{source_name}/overlays/{marker}/stream?')
            html = html.replace("3D perception <span", '3D perception <span class="ru-pill">Local markers</span> <span')
            html = html.replace('href="docs">API docs</a>',
                                f'href="{source}?view=robot">Robot depth &amp; settings</a>'
                                f'<a class="ru-muted" href="{source}docs">API docs</a>')
        else:
            html = html.replace('3D perception <span', 'Local overlays · read only <span')
            html = html.replace('<title>3D perception', '<title>Local perception overlays')
        html = html.replace('<b>Timing</b>', '<b>Upstream timing</b>')
        html = html.replace('<b>Inputs</b>', '<b>Upstream inputs</b>')
        html = html.replace("(settings are the node's: they apply to every client)", "(upstream settings)")
        html = html.replace('<div id="colors" hidden>', '<div id="colors" hidden style="display:none">')
        for key in ("comp", "stride", "scale"):
            html = html.replace(f'<select id="{key}"', f'<select disabled id="{key}"')
        if color_only:
            html = html.replace("</style>", "#depthControls,#bar,#bar+.ru-row{display:none}</style>")
            html = html.replace("hover the image for depth and the 3D point (colour camera frame)", "Colour only")
        return html

    app.state.page = page_html

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page():
        return page_html()

    # Only known GETs. Never relay local cookies, credentials or control requests.
    @app.get("/health")
    @app.get("/time")
    @app.get("/state")
    @app.get("/point")
    @app.get("/calibration")
    async def read(request: Request):
        path = request.scope["route"].path.lstrip("/")
        nonlocal calibration
        if path == "calibration" and not request.query_params:
            async with cal_lock:
                if not calibration or time.monotonic() - calibration[0] > 1:
                    r = await app.state.client.get(path)
                    if r.is_success:
                        calibration = time.monotonic(), r
                else:
                    r = calibration[1]
        else:
            r = await app.state.client.get(path, params=request.query_params)
        return Response(r.content, r.status_code, media_type="application/json", headers=CACHE)

    @app.exception_handler(httpx.HTTPError)
    async def failure(request, exc):
        return Response("Upstream perception unavailable", status_code=502)

    async def pump_events():
        try:
            async with app.state.client.stream("GET", "events") as r:
                r.raise_for_status()
                lines = []
                async for line in r.aiter_lines():
                    lines.append(line)
                    if not line:
                        packet = "\n".join(lines) + "\n"
                        lines.clear()
                        for q in listeners:
                            latest(q, packet)
        except httpx.HTTPError:
            log.warning("Upstream state stream unavailable")
        finally:
            if asyncio.current_task() is event_task:
                for q in listeners:
                    if q.empty():
                        q.put_nowait(None)

    @app.get("/events")
    async def events():
        async def send():
            nonlocal event_task
            q = asyncio.Queue(maxsize=1)
            listeners.add(q)
            if not event_task or event_task.done() or event_task.cancelling():
                event_task = asyncio.create_task(pump_events())
            task = event_task
            try:
                while not task.done() or not q.empty():
                    packet = await q.get()
                    if packet is None:
                        break
                    yield packet
            finally:
                listeners.remove(q)
                if not listeners:
                    task.cancel()
        return StreamingResponse(send(), media_type="text/event-stream", headers=CACHE)

    def params(color, depth, observe):
        if observe and not color:
            raise HTTPException(422, "observations require color=true")
        return dict(color=color, depth=depth and not color_only, marker_input=observe)

    async def fetch_one(color, depth, observe, max_age, timeout):
        r = await app.state.client.get("frame", params=dict(params(color, depth, observe),
                                                           max_age=max_age, timeout=timeout))
        if not r.is_success:
            raise HTTPException(r.status_code, "No upstream frame")
        reader = RecordReader()
        records = reader.feed(r.content)
        if reader.pending or len(records) != 1 or records[0][0]["type"] != "fused":
            raise HTTPException(502, "Invalid upstream frame")
        h, p = records[0]
        if observe:
            try:
                h = await asyncio.to_thread(process, h, p)
            except (ImportError, ValueError) as exc:
                raise HTTPException(502, str(exc)) from exc
        return h, p

    async def one(color, depth, observe, max_age, timeout):
        options = params(color, depth, observe)
        for detected in (True, False):
            feed = feeds.get((color, options["depth"], detected))
            if (observe and not detected) or not feed or feed.task.done() or feed.task.cancelling():
                continue
            try:
                h, p = await feed.snapshot(max_age, timeout)
            except TimeoutError:
                raise HTTPException(503, "No fresh shared frame")
            return (h if observe else plain(h)), p
        key = color, options["depth"], observe, max_age, timeout
        if key not in shots:
            task = shots[key] = asyncio.create_task(fetch_one(*key))
            task.add_done_callback(lambda done: shots.pop(key, None))
        return await asyncio.shield(shots[key])

    @app.get("/shared")
    async def shared():
        return dict(events=len(listeners), streams=[
            dict(color=c, depth=d, observe=o, viewers=len(f.viewers), seq=f.last[1]["seq"] if f.last else None)
            for (c, d, o), f in feeds.items() if not f.task.done() and not f.task.cancelling()])

    @app.get("/fiducials")
    async def observations(max_age: float = Query(.5, gt=0), timeout: float = Query(3., gt=0, le=30)):
        h, _ = await one(True, False, True, max_age, timeout)
        return h["observations"]

    @app.get("/frame", response_class=Response)
    async def frame(color: bool = True, depth: bool = True, observe: bool = False,
                    max_age: float = Query(.5, gt=0), timeout: float = Query(3., gt=0, le=30)):
        h, p = await one(color, depth, observe, max_age, timeout)
        return Response(pack_record(h, p), media_type=BINARY, headers=CACHE)

    @app.get("/stream", response_class=StreamingResponse)
    async def stream(color: bool = True, depth: bool = True, observe: bool = False):
        options = params(color, depth, observe)
        # The colour-only hand overlay uses one source for raw and annotated viewers.
        if color and color_only:
            options["marker_input"] = True
        key = (color, options["depth"], options["marker_input"])

        async def send():
            feed = feeds.get(key)
            if not feed or feed.task.done() or feed.task.cancelling():
                feed = feeds[key] = Feed(app.state.client, dict(options, max_hz=max_fps),
                                         process if options["marker_input"] else None, 1/max_fps)
            async with aclosing(feed.subscribe(strip=not observe)) as subscription:
                async for packet in subscription:
                    yield packet

        return StreamingResponse(send(), media_type=BINARY, headers=CACHE)

    return app


def main():
    import uvicorn
    from .fusion import Fit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, help="3d_perception node URL")
    parser.add_argument("--port", type=int, default=8187)
    parser.add_argument("--max-fps", type=float, default=8.)
    parser.add_argument("--color-only", action="store_true", help="omit depth from all upstream frames")
    parser.add_argument("--tag-axes", action="store_true", help="show a toggleable tag orientation layer")
    parser.add_argument("--marker-fit", action="append", type=Path, default=[])
    args = parser.parse_args()
    fits = {}
    for path in args.marker_fit:
        fit = Fit.model_validate_json(path.read_text())
        if fit.marker in fits:
            parser.error(f"duplicate fit for {fit.marker}")
        fits[fit.marker] = fit
    layers = {"Tag axes": tag_axes} if args.tag_axes else {}
    app = create_app(args.upstream, fits=fits, max_fps=args.max_fps, color_only=args.color_only, overlays=layers)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
