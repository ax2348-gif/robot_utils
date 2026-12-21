"""Passive, machine-local collection and playback for the client frontend."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import shutil
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..collect.browse.dataset import Library
from ..collect.browse.export import Exporter, find_ffmpeg
from ..collect.browse.server import build_app
from ..collect.session import Session
from ..collect.streams import StreamSpec
from ..nodes.common.protocol import pack_record
from ..nodes.common.server import add_page_routes, node_meta
from ..nodes.common.timesync import SyncSample, estimate_offset

TELEMETRY = ("arm_left/stream", "arm_right/stream", "estimator/stream", "swerve/stream", "camera/imu/stream")
COLOR = "camera/color"


class LidarSpec(StreamSpec):
    """Subscribe only to the configured workstation node. Keep native times for offline work."""

    def __init__(self, port, *, imu=False, sync_from=None):
        self.sync_from = sync_from
        if imu:
            super().__init__("lidar/imu/stream", "lidar.imu", "imu/stream", {"raw": "true"})
        else:
            super().__init__("lidar/packets", "lidar.packets", "stream", {"streams": "packets", "every": "true"})
        self.port = port
        self.clock = None
        self.last = -math.inf
        self.latest = None
        self.frames = self.clamped = 0

    def state(self, now):
        clock = self.sync_from.clock if self.sync_from else self.clock
        return dict(frames=self.frames, clamped=self.clamped,
                    age_s=None if self.latest is None else round(now-self.latest, 2),
                    sync_age_s=round(now-clock.t_client, 2),
                    sync_uncertainty_ms=round(1000*clock.uncertainty, 2))

    def url(self, robot):
        return f"http://127.0.0.1:{self.port}/{self.path}"

    async def sync(self, streams):
        samples = []
        for attempt in range(5):
            t0 = time.monotonic()
            try:
                r = await streams.client.get("/nodes/estimator/time", headers={"via": streams.via}, timeout=2.0 if attempt == 0 else .6)
                t1 = time.monotonic()
                ts = float(r.raise_for_status().json()["mono"])
                if math.isfinite(ts):
                    samples.append(SyncSample(t0, ts, t1))
            except httpx.TimeoutException:
                # Cold local hostname resolution can exceed a normal sync round trip.
                continue
            except (httpx.HTTPError, ValueError, TypeError, KeyError):
                break
        if samples:
            self.clock = estimate_offset(samples)

    async def refresh(self, streams):
        while True:
            await asyncio.sleep(30)
            await self.sync(streams)

    def prepare(self, raw, header):
        if self.sync_from is not None:
            self.clock = self.sync_from.clock
        if header.get("type") == "imu":
            fields = header["fields"]
            rows = np.frombuffer(raw, dtype="<f8", offset=len(raw)-header["len"]).reshape(-1, len(fields))
            sensor, capture = (rows[:, fields.index(k)] for k in ("t_sensor", "t_capture"))
            stamp = np.where(np.isfinite(sensor), sensor, capture) + self.clock.offset
            aligned = np.maximum.accumulate(np.maximum(stamp, self.last))
            self.last = float(aligned[-1])
            clipped = int(np.sum(aligned != stamp))
            self.clamped += clipped
            self.frames += 1
            self.latest = time.monotonic()
            units = header.get("units") or {}
            if isinstance(units, dict):
                units = [units.get(k, "") for k in fields]
            data = np.column_stack((rows, aligned)).astype("<f8", copy=False).tobytes()
            header.update(fields=[*fields, "t_recording"], units=[*units, "s"], len=len(data),
                          recording_sync=self.clock.as_dict(), recording_clamped=clipped)
            return pack_record(header, data)
        if header.get("type") == "ping":
            source = "t_send"
        elif header.get("type") == "frame":
            source = "t_sensor" if header.get("t_sensor") is not None else "t_capture"
            self.frames += 1
            self.latest = time.monotonic()
        else:
            return raw
        stamp = self.clock.to_server(header[source])
        # A newly valid sensor estimate or a new sync burst can move the estimate back.
        header.update(t_recording=max(self.last, stamp), recording_source=source,
                      recording_clamped=stamp < self.last, recording_sync=self.clock.as_dict())
        self.clamped += int(header["recording_clamped"])
        self.last = header["t_recording"]
        return pack_record(header, raw[len(raw) - header["len"]:])


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    directory: Path
    reserve_mb: int = Field(2048, ge=1)
    batch_ms: int = Field(50, ge=1, le=100)
    telemetry: tuple[str, ...] = TELEMETRY

    @field_validator("telemetry")
    @classmethod
    def known_inputs(cls, values):
        if not values or len(set(values)) != len(values) or not set(values) <= set(TELEMETRY):
            raise ValueError("select unique telemetry streams from the supported set")
        return values

    def specs(self):
        out = []
        for name in (*self.telemetry, COLOR):
            spec = StreamSpec.parse(name)
            if spec.is_rows_stream():
                spec.params["batch_ms"] = str(self.batch_ms)
            out.append(spec)
        return out


class RecordingStart(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    task: str = Field(min_length=1, max_length=140, pattern=r"^[^<>\x00-\x1f]+$")
    lidar_imu: bool = Field(False, strict=True, description="Save raw workstation LiDAR IMU rows.")
    lidar: bool = Field(False, strict=True, description="Save raw sweeps from the local LiDAR node.")
    color: bool = Field(False, strict=True, description="Explicitly save the head camera MJPEG stream.")
    duration_s: float | None = Field(None, gt=0, le=86400, allow_inf_nan=False)


class RecordingStop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, description="Current ID from /state. An old tab cannot stop a newer capture.")


class Completed(Library):
    """Never let the browser cache an incomplete index for a growing session."""

    def _candidates(self):
        return [p for p in reversed(super()._candidates()) if self.ready(p)]

    def ready(self, p):
        if not p.is_relative_to(self.path) or not p.resolve().is_relative_to(self.path):
            return False
        try:
            meta = json.loads((p / "session.json").read_text())
            return meta.get("stopped_wall") is not None and not meta.get("incomplete")
        except (OSError, ValueError):
            return False

    def open(self, key):
        if not self.ready((self.path / key).resolve()):
            raise KeyError(key)
        return super().open(key)


class Recorder:
    def __init__(self, settings, origin, *, lidar_port=None):
        self.lidar_port = lidar_port
        self.lidar = None
        self.settings, self.origin = settings, origin
        self.path = settings.directory / "recordings"
        self.streams = None
        self.session = self.worker = None
        self.failure = None
        self.options = None
        self.ending = False

    def specs(self):
        specs = self.settings.specs()
        if self.lidar_port is not None:
            specs.extend([LidarSpec(self.lidar_port), LidarSpec(self.lidar_port, imu=True)])
        return specs

    def space(self):
        p = self.path.resolve()
        while not p.exists():
            p = p.parent
        return shutil.disk_usage(p).free // 1_000_000

    @property
    def active(self):
        return self.worker is not None and not self.worker.done()

    def state(self):
        s = self.session
        stats = s.stats() if s else {}
        running = self.active
        phase = "idle"
        if running:
            phase = "starting"
            if self.ending:
                phase = "stopping"
            elif s.recorders:
                phase = "recording" if all(r.stats.connected for r in s.recorders) else "connecting"
        elif s:
            phase = "failed" if self.failure else "stopped"
        elapsed = 0
        if s and "started_mono" in s.meta:
            elapsed = (s.meta.get("stopped_mono") or self.finished or time.monotonic()) - s.meta["started_mono"]
        lidar_streams = {sp.name: sp.state(self.finished or time.monotonic())
                         for sp in s.specs if isinstance(sp, LidarSpec)} if s else {}
        return dict(lidar_streams=lidar_streams, lidar_available=self.lidar_port is not None,
                    lidar=self.lidar.state(self.finished or time.monotonic()) if self.lidar else None,
                    upstream=self.origin, state=phase, active=running, error=self.failure, id=s.dir.name if s else None,
                    elapsed_s=round(elapsed, 1), options=self.options, reason=s.meta.get("stop_reason") if s else None,
                    streams=stats.get("streams", {}), bytes=stats.get("bytes", 0), free_mb=self.space(),
                    directory=str(self.path), feeds=self.streams.stats(), telemetry=self.settings.telemetry)

    async def start(self, body: RecordingStart):
        if self.active:
            raise HTTPException(409, "A recording is already active on this proxy.")
        lidar = None
        if body.lidar or body.lidar_imu:
            if self.lidar_port is None:
                raise HTTPException(409, "Configure a local LiDAR node before recording packets.")
            lidar = LidarSpec(self.lidar_port, imu=not body.lidar)
            await lidar.sync(self.streams)
            if lidar.clock is None:
                raise HTTPException(503, "Could not align LiDAR with the robot clock at /nodes/estimator/time.")
            if self.active:
                raise HTTPException(409, "A recording is already active on this proxy.")
        if self.space() <= self.settings.reserve_mb:
            raise HTTPException(507, "Recording would cross the disk reserve.")
        name = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        specs = list(self.settings.telemetry)
        if body.color:
            specs.append(COLOR)
        try:
            self.session = Session(self.origin, self.path, body.task, specs, session_name=name, passive=True,
                                   batch_ms=self.settings.batch_ms, transport=self.streams, set_task=False, settle=0)
        except OSError as e:
            raise HTTPException(507, "Cannot create the local recording directory.") from e
        self.ending = False
        self.lidar = lidar
        if lidar:
            self.session.specs.append(lidar)
            if body.lidar and body.lidar_imu:
                self.session.specs.append(LidarSpec(self.lidar_port, imu=True, sync_from=lidar))
        self.streams.description_port = self.lidar_port if lidar else None
        self.options = body
        self.reason = "interrupted"
        self.failure = self.finished = None
        self.worker = asyncio.create_task(self.run())
        return self.state()

    async def run(self):
        s = self.session
        refresh = asyncio.create_task(self.lidar.refresh(self.streams)) if self.lidar else None
        task = asyncio.create_task(s.run(install_signals=False))
        start = time.monotonic()
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=.25)
                if task.done():
                    break
                duration = self.options.duration_s
                if self.ending:
                    break
                if duration and time.monotonic()-start >= duration:
                    self.reason = "duration reached"
                    break
                if any(r.write_error for r in s.recorders):
                    self.failure = self.reason = "recording write failed"
                    break
                if self.space() <= self.settings.reserve_mb:
                    self.failure = self.reason = "disk reserve reached"
                    break
            if not task.done():
                self.ending = True
                s.meta["stop_reason"] = self.reason
                if not s.recorders:
                    task.cancel()
                else:
                    s.request_stop()
            await task
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
        except Exception as e:
            self.failure = f"{type(e).__name__}: {e}"
            if not task.done():
                s.request_stop()
                await asyncio.gather(task, return_exceptions=True)
        finally:
            if refresh:
                refresh.cancel()
                await asyncio.gather(refresh, return_exceptions=True)
            self.finished = time.monotonic()
            if not s.meta.get("stopped_wall"):
                s.meta.update(stop_reason=self.failure or self.reason,
                              stopped_wall=time.time(), stopped_mono=self.finished, files={}, incomplete=True)
                try:
                    await asyncio.to_thread(s._write_meta)
                except OSError:
                    self.failure = "Could not finalize the recording manifest"

    async def stop(self, reason):
        if self.active:
            if not self.ending:
                self.ending, self.reason = True, reason
            await asyncio.shield(self.worker)


def create_recorder(rec):
    app = FastAPI(title="Recorder & playback")
    add_page_routes(app, node_meta("recorder", "Recorder & playback", "1", "recorder", actuated=False))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def home():
        return Path(__file__).with_name("recorder.html").read_text()

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/connection")
    async def connection():
        """One read-only registry check through the same client used for recording."""
        req = httpx.Request("GET", rec.origin + "/api/nodes", headers={"via": rec.streams.via},
                            extensions={"timeout": httpx.Timeout(4).as_dict()})
        try:
            r = await rec.streams.client.send(req, stream=True)
            try:
                r.raise_for_status()
                sock = r.extensions.get("network_stream")
                peer = sock.get_extra_info("server_addr") if sock else None
                await r.aread()
                if not isinstance(r.json().get("nodes"), list):
                    raise ValueError("Missing registry")
            finally:
                await r.aclose()
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            raise HTTPException(502, f"Cannot reach {rec.origin} ({type(exc).__name__})") from exc
        ip = ipaddress.ip_address(peer[0]) if peer else None
        route = "unknown"
        if ip:
            if ip.is_loopback:
                route = "loopback"
            elif ip in ipaddress.ip_network("100.64.0.0/10") or ip in ipaddress.ip_network("fd7a:115c:a1e0::/48"):
                route = "overlay"
            elif ip.is_private:
                route = "private"
            else:
                route = "public"
        return dict(upstream=rec.origin, peer=str(ip) if ip else None, address_type=route)

    @app.get("/state")
    async def state():
        return rec.state()

    @app.get("/events")
    async def events():
        from fastapi.responses import StreamingResponse

        async def stream():
            while True:
                yield "data: " + json.dumps(rec.state(), default=lambda x: x.model_dump()) + "\n\n"
                await asyncio.sleep(1)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @app.post("/start", status_code=202)
    async def start(body: RecordingStart):
        return await rec.start(body)

    @app.post("/stop")
    async def stop(body: RecordingStop):
        if not rec.session or rec.session.dir.name != body.id:
            raise HTTPException(409, "Recording ID does not match. Refresh /state.")
        await rec.stop("requested")
        return rec.state()

    def live(name):
        source = rec.streams.get(name)
        if not source or not source.history:
            raise HTTPException(404, "No live samples for this input.")
        return source

    @app.get("/window/{name}", response_class=Response)
    async def window(name: str, seconds: float = Query(1, gt=0, le=5)):
        """Recent whole records by proxy receipt time. Includes schemas. Does not start any stream."""
        source = live(name)
        since = time.monotonic() - seconds
        records = [raw for t, raw, _ in source.history if t >= since]
        if not records:
            raise HTTPException(404, "No samples in this interval.")
        return Response(b"".join([*source.schemas.values(), *records]), media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store", "X-Record-Count": str(len(records))})

    @app.get("/frame.jpg", response_class=Response)
    async def frame(max_age: float = Query(.5, gt=0, le=5)):
        """Latest available head image. Age is measured from receipt at the proxy."""
        stamp, raw, h = live("camera.color").history[-1]
        age = time.monotonic() - stamp
        if age > max_age or not h["len"] or h.get("encoding") != "jpeg":
            raise HTTPException(404, "No fresh JPEG.")
        return Response(raw[-h["len"]:], media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Frame-Header": json.dumps(h, separators=(",", ":")),
                                 "X-Receipt-Age": f"{age:.6f}"})

    base = rec.settings.directory
    app.mount("/browse", build_app(Completed(rec.path, base / "index"), Exporter(find_ffmpeg(), base / "exports")))
    return app
