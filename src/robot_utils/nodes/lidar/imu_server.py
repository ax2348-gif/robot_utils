"""Raw ME450 IMU samples in the camera IMU wire format."""

import asyncio
import math
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from ..common.protocol import pack_record
from ..orbbec.models import ImuFieldsOut, ImuLatest
from ..orbbec.protocol import IMU_FIELDS, imu_payload
from . import __version__

FIELDS = IMU_FIELDS + ("frame_index", "sync_mode", "t_device_hi", "t_device_lo")
INFO = {
    "seq": ("count", "Server sample counter"),
    "t_capture": ("s", "Host receipt on the server monotonic clock"),
    "t_sensor": ("s", "Mapped sensor time unavailable (NaN)"),
    "t_device_us": ("us", "Device microseconds unavailable (NaN). See t_device_hi and t_device_lo."),
    **{f"a{k}": ("m/s^2", f"Specific force along LiDAR IMU {k}") for k in "xyz"},
    **{f"g{k}": ("rad/s", f"Angular rate about LiDAR IMU {k}") for k in "xyz"},
    "temperature": ("degC", "IMU temperature"),
    "frame_index": ("count", "Device IMU frame index"),
    "sync_mode": ("1", "Device time sync mode code"),
    "t_device_hi": ("bits", "High 32 bits of raw device timestamp"),
    "t_device_lo": ("bits", "Low 32 bits. Reconstruct with (int(hi) << 32) | int(lo)."),
}
UNITS = {k: INFO[k][0] for k in FIELDS}


def _raw_only(raw):
    if not raw:
        raise HTTPException(400, "LiDAR provides only raw IMU samples. Use raw=true.")


def add_imu_routes(app: FastAPI, node):
    hub = node.hub

    @app.get("/imu/state", tags=["state"])
    async def imu_state():
        """IMU availability and sample freshness."""
        return node.imu_state()

    @app.get("/imu/fields", tags=["stream"], response_model=ImuFieldsOut)
    async def imu_fields(raw: bool = True):
        """Columns in raw IMU records. Missing timestamps are null in JSON and NaN on the wire."""
        _raw_only(raw)
        return dict(kind="raw", fields=FIELDS, units=list(UNITS.values()), doc={k: INFO[k][1] for k in FIELDS})

    @app.get("/imu/latest", tags=["stream"], response_model=ImuLatest)
    async def imu_latest(n: int = Query(100, ge=1, le=5000), raw: bool = True):
        """Recent raw samples, oldest first. Check /imu/state for freshness."""
        _raw_only(raw)
        samples = [[float(x) if math.isfinite(x) else None for x in row] for row in hub.recent_imu(n, "raw")]
        return dict(kind="raw", fields=FIELDS, units=UNITS, samples=samples)

    @app.get(
        "/imu/stream",
        tags=["stream"],
        response_class=StreamingResponse,
        responses={200: {"content": {"application/octet-stream": {}}}},
    )
    async def imu_stream(
        raw: bool = True,
        batch_ms: float = Query(0.0, ge=0, le=500),
        max_backlog: int = Query(20000, ge=100, le=1_000_000),
        duration_s: float | None = Query(None, gt=0, le=3600),
    ):
        """Raw IMU records, little-endian float64 (n, len(fields)). Idle streams send pings.

        batch_ms collects rows after the first pending sample. Oldest batches above
        max_backlog samples are dropped and counted in the next record.
        """
        _raw_only(raw)

        async def generate():
            end = time.monotonic() + duration_s if duration_s else math.inf
            sub = hub.subscribe_imu(max_backlog, "raw")
            hub.clients += 1
            try:
                while (remaining := end - time.monotonic()) > 0:
                    try:
                        await asyncio.wait_for(sub.event.wait(), min(1.0, remaining))
                    except asyncio.TimeoutError:
                        if time.monotonic() < end:
                            yield pack_record({"type": "ping", "t_send": time.monotonic()})
                        continue
                    if batch_ms:
                        await asyncio.sleep(min(batch_ms / 1000, end - time.monotonic()))
                    sub.event.clear()
                    rows, dropped = sub.take()
                    header = dict(
                        type="imu",
                        lidar_node_version=__version__,
                        kind="raw",
                        n=len(rows),
                        fields=FIELDS,
                        units=UNITS,
                        dtype="<f8",
                        seq_first=int(rows[0, 0]),
                        seq_last=int(rows[-1, 0]),
                        dropped=dropped,
                        t_send=time.monotonic(),
                    )
                    yield pack_record(header, imu_payload(rows))
            finally:
                hub.unsubscribe_imu(sub)
                hub.clients -= 1

        return StreamingResponse(
            generate(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
