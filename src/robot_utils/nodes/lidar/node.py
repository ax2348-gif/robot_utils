"""One UDP owner, immutable scan batches, bounded independent readers."""

import asyncio
import struct
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ..common.protocol import iter_records
from ..common.server import EventLog
from ..orbbec.hub import Frame, Hub
from . import codec
from .me450_udp import HOST, direct


@dataclass
class Sweep(Frame):
    packet_t: tuple = ()
    complete: bool = True

    def header(self):
        return dict(
            super().header(),
            t_device_us=None,
            blocks=len(self.packet_t),
            complete=self.complete,
            t_first=self.packet_t[0],
            pose=codec.POSE,
        )


def simulate():
    """Synthetic surface at near-constant range, explicitly identified in all outputs."""
    a = np.arange(7500)
    points = (
        np.column_stack((1000 + a % 60, 4500 + (a % 150) * 180, -700 + (a // 150) * 120, 500 + a % 2000))
        .astype(">u2")
        .tobytes()
    )
    seq = 0
    while True:
        for i in range(60):
            yield (
                codec.MAGIC
                + struct.pack(">HHB", i + 1, seq, 2)
                + bytes(25)
                + points[i * 1000 : (i + 1) * 1000]
                + b"\xfe" * 4
            )
            seq = (seq + 1) % 65536


def replay(path):
    while True:
        found = False
        with path.open("rb") as f:
            for h, data in iter_records(f):
                if h["type"] == "ping":
                    continue
                if h.get("stream") != "packets" or len(data) != h["blocks"] * codec.SIZE:
                    raise ValueError("Expected a LiDAR raw recording")
                for i in range(0, len(data), codec.SIZE):
                    found = True
                    yield data[i : i + codec.SIZE]
        if not found:
            raise ValueError("Empty recording")


@contextmanager
def playback(stop, path):
    def paced():
        due = time.monotonic()
        for data in replay(path) if path else simulate():
            if stop.wait(max(0, due - time.monotonic())):
                return
            yield data
            due += 1 / 1200

    yield paced()


class Lidar:
    def __init__(self, *, fake=False, path=None):
        self.mode = "replay" if path else "fake" if fake else "hardware"
        self.path = path
        self.stop = threading.Event()
        self.hub = Hub()
        self.events = EventLog(on_add=self.hub.state_changed)
        self.lock = threading.RLock()
        self.arrivals = deque(maxlen=40)
        self.last_complete = None
        self.seq = self.complete = self.invalid = self.gaps = self.retries = self.packets = 0
        self.error = None
        self.last_packet = None
        self.thread = threading.Thread(target=self.run, name="me450", daemon=True)

    def state(self):
        with self.lock:
            now = time.monotonic()
            age = now - self.last_complete if self.last_complete else None
            status = (
                "retrying"
                if self.error
                else "starting"
                if self.last_packet is None
                else "streaming"
                if age is not None and age < 0.5
                else "stale"
            )
            hz = 0.0
            if len(self.arrivals) > 1 and status == "streaming":
                hz = (len(self.arrivals) - 1) / max(0.001, self.arrivals[-1] - self.arrivals[0])
            return dict(
                state=status,
                clients=self.hub.clients,
                mode=self.mode,
                t=now,
                address=HOST if self.mode == "hardware" else None,
                sweeps=self.complete,
                partial=self.seq - self.complete,
                packets=self.packets,
                discontinuities=self.gaps,
                invalid=self.invalid,
                retries=self.retries,
                hz=hz,
                age_s=age,
                error=self.error,
                events=self.events.list(),
            )

    def run(self):
        while not self.stop.is_set():
            try:
                source = direct(self.stop) if self.mode == "hardware" else playback(self.stop, self.path)
                with source as stream:
                    with self.lock:
                        self.arrivals.clear()
                        self.error = None
                        self.events.add(f"Connected · {self.mode}")
                    self.consume(stream)
                    if not self.stop.is_set():
                        raise EOFError("Stream ended")
            except Exception as exc:
                with self.lock:
                    self.retries += 1
                    self.hub.drop_frames()
                    self.last_complete = None
                    self.error = str(exc) or type(exc).__name__
                    self.events.add(self.error, "error")
                self.stop.wait(2)

    def consume(self, stream):
        batch, times = [], []
        prev = None

        def publish():
            raw = b"".join(batch)
            complete = len(batch) == codec.BLOCKS
            cloud = codec.cloud(raw) if complete else None
            with self.lock:
                self.seq += 1
                common = dict(
                    t_capture=times[-1],
                    t_owner=times[-1],
                    t_sensor=None,
                    t_device_us=0,
                    index=int.from_bytes(raw[12:14], "big"),
                    frameset=self.seq,
                    t_publish=time.monotonic(),
                    packet_t=tuple(times),
                    complete=complete,
                )
                frames = [Sweep("packets", "ME450", codec.SIZE, len(batch), raw, seq=self.seq, **common)]
                if complete:
                    self.last_complete = times[-1]
                    self.complete += 1
                    self.arrivals.append(times[-1])
                    frames.append(Sweep("cloud", "XYZI", 4, len(cloud), cloud.tobytes(), seq=self.complete, **common))
                self.hub.publish_frames(frames)
            batch.clear()
            times.clear()

        try:
            for data in stream:
                t = time.monotonic()
                if not codec.valid(data):
                    with self.lock:
                        self.invalid += 1
                    continue
                block, seq = struct.unpack_from(">HH", data, 10)
                gap = prev is not None and seq != prev + 1 and not (prev == 65535 and seq in (0, 1))
                with self.lock:
                    self.last_packet = t
                    self.packets += 1
                    self.gaps += int(gap)
                if batch and (gap or block != int.from_bytes(batch[-1][10:12], "big") + 1):
                    publish()
                batch.append(data)
                times.append(t)
                prev = seq
                if block == codec.BLOCKS:
                    publish()
        finally:
            if batch:
                publish()

    async def subscribe(self, streams, every, max_backlog, seconds):
        hub = self.hub
        deadline = time.monotonic() + seconds if seconds else float("inf")
        last = {}
        sub = hub.subscribe_frames(streams, max_backlog, 32 << 20) if every else None
        hub.clients += 1
        hub.state_changed()
        try:
            while not self.stop.is_set() and time.monotonic() < deadline:
                timeout = max(0, min(1, deadline - time.monotonic()))
                if sub:
                    sub.event.clear()
                    batch = sub.take(8)
                else:
                    future = hub.frames_changed()
                    batch = [
                        (f, f.seq - last.get(k, f.seq - 1) - 1)
                        for k, f in hub.latest(streams).items()
                        if f.seq > last.get(k, 0)
                    ]
                if batch:
                    for frame, dropped in batch:
                        last[frame.stream] = frame.seq
                        yield frame, dropped
                else:
                    try:
                        await asyncio.wait_for(sub.event.wait() if sub else asyncio.shield(future), timeout)
                    except asyncio.TimeoutError:
                        yield None, 0
        finally:
            if sub:
                hub.unsubscribe_frames(sub)
            hub.clients -= 1
            hub.state_changed()
