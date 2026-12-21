"""One UDP owner, immutable scan batches, bounded independent readers."""

import asyncio
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ..common.protocol import iter_records
from ..common.server import EventLog
from ..orbbec.hub import Frame, Hub
from . import codec, imu, properties
from .me450_udp import HOST, direct
from .timing import DeviceClock


@dataclass
class Sweep(Frame):
    packet_t: tuple = ()
    complete: bool = True
    timing: dict | None = None
    settings: dict | None = None
    device_settings: dict | None = None

    def header(self):
        return dict(
            super().header(),
            timing=self.timing,
            settings=self.settings,
            device_settings=self.device_settings,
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
    def __init__(self, *, fake=False, path=None, imu_hz=100):
        self.mode = "replay" if path else "fake" if fake else "hardware"
        self.path = path
        self.stop = threading.Event()
        self.hub = Hub()
        self.events = EventLog(on_add=self.hub.state_changed)
        self.lock = threading.RLock()
        self.settings = dict(min_range_m=0.0, max_range_m=None, min_strength=0)
        self.timing = {}
        self.device_settings = {}
        self.executor = self.pending = None
        self.synthetic = properties.fake_properties() if fake else []
        self.arrivals = deque(maxlen=40)
        self.last_complete = None
        self.seq = self.complete = self.invalid = self.gaps = self.retries = self.packets = 0
        self.error = None
        self.last_packet = None
        self.imu_hz = imu_hz if self.mode != "replay" else 0
        self.imu_setup_failure = None
        self.imu_samples = 0
        self.imu_arrivals = deque(maxlen=200)
        self.imu_error = None
        self.imu_transform = None
        self.imu_latest = None
        self.thread = threading.Thread(target=self.run, name="me450", daemon=True)

    def imu_state(self):
        with self.lock:
            times = self.imu_arrivals
            age = time.monotonic() - times[-1] if times else None
            hz = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0
            status = (
                "unavailable"
                if self.imu_error or not self.imu_hz
                else "waiting"
                if age is None
                else "stale"
                if age > 0.5
                else "streaming"
            )
            return dict(
                state=status,
                samples=self.imu_samples,
                rate_hz=self.imu_hz,
                age_s=age,
                hz=hz if status == "streaming" else 0,
                error=self.imu_error,
                latest=self.imu_latest,
                calibrated=self.imu_transform is not None,
            )

    def description(self):
        with self.lock:
            frames = {"sensor": {"parent": None}}
            if self.imu_transform:
                frames["imu"] = dict(
                    parent="sensor",
                    rotation=self.imu_transform["rotation"],
                    translation=self.imu_transform["translation_m"],
                )
            return dict(
                root="sensor",
                frames=frames,
                mode=self.mode,
                mount=dict(
                    parent="base",
                    translation=codec.POSE["translation_m"],
                    rotation=codec.POSE["rotation"],
                    nominal=True,
                    revision=codec.POSE["revision"],
                ),
                imu=dict(
                    available=self.imu_state()["state"] == "streaming",
                    frame="imu",
                    calibrated=self.imu_transform is not None,
                ),
            )

    def _calibrate(self, transform):
        with self.lock:
            self.imu_transform = transform

    def _imu_error(self, error):
        with self.lock:
            self.imu_error = error
            self.events.add(f"IMU · {error}", "error")

    def _sample(self, sample):
        t = sample["host_monotonic_ns"] * 1e-9
        accel, gyro = sample["accel_m_s2"], sample["gyro_rad_s"]
        temp = sample["temperature_c"]
        tick = sample["device_time_ns_raw"]
        with self.lock:
            self.imu_samples += 1
            self.imu_error = None
            self.imu_arrivals.append(t)
            self.imu_latest = dict(accel=accel, gyro=gyro, temperature=temp)
            # Same leading columns as the camera. Device time semantics remain unverified.
            row = [
                self.imu_samples,
                t,
                np.nan,
                np.nan,
                *accel,
                *gyro,
                temp,
                sample["frame_index"],
                sample["sync_mode"],
                tick >> 32,
                tick & 0xFFFFFFFF,
            ]
        self.hub.publish_imu(np.asarray([row], dtype=np.float64), "raw")

    @contextmanager
    def _inertial(self, tcp):
        with self.lock:
            self.imu_arrivals.clear()
            self.imu_latest = self.imu_transform = self.imu_error = None
        if self.imu_setup_failure:
            self._imu_error(self.imu_setup_failure)
            yield
        elif not self.imu_hz:
            yield
        elif self.mode == "hardware":
            started = False
            try:
                with imu.receiver(
                    tcp, self.stop, self._sample, self._imu_error, rate_hz=self.imu_hz, calibration=self._calibrate
                ):
                    started = True
                    yield
            except (ValueError, EOFError, OSError) as exc:
                if not started:
                    # A damaged TCP session must be replaced. Avoid repeatedly
                    # interrupting the cloud if this firmware cannot start IMU.
                    tcp.close()
                    self.imu_setup_failure = f"IMU setup failed, restart to retry: {exc}"
                raise
        else:
            done = threading.Event()

            def synthetic():
                while not done.wait(1 / self.imu_hz):
                    self._sample(
                        dict(
                            host_monotonic_ns=time.monotonic_ns(),
                            accel_m_s2=[0, 0, 9.80665],
                            gyro_rad_s=[0, 0, 0],
                            temperature_c=25,
                            device_time_ns_raw=0,
                            frame_index=self.imu_samples % 65536,
                            sync_mode=0,
                        )
                    )

            thread = threading.Thread(target=synthetic, daemon=True)
            thread.start()
            try:
                yield
            finally:
                done.set()
                thread.join()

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
                imu=self.imu_state(),
                timing=self.timing,
                settings=self.settings,
                device_settings=self.device_settings,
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

    def configure(self, patch):
        with self.lock:
            settings = dict(self.settings, **patch)
            if settings["max_range_m"] is not None and settings["max_range_m"] <= settings["min_range_m"]:
                raise ValueError("Maximum range must exceed minimum")
            if settings != self.settings:
                self.settings = settings
                self.hub.drop_frames(keep=("packets",))
                self.events.add(f"Cloud filters changed · {settings}")
            return self.settings

    def _control(self, tcp, change):
        try:
            if self.mode == "fake":
                if change:
                    name, value = change
                    properties.validate_setting(name, value)
                    self.synthetic = [dict(r, value=value) if r["name"] == name else r for r in self.synthetic]
                rows = [r for r in self.synthetic if not change or r["name"] == change[0]]
            elif change:
                rows = [properties.write_property(tcp, *change)]
            else:
                rows = properties.read_properties(tcp)
        except Exception as exc:
            with self.lock:
                self.device_settings = {}
                self.events.add(str(exc), "error")
                if not isinstance(
                    exc, (properties.InvalidSetting, properties.ReadbackMismatch, properties.DeviceRejected)
                ):
                    # A framing error or timeout leaves TCP replies ambiguous.
                    self.executor = None
                    if tcp is not None:
                        tcp.close()
            raise
        with self.lock:
            self.device_settings = dict(self.device_settings if change else {})
            self.device_settings.update({r["name"]: r["value"] for r in rows if r["choices"] and not r["error"]})
            self.events.add(f"Confirmed {change[0]} = {change[1]}" if change else "Read sensor properties")
        return rows[0] if change else rows

    async def control(self, change=None):
        if change:
            properties.validate_setting(*change)
        with self.lock:
            if self.executor is None or self.mode == "replay":
                raise RuntimeError("Sensor controls unavailable")
            if self.pending and not self.pending.done():
                raise RuntimeError("Sensor control busy")
            self.pending = self.executor.submit(self._control, self.tcp, change)
            future = self.pending
        return await asyncio.wrap_future(future)

    def run(self):
        while not self.stop.is_set():
            try:
                source = (
                    direct(self.stop, imu_enabled=bool(self.imu_hz))
                    if self.mode == "hardware"
                    else playback(self.stop, self.path)
                )
                with (
                    source as session,
                    self._inertial(session[1] if self.mode == "hardware" else None),
                    ThreadPoolExecutor(1, thread_name_prefix="me450-control") as executor,
                ):
                    stream, tcp = session if self.mode == "hardware" else (session, None)
                    with self.lock:
                        self.tcp = tcp
                        self.executor = executor
                        self.device_settings = {}
                        self.timing = {}
                        self.arrivals.clear()
                        self.error = None
                        self.events.add(f"Connected · {self.mode}")
                    try:
                        self.consume(stream)
                    finally:
                        # Join control work before stream-off uses the same TCP socket.
                        with self.lock:
                            self.executor = None
                            self.tcp = None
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
        clock = DeviceClock()
        batch, times = [], []
        prev = None

        def publish():
            raw = b"".join(batch)
            complete = len(batch) == codec.BLOCKS
            stamp = clock.update(raw, tuple(times), live=self.mode == "hardware")
            with self.lock:
                cloud = codec.cloud(raw, **self.settings) if complete else None
                self.timing = {k: v for k, v in stamp["timing"].items() if k != "packet_device_us"}
                self.timing["t_device_us"] = stamp["t_device_us"]
                self.seq += 1
                common = dict(
                    t_capture=times[-1],
                    t_owner=times[-1],
                    **stamp,
                    settings=self.settings,
                    device_settings=self.device_settings,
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
