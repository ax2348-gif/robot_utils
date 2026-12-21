"""The same raw sweeps and estimator data drive replay and live operation."""

import threading
import time
from collections import deque
from dataclasses import dataclass

import httpx
import numpy as np

from ..common.protocol import RecordReader, RowsDecoder, iter_records
from ..common.timesync import SyncSample, estimate_offset
from ..lidar import codec
from .tilt import FloorTrim, Tilt, level


@dataclass
class Sweep:
    t: float
    odom: np.ndarray
    points: np.ndarray
    repairs: int
    sync_ms: float
    delay_ms: float
    seq: int
    epoch: int = 0
    tilt_rad: tuple[float, float] | None = None


def planar(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])


class Clock:
    """Recover the active sector separately from the ~12.7 ms flyback.
    With IMU active some block stamps are duplicated or displaced by a block.
    Keep the original records untouched. Estimate a local phase robustly.
    """

    def __init__(self):
        self.last = None
        self.offsets = deque()
        self.elapsed = 0.0

    def blocks(self, h, raw):
        if len(raw) != 60 * codec.SIZE or len(h["packet_t"]) != 60:
            raise ValueError("Wrong ME450 packet group size")
        data = np.frombuffer(raw, "u1").reshape(60, -1)
        if (
            not np.all(data[:, :10] == np.frombuffer(codec.MAGIC, "u1"))
            or not np.array_equal(data[:, 11], np.arange(1, 61))
            or np.any(data[:, 10])
            or not np.all(data[:, 14] == 2)
            or not np.all(data[:, 19:23] == 0)
            or not np.all(data[:, 23] == 4)
        ):
            raise ValueError("Expected ME450 mode 4, 20 Hz spherical data")
        ticks = data[:, 15:19].copy().view(">u4").ravel().astype(np.int64)
        relative = (ticks - ticks[0] + 2**31) % 2**32 - 2**31
        phase = np.arange(60) * 632.2
        fit = phase + np.median(relative - phase)
        bad = np.abs(relative - fit) > 150
        if abs(relative[-1] - phase[-1]) > 1600 or np.median(abs(relative - fit)) > 700:
            raise ValueError("ME450 timing outside measured profile")
        start = int((ticks[0] + round(fit[0])) % 2**32)
        rx = np.asarray(h["packet_t"])
        if self.last is not None:
            step = ((start - self.last[0]) % 2**32) * 1e-6
            if step <= 0 or abs(step - (rx[0] - self.last[1])) > 0.35:
                raise ValueError("LiDAR clock discontinuity")
            self.elapsed += step
        self.last = start, rx[0]
        self.offsets.append((self.elapsed, float(np.min(rx - phase * 1e-6)) - self.elapsed))
        while self.elapsed - self.offsets[0][0] > 5:
            self.offsets.popleft()
        host = self.elapsed + min(o for _, o in self.offsets) + phase * 1e-6
        sync = h["recording_sync"]
        return host + sync["offset"], int(bad.sum()), sync["uncertainty"] * 1000, (rx[-1] - host[-1]) * 1000


def odometry(records, decoder=None):
    if decoder is None:
        decoder = RowsDecoder()
    for h, b in records:
        rows = decoder.decode(h, b)
        if rows is None:
            continue
        for r in rows:
            yield (float(r.t), float(r.x), float(r.y), float(r.theta), int(r.reset_id), bool(r.odom_ok and r.imu_ok))


def deskew(raw, h, blocks, poses, near, far, tilt=None):
    """Interpolate at block firing times, warp returns into last block base axes."""
    arr = np.asarray(poses)
    if not np.isfinite(arr).all() or not np.all(arr[:, 5]) or np.ptp(arr[:, 4]):
        return None
    if np.any(np.diff(arr[:, 0]) > 0.045) or np.any(np.diff(arr[:, 0]) <= 0):
        return None
    x, y, yaw = [np.interp(blocks, arr[:, 0], v) for v in [arr[:, 1], arr[:, 2], np.unwrap(arr[:, 3])]]
    odom = planar(x[-1], y[-1], yaw[-1])
    pts = np.frombuffer(raw, "u1").reshape(-1, codec.SIZE)[:, 40:-4].copy().view(">u2").reshape(-1, 4)
    r, az, el, _ = pts.T
    el = el.view(">i2")
    keep = (r >= near * 500) & (r <= far * 500) & (r > 0) & (az >= 4500) & (az <= 31500) & (el >= -700) & (el <= 5300)
    i = np.flatnonzero(keep) // 125
    a, b = np.deg2rad(az[keep] * 0.01), np.deg2rad(el[keep] * 0.01)
    d = r[keep] * 0.002
    p = np.column_stack([np.cos(a) * np.cos(b) * d, np.sin(a) * np.cos(b) * d, np.sin(b) * d])
    pose = h["pose"]
    q = np.einsum("ij,kj->ki", np.asarray(pose["rotation"]), p) + pose["translation_m"]
    if tilt is not None:
        q = level(q, tilt[0][i], tilt[1][i])
    dx = x - x[-1]
    dy = y - y[-1]
    c, s = np.cos(yaw[-1]), np.sin(yaw[-1])
    C, S = np.cos(yaw - yaw[-1]), np.sin(yaw - yaw[-1])
    X, Y = q[:, 0].copy(), q[:, 1].copy()
    q[:, 0] = C[i] * X - S[i] * Y + (c * dx + s * dy)[i]
    q[:, 1] = S[i] * X + C[i] * Y + (c * dy - s * dx)[i]
    return odom, q


def sweeps(packets, estimator, stats, near=1.0, far=15.0, imu=None):
    attitude = Tilt()
    trim = FloorTrim()
    clock = Clock()
    buf = deque()
    source = odometry(estimator)
    epoch = None
    last = -np.inf
    for h, b in packets:
        if h["type"] == "ping":
            continue
        if not h.get("complete"):
            stats["partial"] += 1
            continue
        ts, repairs, uncertainty, delay = clock.blocks(h, b)
        if ts[-1] <= last:
            raise ValueError("Nonmonotonic synchronized sweeps")
        last = ts[-1]
        while not buf or buf[-1][0] < ts[-1]:
            row = next(source, None)
            if row is None:
                stats["unbracketed"] += 1
                return
            if epoch is None:
                epoch = row[4]
            if row[4] != epoch:
                raise ValueError("Estimator reset during run")
            buf.append(row)
            while len(buf) > 2 and buf[1][0] <= ts[0]:
                buf.popleft()
        tilt = None
        if imu is not None:
            first, end = buf[0], buf[-1]
            duration = end[0] - first[0]
            idle = (
                duration > 0
                and np.hypot(end[1] - first[1], end[2] - first[2]) < 0.005 * duration
                and abs(end[3] - first[3]) < 0.015 * duration
            )
            tilt = attitude.read(imu, ts - h["recording_sync"]["offset"], idle)
            if tilt is None:
                stats["imu_unavailable"] += 1
                continue
            tilt = (tilt[0] + trim.bias[0], tilt[1] + trim.bias[1])
        if buf[0][0] > ts[0] or (result := deskew(b, h, ts, buf, near, far, tilt)) is None:
            stats["unbracketed"] += 1
            continue
        if tilt is not None:
            trim.observe(result[1], (tilt[0][-1], tilt[1][-1]))
        yield Sweep(
            float(ts[-1]),
            *result,
            repairs,
            uncertainty,
            delay,
            h["seq"],
            epoch,
            tuple(float(v[-1]) for v in tilt) if tilt is not None else None,
        )


def records(path, key):
    files = sorted(path.glob(key + ".*.bin"))
    if not files:
        raise ValueError(f"Missing {key} in {path.name}")
    for file in files:
        with file.open("rb") as f:
            yield from iter_records(f)


def replay(path, stats, require_tilt=None, **kw):
    if require_tilt or (require_tilt is None and next(path.glob("lidar.imu.*.bin"), None)):
        kw["imu"] = records(path, "lidar.imu")
    return sweeps(records(path, "lidar.packets"), records(path, "estimator"), stats, **kw)


def paired(url, stop, stats, motion=None, require_tilt=True, **kw):
    """Both inputs via the workstation proxy. Bound latency and avoid hardware control."""
    from queue import Empty, Queue

    ends = threading.Event()
    errors = []

    def reader(route, q):
        try:
            decoder = RecordReader()
            observer = RowsDecoder() if motion is not None and route.startswith("/estimator/") else None
            with httpx.stream("GET", url + route, timeout=4, trust_env=False) as r:
                r.raise_for_status()
                for chunk in r.iter_raw():
                    if ends.is_set() or stop.is_set():
                        return
                    for h, b in decoder.feed(chunk):
                        if h["type"] == "ping":
                            continue
                        if observer is not None:
                            rows = observer.decode(h, b)
                            if rows is not None:
                                motion.update(
                                    (
                                        float(r.t),
                                        float(r.x),
                                        float(r.y),
                                        float(r.theta),
                                        int(r.reset_id),
                                        bool(r.odom_ok and r.imu_ok),
                                        float(r.vx),
                                        float(r.vy),
                                        float(r.omega),
                                    )
                                    for r in rows
                                )
                        if q.full():
                            # Skip complete packet groups, never drop estimator schema records.
                            if q is eq:
                                raise TimeoutError("Estimator buffer exhausted while waiting for LiDAR")
                            try:
                                q.get_nowait()
                                stats["skipped"] += 1
                            except Empty:
                                pass
                        q.put_nowait((h, b))
        except Exception as exc:
            errors.append(f"{route}: {exc}")
        finally:
            ends.set()

    def drain(q):
        while not stop.is_set():
            if ends.is_set():
                raise RuntimeError(str(errors or "Stream ended"))
            deadline = time.monotonic() + 2
            while not stop.is_set():
                try:
                    record = q.get(timeout=0.1)
                    break
                except Empty:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Stale stream")
            else:
                return
            yield record

    def sync(c):
        samples = []
        for _ in range(6):
            a = time.monotonic()
            v = c.get(url + "/estimator/time").raise_for_status().json()["mono"]
            samples.append(SyncSample(a, v, time.monotonic()))
        return estimate_offset(samples).as_dict()

    with httpx.Client(timeout=3, trust_env=False) as c:
        if require_tilt:
            imu_state = c.get(url + "/lidar/imu/state").raise_for_status().json()
            if imu_state.get("rate_hz") != 100:
                raise ValueError("Head tilt requires the 100 Hz LiDAR IMU")
        first = sync(c)
        if motion is not None:
            motion.sync(first["offset"])

        def stamped():
            # Never block acquisition on a burst of six HTTP requests.
            from concurrent.futures import ThreadPoolExecutor

            clock = first
            retry = clock["t_client"] + 30
            pending = None
            with ThreadPoolExecutor(max_workers=1) as worker:
                for h, b in drain(pq):
                    now = time.monotonic()
                    if pending is not None and pending.done():
                        try:
                            clock = pending.result()
                            if motion is not None:
                                motion.sync(clock["offset"])
                            retry = now + 30
                        except httpx.HTTPError:
                            stats["sync_failures"] += 1
                            retry = now + 2
                        pending = None
                    if now - clock["t_client"] > 45:
                        raise TimeoutError("Estimator clock refresh expired")
                    if pending is None and now >= retry:
                        pending = worker.submit(sync, c)
                    if now - h["t_capture"] > 2:
                        raise TimeoutError("Stale LiDAR data")
                    yield dict(h, recording_sync=clock), b

        pq, eq = Queue(4), Queue(600)
        routes = [("/lidar/stream?streams=packets&every=true", pq), ("/estimator/stream?batch_ms=0", eq)]
        if require_tilt:
            iq = Queue(600)
            routes.append(("/lidar/imu/stream?batch_ms=10", iq))
            kw["imu"] = drain(iq)
        for route, q in routes:
            threading.Thread(target=reader, args=(route, q), daemon=True).start()
        try:
            yield from sweeps(stamped(), drain(eq), stats, **kw)
        finally:
            ends.set()


def latest(source, stop, stats, cancel=None):
    """Single-slot handoff. Keep pairing in sensor time during slow registration."""
    cv = threading.Condition()
    slot = deque(maxlen=1)
    done = threading.Event()
    errors = []

    def worker():
        try:
            for sweep in source:
                if stop.is_set():
                    break
                with cv:
                    if slot:
                        stats["skipped"] += 1
                    slot.append(sweep)
                    cv.notify()
        except Exception as exc:
            errors.append(exc)
        finally:
            with cv:
                done.set()
                cv.notify()

    thread = threading.Thread(target=worker, name="lidar-pair", daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            with cv:
                cv.wait_for(lambda: slot or done.is_set() or stop.is_set(), timeout=0.1)
                if errors:
                    raise errors[0]
                if not slot:
                    if done.is_set():
                        return
                    continue
                item = slot.pop()
            yield item
    finally:
        if cancel is not None:
            cancel.set()
        thread.join(timeout=1)


def live(url, stop, stats, motion=None, **kw):
    # Ending one connection must not terminate a reconnecting subscriber.
    cancel = threading.Event()
    yield from latest(paired(url, cancel, stats, motion, **kw), stop, stats, cancel)
