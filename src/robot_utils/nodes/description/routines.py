"""Calibration routines: gather data from the camera (and drive the base), then solve.

They talk to the other nodes through two small I/O classes so tests can substitute simulated ones:
``HttpCameraIO`` (camera node) and ``HttpSwerveIO`` (swerve node). All times are this machine's
``time.monotonic()``; upstream timestamps are converted with an NTP-style offset per node.

Ground (``run_ground``): N raw depth frames -> per-pixel median -> points inside the polygons (or
all, with gravity as a prior) -> robust plane -> floor normal + camera height. Never moves.

Yaw (``run_yaw``): MOVES THE ROBOT. For each base-frame unit vector: pre-align the wheels (a slow
nudge along the vector, then stop), then translate back and forth along it, v(t) = A w sin(w t)
for N cycles (position A (1 - cos w t): from 0 to 2A and back), omega always 0. Meanwhile the raw
IMU (1 kHz) and the swerve ticks are recorded. Fit: a time-free line through the IMU accelerometer
samples (``solvers.fit_motion_line``); the sign comes from correlating with the sign of the
measured base acceleration. Safety: limits on amplitude / speed / travel, explicit confirmation,
abort (stop + disable + release) on yaw rate or heading drift (the robot may be tethered), lease
loss, e-stop on either node, stalled streams, or an abort request.

Pivot (``run_pivot``): MOVES THE ROBOT (turns it; untethered only). The camera's x, y in the base (ground gives its
height, pitch and roll, yaw its heading): about each back wheel's contact point in turn, the base swings its heading
back and forth, theta(t) = A (1 - cos w t), the other wheels on circles around it (the twist v = -omega z x c). The
camera IMU sees ``a = b + w x (w x r) + alpha x r``: r from the pivot axis to the IMU, b the gravity reaction + bias
(constant: the heading swing is small, so floor tilt stays in b). Linear in (r, b): least squares over the run, the
regressors low-passed as the accelerometer (exact for the linear model). Two pivots: two estimates of the IMU's
position, and their difference must be the known vector between the back wheels (a check of the yaw calibration).
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..common.client import NodeClient
from ..common.protocol import RowsDecoder
from ..swerve.constants import MODULES
from . import __version__
from .solvers import angle_deg, fit_ground_plane, fit_motion_line, lowpass, polygon_mask, unproject

log = logging.getLogger("description.routines")


class Aborted(RuntimeError):
    """A routine stopped early. ``raw``: what it recorded until then (for diagnosis), or None."""
    raw: Optional[dict] = None


# -- I/O ----------------------------------------------------------------------------------------

class HttpCameraIO:
    def __init__(self, url: str):
        self.client = NodeClient(url, timeout=10.0)
        self.offset = self.client.sync().offset    # camera clock - local clock

    def description(self) -> dict:
        return self.client.get("/description")

    def depth_frames(self, n: int, timeout: float = 10.0) -> list:
        """n distinct raw depth frames (depth in m as float32 arrays, plus header)."""
        from ..orbbec.protocol import RecordReader, decode_payload
        out, seen, deadline = [], set(), time.monotonic() + timeout
        while len(out) < n and time.monotonic() < deadline:
            r = self.client.http.get("/frame/depth", params={"mode": "raw"})
            if r.status_code >= 400:
                raise RuntimeError(f"camera depth frame: HTTP {r.status_code} {r.text[:200]}")
            (h, p), = RecordReader().feed(r.content)
            if h["seq"] in seen:
                time.sleep(0.03)
                continue
            seen.add(h["seq"])
            img = decode_payload(h, p).astype(np.float32) * float(h.get("depth_scale", 1.0)) / 1000.0
            out.append((img, h))
        if len(out) < n:
            raise RuntimeError(f"got {len(out)} of {n} depth frames in {timeout:.0f} s (is the depth stream on?)")
        return out

    def gravity_up(self) -> Optional[np.ndarray]:
        """Mean accelerometer vector (points up when still), IMU frame, from the recent raw samples."""
        r = self.client.get("/imu/latest", n=500, raw="true")
        a = np.array([[s[r["fields"].index(k)] for k in ("ax", "ay", "az")] for s in r["samples"]], float)
        a = a[np.isfinite(a).all(1)]
        return a.mean(0) if len(a) else None

    def imu_rows(self, stop: threading.Event):
        """Yield raw IMU record arrays (fields t_sensor, ax.., gx..) until stop; times converted to local."""
        dec = RowsDecoder()
        for h, p, _ in self.client.records("/imu/stream", raw="true", batch_ms=10):
            if stop.is_set():
                return
            rows = dec.decode(h, p)
            if rows is not None and len(rows):
                yield rows, self.offset


class HttpSwerveIO:
    def __init__(self, url: str):
        from ..swerve.client import SwerveClient
        self.client = SwerveClient(url, timeout=3.0)
        self.offset = self.client.sync().offset

    def state(self) -> dict:
        return self.client.state()

    def control(self, who: str):
        return self.client.control(who)

    def command(self, vx: float, vy: float) -> None:
        self.client.command(vx, vy, 0.0)        # never any rotation (the yaw routine: the robot may be tethered)

    def twist(self, vx: float, vy: float, omega: float) -> None:
        """A twist with rotation: only the pivot routine (the robot untethered)."""
        self.client.command(vx, vy, omega)

    def steer(self, vx: float, vy: float, omega: float) -> None:
        """Wheels set for the unit twist, drive motors off."""
        self.client.steer(vx, vy, omega)

    def estop(self, reason: str) -> None:
        self.client.estop(reason, "description node")

    def tick_rows(self, stop: threading.Event):
        dec = RowsDecoder()
        for h, p, _ in self.client.records("/stream"):
            if stop.is_set():
                return
            rows = dec.decode(h, p)
            if rows is not None and len(rows):
                yield rows, self.offset


def depth_to_imu_rotation(cam_desc: dict) -> np.ndarray:
    """R such that v_depth = R v_imu (rotation of the imu frame in depth_optical)."""
    f = (cam_desc.get("frames") or {}).get("imu")
    return np.eye(3) if not f else np.asarray(f["rotation"], float)


# -- ground ----------------------------------------------------------------------------------------

@dataclass
class GroundParams:
    polygons: Optional[list] = None      # [[[x, y], ...], ...] normalised image coords; None = automatic
    frames: int = 10
    max_tilt_deg: float = 30.0           # automatic mode: plane within this of horizontal (gravity)
    tol: float = 0.01                    # m, RANSAC inlier distance


def run_ground(cam, p: GroundParams, progress: Callable[[str], None] = lambda m: None) -> tuple[dict, dict]:
    desc = cam.description()
    if desc.get("aligned_depth"):
        K = desc["intrinsics"]["color"]
    else:
        K = desc["intrinsics"]["depth"]
    progress(f"reading {p.frames} depth frames")
    frames = cam.depth_frames(p.frames)
    stack = np.stack([f for f, _ in frames])
    stack[stack <= 0] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-invalid pixels -> NaN -> 0 below
        depth = np.nanmedian(stack, axis=0)
    depth = np.nan_to_num(depth, nan=0.0)
    mask = polygon_mask(depth.shape, p.polygons) if p.polygons else None
    P = unproject(depth, K, mask)
    g_imu = cam.gravity_up()
    up = None if g_imu is None else depth_to_imu_rotation(desc) @ g_imu
    progress(f"fitting a plane to {len(P)} points")
    fit = fit_ground_plane(P, gravity_up=up if not p.polygons else None, max_tilt_deg=p.max_tilt_deg, tol=p.tol)
    if up is not None and "angle_to_gravity_deg" not in fit:
        fit["angle_to_gravity_deg"] = angle_deg(fit["normal"], up)
    meta = {"params": p.__dict__, "result": fit, "gravity_up_depth": None if up is None else up.tolist(),
            "camera": desc, "frame_seqs": [h["seq"] for _, h in frames], "version": __version__,
            "summary": f"height {fit['height']:.4f} m, rms {fit['rms'] * 1000:.1f} mm, {fit['inliers']} inliers"
                       + (f", {fit['angle_to_gravity_deg']:.2f}° from gravity" if "angle_to_gravity_deg" in fit else "")}
    raw = {"depth_mm": np.round(depth * 1000).astype(np.uint16)}
    if mask is not None:
        raw["mask"] = mask
    return meta, raw


# -- yaw (moves the robot) ----------------------------------------------------------------------------

LIMITS = {"amplitude_max": 0.15, "frequency_min": 0.3, "frequency_max": 2.0, "peak_speed_max": 0.8,
          "cycles_min": 2, "cycles_max": 20, "vectors_max": 8, "travel_max": 12.0,
          # yaw rate: mean over yaw_rate_window_s (single gyro samples spike past 10 °/s from motor
          # vibration and the reversals while the base doesn't turn); heading: the integrated rotation.
          "yaw_rate_abort_dps": 15.0, "yaw_rate_window_s": 0.1, "heading_abort_deg": 5.0,
          "stream_stall_s": 0.5}


@dataclass
class YawParams:
    vectors: list = field(default_factory=lambda: [[1.0, 0.0], [0.0, 1.0]])   # base-frame directions
    amplitude: float = 0.08            # m (position swings 0 .. 2A)
    frequency: float = 1.0             # Hz
    cycles: int = 5
    align_speed: float = 0.03          # m/s nudge along the vector before each run
    align_s: float = 0.4
    settle_s: float = 0.8
    confirm: bool = False
    # the accelerometer is low-passed before the line fit (on the robot ~75% of its power is
    # vibration above 3.5 Hz); None = 2 x frequency
    accel_lowpass_hz: Optional[float] = None

    def lowpass_hz(self) -> float:
        return float(self.accel_lowpass_hz or 2.0 * self.frequency)


def validate_yaw(p: YawParams) -> list[list[float]]:
    L = LIMITS
    if not p.confirm:
        raise ValueError("this routine drives the robot: pass confirm=true (clear space, e-stop at hand)")
    if not (0 < p.amplitude <= L["amplitude_max"]):
        raise ValueError(f"amplitude must be in (0, {L['amplitude_max']}] m")
    if not (L["frequency_min"] <= p.frequency <= L["frequency_max"]):
        raise ValueError(f"frequency must be in [{L['frequency_min']}, {L['frequency_max']}] Hz")
    peak = p.amplitude * 2 * math.pi * p.frequency
    if peak > L["peak_speed_max"]:
        raise ValueError(f"peak speed A·2πf = {peak:.2f} m/s exceeds {L['peak_speed_max']} m/s")
    if not (L["cycles_min"] <= p.cycles <= L["cycles_max"]):
        raise ValueError(f"cycles must be in [{L['cycles_min']}, {L['cycles_max']}]")
    if not (1 <= len(p.vectors) <= L["vectors_max"]):
        raise ValueError(f"1 to {L['vectors_max']} vectors")
    if not (0 < p.align_speed <= 0.1 and 0 < p.align_s <= 1.0):
        raise ValueError("align_speed must be in (0, 0.1] m/s and align_s in (0, 1] s")
    vecs = []
    for v in p.vectors:
        v = np.asarray(v, float)
        if v.shape != (2,) or not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-6:
            raise ValueError(f"bad vector {v.tolist()}: give [vx, vy] in the base frame")
        vecs.append((v / np.linalg.norm(v)).tolist())
    travel = len(vecs) * (4 * p.amplitude * p.cycles + p.align_speed * p.align_s)
    if travel > L["travel_max"]:
        raise ValueError(f"total travel {travel:.1f} m exceeds {L['travel_max']} m")
    return vecs


def base_velocity(rows) -> np.ndarray:
    """(N, 2) base velocity (vx, vy) per swerve tick from the measured wheel speeds and angles."""
    n = len(np.asarray(rows[f"{MODULES[0].name}_drive_vel"]))   # works for record arrays and dicts of columns
    vx = np.zeros(n)
    vy = np.zeros(n)
    for m in MODULES:
        a = np.asarray(rows[f"{m.name}_steer_angle"], float)
        v = np.asarray(rows[f"{m.name}_drive_vel"], float)
        vx += v * np.cos(a)
        vy += v * np.sin(a)
    return np.column_stack([vx, vy]) / len(MODULES)


class _Recorder(threading.Thread):
    """Collects every row of one stream into a list (times already converted to local)."""

    def __init__(self, gen_fn, tcol: str, stop: threading.Event, name: str):
        super().__init__(name=name, daemon=True)
        self.gen_fn, self.tcol, self.stop, self.rows, self.error = gen_fn, tcol, stop, [], None
        self.last = None

    def run(self):
        try:
            for rows, offset in self.gen_fn(self.stop):
                cols = {n: np.asarray(rows[n], float) for n in rows.dtype.names}
                cols[self.tcol] = cols[self.tcol] - offset
                self.rows.append(cols)
                self.last = time.monotonic()
        except Exception as e:      # reported by the routine (stall check)
            if not self.stop.is_set():
                self.error = f"{type(e).__name__}: {e}"

    def table(self) -> dict:
        if not self.rows:
            return {}
        return {k: np.concatenate([r[k] for r in self.rows]) for k in self.rows[0]}


def run_yaw(cam, swerve, p: YawParams, *, should_abort: Callable[[], Optional[str]] = lambda: None,
            progress: Callable[[str], None] = lambda m: None, clock=time.monotonic,
            sleep=time.sleep) -> tuple[dict, dict]:
    vecs = validate_yaw(p)
    st = swerve.state()
    if st.get("state") != "running":
        raise RuntimeError(f"swerve node is {st.get('state')!r}, not running")
    if (st.get("estop") or {}).get("latched"):
        raise RuntimeError("the swerve e-stop is latched")
    if (st.get("lease") or {}).get("held"):
        raise RuntimeError(f"the swerve lease is held by {st['lease'].get('holder')!r}")
    desc = cam.description()
    R_di = depth_to_imu_rotation(desc)
    stop = threading.Event()
    imu = _Recorder(cam.imu_rows, "t_sensor", stop, "rec-imu")
    tick = _Recorder(swerve.tick_rows, "t_tick", stop, "rec-swerve")
    imu.start()
    tick.start()
    L = LIMITS
    w = 2 * math.pi * p.frequency
    windows = []          # (vector, t_start, t_end) of each sinusoid, local time
    mon = {"up": None, "bias": None, "heading": 0.0, "idx": 0, "t_last": None,   # safety monitor state
           "tail_t": np.zeros(0), "tail_r": np.zeros(0), "peak": 0.0, "marks": []}
    W = L["yaw_rate_window_s"]

    def yaw_rate(r) -> np.ndarray:
        return ((np.column_stack([r["gx"], r["gy"], r["gz"]]) - mon["bias"]) * mon["up"]).sum(1)

    def windowed_mean(t, rate) -> np.ndarray:
        """Mean yaw rate over the last W seconds at each new sample (continues from the previous rows)."""
        n0 = len(mon["tail_t"])
        tt, rr = np.concatenate([mon["tail_t"], t]), np.concatenate([mon["tail_r"], rate])
        c = np.concatenate([[0.0], np.cumsum(rr)])
        i = np.arange(len(tt))
        lo = np.searchsorted(tt, tt - W, side="left")
        keep = tt > tt[-1] - W
        mon["tail_t"], mon["tail_r"] = tt[keep], rr[keep]
        return ((c[i + 1] - c[lo]) / (i + 1 - lo))[n0:]

    def monitor() -> Optional[str]:
        """Integrate the bias-corrected yaw rate (about gravity) over the new IMU rows; check its W-mean."""
        rows = imu.rows
        while mon["idx"] < len(rows):
            r = rows[mon["idx"]]
            mon["idx"] += 1
            t = r["t_sensor"]
            if not len(t):
                continue
            rate = yaw_rate(r)
            prev = mon["t_last"] if mon["t_last"] is not None else t[0]
            dt = np.diff(np.concatenate([[prev], t]))
            mon["heading"] += float(np.degrees(np.sum(rate * np.clip(dt, 0, 0.05))))
            mon["t_last"] = t[-1]
            peak = float(np.degrees(np.max(np.abs(windowed_mean(t, rate)))))
            mon["peak"] = max(mon["peak"], peak)
            if peak > L["yaw_rate_abort_dps"]:
                return (f"yaw rate {peak:.1f}°/s (mean over {W * 1000:.0f} ms) > {L['yaw_rate_abort_dps']}°/s, "
                        f"heading {mon['heading']:+.1f}°")
        if abs(mon["heading"]) > L["heading_abort_deg"]:
            return f"heading drifted {abs(mon['heading']):.1f}° > {L['heading_abort_deg']}°"
        return None

    def mark(label: str):
        mon["marks"].append((clock(), label))
        progress(label)

    def recording() -> dict:
        """Everything recorded so far (an aborted run's raw data)."""
        raw = {f"imu_{k}": v for k, v in imu.table().items()}
        raw.update({f"swerve_{k}": v for k, v in tick.table().items()})
        raw["marks_t"] = np.array([m[0] for m in mon["marks"]], float)
        raw["marks"] = np.array([m[1] for m in mon["marks"]], str)
        for k in ("up", "bias"):
            if mon[k] is not None:
                raw[f"monitor_{k}_imu"] = np.asarray(mon[k], float)
        raw["monitor_limits"] = np.array(json.dumps(L))
        return raw

    class _Safety(Aborted):
        pass

    def check():
        r = should_abort()
        if r is not None:
            raise Aborted(r)                    # requested: stop, disable, release (no e-stop)
        now = clock()
        for rec, nm in ((imu, "camera IMU"), (tick, "swerve")):
            if rec.error:
                raise _Safety(f"{nm} stream failed: {rec.error}")
            if rec.last is None or now - rec.last > L["stream_stall_s"]:
                raise _Safety(f"{nm} stream stalled")
        r = monitor()
        if r is not None:
            raise _Safety(r)

    try:
        progress("waiting for the streams")
        t0 = clock()
        while (imu.last is None or tick.last is None) and clock() - t0 < 5.0:
            sleep(0.05)
        if imu.last is None or tick.last is None:
            raise RuntimeError("no data from " + ("the camera IMU" if imu.last is None else "the swerve node"))
        sleep(0.5)                                   # still window: gravity and gyro-bias reference
        tab = imu.table()
        g = np.column_stack([tab["ax"], tab["ay"], tab["az"]]).mean(0)
        mon["up"] = g / np.linalg.norm(g)
        mon["bias"] = np.column_stack([tab["gx"], tab["gy"], tab["gz"]]).mean(0)
        still = tab["t_sensor"] > tab["t_sensor"][-1] - W          # the rate window starts on still data
        mon["tail_t"] = tab["t_sensor"][still]
        mon["tail_r"] = yaw_rate({k: tab[k][still] for k in ("gx", "gy", "gz")})
        if np.degrees(np.linalg.norm(mon["bias"])) > 2.0:
            raise RuntimeError(f"the robot is not still before the run: gyro reads "
                               f"{np.degrees(np.linalg.norm(mon['bias'])):.1f}°/s")
        mon["idx"] = len(imu.rows)
        with swerve.control("description node: yaw calibration"):
            for i, v in enumerate(vecs):
                mark(f"vector {i + 1}/{len(vecs)} {v}: aligning wheels")
                end = clock() + p.align_s
                while clock() < end:
                    check()
                    swerve.command(v[0] * p.align_speed, v[1] * p.align_speed)
                    sleep(0.02)
                end = clock() + p.settle_s
                while clock() < end:
                    check()
                    swerve.command(0.0, 0.0)
                    sleep(0.02)
                mark(f"vector {i + 1}/{len(vecs)} {v}: {p.cycles} cycles at {p.frequency} Hz, ±{p.amplitude} m")
                ts = clock()
                te = ts + p.cycles / p.frequency
                while (now := clock()) < te:
                    check()
                    s = p.amplitude * w * math.sin(w * (now - ts))
                    swerve.command(v[0] * s, v[1] * s)
                    sleep(0.02)
                end = clock() + p.settle_s
                while clock() < end:
                    check()
                    swerve.command(0.0, 0.0)
                    sleep(0.02)
                windows.append((v, ts, te))
                mark(f"vector {i + 1}/{len(vecs)} {v}: done (heading {mon['heading']:+.2f}°, "
                     f"peak yaw rate {mon['peak']:.1f}°/s)")
        progress("solving")
    except Aborted as e:
        if isinstance(e, _Safety):
            try:
                swerve.estop(f"description node safety abort: {e}")
            except Exception:
                pass
            e2 = Aborted(f"safety abort (swerve e-stop latched): {e}")
        else:
            e2 = Aborted(str(e))
        stop.set()
        mark(f"aborted: {e}")
        e2.raw = recording()
        raise e2 from None
    finally:
        stop.set()
    up_imu = mon["up"]
    I, T = imu.table(), tick.table()
    return solve_yaw(I, T, windows, vecs, p, desc, R_di, up_imu)


def solve_yaw(I: dict, T: dict, windows, vecs, p: YawParams, desc: dict, R_di: np.ndarray,
              up_imu: Optional[np.ndarray]) -> tuple[dict, dict]:
    """Fit each vector's window; returns (meta, raw). ``T`` holds the swerve tick columns, or
    ``base_vel`` directly (re-solving a stored run)."""
    half = 0.5 / p.frequency
    tick_t = T["t_tick"]
    vel = np.asarray(T["base_vel"]) if "base_vel" in T else base_velocity(T)
    fc = p.lowpass_hz()
    order = np.argsort(I["t_sensor"], kind="stable")
    I = {k: np.asarray(v)[order] for k, v in I.items()}
    A_all = np.column_stack([I["ax"], I["ay"], I["az"]])
    A_lp = lowpass(A_all, I["t_sensor"], fc)              # whole stream first: no edge effects in the windows
    G_lp = lowpass(np.column_stack([I["gx"], I["gy"], I["gz"]]), I["t_sensor"], fc)
    per = []
    dot = lambda M, v: (M * np.asarray(v)).sum(-1)    # noqa: E731  (matmul warns spuriously on macOS)
    for v, ts, te in windows:
        v = [float(x) for x in v]
        sel = (I["t_sensor"] >= ts + half) & (I["t_sensor"] <= te - half)
        A = A_lp[sel]
        G = np.column_stack([I["gx"][sel], I["gy"][sel], I["gz"][sel]])
        # label: sign of the measured base acceleration along v (smoothed over 5 ticks)
        va = dot(vel, v)
        k = np.ones(5) / 5
        va_s = np.convolve(va, k, mode="same")
        acc = np.gradient(va_s, tick_t) if len(tick_t) > 2 else np.zeros_like(va_s)
        lab = np.sign(np.interp(I["t_sensor"][sel], tick_t, acc))
        fit = fit_motion_line(A, lab)
        unfiltered = fit_motion_line(A_all[sel], lab)
        d_depth = dot(R_di, fit["direction"]).tolist()
        up = np.zeros(3) if up_imu is None else np.asarray(up_imu)
        yaw_rate = np.degrees((G_lp[sel] * up).sum(1)) if len(G) else np.array([0.0])
        vib = A_all[sel] - A
        per.append({"vector": v, "t_start": float(ts), "t_end": float(te), "n": int(sel.sum()), **fit,
                    "direction_depth": d_depth,
                    "linearity_unfiltered": unfiltered["linearity"],
                    "vibration_rms": float(np.sqrt((vib ** 2).sum(1).mean())) if len(vib) else 0.0,
                    "yaw_rate_max_dps": float(np.max(np.abs(yaw_rate))),
                    "gyro_rms_dps": float(np.degrees(np.sqrt(np.mean(G ** 2)))) if len(G) else 0.0})
    checks = {}
    for i in range(len(per)):
        for j in range(i + 1, len(per)):
            exp = angle_deg(per[i]["vector"] + [0], per[j]["vector"] + [0])
            got = angle_deg(per[i]["direction_depth"], per[j]["direction_depth"])
            checks[f"angle_{i}_{j}"] = {"expected_deg": exp, "measured_deg": got, "error_deg": got - exp}
    normal = None
    if len(per) >= 2:   # floor normal from the two most orthogonal lines
        best = max(((i, j) for i in range(len(per)) for j in range(i + 1, len(per))),
                   key=lambda ij: abs(math.sin(math.radians(angle_deg(per[ij[0]]["vector"] + [0], per[ij[1]]["vector"] + [0])))))
        i, j = best
        zb = np.cross(per[i]["vector"] + [0], per[j]["vector"] + [0])
        nc = np.cross(per[i]["direction_depth"], per[j]["direction_depth"])
        normal = (nc * np.sign(zb[2]) / np.linalg.norm(nc)).tolist()
    worst_lin = max(x["linearity"] for x in per)
    worst_sign = min((x["sign_corr"] or 0) for x in per)
    meta = {"params": {**p.__dict__, "vectors": vecs}, "vectors": per, "checks": checks,
            "floor_normal_depth": normal, "gravity_up_imu": None if up_imu is None else np.asarray(up_imu, float).tolist(),
            "camera": desc, "limits": LIMITS, "version": __version__, "accel_lowpass_hz": fc,
            "summary": f"{len(per)} vectors, worst linearity {worst_lin:.3f}, worst sign corr {worst_sign:.2f}"
                       + "".join(f", {k} err {c['error_deg']:+.2f}°" for k, c in checks.items())}
    raw = {k: v for k, v in I.items()}
    raw = {f"imu_{k}": v for k, v in raw.items()}
    raw.update({f"swerve_{k}": T[k] for k in ("t_tick", "cmd_vx", "cmd_vy", "cmd_omega") if k in T})
    raw["swerve_base_vel"] = vel
    raw["windows"] = np.array([[ts, te] for _, ts, te in windows])
    return meta, raw


# -- pivot (moves and turns the robot) ---------------------------------------------------------------------------------

# The defaults keep the centre of mass's acceleration far under tipping: the description's mass (41 kg, centre of
# mass 0.62 m up, 0.085 m ahead of the base centre with the arms hanging; 0.155 m ahead and 0.68 m up with them at
# ready, 1 cm inside the front wheels' line) pivoting about a back wheel 0.30 m from it. Forward tipping, arms down:
# g x 0.08 / 0.62 = 1.2 m/s^2; the default peak angular acceleration 0.9 rad/s^2 gives ~0.27 m/s^2 there, half of it
# forward (~12 %). With the arms at ready the forward margin is ~0.15 m/s^2: run it with the arms down.
PIVOT_LIMITS = {"amplitude_max": 0.5, "frequency_min": 0.15, "frequency_max": 0.6, "omega_max": 0.8,
                "alpha_max": 1.2, "cycles_min": 3, "cycles_max": 20,
                "tilt_rate_abort_dps": 8.0, "tilt_window_s": 0.1, "heading_margin_deg": 10.0,
                "stream_stall_s": 0.5}
PIVOTS = ("RL", "RR")            # the back wheels, in turn


@dataclass
class PivotParams:
    amplitude: float = 0.25            # rad (the heading swings 0 .. 2A about the wheel)
    frequency: float = 0.3             # Hz
    cycles: int = 10                   # per pivot (the r error ~ in-band noise / alpha / sqrt(samples): only alpha,
                                       # capped by tipping, and the run's length help; ~5-9 mm a wheel at 10, estimated
                                       # from the yaw runs' filtered residual)
    align_s: float = 0.6               # wheels steered for the pivot (drives off) before each run
    settle_s: float = 1.0
    confirm: bool = False
    accel_lowpass_hz: Optional[float] = None    # None: 3 x frequency (the omega^2 term is at 2 f; the regressors are
                                                # filtered alike, so attenuation biases nothing: lower = less noise)

    def lowpass_hz(self) -> float:
        return float(self.accel_lowpass_hz or 3.0 * self.frequency)


def validate_pivot(p: PivotParams) -> None:
    L = PIVOT_LIMITS
    if not p.confirm:
        raise ValueError("this routine turns the robot about its back wheels: pass confirm=true (untethered, clear "
                         "space around it, arms down, e-stop at hand)")
    if not (0 < p.amplitude <= L["amplitude_max"]):
        raise ValueError(f"amplitude must be in (0, {L['amplitude_max']}] rad")
    if not (L["frequency_min"] <= p.frequency <= L["frequency_max"]):
        raise ValueError(f"frequency must be in [{L['frequency_min']}, {L['frequency_max']}] Hz")
    w = 2 * math.pi * p.frequency
    if p.amplitude * w > L["omega_max"]:
        raise ValueError(f"peak turn rate A·2πf = {p.amplitude * w:.2f} rad/s exceeds {L['omega_max']} rad/s")
    if p.amplitude * w * w > L["alpha_max"]:
        raise ValueError(f"peak angular acceleration A·(2πf)² = {p.amplitude * w * w:.2f} rad/s² exceeds "
                         f"{L['alpha_max']} rad/s² (tipping)")
    if not (L["cycles_min"] <= p.cycles <= L["cycles_max"]):
        raise ValueError(f"cycles must be in [{L['cycles_min']}, {L['cycles_max']}]")
    if not (0 < p.align_s <= 2.0 and 0 <= p.settle_s <= 3.0):
        raise ValueError("align_s must be in (0, 2] s and settle_s in [0, 3] s")


def pivot_points() -> dict:
    """The back wheels' contact points (base frame, m)."""
    by = {m.name: m for m in MODULES}
    return {n: [float(by[n].x), float(by[n].y)] for n in PIVOTS}


def run_pivot(cam, swerve, p: PivotParams, *, should_abort: Callable[[], Optional[str]] = lambda: None,
              progress: Callable[[str], None] = lambda m: None, clock=time.monotonic,
              sleep=time.sleep) -> tuple[dict, dict]:
    validate_pivot(p)
    st = swerve.state()
    if st.get("state") != "running":
        raise RuntimeError(f"swerve node is {st.get('state')!r}, not running")
    if (st.get("estop") or {}).get("latched"):
        raise RuntimeError("the swerve e-stop is latched")
    if (st.get("lease") or {}).get("held"):
        raise RuntimeError(f"the swerve lease is held by {st['lease'].get('holder')!r}")
    desc = cam.description()
    pts = pivot_points()
    stop = threading.Event()
    imu = _Recorder(cam.imu_rows, "t_sensor", stop, "rec-imu")
    tick = _Recorder(swerve.tick_rows, "t_tick", stop, "rec-swerve")
    imu.start()
    tick.start()
    L = PIVOT_LIMITS
    w = 2 * math.pi * p.frequency
    W = L["tilt_window_s"]
    windows = []                       # (pivot, t_start, t_end)
    mon = {"up": None, "bias": None, "heading": 0.0, "idx": 0, "t_last": None, "tail_t": np.zeros(0),
           "tail_r": np.zeros(0), "tilt_peak": 0.0, "marks": [], "lo": 0.0, "hi": 0.0}
    margin = L["heading_margin_deg"]

    def monitor() -> Optional[str]:
        """The heading (bias-corrected yaw rate about gravity, integrated) within the commanded swing ± margin; the
        tilt rate (the gyro across gravity, mean over W: a wheel lifting) under its limit."""
        rows = imu.rows
        while mon["idx"] < len(rows):
            r = rows[mon["idx"]]
            mon["idx"] += 1
            t = r["t_sensor"]
            if not len(t):
                continue
            g = np.column_stack([r["gx"], r["gy"], r["gz"]]) - mon["bias"]
            yaw = g @ mon["up"]
            tilt = np.linalg.norm(g - np.outer(yaw, mon["up"]), axis=1)
            prev = mon["t_last"] if mon["t_last"] is not None else t[0]
            dt = np.clip(np.diff(np.concatenate([[prev], t])), 0, 0.05)
            mon["heading"] += float(np.degrees(np.sum(yaw * dt)))
            mon["t_last"] = t[-1]
            tt, rr = np.concatenate([mon["tail_t"], t]), np.concatenate([mon["tail_r"], tilt])
            c = np.concatenate([[0.0], np.cumsum(rr)])
            i = np.arange(len(tt))
            lo = np.searchsorted(tt, tt - W, side="left")
            n0 = len(mon["tail_t"])
            keep = tt > tt[-1] - W
            mon["tail_t"], mon["tail_r"] = tt[keep], rr[keep]
            peak = float(np.degrees(np.max(((c[i + 1] - c[lo]) / (i + 1 - lo))[n0:])))
            mon["tilt_peak"] = max(mon["tilt_peak"], peak)
            if peak > L["tilt_rate_abort_dps"]:
                return f"tilt rate {peak:.1f}°/s (mean over {W * 1000:.0f} ms) > {L['tilt_rate_abort_dps']}°/s: a wheel lifting?"
        h = mon["heading"]
        if not (mon["lo"] - margin <= h <= mon["hi"] + margin):
            return f"heading {h:+.1f}° outside the commanded {mon['lo']:+.1f}..{mon['hi']:+.1f}° ± {margin:g}°"
        return None

    def mark(label: str):
        mon["marks"].append((clock(), label))
        progress(label)

    def recording() -> dict:
        raw = {f"imu_{k}": v for k, v in imu.table().items()}
        raw.update({f"swerve_{k}": v for k, v in tick.table().items()})
        raw["marks_t"] = np.array([m[0] for m in mon["marks"]], float)
        raw["marks"] = np.array([m[1] for m in mon["marks"]], str)
        for k in ("up", "bias"):
            if mon[k] is not None:
                raw[f"monitor_{k}_imu"] = np.asarray(mon[k], float)
        raw["monitor_limits"] = np.array(json.dumps(L))
        return raw

    class _Safety(Aborted):
        pass

    def check():
        r = should_abort()
        if r is not None:
            raise Aborted(r)
        now = clock()
        for rec, nm in ((imu, "camera IMU"), (tick, "swerve")):
            if rec.error:
                raise _Safety(f"{nm} stream failed: {rec.error}")
            if rec.last is None or now - rec.last > L["stream_stall_s"]:
                raise _Safety(f"{nm} stream stalled")
        r = monitor()
        if r is not None:
            raise _Safety(r)

    def hold(seconds: float, send):
        end = clock() + seconds
        while clock() < end:
            check()
            send()
            sleep(0.02)

    try:
        progress("waiting for the streams")
        t0 = clock()
        while (imu.last is None or tick.last is None) and clock() - t0 < 5.0:
            sleep(0.05)
        if imu.last is None or tick.last is None:
            raise RuntimeError("no data from " + ("the camera IMU" if imu.last is None else "the swerve node"))
        sleep(0.5)                                   # still: gravity and gyro-bias reference
        tab = imu.table()
        g = np.column_stack([tab["ax"], tab["ay"], tab["az"]]).mean(0)
        mon["up"] = g / np.linalg.norm(g)
        mon["bias"] = np.column_stack([tab["gx"], tab["gy"], tab["gz"]]).mean(0)
        if np.degrees(np.linalg.norm(mon["bias"])) > 2.0:
            raise RuntimeError(f"the robot is not still before the run: gyro reads "
                               f"{np.degrees(np.linalg.norm(mon['bias'])):.1f}°/s")
        mon["idx"] = len(imu.rows)
        swing = math.degrees(2 * p.amplitude)
        with swerve.control("description node: pivot calibration"):
            for i, name in enumerate(PIVOTS):
                cx, cy = pts[name]
                h0 = mon["heading"]
                mon["lo"], mon["hi"] = h0, h0
                mark(f"pivot {i + 1}/{len(PIVOTS)} about {name} ({cx:+.3f}, {cy:+.3f}): steering the wheels")
                hold(p.align_s, lambda: swerve.steer(cy, -cx, 1.0))
                hold(p.settle_s, lambda: swerve.twist(0.0, 0.0, 0.0))
                mark(f"pivot {i + 1}/{len(PIVOTS)} about {name}: {p.cycles} cycles at {p.frequency} Hz, "
                     f"heading 0..{swing:.0f}°")
                mon["hi"] = h0 + swing
                ts = clock()
                te = ts + p.cycles / p.frequency
                while (now := clock()) < te:
                    check()
                    om = p.amplitude * w * math.sin(w * (now - ts))
                    swerve.twist(om * cy, -om * cx, om)
                    sleep(0.02)
                hold(p.settle_s, lambda: swerve.twist(0.0, 0.0, 0.0))
                windows.append((name, ts, te))
                mark(f"pivot {i + 1}/{len(PIVOTS)} about {name}: done (heading {mon['heading'] - h0:+.1f}°, "
                     f"peak tilt rate {mon['tilt_peak']:.1f}°/s)")
        progress("solving")
    except Aborted as e:
        if isinstance(e, _Safety):
            try:
                swerve.estop(f"description node safety abort: {e}")
            except Exception:
                pass
            e2 = Aborted(f"safety abort (swerve e-stop latched): {e}")
        else:
            e2 = Aborted(str(e))
        stop.set()
        mark(f"aborted: {e}")
        e2.raw = recording()
        raise e2 from None
    finally:
        stop.set()
    return solve_pivot(imu.table(), tick.table(), windows, p, desc, mon["bias"], mon["up"])


def _skew(v: np.ndarray) -> np.ndarray:
    """(N, 3) -> (N, 3, 3) cross-product matrices."""
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], -1), np.stack([v[:, 2], z, -v[:, 0]], -1),
                     np.stack([-v[:, 1], v[:, 0], z], -1)], 1)


def fit_lever(t: np.ndarray, acc: np.ndarray, gyro: np.ndarray, t0: float, t1: float, fc: float,
              rate_hz: float = 1000.0) -> dict:
    """Least squares of ``a = b + w x (w x r) + alpha x r`` over ``t0..t1`` (IMU frame): r (the IMU from the rotation
    axis, the part across the axis: along it is unobservable) and b. Everything is first resampled onto a uniform
    grid (the filters work in samples: on batched, unevenly spaced stamps the derivative came out 12 % high); the
    gyro is smoothed (10 Hz) for alpha; every regressor and the accelerometer are then low-passed at ``fc`` alike
    (vibration out, the model exact)."""
    tu = np.arange(t[0], t[-1], 1.0 / rate_hz)
    acc = np.column_stack([np.interp(tu, t, acc[:, k]) for k in range(3)])
    gyro = np.column_stack([np.interp(tu, t, gyro[:, k]) for k in range(3)])
    t = tu
    sel = (t >= t0) & (t <= t1)
    gs = lowpass(gyro, t, 10.0)
    al = np.gradient(gs, t, axis=0)
    S = _skew(gs)
    M = np.einsum("nij,njk->nik", S, S) + _skew(al)         # a - b = M r (einsum: matmul warns spuriously on macOS)
    M_lp = lowpass(M.reshape(len(t), 9), t, fc).reshape(-1, 3, 3)[sel]
    A_lp = lowpass(acc, t, fc)[sel]
    n = len(A_lp)
    X = np.concatenate([M_lp, np.broadcast_to(np.eye(3), (n, 3, 3))], axis=2).reshape(3 * n, 6)
    sol, *_ = np.linalg.lstsq(X, A_lp.reshape(-1), rcond=None)
    r, b = sol[:3], sol[3:]
    res = A_lp.reshape(-1) - np.einsum("ij,j->i", X, sol)
    u = np.linalg.svd(gs[sel], full_matrices=False)[2][0]   # the rotation axis (principal direction of omega)
    r_across = r - (r @ u) * u
    signal = np.einsum("nij,j->ni", M_lp, r_across)
    return {"r_imu": r_across.tolist(), "axis_imu": u.tolist(), "b_imu": b.tolist(), "n": int(n),
            "residual_rms": float(np.sqrt(np.mean(res ** 2))),
            "signal_rms": float(np.sqrt(np.mean((signal ** 2).sum(1)))),
            "vibration_rms": float(np.sqrt(np.mean(((acc[sel] - lowpass(acc, t, fc)[sel]) ** 2).sum(1))))}


def solve_pivot(I: dict, T: dict, windows, p: PivotParams, desc: dict, bias: Optional[np.ndarray],
                up_imu: Optional[np.ndarray]) -> tuple[dict, dict]:
    """Fit each pivot's window (the first and last half cycle left out); returns (meta, raw). The IMU's position in
    the base needs the camera's rotation: the node composes it with the active ground and yaw calibrations
    (``pivot_xy``)."""
    half = 0.5 / p.frequency
    fc = p.lowpass_hz()
    order = np.argsort(I["t_sensor"], kind="stable")
    I = {k: np.asarray(v)[order] for k, v in I.items()}
    t = I["t_sensor"]
    acc = np.column_stack([I["ax"], I["ay"], I["az"]])
    gyro = np.column_stack([I["gx"], I["gy"], I["gz"]]) - (0 if bias is None else np.asarray(bias))
    pts = pivot_points()
    per = []
    for name, ts, te in windows:
        per.append({"pivot": name, "point_base": pts[name], "t_start": float(ts), "t_end": float(te),
                    **fit_lever(t, acc, gyro, ts + half, te - half, fc)})
    imu = (desc.get("frames") or {}).get("imu") or {}
    meta = {"params": dict(p.__dict__), "pivots": per, "accel_lowpass_hz": fc, "limits": PIVOT_LIMITS,
            "imu_in_depth": {"rotation": imu.get("rotation", np.eye(3).tolist()),
                             "translation": imu.get("translation", [0.0, 0.0, 0.0])},
            "gravity_up_imu": None if up_imu is None else np.asarray(up_imu, float).tolist(),
            "camera": desc, "version": __version__,
            "summary": ", ".join(f"{x['pivot']}: |r| {np.linalg.norm(x['r_imu']):.3f} m, residual "
                                 f"{x['residual_rms']:.3f} / signal {x['signal_rms']:.3f} m/s²" for x in per)}
    raw = {f"imu_{k}": v for k, v in I.items()}
    raw.update({f"swerve_{k}": T[k] for k in ("t_tick", "cmd_vx", "cmd_vy", "cmd_omega") if k in T})
    raw["windows"] = np.array([[ts, te] for _, ts, te in windows])
    raw["window_pivots"] = np.array([n for n, _, _ in windows], str)
    if bias is not None:
        raw["gyro_bias_imu"] = np.asarray(bias, float)
    return meta, raw


def pivot_xy(meta: dict, R_base_depth: np.ndarray) -> dict:
    """The camera's x, y in the base from a pivot record and the camera's rotation (base <- depth_optical).

    Two pivots: triangulated from the bearings alone, the rays from each wheel along its r (in the base) intersected;
    the measured distances |r| drop out (on the robot they came out 4-5 % long, chassis roll or the gyro's scale: two
    c + R r estimates disagreed by 16 mm, the bearings agree). One pivot: c + R r. depth_optical is the IMU minus its
    offset in the camera. Diagnostics: each wheel's c + R r estimate, the implied scale (triangulated / measured
    distance) per wheel, and the measured wheel-to-wheel vector r_0 - r_1 against the known one (its direction checks
    the yaw calibration; a uniform scale leaves it)."""
    R_di = np.asarray(meta["imu_in_depth"]["rotation"], float)
    t_di = np.asarray(meta["imu_in_depth"]["translation"], float)
    R = R_base_depth @ R_di                                        # base <- imu
    off = (R_base_depth @ t_di)[:2]
    c = [np.asarray(x["point_base"], float) for x in meta["pivots"]]
    rb = [(R @ np.asarray(x["r_imu"], float))[:2] for x in meta["pivots"]]
    est = [ci + ri - off for ci, ri in zip(c, rb)]
    r3 = lambda v: [round(float(x), 5) for x in v]
    out = {"xy": r3(np.mean(est, axis=0)), "estimates": [r3(e) for e in est]}
    if len(est) != 2:
        return out
    u = [r / np.linalg.norm(r) for r in rb]
    out["ray_angle_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(u[0] @ u[1]))))), 2)
    try:
        dist = np.linalg.solve(np.column_stack([u[0], -u[1]]), c[1] - c[0])     # c0 + d0 u0 = c1 + d1 u1
        out["xy"] = r3(c[0] + dist[0] * u[0] - off)
        out["distances_m"] = r3(dist)
        out["scale"] = [round(float(d / np.linalg.norm(r)), 4) for d, r in zip(dist, rb)]
    except np.linalg.LinAlgError:
        out["distances_m"] = None                                  # parallel bearings: the mean of the estimates
    out["spread_m"] = round(float(np.linalg.norm(est[0] - est[1])), 5)
    d_known, d_meas = c[1] - c[0], rb[0] - rb[1]                   # r_i = imu - c_i: r0 - r1 = c1 - c0
    out["wheel_vector_length_error_m"] = round(float(np.linalg.norm(d_meas) - np.linalg.norm(d_known)), 5)
    ang = math.degrees(math.atan2(d_meas[1], d_meas[0]) - math.atan2(d_known[1], d_known[0]))
    out["wheel_vector_angle_error_deg"] = round((ang + 180.0) % 360.0 - 180.0, 3)
    return out
