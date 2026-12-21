"""ME450 paired gyro + accelerometer stream. See docs/lidar_imu.md for SDK references."""

import math
import socket
import struct
import threading
import time
from contextlib import ExitStack, contextmanager

import numpy as np

from .me450_udp import DeviceRejected, command

RATES = (25, 50, 100, 200)
HEADER = struct.Struct(">6sHBBHHBQBIBHHH5x")
MAGIC = bytes.fromhex("4d5302f4eb90")
# OBSingleIMUParams packed prefix, followed by the row-major 4x4 IMU-to-LiDAR transform.
CALIBRATION = struct.Struct("<12sHH9d9d27d24d34d1d16d")


class Unavailable(Exception):
    """IMU unavailable with control framing intact."""


def parse_calibration(payload):
    if len(payload) != CALIBRATION.size:
        return None
    transform = np.array(CALIBRATION.unpack(payload)[-16:]).reshape(4, 4)
    r = transform[:3, :3]
    t_mm = transform[:3, 3]
    if (
        not np.isfinite(transform).all()
        or np.max(np.abs(r)) > 1.001
        or np.max(np.abs(t_mm)) > 200
        or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-3)
        or np.allclose(transform, np.eye(4))
    ):
        return None
    return dict(frame="lidar", rotation=r.tolist(), translation_m=(t_mm / 1000).tolist(), source="ME450 0x0224")


def _metric_accel(firmware):
    version = firmware.removeprefix("V")
    if version not in {"1.0.0.6", "1.0.0.7"}:
        raise Unavailable(f"Unsupported ME450 IMU firmware {firmware!r}")
    return version == "1.0.0.7"


def decode(packet, firmware, rate_hz, host_time_ns, host_monotonic_ns):
    if len(packet) != 68 or packet[-4:] != b"\xfe" * 4:
        raise ValueError("Bad IMU size or tail")
    magic, size, model, _, _, frame, fmt, stamp, sync, _, _, _, _, temperature = HEADER.unpack_from(packet)
    if magic != MAGIC or model != 1 or size != 68 or fmt != 0:
        raise ValueError("Bad ME450 IMU header")
    values = struct.unpack_from("<6f", packet, HEADER.size)
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite IMU sample")
    gyro, accel = list(values[:3]), list(values[3:])
    # Both supported versions send degrees/s on this unit. The SDK's 1.0.0.7
    # gyro exception disagrees with two measured turns (docs/lidar_imu.md).
    gyro = [math.radians(x) for x in gyro]
    if not _metric_accel(firmware):
        accel = [x * 9.80665 for x in accel]
    return dict(
        host_time_ns=host_time_ns,
        host_monotonic_ns=host_monotonic_ns,
        device_time_ns_raw=stamp,
        sync_mode=sync,
        frame_index=frame,
        accel_m_s2=accel,
        gyro_rad_s=gyro,
        temperature_c=temperature * 0.01,
        firmware=firmware,
        rate_hz=rate_hz,
    )


def _read(udp, peer, stop, done, publish, report, firmware, rate_hz):
    last = time.monotonic()
    warned = False
    detail = "waiting for first sample"
    while not (done.is_set() or stop.is_set()):
        if not warned and time.monotonic() - last > 2:
            report(f"No valid IMU packet for two seconds ({detail})")
            warned = True
        try:
            packet, addr = udp.recvfrom(2048)
        except socket.timeout:
            continue
        except OSError as exc:
            if not done.is_set():
                report(f"IMU receive error: {exc}")
            return
        wall, mono = time.time_ns(), time.monotonic_ns()
        if addr[0] != peer:
            continue
        try:
            sample = decode(packet, firmware, rate_hz, wall, mono)
        except ValueError as exc:
            detail = f"{exc}, {len(packet)} bytes, {packet[:15].hex()}"
            continue
        if done.is_set() or stop.is_set():
            return
        try:
            publish(sample)
        except Exception as exc:
            report(f"IMU publish error: {exc}")
            return
        last, warned, detail = time.monotonic(), False, "stream stalled"


def _setup(tcp, resources, rate_hz, calibration):
    firmware = command(tcp, 0x20B).rstrip(b"\0").decode("ascii", errors="replace")
    metric_accel = _metric_accel(firmware)
    limits = command(tcp, 0x223)
    if len(limits) != 4:
        raise Unavailable("Invalid IMU full-scale reply")
    accel, gyro = struct.unpack(">HH", limits)
    if accel not in (2, 3, 4, 6, 8, 12, 16, 24) or gyro not in (16, 31, 62, 125, 250, 400, 500, 800, 1000, 2000):
        raise Unavailable(f"Unsupported IMU full-scale values {accel}, {gyro}")
    if metric_accel and calibration is not None:
        try:
            transform = parse_calibration(command(tcp, 0x224))
        except DeviceRejected:
            transform = None
        if transform is not None:
            calibration(transform)
    peer = tcp.getpeername()[0]
    try:
        udp = resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        udp.bind((tcp.getsockname()[0], 0))
        udp.settimeout(0.1)
    except OSError as exc:
        raise Unavailable(f"IMU UDP socket unavailable: {exc}") from exc
    command(tcp, 0x113, bytes(4))
    command(tcp, 0x112, struct.pack(">I", udp.getsockname()[1]))
    command(tcp, 0x113, struct.pack(">I", rate_hz))
    return udp, peer, firmware


@contextmanager
def receiver(tcp, stop, publish, report, *, rate_hz=100, calibration=None):
    """Use the owner's already verified control socket. The UDP worker never touches TCP."""
    if type(rate_hz) is not int or rate_hz not in RATES:
        raise ValueError(f"IMU rate must be one of {RATES}")
    if stop.is_set():
        yield
        return
    with ExitStack() as resources:
        try:
            udp, peer, firmware = _setup(tcp, resources, rate_hz, calibration)
        except (DeviceRejected, Unavailable) as exc:
            resources.close()
            report(f"IMU unavailable: {exc}")
            yield
            return
        except (OSError, EOFError, ValueError):
            # A partial or corrupt control response invalidates this session.
            tcp.close()
            raise
        done = threading.Event()
        worker = threading.Thread(
            target=_read,
            args=(udp, peer, stop, done, publish, report, firmware, rate_hz),
            daemon=True,
            name="me450-imu",
        )
        try:
            worker.start()
            yield
        finally:
            done.set()
            if worker.ident is not None:
                worker.join(timeout=1)
            if tcp.fileno() >= 0:
                try:
                    command(tcp, 0x113, bytes(4))
                except DeviceRejected as exc:
                    report(f"IMU stop rejected: {exc}")
                except (OSError, EOFError, ValueError) as exc:
                    tcp.close()
                    report(f"IMU stop unconfirmed: {exc}")
