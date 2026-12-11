"""The remote node's device side (docs/remote_node.md): one owner thread for one BLE HID remote (the AtomRemote: an
M5Stack Atom Matrix with tools/atom_remote firmware). Prototype.

The remote is a HID gamepad: one button and its orientation (input report 1: the quaternion w, x, y, z as the axes X, Y,
Z, Rx, x 32767, body = its IMU's frame, world z up; and on Ry the last output sequence number it applied), and a
25-pixel LED matrix it draws from a 4-byte output report (report 2, little-endian: bits 26-31 a sequence number
1..63; bit 25 the mode: 1 = status, bits 0-1 the border and bits 4-6 the interior; 0 = pixels, bits 0-24 a mask, bit
i = pixel i, row-major from the top-left). The node numbers every write and times its echo: the latency from the
write to the matrix showing it, and how many writes are in flight.

The display (docs/remote_node.md "The LEDs"; the firmware draws the link states itself): in **status** mode (the
default) the node writes on events only: the border green while it holds the remote, the interior white when a press
is acknowledged (and auto-drive is off, or its outcome is not known yet), green while driving, a red X when the drive
was refused or dropped, off when released. Every press is answered with a write (the firmware takes a press without
one as no node). On a clean shutdown the node writes "no node" (the firmware's blue border). **pixels** mode is the
debug grid (the page's pixels and the press echo dot).
The orientation is reported raw (the filter's own yaw: no magnetometer, so no absolute origin). The button is also
the clutch (clutch.py): it engages at the report the press came in, with that report's orientation, and releases on
release and on a link loss; the state carries the base command it would give (None while disengaged). The
thread finds it by name in sysfs, **grabs its input device** (EVIOCGRAB: no other reader, the desktop included, gets
its events), reads key events, and writes the grid through its hidraw node. A link loss is one event: the input
device disappears (ENODEV); the thread then looks for it again every POLL_S until it is back (bonded: it reconnects
by itself).

The pixels mode: the API sets or toggles pixels; with ``echo`` on, every press moves a single dot one pixel on
(row-major, wrapping), so a skipped press or a late reply shows on the device at once.
"""
from __future__ import annotations

import errno
import math
import fcntl
import glob
import os
import select
import struct
import threading
import time
from collections import deque
from typing import Callable, Optional

from ..common.hub import RowHub
from .clutch import Clutch
from ..common.server import EventLog

DEVICE_NAME = "AtomRemote"
FIRMWARE = 5                               # tools/atom_remote/main.py FW_VERSION this node speaks (the LED protocol)
PIXELS = 25
OUT_REPORT = 2
EVENT = struct.Struct("llHHi")             # struct input_event: timeval, type, code, value
EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
ABS_QUAT = (0, 1, 2, 3)                    # ABS_X, Y, Z, RX: w, x, y, z
ABS_ECHO = 4                               # ABS_RY: the last output sequence number applied
EVIOCGRAB = 0x40044590
EVIOCGABS = 0x80184540                     # + axis: struct input_absinfo (6 x int32)
EVIOCSABS = 0x401845C0
SEQ_MOD = 64                               # 6-bit sequence numbers 1..63 (0: none yet)
STATUS = 1 << 25                           # the output word's mode bit: status (else pixels)
BORDER_NODE = 1                            # the border: 0 no node (the firmware's blue), 1 the node holds it (green)
INNER = {"off": 0, "ack": 1, "driving": 2, "refused": 3}   # the interior: off, white, green, a red X
OUTCOME_INNER = {None: "ack", "starting": "ack", "driving": "driving", "refused": "refused", "dropped": "refused"}
LAT_KEPT = 50
POLL_S = 0.5                               # looking for the remote while it is away
KEYS_KEPT = 40
BTN = 304                                  # BTN_SOUTH: the remote's button (its report's bit 0)
PRESS_GRACE_S = 0.5                        # a press this soon after a (re)connect is the button held through it
EVIOCGKEY = 0x80604518                     # _IOR('E', 0x18, 96 bytes): the key state bitmap


def find_device(name: str = DEVICE_NAME, sys_root: str = "/sys", dev_root: str = "/dev") -> Optional[dict]:
    """The remote's input event node, hidraw node and Bluetooth address (sysfs), or None while it is away."""
    ev = hr = uniq = fw = None
    for d in glob.glob(f"{sys_root}/class/input/event*"):
        try:
            if open(f"{d}/device/name").read().strip() == name:
                ev = f"{dev_root}/input/{os.path.basename(d)}"
                uniq = open(f"{d}/device/uniq").read().strip() or None
                try:                                     # the firmware's PnP version (BlueZ -> the input id)
                    fw = int(open(f"{d}/device/id/version").read().strip(), 16)
                except (OSError, ValueError):
                    fw = None
        except OSError:
            pass
    for d in glob.glob(f"{sys_root}/class/hidraw/hidraw*"):
        try:
            if f"HID_NAME={name}" in open(f"{d}/device/uevent").read():
                hr = f"{dev_root}/{os.path.basename(d)}"
        except OSError:
            pass
    return {"event": ev, "hidraw": hr, "address": uniq, "firmware": fw} if ev else None


def grab(fd: int) -> None:
    fcntl.ioctl(fd, EVIOCGRAB, 1)


def out_report(word: int, seq: int = 0) -> bytes:
    """Report 2: ``word`` (a pixel mask, or STATUS | border | interior << 4) with the sequence number."""
    return bytes([OUT_REPORT]) + struct.pack("<I", (word & ((1 << 26) - 1)) | ((seq & 0x3F) << 26))


def status_word(border: int, interior: str) -> int:
    return STATUS | border | (INNER[interior] << 4)


def no_fuzz(fd: int) -> None:
    """The kernel smooths joystick axes (fuzz: changes under ~range/256 dropped or averaged): off for the quaternion."""
    for code in ABS_QUAT + (ABS_ECHO,):
        try:
            buf = bytearray(24)
            fcntl.ioctl(fd, EVIOCGABS + code, buf)
            v = list(struct.unpack("6i", buf))
            v[3] = v[4] = 0                                  # fuzz, flat
            fcntl.ioctl(fd, EVIOCSABS + code, struct.pack("6i", *v))
        except OSError:
            pass


def read_state(fd: int) -> tuple:
    """The device's current quaternion (w, x, y, z as the axes' values) and whether the button is down, from the
    kernel (evdev only reports changes: a remote connected before this node opened it, lying still, sends none).
    (None, None) when they cannot be read."""
    try:
        q = []
        for code in ABS_QUAT:
            buf = bytearray(24)
            fcntl.ioctl(fd, EVIOCGABS + code, buf)
            q.append(struct.unpack("6i", buf)[0])
        keys = bytearray(96)
        fcntl.ioctl(fd, EVIOCGKEY, keys)
        return q, bool(keys[BTN // 8] >> (BTN % 8) & 1)
    except OSError:
        return None, None


def live_firmware(address: Optional[str], run=None) -> Optional[int]:
    """The remote's FW_VERSION read now from its PnP ID characteristic (0x2A50) over BlueZ's D-Bus. The kernel's
    input id/version comes from BlueZ's stored DeviceID, which a reflash does not update: this is the live one.
    None when it cannot be read (no BlueZ, not resolved yet)."""
    import subprocess
    if not address:
        return None
    run = run or (lambda argv: subprocess.run(argv, capture_output=True, text=True, timeout=3).stdout)
    dev = "/org/bluez/hci0/dev_" + address.upper().replace(":", "_")
    try:
        for line in run(["busctl", "--system", "tree", "--list", "org.bluez"]).split():
            if not line.startswith(dev + "/service") or "/char" not in line or "/desc" in line:
                continue
            uuid = run(["busctl", "--system", "get-property", "org.bluez", line, "org.bluez.GattCharacteristic1",
                        "UUID"])
            if "00002a50-" not in uuid:
                continue
            out = run(["busctl", "--system", "call", "org.bluez", line, "org.bluez.GattCharacteristic1",
                       "ReadValue", "a{sv}", "0"]).split()       # ay 7 <src> <vid lo hi> <pid lo hi> <ver lo hi>
            b = [int(x) for x in out[2:]]
            return b[5] | (b[6] << 8) if out[:2] == ["ay", "7"] and len(b) == 7 else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return None


def orientation(q) -> dict:
    """Roll, pitch, yaw (ZYX) and the gravity direction in the remote's body frame, from a quaternion body -> world."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    g = (-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y)))   # R^T (0, 0, -1): down, in the body
    return {"roll": roll, "pitch": pitch, "yaw": yaw, "gravity": g}


class RemoteNode:
    def __init__(self, name: str = "remote", device: str = DEVICE_NAME,
                 find: Callable[[str], Optional[dict]] = find_device, grab: Callable[[int], None] = grab,
                 setup: Callable[[int], None] = no_fuzz, read: Callable[[int], tuple] = read_state,
                 clock: Callable[[], float] = time.monotonic, drive=None, press_grace: float = PRESS_GRACE_S,
                 firmware: Callable[[Optional[str]], Optional[int]] = live_firmware):
        self.name, self.device_name = name, device
        self._find, self._grab, self._setup, self._read, self.clock = find, grab, setup, read, clock
        self._seen: set = set()                 # this session's quaternion axes known (read, or reported)
        self._need_release = False              # a press held through a (re)connect: ignored until released
        self.press_grace = press_grace
        self._live_fw = firmware
        self.drive = drive                      # drive.Drive (auto-drive) or None: told every clutch change
        self.hub = RowHub(1)                                    # state changes only
        self.events = EventLog(50, on_add=self.hub.state_changed)
        self.keys: deque = deque(maxlen=KEYS_KEPT)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake_r, self._wake_w = os.pipe()
        self._thread: Optional[threading.Thread] = None
        self.dev: Optional[dict] = None
        self.writable = False
        self.since: Optional[float] = None
        self.error: Optional[str] = None
        self.connects = self.losses = 0
        self.last_loss: Optional[float] = None
        self.pressed = False
        self.presses = self.releases = 0
        self.mask = 0
        self.cursor = -1
        self.echo = True
        self.display = "status"                 # status (the remote's UI) | pixels (debug)
        self.dirty = False
        self.last_word: Optional[int] = None
        self.writes = self.write_errors = 0
        self.last_write: Optional[float] = None
        self.quat = [32767, 0, 0, 0]
        self.quat_updates = 0
        self.clutch = Clutch()
        self._engage = False                    # a press seen; engage at its report's EV_SYN
        self.seq = 0                                            # the last sequence number written
        self.sent: dict = {}                                    # seq -> write time, until echoed
        self.echo_seq = 0
        self.latencies: deque = deque(maxlen=LAT_KEPT)          # ms, write -> echo
        self.backlog_max = 0

    # -- lifecycle ---------------------------------------------------------------------------------

    def start(self) -> None:
        if self.drive is not None:
            self.drive.on_change = self._wake     # a drive outcome: the owner thread redraws (one write if it changed)
            self.drive.start()
        self._thread = threading.Thread(target=self._run, name="remote-device", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self.drive is not None:
            self.drive.close()                  # ends a drive in progress (disable, release)

    def _wake(self) -> None:
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass

    # -- API side (any thread) ----------------------------------------------------------------------

    def set_grid(self, mask: Optional[int] = None, toggle: Optional[int] = None, clear: bool = False,
                 echo: Optional[bool] = None, display: Optional[str] = None) -> dict:
        """Set the whole mask, toggle one pixel, clear, and/or switch echo (each: the pixels mode); or ``display``
        status | pixels. The owner thread writes it."""
        if display is not None and display not in ("status", "pixels"):
            raise ValueError("display: status or pixels")
        if toggle is not None and not 0 <= toggle < PIXELS:
            raise ValueError(f"toggle: a pixel 0..{PIXELS - 1}")
        if mask is not None and not 0 <= mask < (1 << PIXELS):
            raise ValueError(f"mask: 0..{(1 << PIXELS) - 1} (25 bits)")
        with self._lock:
            if clear:
                self.mask = 0
            if mask is not None:
                self.mask = mask
            if toggle is not None:
                self.mask ^= 1 << toggle
            if echo is not None:
                self.echo = bool(echo)
            if clear or mask is not None or toggle is not None or echo is not None:
                self.display = "pixels"
            if display is not None:
                self.display = display
            self.dirty = True
        self._wake()
        self.hub.state_changed()
        return self.state()

    def state(self) -> dict:
        now = self.clock()
        with self._lock:
            up = self.dev is not None
            st = ("connected" if up else f"waiting for {self.device_name}") if not self._stop.is_set() else "stopped"
            return {
                "state": st, "error": self.error,
                "device": None if not up else {"name": self.device_name, **self.dev, "writable": self.writable,
                                                "firmware_expected": FIRMWARE, "firmware_ok": self.firmware_ok(),
                                                "since_s": round(now - self.since, 1) if self.since else None},
                "link": {"connected": up, "connects": self.connects, "losses": self.losses,
                         "last_loss_ago_s": round(now - self.last_loss, 1) if self.last_loss else None},
                "button": {"pressed": self.pressed, "presses": self.presses, "releases": self.releases},
                "grid": {"display": self.display, "status": {"border": "node", "interior": self._interior_locked()},
                         "mask": self.mask, "pixels": [(self.mask >> i) & 1 for i in range(PIXELS)],
                         "cursor": self.cursor, "echo": self.echo, "writes": self.writes,
                         "write_errors": self.write_errors,
                         "last_write_ago_s": round(now - self.last_write, 2) if self.last_write else None},
                "orientation": self._orientation(),
                "drive": None if self.drive is None else self.drive.doc(),
                "clutch": {"engaged": self.clutch.engaged,
                           "command": self.clutch.command([v / 32767.0 for v in self.quat], self._follow_yaw())},
                "latency": {"last_ms": self.latencies[-1] if self.latencies else None,
                            "p50_ms": _pct(self.latencies, 50), "p95_ms": _pct(self.latencies, 95),
                            "max_ms": max(self.latencies) if self.latencies else None, "n": len(self.latencies),
                            "in_flight": len(self.sent), "in_flight_max": self.backlog_max,
                            "echo_seq": self.echo_seq, "seq": self.seq},
                "keys": list(self.keys), "events": self.events.list(), "t": now}

    def _follow_yaw(self) -> bool:
        """The tilt's frame: turned with the yaw in the yaw angle mode, the engagement's in rate mode (clutch.py)."""
        d = self.drive
        return d is None or getattr(d.cfg, "yaw_mode", "angle") == "angle"

    def firmware_ok(self) -> bool:
        d = self.dev
        return d is not None and d.get("firmware") == FIRMWARE

    def _tell_drive(self) -> None:
        if self.drive is None:
            return
        with self._lock:
            # another firmware: never a command (its LED protocol and press acknowledgement are not this node's)
            # another firmware, or no LED writes (the remote would show "no node" while driving): never a command
            cmd = (self.clutch.command([v / 32767.0 for v in self.quat], self._follow_yaw())
                   if self.firmware_ok() and self.writable else None)
            press = self.presses
        self.drive.update(cmd, press)

    def _orientation(self) -> dict:
        o = orientation([v / 32767.0 for v in self.quat])
        return {"quaternion": [round(v / 32767.0, 5) for v in self.quat], "roll": round(o["roll"], 4),
                "pitch": round(o["pitch"], 4), "yaw": round(o["yaw"], 4),
                "gravity": [round(v, 4) for v in o["gravity"]], "updates": self.quat_updates}

    # -- owner thread -------------------------------------------------------------------------------

    def _run(self) -> None:
        self.events.add(f"looking for {self.device_name}")
        while not self._stop.is_set():
            dev = self._find(self.device_name)
            if dev is None:
                self._stop.wait(POLL_S)
                continue
            try:
                self._session(dev)
            except Exception as e:  # noqa: BLE001 - keep looking; the page shows it
                with self._lock:
                    self.error = f"{type(e).__name__}: {e}"
                self.events.add(f"session error: {self.error}", "error")
                self._stop.wait(POLL_S)

    def _session(self, dev: dict) -> None:
        ev = os.open(dev["event"], os.O_RDONLY | os.O_NONBLOCK)
        hr = None
        try:
            self._grab(ev)
            self._setup(ev)
            try:
                hr = os.open(dev["hidraw"], os.O_WRONLY) if dev.get("hidraw") else None
            except OSError as e:
                self.events.add(f"{dev['hidraw']}: {e.strerror}: input only (no LED writes)", "warn")
            q0, held = self._read(ev)
            live = self._live_fw(dev.get("address"))      # the remote's own (the kernel's may be BlueZ's cache)
            if live is not None:
                dev = {**dev, "firmware": live}
            with self._lock:
                self.dev, self.writable, self.since, self.error = dict(dev), hr is not None, self.clock(), None
                self.connects += 1
                self.pressed, self._engage = False, False
                self.clutch.release()
                if q0 is not None and any(q0):
                    self.quat, self._seen = list(q0), set(ABS_QUAT)
                else:
                    self._seen = set()          # unknown until the remote reports every axis
                self._need_release = bool(held)
                self.sent.clear()
                self.dirty = True                                   # the grid as the node has it
            self.events.add(f"connected: {dev['event']} (grabbed)" + (f" + {dev['hidraw']}" if hr is not None else "")
                            + (f", {dev['address']}" if dev.get("address") else "")
                            + f", firmware v{dev.get('firmware')}")
            if dev.get("firmware") != FIRMWARE:
                self.events.add(f"FIRMWARE v{dev.get('firmware')}, this node speaks v{FIRMWARE}: no driving "
                                "(tools/atom_remote: python mp.py deploy)", "error")
            while not self._stop.is_set():
                self._flush(hr)
                r, _, _ = select.select([ev, self._wake_r], [], [], 1.0)
                if self._wake_r in r:
                    os.read(self._wake_r, 4096)
                if ev in r:
                    data = os.read(ev, EVENT.size * 64)
                    if not data:                                # end of file: gone (a device says ENODEV)
                        raise OSError(errno.ENODEV, "end of file")
                    self._keys(data, hr)
        except OSError as e:
            if e.errno not in (errno.ENODEV, errno.EIO, errno.ENOENT):
                raise
            with self._lock:
                self.dev, self.writable, self.pressed = None, False, False
                self.clutch.release()                   # a lost link never holds the clutch
                self._engage = False
                self.losses += 1
                self.last_loss = self.clock()
            self.events.add("LINK LOST (the remote's device is gone)", "warn")
        finally:
            if self._stop.is_set() and hr is not None:
                try:
                    self._flush(hr, word=status_word(0, "off"))    # a clean shutdown: no node (the blue border)
                except OSError:
                    pass
            for fd in (ev, hr):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            with self._lock:
                self.dev, self.writable = None, False
                self.clutch.release()
                self._engage = False
            self._tell_drive()                          # a lost link is a release
            self.hub.state_changed()

    def _keys(self, data: bytes, hr: Optional[int]) -> None:
        now, wall = self.clock(), time.time()
        moved = engaged = released = ignored = unknown = False
        for i in range(0, len(data) - EVENT.size + 1, EVENT.size):
            sec, usec, typ, code, value = EVENT.unpack(data[i:i + EVENT.size])
            if typ == EV_ABS:
                with self._lock:
                    if code in ABS_QUAT:
                        self.quat[code] = value
                        self._seen.add(code)
                        moved = True
                    elif code == ABS_ECHO:
                        self._echo(value, now)
                continue
            if typ == EV_SYN:
                with self._lock:
                    if self._engage:                    # the press's own report is complete: its orientation
                        self._engage = False
                        if self._seen >= set(ABS_QUAT):
                            self.clutch.engage([v / 32767.0 for v in self.quat])
                            engaged = True
                        else:                           # no orientation yet: never against a placeholder
                            unknown = True
                continue
            if typ != EV_KEY:
                continue
            with self._lock:
                prev = self.keys[-1]["t"] if self.keys else None
                self.keys.append({"t": now, "wall": wall, "code": code, "value": value,
                                  "dt_ms": round((now - prev) * 1e3, 1) if prev is not None else None})
                if value == 1 and code == BTN and (self._need_release or now - (self.since or now) < self.press_grace):
                    self._need_release = True           # held through the (re)connect: not a press
                    self.dirty = True                   # answered all the same (a red X: release first)
                    ignored = True
                elif value == 0 and self._need_release:
                    self._need_release = False          # released: the next press is a press
                    self.dirty = True
                elif value == 1:
                    self.pressed = True
                    self.presses += 1
                    self._engage = True
                    self.dirty = True                   # every press is answered (the firmware's ack)
                    if self.echo and self.display == "pixels":
                        self.cursor = (self.cursor + 1) % PIXELS
                        self.mask = 1 << self.cursor
                        self.dirty = True
                elif value == 0:
                    self.pressed = False
                    self.releases += 1
                    self._engage = False
                    if self.clutch.engaged:
                        self.clutch.release()
                        released = True
            self._flush(hr)            # per press: bunched presses still light every pixel in turn (no fake skips)
        if moved:
            with self._lock:
                self.quat_updates += 1
        self._tell_drive()
        if ignored:
            self.events.add("press ignored: the button was held through the (re)connect; release, then press", "warn")
        if unknown:
            self.events.add("press not engaged: the orientation is not known yet (move the remote, press again)",
                            "warn")
        if engaged:
            self.events.add("clutch engaged")
        if released:
            self.events.add("clutch released")
        self.hub.state_changed()

    def _echo(self, seq: int, now: float) -> None:
        """The remote applied write ``seq`` (lock held): its latency; every earlier write in flight is done too."""
        self.echo_seq = seq
        t = self.sent.pop(seq, None)
        if t is not None:
            self.latencies.append(round((now - t) * 1e3, 1))
        for s_ in [k for k in self.sent if (seq - k) % SEQ_MOD < SEQ_MOD // 2]:
            del self.sent[s_]                                   # superseded: applied before or never echoed alone

    def _interior_locked(self) -> str:
        """The status interior: off released; while pressed, the drive's outcome for this press (ack: none yet, or
        auto-drive off)."""
        if self._need_release:
            return "refused"                    # held through a reconnect: release first
        if not self.pressed:
            return "off"
        if self.drive is not None and self.drive.cfg.auto_drive and (
                not self.firmware_ok() or not (self.clutch.engaged or self._engage)):
            return "refused"                    # another firmware, or no orientation to engage against
        d = self.drive
        if d is None or not d.cfg.auto_drive:
            return "ack"
        return OUTCOME_INNER.get(d.press_outcome(self.presses), "ack")

    def _word_locked(self) -> int:
        if self.display == "pixels":
            return self.mask
        return status_word(BORDER_NODE, self._interior_locked())

    def _flush(self, hr: Optional[int], word: Optional[int] = None) -> None:
        """Write the display if it changed, or was marked dirty (a press, a reconnect) (owner thread only).
        ``word``: write this one regardless (the shutdown's "no node")."""
        with self._lock:
            if hr is None:
                return
            if word is None:
                word = self._word_locked()
                if not self.dirty and word == self.last_word:
                    return
            self.dirty, self.last_word = False, word
            self.seq = self.seq % (SEQ_MOD - 1) + 1             # 1..63
            seq = self.seq
        try:
            os.write(hr, out_report(word, seq))
            with self._lock:
                self.writes += 1
                self.last_write = self.clock()
                self.sent[seq] = self.last_write
                self.backlog_max = max(self.backlog_max, len(self.sent))
        except OSError as e:
            with self._lock:
                self.write_errors += 1
            if e.errno in (errno.ENODEV, errno.EIO):
                raise
            self.events.add(f"LED write failed: {e.strerror}", "warn")


def _pct(vals, p: float) -> Optional[float]:
    if not vals:
        return None
    v = sorted(vals)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]
