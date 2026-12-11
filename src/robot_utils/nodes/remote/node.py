"""The remote node's device side (docs/remote_node.md): one owner thread for one BLE HID remote (the AtomRemote: an
M5Stack Atom Matrix with tools/atom_remote firmware). Prototype.

The remote is a HID gamepad with one button (input report 1) and a 25-pixel LED grid it lights from a 4-byte output
report (report 2: a 25-bit mask, little-endian, bit i = pixel i, row-major from the top-left; one fixed colour). The
thread finds it by name in sysfs, **grabs its input device** (EVIOCGRAB: no other reader, the desktop included, gets
its events), reads key events, and writes the grid through its hidraw node. A link loss is one event: the input
device disappears (ENODEV); the thread then looks for it again every POLL_S until it is back (bonded: it reconnects
by itself).

The grid: the API sets or toggles pixels; with ``echo`` on, every press moves a single dot one pixel on (row-major,
wrapping), so a skipped press or a late reply shows on the device at once.
"""
from __future__ import annotations

import errno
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
from ..common.server import EventLog

DEVICE_NAME = "AtomRemote"
PIXELS = 25
OUT_REPORT = 2
EVENT = struct.Struct("llHHi")             # struct input_event: timeval, type, code, value
EV_KEY = 1
EVIOCGRAB = 0x40044590
POLL_S = 0.5                               # looking for the remote while it is away
KEYS_KEPT = 40


def find_device(name: str = DEVICE_NAME, sys_root: str = "/sys", dev_root: str = "/dev") -> Optional[dict]:
    """The remote's input event node, hidraw node and Bluetooth address (sysfs), or None while it is away."""
    ev = hr = uniq = None
    for d in glob.glob(f"{sys_root}/class/input/event*"):
        try:
            if open(f"{d}/device/name").read().strip() == name:
                ev = f"{dev_root}/input/{os.path.basename(d)}"
                uniq = open(f"{d}/device/uniq").read().strip() or None
        except OSError:
            pass
    for d in glob.glob(f"{sys_root}/class/hidraw/hidraw*"):
        try:
            if f"HID_NAME={name}" in open(f"{d}/device/uevent").read():
                hr = f"{dev_root}/{os.path.basename(d)}"
        except OSError:
            pass
    return {"event": ev, "hidraw": hr, "address": uniq} if ev else None


def grab(fd: int) -> None:
    fcntl.ioctl(fd, EVIOCGRAB, 1)


def out_report(mask: int) -> bytes:
    return bytes([OUT_REPORT]) + struct.pack("<I", mask & ((1 << PIXELS) - 1))


class RemoteNode:
    def __init__(self, name: str = "remote", device: str = DEVICE_NAME,
                 find: Callable[[str], Optional[dict]] = find_device, grab: Callable[[int], None] = grab,
                 clock: Callable[[], float] = time.monotonic):
        self.name, self.device_name = name, device
        self._find, self._grab, self.clock = find, grab, clock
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
        self.dirty = False
        self.writes = self.write_errors = 0
        self.last_write: Optional[float] = None

    # -- lifecycle ---------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="remote-device", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _wake(self) -> None:
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass

    # -- API side (any thread) ----------------------------------------------------------------------

    def set_grid(self, mask: Optional[int] = None, toggle: Optional[int] = None, clear: bool = False,
                 echo: Optional[bool] = None) -> dict:
        """Set the whole mask, toggle one pixel, clear, and/or switch echo; the owner thread writes it."""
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
            if clear or mask is not None or toggle is not None:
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
                                                "since_s": round(now - self.since, 1) if self.since else None},
                "link": {"connected": up, "connects": self.connects, "losses": self.losses,
                         "last_loss_ago_s": round(now - self.last_loss, 1) if self.last_loss else None},
                "button": {"pressed": self.pressed, "presses": self.presses, "releases": self.releases},
                "grid": {"mask": self.mask, "pixels": [(self.mask >> i) & 1 for i in range(PIXELS)],
                         "cursor": self.cursor, "echo": self.echo, "writes": self.writes,
                         "write_errors": self.write_errors,
                         "last_write_ago_s": round(now - self.last_write, 2) if self.last_write else None},
                "keys": list(self.keys), "events": self.events.list(), "t": now}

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
            try:
                hr = os.open(dev["hidraw"], os.O_WRONLY) if dev.get("hidraw") else None
            except OSError as e:
                self.events.add(f"{dev['hidraw']}: {e.strerror}: input only (no LED writes)", "warn")
            with self._lock:
                self.dev, self.writable, self.since, self.error = dict(dev), hr is not None, self.clock(), None
                self.connects += 1
                self.dirty = True                                   # the grid as the node has it
            self.events.add(f"connected: {dev['event']} (grabbed)" + (f" + {dev['hidraw']}" if hr is not None else "")
                            + (f", {dev['address']}" if dev.get("address") else ""))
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
                self.losses += 1
                self.last_loss = self.clock()
            self.events.add("LINK LOST (the remote's device is gone)", "warn")
        finally:
            for fd in (ev, hr):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            with self._lock:
                self.dev, self.writable = None, False
            self.hub.state_changed()

    def _keys(self, data: bytes, hr: Optional[int]) -> None:
        now, wall = self.clock(), time.time()
        for i in range(0, len(data) - EVENT.size + 1, EVENT.size):
            sec, usec, typ, code, value = EVENT.unpack(data[i:i + EVENT.size])
            if typ != EV_KEY:
                continue
            with self._lock:
                prev = self.keys[-1]["t"] if self.keys else None
                self.keys.append({"t": now, "wall": wall, "code": code, "value": value,
                                  "dt_ms": round((now - prev) * 1e3, 1) if prev is not None else None})
                if value == 1:
                    self.pressed = True
                    self.presses += 1
                    if self.echo:
                        self.cursor = (self.cursor + 1) % PIXELS
                        self.mask = 1 << self.cursor
                        self.dirty = True
                elif value == 0:
                    self.pressed = False
                    self.releases += 1
            self._flush(hr)            # per press: bunched presses still light every pixel in turn (no fake skips)
        self.hub.state_changed()

    def _flush(self, hr: Optional[int]) -> None:
        """Write the grid if it changed (owner thread only)."""
        with self._lock:
            if not self.dirty or hr is None:
                return
            mask, self.dirty = self.mask, False
        try:
            os.write(hr, out_report(mask))
            with self._lock:
                self.writes += 1
                self.last_write = self.clock()
        except OSError as e:
            with self._lock:
                self.write_errors += 1
            if e.errno in (errno.ENODEV, errno.EIO):
                raise
            self.events.add(f"LED write failed: {e.strerror}", "warn")
