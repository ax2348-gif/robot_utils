"""The remote's auto-drive (docs/remote_node.md "Driving"): the clutch drives the base through a whole-body controller
(``ik_wbc`` by default). ``update`` is the only entry from the node's device thread (a release or a link loss
is ``update(None, press)``).

With ``auto_drive`` on, a clutch engagement leases the controller, enables it for the base alone
(``POST /enable {"parts": ["base"]}``: the swerve lease only, no arm), opens a session and arms it with a new
``arm_seq``; while engaged every clutch command goes out as a target datagram with no EE targets and a commanded
base velocity (the unitless command times ``max_speed``, body frame), repeated every REPEAT_S so the controller's
input never goes stale while the remote is still (its input is event-driven). The yaw, by ``yaw_mode``:
**angle** (default; the Quest's body hint in 1D): a world heading target, the robot's yaw at arming plus the remote's
turn since the press (unwrapped, 1:1), followed at most at ``max_omega`` (so it never leads the base by more than it
can turn, and an error never wraps past 180°), its rate as the feedforward: exactly the robot's own yaw at
engagement; **rate**: the clutch's yaw command times ``max_omega``. A release or a link loss
is the Quest's X: ``armed: false``, ``POST /disable`` (the base coasts), the lease released. A failed start refuses
that press only (the page says why); the next press tries again.

The config (``auto_drive``, ``controller``, ``yaw_mode``, ``max_speed``, ``max_omega``) is durable: CONFIG_FILE, read at start,
written on every change; a controller named before the rename (``ik_teleop``, ``wbc``) reads as its new name. The
node's device thread only calls ``update`` (non-blocking); every request runs on this module's thread.
"""
from __future__ import annotations

import json
import logging
import math
import os
import socket
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from ...collect.episodes import controller_name

log = logging.getLogger(__name__)

CONFIG_FILE = Path(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))) / "robot_utils" / "remote.yaml"
ENABLE_TIMEOUT_S = 5.0     # the controller's base-only enable (measured 20 ms on the Pi)
REPEAT_S = 0.1              # the latest command again while engaged (the controller disarms after 0.25 s of silence)
TTL_S = 0.3                 # the commanded velocity's own expiry in the controller (> REPEAT_S, < its hold_timeout)
POLL_S = 0.5                # the controller's /state while driving (the page; an enable lost on its side)
MAX_SPEED_CAP, MAX_OMEGA_CAP = 1.0, 2.0
YAW_MODES = ("angle", "rate")
HEADING_TOL, HEADING_WEIGHT = 0.05, 0.5    # the Quest's body hint's (tools/quest_teleop body_frozen Config)


@dataclass
class DriveConfig:
    auto_drive: bool = False
    controller: str = "ik_wbc"             # the controller node's instance name (or URL)
    yaw_mode: str = "angle"                # angle: the remote's turn mapped 1:1 onto the robot's | rate
    max_speed: float = 0.3                 # m/s at full tilt (body frame; the translation's norm)
    max_omega: float = 0.5                 # rad/s at full turn

    def check(self) -> "DriveConfig":
        if not isinstance(self.auto_drive, bool):
            raise ValueError("auto_drive: true or false")
        if not isinstance(self.controller, str) or not self.controller.strip():
            raise ValueError("controller: an instance name or URL")
        if self.yaw_mode not in YAW_MODES:
            raise ValueError(f"yaw_mode: one of {', '.join(YAW_MODES)}")
        for k, cap in (("max_speed", MAX_SPEED_CAP), ("max_omega", MAX_OMEGA_CAP)):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= cap:
                raise ValueError(f"{k}: in (0, {cap}]")
            setattr(self, k, float(v))
        return self


def load_config(path: Path) -> DriveConfig:
    import yaml
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError:
        return DriveConfig()
    known = {k: v for k, v in raw.items() if k in DriveConfig.__dataclass_fields__}
    if "controller" in known:                          # a file written before the rename: ik_teleop -> ik_wbc
        known["controller"] = controller_name(known["controller"])
    return DriveConfig(**known).check()


def save_config(path: Path, cfg: DriveConfig) -> None:
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("# the remote node's auto-drive (docs/remote_node.md \"Driving\"); written by the node\n"
                   + yaml.safe_dump(asdict(cfg), sort_keys=False))
    os.replace(tmp, path)


def velocity(cmd: dict, cfg: DriveConfig) -> dict:
    """The clutch's unitless command as the controller's commanded base velocity (body frame)."""
    vx, vy = cmd["vx"] * cfg.max_speed, cmd["vy"] * cfg.max_speed
    n = math.hypot(vx, vy)
    if n > cfg.max_speed:                      # full tilt on both axes: the norm, not each axis, is the cap
        vx, vy = vx * cfg.max_speed / n, vy * cfg.max_speed / n
    omega = cmd["wz"] * cfg.max_omega if cfg.yaw_mode == "rate" else 0.0   # angle: the heading target's
    return {"vx": vx, "vy": vy, "omega": omega, "frame": "base", "ttl": TTL_S}


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class ControllerLink:
    """One drive session with the controller: lease, base-only enable, session, datagrams, disable, release."""

    def __init__(self, target: str, client: str = "remote", timeout: float = 3.0):
        from ..common.client import NodeClient
        self.target = target
        self.http = NodeClient(target, timeout=timeout)   # an instance name (its unix socket here) or a URL
        self.client = client
        self.session: Optional[int] = None
        self.seq = 0
        self.arm_floor = 0
        self.sent = 0
        self._sock: Optional[socket.socket] = None
        self._addr = None
        self._renew_stop = threading.Event()
        self._renewer: Optional[threading.Thread] = None

    def _renew(self, period: float) -> None:
        """The client lease renewed for as long as the link holds it (datagrams renew it too, but none flow during
        the enable, nor ever if the controller drops them)."""
        while not self._renew_stop.wait(period):
            try:
                self.http.post("/lease/renew", request_timeout=period)
            except Exception as e:  # noqa: BLE001 - lapsed: the controller disarms and holds on its own
                log.warning("remote drive lease renew: %s", e)

    def start(self) -> dict:
        out = self.http.post("/lease", {"client": self.client})
        self.http.headers["X-Lease-Token"] = out["token"]
        period = max(0.05, float(out.get("heartbeat") or 1.0) / 4)
        self._renew_stop.clear()
        self._renewer = threading.Thread(target=self._renew, args=(period,), name="remote-lease", daemon=True)
        self._renewer.start()
        try:
            self.http.post("/enable", {"parts": ["base"]}, request_timeout=ENABLE_TIMEOUT_S)
            s = self.http.post("/session", {})
        except Exception:
            self.stop()
            raise
        self.session, self.seq = int(s["session"]), 0
        self.arm_floor = int(s.get("arm_seq") or 0)
        path = s.get("unix_socket")
        if path and os.path.exists(path):              # on the robot: the controller's socket
            self._sock, self._addr = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM), path
        else:                                          # elsewhere: its UDP port on its host
            host = urlparse(self.http.base_url).hostname
            self._sock, self._addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host or "127.0.0.1",
                                                                                          int(s["udp_port"]))
        return s

    def send(self, base: Optional[dict], armed: bool, arm_seq: int, heading: Optional[dict] = None) -> None:
        self.seq += 1
        msg = {"type": "target", "session": self.session, "seq": self.seq, "t": None, "ees": {},
               "armed": bool(armed), "arm_seq": int(arm_seq)}
        if base is not None:
            msg["base"] = {"mode": "commanded", "velocity": base}
            if heading is not None:                     # the yaw by angle (docs/wbc.md "Hints")
                msg["base"]["target"] = {"heading": heading}
        self._sock.sendto(json.dumps(msg, separators=(",", ":")).encode(), self._addr)
        self.sent += 1

    def state(self) -> dict:
        return self.http.get("/state") or {}

    def base_yaw(self) -> Optional[float]:
        """The robot's yaw (world, rad) in the controller's latest row; None without one."""
        v = ((self.state() or {}).get("latest") or {}).get("base_yaw")
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None

    def stop(self) -> None:
        """Disable (the base coasts) and release the lease; best effort, every step tried."""
        self._renew_stop.set()
        if self._renewer is not None:
            self._renewer.join(2)
        for step in (lambda: self.http.post("/disable"), lambda: self.http.delete("/lease")):
            try:
                step()
            except Exception as e:  # noqa: BLE001 - the controller's own lease lapse is the backstop
                log.warning("remote drive stop: %s", e)
        self.http.headers.pop("X-Lease-Token", None)
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def close(self) -> None:
        self.http.close()


class Drive:
    """The auto-drive thread. ``update(command, press)``: the clutch's command (None: disengaged) and the press it
    belongs to (a new press = a new arming); None is a release (or a link loss)."""

    def __init__(self, config_path: Path = CONFIG_FILE, events=None,
                 link_factory: Callable[[str], ControllerLink] = ControllerLink, clock=time.monotonic):
        self.path = Path(config_path)
        self.events = events
        self._link_factory, self.clock = link_factory, clock
        try:
            self.cfg = load_config(self.path)
            self.config_error = None
        except Exception as e:  # noqa: BLE001 - a bad file: defaults (auto-drive off), the page says why
            self.cfg, self.config_error = DriveConfig(), f"{self.path}: {e}"
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cmd: Optional[dict] = None
        self._press = 0
        self._thread: Optional[threading.Thread] = None
        self.link: Optional[ControllerLink] = None
        self.status = "off" if not self.cfg.auto_drive else "idle"
        self.reason: Optional[str] = None
        self.refused_press: Optional[int] = None
        self.armed_press: Optional[int] = None
        self.arm_seq = 0
        self.sent: Optional[dict] = None
        self.ctl: Optional[dict] = None
        self.drives = self.refusals = 0
        self._last_send = self._last_poll = -math.inf
        self.outcome: tuple = (None, None)      # (press, starting | driving | refused | dropped): the remote's LEDs
        self.on_change: Optional[Callable[[], None]] = None
        self._polled: Optional[tuple] = None                       # (link, t, the controller's /state)
        self._poller: Optional[threading.Thread] = None
        self._armed_at = -math.inf
        self._u_press, self._yaw_w, self._yaw_c = None, 0.0, 0.0   # the remote's turn since the press, unwrapped
        self._yaw0: Optional[float] = None                         # the robot's yaw at arming (angle mode)
        self._tgt, self._tgt_t = 0.0, -math.inf                    # the heading target's offset, rate-limited

    # -- any thread ----------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="remote-drive", daemon=True)
        self._thread.start()
        self._poller = threading.Thread(target=self._poll_run, name="remote-drive-poll", daemon=True)
        self._poller.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        for t in (self._thread, self._poller):
            if t is not None:
                t.join(timeout=ENABLE_TIMEOUT_S + 3)    # an enable in flight ends first; then the drive's end

    def _poll_run(self) -> None:
        """The controller's /state while driving, off the send loop (a slow answer never delays the repeats)."""
        while not self._stop.wait(0.05):
            link, t = self.link, self.clock()
            if link is None or t - self._last_poll < POLL_S:
                continue
            self._last_poll = t
            try:
                st = link.state()
            except Exception as e:  # noqa: BLE001
                st = {"error": str(e)}
            with self._lock:
                self._polled = (link, t, st)
            self._wake.set()

    def update(self, cmd: Optional[dict], press: int) -> None:
        with self._lock:
            self._cmd, self._press = (None if cmd is None else dict(cmd)), press
            if press != self._u_press:                  # engagement: exactly zero turn
                self._u_press, self._yaw_w, self._yaw_c = press, 0.0, 0.0
            if cmd is not None:
                y = float(cmd.get("angles", {}).get("yaw", 0.0))
                self._yaw_c += wrap(y - self._yaw_w)    # a turn past 180 deg keeps counting
                self._yaw_w = y
        self._wake.set()

    def set_config(self, changes: dict) -> dict:
        unknown = set(changes) - set(DriveConfig.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}")
        with self._lock:
            new = DriveConfig(**{**asdict(self.cfg), **changes}).check()
            if self.link is not None and (new.controller != self.cfg.controller):
                raise ValueError("the controller changes only while not driving")
            save_config(self.path, new)
            self.cfg, self.config_error = new, None
            if self.link is None:
                self.status = "idle" if new.auto_drive else "off"
        self._note(f"drive config: {json.dumps(changes)}")
        self._wake.set()
        return self.doc()

    def doc(self) -> dict:
        with self._lock:
            c = self.ctl or {}
            return {"config": asdict(self.cfg), "config_file": str(self.path), "config_error": self.config_error,
                    "status": self.status, "reason": self.reason, "drives": self.drives, "refusals": self.refusals,
                    "arm_seq": self.arm_seq, "sent": self.sent,
                    "datagrams": self.link.sent if self.link is not None else None,
                    "controller": None if self.ctl is None else {
                        "state": c.get("state"), "enabled": c.get("enabled"), "parts": c.get("parts"),
                        "armed": c.get("armed"), "disarm_reason": c.get("disarm_reason"), "fault": c.get("fault")}}

    # -- the drive thread ------------------------------------------------------------------------------

    def _outcome(self, press, what: str) -> None:
        with self._lock:
            changed = self.outcome != (press, what)
            self.outcome = (press, what)
        if changed and self.on_change is not None:
            self.on_change()

    def press_outcome(self, press: int) -> Optional[str]:
        """This press's outcome so far (None: not known yet, or auto-drive off)."""
        with self._lock:
            p, what = self.outcome
            return what if p == press else None

    def _note(self, msg: str, level: str = "info") -> None:
        if self.events is not None:
            self.events.add(msg, level)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(REPEAT_S)
            self._wake.clear()
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 - never leave a session behind on a bug
                log.exception("remote drive")
                with self._lock:
                    press = self._press
                    self.refused_press = press              # this press is over: never restarted by itself
                self._safe_end(f"error: {type(e).__name__}: {e}", "error")
                self._outcome(press, "dropped")
        self._safe_end("node stopping")

    def _safe_end(self, why: str, level: str = "info") -> None:
        try:
            self._end(why, level)
        except Exception:  # noqa: BLE001 - the drive thread must survive its own clean-up
            log.exception("remote drive: ending")
            self.link = None

    def _tick(self) -> None:
        with self._lock:
            cmd, press, cfg = self._cmd, self._press, self.cfg
        now = self.clock()
        if cmd is None:
            if self.link is not None:
                self._end("clutch released")
            return
        if self.link is not None and not cfg.auto_drive:    # switched off mid-drive: ends now, this press too
            self._end("auto-drive switched off")
            with self._lock:
                self.refused_press = press
            self._outcome(press, "dropped")
            return
        if self.link is None:
            if not cfg.auto_drive or press == self.refused_press:
                return
            self._begin(cfg, press)
            if self.link is None:
                return
        if press != self.armed_press:                       # a new press: a new arming (never resumes an old one)
            self.arm_seq = max(self.arm_seq, self.link.arm_floor) + 1
            self.armed_press = press
            self._armed_at = now
            self._last_poll = now - POLL_S + 0.1            # confirm the arming soon, not in POLL_S
            self._yaw0, self._tgt, self._tgt_t = None, 0.0, now
            if cfg.yaw_mode == "angle":
                try:
                    self._yaw0 = self.link.base_yaw()
                except Exception:  # noqa: BLE001
                    self._yaw0 = None
                if self._yaw0 is None:                      # no heading to start from: this press drives nothing
                    self._end("angle mode: no base yaw from the controller", "warn")
                    with self._lock:
                        self.refused_press = press
                        self.reason = "angle mode: no base yaw from the controller"
                    self._outcome(press, "refused")
                    return
        v = velocity(cmd, cfg)
        heading = None
        if cfg.yaw_mode == "angle" and self._yaw0 is not None:
            with self._lock:
                want = self._yaw_c
            dt = max(0.0, now - self._tgt_t)
            step = max(-cfg.max_omega * dt, min(cfg.max_omega * dt, want - self._tgt))
            self._tgt += step
            ff = step / dt if 1e-3 < dt < 0.25 else 0.0     # the target's own rate (a long gap: none)
            self._tgt_t = now
            heading = {"yaw": self._yaw0 + self._tgt, "omega": max(-cfg.max_omega, min(cfg.max_omega, ff)),
                       "frame": "world", "tol": HEADING_TOL, "weight": HEADING_WEIGHT}
        self.link.send(v, armed=True, arm_seq=self.arm_seq, heading=heading)
        self._last_send = now
        with self._lock:
            self.sent = {k: round(v[k], 4) for k in ("vx", "vy", "omega")}
            if heading is not None:
                self.sent.update(yaw_target=round(heading["yaw"], 4), turn=round(self._tgt, 4),
                                 turn_remote=round(self._yaw_c, 4), omega_ff=round(heading["omega"], 4))
        with self._lock:
            polled, self._polled = self._polled, None
        if polled is not None and polled[0] is self.link and polled[1] >= self._armed_at:
            st = polled[2]
            with self._lock:
                self.ctl = st
            if st.get("enabled") is False:                  # disabled on its side (a fault cleared, an e-stop)
                self._end(f"the controller is no longer enabled ({st.get('disabled_reason') or st.get('state')})",
                          "warn")
                with self._lock:
                    self.refused_press = press              # this press is over; the next one starts again
                self._outcome(press, "dropped")
            elif st.get("armed") is False and polled[1] - self._armed_at > 0.05:
                if self.press_outcome(press) != "dropped":  # disarmed on its side: holds until a new press
                    self._note(f"the controller disarmed ({st.get('disarm_reason')}): release and press again",
                               "warn")
                    self._set("disarmed", f"the controller disarmed ({st.get('disarm_reason')}); release")
                self._outcome(press, "dropped")
            elif st.get("armed") is True:
                self._outcome(press, "driving")

    def _begin(self, cfg: DriveConfig, press: int) -> None:
        self._set("starting", None)
        self._outcome(press, "starting")
        link = self._link_factory(cfg.controller)
        try:
            link.start()
        except Exception as e:  # noqa: BLE001 - refused: this press drives nothing
            detail = getattr(e, "detail", None) or str(e)
            link.close()
            with self._lock:
                self.refused_press = press
                self.refusals += 1
            self._set("refused", f"{cfg.controller}: {detail}")
            self._note(f"drive refused ({cfg.controller}: {detail})", "warn")
            self._outcome(press, "refused")
            return
        self.link, self.armed_press = link, None
        with self._lock:
            self.drives += 1
        self._set("driving", None)
        self._outcome(press, "driving")
        self._note(f"driving through {cfg.controller} (base only)")

    def _end(self, why: str, level: str = "info") -> None:
        link, self.link = self.link, None
        if link is None:
            return
        try:
            link.send(None, armed=False, arm_seq=self.arm_seq)
        except Exception:  # noqa: BLE001
            pass
        link.stop()                                        # disable: the base coasts; the lease released
        link.close()
        self.armed_press = None
        with self._lock:
            self.sent = None
            self.status = "idle" if self.cfg.auto_drive else "off"
            self.reason = why
        self._note(f"drive ended: {why} (disabled, released)", level)

    def _set(self, status: str, reason: Optional[str]) -> None:
        with self._lock:
            self.status, self.reason = status, reason
