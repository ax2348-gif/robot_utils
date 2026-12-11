"""The WBC node with its control loop in its own process (docs/wbc.md "Processes"): the server process's side.

``ProcNode`` has ``WbcNode``'s request API (server.py serves either). Here, in the server process: HTTP, the page, SSE,
the stream (rows from the control process's ring), the estimator and swerve stream readers (their rows into rings for
the control process), the swerve command sender (posting the twist the control process writes to a slot; muted on
e-stop / disable, as in-process), the client lease (renewed for every datagram the control process counts), the arm
and swerve leases (``open_peers`` at enable, released at disable), the e-stop fan-out, and the requests, which reach
the control process as commands on a datagram socket (answered: an HTTP reply waits for the control process's).

Python's GIL is per process: whatever runs here (uvicorn, SSE, the 100 Hz stream readers, the sender) never delays
the control tick, which runs alone in the control process (control_proc.py) at SCHED_FIFO on the robot.

Failure handling: the control process's heartbeat missing for ``ctl_heartbeat`` (while enabled or enabling; disabled,
holding nothing: IDLE_HEARTBEAT_S) or the process gone -> a fault here
(the base muted, the swerve and the arm disabled and released, an event, /state ``fault``); nothing is restarted: the
operator restarts the node. The control process holds (disarms) when the server's heartbeat is missing.
"""
from __future__ import annotations

import logging
import math
import multiprocessing
import os
import select
import shutil
import threading
import time
from typing import Optional

from ..common import sampler
from ..common.estop import EStop, EStopInfo
from ..common.hub import RowHub
from ..common.lease import Lease, RequestError
from ..common.server import EventLog
from . import ipc
from .model import WbcModel, ee_specs, fetch_urdf
from .node import (POSTURES, STRUCTURAL, _Discard, base_doc, config_doc, enable_parts, estop_fanout, fit_model,
                   forward_estop, hints_doc, model_doc, open_peers, robot_name, refuse_while_enabled, release_peers,
                   setup_slots, state_document, stream_fields, validate_config)
from .slots import BASE, Slots, arm_instances_here
from .spec import check_lead_torque, check_startup_lead_torque, default_arm_gains, make_config, parse_hints

log = logging.getLogger("wbc")

SERVICE_S = 0.01                # the server's service runs on every control tick's "tick" message, at least this often



IDLE_HEARTBEAT_S = 2.0      # disabled (no lease held downstream): a control heartbeat this late faults; less is noted

class _RingFeed:
    """An ``Upstream``'s output queue: the estimator's / the swerve's rows straight into the control process's
    rings (on this host's clock), from the reader's own thread (one writer per ring)."""

    def __init__(self, shm: ipc.Shared):
        self.shm = shm

    def put(self, item, block=True, timeout=None) -> None:
        key, rows, offset = item
        names = rows.dtype.names
        if key == "estimator":
            for r in rows:
                get = lambda k, d: float(r[k]) if k in names else d      # noqa: E731
                self.shm.est.write([float(r["t"]) - offset, float(r["x"]), float(r["y"]), float(r["theta"]),
                                    get("reset_id", 0.0), get("imu_ok", 0.0), get("odom_ok", 1.0)])
        elif key == "swerve" and len(rows):
            r = rows[-1]
            self.shm.sw.write([float(r["t_tick"]) - offset, float(r["enabled"]), float(r["estop"]),
                               float(r["lease_id"])])

    put_nowait = put


class ProcNode:
    STRUCTURAL = STRUCTURAL
    ESTOP_JOIN_S = 2.5          # the fan-out waits this long for the arm's and the swerve's answers
    ESTOP_ACK_S = 0.2           # the e-stop's first step (the control process stops tracking) waits this long
    START_TIMEOUT_S = 60.0      # the control process's start (imports, the model, the QP)

    def __init__(self, model: Optional[WbcModel] = None, *, model_source: str = "description",
                 arm: Optional[str] = "arm", swerve: Optional[str] = "swerve", estimator: Optional[str] = "estimator",
                 config: Optional[dict] = None, udp_host: Optional[str] = "127.0.0.1", udp_port: int = 9410,
                 unix_socket: Optional[str] = None, arm_socket: Optional[str] = None, name: str = "qp_wbc",
                 log_level: int = logging.INFO, arms: Optional[dict] = None, arm_sockets: Optional[dict] = None,
                 robot: Optional[str] = None, empty=(), profile_specs: Optional[tuple] = None,
                 controller: Optional[str] = None, ctl_settings: Optional[dict] = None):
        """``controller``: the control process's controller, a dotted path (``node.make_controller``; default the
        QP); ``ctl_settings``: its own settings (``set_ctl_settings``)."""
        from .node import robot_wbc_defaults
        self.controller = controller
        self.ctl_settings: Optional[dict] = None if ctl_settings is None else dict(ctl_settings)
        self.config_in = {**robot_wbc_defaults(robot), **(config or {})}     # the robot profile's, overridden
        self.cfg = make_config(self.config_in)
        warn = check_startup_lead_torque(self.cfg.lead_torque, robot)
        if warn:
            log.warning("lead_torque: %s", warn)
        self.clock = time.monotonic                 # one clock for both processes
        self.name = name
        self.robot = robot
        self._arms_in = (arm, arms, arm_socket, arm_sockets)
        self._base_in = (swerve, estimator)
        self._empty_in = tuple(empty or ())
        self.slots: Optional[Slots] = None           # slots.py: set up with the model
        self.profile_specs: Optional[tuple] = None if profile_specs is None else tuple(profile_specs)
        self.profile_ees: list = []
        empty_base = BASE in self._empty_in
        self.swerve_target = None if empty_base else swerve
        self.estimator_target = None if empty_base else estimator
        self._reconfiguring = False
        self.arm_targets: dict = {}            # EE -> arm node target (node.resolve_arms)
        self.arm_sockets: dict = {}
        self.model_source = model_source
        self.model: Optional[WbcModel] = model
        self.model_info = "given" if model is not None else None
        self.model_error: Optional[str] = None
        self.ees: list = []
        self.fields: list = []
        self.hub: Optional[RowHub] = None
        self.lock = threading.RLock()
        self.events = EventLog()
        self.lease = Lease(self.cfg.lease_heartbeat, on_end=self._client_lease_ended, clock=self.clock)
        self.estop = EStop(on_trigger=self._estop_triggered, clock=self.clock)
        self.inputs: dict = {}
        if unix_socket is None:
            from ..common.serve import socket_dir
            unix_socket = str(socket_dir() / f"{name}.target.sock")
        self.udp_host, self.udp_port, self.unix_socket = udp_host, udp_port, unix_socket
        self.log_level = log_level
        self.session_token: Optional[str] = None
        self.arm_https: dict = {}                    # EE -> the arm's HTTP client (its lease) while enabled
        self.base = None
        self.gen = 0                                 # enables so far: the twist slot's base generation
        self._enabling = False
        self.proc = None
        self.shm: Optional[ipc.Shared] = None
        self.port: Optional[ipc.Port] = None
        self.dir: Optional[str] = None
        self.ready: dict = {}
        self.proc_fault: Optional[str] = None
        self._rid = 0
        self._waits: dict = {}
        self._stop = threading.Event()
        self._threads: list = []
        self._stats = {"pump_max_ms": 0.0, "rows": 0}
        self._srv_lock = threading.Lock()
        self._prof_lock = threading.Lock()           # one control-process profile window at a time
        self._closed = False
        self.freeze_heartbeat = False                # tests: a stalled server process, as the control process sees it
        self._idle_stall = False                     # a late control heartbeat while disabled, noted once
        if self.model is not None:
            self._setup_model()

    # -- model ---------------------------------------------------------------------------------------------

    @property
    def primary(self) -> str:
        return next(iter(self.arm_targets), self.ees[0] if self.ees else "arm")

    @property
    def arm_target(self) -> Optional[str]:
        return self.arm_targets.get(self.primary)

    @property
    def arm_socket(self) -> Optional[str]:
        return self.arm_sockets.get(self.primary)

    @property
    def arm_http(self):
        return self.arm_https.get(self.primary)

    def _setup_model(self) -> None:
        """As ``WbcNode._setup_model`` (this side's copy of the model: /state, the hints' checks, the enable)."""
        self.profile_specs, self.slots, self.model = setup_slots(self.model, self.profile_specs, self.slots,
                                                                 self._arms_in, self._base_in, self._empty_in)
        self.profile_ees = list(self.slots.ees)
        self.fields, self.units, self.field_doc = stream_fields(self.profile_ees, self.slots.dofs)
        self.hub = RowHub({"tick": len(self.fields)}, recent=500)
        self.events.on_add = self.hub.state_changed
        self._setup_control()

    def _setup_control(self) -> None:
        self.ees = list(self.model.ees)
        self.arm_targets, self.arm_sockets = self.slots.arm_targets(), self.slots.arm_sockets()
        self.swerve_target, self.estimator_target = self.slots.swerve_target, self.slots.estimator_target

    def load_model(self) -> None:
        urdf, how = fetch_urdf(self.model_source, self.robot)
        self.model = WbcModel(urdf, self.profile_specs or ee_specs(self.robot))
        self.model_info = how
        self._setup_model()

    # -- lifecycle -----------------------------------------------------------------------------------------

    def start(self, loop: bool = True) -> None:
        """Load the model, spawn the control process (waits until it runs), start the stream readers and the
        server's threads."""
        if self.model is None:
            self.load_model()
        from .control_proc import control_main
        self.dir = ipc.runtime_dir()
        self.shm = ipc.Shared(os.path.join(self.dir, "shm"), len(self.fields), create=True)
        self.shm.beats[ipc.SRV_HB] = time.monotonic()
        self._write_srv(force=True)
        srv_sock, ctl_sock = os.path.join(self.dir, "srv.sock"), os.path.join(self.dir, "ctl.sock")
        self.port = ipc.Port(srv_sock, ctl_sock)
        m = self.model
        params = {"shm": self.shm.path, "width": len(self.fields), "srv_sock": srv_sock, "ctl_sock": ctl_sock,
                  "urdf": m.urdf, "ees": self.profile_specs, "slots": self.slots, "margin": m.margin,
                  "fields": self.fields,
                  "arm": self.arm_target, "arms": dict(self.arm_targets), "arm_sockets": dict(self.arm_sockets),
                  "swerve": self.swerve_target, "estimator": self.estimator_target,
                  "config": self.config_in, "udp_host": self.udp_host, "udp_port": self.udp_port,
                  "unix_socket": self.unix_socket, "arm_socket": self.arm_socket, "name": self.name,
                  "ppid": os.getpid(), "log_level": self.log_level,
                  "controller": self.controller, "ctl_settings": self.ctl_settings}
        ctx = multiprocessing.get_context("spawn")
        self.proc = ctx.Process(target=control_main, args=(params,), name=f"{self.name}-control", daemon=True)
        self.proc.start()
        try:
            self._wait_ready()
        except BaseException:
            self._cleanup()
            raise
        self._threads = [threading.Thread(target=self._rx, name="wbc-ipc", daemon=True)]
        for t in self._threads:
            t.start()
        self._start_inputs()
        arms = (self.arm_target if len(self.arm_targets) <= 1 else
                ", ".join(f"{e}={t}" for e, t in self.arm_targets.items()))
        self.events.add(f"wbc started (model: {self.model_info}; arm {arms}, swerve {self.swerve_target}, "
                        f"estimator {self.estimator_target}; targets udp {self.ready.get('udp_port')}, "
                        f"unix {self.ready.get('unix_socket')}; control process pid {self.ready.get('pid')}; "
                        f"slots {self.slots.describe()})")

    def _start_inputs(self) -> None:
        """The estimator's and the swerve's stream readers (into the control process's rings) for the base slot."""
        from ..estimator.node import Upstream
        feed = _RingFeed(self.shm)
        for k, target in (("estimator", self.estimator_target), ("swerve", self.swerve_target)):
            if target:
                self.inputs[k] = Upstream(k, target, "/stream", feed, self.events)
                self.inputs[k].start()

    def _stop_inputs(self) -> None:
        for k in ("estimator", "swerve"):
            u = self.inputs.pop(k, None)
            if u is not None:
                u.stop.set()
                u.out = _Discard()                   # whatever it still reads never reaches the rings

    # -- slots (slots.py; docs/wbc.md "Slots") -------------------------------------------------------------------

    def slots_doc(self) -> dict:
        if self.slots is None:
            raise RequestError(503, f"no model ({self.model_error or 'not loaded'})")
        d = self.slots.doc(extra_arms=arm_instances_here())
        d["robot"] = robot_name(self.robot)
        d["changeable"] = not (self.enabled or self.state in ("enabling", "fault") or self._reconfiguring
                               or self._enabling)
        return d

    def set_slots(self, changes: dict) -> dict:
        """As ``WbcNode.set_slots``: checked and applied here (this side's model, the base inputs), then by the
        control process (its model, controller, buffers, joint channels' targets). Only while disabled (409)."""
        if self.slots is None:
            raise RequestError(503, f"no model ({self.model_error or 'not loaded'})")
        if self.proc_fault is not None:
            raise RequestError(503, f"the WBC control process is down ({self.proc_fault}): restart the node")
        new = self.slots.changed(changes)
        with self.lock:
            refuse_while_enabled(self.enabled or self._enabling, self.state, self._reconfiguring)
            self._reconfiguring = True               # the enable refuses; the control heartbeat is not watched
        try:
            model = fit_model(self.model, self.profile_specs, new)
            base_changed = (self.slots.swerve_target, self.slots.estimator_target) != (new.swerve_target,
                                                                                       new.estimator_target)
            if base_changed:
                self._stop_inputs()                  # the old readers stop first: the rings get nothing more from them
            try:
                self._call("slots", new, timeout=60.0)   # the control process rebuilds its model (no ticks meanwhile)
            except BaseException:
                if base_changed:
                    self._start_inputs()             # the old base slot stays: its readers again
                raise
            with self.lock:
                self.slots, self.model = new, model
                self._setup_control()
            if base_changed:
                self._start_inputs()
        finally:
            self.shm.beats[ipc.CTL_HB] = max(self.shm.beats[ipc.CTL_HB], time.monotonic())
            self._reconfiguring = False
        return self.slots_doc()

    def _wait_ready(self) -> None:
        end = time.monotonic() + self.START_TIMEOUT_S
        while time.monotonic() < end:
            if not self.proc.is_alive():
                raise RuntimeError(f"the WBC control process exited at start (code {self.proc.exitcode})")
            self.shm.beats[ipc.SRV_HB] = time.monotonic()
            r, _, _ = select.select([self.port.sock], [], [], 0.05)
            if not r:
                continue
            for m in self.port.recv_all():
                if m[0] == "ready":
                    if not m[1]:
                        raise RuntimeError(f"the WBC control process failed to start: {m[2]}")
                    self.ready = m[2]
                    return
                self._dispatch(m)
        raise RuntimeError(f"the WBC control process did not start within {self.START_TIMEOUT_S:g} s")

    def close(self) -> None:
        if self.proc is None or self._closed:
            return
        self._closed = True
        for u in self.inputs.values():
            u.stop.set()
        if self.proc_fault is None and (self.enabled or self.base is not None or self.arm_https):
            self.disable("node shutting down")
        self._stop.set()
        if self.port is not None:
            self.port.send(("stop", None))
        self.proc.join(2.0)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(1.0)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(1.0)
        for t in self._threads:
            t.join(1.0)
        with self.lock:
            base, arm_https, self.base, self.arm_https = self.base, self.arm_https, None, {}
        release_peers(arm_https, base, background=True)
        self._cleanup()

    def _cleanup(self) -> None:
        if self.proc is not None and self.proc.is_alive():
            self.proc.kill()
            self.proc.join(1.0)
        if self.port is not None:
            self.port.close()
        if self.shm is not None:
            self.shm.close()
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)

    # -- the server's threads ------------------------------------------------------------------------------

    def _rx(self) -> None:
        """The server's one IPC thread. Messages from the control process (replies, events, the base's mute / close,
        cross-bus e-stops, and a "tick" after every control tick); on each tick (and at least every SERVICE_S):
        ``_service``. Event-driven: no polling faster than the control loop (fewer GIL hand-offs here)."""
        last = 0.0
        while not self._stop.is_set():
            try:
                r, _, _ = select.select([self.port.sock], [], [], max(0.0, last + SERVICE_S - time.monotonic()))
            except (OSError, ValueError):
                return
            tick = False
            if r:
                for m in self.port.recv_all():
                    if m[0] == "t":
                        tick = True
                        continue
                    try:
                        self._dispatch(m)
                    except Exception:  # noqa: BLE001
                        log.exception("control message %r", m[:1])
            now = time.monotonic()
            if tick or now - last >= SERVICE_S:
                last = now
                self._service(now)

    def _dispatch(self, m) -> None:
        kind = m[0]
        if kind == "reply":
            w = self._waits.get(m[1])
            if w is not None:
                w[1] = (m[2], m[3])
                w[0].set()
        elif kind == "ev":
            self.events.add(m[1], m[2])
        elif kind == "base_mute":
            b = self.base
            if b is not None and m[1] == self.gen:
                b.mute()
        elif kind == "base_close":
            with self.lock:
                b = self.base if m[1] == self.gen else None
                if b is not None:
                    self.base = None
            if b is not None:
                b.close(disable=True)
        elif kind == "fwd_estop":
            forward_estop(self.arm_https, self.swerve_target, m[1], self.events, base=m[2], arm=m[3],
                          skip=m[4] if len(m) > 4 else None)

    _last_tw = None
    _last_rx = 0.0

    def _service(self, t0: float) -> None:
        """The heartbeat, the twist to the swerve sender, the rows to the hub, the lease renewals and expiry, the
        server slot, the control process's heartbeat."""
        shm = self.shm
        if not self.freeze_heartbeat:
            shm.beats[ipc.SRV_HB] = t0
        try:
            tw = shm.twist.read()
            if tw is not None and (tw["gen"], tw["seq"]) != self._last_tw:
                self._last_tw = (tw["gen"], tw["seq"])
                b = self.base
                if b is not None and tw["gen"] == self.gen:
                    if tw["muted"]:
                        b.mute()
                    else:
                        b.send(tw["twist"])
            rows = shm.rows.read()
            if len(rows):
                self.hub.publish_rows(rows, "tick")
                self._stats["rows"] += len(rows)
            rx = shm.beats[ipc.RX_COUNT]
            if rx != self._last_rx:
                self._last_rx = rx
                tok = self.session_token
                if tok is not None:
                    try:
                        self.lease.renew(tok)
                    except Exception:  # noqa: BLE001 - lapsed: the control process holds
                        pass
            self.lease.expire_if_due()
            self._write_srv()
            self._watch_control(t0)
        except Exception:  # noqa: BLE001 - never let the service die
            log.exception("wbc service")
        dt = time.monotonic() - t0
        self._stats["pump_max_ms"] = max(self._stats["pump_max_ms"], dt * 1e3)

    _srv_last = None
    _srv_t = -math.inf

    def _write_srv(self, force: bool = False) -> None:
        b = self.base
        f = getattr(b, "_fail_since", None) if b is not None else None
        d = {"lease_held": self.lease.held, "gen": self.gen, "fail_since": f,
             "last_error": getattr(b, "last_error", None) if b is not None else None}
        with self._srv_lock:                         # one writer at a time (the pump, an enable)
            now = time.monotonic()
            if force or d != self._srv_last or now - self._srv_t > 0.1:
                self._srv_last, self._srv_t = d, now
                self.shm.srv.write(d)

    def _watch_control(self, now: float) -> None:
        if self.proc_fault is not None or self._stop.is_set():
            return
        if not self.proc.is_alive():
            self._proc_failed(f"the control process exited (code {self.proc.exitcode})")
            return
        if self._reconfiguring:                      # a slot change rebuilds the control process's model: no ticks
            return
        age = now - self.shm.beats[ipc.CTL_HB]
        held = self._enabling or self.base is not None or bool(self.arm_https)
        if held:                                     # the robot's leases held: the strict limit
            if age > self.cfg.ctl_heartbeat:
                self._proc_failed(f"no control process heartbeat for {age:.2f} s")
            return
        # disabled, nothing held: a stall (every node starting at once at boot) is not a fault; a dead one is
        if age > max(self.cfg.ctl_heartbeat, IDLE_HEARTBEAT_S):
            self._proc_failed(f"no control process heartbeat for {age:.2f} s (while disabled)")
        elif age > self.cfg.ctl_heartbeat:
            if not self._idle_stall:
                self._idle_stall = True
                self.events.add(f"control process heartbeat late ({age:.2f} s) while disabled: not a fault "
                                f"(nothing held; {IDLE_HEARTBEAT_S:.0f} s would be)", "warn")
        else:
            self._idle_stall = False

    def _proc_failed(self, reason: str) -> None:
        """The control process is lost: a fault (the base muted, the swerve and the arm disabled and released),
        latched until the node restarts."""
        with self.lock:
            if self.proc_fault is not None:
                return
            self.proc_fault = reason
            base, arm_https, self.base, self.arm_https = self.base, self.arm_https, None, {}
        if base is not None:
            base.mute()
        log.error("control process: %s", reason)
        self.events.add(f"FAULT: {reason}: the swerve and the arm are disabled and released; restart the node",
                        "error")
        self.port.send(("disable", None, f"server: {reason}"))       # if it is only stalled: it lets go too
        release_peers(arm_https, base, background=True)

    # -- commands ------------------------------------------------------------------------------------------

    def _call(self, kind: str, *args, timeout: float = 1.0):
        if self.proc_fault is not None:
            raise RequestError(503, f"the WBC control process is down ({self.proc_fault}): restart the node")
        if self.port is None:
            raise RequestError(503, "the WBC control process is not running")
        with self.lock:
            self._rid += 1
            rid = self._rid
            w = self._waits[rid] = [threading.Event(), None]
        try:
            if not self.port.send((kind, rid, *args)):
                raise RequestError(503, f"the control process's command channel refused {kind}")
            if not w[0].wait(timeout):
                raise RequestError(503, f"the control process did not answer {kind} within {timeout:g} s")
        finally:
            self._waits.pop(rid, None)
        ok, payload = w[1]
        if not ok:
            raise RequestError(payload[0], payload[1])
        return payload

    def profile_control(self, seconds: float, hz: float, folded: bool = False) -> dict:
        """``GET /debug/profile?process=control`` (common/sampler.py): sampled in the control process, by its own
        sampler thread; blocking for ``seconds`` (call from a worker thread)."""
        return sampler.control_window(self._prof_lock, lambda s, h, f, t: self._call("profile", s, h, f, timeout=t),
                                      self.shm.prof if self.shm is not None else None, seconds, hz, folded)

    def snap(self) -> dict:
        return (self.shm.snap.read() if self.shm is not None else None) or {}

    @property
    def enabled(self) -> bool:
        return bool(self.snap().get("enabled")) and self.proc_fault is None

    @property
    def state(self) -> str:
        if self.proc_fault is not None:
            return "fault"
        if self._enabling:
            return "enabling"
        return self.snap().get("state", "disabled")

    @property
    def armed(self) -> bool:
        return bool(self.snap().get("armed")) and self.proc_fault is None

    def acquire(self, client: str):
        token, info = self.lease.acquire(client)
        self.events.add(f"lease {info.lease_id} acquired by {info.client}")
        return token, info

    def renew(self, token):
        return self.lease.renew(token)

    def release(self, token) -> None:
        self.lease.release(token)

    def _client_lease_ended(self, reason: str) -> None:
        self.session_token = None
        if self.port is not None:
            self.port.send(("lease_ended", None, reason))
        en = self.enabled
        self.events.add(f"client lease {reason}" + (": holding (POST /disable releases the arm and base)"
                                                    if en else ""), "warn" if en else "info")

    def _estop_triggered(self, info: EStopInfo) -> None:
        self.events.add(f"E-STOP ({info.source}: {info.reason})", "error")

    def enable(self, token: Optional[str], parts=None) -> dict:
        """The arm and swerve leases together (rolled back on any failure), both enabled; then the control
        process opens the arm's joint channel and seeds the commands. Blocking. ``parts``: None (every part) or
        ``["base"]`` (the swerve alone; ``enable_parts``)."""
        base_only = enable_parts(parts, self.ees, self.swerve_target is None)
        self.lease.check(token)
        if self.estop.active:
            raise RequestError(409, "e-stop is latched; clear it first (POST /estop/clear)")
        if self.proc_fault is not None:
            raise RequestError(503, f"the WBC control process is down ({self.proc_fault}): restart the node")
        with self.lock:
            st = self.state
            if self._enabling or self.enabled or st == "enabling":
                raise RequestError(409, f"already {st}; disable first")
            if self._reconfiguring:
                raise RequestError(409, "the slots are changing; enable after")
            self._enabling = True
            holder = self.lease.info.client if self.lease.info else "anonymous"
        try:
            arm_targets = {} if base_only else self.arm_targets
            peers = open_peers(arm_targets, self.swerve_target, self.cfg, f"wbc ({holder})",
                               {e: len(self.model.arm_q[e]) for e in arm_targets}, self.events,
                               self.snap().get("kp_source") or "the arm's default profile")
            try:
                with self.lock:
                    self.gen += 1
                    self.base, self.arm_https = peers.base, dict(peers.arm_http)
                    gen = self.gen
                self._write_srv(force=True)
                arms = {e: {"token": h.token, "lease": peers.arm_lease.get(e), "tcp": peers.tcp.get(e),
                            "kp": None if peers.kp.get(e) is None else [float(x) for x in peers.kp[e]],
                            "kp_source": peers.kp_source.get(e)} for e, h in peers.arm_http.items()}
                out = self._call("enable", {
                    "arms": arms, "base_lease_id": peers.base.lease_id if peers.base is not None else None,
                    "gen": gen, "holder": holder, "base_only": base_only}, timeout=3.0)
            except BaseException:
                with self.lock:
                    self.base, self.arm_https = None, {}
                release_peers(peers.arm_http, peers.base, background=False)
                raise
            for e, tcp in peers.tcp.items():
                self.model.set_tcp(e, tcp)                      # this side's copy (/state's model)
        finally:
            self._enabling = False
        try:                                                    # the client's lease lapsed meanwhile: roll back
            self.lease.check(token)
        except RequestError:
            self.disable("the client lease lapsed during the enable")
            raise RequestError(409, "the client lease lapsed during the enable: rolled back (disabled)") from None
        return out["status"]

    def disable(self, reason: str = "requested", token: Optional[str] = None, check: bool = False) -> dict:
        if check:
            self.lease.check(token)
        with self.lock:
            base, arm_https = self.base, self.arm_https
            self.base, self.arm_https = None, {}
        if base is not None:
            base.mute()              # disable coasts: no further twist (no zero twist), then the swerve disables
        try:
            out = self._call("disable", reason, timeout=1.0)   # a last hold to the arm, its channel closed
        except RequestError:
            out = {"enabled": False, "was_enabled": base is not None or bool(arm_https)}
        release_peers(arm_https, base, background=True)
        return out

    def trigger_estop(self, reason: str, source: str) -> dict:
        """Anyone. The base muted here at once; the control process stops tracking (disarm, the arm held at its
        commanded joints); then the e-stop to the arm and the swerve IN PARALLEL; then disable."""
        info = self.estop.trigger(reason, source)
        b = self.base
        if b is not None:
            b.mute()                                 # the base gets NOTHING more (no zero twist: it coasts)
        try:
            self._call("estop", reason, timeout=self.ESTOP_ACK_S)
        except RequestError as e:
            self.events.add(f"e-stop: the control process did not confirm ({e}); forwarding anyway", "error")
        fw = estop_fanout(self.arm_https, self.arm_targets, self.swerve_target, reason, source, self.events,
                          self.ESTOP_JOIN_S)
        out = {"latched": True, "reason": info.reason, "source": info.source, "forwarded": fw}
        self.disable(f"e-stop ({reason or 'no reason'})")
        return out

    def clear_estop(self, token: Optional[str]) -> None:
        self.lease.check(token)
        self.estop.clear()
        if self.proc_fault is None:
            self._call("estop_clear")
        self.events.add("e-stop cleared (the arm's and the swerve's are cleared there)")

    def open_session(self, token: Optional[str]) -> dict:
        self.lease.check(token)
        out = self._call("session", token)
        self.session_token = token
        return {"session": out["session"], "udp_port": self.ready.get("udp_port"),
                "unix_socket": self.ready.get("unix_socket"), "arm_seq": out["arm_seq"]}

    def disarm(self, reason: str = "", source: str = "") -> dict:
        why = "POST /disarm" + (f" ({source})" if source else "") + (f": {reason}" if reason else "")
        return self._call("disarm", why)

    def set_hints(self, token: Optional[str], doc: dict) -> dict:
        self.lease.check(token)
        h = parse_hints(doc, self.cfg, self.ees, POSTURES, {e: len(self.model.arm_q[e]) for e in self.ees})
        return self._call("hints", h)

    def get_hints(self) -> dict:
        sn = self.snap()
        return hints_doc(sn["hints"], sn["in_force"])

    def get_config(self) -> dict:
        return config_doc(self.cfg, self.base)

    def set_ctl_settings(self, changes: dict):
        """As ``WbcNode.set_ctl_settings``, applied by the control process's controller (422 / 404 from it)."""
        try:
            out = self._call("ctl_settings", dict(changes))
        except RequestError as e:
            if e.status == 422:
                raise ValueError(str(e)) from None
            raise
        self.ctl_settings = {**(self.ctl_settings or {}), **changes}
        return out

    def set_config(self, changes: dict) -> dict:
        """As ``WbcNode.set_config``: validated here (the control state from its snapshot), the swerve's limits
        pushed, then applied by the control process (which checks again that the base is still)."""
        changes = dict(changes or {})
        sn = self.snap()
        with self.lock:
            base = self.base
            hard = getattr(base, "hard", None) or {} if base is not None else {}
            new = validate_config(self.cfg, changes, bool(sn.get("enabled")), sn.get("base_twist", (0, 0, 0)),
                                  sn.get("kp"), sn.get("max_lead"), hard)
            old = self.cfg
            push = bool(sn.get("enabled")) and base is not None and (
                (new.max_speed, new.max_omega) != (old.max_speed, old.max_omega))
        if push:
            base.client.set_limits(new.max_speed, new.max_omega)
        try:
            out = self._call("config", changes)
        except RequestError as e:
            if push and base is not None and base.client is not None:
                try:
                    base.client.set_limits(old.max_speed, old.max_omega)
                except Exception:  # noqa: BLE001
                    pass
            if e.status == 422:
                raise ValueError(str(e)) from None
            raise
        self.cfg = out["cfg"]
        return self.get_config()

    # -- state ---------------------------------------------------------------------------------------------

    def status(self) -> dict:
        sn = self.snap()
        return {"state": self.state, "enabled": self.enabled, "fault": self.proc_fault or sn.get("fault"),
                "armed": self.armed, "parts": sn.get("parts") if self.enabled else None}

    def state_dict(self) -> dict:
        now = self.clock()
        sn = dict(self.snap())
        if not sn:
            raise RequestError(503, "the WBC control process has not published its state yet")
        if self.proc_fault is not None:
            sn.update(state="fault", enabled=False, armed=False, fault=self.proc_fault,
                      disarm_reason=f"fault: {self.proc_fault}")
        elif self._enabling:
            sn["state"] = "enabling"
        base = self.base
        last = self.hub.recent(1, "tick") if self.hub else []
        try:
            slots = self.slots_doc()
        except RequestError:
            slots = None
        srv = {"estop": self.estop.info, "lease": self.lease.info, "arm_target": self.arm_target,
               "arm_targets": dict(self.arm_targets), "slots": slots,
               "swerve_target": self.swerve_target, "model": model_doc(self.model, self.model_info, self.model_error),
               "base": base_doc(base),
               "inputs": {k: u.status() for k, u in self.inputs.items()},
               "latest": ({k: (v if math.isfinite(v) else None) for k, v in zip(self.fields, last[0].tolist())}
                          if len(last) else None),
               "events": self.events.list()[-30:]}
        doc = state_document(sn, now, srv)
        shm = self.shm
        doc["process"] = {
            "mode": "process", "pid": self.ready.get("pid"),
            "alive": bool(self.proc is not None and self.proc.is_alive()), "fault": self.proc_fault,
            "heartbeat_age": None if shm is None else round(time.monotonic() - shm.beats[ipc.CTL_HB], 4),
            "snapshot_age": round(now - sn["t"], 4),
            "rows_dropped": None if shm is None else shm.rows.dropped,
            "commands_dropped": None if self.port is None else self.port.dropped,
            "pump_max_ms": round(self._stats["pump_max_ms"], 3)}
        return doc
