"""The quest_teleop node with its teleop in its own process (``--control process``, the default; docs/quest_teleop_node.md
"Processes"): the server process's side.

``ProcQuestTeleopNode`` has ``QuestTeleopNode``'s request API (server.py serves either). The teleop's own path (the
headset reader, the WBC stream, the loop with the gate, the latch, the cores and the datagrams, the WBC client and its
lease renewals) runs in the control process (control_proc.py) at SCHED_FIFO PRIO_TELEOP on the robot, alone with its
interpreter. Here, in the server process: HTTP, the page, SSE and the rows, the event log, the episodes (A / B and
the aborts arrive as messages), the recorder, the haptics (the levels from the control process's live state, the
ack from its forwarded haptics block; the arm streams here), the sim aids, the operator profiles and the wrist
calibration (headset frames forwarded only while it collects), the operator stream (frames, datagrams and hint
records forwarded only while someone subscribes), quest up / down, the WBC poll and its watchdog, and the e-stop,
which goes from here to the arm, the swerve and the WBC directly (it works with the control process gone).

Start / stop are orchestrated here as in-process (the operator profile, the sim reset, the recorder, the events); their
WBC part is a command. The teleop's settings are commands. /state: the control process's snapshot (``SNAP_HZ`` while
read) with this side's parts, as in-process; ``process`` adds each process's CPU and the IPC's health.

Failure handling: the control process gone, or its heartbeat missing for ``KILL_S`` (it is killed): teleop is stopped
here (the episode aborted, the recorder stopped, the WBC disabled and its lease released with the token the start
returned: the WBC disarms on stale input by itself first), an error event, and a new control process is started
(at most ``MAX_RESTARTS`` in ``RESTART_WINDOW_S``; then /state ``process.control.fault`` until the node restarts).
A heartbeat missing for ``STALL_S`` is reported (an event, /state).
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import multiprocessing
import os
import select
import shutil
import threading
import time
from collections import deque
from typing import Optional

from ..common.client import NodeClient
from ..common.lease import RequestError
from . import ipc
from .client import LocalWbcClient
from .node import CLIENT_NAME, FIELDS, HeadsetMonitor, QuestTeleopNode, log

START_TIMEOUT_S = 30.0          # the control process's start (imports)
STALL_S = 1.0                   # no heartbeat this long: reported
KILL_S = 5.0                    # ... this long: killed, restarted
RESTART_DELAY_S = 1.0
MAX_RESTARTS = 5
RESTART_WINDOW_S = 60.0
PUMP_S = 0.02                   # the server's IPC thread wakes at least this often (rows, haptics, the watch)
SNAP_STALE_S = 0.25             # /state asks for a fresh snapshot when the newest is older
CALL_S = {"switch": 60.0, "start": 30.0, "stop": 15.0, "wbc": 8.0, "set": 5.0, "latch": 2.0, "snapshot": 0.5}


class _StreamView:
    """``WbcStream``'s face (``latest``, ``last_error``) from the control process's ``wbc`` slot."""

    def __init__(self, node: "ProcQuestTeleopNode"):
        self.node = node

    def latest(self):
        v = self.node._read("wbc")
        return (None, None) if v is None else (v[1], v[0])

    @property
    def last_error(self):
        return ((self.node._snap().get("cs") or {}).get("stream") or {}).get("stream_error")


class _NoReader:
    connected = False
    counts: dict = {}
    last_error = None
    last_body_error = None


class _MonitorView:
    """``HeadsetMonitor``'s face for this side (the snapshot's ``headset``; no snapshot: a link with nothing on it);
    frames are the control process's."""
    last = None

    def __init__(self, node: "ProcQuestTeleopNode"):
        self.node = node
        self.empty = HeadsetMonitor(_NoReader())

    def snapshot(self, now: float) -> dict:
        return (self.node._snap().get("cs") or {}).get("headset") or self.empty.snapshot(now)

    def battery(self) -> dict:
        return self.snapshot(0.0).get("battery") or {"pct": None}

    def get(self, timeout=None):
        return None

    def drain(self) -> list:
        return []


class _LatchProxy:
    """The latch as a sim reset (episodes.py) uses it: ``armed`` as at the button press; the rest are commands, sent
    without waiting (the button is handled on the IPC thread; the control process applies them in order)."""

    def __init__(self, node: "ProcQuestTeleopNode", armed: bool):
        self.node, self.armed = node, armed

    @property
    def inhibit(self):
        return None

    @inhibit.setter
    def inhibit(self, value) -> None:
        self.node._tell("latch", "inhibit", value)

    def disarm(self, reason: str, *a, **k) -> None:
        self.node._tell("latch", "disarm", reason)

    @property
    def disabled_by_client(self) -> bool:
        return bool(self.node._live().get("dbc"))

    @disabled_by_client.setter
    def disabled_by_client(self, value: bool) -> None:
        self.node._tell("latch", "dbc", bool(value))


class _ClientView:
    def __init__(self, node, armed: bool):
        self.latch = _LatchProxy(node, armed)


class _WbcProxy:
    """The control process's WBC client for a sim reset: enable / disable (its lease)."""

    def __init__(self, node: "ProcQuestTeleopNode"):
        self.node = node

    def enable(self):
        return self.node._call("wbc", "enable")

    def disable(self):
        return self.node._call("wbc", "disable")


class ProcQuestTeleopNode(QuestTeleopNode):
    """``QuestTeleopNode`` with its teleop in the control process (module docstring)."""

    def __init__(self, wbc: str = "qp_wbc", *, log_level: int = logging.INFO, **kw):
        self.shm: Optional[ipc.Shared] = None
        self._cfg0 = None
        super().__init__(wbc, **kw)
        if kw.get("clock") not in (None, time.monotonic):
            raise ValueError("the control process uses time.monotonic: no other clock")
        factory = kw.get("wbc_client_factory", LocalWbcClient)
        self._ctl_kw = {"wbc": wbc, "quest_host": self.quest_host, "quest_port": self.quest_port,
                        "ssh_host": self.ssh_host, "stale_s": self.stale_s, "max_latency": self.max_latency,
                        "min_rate": self.min_rate, "name": self.name, "hands_override": self.hands_override,
                        "wbc_client_factory": factory, "estimator": None}
        self.log_level = log_level
        self.stream = _StreamView(self)
        self.monitor = _MonitorView(self)
        self.reader = None
        self.proc = None
        self.port: Optional[ipc.Port] = None
        self.data_port: Optional[ipc.Port] = None
        self.dir: Optional[str] = None
        self.ready: dict = {}
        self.ctl_fault: Optional[str] = None       # latched: no more restarts
        self.ctl_lost: Optional[str] = None        # the newest loss (restarted since, or not)
        self.restarts: deque = deque()
        self.restart_count = 0
        self._stalled = False
        self._token: Optional[str] = None          # the WBC lease of the running teleop (the failsafe release)
        self._rid = 0
        self._waits: dict = {}
        self._wlock = threading.Lock()
        self._want_frames: Optional[bool] = None
        self._proc_lock = threading.RLock()
        self._closing = False
        self._data_stats = {"frames": 0, "records": 0, "messages": 0, "bad": 0}
        self._pump_max_ms = 0.0
        self._lag = (None, 0.0)                    # an event's delay through the data channel: last, max (ms)
        self.oplog.on_subscribers = lambda n: None   # the pump sees the count (no call from the event loop)

    # -- what lives in the control process -------------------------------------------------------------------

    @property
    def cfg(self):
        sn = self._snap()
        c = sn.get("cfg")
        return c if c is not None else self._cfg0

    @cfg.setter
    def cfg(self, value) -> None:
        self._cfg0 = value

    @property
    def wbc(self):
        return _WbcProxy(self) if self.phase == "running" else None

    @wbc.setter
    def wbc(self, value) -> None:
        pass

    _rlock = threading.Lock()      # (per process) a slot's reader caches its last value: one reader at a time

    def _read(self, name: str):
        shm = getattr(self, "shm", None)
        if shm is None:
            return None
        with self._rlock:
            if self.shm is not shm:
                return None
            slot = getattr(shm, name, None)
            try:
                return slot.read() if slot is not None else None
            except (ValueError, TypeError):           # closed meanwhile (a restart)
                return None

    def _snap(self) -> dict:
        return self._read("snap") or {}

    def _live(self) -> dict:
        return (self._read("live") if self._alive() else None) or {}

    def _alive(self) -> bool:
        p = self.proc
        return bool(p is not None and p.is_alive() and self.ready)

    # -- lifecycle -------------------------------------------------------------------------------------------

    def start(self) -> None:
        self._spawn(self._params())
        for target, name in ((self._pump, "quest-ipc"), (self._poll_wbc, "wbc-poll")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        if self.aids is not None:
            self.aids.start()
        if self.autostart:
            t = threading.Thread(target=self._autostart, name="quest-autostart", daemon=True)
            t.start()
            self._threads.append(t)
        self.events.add(f"headset stream {self.quest_host}:{self.quest_port}, ssh host {self.ssh_host!r}, "
                        f"WBC {self.wbc_target}; teleop in its own process (pid {self.ready.get('pid')})")

    def _params(self) -> dict:
        """The control process's: its node's arguments with the teleop's settings as they are now (a restart keeps
        them: the configured hand mapping, the mode, the resume tiers, the top speed)."""
        sn = self._snap()
        cfg = sn.get("cfg") or self._cfg0
        cfg = dataclasses.replace(cfg)
        hc = sn.get("hands_cfg") or self._hands_cfg
        cfg.hand, cfg.ee, hands, cfg.mirror, cfg.head_walk = hc
        cfg.hands = dict(hands) if hands else None
        cfg.base = True
        return {**self._ctl_kw, "cfg": cfg, "resume": sn.get("resume") or self.resume}

    def _spawn(self, node_params: dict) -> None:
        """A control process (waits until it runs). RuntimeError when it does not start."""
        from .control_proc import control_main
        self.dir = ipc.runtime_dir()
        self.shm = ipc.Shared(os.path.join(self.dir, "shm"), len(FIELDS), create=True)
        self.shm.beats[ipc.SRV_HB] = time.monotonic()
        socks = {k: os.path.join(self.dir, f"{k}.sock") for k in ("srv", "ctl", "srvd", "ctld")}
        self.port = ipc.Port(socks["srv"], socks["ctl"])
        self.data_port = ipc.Port(socks["srvd"], socks["ctld"])
        params = {"shm": self.shm.path, "width": len(FIELDS), "srv_sock": socks["srv"], "ctl_sock": socks["ctl"],
                  "srv_data_sock": socks["srvd"], "ctl_data_sock": socks["ctld"], "ppid": os.getpid(),
                  "log_level": self.log_level, "node": node_params}
        ctx = multiprocessing.get_context("spawn")
        self.proc = ctx.Process(target=control_main, args=(params,), name=f"{self.name}-control", daemon=True)
        self.ready = {}
        self._want_frames = None
        self.proc.start()
        try:
            self._wait_ready()
        except BaseException:
            self._cleanup()
            raise
        self._stalled = False

    def _wait_ready(self) -> None:
        end = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < end:
            if not self.proc.is_alive():
                raise RuntimeError(f"the quest_teleop control process exited at start (code {self.proc.exitcode})")
            self.shm.beats[ipc.SRV_HB] = time.monotonic()
            r, _, _ = select.select([self.port.sock], [], [], 0.05)
            if not r:
                continue
            for m in self.port.recv_all():
                if m[0] == "ready":
                    if not m[1]:
                        raise RuntimeError(f"the quest_teleop control process failed to start: {m[2]}")
                    self.ready = m[2]
                    return
        raise RuntimeError(f"the quest_teleop control process did not start within {START_TIMEOUT_S:g} s")

    def _cleanup(self) -> None:
        p = self.proc
        if p is not None and p.is_alive():
            p.kill()
            p.join(1.0)
        ports, shm, d = (self.port, self.data_port), self.shm, self.dir
        self.port = self.data_port = None            # readers see nothing from here on, then it is closed
        with self._rlock:
            self.shm, self.dir = None, None
        for port in ports:
            if port is not None:
                port.close()
        if shm is not None:
            shm.close()
        if d:
            shutil.rmtree(d, ignore_errors=True)

    def close(self) -> None:
        self._closing = True
        self.stop_teleop("node shutting down")
        if self.recorder is not None:
            self.recorder.close()
        if self.aids is not None:
            self.aids.close()
        self._stop.set()
        for t in self._threads:
            t.join(2)
        self.haptics.close()
        with self._proc_lock:
            p = self.proc
            if p is not None and self.port is not None:
                self.port.send(("exit", None))
                p.join(3.0)
                if p.is_alive():
                    p.terminate()
                    p.join(2.0)
            self._cleanup()
        self.eventlog.close()

    # -- commands --------------------------------------------------------------------------------------------

    def _call(self, kind: str, *args, timeout: Optional[float] = None):
        if self.ctl_fault is not None:
            raise RequestError(503, f"the teleop's control process is down ({self.ctl_fault}): restart the node")
        port = self.port
        if port is None or not self._alive():
            raise RequestError(503, "the teleop's control process is not running" +
                               (f" ({self.ctl_lost})" if self.ctl_lost else ""))
        with self._wlock:
            self._rid += 1
            rid = self._rid
            w = self._waits[rid] = [threading.Event(), None]
        t = CALL_S.get(kind, 5.0) if timeout is None else timeout
        try:
            if not port.send((kind, rid, *args)):
                raise RequestError(503, f"the control process's command channel refused {kind}")
            if not w[0].wait(t):
                raise RequestError(503, f"the control process did not answer {kind} within {t:g} s")
        finally:
            with self._wlock:
                self._waits.pop(rid, None)
        ok, payload = w[1]
        if ok:
            return payload
        etype, status, msg = payload
        if etype == "ValueError":
            raise ValueError(msg)
        if etype == "KeyError":
            raise KeyError(msg)
        raise RequestError(status or 500, msg)

    def set_stream_host(self, host: str) -> None:
        """The control process reads the headset from ``host`` from now on (a restart too)."""
        self.quest_host = host
        self._ctl_kw["quest_host"] = host
        self._tell("stream_host", host)

    def _tell(self, kind: str, *args) -> None:
        """A command without waiting for its answer (the control process logs a refusal)."""
        port = self.port
        if port is None or not self._alive() or not port.send((kind, None, *args)):
            log.warning("%s %s: the control process is not there", kind, args[:1])

    def _fail_waits(self, why: str) -> None:
        with self._wlock:
            waits = list(self._waits.values())
        for w in waits:
            w[1] = (False, ("RequestError", 503, why))
            w[0].set()

    def _control_start(self, wrist) -> dict:
        out = self._call("start", wrist, self.wbc_target)
        self._token = out.get("token")
        return out

    def _set_target(self, target: str) -> None:
        """The controller in force: here (the poll, the e-stop, the failsafe) and for a restarted control process;
        the control process's own follows with each start / switch."""
        self.wbc_target = target
        self._ctl_kw["wbc"] = target

    def _control_switch(self, target: str) -> dict:
        out = self._call("switch", target)
        if out.get("running"):
            self._token = out.get("token") or self._token
        else:
            self._token = None
        return out

    def _latch_tier(self):
        return self._live().get("tier")

    def _control_detach(self):
        return None

    def _control_stop(self, handles) -> dict:
        try:
            out = self._call("stop")
        except RequestError as e:
            out = {"problems": [f"the control process: {e}"], "engagements": 0}
        self._token = None
        return out

    def _set(self, name: str, *args):
        return self._call("set", name, *args)

    def set_mode(self, mode: str) -> dict:
        return self._set("set_mode", mode)

    def set_mirror(self, mode: str) -> dict:
        out = self._set("set_mirror", mode)
        h = self._hands_cfg
        self._hands_cfg = (h[0], h[1], h[2], out.get("configured", mode), h[4])
        return out

    def set_elbow_hint(self, on: bool) -> dict:
        return self._set("set_elbow_hint", bool(on))

    def set_hint_source(self, source: str) -> dict:
        return self._set("set_hint_source", source)

    def set_tether(self, on: bool) -> dict:
        return self._set("set_tether", bool(on))

    def set_twist_source(self, source: str) -> dict:
        return self._set("set_twist_source", source)

    def set_headless(self, on: bool) -> dict:
        return self._set("set_headless", bool(on))

    def set_resume(self, enabled=None, grace_s=None, hold_max_s=None, classes=None) -> dict:
        return self._set("set_resume", enabled, grace_s, hold_max_s, classes)

    def set_top_speed(self, max_speed=None, max_omega=None) -> dict:
        return self._set("set_top_speed", max_speed, max_omega)

    @property
    def resume(self):
        return self._snap().get("resume") or self._resume0

    @resume.setter
    def resume(self, value) -> None:
        self._resume0 = value

    # -- the teleop as this side's parts see it --------------------------------------------------------------

    def client_state(self) -> str:
        if self.phase in ("starting", "stopping"):
            return self.phase
        if self.phase != "running":
            return "stopped"
        return self._live().get("cs") or "waiting"

    def teleop_running(self) -> bool:
        return self.phase == "running" and bool(self._live().get("running"))

    def teleop_armed(self) -> bool:
        return bool(self._live().get("armed"))

    def engaged_hands(self) -> dict:
        return dict(self._live().get("engaged") or {})

    def operator_input_active(self) -> bool:
        lv = self._live()
        return bool(lv.get("active_input", True))

    def _disabled_by_x(self) -> bool:
        return bool(self._live().get("dbc"))

    def pairing_info(self):
        if self.phase == "running":
            p = self._live().get("pairing")
            if p is not None:
                return p
        return super().pairing_info()

    def swivel_info(self):
        return ((self._snap().get("cs") or {}).get("teleop") or {}).get("swivel")

    def control_state(self, now: float) -> dict:
        shm = self.shm
        if shm is not None:
            try:
                shm.beats[ipc.SNAP_WANT] = now
            except (TypeError, ValueError):
                pass
        sn = self._snap()
        if self._alive() and (not sn or now - sn.get("t", -1e9) > SNAP_STALE_S) and not _in_event_loop():
            try:
                self._call("snapshot")
                sn = self._snap()
            except RequestError:
                pass
        cs = dict(sn.get("cs") or {})
        if "headset" not in cs:                       # no control process yet (a restart): the stopped shapes
            cs["headset"] = self.monitor.snapshot(now)
        tp = dict(cs.get("teleop") or (QuestTeleopNode.teleop_info(self) if self.phase != "running" else {}))
        running = self.phase == "running"
        tp.update(phase=self.phase, state=self.client_state(), stop_reason=self.stop_reason,
                  operator=self.operator_active if running else None,
                  started_at=self.started_at if running else None)
        if not running:
            tp.update(armed=False, sending=False)
        cs["teleop"] = tp
        cs["snapshot"] = sn
        return cs

    def teleop_info(self) -> dict:
        return self.control_state(self.clock())["teleop"]

    def process_info(self, cs: dict) -> dict:
        sn = cs.get("snapshot") or {}
        shm = self.shm
        now = time.monotonic()
        try:
            hb = None if shm is None or not self.ready else round(now - shm.beats[ipc.CTL_HB], 4)
        except (TypeError, ValueError):               # closed meanwhile (a restart)
            hb = None
        ctl = {**(cs.get("cpu") or {}), "pid": self.ready.get("pid"), "alive": self._alive(),
               "heartbeat_age": hb, "stalled": self._stalled, "snapshot_age":
               None if not sn else round(self.clock() - sn.get("t", 0.0), 4),
               "restarts": self.restart_count, "lost": self.ctl_lost, "fault": self.ctl_fault,
               "ipc": sn.get("ipc"), "data": sn.get("data"), "frames_forwarded": sn.get("want_frames")}
        srv = {**self.cpu.info(), "pump_max_ms": round(self._pump_max_ms, 3),
               "event_lag_ms": {"last": self._lag[0], "max": self._lag[1]},
               "commands_dropped": None if self.port is None else self.port.dropped,
               "rows_dropped": getattr(getattr(shm, "rows", None), "dropped", None), "data": dict(self._data_stats)}
        return {"mode": "process", "server": srv, "control": ctl}

    def state(self) -> dict:
        now = self.clock()
        cs = self.control_state(now)
        doc = self._state_doc(now, cs)
        sn = cs.get("snapshot") or {}
        if self.error is None and sn.get("error") and self.phase == "running":
            doc["error"] = sn["error"]
        oc = sn.get("oplog") or {}
        doc["oplog"]["records"] = {**oc, "event": self.oplog.counts.get("event", 0)}
        if self.ctl_fault or self.ctl_lost:
            doc["error"] = doc["error"] or f"control process: {self.ctl_fault or self.ctl_lost}"
        return doc

    # -- the server's IPC threads ----------------------------------------------------------------------------

    def _pump(self) -> None:
        """The replies, the data channel (the messages and records, in order), the rows, the
        heartbeats, the haptics' levels, the data channel on / off, the control process's watch."""
        while not self._stop.is_set():
            port, data = self.port, self.data_port
            if port is None or data is None:
                self._stop.wait(0.1)
                continue
            try:
                r, _, _ = select.select([port.sock, data.sock], [], [], PUMP_S)
            except (OSError, ValueError):            # closed meanwhile (a restart)
                self._stop.wait(0.05)
                continue
            with self._proc_lock:                    # (a restart's cleanup and spawn wait for this pass)
                if self.port is port and self.shm is not None:
                    self._pump_once(port, data, self.shm, r)

    def _pump_once(self, port: ipc.Port, data: ipc.Port, shm: ipc.Shared, r: list) -> None:
        t0 = time.monotonic()
        try:
            if port.sock in r:
                for m in port.recv_all():
                    if m[0] == "reply":
                        with self._wlock:
                            w = self._waits.get(m[1])
                        if w is not None:
                            w[1] = (m[2], m[3])
                            w[0].set()
            if data.sock in r:
                self._data(data)
            with self._rlock:
                rows = shm.rows.read()
            if len(rows):
                self.hub.publish_rows(rows, "tick")
                self.latest = {k: (v if math.isfinite(v) else None) for k, v in zip(FIELDS, rows[-1].tolist())}
            shm.beats[ipc.SRV_HB] = t0
            self._frames_wanted()
            try:
                self.haptics.update(self.clock())
            except Exception:  # noqa: BLE001 (feedback never stops the pump)
                log.exception("haptics")
            self._watch_control(t0)
        except Exception:  # noqa: BLE001 - never let the pump die
            log.exception("quest_teleop IPC")
        self._pump_max_ms = max(self._pump_max_ms, (time.monotonic() - t0) * 1e3)

    def _data(self, port: ipc.Port) -> None:
        """The control process's messages and records, in order (handled here: nothing waits for the control process
        on this thread; a sim reset's WBC calls run on its own)."""
        for _ in range(2000):
            try:
                batch = port.sock.recv(port.BUF)
            except (BlockingIOError, InterruptedError, OSError):
                return
            for b in ipc.split_batch(batch):
                self._record(b)

    def _record(self, b: bytes) -> None:
        try:
            kind, a, raw = ipc.unpack(b)
        except Exception:  # noqa: BLE001
            self._data_stats["bad"] += 1
            return
        try:
            if kind == "headset":
                self._data_stats["frames"] += 1
                self._on_headset_frame(a, json.loads(raw))
            elif a[0] == "rec":
                self._data_stats["records"] += 1
                r = a[1]
                if r.get("type") == "headset":
                    self._on_headset_frame(r["t_rx"], r["frame"])
                else:
                    self.oplog.publish(r)
            else:
                self._data_stats["messages"] += 1
                self._dispatch(a)
        except Exception:  # noqa: BLE001
            log.exception("control message %r", a[:1] if isinstance(a, tuple) else kind)

    def _on_headset_frame(self, t_rx: float, frame: dict) -> None:
        """A forwarded headset frame (only while wanted): the operator stream, the wrist calibration. The haptics'
        ack comes with the ``hb`` messages (every change of the block, whether frames are forwarded or not)."""
        if self.oplog.subscribers:
            self.oplog.headset(t_rx, frame)
        self.calib.on_frame(t_rx, frame)

    def _frames_wanted(self) -> None:
        want = bool(self.oplog.subscribers) or self.calib.state == "collecting"
        if want != self._want_frames and self._alive():
            if self.port.send(("frames", None, want)):
                self._want_frames = want

    def _dispatch(self, m) -> None:
        kind = m[0]
        if kind == "ev":
            self.events.add(m[1], m[2])
        elif kind == "emit":
            lag = time.monotonic() - m[3]             # the event happened -> here (the channel's delay)
            self._lag = (round(lag * 1e3, 2), max(self._lag[1], round(lag * 1e3, 2)))
            self.emit(m[1], m[2], t=m[3])
        elif kind == "enabled":
            self.set_enabled(m[1], m[2])
        elif kind == "fault":
            QuestTeleopNode._fault(self, m[1])
        elif kind == "abort":
            self.episodes.abort(m[1], m[2])
        elif kind == "button":
            self.episodes.on_button(m[1], _ClientView(self, m[2]))
        elif kind == "auto_stop":
            if m[2] and self.phase == "running":
                self.error = m[2]
            if self.phase == "running":
                self._auto_stop(m[1])
        elif kind == "changed":
            self.hub.state_changed()
        elif kind == "hb":
            self.haptics.on_frame(m[1], {"haptics": m[2]} if m[2] is not None else {})

    # -- the control process's health ------------------------------------------------------------------------

    def _watch_control(self, now: float) -> None:
        if self._closing or self.ctl_fault is not None or not self.ready:
            return
        p = self.proc
        if p is None:
            return
        if not p.is_alive():
            self._lost(f"the control process exited (code {p.exitcode})")
            return
        age = now - self.shm.beats[ipc.CTL_HB]
        if age > KILL_S:
            p.kill()
            self._lost(f"no control process heartbeat for {age:.1f} s (killed)")
        elif age > STALL_S and not self._stalled:
            self._stalled = True
            self.events.add(f"the teleop's control process is stalled ({age:.1f} s without a heartbeat): the WBC "
                            f"holds on stale input", "error")
            self.hub.state_changed()
        elif age <= STALL_S and self._stalled:
            self._stalled = False
            self.events.add("the teleop's control process runs again", "warn")

    def _lost(self, reason: str) -> None:
        """The control process is gone: teleop stopped here, the WBC let go, then a new control process (in a
        thread: the pump goes on)."""
        with self._proc_lock:
            if not self.ready:
                return
            self.ready = {}
            self.ctl_lost = reason
        log.error("quest_teleop control process: %s", reason)
        self._fail_waits(f"the control process was lost ({reason})")
        threading.Thread(target=self._recover, args=(reason,), name="quest-ctl-recover", daemon=True).start()

    def _recover(self, reason: str) -> None:
        token = self._token
        self._token = None
        with self.lock:
            was = self.phase
            if was in ("running", "starting", "stopping"):
                self.phase, self.stop_reason = "stopped", f"control process lost: {reason}"
                self.mapping = None
        self.events.add(f"FAULT: the teleop's control process was lost ({reason})" +
                        (": teleop stopped, the WBC disabled and its lease released" if was == "running" else ""),
                        "error")
        if was == "running":
            self._failsafe_release(token)
            self.episodes.abort("fault", f"the teleop's control process was lost: {reason}")
            self.set_enabled(False, "control process lost")
            self.emit("teleop_stop", {"reason": f"control process lost: {reason}"})
            if self.recorder is not None:
                self.recorder.stop()
        self.hub.state_changed()
        with self._proc_lock:
            params = self._params()                  # the settings in force, from its last snapshot
            self._cleanup()
            if self._closing:
                return
            now = time.monotonic()
            while self.restarts and now - self.restarts[0] > RESTART_WINDOW_S:
                self.restarts.popleft()
            if len(self.restarts) >= MAX_RESTARTS:
                self.ctl_fault = f"{reason}; {MAX_RESTARTS} restarts within {RESTART_WINDOW_S:g} s"
                self.events.add(f"the teleop's control process is not restarted again ({self.ctl_fault}): restart "
                                "the node", "error")
                self.hub.state_changed()
                return
        self._stop.wait(RESTART_DELAY_S)
        with self._proc_lock:
            if self._closing:
                return
            self.restarts.append(time.monotonic())
            self.restart_count += 1
            try:
                self._spawn(params)
                self.events.add(f"the teleop's control process restarted (pid {self.ready.get('pid')}); Start "
                                "teleop again", "warn")
            except Exception as e:  # noqa: BLE001
                self.ctl_fault = f"restart failed: {e}"
                self.events.add(f"the teleop's control process did not restart: {e}", "error")
        self.hub.state_changed()

    def _failsafe_release(self, token: Optional[str]) -> None:
        """The lost control process's WBC lease: disable and release (the token from its start)."""
        if not token:
            return
        try:
            with NodeClient.for_instance(self.wbc_target, timeout=2.0) as c:
                c.headers["X-Lease-Token"] = token
                for method, path in (("post", "/disable"), ("delete", "/lease")):
                    try:
                        getattr(c, method)(path) if method == "delete" else c.post(path, {})
                    except Exception as e:  # noqa: BLE001
                        self.events.add(f"failsafe {method.upper()} {path} on the WBC: {e}", "warn")
        except Exception as e:  # noqa: BLE001
            self.events.add(f"failsafe release of the WBC lease: {e}", "warn")


def _in_event_loop() -> bool:
    """Called on an asyncio loop's thread (/state, SSE): never wait there for the control process (the newest
    snapshot it is; the read itself asks for them at SNAP_HZ)."""
    import asyncio
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def make_node(control: str = "process", **kw):
    """The node for ``--control``: ``process`` (``ProcQuestTeleopNode``) or ``thread`` (``QuestTeleopNode``)."""
    if control == "thread":
        kw.pop("log_level", None)
        return QuestTeleopNode(**kw)
    if control != "process":
        raise ValueError(f"--control must be process or thread, not {control!r}")
    return ProcQuestTeleopNode(**kw)


__all__ = ["ProcQuestTeleopNode", "make_node", "CLIENT_NAME"]
