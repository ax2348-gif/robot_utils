"""The quest_teleop node's control process (docs/quest_teleop_node.md "Processes"): the frame -> datagram path alone
with its interpreter.

``control_main`` is the spawned process's entry. It runs a ``ControlNode``: the very same ``QuestTeleopNode`` teleop
(the headset reader and its link monitor, the WBC stream, the loop: ``TeleopClient.step`` -> the gate, the latch,
the cores -> one datagram to the WBC's unix socket; the WBC client with its lease renewals and its HTTP actions)
with its surroundings swapped for the inter-process ones (ipc.py):

- events, the episode hooks (A / B, aborts), enable / disable, faults, auto stops: messages to the server process,
  which keeps the event log, the episodes, the recorder and the WBC poll;
- the rows: a ring; the state the server's parts need at once: the ``live`` slot (when it changes); the control
  side's /state: the ``snap`` slot; the newest WBC stream row: the ``wbc`` slot;
- the operator stream's records (each headset frame's line as received, each datagram, each hint record): the data
  channel, only while the server wants them (a subscriber, a wrist calibration); queued here, never blocking;
- the haptics block of the headset's frames (the ack of the pulses): a message when it changes.

Commands from the server (start, stop, the teleop's settings, the latch and the WBC for a sim reset, the data
channel on / off) arrive on the main thread, which waits on that socket; start, stop and the WBC calls (HTTP)
each run in a thread of their own, the rest in turn. Every loop iteration writes a heartbeat. The server's process
gone -> teleop stopped (the WBC disabled, its lease released) and this process ends.
"""
from __future__ import annotations

import errno
import gc
import logging
import os
import select
import signal
import sys
import threading
import time
from collections import deque
from typing import Optional

import numpy as np

from ..common.lease import RequestError
from . import ipc
from .node import QuestTeleopNode

log = logging.getLogger("quest_teleop")

AUTO_STOP_REPEAT_S = 1.0        # an auto stop's request repeated at most this often (the server stops once)
SLOW = ("start", "stop", "switch", "wbc", "set_top_speed")      # commands with HTTP: a thread each
SETTERS = ("set_mode", "set_mirror", "set_elbow_hint", "set_hint_source", "set_tether", "set_twist_source", "set_headless",
           "set_resume", "set_top_speed")
_UNSET = object()


class _Events:
    """The control process's event lines: each to the server's log."""

    def __init__(self, node: "ControlNode"):
        self.node = node

    def add(self, msg: str, level: str = "info") -> None:
        self.node.msg(("ev", msg, level))

    def list(self) -> list:
        return []


class _Hub:
    """The rows into the shared ring; a state change flagged, sent after the live slot is written."""

    def __init__(self, node: "ControlNode"):
        self.node = node

    def publish_rows(self, rows, channel=None) -> None:
        for r in np.atleast_2d(rows):
            self.node.shm.rows.write(r)

    def state_changed(self) -> None:
        self.node._changed = True


class _Episodes:
    """The episode hooks the loop calls (the server's ``Episodes``): forwarded."""
    episode_id = None
    state = "idle"
    task = ""
    estimator = None

    def __init__(self, node: "ControlNode"):
        self.node = node

    def abort(self, code: str, why: str = "") -> None:
        self.node.msg(("abort", code, why))

    def on_button(self, ev: str, client) -> None:
        lt = client.latch
        self.node.msg(("button", ev, bool(lt.armed), bool(lt.disabled_by_client)))


class _NoHaptics:
    """Haptics run in the server process (the levels from the live slot, the ack from the forwarded block)."""

    def update(self, now=None, force=False) -> None:
        pass

    def on_frame(self, t_rx, frame) -> None:
        pass

    def on_event(self, line) -> None:
        pass

    def close(self) -> None:
        pass


class DataSender:
    """The data channel's sending end: records queued (drop-oldest past ``ipc.DATA_QUEUE``, counted) and sent in
    batches (``ipc.pack_batch``; the loop flushes once per iteration) while the server's socket takes them
    (non-blocking: a full socket keeps them queued for the next flush)."""

    def __init__(self, port: ipc.Port):
        self.sock, self.peer = port.sock, port.peer
        self.q: deque = deque()
        self.sent = self.dropped = self.errors = self.batches = 0
        self.queued_max = 0
        self._lock = threading.Lock()

    def put(self, data: bytes) -> None:
        with self._lock:
            q = self.q
            q.append(data)
            if len(q) > ipc.DATA_QUEUE:
                q.popleft()
                self.dropped += 1
            if len(q) > self.queued_max:
                self.queued_max = len(q)

    def flush(self) -> None:
        with self._lock:
            q = self.q
            while q:
                n, size = 0, 0
                for r in q:
                    if n and size + 4 + len(r) > ipc.BATCH_BYTES:
                        break
                    n, size = n + 1, size + 4 + len(r)
                batch = [q[i] for i in range(n)]
                try:
                    self.sock.sendto(ipc.pack_batch(batch), self.peer)
                except (BlockingIOError, InterruptedError):
                    return
                except OSError as e:
                    if e.errno in (errno.ENOBUFS, errno.EAGAIN):     # macOS: a full unix datagram socket
                        return
                    self.errors += n                                # the server gone, too large: dropped
                else:
                    self.sent += n
                    self.batches += 1
                for _ in range(n):
                    q.popleft()

    def info(self) -> dict:
        return {"queued": len(self.q), "queued_max": self.queued_max, "sent": self.sent, "batches": self.batches,
                "dropped": self.dropped, "errors": self.errors}


class _OpLog:
    """The operator stream's control side: the datagrams and the hint records to the data channel while wanted."""

    def __init__(self, node: "ControlNode"):
        self.node = node
        self.counts = {"headset": 0, "sent": 0, "hint": 0}
        self.subscribers = 0

    def sent(self, t_send: float, datagram: dict) -> None:
        self.counts["sent"] += 1
        if self.node.want_frames:
            self.node.msg(("rec", {"type": "sent", "t_send": t_send, "datagram": datagram}))

    def publish(self, header: dict) -> None:
        k = header.get("type")
        self.counts[k] = self.counts.get(k, 0) + 1
        if self.node.want_frames:
            self.node.msg(("rec", header))


class ControlNode(QuestTeleopNode):
    """``QuestTeleopNode``'s teleop in the control process (module docstring)."""

    def __init__(self, params: dict, shm: ipc.Shared, port: ipc.Port, data: ipc.Port):
        self.shm, self.port = shm, port
        super().__init__(**params["node"])
        self.data = DataSender(data)
        self.events = _Events(self)
        self.hub = _Hub(self)
        self.episodes = _Episodes(self)
        self.oplog = _OpLog(self)
        self.haptics = _NoHaptics()
        self.reader.keep_raw = True
        self.monitor.on_frame = None
        self.monitor.on_frame_f = self._frame
        self.want_frames = False
        self.running = True
        self.ppid = params["ppid"]
        self._changed = False
        self._snap_lock = threading.Lock()
        self._live_last = None
        self._wbc_t = None
        self._snap_t = -1e9
        self._hb_block = _UNSET
        self._fault_edge = False
        self._auto_stop_t = -1e9
        self.ipc_stats = {"live_writes": 0, "wbc_writes": 0, "snap_writes": 0, "after_max_ms": 0.0,
                          "after_total_s": 0.0, "after_cpu_s": 0.0, "snap_cpu_s": 0.0,
                          "iterations": 0}

    # -- lifecycle -----------------------------------------------------------------------------------------

    def start(self) -> None:
        """The reader, the WBC stream and the loop (no WBC poll, no aids: the server's), the input path at
        PRIO_TELEOP."""
        self.reader.start()
        self.stream.start()
        t = threading.Thread(target=self._loop, name="quest-teleop", daemon=True)
        t.start()
        self._threads.append(t)
        from ..common.realtime import raise_threads
        wanted = ("quest-reader", "wbc-stream", "quest-teleop")
        self.realtime = raise_threads([t for t in threading.enumerate() if t.name in wanted])
        for r in self.realtime:
            if r["error"]:
                log.warning("%s: no real-time priority (%s)", r["name"], r["error"])

    def shutdown(self) -> None:
        """Teleop stopped (the WBC disabled, its caps restored, its lease released), the threads ended."""
        try:
            if self.phase == "running":
                self._control_stop(self._control_detach())
        except Exception:  # noqa: BLE001
            log.exception("control process shutdown: stop")
        self._stop.set()
        for t in self._threads:
            t.join(2)
        self.reader.close()
        self.stream.close()
        self.data.flush()                     # the last messages (the server may still read them)

    # -- the server's parts, forwarded ---------------------------------------------------------------------

    def msg(self, m: tuple) -> None:
        """A message to the server process, in order with the operator stream's records (never blocks)."""
        self.data.put(ipc.pack_msg(m))

    def emit(self, kind: str, detail: Optional[dict] = None, episode=None, t: Optional[float] = None) -> dict:
        self.msg(("emit", kind, detail, self.clock() if t is None else t))
        return {}

    def set_enabled(self, enabled: bool, reason: str) -> None:
        self.msg(("enabled", bool(enabled), reason))

    def _fault(self, reason: str) -> None:
        if not self._fault_edge:               # once per fault seen in the WBC stream (the server dedupes too)
            self._fault_edge = True
            self.msg(("fault", reason))

    def _auto_stop(self, reason: str) -> None:
        now = time.monotonic()
        if now - self._auto_stop_t >= AUTO_STOP_REPEAT_S:
            self._auto_stop_t = now
            self.msg(("auto_stop", reason, self.error))

    def _frame(self, f) -> None:
        """Every headset frame (the loop's thread): the haptics block when it changes; the frame's line to the data
        channel while wanted."""
        d = f.data
        hb = d.get("haptics") if isinstance(d, dict) else None
        if hb != self._hb_block:
            self._hb_block = hb
            self.msg(("hb", f.arrived, hb))
        self.oplog.counts["headset"] += 1
        if self.want_frames:
            raw = getattr(f, "raw", None)
            if raw is not None:
                self.data.put(ipc.pack_headset(f.arrived, raw))
            else:
                self.msg(("rec", {"type": "headset", "t_rx": f.arrived, "frame": d}))

    # -- the IPC of each loop iteration --------------------------------------------------------------------

    def _live(self, client) -> dict:
        lt = client.latch if client is not None else None
        p = self.pairing_info()
        if p is not None:
            p = {**p, "hands": dict(p.get("hands") or {}), "mirror": dict(p.get("mirror") or {})}
        return {"cs": self.client_state(), "running": self.phase == "running" and client is not None,
                "armed": bool(lt and lt.armed), "tier": lt.tier if lt else None,
                "dbc": bool(lt and lt.disabled_by_client), "engaged": self.engaged_hands(), "pairing": p,
                "active_input": self.operator_input_active()}

    def _after_iteration(self, now: float, client) -> None:
        t0, c0 = time.perf_counter(), time.thread_time()
        shm = self.shm
        shm.beats[ipc.CTL_HB] = time.monotonic()
        live = self._live(client)
        if live != self._live_last:
            self._live_last = live
            shm.live.write(live)
            self.ipc_stats["live_writes"] += 1
        row, t = self.stream.latest()
        if t is not None and t != self._wbc_t:
            self._wbc_t = t
            shm.wbc.write((t, row))
            self.ipc_stats["wbc_writes"] += 1
            st = row.get("state")
            if self._fault_edge and not (st is not None and st == st and int(st) == 5):
                self._fault_edge = False
        want = now - shm.beats[ipc.SNAP_WANT] < ipc.SNAP_WANT_S
        if now - self._snap_t >= 1.0 / (ipc.SNAP_HZ if want else ipc.SNAP_IDLE_HZ):
            c1 = time.thread_time()
            self.write_snapshot(now)
            self.ipc_stats["snap_cpu_s"] += time.thread_time() - c1
        if self._changed:
            self._changed = False
            self.msg(("changed",))
        if self.data.q:
            self.data.flush()
        dt = time.perf_counter() - t0
        s = self.ipc_stats
        s["iterations"] += 1
        s["after_total_s"] += dt
        s["after_cpu_s"] += time.thread_time() - c0
        if dt * 1e3 > s["after_max_ms"]:
            s["after_max_ms"] = dt * 1e3

    def write_snapshot(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        with self._snap_lock:
            self._snap_t = now
            s = self.ipc_stats
            sn = {"t": now, "cs": self.control_state(now), "cfg": self.cfg, "hands_cfg": self._hands_cfg,
                  "resume": self.resume, "phase": self.phase, "error": self.error,
                  "oplog": dict(self.oplog.counts), "data": self.data.info(), "want_frames": self.want_frames,
                  "ipc": {**s, "after_mean_us": round(1e6 * s["after_total_s"] / max(1, s["iterations"]), 1),
                          "after_cpu_mean_us": round(1e6 * s["after_cpu_s"] / max(1, s["iterations"]), 1),
                          "after_max_ms": round(s["after_max_ms"], 3), "commands_dropped": self.port.dropped}}
            try:
                self.shm.snap.write(sn)
                s["snap_writes"] += 1
            except Exception as e:  # noqa: BLE001
                log.warning("snapshot: %s", e)

    # -- commands (the main thread) ------------------------------------------------------------------------

    def serve(self) -> None:
        signal.signal(signal.SIGTERM, lambda *a: setattr(self, "running", False))
        while self.running:
            try:
                r, _, _ = select.select([self.port.sock], [], [], 0.5)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                break
            if os.getppid() != self.ppid:
                log.error("the server process is gone: the control process ends")
                break
            if r:
                for m in self.port.recv_all():
                    kind = m[0]
                    if kind in SLOW or (kind == "set" and m[2] in SLOW):
                        threading.Thread(target=self._handle, args=(m,), name=f"quest-cmd-{kind}",
                                         daemon=True).start()
                    else:
                        self._handle(m)

    def _handle(self, m) -> None:
        kind, rid, args = m[0], m[1], list(m[2:])
        try:
            out = getattr(self, "cmd_" + kind)(*args)
            self.write_snapshot()
            if rid is not None:
                self.port.send(("reply", rid, True, out))
        except RequestError as e:
            self.write_snapshot()
            if rid is not None:
                self.port.send(("reply", rid, False, ("RequestError", e.status, str(e))))
            else:
                log.warning("command %s refused: %s", kind, e)
        except (ValueError, KeyError) as e:
            self.write_snapshot()
            if rid is None:
                log.warning("command %s refused: %s", kind, e)
            else:
                self.port.send(("reply", rid, False, (type(e).__name__, None, e.args[0] if e.args else str(e))))
        except Exception as e:  # noqa: BLE001
            log.exception("command %s", kind)
            if rid is not None:
                self.port.send(("reply", rid, False, ("RequestError", 500, f"{type(e).__name__}: {e}")))

    def cmd_exit(self):
        self.running = False

    def cmd_snapshot(self):
        return None

    def cmd_frames(self, on: bool):
        self.want_frames = bool(on)

    def cmd_start(self, wrist, target=None):
        with self.lock:
            if self.phase != "stopped":
                raise RequestError(409, f"teleop is {self.phase} (the control process)")
            self.phase, self.error, self.stop_reason = "starting", None, None
        if target:
            self._set_target(target)                 # the controller the server chose (its stream follows)
        try:
            return self._control_start(wrist)
        except BaseException:
            with self.lock:
                self.phase = "stopped"
            raise

    def cmd_stop(self):
        with self.lock:
            if self.phase != "running":
                return {"problems": [], "engagements": 0, "was": self.phase}
            self.phase = "stopping"
        try:
            return self._control_stop(self._control_detach())
        finally:
            with self.lock:
                self.phase = "stopped"
                self.mapping = None

    def cmd_switch(self, target: str):
        """The controller switch (``QuestTeleopNode._control_switch``): the server checked the episode."""
        return self._control_switch(target)

    def cmd_stream_host(self, host: str):
        """Another path to the headset (the server's route): the reader reconnects there."""
        self.quest_host = host
        self.reader.set_address(host)

    def cmd_set(self, name: str, *args):
        if name not in SETTERS:
            raise RequestError(404, f"unknown setting {name!r}")
        return getattr(self, name)(*args)

    def cmd_latch(self, op: str, value=None):
        """The latch, between two steps (a sim reset: the server's Episodes)."""
        with self.step_lock:
            c = self.client
            if c is None:
                raise RequestError(409, "teleop is not running")
            lt = c.latch
            if op == "inhibit":
                lt.inhibit = value
            elif op == "disarm":
                lt.disarm(value)
            elif op == "dbc":
                lt.disabled_by_client = bool(value)
            else:
                raise RequestError(404, f"unknown latch operation {op!r}")
            return {"armed": bool(lt.armed), "dbc": bool(lt.disabled_by_client), "inhibit": lt.inhibit}

    def cmd_wbc(self, op: str):
        w = self.wbc
        if w is None:
            raise RequestError(409, "teleop is not running")
        if op not in ("enable", "disable"):
            raise RequestError(404, f"unknown WBC operation {op!r}")
        return getattr(w, op)()


def control_main(params: dict) -> None:
    """The control process's entry (multiprocessing 'spawn')."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)          # the server process stops it (Ctrl-C goes to the group)
    logging.basicConfig(level=params.get("log_level", logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s[control]: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.setswitchinterval(0.001)       # the loop gets the interpreter back from the reader / stream within 1 ms
    shm = ipc.Shared(params["shm"], params["width"], create=False)
    port = ipc.Port(params["ctl_sock"], params["srv_sock"])
    data = ipc.Port(params["ctl_data_sock"], params["srv_data_sock"])
    try:
        node = ControlNode(params, shm, port, data)
        node.start()
    except Exception as e:  # noqa: BLE001
        log.exception("control process start")
        port.send(("ready", False, f"{type(e).__name__}: {e}"))
        port.close()
        data.close()
        return
    shm.beats[ipc.CTL_PID] = os.getpid()
    shm.beats[ipc.CTL_HB] = time.monotonic()
    node.write_snapshot()
    port.send(("ready", True, {"pid": os.getpid(), "realtime": node.realtime}))
    gc.collect()
    gc.freeze()                                           # the setup's objects never cost a collection again
    try:
        node.serve()
    finally:
        node.shutdown()
        port.close()
        data.close()
        log.info("control process ended")
