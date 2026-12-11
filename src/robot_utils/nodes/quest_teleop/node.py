"""The Quest teleop node's core: the teleop client loop (tools/quest_teleop, through ``client.py``) against the local
WBC, the headset link monitor, the WBC echo, and the headset control (quest_ctl up / down over this machine's ssh).
No web code here (server.py). On disk: only the event log (``eventlog.py``, ``--data-dir``); log lines go to the
journal. Episodes (``episodes.py``): A / B on the right controller; every event also goes to the operator stream
(``oplog.py``) with each headset frame and each datagram sent.

Threads (``--control thread``: all in this process; ``--control process``: the loop and the reader threads in the
control process, control_proc.py, the WBC poll and the headset commands in the server process, proc_node.py):
- ``quest-teleop`` (the loop): while teleop runs, ``TeleopClient.step()`` (headset frames in, one datagram per batch
  out); otherwise it drains the headset frames for the link monitor. Publishes a row every ``ROW_PERIOD``.
- ``wbc-poll``: ``GET /state`` of the WBC once a second (e-stop, lease, enabled, fault): stops teleop when the WBC is
  disabled, faults, e-stops or the lease is no longer ours.
- the reader threads of ``QuestReader`` and ``WbcStream`` (the client's own), and one thread per headset command.
"""
from __future__ import annotations

import dataclasses
import gc
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from typing import Callable, Optional

import numpy as np

from ...collect.episodes import controller_name
from ..common.client import NodeClient
from ..common.hub import RowHub
from ..common.lease import RequestError
from ..common.server import EventLog
from .client import (DEFAULT_PORT, MAX_LATENCY_S, MIN_RATE_HZ, STALE_S, Config, EpisodeButtons, Layout,
                     LocalWbcClient, MappingError, QuestReader, TeleopClient, WbcStream, assert_caps, close_wbc,
                     derive, open_wbc, quest_ctl,
                     MIRROR_MODES, TWIST_SOURCES, TRANSIENT_CLASSES, has_velocity, ResumeConfig, input_class,
                     set_top_speed, top_speed_caps, x_pressed)
from .episodes import RESET_TIMEOUT, Episodes
from .haptics import Haptics, NodeSources
from .sim_aids import AidsConfig, SimAids
from .eventlog import CAP_BYTES, TeleopEventLog
from . import operators as OP
from .oplog import OpLog
from .recording import RecordConfig, SimRecorder
from .wrist_calib import Calibration

log = logging.getLogger("quest_teleop")

ROW_PERIOD = 0.05            # 20 Hz rows
GC_SLOW_S = 0.05             # a garbage collection this long is logged
CONTROLLERS = ("qp_wbc", "ik_wbc")    # the controllers teleop can drive (the selector, "The controller")
CONTROLLER_FILE = "controller.json"   # in the data dir: the last explicit choice
WBC_STREAM_HZ = 100.0        # the WBC's stream at its full rate (the owner, 2026-12-04; was 50, thinned at the source
                             # while teleop shared one process: decoding every 100 Hz row was 12.5 % of a core on two
                             # arms and a base, 2026-12-01; the control process split since)


class StallDiag:
    """Self-diagnosis of process stalls (2026-12-01: headset frames waited 250-380 ms in the socket every few seconds
    while an independent reader saw none): garbage collections slower than ``GC_SLOW_S`` are counted and logged (on
    /state ``diag``). A faulthandler stack-dump watchdog found the cause (the loop inside numpy's OpenBLAS, fixed by
    single-threaded BLAS: robot_utils/__init__.py) and then segfaulted the node: never re-add one."""

    def __init__(self):
        self.gc_t0 = None
        self.gc_slow = 0
        self.gc_max_s = 0.0
        self.gc_last = None
        gc.callbacks.append(self._gc)

    def _gc(self, phase, info):
        if phase == "start":
            self.gc_t0 = time.perf_counter()
            return
        if self.gc_t0 is None:
            return
        dt = time.perf_counter() - self.gc_t0
        self.gc_t0 = None
        self.gc_max_s = max(self.gc_max_s, dt)
        if dt >= GC_SLOW_S:
            self.gc_slow += 1
            self.gc_last = {"ms": round(dt * 1e3, 1), "generation": info.get("generation"),
                            "collected": info.get("collected")}
            log.warning("slow garbage collection: %.0f ms (generation %s, collected %s)", dt * 1e3,
                        info.get("generation"), info.get("collected"))

    @staticmethod
    def threads() -> list:
        """Each thread of this process: its Python name, OS id and CPU time so far (Linux schedstat: run ms, ms
        waiting for a CPU), busiest first. Which thread holds the interpreter up (stall diagnosis, 2026-12-01)."""
        out = []
        for t in threading.enumerate():
            tid = getattr(t, "native_id", None)
            run = wait = None
            try:
                with open(f"/proc/self/task/{tid}/schedstat") as f:
                    a = f.read().split()
                run, wait = round(int(a[0]) / 1e6), round(int(a[1]) / 1e6)
            except (OSError, ValueError, IndexError, TypeError):
                pass
            out.append({"name": t.name, "tid": tid, "run_ms": run, "wait_ms": wait})
        return sorted(out, key=lambda d: -(d["run_ms"] or 0))

    def snapshot(self) -> dict:
        return {"gc_slow": self.gc_slow, "gc_max_ms": round(self.gc_max_s * 1e3, 1), "gc_last": self.gc_last,
                "gc_counts": list(gc.get_count()), "threads": self.threads()}


SLOW_STATE_S = 0.5           # /state's statistics (diag, timing, cpu) recomputed at most this often
TIMING_WINDOW_S = 10.0       # /state ``timing``: the window's statistics
OVERRUN_S = 0.05             # a headset frame older than this when its step ended (its datagram sent): an overrun
GAP_S = 0.1                  # the loop not iterating for this long (it waits 20 ms for frames at most): a gap


class LoopTiming:
    """The teleop loop's timing (/state ``timing``; measured where the loop runs): per step with headset frames the
    work (``TeleopClient.step`` from its first frame to its datagram), and the oldest frame's age when the step ended
    (arrival on the reader's thread -> its datagram sent: the input's delay through this node); overruns (an age
    above ``OVERRUN_S``) and the loop's gaps (no iteration for ``GAP_S``). Last ``TIMING_WINDOW_S`` and since the
    start."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.win: deque = deque()            # (t, work s, age s, frames)
        self.steps = self.frames = self.overruns = self.gaps = 0
        self.work_max = self.age_max = self.gap_max = 0.0
        self.last_iter: Optional[float] = None
        self._prev = None

    def iteration(self, now: float) -> None:
        if self.last_iter is not None:
            g = now - self.last_iter
            if g > GAP_S:
                self.gaps += 1
            self.gap_max = max(self.gap_max, g)
        self.last_iter = now

    def step(self, stats: Optional[tuple], now: float) -> None:
        """``stats``: the client's ``step_stats`` (counted once each)."""
        if stats is None or stats is self._prev:
            return
        self._prev = stats
        work, n, arrived = stats
        age = max(0.0, now - arrived)
        self.steps += 1
        self.frames += n
        self.work_max, self.age_max = max(self.work_max, work), max(self.age_max, age)
        if age > OVERRUN_S:
            self.overruns += 1
        w = self.win
        w.append((now, work, age, n))
        while w and now - w[0][0] > TIMING_WINDOW_S:
            w.popleft()

    def reset_max(self) -> None:
        self.work_max = self.age_max = self.gap_max = 0.0

    def snapshot(self, now: float) -> dict:
        w = [x for x in self.win if now - x[0] <= TIMING_WINDOW_S]
        ms = lambda v: round(v * 1e3, 2)     # noqa: E731
        out = {"window_s": TIMING_WINDOW_S, "overrun_ms": OVERRUN_S * 1e3, "gap_ms": GAP_S * 1e3,
               "steps": self.steps, "frames": self.frames, "overruns": self.overruns, "gaps": self.gaps,
               "work_max_ms": ms(self.work_max), "age_max_ms": ms(self.age_max), "gap_max_ms": ms(self.gap_max),
               "iteration_age_ms": None if self.last_iter is None else ms(now - self.last_iter)}
        if w:
            works, ages = sorted(x[1] for x in w), sorted(x[2] for x in w)
            p99 = lambda a: a[min(len(a) - 1, int(0.99 * len(a)))]   # noqa: E731
            out["recent"] = {"steps": len(w), "frames": sum(x[3] for x in w),
                             "work_mean_ms": ms(sum(works) / len(w)), "work_p99_ms": ms(p99(works)),
                             "work_max_ms": ms(works[-1]), "age_mean_ms": ms(sum(ages) / len(w)),
                             "age_p99_ms": ms(p99(ages)), "age_max_ms": ms(ages[-1]),
                             "overruns": sum(1 for a in ages if a > OVERRUN_S)}
        else:
            out["recent"] = None
        return out


class CpuMeter:
    """This process's CPU use (all its threads), % of one core, over the last ``period`` s or more."""

    def __init__(self, period: float = 1.0):
        self.period = period
        self._t, self._c = time.monotonic(), time.process_time()
        self.pct: Optional[float] = None

    def sample(self) -> Optional[float]:
        t, c = time.monotonic(), time.process_time()
        if t - self._t >= self.period:
            self.pct = round(100.0 * (c - self._c) / (t - self._t), 1)
            self._t, self._c = t, c
        return self.pct

    def info(self) -> dict:
        import os
        return {"pid": os.getpid(), "cpu_pct": self.sample(), "threads": threading.active_count()}


CLIENT_NAME = "quest_teleop node"   # the WBC lease holder (distinct from the CLI's "quest_teleop")
CLIENT_STATES = ["stopped", "starting", "waiting", "released", "engaged", "needs_release", "stale", "refused",
                 "stopping"]
XR_STATES = ["UNKNOWN", "IDLE", "READY", "SYNCHRONIZED", "VISIBLE", "FOCUSED", "STOPPING", "LOSS_PENDING", "EXITING"]
WBC_STATES = ["disabled", "enabling", "idle", "tracking", "holding", "fault"]
WBC_MODES = ["free", "locked", "hint", "commanded"]
WBC_LIMITED = ["none", "reach", "manipulability", "fence", "joint_limit", "base_limit"]
nan = float("nan")

_COLS = [
    ("t", "s", "row time (this host's monotonic clock)"),
    ("client_state", "enum", "0 stopped, 1 starting, 2 waiting, 3 released, 4 engaged, 5 needs_release, 6 stale, "
                             "7 refused (the last engagement was refused; needs a release), 8 stopping"),
    ("sending", "bool", "1 if the last step sent a datagram to the WBC"),
    ("quest_connected", "bool", "1 while the TCP stream from the headset is open"),
    ("quest_rate", "Hz", "headset frames received over the last second"),
    ("quest_age", "s", "since the newest headset frame arrived (our clock)"),
    ("quest_focused", "bool", "input_focused of the newest frame"),
    ("quest_xr", "enum", "XR session state: " + ", ".join(f"{i} {s}" for i, s in enumerate(XR_STATES))),
    ("quest_discontinuities", "count", "session / revision / reconnect / gap discontinuities seen by the client"),
    ("left_valid", "bool", "the left hand's intent is valid"),
    ("left_engaged", "bool", "the left grip clutch is engaged (headset intent)"),
    ("left_gripper", "", "the left trigger, 0 open .. 1 closed"),
    ("right_valid", "bool", "the right hand's intent is valid"),
    ("right_engaged", "bool", "the right grip clutch is engaged (headset intent)"),
    ("right_gripper", "", "the right trigger, 0 open .. 1 closed"),
    ("engagements", "count", "engagements accepted since teleop started"),
    ("sent", "count", "target datagrams sent since teleop started"),
    ("wbc_state", "enum", "the WBC's state (its stream): " + ", ".join(f"{i} {s}" for i, s in enumerate(WBC_STATES))),
    ("wbc_base_mode", "enum", "the WBC's base mode: " + ", ".join(f"{i} {s}" for i, s in enumerate(WBC_MODES))),
    ("wbc_limited", "bool", "1 if a hard limit bound the WBC's motion"),
    ("wbc_limited_by", "enum", ", ".join(f"{i} {s}" for i, s in enumerate(WBC_LIMITED))),
    ("wbc_age", "s", "since the newest WBC stream row arrived (our clock)"),
    ("base_x", "m", "the WBC's base pose (world)"), ("base_y", "m", ""), ("base_yaw", "rad", ""),
    ("ee_cmd_x", "m", "the WBC's commanded EE (world)"), ("ee_cmd_y", "m", ""), ("ee_cmd_z", "m", ""),
    ("ee_tgt_x", "m", "the WBC's EE target in force (world)"), ("ee_tgt_y", "m", ""), ("ee_tgt_z", "m", ""),
    ("sent_x", "m", "the EE target this node sent last (world)"), ("sent_y", "m", ""), ("sent_z", "m", ""),
    ("hint_x", "m", "engaged: the base hint pose sent (world); NaN when released"), ("hint_y", "m", ""),
    ("hint_yaw", "rad", "engaged: the base hint heading sent"),
    ("head_x", "m", "engaged: the operator's head mapped into the world through the frozen frames (the base pose "
                    "at engagement + the head's travel); NaN when released"),
    ("head_y", "m", ""), ("head_yaw", "rad", ""),
    ("offset_x", "m", "engaged: the stick offset of the base hint (world)"), ("offset_y", "m", ""),
    ("offset_yaw", "rad", ""),
    # appended (append-only from here)
    ("armed", "bool", "1 while the client is armed (Y); 0 disarmed (X, stale input, ...: teleop state reason)"),
    ("wbc_armed", "bool", "the WBC's own armed flag (its stream)"),
    ("quest_latency", "s", "the newest headset frame's latency over the session's best (arrival - sample time)"),
    ("quest_rate_short", "Hz", "valid headset frames over the last 0.5 s (below 30 Hz: stale, disarms)"),
    ("battery_pct", "%", "the headset battery (its telemetry's device block; NaN when not reported)"),
    ("tier", "enum", "the client's recovery tier: 0 disarmed (Y arms), 1 hold (a transient: release and re-grip "
                     "resumes), 2 armed"),
]
TIERS = ["disarmed", "hold", "armed"]
FIELDS = [c[0] for c in _COLS]
UNITS = [c[1] for c in _COLS]
FIELD_DOC = {c[0]: c[2] for c in _COLS if c[2]}


def _f(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return nan
    return x


def _xr_index(v) -> int:
    if isinstance(v, bool) or v is None:
        return 0
    if isinstance(v, (int, float)):
        return int(v) if 0 <= int(v) < len(XR_STATES) else 0
    s = str(v).upper()
    return XR_STATES.index(s) if s in XR_STATES else 0


class HeadsetMonitor:
    """A tap over ``QuestReader`` (same ``get`` / ``drain``): link health from every frame that passes through."""

    def __init__(self, reader, clock: Callable[[], float] = time.monotonic):
        self.reader, self.clock = reader, clock
        self.arrivals: deque = deque(maxlen=400)
        self.last: Optional[dict] = None
        self.last_t: Optional[float] = None
        self.frames = 0
        self.body = None                             # the newest parsed body block (quest_teleop body.py)
        self.body_t: Optional[float] = None          # its arrival (our clock)
        self.body_frames = 0
        self.on_frame: Optional[Callable] = None     # (t_rx, frame) for every frame (the operator stream)
        self.on_frame_f: Optional[Callable] = None   # (Frame) instead, when set (the control process: its raw line)
        self._lock = threading.Lock()

    def _seen(self, f) -> None:
        if f is None:
            return
        with self._lock:
            self.arrivals.append(f.arrived)
            self.last, self.last_t = f.data, f.arrived
            self.frames += 1
            b = getattr(f, "body", None)
            if b is not None:
                self.body, self.body_t = b, f.arrived
                self.body_frames += 1
        if self.on_frame_f is not None:
            self.on_frame_f(f)
        elif self.on_frame is not None:
            self.on_frame(f.arrived, f.data)

    def get(self, timeout=None):
        f = self.reader.get(timeout=timeout)
        self._seen(f)
        return f

    def drain(self) -> list:
        out = self.reader.drain()
        for f in out:
            self._seen(f)
        return out

    def hands(self) -> dict:
        d = self.last or {}
        intent = d.get("control_intent") if isinstance(d.get("control_intent"), dict) else {}
        hands = intent.get("hands") if isinstance(intent.get("hands"), dict) else {}
        out = {}
        for k in ("left", "right"):
            h = hands.get(k) if isinstance(hands.get(k), dict) else {}
            out[k] = {"valid": bool(h.get("valid")), "engaged": bool(h.get("engaged")),
                      "needs_release": bool(h.get("needs_release")),
                      "gripper": _f(h.get("gripper")) if h.get("gripper") is not None else None}
        return out

    def battery(self) -> dict:
        """The headset's ``device`` block (newer telemetry builds): battery %, charging / plugged, temperature, and a
        line formatted as quest_ctl's (``QuestCtl.battery``); "not reported" when the block is absent."""
        d = self.last or {}
        dev = d.get("device") if isinstance(d.get("device"), dict) else None
        pct = dev.get("battery_pct") if dev else None
        if not isinstance(pct, (int, float)) or isinstance(pct, bool):
            return {"pct": None, "charging": None, "plugged": None, "temperature_c": None, "text": "not reported"}
        from types import SimpleNamespace
        return {"pct": float(pct), "charging": bool(dev.get("charging")), "plugged": bool(dev.get("plugged")),
                "temperature_c": dev.get("temperature_c") if isinstance(dev.get("temperature_c"), (int, float))
                else None, "text": quest_ctl.QuestCtl.battery(SimpleNamespace(device=dev, live=True))}

    def body_info(self, now: float) -> dict:
        """The body tracking block (quest_env BODY_TRACKING.md), summarised: ``present`` (a valid block arrived in
        the last second), the newest block's availability / fidelity / joint counts, its ``age`` on our clock,
        and the reader's count of malformed blocks. Information only: nothing uses the body yet."""
        with self._lock:
            b, t, n = self.body, self.body_t, self.body_frames
        counts = getattr(self.reader, "counts", {}) or {}
        out = {"present": b is not None and t is not None and now - t <= 1.0,
               "age": None if t is None else round(now - t, 4), "frames": n,
               "bad": counts.get("body_bad", 0), "last_error": getattr(self.reader, "last_body_error", None)}
        if b is not None:
            out.update(b.summary())
        return out

    def snapshot(self, now: float) -> dict:
        with self._lock:
            n = sum(1 for t in self.arrivals if now - t <= 1.0)
            d, t = self.last or {}, self.last_t
        intent = d.get("control_intent") if isinstance(d.get("control_intent"), dict) else {}
        r = self.reader
        return {"connected": bool(getattr(r, "connected", False)), "rate_hz": float(n),
                "battery": self.battery(),
                "age": None if t is None else round(now - t, 4), "frames": self.frames,
                "focused": d.get("input_focused") if d else None,
                "xr_state": d.get("xr_session_state") if d else None,
                "session_id": d.get("session_id") if d else None,
                "scheme": intent.get("scheme"),
                "connects": getattr(r, "counts", {}).get("connects"),
                "last_error": getattr(r, "last_error", None),
                "hands": self.hands() if d else None,
                "velocity": {"sent": bool(d) and has_velocity(d),
                             "frames": getattr(r, "counts", {}).get("velocity", 0)},
                "body": self.body_info(now)}


ROUTE_RETRY_S = 10.0    # the stream not connected this long: look for another path to the headset (then this often)


class DeadlineRunner:
    """quest_ctl's ssh runner under one overall deadline: each command's timeout is cut to what is left."""

    def __init__(self, inner, deadline: float, clock: Callable[[], float] = time.monotonic):
        self.inner, self.deadline, self.clock = inner, deadline, clock

    def __call__(self, command: str, timeout: float = 60.0):
        left = self.deadline - self.clock()
        if left <= 0:
            return quest_ctl.Result(124, "", "the headset command ran out of time (the node's --ctl-timeout)")
        return self.inner(command, min(timeout, left))


class QuestTeleopNode:
    def __init__(self, wbc: str = "qp_wbc", *, arm: Optional[str] = None, swerve: Optional[str] = None,
                 quest_host: Optional[str] = None, quest_port: int = DEFAULT_PORT,
                 ssh_host: str = "quest", cfg: Optional[Config] = None, stale_s: float = STALE_S,
                 max_latency: float = MAX_LATENCY_S, min_rate: float = MIN_RATE_HZ,
                 ar: str = ":80", scheme: str = "body-frozen", body: str = "off", ctl_timeout: float = 240.0,
                 wait: float = 30.0,
                 runner_factory: Optional[Callable] = None, probe: Optional[Callable] = None,
                 wbc_client_factory: Callable = LocalWbcClient, name: str = "quest_teleop",
                 clock: Callable[[], float] = time.monotonic, data_dir: Optional[str] = None,
                 log_cap_bytes: int = CAP_BYTES, sim: Optional[str] = None, reset_timeout: float = RESET_TIMEOUT,
                 aids: Optional[AidsConfig] = None, autostart: bool = False, estimator: Optional[str] = "estimator",
                 record: Optional[RecordConfig] = None,
                 recorder_factory: Callable = SimRecorder, resume: Optional[ResumeConfig] = None,
                 operator: str = "default", operators_file=None, hands_override: Optional[dict] = None,
                 estop_scan: bool = False, route_select: Optional[Callable] = None, lan_cache=None,
                 ik_wbc: Optional[str] = "ik_wbc"):
        """``data_dir``: the event log's directory (``__main__``: ``~/.local/share/robot_utils/quest_teleop``; None
        keeps it in memory only); ``sim``: the sim node (instance or URL) when the stack is a sim: A resets it;
        ``record``: with ``sim``, record every teleop run (recording.py; None: off); ``operator``: the operator
        profile whose wrist offsets each Start applies (operators.py; ``operators_file``: its admin file, default
        ``operators.path()``). The hands map to the WBC's active arms at each Start (tools/quest_teleop/hands.py;
        ``hands_override``: ``hands.parse_override``'s, refused at Start when it names an inactive EE); ``cfg``'s own
        mapping is for a WBC without slots. ``arm`` / ``swerve``: the e-stop's direct targets (one arm node or
        several, comma-separated / a list; "" or [] = none); None = the WBC's slots (the last read), and before any
        read, with ``estop_scan``, the arm nodes and the swerve found on this machine (their sockets).
        ``route_select``: the path to the headset (``quest_ctl.select_route``: Tailscale, else its LAN address), before
        each quest up / down and while the stream stays disconnected; the stream follows it. Default: on when
        ``quest_host`` is None (derived from the ssh alias), off when it is given. ``wbc`` / ``ik_wbc``: the two
        controllers' instances (or URLs; None: no ik_wbc); which one teleop drives: the selector
        (``set_controller``), ``wbc_target`` the one in force."""
        self.name = name
        self.wbc_target = wbc
        self.controllers = {"qp_wbc": wbc, **({"ik_wbc": ik_wbc} if ik_wbc else {})}
        self.controller = "qp_wbc"        # the one in force (running) or the last used
        self.controller_use = "auto"      # the selector: auto | qp_wbc | ik_wbc
        self.controller_last: Optional[str] = None   # the last explicit choice (persisted in the data dir)
        self.controller_avail: dict = dict.fromkeys(self.controllers)   # name -> its socket answers (1 Hz poll)
        self._switching = False
        self.arm_override = (None if arm is None else
                             [a for a in (arm.split(",") if isinstance(arm, str) else arm) if a])
        self.swerve_override = swerve
        self.estop_scan = estop_scan
        self.hands_override = hands_override
        self.layout = None                # the WBC's parts (hands.Layout), the last read: Start and the 1 Hz poll
        self.mapping: Optional[dict] = None   # the hand mapping in force (teleop.map_hands; None: not running)
        self.ssh_host = ssh_host
        self.quest_host = quest_host or quest_ctl.ssh_hostname(ssh_host)   # `ssh -G`: local, no network
        self.quest_port = quest_port
        self.cfg = cfg or Config()
        # the configured hand mapping (and mirror mode, head walking): each start maps the hands from the WBC
        # (teleop.map_hands), each stop restores these
        self._hands_cfg = (self.cfg.hand, self.cfg.ee, dict(self.cfg.hands) if self.cfg.hands else None,
                           self.cfg.mirror, self.cfg.head_walk)
        # the operator profile (operators.py): selected here, applied at each Start (``operator_active``)
        self.operator = operator
        self.operators_file = operators_file
        self.operator_active: Optional[dict] = None
        self.calib = Calibration(clock, operators_file)      # the live wrist calibration (wrist_calib.py)
        # the tiered recovery (arming.py): shared with each client, so a change applies at once
        self.resume = resume if resume is not None else ResumeConfig()
        self.stale_s = stale_s
        self.max_latency, self.min_rate = max_latency, min_rate
        self.ar = ar
        self.scheme = scheme
        self.body = body            # quest up: Meta body tracking off / core / all (the hint sources, the elbow hint)
        self.ctl_timeout, self.wait = ctl_timeout, wait
        self.runner_factory = runner_factory or (
            lambda host, route=None: quest_ctl.SshRunner(host, opts=route.ssh_opts() if route else ()))
        self.route_select = route_select if route_select is not None else (
            quest_ctl.select_route if quest_host is None else None)
        self.lan_cache = lan_cache if lan_cache is not None else (
            quest_ctl.LanCache(ssh_host) if self.route_select is not None else None)
        if self.lan_cache is not None:
            self.lan_cache.load()
        self.route = None                  # the last chosen path (quest_ctl.Route), /state ctl.route
        self._route_down: Optional[float] = None
        self._route_checked = -1e9
        self._route_busy = False
        self.probe = probe or quest_ctl.probe_stream
        self.wbc_client_factory = wbc_client_factory
        self.clock = clock
        self.hub = RowHub({"tick": len(FIELDS)})
        self.events = EventLog(50, on_add=self.hub.state_changed)
        self.reader = QuestReader(self.quest_host, quest_port)
        self.monitor = HeadsetMonitor(self.reader, clock)
        self.oplog = OpLog()
        self.haptics = Haptics(NodeSources(self), clock=clock)    # controller vibration (haptics.py)
        self.monitor.on_frame = self._on_headset_frame
        self.data_dir = data_dir
        self.controller_last = self._load_controller()
        self.eventlog = TeleopEventLog(data_dir, log_cap_bytes, clock=clock)
        self.eventlog.listeners.append(self.oplog.event)
        self.eventlog.listeners.append(lambda line: self.hub.state_changed())
        self.eventlog.listeners.append(self.haptics.on_event)
        self.episodes = Episodes(self, sim, reset_timeout, estimator=estimator)
        self.autostart = bool(autostart and sim)     # the sim: start teleop by itself once the WBC answers
        self.sim = sim
        self.aids = SimAids(self, sim, aids) if sim else None   # the goal ghost, auto pause (sim_aids.py)
        self.recorder = recorder_factory(self, sim, record) if sim and record is not None else None
        self.buttons: Optional[EpisodeButtons] = None
        self.wbc_enabled: Optional[bool] = None   # as this node knows it (its own requests, the 1 Hz poll)
        self._known_lock = threading.Lock()
        self._fresh_prev: Optional[bool] = None
        self._connected_prev: Optional[bool] = None
        self._fault_known = False
        self._estop_known = False
        self._poll_prev: dict = {}
        self.stream = WbcStream(wbc, max_hz=WBC_STREAM_HZ)
        self.lock = threading.RLock()
        self.step_lock = threading.Lock()
        self.client: Optional[TeleopClient] = None
        self.wbc: Optional[LocalWbcClient] = None
        self.phase = "stopped"            # stopped | starting | running | stopping
        self.stop_reason: Optional[str] = None
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.last_msg: Optional[dict] = None
        self.last_sent_at: Optional[float] = None
        self.wbc_state: dict = {"reachable": False, "error": "not polled yet"}
        self.wbc_estop: Optional[dict] = None
        self.ctl: dict = {"busy": False, "command": None, "rc": None, "started": None, "finished": None,
                          "timed_out": False, "lines": deque(maxlen=120)}
        self.latest: Optional[dict] = None
        self._client_state = "stopped"
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.timing = LoopTiming(clock)        # the loop's (/state ``timing``)
        self._slow_state = None                # (t, the statistics of /state: diag, timing, cpu), SLOW_STATE_S
        self.cpu = CpuMeter()                  # this process's (/state ``process``)

    # -- lifecycle -------------------------------------------------------------------------------------------

    def start(self) -> None:
        self.reader.start()
        self.stream.start()
        for target, name in ((self._loop, "quest-teleop"), (self._poll_wbc, "wbc-poll")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        # the teleop's input path at real-time priority below every control loop (common/realtime.py PRIO_TELEOP)
        from ..common.realtime import raise_threads
        wanted = ("quest-reader", "wbc-stream", "quest-teleop")
        self.realtime = raise_threads([t for t in threading.enumerate() if t.name in wanted])
        for r in self.realtime:
            if r["error"]:
                log.warning("%s: no real-time priority (%s)", r["name"], r["error"])
        if self.aids is not None:
            self.aids.start()
        if self.autostart:
            t = threading.Thread(target=self._autostart, name="quest-autostart", daemon=True)
            t.start()
            self._threads.append(t)
        self.events.add(f"headset stream {self.quest_host}:{self.quest_port}, ssh host {self.ssh_host!r}, "
                        f"WBC {self.wbc_target}")

    def _autostart(self) -> None:
        """--autostart (sim only): Start as soon as the WBC accepts it, retrying every 2 s; once, at node start (a
        later Stop is the operator's)."""
        while not self._stop.wait(2.0):
            if self.phase != "stopped":
                return
            try:
                self.start_teleop()
                self.events.add("teleop started automatically (--autostart)")
                return
            except Exception as e:  # noqa: BLE001 (the WBC or the sim not up yet: try again)
                log.info("autostart: %s", getattr(e, "detail", None) or e)

    def close(self) -> None:
        self.stop_teleop("node shutting down")
        if self.recorder is not None:
            self.recorder.close()           # its files closed before the node goes
        if self.aids is not None:
            self.aids.close()
        self._stop.set()
        for t in self._threads:
            t.join(2)
        self.haptics.close()
        self.reader.close()
        self.stream.close()
        self.eventlog.close()               # everything queued is written first

    # -- events ----------------------------------------------------------------------------------------------

    _NO_EPISODE = object()

    def emit(self, kind: str, detail: Optional[dict] = None, episode=_NO_EPISODE, t: Optional[float] = None) -> dict:
        """One event (the contract's line) to the log and the operator stream; ``episode`` defaults to the open
        one; ``t``: when it happened (default now)."""
        if episode is self._NO_EPISODE:
            episode = self.episodes.episode_id
        return self.eventlog.emit(kind, detail, episode, t=t)

    def set_enabled(self, enabled: bool, reason: str) -> None:
        """The WBC became enabled / disabled (our request succeeded, or the poll saw it): one event per change; a
        disable aborts the open episode."""
        with self._known_lock:
            if self.wbc_enabled is enabled:
                return
            self.wbc_enabled = enabled
        if enabled:
            self.emit("enabled", {"by": reason})
        else:
            self.emit("disabled", {"reason": reason})
            self.episodes.abort("disabled", reason)

    def wbc_disabled(self) -> bool:
        """The WBC is disabled (its stream row's state, else what this node knows)."""
        row, _ = self.stream.latest()
        st = (row or {}).get("state")
        if st is not None and math.isfinite(st):
            return int(st) == 0
        return self.wbc_enabled is False

    def set_task(self, text: str) -> dict:
        return self.episodes.set_task(text)

    def _on_headset_frame(self, t_rx: float, frame: dict) -> None:
        self.oplog.headset(t_rx, frame)
        self.haptics.on_frame(t_rx, frame)
        self.calib.on_frame(t_rx, frame)

    # -- the client's observers (the loop's thread) ----------------------------------------------------------

    def _hook(self, client: TeleopClient) -> None:
        self.buttons = EpisodeButtons()
        self._fresh_prev = None
        self._connected_prev = None
        client.on_frame = lambda *a: self._on_frame(client, *a)
        client.on_step = self._on_step
        client.on_event = self._on_client_event

    def _on_frame(self, client: TeleopClient, frame: dict, verdict, now: float, fresh: bool) -> None:
        b = self.buttons
        b.on_frame(frame, verdict, now, fresh)
        for name, pressed in b.edges:
            self.emit("button", {"button": name, "pressed": pressed})
        b.edges.clear()
        if verdict.accept and x_pressed(frame):
            self.episodes.abort("x", "X: disabled")
        evs, b.events = b.events, []
        for ev in evs:
            self.episodes.on_button(ev, client)

    def _on_step(self, now: float, fresh: bool, why: str) -> None:
        c = self.client
        if fresh:
            self._fresh_prev = True
        elif self._fresh_prev and c is not None:
            self._fresh_prev = False
            g = c.gate
            if g.last_valid is None or now - g.last_valid > g.stale_s:
                kind = "staleness"
            elif "rate" in (g.timing_reason or ""):
                kind = "rate"
            else:
                kind = "latency"
            self.emit("stale", {"reason": kind, "why": why})
            # a transient the latch holds through keeps the episode (the hold); its escalation aborts it
            if not (c.latch.tier in ("armed", "hold") and self.resume.transient(input_class(why))):
                self.episodes.abort("stale", why)
        connected = bool(getattr(self.reader, "connected", False))
        if self._connected_prev and not connected:
            # a blackout the latch holds through (the reader reopens a silent connection after 1 s: the same headset
            # session is a gap) keeps the episode; its escalation aborts it
            if not (c is not None and c.latch.tier in ("armed", "hold") and self.resume.transient("input_gap")):
                self.episodes.abort("telemetry_loss", "the headset stream closed")
        self._connected_prev = connected
        row, _ = self.stream.latest()
        st = (row or {}).get("state")
        if st is not None and math.isfinite(st) and int(st) == 5:
            self._fault("the WBC stream shows a fault")

    def _on_client_event(self, ev: tuple) -> None:
        if ev[0] == "armed":
            self.emit("armed", {"arm_seq": ev[1]})
        elif ev[0] == "disarmed":
            self.emit("disarmed", {"reason": ev[1]})
            self.episodes.abort("x" if str(ev[1]).startswith("X:") else "disarm", ev[1])
        elif ev[0] in ("enable", "disable") and ev[1]:
            self.set_enabled(ev[0] == "enable", "Y" if ev[0] == "enable" else "X")
        elif ev[0] == "hold":                     # a transient: disarmed on the wire, a re-grip resumes
            info = ev[2] if len(ev) > 2 else {}
            self.emit("held", {"reason": ev[1], "class": info.get("class"), "cue": "hold: re-grip to resume"})
            self.events.add(f"hold: {ev[1]} (release and re-grip to resume)", "warn")
        elif ev[0] == "resumed":
            info = ev[2] if len(ev) > 2 else {}
            self.emit("resumed", {"arm_seq": ev[1], **info})
            self.events.add(f"resumed by a re-grip ({info.get('hand')}) after {info.get('after_s')} s: "
                            f"{info.get('cause')}")
        elif ev[0] == "y_refused":                # a Y press that did not arm: why (the page only showed it)
            self.emit("y_refused", {"reason": ev[1]})
            self.events.add(f"Y refused: {ev[1]}", "warn")
        elif ev[0] == "resume_refused":
            info = ev[2] if len(ev) > 2 else {}
            self.emit("resume_refused", {"arm_seq": ev[1], **info})
            self.events.add("the WBC refused the resume (still holding: release and re-grip)", "warn")
        elif ev[0] == "escalated":                # the hold became a disarm: Y re-arms
            info = ev[2] if len(ev) > 2 else {}
            self.emit("escalated", {"reason": ev[1], **info, "cue": "disarmed: press Y"})
            self.episodes.abort("disarm", ev[1])  # the episode survived the hold; a disarm ends it
            self.events.add(f"hold escalated to a disarm: {ev[1]} (press Y)", "warn")
        elif ev[0] == "pairing":                  # the mirror pairing locked at an engagement
            d = ev[1]
            self.emit("pairing", d)
            diff = d.get("heading_diff_deg")
            self.events.add(f"pairing: {d['pairing']} ({d['mode']}"
                            + (f", headings {abs(diff):.0f} deg apart" if diff is not None else "") + "): "
                            + ", ".join(f"{h} -> {e}" for h, e in d["hands"].items()))

    def _fault(self, reason: str) -> None:
        with self._known_lock:
            if self._fault_known:
                return
            self._fault_known = True
        self.emit("fault", {"reason": reason})
        self.episodes.abort("fault", reason)

    # -- teleop ----------------------------------------------------------------------------------------------

    def start_teleop(self) -> dict:
        """Lease, session-default hints, enable, a datagram session (teleop.open_wbc), then the loop sends. The
        orchestration (the operator profile, the sim reset, the recorder, the events) is here; the part on the
        teleop's own path is ``_control_start`` (in this process, or the control process: proc_node.py)."""
        with self.lock:
            if self.phase != "stopped":
                raise RequestError(409, f"teleop is {self.phase}")
            self.phase, self.error, self.stop_reason = "starting", None, None
        self.hub.state_changed()
        try:                               # the selected operator's wrist offsets, fixed for this run
            prof = OP.get(self.operator, self.operators_file)
        except KeyError as e:
            msg = f"operator profile: {e.args[0] if e.args else e}"
            with self.lock:
                self.phase, self.error = "stopped", f"start refused: {msg}"
            self.events.add(f"start refused: {msg}", "warn")
            raise RequestError(409, msg) from None
        operator = OP.summary(prof)
        if self.sim:                       # the sim: every run starts from the start scene's state (and is recorded so)
            try:
                from .episodes import reset_world
                with NodeClient.for_instance(self.sim, timeout=3.0) as sim:
                    out = reset_world(sim, self.episodes.estimator)
                self.events.add(f"sim reset for the start (reset_seq {out.get('reset_seq')})")
            except Exception as e:  # noqa: BLE001 (no reset, no start: the run would not start where it should)
                msg = getattr(e, "detail", None) or str(e)
                with self.lock:
                    self.phase, self.error = "stopped", f"start refused: sim reset failed: {msg}"
                self.events.add(f"start refused: sim reset failed: {msg}", "warn")
                raise RequestError(409, f"the sim reset failed: {msg}") from None
        key, why = self.resolve_controller(self.probe_controllers())
        self.controller = key
        self._set_target(self.controllers[key])
        try:
            info = self._control_start(OP.offsets_of(prof))
        except RequestError as e:
            with self.lock:
                self.phase, self.error = "stopped", f"start refused ({key}): {e}"
            self.events.add(f"start refused ({key}): {e}", "warn")
            raise
        self.operator_active = operator
        if info.get("layout") is not None:
            self.layout = info["layout"]
        self.mapping = info.get("mapping")
        with self.lock:
            self.phase, self.started_at = "running", info.get("started_at") or self.clock()
        if self.recorder is not None:      # the sim records every run: from the events after this seq on
            if self.layout is not None and self.layout.robot:
                self.recorder.cfg.robot_profile = self.layout.robot   # the default streams: the WBC robot's arms
            self.recorder.start(self.eventlog.seq, self.episodes.task)
        self.emit("teleop_start", {"session": info.get("session"), "transport": info.get("transport"),
                                   "controller": key, "controller_why": why,
                                   "active_ees": info.get("active_ees"),
                                   "mapping": self.mapping, "operator": self.operator_active})
        for note in info.get("notes") or ():
            self.events.add(note, "warn")
            log.info("%s", note)
        self.set_enabled(True, "teleop start")
        self.events.add(f"teleop started on {key} ({why}): session {info['session']} over {info.get('transport')}; "
                        f"nothing moves "
                        f"until Y (left) arms, X disables; " + self.hands_text()
                        + f"; operator {self.operator_active['name']!r} (wrist offsets)")
        return self.teleop_info()

    def _control_start(self, wrist) -> dict:
        """The teleop's own start (the control side): the wrist offsets, the WBC client (lease, caps, hints, enable,
        session: ``open_wbc``), the teleop client hooked to this node, then the loop sends. RequestError 409 with the
        reason (everything undone). Returns what the orchestration needs: the session, the transport, the active EEs,
        the WBC's layout and the hand mapping, the notes, the lease token (the server's failsafe release)."""
        self.cfg.wrist = wrist
        wbc = self.wbc_client_factory(self.wbc_target, client_name=CLIENT_NAME)
        self._restore_hands()           # the configured mode; open_wbc maps the hands from the WBC's arm slots
        try:
            info = open_wbc(wbc, self.cfg, self.hands_override)
        except Exception as e:  # noqa: BLE001 (any refusal: undo and report it)
            close_wbc(wbc, log=lambda s: None)
            wbc.close()
            self._restore_hands()
            msg = getattr(e, "detail", None) or str(e)
            what = "hand mapping" if isinstance(e, MappingError) else "the WBC refused"
            raise RequestError(409, f"{what}: {msg}") from None
        client = TeleopClient(self.cfg, self.monitor, self.stream, wbc, stale_s=self.stale_s, clock=self.clock,
                              max_latency=self.max_latency, min_rate=self.min_rate, resume=self.resume)
        client.session_opened(info)
        self._hook(client)
        wbc.on_sent = self.oplog.sent
        # the base hint's three candidates (head, chest, hips; raw and smoothed) per frame, for offline analysis
        client.core.on_hint = lambda rec: self.oplog.publish({"type": "hint", **rec})
        self.monitor.drain()            # frames from before the start are not this client's
        self.timing.reset_max()
        now = self.clock()
        with self.lock:
            self.wbc, self.client = wbc, client
            self.phase, self.started_at = "running", now
            self.last_msg = None
        return {"session": info.get("session"), "transport": getattr(wbc, "transport", None),
                "active_ees": None if self.cfg.active is None else list(self.cfg.active),
                "layout": info.get("layout"), "mapping": info.get("mapping"), "started_at": now,
                "notes": list(info.get("hands_notes") or ([info["hands_note"]] if info.get("hands_note") else [])),
                "token": getattr(wbc, "token", None)}

    # -- the controller (docs/quest_teleop_node.md "The controller") ------------------------------------------

    def _load_controller(self) -> Optional[str]:
        if not self.data_dir:
            return None
        try:
            with open(os.path.join(self.data_dir, CONTROLLER_FILE)) as f:
                last = controller_name(json.load(f).get("last"))
            return last if last in self.controllers else None
        except (OSError, ValueError, AttributeError):
            return None

    def _save_controller(self) -> None:
        if not self.data_dir:
            return
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            path = os.path.join(self.data_dir, CONTROLLER_FILE)
            with open(path + ".tmp", "w") as f:
                json.dump({"last": self.controller_last}, f)
            os.replace(path + ".tmp", path)
        except OSError as e:
            self.events.add(f"controller choice not saved: {e}", "warn")

    def _probe(self, target: str) -> bool:
        """The controller's node answers (its socket, else the landing page's proxy): ``GET /state`` succeeds."""
        try:
            with NodeClient.for_instance(target, timeout=0.5) as c:
                c.get("/state")
            return True
        except Exception:  # noqa: BLE001
            return False

    def probe_controllers(self, known: Optional[dict] = None) -> dict:
        """name -> running (``known``: results already in hand, e.g. the poll's of the one in force)."""
        out = {k: (known[k] if known and k in known else self._probe(t)) for k, t in self.controllers.items()}
        self.controller_avail = out
        return out

    def resolve_controller(self, avail: dict, use: Optional[str] = None) -> tuple[str, str]:
        """(the controller to drive, why). ``auto``: the one running; both: the last explicit choice, else qp_wbc;
        none: qp_wbc (its Start then says why)."""
        use = use or self.controller_use
        if use != "auto":
            return use, "chosen"
        up = [k for k in self.controllers if avail.get(k)]
        if len(up) == 1:
            return up[0], "auto: the only one running"
        if not up:
            return "qp_wbc", "auto: none answers"
        if self.controller_last in up:
            return self.controller_last, "auto: both running, the last choice"
        return "qp_wbc", "auto: both running, no choice yet"

    def controller_info(self) -> dict:
        """/state ``controller``: in force (running) or what the next Start would use, the selector, availability."""
        key, why = self.resolve_controller(self.controller_avail)
        running = self.phase == "running"
        return {"in_force": self.controller if running else None, "next": self.controller if running else key,
                "why": None if running else why, "use": self.controller_use, "last_choice": self.controller_last,
                "available": dict(self.controller_avail), "instances": dict(self.controllers),
                "switching": self._switching, "switchable": None if not running else self._switch_refusal()}

    def _latch_tier(self) -> Optional[str]:
        c = self.client
        return c.latch.tier if c is not None else None

    def _switch_refusal(self) -> Optional[str]:
        """Why the controller cannot be switched now (running teleop), or None."""
        if self.episodes.current is not None or self.episodes.state == "resetting":
            return "an episode is open: stop it first (B), then switch"
        tier = self._latch_tier()
        if tier in ("armed", "hold"):
            return f"teleop is {tier}: disarm first (X), then switch"
        return None

    def set_controller(self, use: str) -> dict:
        """The selector: ``auto`` | ``qp_wbc`` | ``ik_wbc`` (the old names ``wbc`` / ``ik_teleop`` map to them).
        Stopped: the next Start uses it. Running: a different controller is switched to at once, only while disarmed
        and outside an episode (409 with the reason): the one in force disabled and released, the other opened
        (lease, hints, enable, session); still disarmed (Y arms)."""
        use = controller_name(use)
        if use != "auto" and use not in self.controllers:
            raise ValueError(f"controller: auto | {' | '.join(self.controllers)}, not {use!r}")
        avail = self.probe_controllers()
        with self.lock:
            phase = self.phase
            if phase in ("starting", "stopping") or self._switching:
                raise RequestError(409, f"teleop is {'switching' if self._switching else phase}: try again")
        key, why = self.resolve_controller(avail, use)
        switch = phase == "running" and key != self.controller
        if switch:
            refusal = self._switch_refusal()
            if refusal is None and not avail.get(key):
                refusal = f"{key} is not running (its node does not answer)"
            if refusal is not None:
                raise RequestError(409, f"switch to {key} refused: {refusal}")
            self._switch(key)
        elif phase != "running":
            self.controller = key
            self._set_target(self.controllers[key])
        self.controller_use = use
        if use != "auto":
            self.controller_last = use
            self._save_controller()
        if not switch:
            self.events.add(f"controller: {use}" + (f" -> {key} ({why})" if use == "auto" else "")
                            + ("" if phase == "running" else " (at the next Start)"))
        self.hub.state_changed()
        return self.controller_info()

    def _set_target(self, target: str) -> None:
        """The controller instance this node drives and reads (its stream follows)."""
        self.wbc_target = target
        rt = getattr(self.stream, "retarget", None)
        if rt is not None:
            rt(target)

    def _switch(self, key: str) -> None:
        old, target = self.controller, self.controllers[key]
        with self.lock:
            self._switching = True
        try:
            out = self._control_switch(target)
        finally:
            with self.lock:
                self._switching = False
        if out.get("switched"):
            self.controller = key
            self._set_target(target)
            with self.lock:
                self.started_at = out.get("started_at") or self.clock()
            if out.get("layout") is not None:
                self.layout = out["layout"]
            self.mapping = out.get("mapping")
            self.emit("controller", {"from": old, "to": key, "session": out.get("session"),
                                     "transport": out.get("transport"), "mapping": self.mapping})
            self.events.add(f"controller switched {old} -> {key}: session {out.get('session')} over "
                            f"{out.get('transport')}; disarmed (Y arms)"
                            + (f"; {'; '.join(out['problems'])}" if out.get("problems") else ""))
            return
        why = out.get("reason") or "unknown"
        if out.get("running"):
            self.events.add(f"controller switch to {key} failed ({why}): back on {old}", "warn")
            with self.lock:
                self.started_at = out.get("started_at") or self.clock()
            raise RequestError(409, f"switch to {key} failed: {why}; still on {old}")
        self.events.add(f"controller switch to {key} failed ({why}), and {old} could not be reopened: teleop stops",
                        "error")
        self.stop_teleop(f"controller switch failed: {why}")
        raise RequestError(409, f"switch to {key} failed: {why}; teleop stopped")

    def _control_switch(self, target: str) -> dict:
        """The switch on the teleop's own path (this process, or the control process): the client steps no more, the
        controller in force closed (``close_wbc``: disable, caps restored, release), the other opened
        (``_control_start``: lease, caps, hints, enable, session, a new client: disarmed). Failing, the old one is
        reopened. Returns ``{switched, running, reason?, session, transport, layout, mapping, started_at, ...}``."""
        with self.step_lock:
            with self.lock:
                c = self.client
                if self.phase != "running" or c is None:
                    raise RequestError(409, "teleop is not running")
                if c.latch.tier in ("armed", "hold"):
                    raise RequestError(409, f"teleop is {c.latch.tier}: disarm first (X)")
                old = self.wbc_target
                handles = (c, self.wbc)
                self.client = None
        stopped = self._control_stop(handles)
        self._set_target(target)
        try:
            info = self._control_start(self.cfg.wrist)
            return {**info, "switched": True, "running": True, "problems": stopped.get("problems") or []}
        except RequestError as e:
            self._set_target(old)
            try:
                info = self._control_start(self.cfg.wrist)
                return {**info, "switched": False, "running": True, "reason": str(e)}
            except RequestError as e2:
                with self.lock:
                    self.phase = "stopped"
                return {"switched": False, "running": False, "reason": f"{e}; reopening {old}: {e2}"}

    # -- the teleop as the node's other parts see it (haptics, sim aids; proc_node.py: from the control process) --

    def teleop_running(self) -> bool:
        return self.phase == "running" and self.client is not None

    def teleop_armed(self) -> bool:
        c = self.client
        return bool(c is not None and c.latch.armed)

    def engaged_hands(self) -> dict:
        """{hand: engaged} while running, else {}."""
        c = self.client
        core = c.core if c is not None else None
        if core is None:
            return {}
        if hasattr(core, "cores"):
            return {h: cc.status.state == "engaged" for h, cc in core.cores.items()}
        return {self.cfg.hand: core.status.state == "engaged"}

    def operator_input_active(self) -> bool:
        """Clutched, or a stick out of its dead zone (a missing frame counts as active: never pause blind)."""
        from .client import sticks_neutral
        c = self.client
        if c is not None and c.core.status.state == "engaged":
            return True
        frame = self.monitor.last
        return not frame or not sticks_neutral(frame)

    def _restore_hands(self) -> None:
        """The configured hand mapping back in ``self.cfg`` (``fit_hands`` narrows it while teleop runs)."""
        c = self.cfg
        c.hand, c.ee, hands, c.mirror, c.head_walk = self._hands_cfg
        c.hands = dict(hands) if hands else None
        c.base = True

    def active(self, ee: str) -> bool:
        """The EE's WBC slot is filled (unknown: yes)."""
        return self.cfg.active is None or ee in self.cfg.active

    def hands_text(self) -> str:
        """Which grip clutches which arm (for events and the page)."""
        hands = self.cfg.hands
        idle = lambda e: "" if self.active(e) else " (its slot is empty: does nothing)"    # noqa: E731
        if hands:
            return ", ".join(f"the {h} grip clutches {e}{idle(e)}" for h, e in hands.items())
        return (f"the {self.cfg.hand} grip clutches the arm" + (f" ({self.cfg.ee})" if self.cfg.ee != "arm" else "")
                + idle(self.cfg.ee))

    # -- operator profiles (operators.py) and the wrist calibration (wrist_calib.py) --------------------------

    def operators_info(self) -> dict:
        """The profiles (built in and the admin file's), the file's errors, the selected one and the one in force
        (the running teleop's; None when stopped). The file is read here: an edit shows at once."""
        profiles, errors = OP.load(self.operators_file)
        active = self.operator_active if self.phase == "running" else None
        return {"selected": self.operator, "active": active,
                "pending": bool(active is not None and active["name"] != self.operator),
                "profiles": {k: OP.summary({"name": k, **v}) for k, v in profiles.items()},
                "errors": errors, "file": str(self.operators_file or OP.path())}

    def set_operator(self, name: str) -> dict:
        """Select the operator profile; it applies at the next teleop Start (never to a running teleop: an
        engaged arm keeps its offsets). KeyError when unknown or invalid."""
        OP.get(name, self.operators_file)
        old, self.operator = self.operator, name
        if name != old:
            self.events.add(f"operator {name!r} selected" + (" (applies at the next Start)" if self.phase == "running"
                                                              else ""))
        self.hub.state_changed()
        return self.operators_info()

    def calibrate(self, method: str, hand: str = "both", seconds: float = 10.0) -> dict:
        out = self.calib.start(method, hand, seconds)
        self.events.add(f"wrist calibration ({method}, {hand}): collecting {seconds:g} s")
        self.hub.state_changed()
        return out

    def calibrate_save(self, name: str) -> dict:
        prof = self.calib.save(name)
        self.events.add(f"operator profile {name!r} saved: left {prof['left']}, right {prof['right']} m")
        self.hub.state_changed()
        return {"saved": OP.summary(prof), "operators": self.operators_info()}

    def set_mode(self, mode: str) -> dict:
        """Third or first person: where the sticks enter the frame chain (tools/quest_teleop/README.md). Read at
        each engagement, so it applies from the next grip; an engagement in progress keeps its mode."""
        if mode not in ("third", "first"):
            raise ValueError(f"mode must be 'third' or 'first', not {mode!r}")
        old, self.cfg.mode = self.cfg.mode, mode
        if mode != old:
            self.events.add(f"mode: {mode} person (from the next grip)")
        self.hub.state_changed()
        return {"mode": self.cfg.mode}

    def set_mirror(self, mode: str) -> dict:
        """The hand-to-arm pairing mode (two hands; ``off`` / ``auto`` / ``straight`` / ``mirror``, body_frozen.py
        "Mirror pairing"): decided at each engagement from all released. Changed only while no hand is engaged
        (409 otherwise); off / straight / mirror apply at once (released), auto at the next grip. ValueError for an
        unknown mode."""
        if mode not in MIRROR_MODES:
            raise ValueError(f"mirror must be one of {', '.join(MIRROR_MODES)}, not {mode!r}")
        with self.step_lock:                      # between the loop's steps: no engagement starts meanwhile
            c = self.client
            core = c.core if c is not None else None
            forced = c is not None and not self.cfg.hands     # running with one arm: mirror stays off
            if hasattr(core, "set_mirror"):
                try:
                    core.set_mirror(mode)
                except ValueError as e:
                    raise RequestError(409, str(e)) from None
            h = self._hands_cfg
            old = h[3]
            self._hands_cfg = (h[0], h[1], h[2], mode, h[4])   # the configured mode: every next start
            if not forced:
                self.cfg.mirror = mode
        if mode != old:
            self.events.add(f"mirror pairing: {mode}" + (" (forced off while one arm is active)" if forced and
                                                         mode != "off" else
                                                         " (from the next grip)" if mode == "auto" else ""))
        self.hub.state_changed()
        return {"mirror": self.cfg.mirror, "configured": mode,
                "forced_off": "one arm" if forced and mode != "off" else None, "pairing": self.pairing_info()}

    def pairing_info(self) -> Optional[dict]:
        """The hand-to-arm pairing in force (two hands; MultiCore.pairing_info), else None. Not running: the
        configured one (straight unless the mode forces mirror)."""
        c = self.client
        core = c.core if c is not None else None
        if hasattr(core, "pairing_info"):
            return core.pairing_info()
        hands = self.cfg.hands
        if not hands:
            return None
        m = self.cfg.mirror == "mirror" and set(hands) == {"left", "right"}
        pair = {"left": hands["right"], "right": hands["left"]} if m else dict(hands)
        return {"mode": self.cfg.mirror, "pairing": "mirror" if m else "straight", "hands": pair, "locked": False,
                "mirror": {e: m for e in hands.values()},
                "decision": None}

    def set_elbow_hint(self, on: bool) -> dict:
        """Send each engaged arm's elbow-swivel input (tools/quest_teleop/swivel.py) in the datagrams. On applies
        from each hand's next grip (the WBC anchors the robot's swivel at a new seq), off at once."""
        old, self.cfg.elbow_hint = self.cfg.elbow_hint, bool(on)
        if self.cfg.elbow_hint != old:
            self.events.add("elbow hint: " + ("on (from the next grip)" if on else "off"))
        self.hub.state_changed()
        return {"elbow_hint": self.cfg.elbow_hint, "swivel": self.swivel_info()}

    def swivel_info(self) -> Optional[dict]:
        """Per EE: the elbow-swivel input and hint (``TeleopCore.swivel_info``), while running; else None."""
        c = self.client
        core = c.core if c is not None else None
        if core is None or not hasattr(core, "swivel_info"):
            return None
        sw = core.swivel_info()
        return {core.cfg.ee: sw} if "hand" in sw else sw

    def set_hint_source(self, source: str) -> dict:
        """What moves the base hint while engaged: ``head`` (the headset), ``chest`` or ``hips`` (body tracking,
        smoothed, falling back to the headset). Read at each engagement: applies from the next grip."""
        if source not in ("head", "chest", "hips"):
            raise ValueError(f"hint source must be head, chest or hips, not {source!r}")
        old, self.cfg.hint_source = self.cfg.hint_source, source
        if source != old:
            self.events.add(f"base hint source: {source} (from the next grip)")
        self.hub.state_changed()
        return {"hint_source": self.cfg.hint_source}

    def set_tether(self, on: bool) -> dict:
        """The stick tether (tools/quest_teleop/body_frozen.py): engaged, the stick offset stays within
        ``tether_pos`` / ``tether_yaw`` of the WBC's commanded base. Read at each engagement: from the next grip."""
        old, self.cfg.tether = self.cfg.tether, bool(on)
        if self.cfg.tether != old:
            self.events.add(f"stick tether {'on' if on else 'off'} (from the next grip)")
        self.hub.state_changed()
        return {"tether": self.cfg.tether}

    def set_twist_source(self, source: str) -> dict:
        """The EE twist's source (tools/quest_teleop/body_frozen.py "The twist's source"): ``slope`` (the 60 ms fit of
        the target) or ``native`` (the controllers' own velocity, the fit as the per-frame fallback). Read at each
        engagement: from the next grip."""
        if source not in TWIST_SOURCES:
            raise ValueError(f"twist source must be one of {', '.join(TWIST_SOURCES)}, not {source!r}")
        old, self.cfg.twist_source = self.cfg.twist_source, source
        if source != old:
            self.events.add(f"EE twist source: {source} (from the next grip)")
        self.hub.state_changed()
        return {"twist_source": self.cfg.twist_source}

    def set_headless(self, on: bool) -> dict:
        """Third person, registered: the left stick moves the robot along the operator's facing (applies at once)."""
        old, self.cfg.headless = self.cfg.headless, bool(on)
        if self.cfg.headless != old:
            self.events.add(f"headless left stick {'on' if on else 'off'}")
        self.hub.state_changed()
        return {"headless": self.cfg.headless}

    def set_resume(self, enabled: Optional[bool] = None, grace_s: Optional[float] = None,
                   hold_max_s: Optional[float] = None, classes: Optional[dict] = None) -> dict:
        """The tiered recovery (arming.py ``ResumeConfig``): on / off, the grace window, the hold's maximum age and
        each transient class on / off. Applies at once (a hold in force is judged by the new values)."""
        r = self.resume
        if grace_s is not None and not (0.0 <= float(grace_s) <= 30.0):
            raise ValueError("grace_s must be within 0 .. 30 s")
        if hold_max_s is not None and not (0.0 < float(hold_max_s) <= 3600.0):
            raise ValueError("hold_max_s must be within 0 .. 3600 s")
        unknown = set(classes or {}) - set(TRANSIENT_CLASSES)
        if unknown:
            raise ValueError(f"unknown classes {sorted(unknown)}; known: {list(TRANSIENT_CLASSES)}")
        if enabled is not None:
            r.enabled = bool(enabled)
        if grace_s is not None:
            r.grace_s = float(grace_s)
        if hold_max_s is not None:
            r.hold_max_s = float(hold_max_s)
        for k, v in (classes or {}).items():
            r.classes[k] = bool(v)
        self.events.add("resume: " + ("on" if r.enabled else "off (every disarm needs Y)")
                        + f", grace {r.grace_s:g} s, hold max {r.hold_max_s:g} s, transient: "
                        + (", ".join(k for k, v in r.classes.items() if v) or "none"))
        self.hub.state_changed()
        return r.info()

    def set_top_speed(self, max_speed: Optional[float] = None, max_omega: Optional[float] = None) -> dict:
        """The top speed (m/s, rad/s; None keeps one): the sticks' full deflection, the hint clamp and, while teleop
        runs, the WBC caps this lease asserts (restored at stop). Running, the WBC takes them only while the base is
        still (disarmed, or the sticks at rest): otherwise 409 and nothing changes. ValueError beyond the bounds."""
        trial = set_top_speed(dataclasses.replace(self.cfg), max_speed, max_omega)   # validates; nothing changed yet
        with self.lock:
            wbc = self.wbc if self.phase == "running" else None
        if wbc is not None:
            try:
                assert_caps(wbc, top_speed_caps(trial))
            except Exception as e:  # noqa: BLE001
                msg = getattr(e, "detail", None) or str(e)
                raise RequestError(409, f"the WBC refused the caps (disarm first: they change only while the base "
                                        f"is still): {msg}") from None
        set_top_speed(self.cfg, max_speed, max_omega)
        self.events.add(f"top speed {self.cfg.stick_max_speed:g} m/s, {self.cfg.stick_max_omega:g} rad/s"
                        + (" (WBC caps too)" if wbc is not None else " (the WBC caps at the next Start)"))
        self.hub.state_changed()
        return {"max_speed": self.cfg.stick_max_speed, "max_omega": self.cfg.stick_max_omega}

    def stop_teleop(self, reason: str = "requested") -> dict:
        with self.lock:
            if self.phase != "running":
                return {"stopped": False, "phase": self.phase}
            self.phase = "stopping"
        handles = self._control_detach()   # the loop sends nothing more
        self.episodes.abort("teleop_stop", reason)
        self.hub.state_changed()
        out = self._control_stop(handles)
        problems = out.get("problems") or []
        with self.lock:
            self.phase, self.stop_reason = "stopped", reason
            self.mapping = None
            if problems:
                self.error = "stop: " + "; ".join(p.strip() for p in problems)
        self.set_enabled(False, "teleop stop")
        self.emit("teleop_stop", {"reason": reason})
        if self.recorder is not None:
            self.recorder.stop()            # it settles and closes on its own; never waited for here
        self.events.add(f"teleop stopped ({reason})" + (f": {'; '.join(problems)}" if problems else ""),
                        "warn" if reason != "requested" else "info")
        return {"stopped": True, "reason": reason, "engagements": out.get("engagements", 0)}

    def _control_detach(self):
        """The teleop's stop, first step (the control side): the loop steps the client no more."""
        with self.lock:
            client, wbc = self.client, self.wbc
            self.client = None
        return client, wbc

    def _control_stop(self, handles) -> dict:
        """The teleop's stop (the control side): the loop's current step finishes; the client closed, the WBC
        disabled, its caps restored, its lease released (``close_wbc``); the configured hand mapping back."""
        client, wbc = handles
        with self.step_lock:            # the loop's current step finishes; nothing is sent after this
            pass
        if client is not None:
            client.close()
        problems: list = []
        if wbc is not None:
            close_wbc(wbc, log=problems.append)
            wbc.close()
        with self.lock:
            self.wbc = None
            self._restore_hands()
        return {"problems": problems, "engagements": client.core.status.engagements if client is not None else 0}

    def _auto_stop(self, reason: str) -> None:
        threading.Thread(target=self.stop_teleop, args=(reason,), name="quest-teleop-stop", daemon=True).start()

    ESTOP_TIMEOUTS = {"wbc": 2.5, "arm": 1.0, "swerve": 1.0}   # the WBC answers after its own fan-out

    @property
    def arm_targets(self) -> list:
        """The e-stop's direct arm targets: ``--arm``'s; else the WBC's active arm nodes (its slots, the last read:
        Start, the 1 Hz poll); never read yet: with ``estop_scan`` the arm nodes on this machine, else none (the WBC
        fans out to its own)."""
        if self.arm_override is not None:
            return list(self.arm_override)
        if self.layout is not None:
            return list(dict.fromkeys(self.layout.ee_nodes.values()))
        if self.estop_scan:
            from ..wbc.slots import arm_instances_here
            return arm_instances_here()
        return []

    @property
    def arm_target(self) -> Optional[str]:
        return ",".join(self.arm_targets) or None

    @property
    def swerve_target(self) -> Optional[str]:
        """The e-stop's direct swerve target: ``--swerve``'s ("" none); else the WBC's base slot (none when empty);
        never read yet: with ``estop_scan`` the swerve on this machine (its socket), else none."""
        if self.swerve_override is not None:
            return self.swerve_override or None
        if self.layout is not None:
            return self.layout.swerve
        if self.estop_scan:
            from ..wbc.slots import socket_present
            return "swerve" if socket_present("swerve") else None
        return None

    def estop_source(self) -> str:
        """Where the e-stop's direct targets come from (for /state)."""
        if self.arm_override is not None and self.swerve_override is not None:
            return "options"
        if self.layout is not None:
            return "the WBC's slots" + (" (and options)" if self.arm_override is not None
                                        or self.swerve_override is not None else "")
        return "this machine's sockets (the WBC's slots not read yet)" if self.estop_scan else \
            "none yet (the WBC's slots not read; the WBC fans out to its own)"

    def mapping_info(self) -> dict:
        """The hand mapping: in force (running) or what the next Start would derive from the last read of the WBC
        (``preview``), with the configured mirror mode and whether one arm forces it off."""
        conf_mirror = self._hands_cfg[3]
        if self.mapping is not None:
            return {**self.mapping, "running": True, "mirror_configured": conf_mirror,
                    "override": self.hands_override}
        out = {"running": False, "mirror_configured": conf_mirror, "override": self.hands_override,
               "robot": None if self.layout is None else self.layout.robot,
               "base": None if self.layout is None else self.layout.base}
        if self.layout is None:
            return {**out, "source": None, "hands": None, "mirror": conf_mirror, "mirror_forced_off": None,
                    "error": None}
        try:
            m = derive(self.layout, self.hands_override, conf_mirror)
            return {**out, **m.doc(), "error": None}
        except MappingError as e:
            return {**out, "source": "override", "hands": None, "mirror": conf_mirror, "mirror_forced_off": None,
                    "error": str(e)}

    def estop(self, reason: str = "", source: str = "") -> dict:
        """E-stop the arm, the swerve and the WBC directly and IN PARALLEL (one thread each: a slow or dead one
        never delays the others; each latches and coasts), then stop teleop. ``latched``: any of them latched."""
        why, src = reason or "quest_teleop e-stop", source or self.name
        res: dict = {}

        def post(name: str, target: str) -> None:
            try:
                with NodeClient.for_instance(target, timeout=self.ESTOP_TIMEOUTS.get(name, self.ESTOP_TIMEOUTS["arm"])) as c:
                    r = c.post("/estop", {"reason": why, "source": src})
                res[name] = {"latched": bool(isinstance(r, dict) and r.get("latched", True)), "error": None,
                             "reply": r if isinstance(r, dict) else None}
            except Exception as e:  # noqa: BLE001
                res[name] = {"latched": False, "error": f"{type(e).__name__}: {e}"[:200], "reply": None}

        arms = self.arm_targets
        arms = [("arm" if len(arms) == 1 else a, a) for a in arms]
        targets = [(n, t) for n, t in (*arms, ("swerve", self.swerve_target), ("wbc", self.wbc_target)) if t]
        threads = [threading.Thread(target=post, args=nt, name=f"quest-estop-{nt[0]}", daemon=True) for nt in targets]
        for t in threads:
            t.start()
        with self._known_lock:
            self._estop_known = True
        self.emit("estop", {"reason": why, "source": src})
        self.episodes.abort("estop", why)
        deadline = time.monotonic() + max(self.ESTOP_TIMEOUTS.values()) + 0.5
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        out_t = {n: {k: v for k, v in res.get(n, {"latched": False, "error": "no answer in time"}).items()
                     if k != "reply"} for n, _ in targets}
        wbc = out_t.get("wbc", {})
        if wbc.get("latched"):
            self.wbc_estop = {"latched": True, "reason": why, "source": src, "t": self.clock()}
        for n, r in out_t.items():
            self.events.add(f"e-stop to the {n}: " + ("latched" if r["latched"] else f"FAILED: {r['error']}"),
                            "warn" if r["latched"] else "error")
        running = self.phase == "running"
        if running:
            self._auto_stop("e-stop")
        wr = (res.get("wbc") or {}).get("reply")
        out = {"latched": any(r["latched"] for r in out_t.values()), "targets": out_t,
               "forwarded": bool(wbc.get("latched")), "wbc_forwarded": wr.get("forwarded") if wr else None,
               "teleop_stopping": running}
        errs = [f"{n}: {r['error']}" for n, r in out_t.items() if r["error"]]
        if errs:
            out["error"] = "; ".join(errs)
        return out

    # -- headset control -------------------------------------------------------------------------------------

    def ar_url(self) -> Optional[str]:
        """The robot AR view the headset opens: ``--ar`` resolved like quest_ctl's (``:PORT`` = this machine's
        address on the route to the headset); None when off or there is no route."""
        if not self.ar or self.ar == "off":
            return None
        try:
            return quest_ctl.resolve_ar(self.ar, self.quest_host)
        except OSError as e:
            self._ctl_log(f"AR view off: no route to the headset at {self.quest_host} ({e})")
            return None

    def set_stream_host(self, host: str) -> None:
        """The headset stream from ``host`` from now on (another path)."""
        self.quest_host = host
        self.reader.set_address(host)

    def _choose_route(self, log_to=None):
        """The path for this command (``route_select``); the stream follows a reachable one. None: no selection."""
        if self.route_select is None:
            return None
        route = self.route_select(self.ssh_host)
        self.route = route
        (log_to or self._ctl_log)(route.describe())
        if route.reachable and route.address != self.quest_host:
            old = self.quest_host
            self.set_stream_host(route.address)
            self.events.add(f"headset path: {route.path} {route.address} (was {old})",
                            "info" if route.path != "lan" else "warn")
        return route

    def _stream_connected(self) -> bool:
        return bool(self.monitor.snapshot(self.clock()).get("connected"))

    def _watch_route(self) -> None:
        """The 1 Hz poll: the stream not connected for ``ROUTE_RETRY_S`` (and no quest command running): look for
        another path in the background, every ``ROUTE_RETRY_S`` while it stays down."""
        if self.route_select is None or self.ctl["busy"] or self._route_busy:
            return
        now = self.clock()
        if self._stream_connected():
            self._route_down = None
            return
        if self._route_down is None:
            self._route_down = now
        if now - self._route_down < ROUTE_RETRY_S or now - self._route_checked < ROUTE_RETRY_S:
            return
        self._route_checked, self._route_busy = now, True

        def run():
            try:
                self._choose_route(log_to=lambda s: log.info("stream not connected; %s", s))
            except Exception as e:  # noqa: BLE001
                log.warning("headset path: %s", e)
            finally:
                self._route_busy = False
        threading.Thread(target=run, name="quest-route", daemon=True).start()

    def _ctl_log(self, line: str) -> None:
        for s in str(line).splitlines() or [""]:
            self.ctl["lines"].append({"t": self.clock(), "wall": time.time(), "line": s})
            log.info("quest %s: %s", self.ctl["command"], s)
        self.hub.state_changed()

    def quest_command(self, command: str) -> dict:
        """``up`` or ``down`` (quest_ctl), in the background with an overall timeout. Only ever on request."""
        if command not in ("up", "down"):
            raise RequestError(404, f"unknown headset command {command!r}")
        with self.lock:
            if self.ctl["busy"]:
                raise RequestError(409, f"quest {self.ctl['command']} is still running")
            self.ctl.update(busy=True, command=command, rc=None, started=self.clock(), finished=None,
                            timed_out=False)
            self.ctl["lines"].clear()
        threading.Thread(target=self._run_ctl, args=(command,), name=f"quest-{command}", daemon=True).start()
        self.events.add(f"quest {command} (ssh {self.ssh_host})")
        return self.ctl_info()

    def _run_ctl(self, command: str) -> None:
        deadline = self.clock() + self.ctl_timeout
        rc = None
        try:
            route = self._choose_route()
            inner = self.runner_factory(self.ssh_host) if route is None else self.runner_factory(self.ssh_host, route)
            runner = DeadlineRunner(inner, deadline, self.clock)
            ctl = quest_ctl.QuestCtl(runner, self.quest_host, port=self.quest_port, probe=self.probe,
                                     log=self._ctl_log, clock=self.clock, lan_cache=self.lan_cache)
            if command == "up":
                ar = self.ar_url()
                self._ctl_log(f"robot AR: {ar or 'off'}")
                wait = max(1.0, min(self.wait, deadline - self.clock()))
                if self.body != "off":
                    self._ctl_log(f"body tracking: {self.body}")
                rc = ctl.up(self.scheme, False, False, wait, ar, self.body)
            else:
                rc = ctl.down()
        except Exception as e:  # noqa: BLE001
            self._ctl_log(f"error: {type(e).__name__}: {e}")
            rc = 1
        timed_out = self.clock() >= deadline
        with self.lock:
            self.ctl.update(busy=False, rc=rc, finished=self.clock(), timed_out=timed_out)
        self._ctl_log(f"quest {command}: " + ("ok" if rc == 0 else f"failed (exit {rc})") +
                      (" — timed out" if timed_out else ""))
        self.events.add(f"quest {command} " + ("ok" if rc == 0 else f"failed (exit {rc})"),
                        "info" if rc == 0 else "warn")

    def ctl_info(self) -> dict:
        c = self.ctl
        return {"busy": c["busy"], "command": c["command"], "rc": c["rc"], "timed_out": c["timed_out"],
                "started": c["started"], "finished": c["finished"], "lines": list(c["lines"]),
                "route": None if self.route is None else self.route.info(),
                "lan": None if self.lan_cache is None else (self.lan_cache.known or None)}

    # -- the loop --------------------------------------------------------------------------------------------

    def _loop(self) -> None:
        next_row = 0.0
        self.diag = getattr(self, "diag", None) or StallDiag()
        timing = self.timing
        while not self._stop.is_set():
            client = self.client
            if client is not None:
                with self.step_lock:
                    if self.client is client:
                        try:
                            msg = client.step(wait=0.02)
                        except Exception as e:  # noqa: BLE001 (a bug or a closed socket: stop, never spin)
                            log.exception("teleop step")
                            self.error = f"step: {type(e).__name__}: {e}"
                            self._auto_stop("client error")
                            msg = None
                            time.sleep(0.05)
                        if msg is not None:
                            self.last_msg, self.last_sent_at = msg, self.clock()
                        timing.step(getattr(client, "step_stats", None), self.clock())
            else:
                self.monitor.get(timeout=0.02)
                self.monitor.drain()
            now = self.clock()
            timing.iteration(now)
            try:
                self.haptics.update(now)
            except Exception:  # noqa: BLE001 (feedback never stops the loop)
                log.exception("haptics")
            if now >= next_row:
                next_row = now + ROW_PERIOD
                self._publish(now, client)
            if client is not None and self.phase == "running":
                self._watch(now)
            self._after_iteration(now, client)

    def _after_iteration(self, now: float, client) -> None:
        """The control process's IPC (control_proc.py); nothing in-process."""

    def _watch(self, now: float) -> None:
        """Stop when the WBC stream is gone for 2 s (the WBC node is down)."""
        _, t = self.stream.latest()
        if self.started_at is not None and now - self.started_at > 2.0 and (t is None or now - t > 2.0):
            self._auto_stop("the WBC stream is gone")

    def client_state(self) -> str:
        if self.phase in ("starting", "stopping"):
            return self.phase
        c = self.client
        if c is None:
            return "stopped"
        s = c.core.status
        if s.state == "needs_release" and s.reason.startswith("engagement refused"):
            return "refused"
        return s.state if s.state in CLIENT_STATES else "waiting"

    def _publish(self, now: float, client: Optional[TeleopClient]) -> None:
        row = dict.fromkeys(FIELDS, nan)
        cs = self.client_state()
        row.update(t=now, client_state=CLIENT_STATES.index(cs), sending=float(bool(client and client.sending)))
        h = self.monitor.snapshot(now)
        d = self.monitor.last or {}
        row.update(quest_connected=float(h["connected"]), quest_rate=h["rate_hz"],
                   quest_age=nan if h["age"] is None else h["age"],
                   quest_focused=nan if h["focused"] is None else float(bool(h["focused"])),
                   quest_xr=float(_xr_index(d.get("xr_session_state"))) if d else nan)
        for k, v in (h["hands"] or {}).items():
            row[f"{k}_valid"], row[f"{k}_engaged"] = float(v["valid"]), float(v["engaged"])
            row[f"{k}_gripper"] = nan if v["gripper"] is None else v["gripper"]
        bp = h["battery"]["pct"]
        row["battery_pct"] = nan if bp is None else bp
        wrow, wt = self.stream.latest()
        if wrow is not None:
            ee = self.cfg.ee
            row["wbc_armed"] = wrow.get("armed", nan)
            row.update(wbc_state=wrow.get("state", nan), wbc_base_mode=wrow.get("base_mode", nan),
                       wbc_limited=wrow.get("limited", nan), wbc_limited_by=wrow.get("limited_by", nan),
                       wbc_age=now - wt, base_x=wrow.get("base_x", nan), base_y=wrow.get("base_y", nan),
                       base_yaw=wrow.get("base_yaw", nan))
            for a in "xyz":
                row[f"ee_cmd_{a}"] = wrow.get(f"{ee}_cmd_{a}", nan)
                row[f"ee_tgt_{a}"] = wrow.get(f"{ee}_tgt_{a}", nan)
        if client is not None:
            core = client.core
            row["armed"] = float(client.latch.armed)
            row["tier"] = float(TIERS.index(client.latch.tier)) if client.latch.tier in TIERS else nan
            g = client.gate
            row["quest_latency"] = nan if g.latency is None else g.latency
            row["quest_rate_short"] = g.rate(now)
            row["quest_discontinuities"] = float(client.gate.counts.get("discontinuities", 0))
            row["engagements"] = float(core.status.engagements)
            row["sent"] = float(client.wbc.sent.get("target", 0))
            msg = self.last_msg
            try:
                pos = msg["ees"][self.cfg.ee]["pos"] if msg and msg.get("type") == "target" else None
            except (KeyError, TypeError):
                pos = None
            if pos is not None:
                row.update(sent_x=pos[0], sent_y=pos[1], sent_z=pos[2])
            eng, hint = core.eng, core.hint
            if eng is not None and hint is not None:
                row.update(hint_x=hint["pose"]["x"], hint_y=hint["pose"]["y"], hint_yaw=hint["heading"]["yaw"])
                o = core.offset
                row.update(offset_x=float(o[0]), offset_y=float(o[1]), offset_yaw=float(o[2]))
                try:
                    hd = eng.robot.r[:2, :2] @ np.asarray(eng.head_d, float)[:2]
                    row.update(head_x=float(eng.robot.p[0] + hd[0]), head_y=float(eng.robot.p[1] + hd[1]),
                               head_yaw=float(eng.robot.yaw + eng.head_dyaw))
                except (AttributeError, TypeError, ValueError):
                    pass
        values = [_f(row[k]) for k in FIELDS]
        self.hub.publish_rows(np.array([values]), "tick")
        self.latest = {k: (v if math.isfinite(v) else None) for k, v in zip(FIELDS, values)}
        if cs != self._client_state:
            self._client_state = cs
            self.hub.state_changed()

    # -- the WBC echo ----------------------------------------------------------------------------------------

    def _poll_wbc(self) -> None:
        c: Optional[NodeClient] = None
        c_target = None
        lost = 0
        while not self._stop.wait(1.0):
            t0 = self.clock()
            if c is not None and c_target != self.wbc_target:     # the controller switched: poll the new one
                c.close()
                c = None
            try:
                if c is None:
                    c_target = self.wbc_target
                    c = NodeClient.for_instance(c_target, timeout=1.0)
                s = c.get("/state")
                lay = Layout.from_state(s)
                if lay is not None:           # the WBC's parts (the e-stop's direct targets, the mapping preview)
                    self.layout = lay
                e = s.get("estop") or {}
                lease = s.get("lease") or {}
                self.wbc_estop = e if e.get("latched") else None
                self.wbc_state = {
                    "reachable": True, "error": None, "state": s.get("state"), "enabled": s.get("enabled"),
                    "armed": s.get("armed"), "disarm_reason": s.get("disarm_reason"),
                    "holder": s.get("holder"), "fault": s.get("fault"), "hold_reason": s.get("hold_reason"),
                    "disabled_reason": s.get("disabled_reason"), "limited_by": s.get("limited_by"),
                    "base_mode": ((s.get("hints") or {}).get("base") or {}).get("mode"),
                    "lease": {"held": bool(lease.get("held")), "holder": lease.get("holder")},
                    "estop": {"latched": bool(e.get("latched")), "reason": e.get("reason"), "source": e.get("source")},
                    "dropped": (s.get("session") or {}).get("dropped")}
                self._poll_events(self.wbc_state)
            except Exception as ex:  # noqa: BLE001
                self.wbc_state = {"reachable": False, "error": f"{type(ex).__name__}: {ex}"[:200]}
                if c is not None:
                    c.close()
                    c = None
            try:
                key = next((k for k, t in self.controllers.items() if t == c_target), None)
                self.probe_controllers({key: bool(self.wbc_state.get("reachable"))} if key else None)
            except Exception as ex:  # noqa: BLE001
                log.warning("controller probe: %s", ex)
            # the watchdog: only polls that began after the start (or a switch) finished count
            if self._switching or c_target != self.wbc_target:
                lost = 0
            elif self.phase == "running" and self.started_at is not None and t0 > self.started_at + 0.5:
                w = self.wbc_state
                why = None
                if w.get("reachable"):
                    if w["estop"]["latched"]:
                        why = "the WBC e-stop is latched"
                    elif w.get("fault"):
                        why = f"WBC fault: {w['fault']}"
                    elif not w.get("enabled") and not self._disabled_by_x():
                        # (disabled by our own X: the session stays open, Y re-enables)
                        why = f"the WBC was disabled ({w.get('disabled_reason') or 'no reason'})"
                    elif w["lease"]["holder"] != CLIENT_NAME:
                        why = f"the WBC lease is no longer ours ({w['lease']['holder'] or 'free'})"
                lost = lost + 1 if why else 0
                if lost >= 2 or (why and "e-stop" in why):
                    lost = 0
                    self._auto_stop(why)
            try:
                self._watch_route()
            except Exception as ex:  # noqa: BLE001
                log.warning("headset path watch: %s", ex)
            self.hub.state_changed()
        if c is not None:
            c.close()

    def _poll_events(self, w: dict) -> None:
        """Events from what the 1 Hz poll sees change (between two polls, so a poll that raced our own request is not
        mistaken for someone else's): an e-stop or a fault not seen yet, a hold, an enable / disable."""
        prev = self._poll_prev
        cur = self._poll_prev = {"latched": w["estop"]["latched"], "fault": w.get("fault"),
                                 "hold": w.get("hold_reason"), "enabled": bool(w.get("enabled"))}
        if cur["latched"] and not prev.get("latched"):
            with self._known_lock:
                new, self._estop_known = not self._estop_known, True
            if new:
                e = w["estop"]
                self.emit("estop", {"reason": e.get("reason") or "", "source": e.get("source") or "wbc"})
                self.episodes.abort("estop", e.get("reason") or "the WBC e-stop is latched")
        elif not cur["latched"]:
            self._estop_known = False
        if cur["fault"]:
            self._fault(str(cur["fault"]))
        else:
            row, _ = self.stream.latest()
            st = (row or {}).get("state")
            if st is None or not math.isfinite(st) or int(st) != 5:
                self._fault_known = False
        if cur["hold"] and cur["hold"] != prev.get("hold"):
            self.emit("hold", {"reason": cur["hold"]})
        if prev and cur["enabled"] != prev.get("enabled") and self.phase == "running":
            self.set_enabled(cur["enabled"], "seen enabled" if cur["enabled"]
                             else (w.get("disabled_reason") or "seen disabled"))

    def _disabled_by_x(self) -> bool:
        c = self.client
        return bool(c is not None and c.latch.disabled_by_client)

    # -- state -----------------------------------------------------------------------------------------------

    def teleop_info(self) -> dict:
        c, w = self.client, self.wbc
        core = c.core if c else None
        lt = c.latch if c else None
        now = self.clock()
        return {"phase": self.phase, "state": self.client_state(),
                "armed": bool(lt and lt.armed), "arm_seq": lt.arm_seq if lt else None,
                "disarm_reason": (None if lt.armed else lt.reason) if lt else None,
                "disabled_by_x": bool(lt and lt.disabled_by_client), "presses": lt.presses if lt else 0,
                "tier": lt.tier_info(now) if lt else {"tier": "disarmed", "why": "teleop not running", "hold": None,
                                                     "resumes": 0, "config": self.resume.info()},
                "input": None if c is None else {
                    "fresh": c.gate.fresh(now), "why": None if c.gate.fresh(now) else c.gate.why_stale(now),
                    "latency_ms": None if c.gate.latency is None else round(c.gate.latency * 1e3, 1),
                    "rate_hz": round(c.gate.rate(now), 1), "late": c.gate.counts.get("late", 0),
                    "slow": c.gate.counts.get("slow", 0)},
                "sending": bool(c and c.sending), "reason": core.status.reason if core else None,
                "refused": dict(core.status.refused) if core else {},
                "engagements": core.status.engagements if core else 0,
                "registered": bool(core and core.status.registered),
                "registration": core.status.registration if core else "",
                "hands": core.hands_status() if core is not None and hasattr(core, "hands_status") else None,
                "pairing": self.pairing_info(),
                "hint": {"selected": self.cfg.hint_source,
                         "engaged_source": core.eng.hint_source if core and core.eng else None,
                         "in_force": core.status.hint_in_force if core else None,
                         "confidence": core.status.hint_confidence if core else None,
                         "why_not": (core.status.hint_reason or None) if core else None,
                         "switches": core.status.hint_switches if core else 0},
                "tether": core.status.tether if core else None,
                "twist": {"selected": self.cfg.twist_source,
                          "engaged_source": core.eng.twist_source if core and core.eng else None,
                          **(core.status.twist if core else {"native": 0, "slope": 0, "fallback": {}})},
                "swivel": self.swivel_info(),
                "operator": self.operator_active if c is not None else None,
                "sent": dict(w.sent) if w else None, "renew_errors": w.renew_errors if w else None,
                "transport": w.transport if w else None, "session": w.session if w else None,
                "wbc_caps": dict(w.caps) if w else None,
                "last_sent_age": None if self.last_sent_at is None or c is None
                else round(self.clock() - self.last_sent_at, 3),
                "stop_reason": self.stop_reason, "started_at": self.started_at if c else None}

    def control_state(self, now: float) -> dict:
        """The control side's part of /state (the control process's snapshot in proc_node.py): the teleop, the
        headset link, the WBC stream, the stall diagnosis, real time, the loop's timing, this process's CPU."""
        _, wt = self.stream.latest()
        slow = self._slow_state
        if slow is None or now - slow[0] >= SLOW_STATE_S or now < slow[0]:
            slow = self._slow_state = (now, {
                "diag": self.diag.snapshot() if getattr(self, "diag", None) is not None else None,
                "timing": self.timing.snapshot(now), "cpu": self.cpu.info()})
        return {"teleop": self.teleop_info(), "headset": self.monitor.snapshot(now),
                "stream": {"stream_age": None if wt is None else round(now - wt, 4),
                           "stream_error": self.stream.last_error},
                "realtime": getattr(self, "realtime", None), **slow[1]}

    def process_info(self, cs: dict) -> dict:
        """/state ``process``: where the teleop runs, each process's CPU (thread mode: one process)."""
        return {"mode": "thread", "server": cs.get("cpu"), "control": None}

    def state(self) -> dict:
        now = self.clock()
        return self._state_doc(now, self.control_state(now))

    def _state_doc(self, now: float, cs: dict) -> dict:
        w = self.wbc_state
        lease = w.get("lease") or {"held": False, "holder": None}
        e = self.wbc_estop or {}
        cfg = self.cfg
        hs = cs.get("headset") or {}
        return {
            "state": self.client_state(),
            "error": self.error,
            "diag": cs.get("diag"),
            "realtime": cs.get("realtime"),
            "timing": cs.get("timing"),
            "process": self.process_info(cs),
            "teleop": cs.get("teleop"),
            "headset": hs,
            "wbc": {**w, **(cs.get("stream") or {"stream_age": None, "stream_error": None})},
            "lease": {"held": bool(lease.get("held")), "holder": lease.get("holder"),
                      "ours": self.phase == "running" and lease.get("holder") == CLIENT_NAME},
            "estop": {"latched": bool(e.get("latched")), "reason": e.get("reason"), "source": e.get("source"),
                      "t": e.get("t"), "on": "wbc"},
            "ctl": self.ctl_info(),
            "battery_pct": ((hs.get("battery") or {}).get("pct")),
            "controller": self.controller_info(),
            "config": {"wbc": self.wbc_target, "controllers": dict(self.controllers), "arm": self.arm_target, "swerve": self.swerve_target,
                       "estop_targets": self.estop_source(), "robot": None if self.layout is None else self.layout.robot,
                       "mapping": self.mapping_info(), "base": cfg.base,
                       "max_latency_ms": round(self.max_latency * 1e3, 1), "min_rate": self.min_rate,
                       "quest_host": self.quest_host, "quest_port": self.quest_port,
                       "ssh_host": self.ssh_host, "ar": self.ar, "scheme": self.scheme, "body": self.body, "hand": cfg.hand, "ee": cfg.ee,
                       "hands": dict(cfg.hands) if cfg.hands else None,
                       "active_ees": None if cfg.active is None else list(cfg.active),
                       "head_walk": cfg.head_walk, "mode": cfg.mode, "hint_source": cfg.hint_source, "headless": cfg.headless,
                       "mirror": cfg.mirror, "elbow_hint": cfg.elbow_hint, "tether": cfg.tether,
                       "twist_source": cfg.twist_source,
                       "operator": self.operator,
                       "max_speed": cfg.stick_max_speed, "max_omega": cfg.stick_max_omega, "gripper": cfg.gripper, "stale_ms": round(self.stale_s * 1e3, 1),
                       "ctl_timeout": self.ctl_timeout, "data_dir": self.data_dir, "sim": self.sim,
                       "reset_timeout": self.episodes.reset_timeout, "resume": self.resume.info()},
            "latest": self.latest,
            "sim_aids": None if self.aids is None else self.aids.info(),
            "calibration": self.calib.info(),
            "haptics": self.haptics.info(now),
            "recording": {"enabled": False} if self.recorder is None else self.recorder.info(),
            "episode": self.episodes.open_episode(),
            "episodes": self.episodes.info(),
            "task": self.episodes.task,
            "last_event": self.eventlog.last,
            "eventlog": self.eventlog.info(),
            "oplog": {"subscribers": self.oplog.subscribers, "records": dict(self.oplog.counts)},
            "events": self.events.list()[-30:],
        }
