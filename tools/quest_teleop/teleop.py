#!/usr/bin/env python3
"""Quest whole-body teleop through the WBC node (runs on the Mac or erid, never the Pi).

    python tools/quest_teleop/teleop.py --quest 100.72.77.83 --wbc http://botcore-desktop.local/nodes/qp_wbc
    python tools/quest_teleop/teleop.py --quest 127.0.0.1 --wbc http://127.0.0.1:8150   # fake headset + sim

Reads the headset's ``teleop.quest_state.v1`` stream (TCP 9391), applies the remote-consumer rules and the
body-frozen scheme (README.md), and drives the WBC: lease, hints, enable, a datagram session; then one datagram per
batch of new headset frames. **Nothing moves until Y (left controller) arms; X disarms and disables** (README
"Arming: Y and X"). Disarmed it sends keep-alives with ``armed: false``; stale, late or invalid input disarms.
Ctrl-C: stop sending, disable, release the lease.
"""
from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("quest_teleop.step")
STEP_SLOW_S = 0.08       # a teleop step longer than this is logged with its phases (stall diagnosis)

if __package__ in (None, ""):
    _here = Path(__file__).resolve()
    sys.path.insert(0, str(_here.parent.parent))
    try:
        import robot_utils  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(_here.parents[2] / "src"))
    from quest_teleop.arming import ArmLatch, LatchConfig, ResumeConfig   # noqa: E402
    from quest_teleop.body_frozen import MIRROR_MODES, Config, RobotState, make_core, set_top_speed   # noqa: E402
    from quest_teleop.hands import Layout, Mapping, MappingError, derive, fallback, parse_override   # noqa: E402,F401
    from quest_teleop.quest_stream import (DEFAULT_PORT, MAX_LATENCY_S, MIN_RATE_HZ, STALE_S, QuestGate,   # noqa: E402
                                           QuestReader)
    from quest_teleop.wbc_client import WbcClient, WbcStream   # noqa: E402
else:
    from .arming import ArmLatch, LatchConfig, ResumeConfig
    from .body_frozen import MIRROR_MODES, Config, RobotState, make_core, set_top_speed
    from .hands import Layout, Mapping, MappingError, derive, fallback, parse_override   # noqa: F401
    from .quest_stream import DEFAULT_PORT, MAX_LATENCY_S, MIN_RATE_HZ, STALE_S, QuestGate, QuestReader
    from .wbc_client import WbcClient, WbcStream


class Actions:
    """The latch's HTTP requests (``enable`` / ``disable`` on the WBC client), one at a time off the loop (a slow
    enable never delays X); ``drain()`` returns the results ``(what, ok, detail)``. ``sync``: run inline (tests)."""

    def __init__(self, wbc, sync: bool = False, checks: Optional[dict] = None):
        self.wbc, self.sync = wbc, sync
        self.checks = checks or {}                 # what -> a callable run first (raises: the request fails)
        self._q: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self.busy: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        if not sync:
            self._thread = threading.Thread(target=self._loop, name="quest-wbc-actions", daemon=True)
            self._thread.start()

    def request(self, what: str) -> None:
        if self.sync:
            self._run(what)
        else:
            self._q.put(what)

    def _run(self, what: str) -> None:
        self.busy = what
        try:
            if what in self.checks:
                self.checks[what]()
            out = getattr(self.wbc, "disarm_reason" if what == "why" else what)()
            self._results.put((what, True, out if what == "why" else ""))
        except Exception as e:  # noqa: BLE001 (reported to the latch)
            self._results.put((what, False, str(getattr(e, "detail", None) or e)[:200]))
        finally:
            self.busy = None

    def _loop(self) -> None:
        while True:
            what = self._q.get()
            if what is None:
                return
            self._run(what)

    def drain(self) -> list:
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        if self._thread is not None:
            self._q.put(None)


def default_hints(cfg: Config) -> dict:
    """Session defaults set over HTTP at start; each datagram overrides ``base`` with the live state. Only the WBC's
    active EEs (``cfg.active``): it refuses hints for an empty slot's EE."""
    ees = [e for e in (list((cfg.hands or {}).values()) or [cfg.ee]) if cfg.active is None or e in cfg.active]
    return {"base": {"mode": "locked"},
            "ees": {e: {"weights": {"position": 1.0, "orientation": 0.3}} for e in ees}}


def fit_hands(cfg: Config) -> Optional[str]:
    """A WBC without slots in /state (``map_hands``): fit the hand mapping in ``cfg`` (the configured one on entry) to
    the WBC's active EEs ``cfg.active``, in place; returns what changed (an event's text) or None. Two hands with one arm slot empty: one-hand teleop, the
    hand whose EE is active driving it (mirror pairing off); a hand whose EE's slot is empty does nothing (its targets
    are never sent: ``TeleopClient._send``)."""
    act = cfg.active
    if act is None:
        return None
    if cfg.hands:
        kept = {h: e for h, e in cfg.hands.items() if e in act}
        if len(kept) == len(cfg.hands):
            return None
        gone = ", ".join(f"{e} ({h} hand)" for h, e in cfg.hands.items() if e not in act)
        if len(kept) == 1:
            (cfg.hand, cfg.ee), = kept.items()
            cfg.hands, cfg.mirror = None, "off"
            return f"one-hand teleop: the WBC's slot for {gone} is empty; the {cfg.hand} grip clutches {cfg.ee}"
        if kept:
            cfg.hands = kept
            cfg.hand, cfg.ee = next(iter(kept.items()))
            return f"the WBC's slots for {gone} are empty: those hands do nothing"
        cfg.hands, cfg.mirror = None, "off"
        return f"the WBC's slots for {gone} are empty: no hand drives an arm (the sticks still drive the base)"
    if cfg.ee not in act:
        return f"the WBC's slot for {cfg.ee} is empty: the {cfg.hand} hand does nothing"
    return None


class TeleopClient:
    """The loop: headset frames in, one datagram out per batch of new frames; the armed latch (``arming.py``)
    decides whether that is a target (armed) or a keep-alive with ``armed: false``."""

    def __init__(self, cfg: Config, reader: QuestReader, stream: WbcStream, wbc: WbcClient, *,
                 stale_s: float = STALE_S, clock: Callable[[], float] = time.monotonic,
                 max_latency: float = MAX_LATENCY_S, min_rate: float = MIN_RATE_HZ,
                 latch: LatchConfig = LatchConfig(), sync_http: bool = False,
                 resume: Optional[ResumeConfig] = None):
        self.cfg = cfg
        self.reader, self.stream, self.wbc = reader, stream, wbc
        self.gate = QuestGate(stale_s, max_latency=max_latency, min_rate=min_rate)
        self.core = make_core(cfg)                 # two hands (cfg.hands): one core per hand (MultiCore)
        self.core.on_disarm("not armed yet")       # nothing live until a Y press arms
        clutch = tuple(cfg.hands) if cfg.hands else (cfg.hand,)
        self.latch = ArmLatch(latch, getattr(wbc, "arm_seq_floor", 0) or 0, resume, clutch)
        self.actions = Actions(wbc, sync_http, checks={"enable": self._check_slots})
        self.clock = clock
        self.sending = False
        self.sent_log: Optional[list] = None   # tests: every datagram sent
        self.step_stats: Optional[tuple] = None   # the newest step with frames: (work s, frames, oldest arrival)
        # observers (the teleop node's event log and episodes; all called on the loop's thread):
        # on_frame(frame, verdict, now, fresh) after the latch and the core saw a frame, before its latch events;
        # on_step(now, fresh, why_stale) once per step before the latch's tick;
        # on_event(event) for each latch event (("armed", arm_seq) / ("disarmed", reason)) and HTTP result
        # (("enable" | "disable", ok, detail)), and the core's (("pairing", detail): the mirror pairing locked at an
        # engagement)
        self.on_frame: Optional[Callable] = None
        self.on_step: Optional[Callable] = None
        self.on_event: Optional[Callable] = None

    def _check_slots(self) -> None:
        """Before an enable (Y after X): the WBC's active EEs must still be this client's (slots change while it is
        disabled); otherwise the enable fails with the reason (Stop and Start teleop re-reads them)."""
        active = self.cfg.active
        if active is None or not hasattr(self.wbc, "active_ees"):
            return
        now = self.wbc.active_ees()
        if now is not None and list(now) != list(active):
            raise RuntimeError(f"the WBC's arm slots changed ({', '.join(active)} -> {', '.join(now)}): stop and "
                               "start teleop")

    def session_opened(self, info: dict) -> None:
        """After ``POST /session``: number presses above the WBC's arm_seq floor."""
        self.latch.set_floor(int((info or {}).get("arm_seq") or 0))

    def robot(self):
        """The newest WBC row as a ``RobotState`` (two hands: ``{ee: RobotState}``, one per arm)."""
        row, t = self.stream.latest()
        if row is None:
            return None
        ees = getattr(self.core, "ees", None)
        if ees:
            return {e: RobotState.from_row(row, t, e) for e in ees}
        return RobotState.from_row(row, t, self.cfg.ee)

    def _send(self, kind: str, body: Optional[dict] = None) -> Optional[dict]:
        armed, seq = self.latch.armed, self.latch.arm_seq
        act = self.cfg.active
        if body is not None and act is not None and any(e not in act for e in body.get("ees") or {}):
            body = {**body, "ees": {e: v for e, v in body["ees"].items() if e in act}}   # an empty slot's: never sent
        try:
            msg = self.wbc.send_alive(armed, seq) if kind == "alive" else self.wbc.send_target(body, armed, seq)
        except (RuntimeError, OSError):          # no session (yet), or the socket is gone
            return None
        if armed and kind == "target":
            self.latch.sent_arm(msg["seq"])
        if self.sent_log is not None:
            self.sent_log.append(msg)
        return msg

    def _latch_events(self, frame: Optional[dict]) -> None:
        """The latch's requests go to the HTTP worker; a disarm is sent at once (``armed: false``) and resets the
        core; an arm resets the core's gates (after the arming frame went through it)."""
        for what in self.latch.requests:
            self.actions.request(what)
        self.latch.requests.clear()
        for ev in self.latch.events:
            if ev[0] == "disarmed":
                self.core.on_disarm(f"disarmed: {ev[1]}")
                self._send("alive")
            elif ev[0] == "hold":                # transient: disarmed on the wire; a re-grip resumes
                self.core.on_disarm(f"hold: {ev[1]}")
                self._send("alive")
            elif ev[0] == "resume_refused":      # the WBC did not take the resume: back to the hold
                self.core.on_disarm("hold: the WBC refused the resume")
                self._send("alive")
            elif ev[0] == "resumed":             # keeps the engagement captured on this frame
                self.core.on_resume(frame)
            elif ev[0] == "armed":
                self.core.on_arm(frame)
            if self.on_event is not None:
                self.on_event(ev)
        self.latch.events.clear()
        for what, ok, detail in self.actions.drain():
            if what == "enable":                 # the seq sent so far: a row that reflects the enable comes later
                self.latch.enable_done(ok, detail, seq=getattr(self.wbc, "seq", None))
            elif what == "why":                  # the WBC's disarm_reason: a short dropout keeps the hold
                self.latch.wbc_disarm_reason(detail if ok else None, self.clock())
            else:
                self.latch.disable_done(ok, detail)
            if self.on_event is not None and what != "why":
                self.on_event((what, ok, detail))
        if self.latch.events or self.latch.requests:   # e.g. a hold escalated by the WBC's disarm reason
            self._latch_events(frame)

    def _core_events(self) -> None:
        """The core's own events (two hands: ``("pairing", detail)``, each locked mirror-pairing decision)."""
        evs = getattr(self.core, "events", None)
        while evs:
            ev = evs.pop(0)
            if self.on_event is not None:
                self.on_event(ev)

    def step(self, wait: float = 0.05) -> Optional[dict]:
        pc = time.perf_counter
        tm = {"core": 0.0, "on_frame": 0.0, "events": 0.0}
        self._latch_events(None)                 # HTTP results that arrived meanwhile
        first = self.reader.get(timeout=wait)
        t_start = pc()
        frames = ([first] + self.reader.drain()) if first is not None else []
        robot = self.robot()
        row, t_row = self.stream.latest()
        for f in frames:
            v = self.gate.check(f)
            now = self.clock()
            t = pc()
            self.latch.on_frame(f.data, v, row, t_row, now, self.gate.fresh(now))
            self.core.on_frame(f.data, v, robot, now, getattr(f, "body", None))
            if self.latch.resume_candidate is not None:   # a re-grip during a hold: resume if the core engaged
                self.latch.confirm_resume(bool(getattr(self.core, "captured_now", False)), now)
            tm["core"] += pc() - t
            t = pc()
            if self.on_frame is not None:
                self.on_frame(f.data, v, now, self.gate.fresh(now))
            tm["on_frame"] += pc() - t
            t = pc()
            self._latch_events(f.data)
            self._core_events()
            tm["events"] += pc() - t
        t = pc()
        now = self.clock()
        fresh = self.gate.fresh(now)
        if self.on_step is not None:
            self.on_step(now, fresh, "" if fresh else self.gate.why_stale(now))
        self.latch.tick(now, fresh, self.gate.why_stale(now), row, t_row)
        self._latch_events(None)
        msg = None
        if self.latch.armed:
            cmd = self.core.command(now, fresh, robot)
            if cmd is None:                      # nothing to send (hand invalid, ...): disarm explicitly
                self.latch.disarm("no command: " + (self.core.status.reason or self.core.status.state), "no_command",
                                  now)
                self._latch_events(None)
            elif frames:                         # at the stream rate
                msg = self._send("alive") if cmd == "alive" else self._send("target", cmd)
        else:
            if not fresh and (self.core.frame is not None or self.core.eng is not None):
                self.core.stale()
            if fresh and frames:
                msg = self._send("alive")        # disarmed: keep-alives with armed: false
        tm["command_send"] = pc() - t
        total = pc() - t_start
        if total > STEP_SLOW_S:                  # stall diagnosis (2026-12-01): which phase held the loop up
            log.warning("slow teleop step: %.0f ms for %d frame(s): %s", total * 1e3, len(frames),
                        ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in tm.items()))
        self.sending = msg is not None
        if frames:                               # the node's loop timing: work, frames, the oldest one's arrival
            self.step_stats = (total, len(frames), frames[0].arrived)
        return msg

    def close(self) -> None:
        self.actions.close()

    def run(self, stop: threading.Event, status: Optional[Callable[["TeleopClient"], None]] = None,
            status_period: float = 0.2) -> None:
        next_status = 0.0
        while not stop.is_set():
            self.step()
            if status is not None and self.clock() >= next_status:
                next_status = self.clock() + status_period
                status(self)


def top_speed_caps(cfg: Config) -> dict:
    """The WBC caps this teleop asserts while it holds the lease: its top speed (``set_top_speed``)."""
    return {"max_speed": cfg.stick_max_speed, "max_omega": cfg.stick_max_omega}


def assert_caps(wbc: WbcClient, caps: dict) -> dict:
    """Set the WBC caps ``caps`` (refused unless the base is still), remembering in ``wbc.caps`` what they replaced
    (the first value seen this lease: a later assert keeps the original to restore). Returns the changes sent."""
    cur = wbc.get_config()
    changes = {k: float(v) for k, v in caps.items() if cur.get(k) != v}
    if changes:
        wbc.set_config(changes)
        for k, v in changes.items():
            wbc.caps["previous"].setdefault(k, cur.get(k))
            wbc.caps["asserted"][k] = v
    return changes


def restore_caps(wbc: WbcClient) -> dict:
    """Put back the WBC caps ``assert_caps`` replaced, for the next lease holder. A cap someone else changed since
    (``POST /config`` needs no lease) is theirs and stays. Returns the values restored."""
    asserted, previous = wbc.caps["asserted"], wbc.caps["previous"]
    if not asserted:
        return {}
    cur = wbc.get_config()
    back = {k: previous[k] for k, v in asserted.items() if cur.get(k) == v and previous.get(k) is not None
            and previous[k] != v}
    if back:
        wbc.set_config(back)
    wbc.caps = {"asserted": {}, "previous": {}}
    return back


def apply_mapping(cfg: Config, m: Mapping, layout: Layout) -> list:
    """The derived mapping (hands.py) in force in ``cfg``: hands, mirror, the active EEs, the base. No base (its slot
    empty): the sticks do nothing and head walking is off (the arm follows the hand in the room; the WBC holds the base
    at zero anyway). Returns the notes for the operator (once per Start)."""
    cfg.hand, cfg.ee, cfg.hands, cfg.mirror = m.hand, m.ee, (dict(m.hands) if m.hands else None), m.mirror
    cfg.active = tuple(layout.active)
    cfg.base = bool(layout.base)
    notes = list(m.notes)
    if not layout.base:
        cfg.head_walk = False
        notes.append("the WBC has no base (its base slot is empty): the sticks and head walking do nothing")
    return notes


def describe_mapping(cfg: Config) -> str:
    """``left -> arm_left, right -> arm_right`` (the hands in force)."""
    hands = cfg.hands or {cfg.hand: cfg.ee}
    return ", ".join(f"{h} -> {e}" for h, e in hands.items())


def map_hands(wbc: WbcClient, cfg: Config, override: Optional[dict] = None) -> dict:
    """The hand mapping from the WBC (hands.py: its arm slots and their sides; ``override`` on top), in force in
    ``cfg``; a WBC without slots: the configured mapping fitted to its active EEs (``fit_hands``). Returns
    ``{"note", "mapping", "layout"}``. MappingError (an override naming an inactive EE, no arm): nothing changed."""
    try:
        layout = wbc.layout() if hasattr(wbc, "layout") else None
    except Exception:  # noqa: BLE001 (a WBC without them: the configured mapping)
        layout = None
    if layout is None:
        try:                              # an older WBC: its active EEs (its arm slots not empty), else every EE
            act = wbc.active_ees() if hasattr(wbc, "active_ees") else None
        except Exception:  # noqa: BLE001
            act = None
        cfg.active = None if act is None else tuple(act)
        note = fit_hands(cfg)
        return {"note": note, "mapping": {"source": "configured (the WBC reports no slots)",
                                          "hands": dict(cfg.hands or {cfg.hand: cfg.ee}), "mirror": cfg.mirror,
                                          "mirror_forced_off": None, "robot": None, "base": None},
                "layout": None}
    m = derive(layout, override, cfg.mirror)
    notes = apply_mapping(cfg, m, layout)
    return {"note": "; ".join(notes) or None, "notes": notes,
            "mapping": {**m.doc(), "robot": layout.robot, "base": layout.base}, "layout": layout}


def open_wbc(wbc: WbcClient, cfg: Config, override: Optional[dict] = None) -> dict:
    """Lease (renewed in the background), the hand mapping from the WBC (``map_hands``: its active arms and their
    sides, ``override`` on top; its note in the result's ``hands_note``, the mapping in ``mapping``, the WBC's parts in
    ``layout``), the teleop's top speed as the WBC caps (while still disabled; restored by ``close_wbc``),
    session-default hints, enable, a datagram session."""
    wbc.acquire()
    mapped = map_hands(wbc, cfg, override)       # MappingError: refused before anything else changed
    assert_caps(wbc, top_speed_caps(cfg))
    try:                                  # the engaged stick ramps at the base's own limits (body_frozen ``_shape``)
        cur = wbc.get_config()
        if cfg.stick_shape:
            cfg.stick_speed_frac = 0.85   # headroom: the base's speed cap above the engaged stick's full scale
        if cfg.stick_shape and cur.get("max_accel"):
            cfg.stick_accel = cfg.stick_accel_frac * float(cur["max_accel"])
        if cfg.stick_shape and cur.get("max_alpha"):
            cfg.stick_alpha = cfg.stick_accel_frac * float(cur["max_alpha"])
    except Exception:  # noqa: BLE001 (a WBC without them: the defaults)
        pass
    wbc.set_hints(default_hints(cfg))
    wbc.enable()
    out = wbc.open_session()
    if not isinstance(out, dict):
        return out
    return {**out, "hands_note": mapped["note"], "hands_notes": mapped.get("notes") or
            ([mapped["note"]] if mapped["note"] else []), "mapping": mapped["mapping"], "layout": mapped["layout"]}


def close_wbc(wbc: WbcClient, log: Callable[[str], None] = print) -> None:
    """Disable, restore the WBC caps ``open_wbc`` asserted, release: each attempted even if another fails (the
    restore runs after the disable: the caps change only while the base is still)."""
    for name, f in (("disable", wbc.disable), ("restore_caps", lambda: restore_caps(wbc)), ("release", wbc.release)):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            log(f"  {name}: {e}")


def status_line(c: TeleopClient) -> str:
    """Armed or not (and why), engagement state, sending, headset latency and rate, the WBC row's age, the stick
    offset (world x, y, yaw) and the base hint sent."""
    s = c.core.status
    _, t = c.stream.latest()
    now = c.clock()
    age = f"{(now - t) * 1e3:4.0f}ms" if t is not None else "  none"
    quest = "ok" if c.gate.fresh(now) else "--"
    lat = f"{c.gate.latency * 1e3:3.0f}ms" if c.gate.latency is not None else "  --"
    o, h = c.core.offset, c.core.hint
    hint = f"({h['pose']['x']:+.2f},{h['pose']['y']:+.2f},{h['heading']['yaw']:+.2f})" if h else "none"
    lt = c.latch
    arm = f"ARMED#{lt.arm_seq}" if lt.armed else "disarmed"
    why = (s.reason if lt.armed else lt.reason) or ""
    pair = "MIRROR " if getattr(c.core, "mirrored", False) else ""
    return (pair + f"[{arm:9}|{s.state:13}] {'SENDING' if c.sending else 'silent '} quest={quest} lat={lat}"
            f" rate={c.gate.rate(now):3.0f}Hz wbc_row={age} eng={s.engagements} sent={c.wbc.sent.get('target', 0)}"
            f" offset=({o[0]:+.2f},{o[1]:+.2f},{o[2]:+.2f}) hint={hint} {why[:40]:40}")


def print_status(c: TeleopClient) -> None:
    print("\r" + status_line(c), end="", flush=True)


def operator_offsets(name: str) -> dict:
    """``Config.wrist`` for an operator profile: the node's profiles (robot_utils, its admin file) when importable,
    else the built-ins (``default``, ``none``). KeyError when unknown."""
    try:
        from robot_utils.nodes.quest_teleop import operators
    except ImportError:
        try:
            from quest_teleop import wrist as WR
        except ImportError:
            from . import wrist as WR
        builtin = {"default": WR.DEFAULT, "none": WR.NONE}
        if name not in builtin:
            raise KeyError(f"no operator profile {name!r} (robot_utils is not importable: built-ins only)") from None
        return {h: tuple(v) for h, v in builtin[name].items()}
    return operators.offsets_of(operators.get(name))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quest", default="100.72.77.83", help="headset address (default %(default)s)")
    ap.add_argument("--quest-port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--wbc", default="http://botcore-desktop.local/nodes/qp_wbc",
                    help="WBC node base URL: robot LAN (default), the erid proxy, or the local sim stack")
    ap.add_argument("--udp-host", default=None, help="datagram destination host (default: the --wbc host)")
    ap.add_argument("--hand", choices=("left", "right"), default=None,
                    help="override: one hand drives one arm (default: from the WBC's arm slots, hands.py: each active "
                         "arm by the hand on its side)")
    ap.add_argument("--ee", default=None, help="override: the end effector the one hand drives (an active one)")
    ap.add_argument("--hands", default=None, metavar="left=EE,right=EE",
                    help="override: each hand's grip clutches its EE (e.g. left=arm_right,right=arm_left)")
    ap.add_argument("--mirror", choices=MIRROR_MODES, default="off",
                    help="two hands: which arm each hand drives, decided when the first hand engages and locked until "
                         "both release: off / straight (left hand -> left arm), mirror (swapped), auto (mirror when "
                         "the robot faces the operator: headings > 90 deg apart); forced off with one active arm; "
                         "default %(default)s")
    ap.add_argument("--elbow-hint", action="store_true",
                    help="send each engaged EE's elbow-swivel input (swivel.py; needs the headset's --body)")
    ap.add_argument("--no-head-walk", action="store_true",
                    help="engaged: the base hint follows only the stick offset, not the head's travel and yaw")
    ap.add_argument("--stale-ms", type=float, default=STALE_S * 1e3, help="headset freshness timeout")
    ap.add_argument("--mode", choices=("third", "first"), default="third",
                    help="third person (default: the sticks move the robot, directions stay room-aligned) or "
                         "first person (the sticks shift the anchor)")
    ap.add_argument("--no-headless", action="store_true",
                    help="third person: the left stick moves the robot along its own forward instead of the "
                         "operator's facing (headless, the default)")
    ap.add_argument("--no-gripper", action="store_true")
    ap.add_argument("--tether", action="store_true",
                    help="engaged: hold the stick offset near the WBC's commanded base (the stick tether; off by "
                         "default: the stick ramp instead; body_frozen.py)")
    ap.add_argument("--operator", default="default", metavar="NAME",
                    help="the operator profile's wrist offsets (wrist.py): default (from body tracking), none (the grip "
                         "origin), or a profile of the node's admin file (docs/quest_teleop_node.md \"Operator "
                         "profiles\"); default %(default)s")
    ap.add_argument("--max-speed", type=float, default=Config.stick_max_speed,
                    help="m/s: the left stick's full deflection and the base hint's clamp (default %(default)s)")
    ap.add_argument("--max-omega", type=float, default=Config.stick_max_omega,
                    help="rad/s: the right stick's full deflection and the base hint's clamp (default %(default)s)")
    ap.add_argument("--max-latency-ms", type=float, default=MAX_LATENCY_S * 1e3,
                    help="headset frames later than this over the session's best count as stale (disarm)")
    ap.add_argument("--min-rate", type=float, default=MIN_RATE_HZ,
                    help="headset frame rate (over 0.5 s) below this counts as stale (disarm)")
    args = ap.parse_args(argv)

    try:
        override = parse_override(args.hand, args.ee, args.hands)
    except ValueError as e:
        ap.error(str(e))
    # the configured mapping is only for a WBC without slots (the override, else the right hand on "arm"); a WBC with
    # slots maps the hands itself (open_wbc)
    hand, ee, hands = fallback(override)
    cfg = Config(hand=hand, ee=ee, hands=hands,
                 head_walk=not args.no_head_walk, mode=args.mode, headless=not args.no_headless,
                 gripper=not args.no_gripper, mirror=args.mirror, elbow_hint=args.elbow_hint, tether=args.tether)
    try:
        cfg.wrist = operator_offsets(args.operator)
    except KeyError as e:
        ap.error(f"--operator: {e.args[0]}")
    try:
        set_top_speed(cfg, args.max_speed, args.max_omega)
    except ValueError as e:
        ap.error(str(e))
    wbc = WbcClient(args.wbc, udp_host=args.udp_host)
    stream = WbcStream(args.wbc).start()
    reader = QuestReader(args.quest, args.quest_port).start()
    client = None
    stop = threading.Event()
    rc = 0
    try:
        info = open_wbc(wbc, cfg, override)      # the hands mapped first: the client's cores follow cfg
        client = TeleopClient(cfg, reader, stream, wbc, stale_s=args.stale_ms / 1e3,
                              max_latency=args.max_latency_ms / 1e3, min_rate=args.min_rate)
        client.session_opened(info)
        for note in info.get("hands_notes") or []:
            print(f"note: {note}", flush=True)
        print(f"WBC session {info['session']} -> udp {wbc.udp_host}:{wbc.udp_port}; headset {args.quest}:"
              f"{args.quest_port}, hands: {describe_mapping(cfg)} ({(info.get('mapping') or {}).get('source')})" +
              (f" (mirror pairing: {cfg.mirror})" if cfg.mirror != "off" else "") +
              ". Nothing moves until Y (left) arms; X disables."
              " Ctrl-C to stop.", flush=True)
        client.run(stop, print_status)
    except KeyboardInterrupt:
        pass
    except MappingError as e:
        print(f"refused: {e}", file=sys.stderr, flush=True)
        rc = 2
    finally:
        stop.set()
        print("\nstopping: disable, release", flush=True)
        if client is not None:
            client.close()
        close_wbc(wbc)
        reader.close()
        stream.close()
        wbc.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
