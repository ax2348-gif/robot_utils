"""The arm's bus: one interface over the real motors (``HardwareBus``, rebot_ctl's ``RebotArm``)
and a simulation (``SimBus``). Only the node's control thread calls these.

A ``Reading`` is complete or the read raises ``BusError``: a missing or stale value is never
replaced by 0 (``RebotArm.get_state`` would). Positions come from the output encoders (xout,
register 81) for proprioception; the motor-side feedback position, velocity and torque come from
the feedback frames (the motor's own MIT loop runs on those). The hardware file may say
``position_source: feedback`` (the OpenArm's): then the positions are the feedback frames' too, no
register is read, and a feedback frame older than the previous read counts as a missing reply.

The transport: a Damiao serial bridge (a /dev/ channel; replies take 5-15 ms) is read pipelined,
each read collecting the replies to the requests the read before sent; SocketCAN (can0; a reply
takes well under 1 ms) is read synchronously, each read sending its requests and waiting for their
replies (``SYNC_WAIT_S`` at most). A motor sent an MIT frame needs no request at all with the
feedback source: its answer is already there.

Feedback frames come from two requests: a refresh (``request_feedback``, CAN id 0x7FF) and every MIT
frame, which a Damiao motor also answers with a feedback frame (motorbridge caches both in the same
place). A motor sent an MIT frame needs no refresh: ``FeedbackRefresh`` decides per motor and tick.

Damiao status codes (feedback ERR field): 0 disabled, 1 enabled, 8 over-voltage, 9 under-voltage,
0xA over-current, 0xB MOS over-temperature, 0xC rotor over-temperature, 0xD communication lost
(CAN watchdog), 0xE overload. 8 and above is a fault.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import N

log = logging.getLogger(__name__)

FAULT_CODES = {8: "over-voltage", 9: "under-voltage", 0xA: "over-current", 0xB: "MOS over-temperature",
               0xC: "rotor over-temperature", 0xD: "communication lost (CAN watchdog)", 0xE: "overload"}


class BusError(RuntimeError):
    """A read or write failed; the node faults (motors disabled)."""


class ReadMiss(BusError):
    """Some replies did not arrive in time this tick (``missing``: motor names). On a serial bus an
    occasional dropped reply is ordinary: the node keeps the latest complete reading for a short
    while and faults only if it gets too old."""

    def __init__(self, missing: list, msg: str):
        super().__init__(msg)
        self.missing = list(missing)


class ReadLate(ReadMiss):
    """Some replies have not arrived yet, but their requests are only one tick old: they stay in
    flight (nothing is re-requested) and the next read collects them. Not a miss: the node keeps the
    latest complete reading for this tick, as for a miss, without counting one."""


FIRST_READ_WAIT_S = 0.05   # s the first read after connecting waits for its replies
# Measured on the robot (7 motors, batched xout + feedback requests over the serial bridge): replies
# took 5.3 ms median, 8.5 ms p99 when this was written; on 2026-11-13 7.2 ms median and 11-15 ms p99
# under load. So reads are pipelined: each tick collects the replies to the requests sent the tick
# before (~10 ms to arrive, no waiting) and then sends the next requests. A reply that misses that
# tick is waited for one more tick before it counts as missed (REPLY_WAIT_TICKS).
REPLY_WAIT_TICKS = 1       # extra ticks a read's requests may stay in flight before missing replies count
# SocketCAN (classic, 1 Mbit/s): a frame is ~0.13 ms on the wire, a motor answers in well under a millisecond, so a
# read's requests (at most a register read and a refresh per motor: 32 frames with their replies, ~4 ms, for 8
# motors) are answered within the tick: the read waits for them (polling every SYNC_POLL_S) instead of leaving them
# in flight for the next tick, so the data is ~1 ms old instead of ~10. Replies not in by SYNC_WAIT_S stay in flight
# (ReadLate, then ReadMiss: as when pipelined).
SYNC_WAIT_S = 0.005
SYNC_POLL_S = 0.0002


class FeedbackRefresh:
    """Which motors get a feedback refresh (``request_feedback``) with a read's requests.

    A Damiao motor answers every MIT frame with a feedback frame, cached where a refresh's reply
    is: a motor sent an MIT frame since the last read already has its next feedback on the way, and
    a refresh would only double the frames (each also paced on the bus). With the xout read, that
    leaves two request/reply pairs per motor per tick instead of three. So a motor is refreshed
    only when
      * it was sent no MIT frame since the last read (motors off, the gripper in damping, the first
        read after connecting or enabling): planned;
      * or its latest feedback frame arrived before the first MIT frame of the read window before
        that, i.e. neither of its last two MIT frames has been answered (one reply a tick late is
        ordinary, as for the register reads): a fallback, counted per motor in ``fallbacks``. The
        feedback is then about two ticks old (measured from the frames actually sent, so a late
        tick does not count as staleness); refreshed, it is at most about three ticks old when
        used. On firmware that answers MIT frames the count stays at 0; counts mean MIT frames go
        unanswered (or their replies come more than about two ticks late) and the feedback would
        otherwise go stale.
    "Sent" is what ``send`` asked for: rebot_ctl drops an MIT frame whose write fails silently
    (``except CallError: pass``), so a dropped frame looks sent; it is no reply either, so the
    fallback covers it. The check needs no frame order: motorbridge stamps the cached feedback when
    it processes a frame, and its two bus drainers (the background poller and
    ``poll_feedback_once``) can process an older frame after a newer one (the cached state is then
    one frame older than its stamp), but the stamp is always the latest processing time, so a stamp
    before the MIT frame means no feedback frame at all was processed since.
    ``skip`` False (a motorbridge that does not report the feedback's age): every motor every read.

    The bus calls ``mit_sent`` from ``send``, ``forget`` when it switches motors off, ``rotate``
    at the start of every read and ``plan`` when it sends a read's requests (not on a read whose
    replies are still due: nothing is sent then). One thread (the node's control thread) calls
    all of them; the counts are read from others (ints and a dict of ints)."""

    def __init__(self, names, skip: bool):
        self.names = list(names)
        self.skip = skip
        self.fallbacks: dict = {}      # motor -> fallback refreshes, for this bus's life
        self.refreshes = 0             # refresh frames sent, every reason
        # MIT frames, as (t, set of motors) with t when the first of them was sent, or None:
        self._sent: Optional[tuple] = None     # since the last read
        self._win: Optional[tuple] = None      # between the last two reads
        self._prev: Optional[tuple] = None     # between the two reads before

    def mit_sent(self, t: float, names) -> None:
        if self._sent is None:
            self._sent = (t, set(names))
        else:
            self._sent[1].update(names)

    def forget(self, names) -> None:
        """These motors were switched off: the MIT frames they were sent are no promise of more."""
        if self._sent is not None:
            self._sent[1].difference_update(names)

    def rotate(self) -> Optional[tuple]:
        """A read starts: returns the MIT frames sent since the last one ((t, names) or None)."""
        self._prev, self._win, self._sent = self._win, self._sent, None
        return self._win

    def plan(self, arrived: dict) -> list:
        """The motors to refresh now. ``arrived``: motor -> when its latest feedback arrived
        (monotonic s; None or absent: none yet)."""
        if not self.skip:
            out = list(self.names)
        else:
            win, prev = self._win, self._prev
            out = []
            for n in self.names:
                if win is None or n not in win[1]:
                    out.append(n)                                  # no MIT frame since the last read
                elif prev is not None and n in prev[1] and (arrived.get(n) is None or arrived[n] < prev[0]):
                    out.append(n)                                  # its MIT frames go unanswered
                    self.fallbacks[n] = self.fallbacks.get(n, 0) + 1
        self.refreshes += len(out)
        return out


@dataclass
class Reading:
    t: float
    q: np.ndarray          # 6, output encoders (rad)
    q_mot: np.ndarray      # 6, motor-side feedback position (rad)
    qd: np.ndarray         # 6, feedback velocity (rad/s)
    tau: np.ndarray        # 6, feedback torque (Nm)
    status: np.ndarray     # 7, Damiao status codes (arm joints + gripper)
    t_mos: np.ndarray      # 7, °C
    t_rotor: np.ndarray    # 7, °C
    g_q: float             # gripper, output encoder (rad; 0 closed, opening negative)
    g_q_mot: float
    g_qd: float
    g_tau: float
    # Measurement times (monotonic, the node's clock). The bus is pipelined: a read collects the replies to
    # requests sent at the end of the previous tick's read, so the data is older than the tick using it.
    t_meas: float = math.nan       # when the requests whose replies gave q (and g_q) were sent; NaN: unknown
    t_meas_mot: float = math.nan   # arrival of the oldest arm motor's feedback frame (q_mot, qd, tau); NaN: unknown
    q_out: Optional[np.ndarray] = None   # the raw output encoders when ``q`` is the node's fused estimate (diagnostics)

    def faults(self, names: list[str]) -> list[str]:
        return [f"{n}: {FAULT_CODES.get(int(c), f'status {int(c):#x}')}"
                for n, c in zip(names, self.status) if int(c) >= 8]


class ArmBus:
    """Interface. ``connect`` and ``check_gripper`` block (seconds); the rest are per tick."""
    sim = False
    names = [f"joint{i}" for i in range(1, N + 1)] + ["gripper"]
    setpoint_limits: dict = {}
    # s from a read's requests to the last of their replies, set by each complete read (None: no
    # measurement, e.g. a missed reply or a simulated bus). The next read collects them about one tick
    # later; a reply slower than that is waited for one more tick (REPLY_WAIT_TICKS), then counts as missed.
    reply_latency: Optional[float] = None
    # Which motors get a feedback refresh each read, and how often a refresh had to stand in for
    # unanswered MIT frames (None: not known yet, before connecting).
    refresh: Optional[FeedbackRefresh] = None

    def connect(self) -> None: ...
    def check_gripper(self) -> float: ...
    def enable(self) -> None: ...
    def gripper_motor(self, on: bool) -> None: ...
    def seed(self, q) -> None: ...
    def disable(self) -> None: ...
    def read(self) -> Reading: ...
    def send(self, q, qd, kp, kd, tau, g_q, g_qd, g_kp, g_kd, g_tau, gripper: bool = True) -> None: ...
    def close(self) -> None: ...


class HardwareBus(ArmBus):
    """The real arm through rebot_ctl (``RebotArm``; hardware yaml = the gain profile file, which
    also names the serial bridge)."""

    _warned_no_state_age = False   # logged once per process

    def __init__(self, hw_yaml: str, channel: Optional[str] = None, arm=None, position_source: Optional[str] = None,
                 verify_mapping: Optional[bool] = None, pipelined: Optional[bool] = None):
        """``arm``: a ready RebotArm (tests); else one is built from ``hw_yaml``. ``position_source`` (output: the
        output encoders, xout; feedback: the feedback frames) and ``verify_mapping`` (check every motor's PMAX / VMAX
        / TMAX against its model on connect) default to the hardware file's keys of those names, else output / no
        (the reBot's files have neither). ``pipelined``: None = by the transport, found on connect (a /dev/ channel,
        the serial bridge: pipelined; SocketCAN: synchronous reads); before connect, pipelined."""
        raw = self._raw_cfg(hw_yaml) if arm is None or position_source is None or verify_mapping is None else {}
        if arm is None:
            from reBotArm_control_py.actuator import RebotArm
            arm = RebotArm(hw_yaml, channel=channel)
        self.arm = arm
        self.position_source = str(position_source or raw.get("position_source") or "output")
        if self.position_source not in ("output", "feedback"):
            raise ValueError(f"position_source must be output or feedback, not {self.position_source!r}")
        self.verify_mapping = bool(raw.get("verify_mapping", False) if verify_mapping is None else verify_mapping)
        self._pipelined_cfg = pipelined
        self.pipelined = True if pipelined is None else bool(pipelined)
        self.setpoint_limits = dict(self.arm.setpoint_limits)
        self.names = [j.name for j in self.arm._all_joints]
        self.on: set = set()          # groups whose motors are on
        self._requested = False       # requests in flight for the next read
        self._t_req: Optional[float] = None   # when they were sent
        self._t_end: Optional[float] = None   # when the latest read that did not leave requests in flight ended
        self._refreshed: list = []    # the motors refreshed with the requests in flight
        self._waited = 0              # ticks the requests in flight have already been waited for
        assert self.names == [f"joint{i}" for i in range(1, N + 1)] + ["gripper"], self.names

    @staticmethod
    def _raw_cfg(hw_yaml: str) -> dict:
        """The hardware file's own keys (RebotArm ignores position_source / verify_mapping); {} if it is not found."""
        import yaml
        try:
            from reBotArm_control_py.actuator.rebotarm import _resolve_hw_cfg_path
            return yaml.safe_load(_resolve_hw_cfg_path(hw_yaml).read_text()) or {}
        except (FileNotFoundError, ValueError, OSError):
            return {}

    def connect(self) -> None:
        """Open the bus and check, nothing more: every motor's CAN watchdog (100 ms) and the joint
        readings against the limits (2π power-on wraps). Then disable-all, so motors a crashed
        process left enabled are off. No mode change, no fault clearing: those are part of
        switching the motors on (enable). The same steps as RebotArm.connect, but a failure goes
        through close() (RebotArm's own cleanup leaks the motor handles, and with them the port)."""
        a = self.arm
        a._setup_motors()
        a._connected = True
        if self._pipelined_cfg is None:        # the transport RebotArm opened: a /dev/ path is the serial bridge
            self.pipelined = str(getattr(a, "_channel", "/dev/")).startswith("/dev/")
        try:
            a.check_can_timeout()
            if self.verify_mapping:
                self.check_mapping()
            a.check_joint_limits()
            a.disable_all()
        except Exception:
            self.close()
            raise
        self.refresh = FeedbackRefresh(self.names, skip=self._state_age_supported())
        self._requested, self._t_req, self._t_end, self._waited = False, None, None, 0
        if self.position_source == "feedback" and not self.refresh.skip:
            log.warning("position source feedback without the feedback's age: a stale feedback frame cannot be told "
                        "from a fresh one (every read refreshes every motor); upgrade motorbridge")

    def check_mapping(self) -> None:
        """Every motor's MIT mapping ranges (PMAX / VMAX / TMAX, registers 21-23: reads only) must be its model's
        (config.MOTOR_MAPPING; the model as the hardware file names it): the frames are scaled by the model's, so a
        mismatch would command wrong positions, speeds and torques. BusError names the motors that differ."""
        from .config import MOTOR_MAPPING
        problems = []
        for jc in self.arm._all_joints:
            want = MOTOR_MAPPING.get(str(jc.model))
            if want is None:
                problems.append(f"{jc.name}: model {jc.model!r} has no known mapping")
                continue
            m = self.arm._motor_map[jc.name]
            try:
                got = tuple(float(m.get_register_f32(rid, 200)) for rid in (21, 22, 23))
            except Exception as e:  # noqa: BLE001 - a motorbridge CallError or a timeout: named, then refused
                problems.append(f"{jc.name}: could not read PMAX/VMAX/TMAX ({e})")
                continue
            if any(abs(g - w) > 0.01 * max(1.0, abs(w)) for g, w in zip(got, want)):
                problems.append(f"{jc.name}: PMAX/VMAX/TMAX {got[0]:g}/{got[1]:g}/{got[2]:g}, model {jc.model!r} "
                                f"maps {want[0]:g}/{want[1]:g}/{want[2]:g}")
        if problems:
            raise BusError("motor mapping check failed (fix the model strings in the hardware file); refusing to go on:"
                           "\n  " + "\n  ".join(problems))

    def _state_age_supported(self) -> bool:
        """Whether motorbridge reports the feedback's age (Motor.get_state_with_age). Without it
        a missing MIT reply could not be told from a current state, so every read refreshes every
        motor, as before."""
        from motorbridge import CallError
        try:
            for n in self.names:
                self.arm._motor_map[n].get_state_with_age()
            return True
        except (AttributeError, CallError) as e:
            if not HardwareBus._warned_no_state_age:
                HardwareBus._warned_no_state_age = True
                log.warning("motorbridge without the feedback's age (get_state_with_age: %s): every read "
                            "refreshes every motor's feedback; upgrade motorbridge to skip refreshes "
                            "for motors sent an MIT frame", e)
            return False

    def _guard_setup(self, what: str) -> None:
        """Setup steps (mode switches, the gripper check) block for a while: callers put the motors
        into the state the step needs first (off). This backstop refuses instead of silently
        stalling the frames of motors that are on."""
        if self.on:
            raise BusError(f"{what} with motors on ({', '.join(sorted(self.on))}): refused (would stall their frames)")

    def _prepare(self, g) -> None:
        """Before a group's motors go on: forget the driver's remembered setpoints (RebotArm resends
        the last one when it refuses a new one: across a disable that could be a pose the arm left
        long ago), clear latched faults, and switch to MIT mode, confirmed."""
        self._guard_setup(f"{g.name}: MIT mode switch")
        g._q_last[:] = np.nan
        g._q_refused[:] = False
        g.clear_error()
        if not g.mode_mit():
            raise BusError(f"{g.name}: a motor did not confirm MIT mode; not enabling")

    def check_gripper(self) -> float:
        """Close the gripper and require it to read near zero (rebot_ctl; up to 2 tries)."""
        from reBotArm_control_py.actuator import GripperCheckError
        self._guard_setup("gripper check")
        for attempt in (1, 2):
            try:
                return float(self.arm.check_gripper_closed())
            except GripperCheckError:
                if attempt == 2:
                    raise
        raise AssertionError

    def enable(self) -> None:
        """Motors on (arm and gripper), each group prepared first (MIT mode confirmed)."""
        groups = (self.arm.arm, self.arm.gripper)
        for g in groups:
            self._prepare(g)
        for g in groups:
            g.enable()
            self.on.add(g.name)

    def _forget(self, names) -> None:
        if self.refresh is not None:
            self.refresh.forget(names)

    def gripper_motor(self, on: bool) -> None:
        """The gripper motor alone on (gainless until commanded) or off (damping)."""
        g = self.arm.gripper
        if on:
            # The arm motors are on (floating) meanwhile and need a frame every tick: no mode switch
            # here (its MIT mode was set and confirmed at the full enable, and switching the motor
            # off does not change it; mode_mit blocks for ~0.3 s, past the arm's 100 ms watchdog).
            g._q_last[:] = np.nan
            g._q_refused[:] = False
            g.clear_error()            # 20 ms settle
            g.enable()
            self.on.add(g.name)
        else:
            self._forget(g.joint_names)
            g.disable()
            self.on.discard(g.name)

    def seed(self, q) -> None:
        """Tell the driver the arm's setpoints start at ``q`` (the pose enable holds), so holding a
        joint that sits just outside its limits is accepted (it refuses setpoints further outside
        than the last one sent) and nothing is ever corrected toward an old one."""
        self.arm.arm._q_last[:] = np.asarray(q, float)

    def disable(self) -> None:
        self._forget(self.names)
        self.arm.disable_all()
        self.on.clear()

    def read(self) -> Reading:
        from motorbridge import CallError
        from reBotArm_control_py.actuator import rebotarm as rb
        mm, cm = self.arm._motor_map, self.arm._ctrl_map
        refresh = self.refresh
        if refresh is None:                          # connect() not run (tests): refresh every read
            refresh = self.refresh = FeedbackRefresh(self.names, skip=False)
        refresh.rotate()
        out_src = self.position_source == "output"

        arrived: dict = {}       # motor -> when its xout reply arrived (reply_latency)
        fed: dict = {}           # motor -> when its latest feedback frame arrived (refresh plan, freshness)

        def request():
            self._t_req = time.monotonic()
            if out_src and not rb._request_xout(mm, self.names):
                raise BusError("motorbridge without non-blocking register reads: upgrade it")
            self._refreshed = refresh.plan(fed)
            for n in self._refreshed:
                mm[n].request_feedback()
            self._requested = True

        def states() -> list:
            if not refresh.skip:
                return [mm[n].get_state() for n in self.names]
            out = []
            for n in self.names:
                got = mm[n].get_state_with_age()             # (state, age s, seq) or None
                out.append(None if got is None else got[0])
                if got is not None:
                    fed[n] = time.monotonic() - float(got[1])   # the age is as of the call: the clock right after it
            return out

        def collect() -> dict:
            for c in cm.values():
                c.poll_feedback_once()
            out = {}
            if not out_src:
                return out
            for n in self.names:
                cached = mm[n].get_cached_register_f32(rb.DM_RID_XOUT)   # replies to the last request only
                if cached is not None:
                    out[n] = float(cached[0])
                    arrived[n] = time.monotonic() - float(cached[1])     # (value, age since it arrived)
            return out

        def absent(xout, sts, floor) -> list:
            miss = [n for n in self.names if n not in xout] if out_src else []
            miss += [n for n, s in zip(self.names, sts) if s is None]
            if not out_src and refresh.skip and floor is not None:
                # the positions are the feedback's: a frame from before the previous read is stale (an MIT frame sent
                # since, or a refresh, is answered after it)
                miss += [n for n in self.names if n in fed and fed[n] < floor]
                miss = list(dict.fromkeys(miss))
            return miss

        try:
            first = self._t_end is None and not self._requested
            if not self._requested:                  # first read, or a synchronous read: request and wait
                if not first:                        # the refresh plan needs the latest feedback's arrival
                    collect()
                    states()
                request()
                wait = FIRST_READ_WAIT_S if first else SYNC_WAIT_S
            else:                                    # the replies to the requests in flight
                wait = 0.0 if self.pipelined else SYNC_WAIT_S
            t_req = self._t_req
            # what counts as fresh feedback: what arrived after the previous read (pipelined: its requests, sent as it
            # ended; synchronous: its end), or after this read's requests on the first
            floor = t_req if (self.pipelined or self._t_end is None) else self._t_end
            deadline = time.monotonic() + wait
            xout = collect()
            sts = states()
            missing = absent(xout, sts, floor)
            while missing and time.monotonic() < deadline:
                if not self.pipelined:
                    time.sleep(SYNC_POLL_S)
                xout = collect()
                sts = states()
                missing = absent(xout, sts, floor)
            if missing and self._waited < REPLY_WAIT_TICKS:
                self._waited += 1                    # slow, not lost: leave the requests in flight
                self.reply_latency = None
                raise ReadLate(missing, f"replies still due from {', '.join(dict.fromkeys(missing))} "
                                        f"(waiting {self._waited} more tick)")
            self._waited = 0
            if self.pipelined:
                request()                            # for the next tick
            else:
                self._requested = False              # the next read sends its own
            self._t_end = time.monotonic()
        except CallError as e:
            raise BusError(f"read failed: {e}") from e
        if missing:
            self.reply_latency = None
            raise ReadMiss(missing, f"no reply within {REPLY_WAIT_TICKS + 1} ticks from "
                                    f"{', '.join(dict.fromkeys(missing))}")
        # the feedback's arrival: the oldest arm motor's (every joint's feedback is at least this new); unknown
        # without the feedback's age (a motorbridge without get_state_with_age refreshes every read instead)
        fed_arm = [fed[n] for n in self.names[:N] if n in fed]
        t_mot = min(fed_arm) if len(fed_arm) == N else math.nan
        a = lambda f: np.array([getattr(s, f) for s in sts[:N]], dtype=float)   # noqa: E731
        g = sts[N]
        if out_src:
            self.reply_latency = None if t_req is None else max(arrived.values()) - t_req
            q, g_q, t_meas = np.array([xout[n] for n in self.names[:N]]), float(xout["gripper"]), t_req
        else:   # the feedback frames: the refreshes' replies time the bus (the MIT frames' answers do not)
            lat = [fed[n] - t_req for n in self._refreshed if n in fed and t_req is not None]
            self.reply_latency = max(lat) if lat else None
            q, g_q, t_meas = a("pos"), float(g.pos), t_mot
        return Reading(time.monotonic(), q, a("pos"), a("vel"), a("torq"),
                       np.array([s.status_code for s in sts], dtype=float),
                       np.array([s.t_mos for s in sts], dtype=float), np.array([s.t_rotor for s in sts], dtype=float),
                       g_q, float(g.pos), float(g.vel), float(g.torq),
                       t_meas=math.nan if t_meas is None else t_meas, t_meas_mot=t_mot)

    def send(self, q, qd, kp, kd, tau, g_q, g_qd, g_kp, g_kd, g_tau, gripper: bool = True) -> None:
        t = time.monotonic()  # before the first frame: no reply to these can have arrived earlier
        self.arm.arm.send_mit(q, vel=qd, kp=kp, kd=kd, tau=tau)
        groups = [self.arm.arm]
        if gripper:          # a gripper in damping (motor off) gets no frames
            self.arm.gripper.send_mit(np.array([g_q]), vel=np.array([g_qd]), kp=np.array([g_kp]),
                                      kd=np.array([g_kd]), tau=np.array([g_tau]))
            groups.append(self.arm.gripper)
        if self.refresh is not None:
            self.refresh.mit_sent(t, [n for g in groups for n in g.joint_names])
        refused = [n for g in groups for n, r in zip(g.joint_names, g._q_refused) if r]
        if refused:   # the node keeps its command inside the limits, so this is a bug: stop
            raise BusError(f"the driver refused setpoints for {', '.join(refused)}")

    def close(self) -> None:
        """Release the serial port whatever state the motors are in. (RebotArm.disconnect disables
        all motors first and, if that raises, never closes the port: after a fault the next
        connect then finds it busy.)"""
        import time as _t
        a = self.arm
        try:
            a.stop_control_loop()
        except Exception:  # noqa: BLE001
            pass
        for g in (a.arm, a.gripper):
            try:
                g.disable()
            except Exception:  # noqa: BLE001
                pass
        _t.sleep(0.2)
        # Every motor handle references its controller: the serial port is released only when the
        # handles are freed too (RebotArm never frees them, so its port stays open in the process).
        for m in list(a._motor_map.values()):
            try:
                m.close()
            except Exception:  # noqa: BLE001
                pass
        for ctrl in list(a._ctrl_map.values()):
            for step in (ctrl.shutdown, ctrl.close):
                try:
                    step()
                except Exception:  # noqa: BLE001
                    pass
        a._ctrl_map.clear()
        a._motor_map.clear()
        a._connected = False


class SimBus(ArmBus):
    """A simulated arm: each joint a unit-ish inertia under its MIT law, gravity compensated
    exactly, integrated in 1 ms steps between reads. Disabled joints coast to a stop where they
    are (it does not fall). The gripper closes onto ``object_gap_rad`` if set (an object), else 0.
    """
    sim = True
    INERTIA = np.array([0.08, 0.08, 0.05, 0.01, 0.01, 0.005])
    G_INERTIA = 0.002
    G_OPEN = -3.1

    # the "true" gravity of the simulated arm: the model's, with the hardware's measured scaling
    TRUE_TAU_SCALE = np.array([1.0, 1.0, 1.0, 0.84, 0.84, 1.0])

    def __init__(self, q0=(0.0, -0.3, -0.6, 0.0, 0.0, 0.0), clock=time.monotonic, limits: Optional[dict] = None,
                 gravity: bool = False):
        """``gravity``: simulate gravity (the node's feedforward must cancel it; disabled joints
        fall onto stops at the joint limits). Off by default: the arm floats where it is."""
        self.clock = clock
        self.gravity = gravity
        self._kin = None
        self.g_mot_offset = 0.0
        self.q = np.array(q0, dtype=float)
        self.qd = np.zeros(N)
        self.tau = np.zeros(N)
        self.stuck: Optional[np.ndarray] = None   # tests: an obstruction holds the arm at this pose
        self.g_q, self.g_qd, self.g_tau = -0.5, 0.0, 0.0
        self.enabled = False
        self.g_enabled = False
        self.connected = False
        self.cmd = None
        self.gcmd = None
        self.t = None
        self.object_gap_rad: Optional[float] = None   # e.g. -1.0: something between the jaws
        self.mot_offset = np.zeros(N)                # motor side minus output (backlash, a slipped zero)
        self.fail_reads = False                      # tests: make the next reads fail
        self.drop_reads = 0                          # tests: this many reads miss joint4's reply
        self.late_reads = 0                          # tests: this many reads find joint6's reply still due
        self.fault_code = 0                          # tests: a motor fault on joint1
        self.unanswered: set = set()                 # tests: motors whose MIT frames get no feedback frame
        self.setpoint_limits = dict(limits or {})
        # the feedback frames, modelled for the refresh plan only (``_feedback``): MIT frames and
        # the refreshes sent with a read are answered by the next read
        self.refresh = FeedbackRefresh(self.names, skip=True)
        self._fed: dict = {}                         # motor -> when its latest feedback frame arrived
        self._refreshing: tuple = (None, [])         # (when, motors) refreshed with the last read

    def connect(self) -> None:
        self.connected = True
        self.t = self.clock()

    def check_gripper(self) -> float:
        self.g_q = 0.0 if self.object_gap_rad is None else self.object_gap_rad
        if abs(self.g_q) > math.radians(20):
            from reBotArm_control_py.actuator import GripperCheckError
            raise GripperCheckError(f"sim: gripper blocked at {self.g_q:+.3f} rad")
        return self.g_q

    def enable(self) -> None:
        self.fault_code = 0            # clear_error, as the real enable does
        self.enabled = True
        self.g_enabled = True
        self._q_last = np.full(N, np.nan)

    def gripper_motor(self, on: bool) -> None:
        if not on:
            self.refresh.forget(["gripper"])
        self.g_enabled = on

    def seed(self, q) -> None:
        self._q_last = np.asarray(q, float).copy()

    def disable(self) -> None:
        self.refresh.forget(self.names)
        self.enabled = False
        self.g_enabled = False
        self.cmd = None
        self.gcmd = None

    def _g(self) -> np.ndarray:
        if not self.gravity:
            return np.zeros(N)
        if self._kin is None:
            from .kin import ArmKinematics
            self._kin = ArmKinematics(self.setpoint_limits)
        return self._kin.gravity(self.q) * self.TRUE_TAU_SCALE

    def _stops(self) -> None:
        if self._kin is not None:      # hard stops at the joint limits
            lo, hi = self._kin.lo, self._kin.hi
            hit = (self.q < lo) | (self.q > hi)
            self.q = np.clip(self.q, lo, hi)
            self.qd[hit] = 0.0

    def _step(self, dt: float) -> None:
        g = self._g()                  # torque the motors must supply to hold still
        c = self.cmd if self.enabled else None
        if c is None:                  # off: damping
            self.tau[:] = 0.0
            if self.gravity:           # sinks (viscous joint friction)
                self.qd += (-g - 0.5 * self.qd) / self.INERTIA * dt
            else:
                self.qd *= math.exp(-dt / 0.05)
        else:
            q, qd, kp, kd, tau_ff = c
            # each motor servos its own encoder (q_mot = q + mot_offset), as the real ones do
            self.tau = kp * (q - (self.q + self.mot_offset)) + kd * (qd - self.qd) + (tau_ff if self.gravity else 0.0)
            self.qd += (self.tau - g - 0.1 * self.qd) / self.INERTIA * dt     # + a little joint friction
        self.q += self.qd * dt
        self._stops()
        if self.stuck is not None:     # an obstruction holds the arm here (it pushes, it doesn't move)
            self.q, self.qd = np.array(self.stuck, float), np.zeros(N)
        gc = self.gcmd if (self.enabled and self.g_enabled) else None
        if gc is None:                 # damping: comes to rest
            self.g_tau = 0.0
            self.g_qd *= math.exp(-dt / 0.02)
        else:
            g_q, g_qd, g_kp, g_kd, g_tau = gc
            gt = g_kp * (g_q - self.g_q) + g_kd * (g_qd - self.g_qd) + g_tau
            self.g_tau = gt
            self.g_qd += gt / self.G_INERTIA * dt
        self.g_q += self.g_qd * dt
        stop = 0.0 if self.object_gap_rad is None else self.object_gap_rad
        if self.g_q > stop:                      # closed onto the stop / the object
            self.g_q, self.g_qd = stop, min(self.g_qd, 0.0)
        if self.g_q < self.G_OPEN:
            self.g_q, self.g_qd = self.G_OPEN, max(self.g_qd, 0.0)

    def _feedback(self) -> None:
        """The feedback frames a read finds, for the refresh plan (the reading itself is exact):
        the replies to the refreshes sent with the last read's requests, and to the MIT frames
        sent since (``unanswered`` motors' MIT frames get none)."""
        win = self.refresh.rotate()
        t_ref, refreshed = self._refreshing
        self._refreshing = (None, [])
        for n in refreshed:
            self._fed[n] = t_ref
        if win is not None:
            for n in win[1] - self.unanswered:
                self._fed[n] = max(win[0], self._fed.get(n, -math.inf))

    def read(self) -> Reading:
        self._feedback()
        if self.fail_reads or self.drop_reads > 0 or self.late_reads <= 0:
            # the real bus sends the next requests (and refreshes) unless the replies are still due
            self._refreshing = (self.clock(), self.refresh.plan(self._fed))
        if self.fail_reads:
            raise ReadMiss(["joint3"], "sim: no reply within 5 ms from joint3")
        if self.drop_reads > 0:
            self.drop_reads -= 1
            raise ReadMiss(["joint4"], "sim: no reply within 5 ms from joint4")
        if self.late_reads > 0:
            self.late_reads -= 1
            raise ReadLate(["joint6"], "sim: reply still due from joint6")
        now = self.clock()
        if self.t is not None:
            dt = min(max(now - self.t, 0.0), 0.2)
            steps = max(1, int(round(dt / 0.001)))
            for _ in range(steps):
                self._step(dt / steps)
        self.t = now
        status = np.full(N + 1, 1.0 if self.enabled else 0.0)
        status[0] = self.fault_code or status[0]
        return Reading(now, self.q.copy(), self.q + self.mot_offset, self.qd.copy(), self.tau.copy(), status,
                       np.full(N + 1, 35.0), np.full(N + 1, 38.0), self.g_q, self.g_q + self.g_mot_offset,
                       self.g_qd, self.g_tau, t_meas=now, t_meas_mot=now)   # sampled now: no pipeline delay

    def send(self, q, qd, kp, kd, tau, g_q, g_qd, g_kp, g_kd, g_tau, gripper: bool = True) -> None:
        # as the real driver (JointGroup._legal): a setpoint outside the limits is refused unless
        # it is no further outside than the last one sent
        names = [f"joint{i}" for i in range(1, N + 1)]
        lo = np.array([self.setpoint_limits.get(n, (-math.inf, math.inf))[0] for n in names])
        hi = np.array([self.setpoint_limits.get(n, (-math.inf, math.inf))[1] for n in names])
        q = np.asarray(q, float)
        out = np.maximum(lo - q, q - hi)
        last = getattr(self, "_q_last", np.full(N, np.nan))
        last_out = np.maximum(lo - last, last - hi)
        checked = np.asarray(kp, float) != 0.0       # kp = 0 (floating): position ignored, not checked
        ok = ~checked | (out <= 0.0) | (out <= last_out)      # exactly as strict as the driver
        if not np.all(ok):
            raise BusError(f"the driver refused setpoints for {', '.join(n for n, k in zip(names, ok) if not k)}")
        self._q_last = np.where(checked, q, last)
        self.refresh.mit_sent(self.clock(), names + (["gripper"] if gripper else []))
        if self.enabled:
            self.cmd = (np.array(q, float), np.array(qd, float), np.array(kp, float), np.array(kd, float),
                        np.array(tau, float))
            if gripper:
                self.gcmd = (float(g_q), float(g_qd), float(g_kp), float(g_kd), float(g_tau))

    def close(self) -> None:
        self.connected = False
        self.enabled = False
