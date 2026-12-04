#!/usr/bin/env python3
"""Twist (vx, vy, omega) control of the MAXSwerve drive base.

    from robot_utils.nodes.swerve.drive import SwerveDrive

    drive = SwerveDrive("slcan:/dev/ttyACM0")
    drive.drive(0.2, 0.0, 0.0)   # robot frame: m/s forward, m/s left, rad/s counter-clockwise
    ...                          # call drive() again at least every COMMAND_TIMEOUT seconds
    drive.close()

A background loop sends the setpoints and the enable heartbeat every 10 ms (a fixed-rate
schedule; each tick's frames go out in one serial write on slcan). If drive() is
not called for COMMAND_TIMEOUT seconds (or stop() is called), the loop sends one heartbeat
that enables no SPARKs and then stays silent, so every motor stops and other tools can use
the bus. Configure the SPARKs with ``python -m robot_utils.nodes.swerve.setup_sparks`` first:
the drive setpoint is in m/s and the steering setpoint in encoder rotations.

Command-line test (wheels off the ground):

    python -m robot_utils.nodes.swerve.drive slcan:/dev/ttyACM0 0.1 0 0 --seconds 2

Ported from rev_ctl ``examples/swerve_drive.py`` (commit cfcfc32); the kinematics functions
moved to ``kinematics.py`` and are re-exported here.
"""
from __future__ import annotations

import argparse
import logging
import math
import threading
import time
from typing import Optional

from sparkcan import ControlType, PeriodicFrame, REVLibError, SparkFlex
from sparkcan.protocol import to_slcan

from ..common import realtime
from .constants import COMMAND_TIMEOUT, MAX_WHEEL_SPEED, MODULES
from .kinematics import (MIN_SPEED, module_command, robot_twist,  # noqa: F401 (re-exported)
                         wheel_velocities, wrap_angle)

log = logging.getLogger("swerve.drive")

LOOP_PERIOD = 0.01   # s; the heartbeat must come at least every 20 ms
ANGLE_MAX_AGE = 0.1  # s; an older steering reading is stale
# Status frames, set at runtime by SwerveDrive (not persisted; setup_sparks stores 20 ms):
# STATUS_0 and the one signal frame each SPARK needs come every loop tick (drives: STATUS_2,
# position and velocity; steers: STATUS_5, absolute angle). The other signal frame is turned
# off and STATUS_1 (faults/warnings) slowed down, which keeps the bus near 40% at 100 Hz and
# halves the frames the receive thread has to parse (measured on the robot: 2,990 -> 1,750/s).
# The period of those per-tick frames is a setting (SwerveDrive(status_period_ms=...), changed live
# with set_status_period): at 20 ms (the SPARKs' stored default) every other tick reuses the last
# reading, and the frames (CAN load and the serial link's receive work) halve. The motors' own
# position / velocity loops and the 100 Hz setpoints and heartbeat are unaffected; the upper bound
# keeps readings well inside ANGLE_MAX_AGE (and the node's DRIVE_MAX_AGE).
STATUS_PERIOD_MS = 10
STATUS_PERIOD_RANGE_MS = (5, 50)
STATUS_1_PERIOD_MS = 250


def check_status_period(ms) -> int:
    lo, hi = STATUS_PERIOD_RANGE_MS
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or ms != int(ms) or not lo <= ms <= hi:
        raise ValueError(f"status period must be a whole number of ms within {lo}..{hi}")
    return int(ms)


class SwerveDrive:
    """Twist control loop for the base.

    ``pre_tick(drive)`` and ``on_tick(drive, t_tick)`` are optional hooks called on the control
    thread at the start and end of every tick (the swerve node uses them to feed commands in and
    publish each tick's measurements). They must be quick; an exception in a hook stops the loop
    like any other loop error (motors disabled, ``error`` set).

    After each tick, ``tick_enabled`` says whether motors were enabled and ``setpoints`` holds
    the (steering angle rad, drive speed m/s) sent to each module, NaN where nothing was sent.
    """

    def __init__(self, interface: str, pre_tick=None, on_tick=None, status_period_ms: int = STATUS_PERIOD_MS):
        self.status_period_ms = check_status_period(status_period_ms)
        self._status_req = None   # a new status period, applied by _status_worker (never the loop thread)
        self._status_thread: Optional[threading.Thread] = None
        self.status_period_error: Optional[str] = None
        self.drives = [SparkFlex(interface, m.drive_id) for m in MODULES]
        self.steers = [SparkFlex(interface, m.steer_id) for m in MODULES]
        self.bus = self.drives[0].bus
        try:
            self._configure_status_frames()
            for i in range(len(MODULES)):
                self._wait_for_reading(i)
        except Exception:   # don't leave 8 registered SPARK objects behind
            for spark in self.drives + self.steers:
                spark.close()
            raise
        self.pre_tick, self.on_tick = pre_tick, on_tick
        self.tick_enabled = False
        self.setpoints = [(math.nan, math.nan)] * len(MODULES)
        # Frames the loop thread sends during a tick are collected and written at once: on the
        # CANable each serial write costs about 0.6 ms (one USB transfer), so 9 separate writes
        # took most of the 10 ms tick (measured: tick body 6 ms -> 1 ms).
        self._batch = None
        self.realtime = realtime.not_started(realtime.PRIO_BUS)   # set by the loop's thread
        self.bus.send = self._send
        self.error = None   # set if the control loop stopped on an exception
        self._lock = threading.Lock()
        self._command = ("twist", (0.0, 0.0, 0.0))
        self._command_time = -math.inf
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="swerve", daemon=True)
        self._thread.start()

    def drive(self, vx: float, vy: float, omega: float) -> None:
        """Command a robot twist; it holds for COMMAND_TIMEOUT seconds."""
        self._set_command("twist", vx, vy, omega)

    def drive_wheels(self, angle: float, speed: float = 0.0) -> None:
        """Point every wheel at ``angle`` (rad, 0 = forward) and drive it at ``speed`` (m/s).

        For bench tests. Unlike drive(), a wheel never reverses instead of turning, so it ends
        up exactly at ``angle``. Holds for COMMAND_TIMEOUT seconds.
        """
        self._set_command("wheels", angle, max(-MAX_WHEEL_SPEED, min(MAX_WHEEL_SPEED, speed)))

    def steer_only(self, vx: float, vy: float, omega: float) -> None:
        """Point every wheel the way it would roll for the twist (vx, vy, omega) (only its direction matters: a unit
        twist; each wheel takes whichever direction along that line is nearer its heading) with the drive motors
        left disabled, so they coast (idle mode coast): pushed along that twist, the base rolls freely. Holds for
        COMMAND_TIMEOUT seconds."""
        if math.hypot(vx, vy, omega) < 1e-9:
            raise ValueError("a steer-only twist needs a direction (not all zero)")
        self._set_command("steer", vx, vy, omega)

    def _set_command(self, kind: str, *values: float) -> None:
        if not all(math.isfinite(v) for v in values):
            raise ValueError("command values must be finite")
        with self._lock:
            self._command = (kind, values)
            self._command_time = time.monotonic()

    def stop(self) -> None:
        """Disable every motor now (the next drive() enables them again)."""
        with self._lock:
            self._command_time = -math.inf

    @property
    def transport_lost(self) -> bool:
        """The loop stopped because the adapter went away (an OSError: the serial port vanished, I/O error, ...)."""
        return isinstance(self.error, OSError)

    def close(self) -> None:
        """Stop the loop and release the SPARKs; tolerates a dead adapter (its bus is closed instead of disabled)."""
        self._running = False
        self._thread.join()
        t = self._status_thread
        if t is not None:
            t.join(timeout=2)
        if self.bus.__dict__.get("send") == self._send:
            del self.bus.send   # back to CANBus.send
        if getattr(self.bus, "_running", True):          # a bus closed after a lost adapter: nothing to disable
            try:
                self.bus.disable()
            except Exception as e:  # noqa: BLE001 - the adapter may be gone
                log.warning("swerve: disabling on close failed: %s", e)
                self._close_bus()
        for spark in self.drives + self.steers:
            spark.close()
        if self.transport_lost:
            self._close_bus()

    def _close_bus(self) -> None:
        """Close the shared bus (its receive thread and the adapter), so the next SparkFlex opens a fresh one: the
        cached CANBus keeps a dead serial fd otherwise (CANBus.get returns it while it is running)."""
        try:
            self.bus.close()
        except Exception as e:  # noqa: BLE001 - closing a vanished port raises; the bus is marked closed first
            log.warning("swerve: closing the bus: %s", e)

    def _configure_status_frames(self) -> None:
        for sparks, keep, off in ((self.drives, PeriodicFrame.STATUS_2, PeriodicFrame.STATUS_5),
                                  (self.steers, PeriodicFrame.STATUS_5, PeriodicFrame.STATUS_2)):
            for s in sparks:
                s.set_periodic_frames_enabled({PeriodicFrame.STATUS_0: True, keep: True, off: False})
                s.set_periodic_frame_period(PeriodicFrame.STATUS_1, STATUS_1_PERIOD_MS)
        self._apply_status_period(self.status_period_ms)

    def _apply_status_period(self, ms: int) -> list:
        """The period of each SPARK's per-tick frames: STATUS_0 and its signal frame (drives STATUS_2,
        steers STATUS_5). Each write waits for the SPARK's confirmation, so never call this on the loop thread
        while it runs (its frames are batched until the tick ends: every write would time out, 16 x 50 ms with no
        heartbeats). Returns the writes that were not confirmed."""
        failed = []
        for sparks, keep in ((self.drives, PeriodicFrame.STATUS_2), (self.steers, PeriodicFrame.STATUS_5)):
            for s in sparks:
                for frame in (PeriodicFrame.STATUS_0, keep):
                    r = s.set_periodic_frame_period(frame, ms)
                    if r is not None and r != REVLibError.OK:
                        failed.append(f"{s!r} {frame.name}: {getattr(r, 'name', r)}")
        if not failed:
            self.status_period_ms = ms
        return failed

    def set_status_period(self, ms: int) -> None:
        """Change the per-tick status frames' period (ms, STATUS_PERIOD_RANGE_MS). Applied by a short-lived helper
        thread beside the loop (frames from other threads go straight to the bus), so the 100 Hz loop and its
        heartbeats never wait for the confirmations; nothing moves. ``status_period_ms`` changes once every SPARK
        confirmed; ``status_period_error`` says what did not."""
        ms = check_status_period(ms)
        with self._lock:
            self._status_req = ms
            if self._status_thread is None or not self._status_thread.is_alive():
                self._status_thread = threading.Thread(target=self._status_worker, name="swerve status period",
                                                       daemon=True)
                self._status_thread.start()

    def _status_worker(self) -> None:
        while self._running:
            with self._lock:
                ms, self._status_req = self._status_req, None
                if ms is None:
                    self._status_thread = None
                    return
            try:
                failed = self._apply_status_period(ms)
            except Exception as e:  # noqa: BLE001 - reported, never raised into anything
                failed = [f"{type(e).__name__}: {e}"]
            self.status_period_error = (f"status period {ms} ms not confirmed by: {'; '.join(failed)}"
                                        if failed else None)
            if failed:
                log.warning(self.status_period_error)

    def _send(self, frame, **kw) -> None:
        """CANBus.send for this bus: frames from the loop thread are batched during a tick."""
        if self._batch is not None and threading.current_thread() is self._thread:
            self._batch.append(frame)
        else:
            type(self.bus).send(self.bus, frame, **kw)

    def _flush(self) -> None:
        frames, self._batch = self._batch, None
        if not frames:
            return
        transport = getattr(self.bus, "_transport", None)
        ser, lock = getattr(transport, "_ser", None), getattr(transport, "_lock", None)
        if ser is None or lock is None:   # not slcan (SocketCAN, simulator): one at a time
            for f in frames:
                type(self.bus).send(self.bus, f)
            return
        with self.bus._tx_lock, lock:
            ser.write(b"".join(to_slcan(f) for f in frames))

    def encoder_reading(self, i: int):
        """Steering encoder position (rotations, 0-1), or None if there is no fresh reading."""
        status = self.steers[i].get_periodic_status(PeriodicFrame.STATUS_5)  # also enables it
        if status.timestamp is None or time.monotonic() - status.timestamp > ANGLE_MAX_AGE:
            return None
        return status["DUTY_CYCLE_ENCODER_POSITION"]

    def measured_twist(self):
        """Achieved robot twist (vx, vy, omega) from the wheels' measured headings and speeds,
        or None if a steering reading is missing."""
        velocities = []
        for i in range(len(MODULES)):
            reading = self.encoder_reading(i)
            if reading is None:
                return None
            heading = self.wheel_angle(reading, i)
            speed = self.drives[i].get_encoder().get_velocity()   # m/s (setup_sparks)
            velocities.append((speed * math.cos(heading), speed * math.sin(heading)))
        return robot_twist(velocities)

    def wheel_angle(self, reading: float, i: int) -> float:
        """Wheel angle (rad, 0 = forward) for a steering encoder reading."""
        return wrap_angle((reading - MODULES[i].steer_offset) * 2 * math.pi)

    def _wait_for_reading(self, i: int, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.encoder_reading(i) is not None:
                return
            time.sleep(0.02)
        raise RuntimeError(f"{MODULES[i].name}: no steering encoder reading (run python -m robot_utils.nodes.swerve.setup_sparks?)")

    def _loop(self) -> None:
        self.realtime = realtime.make_realtime(realtime.PRIO_BUS, "swerve control loop")
        enabled = False
        deadline = time.monotonic()
        nan = (math.nan, math.nan)
        try:
            while self._running:
                now_tick = time.monotonic()
                self._batch = []
                if self.pre_tick is not None:
                    self.pre_tick(self)
                setpoints = [nan] * len(MODULES)
                with self._lock:
                    command, age = self._command, time.monotonic() - self._command_time
                if age > COMMAND_TIMEOUT:
                    if enabled:  # one disabling heartbeat, then silence: other tools may use the bus
                        self.bus.disable()
                        enabled = False
                else:
                    enabled = True
                    kind, values = command
                    if kind in ("twist", "steer"):
                        velocities = wheel_velocities(*values)
                    enabled_ids = []
                    for i, m in enumerate(MODULES):
                        drive = self.drives[i].get_closed_loop_controller()
                        reading = self.encoder_reading(i)
                        if reading is None:
                            # No fresh steering reading: stop this wheel and leave the whole
                            # module out of the heartbeat (disabled), rather than letting its
                            # steering hold a target computed from an old angle.
                            drive.set_setpoint(0.0, ControlType.VELOCITY)
                            continue
                        heading = self.wheel_angle(reading, i)
                        if kind == "steer":   # steering only; the drive is left out of the heartbeat (coasts)
                            wx, wy = velocities[i]
                            angle = math.atan2(wy, wx) if math.hypot(wx, wy) > 1e-12 else heading
                            if abs(wrap_angle(angle - heading)) > math.pi / 2:
                                angle = wrap_angle(angle + math.pi)
                            target = (angle / (2 * math.pi) + m.steer_offset) % 1.0
                            self.steers[i].get_closed_loop_controller().set_setpoint(target, ControlType.POSITION)
                            setpoints[i] = (angle, math.nan)
                            enabled_ids.append(m.steer_id)
                            continue
                        if kind == "twist":
                            angle, speed = module_command(*velocities[i], heading)
                        else:  # "wheels": exactly this angle (bench tests)
                            angle, speed = values[0], values[1] * max(0.0, math.cos(values[0] - heading))
                        # Position PID on the absolute encoder, which wraps at 0/1 (setup_sparks),
                        # so the setpoint is simply the angle's encoder reading.
                        target = (angle / (2 * math.pi) + m.steer_offset) % 1.0
                        self.steers[i].get_closed_loop_controller().set_setpoint(target, ControlType.POSITION)
                        drive.set_setpoint(speed, ControlType.VELOCITY)
                        setpoints[i] = (angle, speed)
                        enabled_ids += [m.drive_id, m.steer_id]
                    self.bus.heartbeat(enabled_ids)
                self._flush()
                self.tick_enabled, self.setpoints = enabled, setpoints
                if self.on_tick is not None:
                    self.on_tick(self, now_tick)
                # Fixed-rate schedule: sleeping LOOP_PERIOD after the work made the period
                # work + 10 ms (about 60 Hz on the robot). After an overrun, start again from
                # now rather than sending a burst to catch up.
                deadline += LOOP_PERIOD
                now = time.monotonic()
                if deadline < now:
                    deadline = now
                time.sleep(deadline - now)
        except Exception as e:  # never leave the motors enabled after a crash
            self._batch = None
            self.error = e
            try:
                self.bus.disable()
            except Exception as e2:  # noqa: BLE001 - the adapter is gone: the motors time out on their own
                log.warning("swerve: disabling after the loop error failed: %s", e2)
            if isinstance(e, OSError):
                # the adapter went away (2026-12-04: the kernel disabled its USB port, "EMI?"): close the bus now
                # (stops its receive thread's EIO spam; the SPARKs time out without heartbeats) so a reset or the
                # node's reconnect opens the port afresh
                log.error("swerve: the adapter went away: %s", e)
                self._close_bus()
                return
            raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Drive the swerve base with a constant twist")
    ap.add_argument("interface", help='e.g. "slcan:/dev/ttyACM0"')
    ap.add_argument("vx", type=float, help="m/s forward")
    ap.add_argument("vy", type=float, help="m/s left")
    ap.add_argument("omega", type=float, help="rad/s counter-clockwise")
    ap.add_argument("--seconds", type=float, default=2.0)
    args = ap.parse_args()

    if input("Wheels off the ground and clear? Type GO: ").strip() != "GO":
        return
    drive = SwerveDrive(args.interface)
    try:
        end = time.monotonic() + args.seconds
        while time.monotonic() < end and drive.error is None:
            drive.drive(args.vx, args.vy, args.omega)
            time.sleep(0.05)
    finally:
        drive.close()
    if drive.error:
        raise SystemExit(f"control loop failed: {drive.error}")


if __name__ == "__main__":
    main()
